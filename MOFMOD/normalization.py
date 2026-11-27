"""Batch-independent feature normalization and explicit historical compatibility."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

NORMALIZATION_MODES = ("layer", "legacy_batch", "none", "batch")
DEFAULT_NORMALIZATION = "batch"


def validate_normalization(normalization: str) -> str:
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(
            f"Unknown normalization {normalization!r}; expected one of {NORMALIZATION_MODES}"
        )
    return normalization


def saved_normalization(config: dict) -> str:
    """Missing metadata means historical batch-dependent behavior, never LayerNorm."""
    nested = config.get("model_config", {})
    nested_value = nested.get("normalization") if isinstance(nested, dict) else None
    top_value = config.get("normalization")
    if nested_value is not None and top_value is not None and nested_value != top_value:
        raise ValueError("Conflicting saved normalization settings")
    return validate_normalization(nested_value or top_value or "legacy_batch")


def resolve_run_normalization(requested: str | None, saved_config: dict | None = None) -> str:
    saved = None if saved_config is None else saved_normalization(saved_config)
    chosen = validate_normalization(requested or saved or DEFAULT_NORMALIZATION)
    if saved is not None and chosen != saved:
        raise ValueError(
            f"Cannot resume with normalization={chosen!r}; the checkpoint uses {saved!r}. "
            "Changing normalization requires a new training run and save directory."
        )
    return chosen


def layer_norm_or_identity(x, *, normalization, name, **kwargs):
    """Preserve historical LayerNorm parameter paths, or bypass it explicitly."""
    if validate_normalization(normalization) == "none":
        return x
    return nn.LayerNorm(name=name, **kwargs)(x)


class MaskedFeatureNorm(nn.Module):
    normalization: str = "layer"
    eps: float = 1e-5
    use_scale: bool = True
    use_bias: bool = True
    momentum: float = 0.9

    @nn.compact
    def __call__(self, x, mask, axis_name=None, *, train=False):
        mode = validate_normalization(self.normalization)
        if mask.ndim == x.ndim - 1:
            mask = mask[..., None]
        if mask.shape != (*x.shape[:-1], 1):
            raise ValueError(f"Expected one mask value per feature vector, got {mask.shape} for {x.shape}")
        mask = mask.astype(x.dtype)

        if mode == "none":
            # No moment calculation or learned affine replacement in this ablation.
            return jnp.where(mask > 0, x, 0)

        if mode == "batch":
            running_mean = self.variable("batch_stats", "mean", jnp.zeros, (x.shape[-1],))
            running_var = self.variable("batch_stats", "var", jnp.ones, (x.shape[-1],))
            values = jnp.where(mask > 0, x, 0).astype(jnp.float32)
            if train:
                axes = tuple(range(x.ndim - 1))
                count = jnp.sum(mask.astype(jnp.float32), axis=axes)
                total = jnp.sum(values, axis=axes)
                if axis_name is not None:
                    count = jax.lax.psum(count, axis_name)
                    total = jax.lax.psum(total, axis_name)
                denominator = jnp.maximum(count, 1.0)
                mean = total / denominator
                centered = jnp.where(mask > 0, values - mean, 0)
                squared = jnp.sum(centered ** 2, axis=axes)
                if axis_name is not None:
                    squared = jax.lax.psum(squared, axis_name)
                var = squared / denominator
                if not self.is_initializing():
                    unbiased = var * count / jnp.maximum(count - 1, 1)
                    running_mean.value = jnp.where(
                        count > 0, self.momentum * running_mean.value + (1 - self.momentum) * mean,
                        running_mean.value,
                    )
                    running_var.value = jnp.where(
                        count > 1, self.momentum * running_var.value + (1 - self.momentum) * unbiased,
                        running_var.value,
                    )
            else:
                mean, var = running_mean.value, running_var.value
            y = (values - mean) * jax.lax.rsqrt(var + self.eps)
        elif mode == "layer":
            # Invalid entries must not enter moments or gradients, even if they contain NaNs.
            values = jnp.where(mask > 0, x, 0).astype(jnp.float32)
            mean = jnp.mean(values, axis=-1, keepdims=True)
            var = jnp.mean((values - mean) ** 2, axis=-1, keepdims=True)
            y = (values - mean) / jnp.sqrt(var + self.eps)
        else:
            axes = tuple(range(x.ndim - 1))
            count = jnp.sum(mask, axis=axes, keepdims=True)
            total = jnp.sum(x * mask, axis=axes, keepdims=True)
            if axis_name is not None:
                count = jax.lax.psum(count, axis_name)
                total = jax.lax.psum(total, axis_name)
            denominator = jnp.maximum(count, 1.0)
            mean = total / denominator
            squared = jnp.sum((x - mean) ** 2 * mask, axis=axes, keepdims=True)
            if axis_name is not None:
                squared = jax.lax.psum(squared, axis_name)
            y = (x - mean) / jnp.sqrt(squared / denominator + self.eps)

        # Keep the historical parameter paths/shapes for explicitly legacy loads.
        if self.use_scale:
            y = y * self.param("scale", nn.initializers.ones, (x.shape[-1],))
        if self.use_bias:
            y = y + self.param("bias", nn.initializers.zeros, (x.shape[-1],))
        return jnp.where(mask > 0, y, 0) if mode in {"layer", "batch"} else y


class MaskedBatchNorm(MaskedFeatureNorm):
    """Historical import alias. New models use MaskedFeatureNorm explicitly."""

    normalization: str = "legacy_batch"
