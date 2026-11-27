from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, NamedTuple, Optional

import jax
import jax.numpy as jnp


@dataclass
class TokenIGResult:
    feature_attribution: jnp.ndarray
    token_scores: jnp.ndarray
    prediction: jnp.ndarray
    baseline_prediction: jnp.ndarray
    completeness_delta: jnp.ndarray
    completeness_sum: jnp.ndarray
    completeness_residual: jnp.ndarray


class BatchedTokenIGResult(NamedTuple):
    """Integrated-gradient results for multiple baselines of one structure."""

    feature_attribution: jnp.ndarray
    token_scores: jnp.ndarray
    prediction: jnp.ndarray
    baseline_prediction: jnp.ndarray
    completeness_delta: jnp.ndarray
    completeness_sum: jnp.ndarray
    completeness_residual: jnp.ndarray


def build_batched_integrated_gradients(
    predict_with_batch: Callable[
        [jnp.ndarray, Mapping[str, jnp.ndarray]], jnp.ndarray
    ],
    steps: int = 64,
):
    """Build one compiled IG evaluator for multiple substructure baselines.

    ``h`` and the model batch describe one structure. ``baselines`` has shape
    ``(G, 1, T, D)``, where ``G`` independent references are evaluated in
    parallel. Integration occurs in a device-side loop, avoiding one Python
    dispatch per integration step.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")

    def scalar_prediction(h_value, batch):
        return jnp.asarray(predict_with_batch(h_value, batch)).squeeze()

    grad_fn = jax.grad(scalar_prediction, argnums=0)

    def integrate_one(h, baseline, token_mask, batch):
        delta = h - baseline

        def integration_step(index, grad_sum):
            alpha = (index.astype(h.dtype) + 0.5) / jnp.asarray(
                steps, dtype=h.dtype
            )
            return grad_sum + grad_fn(baseline + alpha * delta, batch)

        grad_sum = jax.lax.fori_loop(
            0,
            steps,
            integration_step,
            jnp.zeros_like(h),
        )
        feature_attr = delta * grad_sum / jnp.asarray(steps, dtype=h.dtype)
        feature_attr = feature_attr * token_mask[..., None].astype(h.dtype)
        token_scores = jnp.sum(feature_attr, axis=-1)
        baseline_prediction = scalar_prediction(baseline, batch)
        return (
            feature_attr,
            token_scores,
            baseline_prediction,
            jnp.sum(feature_attr),
        )

    def evaluate(h, baselines, token_mask, batch):
        outputs = jax.vmap(
            integrate_one,
            in_axes=(None, 0, None, None),
        )(h, baselines, token_mask, batch)
        feature_attr, token_scores, baseline_prediction, completeness_sum = outputs
        prediction = scalar_prediction(h, batch)
        completeness_delta = prediction - baseline_prediction
        return BatchedTokenIGResult(
            feature_attribution=feature_attr,
            token_scores=token_scores,
            prediction=prediction,
            baseline_prediction=baseline_prediction,
            completeness_delta=completeness_delta,
            completeness_sum=completeness_sum,
            completeness_residual=completeness_delta - completeness_sum,
        )

    return jax.jit(evaluate)


def token_integrated_gradients(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    h: jnp.ndarray,
    baseline: jnp.ndarray,
    token_mask: Optional[jnp.ndarray] = None,
    steps: int = 64,
    grad_fn: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
) -> TokenIGResult:
    """Integrated gradients with respect to continuous MOF token features.

    Args:
        predict_fn: maps h with shape (B, T, D) to a scalar prediction.
        h: actual token representations.
        baseline: reference token representations with the same shape as h.
        token_mask: optional (B, T) mask. Padding attribution is forced to zero.
        steps: midpoint-rule integration steps.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if h.shape != baseline.shape:
        raise ValueError(f"h/baseline shape mismatch: {h.shape} vs {baseline.shape}")

    delta = h - baseline
    if grad_fn is None:
        grad_fn = jax.jit(
            jax.grad(lambda x: jnp.asarray(predict_fn(x)).squeeze())
        )

    def integration_step(index, grad_sum):
        alpha = (index.astype(h.dtype) + 0.5) / jnp.asarray(
            steps, dtype=h.dtype
        )
        return grad_sum + grad_fn(baseline + alpha * delta)

    grad_sum = jax.lax.fori_loop(
        0,
        steps,
        integration_step,
        jnp.zeros_like(h),
    )

    avg_grad = grad_sum / jnp.asarray(steps, dtype=h.dtype)
    feature_attr = delta * avg_grad

    if token_mask is not None:
        feature_attr = feature_attr * token_mask[..., None].astype(feature_attr.dtype)

    token_scores = jnp.sum(feature_attr, axis=-1)
    prediction = jnp.asarray(predict_fn(h)).squeeze()
    baseline_prediction = jnp.asarray(predict_fn(baseline)).squeeze()
    completeness_delta = prediction - baseline_prediction
    completeness_sum = jnp.sum(feature_attr)
    completeness_residual = completeness_delta - completeness_sum

    return TokenIGResult(
        feature_attribution=feature_attr,
        token_scores=token_scores,
        prediction=prediction,
        baseline_prediction=baseline_prediction,
        completeness_delta=completeness_delta,
        completeness_sum=completeness_sum,
        completeness_residual=completeness_residual,
    )
