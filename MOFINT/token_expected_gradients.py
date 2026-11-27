from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class TokenEGResult:
    feature_attribution: jnp.ndarray
    token_scores: jnp.ndarray
    prediction: jnp.ndarray


def build_reference_pools(
    dataset: Iterable[Mapping],
    pool_size: int = 4096,
    token_kinds=(0, 1, 2),
    seed: int = 0,
) -> Dict[int, np.ndarray]:
    """Reservoir-sample real training token representations by token kind."""
    if pool_size < 1:
        raise ValueError("pool_size must be >= 1")

    rng = np.random.default_rng(seed)
    pools = {int(k): [] for k in token_kinds}
    seen = {int(k): 0 for k in token_kinds}

    for ex in dataset:
        h = np.asarray(ex["h"], dtype=np.float32)
        kind = np.asarray(ex["type"], dtype=np.int32)

        for row, k_raw in zip(h, kind):
            k = int(k_raw)
            if k not in pools:
                continue
            seen[k] += 1
            if len(pools[k]) < pool_size:
                pools[k].append(row.copy())
            else:
                j = int(rng.integers(0, seen[k]))
                if j < pool_size:
                    pools[k][j] = row.copy()

    out = {}
    for k, rows in pools.items():
        if not rows:
            raise ValueError(f"No reference tokens collected for token kind {k}")
        out[k] = np.stack(rows, axis=0).astype(np.float32)
    return out


def _sample_type_matched_baseline(
    h_np: np.ndarray,
    type_np: np.ndarray,
    mask_np: np.ndarray,
    pools: Mapping[int, np.ndarray],
    selected_kinds,
    rng: np.random.Generator,
):
    baseline = h_np.copy()
    selected = {int(k) for k in selected_kinds}

    bsz, ntok, _ = h_np.shape
    for b in range(bsz):
        for t in range(ntok):
            if mask_np[b, t] <= 0:
                continue
            k = int(type_np[b, t])
            if k not in selected:
                continue
            pool = pools[k]
            baseline[b, t] = pool[int(rng.integers(0, len(pool)))]
    return baseline


def token_expected_gradients(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    h: jnp.ndarray,
    type_id: jnp.ndarray,
    token_mask: jnp.ndarray,
    reference_pools: Mapping[int, np.ndarray],
    selected_kinds=(0, 1, 2),
    references: int = 32,
    seed: int = 0,
    grad_fn: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
    batched_grad_fn: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
    gradient_batch_size: int = 4,
) -> TokenEGResult:
    """Expected-Gradients attribution using same-kind real token references.

    Positions, graph topology, hierarchy and atom inputs remain fixed. Only the
    continuous token representations are interpolated toward type-matched
    training references.
    """
    if references < 1:
        raise ValueError("references must be >= 1")
    if gradient_batch_size < 1:
        raise ValueError("gradient_batch_size must be >= 1")

    rng = np.random.default_rng(seed)
    h_np = np.asarray(h)
    type_np = np.asarray(type_id)
    mask_np = np.asarray(token_mask)

    if grad_fn is None:
        grad_fn = jax.jit(
            jax.grad(lambda x: jnp.asarray(predict_fn(x)).squeeze())
        )
    baselines = []
    alphas = []
    for _ in range(references):
        baseline_np = _sample_type_matched_baseline(
            h_np,
            type_np,
            mask_np,
            reference_pools,
            selected_kinds,
            rng,
        )
        baselines.append(baseline_np)
        alphas.append(rng.random())

    baselines = jnp.asarray(np.stack(baselines), dtype=h.dtype)
    alphas = jnp.asarray(alphas, dtype=h.dtype)[:, None, None, None]
    interpolated = baselines + alphas * (h[None, ...] - baselines)

    attr_sum = jnp.zeros_like(h)
    if batched_grad_fn is None:
        for reference_index in range(references):
            grad = grad_fn(interpolated[reference_index])
            attr_sum = attr_sum + (
                h - baselines[reference_index]
            ) * grad
    else:
        for start in range(0, references, gradient_batch_size):
            stop = min(start + gradient_batch_size, references)
            real_count = stop - start
            interpolation_chunk = interpolated[start:stop]
            baseline_chunk = baselines[start:stop]
            if real_count < gradient_batch_size:
                padding = gradient_batch_size - real_count
                interpolation_chunk = jnp.concatenate(
                    [
                        interpolation_chunk,
                        jnp.repeat(interpolation_chunk[-1:], padding, axis=0),
                    ],
                    axis=0,
                )
                baseline_chunk = jnp.concatenate(
                    [
                        baseline_chunk,
                        jnp.repeat(baseline_chunk[-1:], padding, axis=0),
                    ],
                    axis=0,
                )
            gradients = batched_grad_fn(interpolation_chunk)[:real_count]
            attr_sum = attr_sum + jnp.sum(
                (h[None, ...] - baseline_chunk[:real_count]) * gradients,
                axis=0,
            )

    feature_attr = attr_sum / jnp.asarray(references, dtype=h.dtype)
    feature_attr = feature_attr * token_mask[..., None].astype(h.dtype)
    token_scores = jnp.sum(feature_attr, axis=-1)

    return TokenEGResult(
        feature_attribution=feature_attr,
        token_scores=token_scores,
        prediction=jnp.asarray(predict_fn(h)).squeeze(),
    )
