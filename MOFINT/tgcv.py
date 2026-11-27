from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class TokenDistributionStats:
    count: int
    mean: np.ndarray
    covariance: np.ndarray


def _merge_stats(count, mean, m2, x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        return count, mean, m2

    n_b = x.shape[0]
    mean_b = x.mean(axis=0)
    xc = x - mean_b
    m2_b = xc.T @ xc

    if count == 0:
        return n_b, mean_b, m2_b

    total = count + n_b
    delta = mean_b - mean
    mean_new = mean + delta * (n_b / total)
    m2_new = m2 + m2_b + np.outer(delta, delta) * (count * n_b / total)
    return total, mean_new, m2_new


def fit_token_distribution_stats(
    dataset: Iterable[Mapping],
    token_kinds=(0, 1, 2),
    diagonal: bool = False,
) -> Dict[int, TokenDistributionStats]:
    """Fit class-conditional mean/covariance from normalized token h values."""
    states = {int(k): [0, None, None] for k in token_kinds}

    for ex in dataset:
        h = np.asarray(ex["h"], dtype=np.float64)
        kind = np.asarray(ex["type"], dtype=np.int32)
        for k in token_kinds:
            x = h[kind == int(k)]
            if x.shape[0] == 0:
                continue
            count, mean, m2 = states[int(k)]
            if mean is None:
                mean = np.zeros(h.shape[-1], dtype=np.float64)
                m2 = np.zeros((h.shape[-1], h.shape[-1]), dtype=np.float64)
            states[int(k)] = list(_merge_stats(count, mean, m2, x))

    out = {}
    for k, (count, mean, m2) in states.items():
        if count < 2:
            raise ValueError(f"Need at least two training tokens for token kind {k}; got {count}")
        cov = m2 / (count - 1)
        if diagonal:
            cov = np.diag(np.diag(cov))
        out[k] = TokenDistributionStats(
            count=int(count),
            mean=np.asarray(mean, dtype=np.float32),
            covariance=np.asarray(cov, dtype=np.float32),
        )
    return out


def tgcv_attribution(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    h: jnp.ndarray,
    type_id: jnp.ndarray,
    token_mask: jnp.ndarray,
    stats: Mapping[int, TokenDistributionStats],
    selected_kinds=(0, 1, 2),
    grad_fn: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
):
    """Token Gradient x Covariance attribution.

    TGCV here is a custom covariance-aware sensitivity diagnostic:
        a_t = (h_t - mu_c) * (Sigma_c grad_h_t F)

    It does not have IG completeness and should not be presented as a causal effect.
    """
    if grad_fn is None:
        grad_fn = jax.jit(
            jax.grad(lambda x: jnp.asarray(predict_fn(x)).squeeze())
        )
    grad = grad_fn(h)

    feature_attr = jnp.zeros_like(h)
    valid = token_mask > 0

    for k in selected_kinds:
        k = int(k)
        if k not in stats:
            continue
        mu = jnp.asarray(stats[k].mean, dtype=h.dtype)
        cov = jnp.asarray(stats[k].covariance, dtype=h.dtype)
        transformed_grad = jnp.einsum("ij,btj->bti", cov, grad)
        attr_k = (h - mu[None, None, :]) * transformed_grad
        mask_k = valid & (type_id == k)
        feature_attr = feature_attr + attr_k * mask_k[..., None].astype(h.dtype)

    token_scores = jnp.sum(feature_attr, axis=-1)
    return {
        "feature_attribution": feature_attr,
        "token_scores": token_scores,
        "prediction": jnp.asarray(predict_fn(h)).squeeze(),
        "gradient": grad,
    }


def save_token_distribution_stats(path: str, stats: Mapping[int, TokenDistributionStats]):
    payload = {}
    for k, s in stats.items():
        payload[f"count_{k}"] = np.asarray(s.count, dtype=np.int64)
        payload[f"mean_{k}"] = s.mean
        payload[f"covariance_{k}"] = s.covariance
    np.savez(path, **payload)
