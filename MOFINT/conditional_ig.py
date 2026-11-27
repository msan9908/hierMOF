from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import jax.numpy as jnp

from .token_ig import TokenIGResult, token_integrated_gradients


@dataclass
class ConditionalIGResult:
    feature_attribution: jnp.ndarray
    token_scores: jnp.ndarray
    prediction: jnp.ndarray
    counterfactual_prediction: jnp.ndarray
    prediction_change: jnp.ndarray
    attribution_sum: jnp.ndarray
    completeness_residual: jnp.ndarray


def conditional_integrated_gradients(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    h: jnp.ndarray,
    reference: jnp.ndarray,
    group_mask: jnp.ndarray,
    token_mask: Optional[jnp.ndarray] = None,
    steps: int = 64,
    grad_fn: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
) -> ConditionalIGResult:
    """Integrated Gradients for one physical substructure at a time.

    Only tokens selected by ``group_mask`` are replaced by ``reference``.
    This allows periodic copies of one physical instance to move together while
    every other token and all structural inputs remain fixed.
    """
    if h.shape != reference.shape:
        raise ValueError(
            f"h/reference shape mismatch: {h.shape} vs {reference.shape}"
        )
    if group_mask.shape != h.shape[:-1]:
        raise ValueError(
            "group_mask must have one value per token; got "
            f"{group_mask.shape} for token tensor {h.shape}"
        )

    selected = group_mask > 0
    if token_mask is not None:
        if token_mask.shape != group_mask.shape:
            raise ValueError(
                f"token_mask/group_mask mismatch: {token_mask.shape} vs "
                f"{group_mask.shape}"
            )
        selected = selected & (token_mask > 0)
    if not bool(jnp.any(selected)):
        raise ValueError("conditional IG group contains no valid tokens")

    baseline = jnp.where(selected[..., None], reference, h)
    result: TokenIGResult = token_integrated_gradients(
        predict_fn,
        h,
        baseline,
        token_mask=token_mask,
        steps=steps,
        grad_fn=grad_fn,
    )
    return ConditionalIGResult(
        feature_attribution=result.feature_attribution,
        token_scores=result.token_scores,
        prediction=result.prediction,
        counterfactual_prediction=result.baseline_prediction,
        prediction_change=result.completeness_delta,
        attribution_sum=result.completeness_sum,
        completeness_residual=result.completeness_residual,
    )
