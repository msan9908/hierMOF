"""Softmax classification losses and inference helpers."""

import math

import jax
import jax.numpy as jnp


def validate_classification_head(head):
    """Accept the softmax marker in existing configs, but never reinterpret old heads."""
    if head != "softmax":
        raise ValueError(
            f"Unsupported classification_head={head!r}. Only softmax is supported. "
            "Use the original training code for historical non-softmax checkpoints."
        )
    return head


def classification_predictions(logits, head="softmax"):
    validate_classification_head(head)
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)


def classification_probabilities(logits, head="softmax"):
    validate_classification_head(head)
    return jax.nn.softmax(logits, axis=-1)


def validate_label_smoothing(value, task_type="classification", head="softmax"):
    validate_classification_head(head)
    if not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError("Label smoothing must be finite and in [0, 1)")
    if value and task_type != "classification":
        raise ValueError("Label smoothing requires softmax classification")
    return float(value)


def validate_class_weight_power(value, method="balanced"):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Class-weight power must be finite and in [0, 1]")
    if method == "none" and value != 1:
        raise ValueError("A custom class-weight power requires class_balance=balanced")
    if method == "balanced_softmax" and value != 1:
        raise ValueError("Balanced Softmax uses raw training counts, not class-weight powers")
    return float(value)


def classification_example_losses(logits, labels, head="softmax", class_weights=None,
                                  label_smoothing=0.0, class_counts=None):
    validate_classification_head(head)
    validate_label_smoothing(label_smoothing, head=head)
    if class_counts is not None:
        if class_weights is not None:
            raise ValueError("Balanced Softmax requires a softmax head without extra class weights")
        if class_counts.ndim != 1 or class_counts.shape[0] != logits.shape[-1]:
            raise ValueError("Balanced Softmax requires one training count per class")
        # Training-only logit adjustment. Predictions always use the raw logits.
        logits = logits + jnp.log(class_counts)
    labels = labels.astype(jnp.int32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    losses = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1)[..., 0]
    if label_smoothing:
        losses = (1 - label_smoothing) * losses - label_smoothing * jnp.mean(log_probs, axis=-1)
    if class_weights is not None:
        losses = losses * class_weights[labels]
    return losses
