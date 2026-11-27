from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, NamedTuple, Sequence

import jax.numpy as jnp
import numpy as np


@dataclass
class MotifMaskingResult:
    prediction: jnp.ndarray
    counterfactual_prediction: jnp.ndarray
    prediction_change: jnp.ndarray
    n_masked_atoms: int
    n_masked_tokens: int


class BatchedMotifMaskingResult(NamedTuple):
    prediction: jnp.ndarray
    counterfactual_prediction: jnp.ndarray
    prediction_change: jnp.ndarray
    n_masked_atoms: tuple[int, ...]
    n_masked_tokens: tuple[int, ...]


def motif_substructure_masking_batched(
    predict_batch_fn: Callable[[Mapping[str, jnp.ndarray]], jnp.ndarray],
    batch: Mapping[str, jnp.ndarray],
    motif_token_index_groups: Sequence[Sequence[int]],
    prediction: jnp.ndarray | None = None,
) -> BatchedMotifMaskingResult:
    """Evaluate several independently masked motifs in one model batch."""
    required = {
        "h",
        "type_id",
        "token_mask",
        "atom_mask",
        "atom_token_idx",
    }
    missing = sorted(required - set(batch))
    if missing:
        raise ValueError(f"Motif masking batch is missing fields: {missing}")

    type_id = np.asarray(batch["type_id"])
    token_mask = np.asarray(batch["token_mask"])
    atom_mask = np.asarray(batch["atom_mask"])
    atom_token_idx = np.asarray(batch["atom_token_idx"])
    if type_id.shape[0] != 1:
        raise ValueError("Motif masking currently requires an input batch size of 1")
    if not motif_token_index_groups:
        raise ValueError("No motif token groups were provided")

    normalized_groups = []
    atom_groups = []
    for raw_group in motif_token_index_groups:
        token_indices = sorted({int(index) for index in raw_group})
        if not token_indices:
            raise ValueError("No motif token indices were provided")
        if token_indices[0] < 0 or token_indices[-1] >= type_id.shape[1]:
            raise IndexError(
                f"Motif token indices {token_indices} exceed token width "
                f"{type_id.shape[1]}"
            )
        if any(type_id[0, index] != 0 for index in token_indices):
            raise ValueError("Motif masking can only be applied to motif tokens")
        if any(token_mask[0, index] <= 0 for index in token_indices):
            raise ValueError("Motif masking selected a padded or inactive token")

        selected_atoms = (atom_mask[0] > 0) & np.isin(
            atom_token_idx[0],
            np.asarray(token_indices, dtype=np.int32),
        )
        atom_indices = np.flatnonzero(selected_atoms).tolist()
        if not atom_indices:
            raise ValueError("Selected motif tokens have no assigned physical atoms")
        normalized_groups.append(token_indices)
        atom_groups.append(atom_indices)

    group_count = len(normalized_groups)
    counterfactual = {}
    for name, value in batch.items():
        array = jnp.asarray(value)
        if array.ndim == 0:
            counterfactual[name] = array
        elif array.shape[0] == 1:
            counterfactual[name] = jnp.repeat(array, group_count, axis=0)
        else:
            raise ValueError(
                f"Batch field {name!r} has leading size {array.shape[0]}, expected 1"
            )

    for row, (token_indices, atom_indices) in enumerate(
        zip(normalized_groups, atom_groups)
    ):
        counterfactual["h"] = counterfactual["h"].at[
            row, token_indices, :
        ].set(0)
        counterfactual["token_mask"] = counterfactual["token_mask"].at[
            row, token_indices
        ].set(0)
        counterfactual["atom_mask"] = counterfactual["atom_mask"].at[
            row, atom_indices
        ].set(0)
        counterfactual["atom_token_idx"] = counterfactual["atom_token_idx"].at[
            row, atom_indices
        ].set(-1)

    if prediction is None:
        prediction = jnp.asarray(predict_batch_fn(batch)).squeeze()
    else:
        prediction = jnp.asarray(prediction).squeeze()
    counterfactual_prediction = jnp.asarray(
        predict_batch_fn(counterfactual)
    ).reshape(-1)
    if counterfactual_prediction.shape[0] != group_count:
        raise ValueError(
            "The model returned "
            f"{counterfactual_prediction.shape[0]} predictions for "
            f"{group_count} motif counterfactuals"
        )

    return BatchedMotifMaskingResult(
        prediction=prediction,
        counterfactual_prediction=counterfactual_prediction,
        prediction_change=prediction - counterfactual_prediction,
        n_masked_atoms=tuple(len(indices) for indices in atom_groups),
        n_masked_tokens=tuple(len(indices) for indices in normalized_groups),
    )


def motif_substructure_masking(
    predict_batch_fn: Callable[[Mapping[str, jnp.ndarray]], jnp.ndarray],
    batch: Mapping[str, jnp.ndarray],
    motif_token_indices: Sequence[int],
    prediction: jnp.ndarray | None = None,
) -> MotifMaskingResult:
    """Mask one chemical motif and all of its periodic copies.

    The selected motif tokens and every physical atom assigned to them are
    removed through their model masks. Other motifs, parent linker tokens,
    inorganic nodes, and the lattice are retained. The score convention is
    ``prediction - masked_prediction``.
    """
    required = {
        "h",
        "type_id",
        "token_mask",
        "atom_mask",
        "atom_token_idx",
    }
    missing = sorted(required - set(batch))
    if missing:
        raise ValueError(f"Motif masking batch is missing fields: {missing}")

    type_id = np.asarray(batch["type_id"])
    token_mask = np.asarray(batch["token_mask"])
    atom_mask = np.asarray(batch["atom_mask"])
    atom_token_idx = np.asarray(batch["atom_token_idx"])
    if type_id.shape[0] != 1:
        raise ValueError("Motif masking currently requires batch size 1")

    token_indices = sorted({int(index) for index in motif_token_indices})
    if not token_indices:
        raise ValueError("No motif token indices were provided")
    if token_indices[0] < 0 or token_indices[-1] >= type_id.shape[1]:
        raise IndexError(
            f"Motif token indices {token_indices} exceed token width {type_id.shape[1]}"
        )
    if any(type_id[0, index] != 0 for index in token_indices):
        raise ValueError("Motif masking can only be applied to motif tokens")
    if any(token_mask[0, index] <= 0 for index in token_indices):
        raise ValueError("Motif masking selected a padded or inactive token")

    selected_atoms = (atom_mask[0] > 0) & np.isin(
        atom_token_idx[0],
        np.asarray(token_indices, dtype=np.int32),
    )
    n_masked_atoms = int(np.sum(selected_atoms))
    if n_masked_atoms == 0:
        raise ValueError("Selected motif tokens have no assigned physical atoms")

    counterfactual = dict(batch)
    counterfactual["h"] = batch["h"].at[0, token_indices, :].set(0)
    counterfactual["token_mask"] = batch["token_mask"].at[
        0, token_indices
    ].set(0)
    atom_indices = np.flatnonzero(selected_atoms).tolist()
    counterfactual["atom_mask"] = batch["atom_mask"].at[0, atom_indices].set(0)
    counterfactual["atom_token_idx"] = batch["atom_token_idx"].at[
        0, atom_indices
    ].set(-1)

    if prediction is None:
        prediction = jnp.asarray(predict_batch_fn(batch)).squeeze()
    else:
        prediction = jnp.asarray(prediction).squeeze()
    counterfactual_prediction = jnp.asarray(
        predict_batch_fn(counterfactual)
    ).squeeze()

    return MotifMaskingResult(
        prediction=prediction,
        counterfactual_prediction=counterfactual_prediction,
        prediction_change=prediction - counterfactual_prediction,
        n_masked_atoms=n_masked_atoms,
        n_masked_tokens=len(token_indices),
    )
