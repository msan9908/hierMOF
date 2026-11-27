import os
import inspect
import json
import gzip
import hashlib
import time
import pickle
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read

import jax
import jax.numpy as jnp
import optax
from flax import serialization, struct
from flax.core import freeze
from flax.training import train_state
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.metrics import f1_score, confusion_matrix, balanced_accuracy_score
from MOFMOD.normalization import DEFAULT_NORMALIZATION, saved_normalization, validate_normalization
from MOFMOD.classification import (
    classification_example_losses, classification_predictions,
    classification_probabilities, validate_classification_head,
    validate_label_smoothing, validate_class_weight_power,
)

def get_model_class(model_name):
    name = model_name.lower()
    if name in ("atom_cgcnn", "atom_alignn"):
        from MOFMOD.atom_training import get_model_class as get_atomic_model_class
        return get_atomic_model_class(name)

    if name in ["cgcnn", "mof_cgcnn", "graph_cgcnn"]:
        from MOFMOD.GraphCGCNN import MOF_CGCNN_Model
        return MOF_CGCNN_Model

    if name in ["hier_cgcnn_full_3body", "hier_full_3body", "cgcnn_hier_full_3body"]:
        from MOFMOD.GraphHierCGCNNFull3Body import MOF_HierCGCNN_Full3Body_Model
        return MOF_HierCGCNN_Full3Body_Model

    if name in ["hier_alignn", "mofmod_alignn", "alignn_hier"]:
        from MOFMOD.GraphHierALIGNN import MOF_HierALIGNN_Model
        return MOF_HierALIGNN_Model

    raise ValueError(
        f"Unknown model_name={model_name}. "
        "Use one of: cgcnn, hier_cgcnn_full_3body, hier_alignn, "
        "atom_cgcnn, atom_alignn."
    )


def training_schedule_settings(steps_per_epoch, epochs, warmup_epochs=None, end_lr_scale=0.05):
    if not np.isfinite(end_lr_scale) or not 0 <= end_lr_scale <= 1:
        raise ValueError("end_lr_scale must be finite and between zero and one")
    if warmup_epochs is not None and (not np.isfinite(warmup_epochs) or not 0 <= warmup_epochs < epochs):
        raise ValueError("warmup_epochs must be finite, nonnegative and shorter than training")
    total = max(steps_per_epoch * epochs, 1)
    warmup = (max(int(0.05 * total), 1) if warmup_epochs is None
              else int(steps_per_epoch * warmup_epochs))
    if warmup >= total:
        raise ValueError("Learning-rate warmup must be shorter than the total schedule")
    return total, warmup
    
from MOFMOD.optimizers import create_optimizer
from MOFMOD.checkpoints import (
    save_model,
    load_model,
    save_checkpoint,
    load_checkpoint
    )
from MOFMOD.latents import (
    parse_segmented_frame,
    attach_type_latents,
    match_fg_to_motifs,
    encoded_mof_to_example,
)


class TrainState(train_state.TrainState):
    batch_stats: Any = None
    head_only: bool = struct.field(pytree_node=False, default=False)
    freeze_features: bool = struct.field(pytree_node=False, default=False)
    classification_head: str = struct.field(pytree_node=False, default="softmax")
    label_smoothing: float = struct.field(pytree_node=False, default=0.0)


TRAINING_CHECKPOINT_VERSION = 1
TRAINING_CHECKPOINT_NAME = "training_state.ckpt"


def save_model_statistics(params, batch_stats, save_dir):
    """Publish the matching best weights and moments in one atomic inference file."""
    if batch_stats is None:
        return
    path = os.path.join(os.fspath(save_dir), "best_model_state.msgpack")
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            handle.write(serialization.to_bytes({"params": params, "batch_stats": batch_stats}))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_best_model_state(state, model_dir):
    """Never reconstruct running moments from evaluation inputs or default zeros."""
    if state.batch_stats is not None:
        path = Path(model_dir) / "best_model_state.msgpack"
        if not path.is_file():
            raise FileNotFoundError(f"Running-statistics BatchNorm requires {path}")
        template = {"params": state.params, "batch_stats": state.batch_stats}
        restored = serialization.from_bytes(template, path.read_bytes())
        return state.replace(**restored)
    path = Path(model_dir) / "best_model.msgpack"
    return state.replace(params=serialization.from_bytes(state.params, path.read_bytes()))


def validate_training_restart_request(save_dir, *, resume):
    """Fail fast on missing resumes or accidental checkpoint overwrites."""
    checkpoint_path = os.path.join(os.fspath(save_dir), TRAINING_CHECKPOINT_NAME)
    checkpoint_exists = os.path.isfile(checkpoint_path)
    if resume and not checkpoint_exists:
        raise FileNotFoundError(
            "Cannot resume because no epoch checkpoint exists: "
            f"{checkpoint_path}. A best_model.msgpack alone is not an exact "
            "training checkpoint."
        )
    if not resume and checkpoint_exists:
        raise FileExistsError(
            f"Refusing to overwrite restart checkpoint {checkpoint_path}. "
            "Pass --resume to continue this run or choose a new --save-dir."
        )
    return checkpoint_path


def _host_state_dict(value):
    state_dict = serialization.to_state_dict(value)
    return jax.tree_util.tree_map(
        lambda item: np.asarray(jax.device_get(item))
        if hasattr(item, "shape")
        else item,
        state_dict,
    )


def save_training_state_checkpoint(
    path,
    *,
    state,
    next_epoch,
    rng,
    best_val_loss,
    best_params,
    loss_history,
    run_signature,
    best_batch_stats=None,
    control_state=None,
):
    """Atomically save everything required to continue at an epoch boundary."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "version": TRAINING_CHECKPOINT_VERSION,
        "next_epoch": int(next_epoch),
        "state": _host_state_dict(state),
        "rng": np.asarray(jax.device_get(rng)),
        "best_val_loss": float(best_val_loss),
        "best_params": _host_state_dict(best_params),
        "best_batch_stats": _host_state_dict(best_batch_stats),
        "loss_history": loss_history,
        "run_signature": run_signature,
        "control_state": control_state,
    }
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_training_state_checkpoint(path, *, state_template, expected_signature):
    """Restore an epoch checkpoint after validating its training contract."""
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported training checkpoint version {payload.get('version')!r}; "
            f"expected {TRAINING_CHECKPOINT_VERSION}."
        )
    saved_signature = payload.get("run_signature")
    if "normalization" in expected_signature and isinstance(saved_signature, dict):
        saved_signature = dict(saved_signature)
        saved_signature.setdefault("normalization", "legacy_batch")
    if saved_signature != expected_signature:
        changed = []
        saved_signature = saved_signature or {}
        for key in sorted(set(saved_signature) | set(expected_signature)):
            if saved_signature.get(key) != expected_signature.get(key):
                changed.append(
                    f"{key}: saved={saved_signature.get(key)!r}, "
                    f"current={expected_signature.get(key)!r}"
                )
        raise ValueError(
            "Resume checkpoint does not match the current training run:\n  "
            + "\n  ".join(changed)
        )
    saved_state = dict(payload["state"])
    saved_state.setdefault("batch_stats", None)
    if state_template.batch_stats is not None and saved_state["batch_stats"] is None:
        raise ValueError("Running-statistics BatchNorm checkpoint is missing batch_stats")
    if state_template.batch_stats is not None and payload.get("best_batch_stats") is None:
        raise ValueError("Running-statistics BatchNorm checkpoint is missing best_batch_stats")
    restored_state = serialization.from_state_dict(
        state_template,
        saved_state,
    )
    restored_best_params = serialization.from_state_dict(
        state_template.params,
        payload["best_params"],
    )
    return {
        "state": restored_state,
        "next_epoch": int(payload["next_epoch"]),
        "rng": jnp.asarray(payload["rng"]),
        "best_val_loss": float(payload["best_val_loss"]),
        "best_params": restored_best_params,
        "best_batch_stats": serialization.from_state_dict(
            state_template.batch_stats, payload.get("best_batch_stats"),
        ) if state_template.batch_stats is not None else None,
        "loss_history": payload["loss_history"],
        "control_state": payload.get("control_state"),
    }


def _real_atom_arrays_from_frame(frame):
    symbols = np.asarray(frame.get_chemical_symbols(), dtype=str)
    numbers = np.asarray(frame.get_atomic_numbers(), dtype=np.int32)
    positions = np.asarray(frame.get_positions(), dtype=np.float32)

    normalized_symbols = np.char.upper(np.char.strip(symbols))

    real_mask = (
        (numbers > 0)
        & (normalized_symbols != "X")
    )

    real_indices = np.flatnonzero(real_mask).astype(np.int32)

    atom_z = numbers[real_indices]
    atom_pos = positions[real_indices]

    if np.any(atom_z <= 0):
        raise ValueError("Pseudo-atoms remain after physical-atom filtering.")

    return atom_z, atom_pos, real_indices


def _fgs_by_parent_linker(encoded_mof):
    by_parent = {}
    for fg in encoded_mof.fg_instances:
        parent = getattr(fg, "parent_linker_fragment_inst_id", None)
        if parent is None:
            continue
        by_parent.setdefault(int(parent), []).append(fg)

    for parent in by_parent:
        by_parent[parent] = sorted(
            by_parent[parent],
            key=lambda x: (int(getattr(x, "fg_inst_id", 0)), int(getattr(x, "fg_type_id", 0))),
        )

    return by_parent

def _matched_motifs(linker):
    """Return matched motif attachments in deterministic FG-instance order."""
    return sorted(
        [
            motif
            for motif in (getattr(linker, "motifs", None) or [])
            if getattr(motif, "fg_inst_id", None) is not None
        ],
        key=lambda motif: (
            int(motif.fg_inst_id),
            int(getattr(motif, "motif_id", 0)),
        ),
    )


def _motif_instance_ids_in_token_order(encoded_mof):
    """Return motif/FG instance IDs in exactly the order used to create tokens."""
    fgs_by_parent = _fgs_by_parent_linker(encoded_mof)
    motif_instance_ids = []

    for linker in encoded_mof.linker_instances:
        matched = _matched_motifs(linker)
        if matched:
            motif_instance_ids.extend(int(motif.fg_inst_id) for motif in matched)
        else:
            motif_instance_ids.extend(
                int(fg.fg_inst_id)
                for fg in fgs_by_parent.get(int(linker.fragment_inst_id), [])
            )

    return motif_instance_ids


def _build_token_instance_maps(encoded_mof, ex):
    """Map segmentation instance IDs to token indices using the exact token order."""
    type_id = np.asarray(ex["type"], dtype=np.int32)
    motif_token_indices = np.flatnonzero(type_id == 0)
    linker_token_indices = np.flatnonzero(type_id == 1)
    node_token_indices = np.flatnonzero(type_id == 2)

    motif_instance_ids = _motif_instance_ids_in_token_order(encoded_mof)
    linker_instance_ids = [
        int(linker.fragment_inst_id)
        for linker in encoded_mof.linker_instances
    ]
    node_instance_ids = [
        int(node.fragment_inst_id)
        for node in encoded_mof.node_instances
    ]

    if len(motif_instance_ids) != len(motif_token_indices):
        raise ValueError(
            "Motif instance/token mismatch: "
            f"{len(motif_instance_ids)} instances vs "
            f"{len(motif_token_indices)} tokens"
        )
    if len(linker_instance_ids) != len(linker_token_indices):
        raise ValueError(
            "Linker instance/token mismatch: "
            f"{len(linker_instance_ids)} instances vs "
            f"{len(linker_token_indices)} tokens"
        )
    if len(node_instance_ids) != len(node_token_indices):
        raise ValueError(
            "Node instance/token mismatch: "
            f"{len(node_instance_ids)} instances vs "
            f"{len(node_token_indices)} tokens"
        )

    motif_map = {
        inst_id: int(token_idx)
        for inst_id, token_idx in zip(motif_instance_ids, motif_token_indices)
    }
    linker_map = {
        inst_id: int(token_idx)
        for inst_id, token_idx in zip(linker_instance_ids, linker_token_indices)
    }
    node_map = {
        inst_id: int(token_idx)
        for inst_id, token_idx in zip(node_instance_ids, node_token_indices)
    }

    return motif_map, linker_map, node_map

def _build_token_parent_idx(encoded_mof):
    """
    Build token-level parent mapping for motif -> linker pooling.

    Token order is motif tokens, linker tokens, node tokens. For motif tokens,
    token_parent_idx gives the parent linker-token index. For linkers, nodes,
    padding, or unknown parents, it is -1.
    """
    fgs_by_parent = _fgs_by_parent_linker(encoded_mof)

    motif_counts = []
    for linker in encoded_mof.linker_instances:
        matched = _matched_motifs(linker)
        if matched:
            motif_counts.append(len(matched))
        else:
            motif_counts.append(
                len(fgs_by_parent.get(int(linker.fragment_inst_id), []))
            )

    n_motifs = int(sum(motif_counts))
    n_linkers = int(len(encoded_mof.linker_instances))
    n_nodes = int(len(encoded_mof.node_instances))
    total_tokens = n_motifs + n_linkers + n_nodes

    parent_idx = np.full((total_tokens,), -1, dtype=np.int32)

    motif_offset = 0
    linker_offset = n_motifs
    for linker_i, count in enumerate(motif_counts):
        parent = linker_offset + linker_i
        for j in range(count):
            parent_idx[motif_offset + j] = parent
        motif_offset += count

    return parent_idx


def _target_from_meta(meta, target_key="U", task_type="regression", class_map=None):
    if task_type == "classification":
        raw = meta[target_key]
        key = str(raw)
        if class_map is None or key not in class_map:
            raise ValueError(f"Class label {raw!r} not found in class_map")
        return np.asarray(class_map[key], dtype=np.int32), raw

    if target_key == "U":
        y = float(meta[target_key]) * 10000
    elif target_key == "bandgap":
        y = float(meta[target_key]) * 1000
    else:
        y = float(meta[target_key])
    return np.asarray(y, dtype=np.float32), float(y)


def encoded_mof_to_pretrained_example(encoded_mof, target_key="U", task_type="regression", class_map=None):
    """Build pretrained tokens, omitting target fields when target_key is None."""
    motif_feats = []
    motif_pos = []
    linker_feats = []
    linker_pos = []
    node_feats = []
    node_pos = []

    for linker in encoded_mof.linker_instances:
        for motif in _matched_motifs(linker):
            motif_feats.append(np.asarray(motif.latent, dtype=np.float32))
            if getattr(motif, "position", None) is not None:
                motif_pos.append(np.asarray(motif.position, dtype=np.float32))
            else:
                motif_pos.append(np.asarray(linker.com, dtype=np.float32))

    for linker in encoded_mof.linker_instances:
        linker_feats.append(np.asarray(linker.z_linker, dtype=np.float32))
        linker_pos.append(np.asarray(linker.com, dtype=np.float32))

    for node in encoded_mof.node_instances:
        node_feats.append(np.asarray(node.latent, dtype=np.float32))
        node_pos.append(np.asarray(node.com, dtype=np.float32))

    all_feats = motif_feats + linker_feats + node_feats
    if len(all_feats) == 0:
        raise ValueError(f"MOF {encoded_mof.qmof_id} has no tokens")

    max_dim = max(x.shape[0] for x in all_feats)

    def pad(x):
        if x.shape[0] == max_dim:
            return x
        out = np.zeros((max_dim,), dtype=np.float32)
        out[:x.shape[0]] = x
        return out

    motif_feats = [pad(x) for x in motif_feats]
    linker_feats = [pad(x) for x in linker_feats]
    node_feats = [pad(x) for x in node_feats]

    h_list = motif_feats + linker_feats + node_feats
    pos_list = motif_pos + linker_pos + node_pos
    type_list = [0] * len(motif_feats) + [1] * len(linker_feats) + [2] * len(node_feats)

    ex = {
        "h": np.stack(h_list, axis=0).astype(np.float32),
        "pos": np.stack(pos_list, axis=0).astype(np.float32),
        "type": np.asarray(type_list, dtype=np.int32),
        "cell": np.asarray(encoded_mof.lattice, dtype=np.float32),
        "qmof_id": encoded_mof.qmof_id,
        "uses_pretrained_latents": True,
        "task_type": task_type,
        "token_parent_idx": _build_token_parent_idx(encoded_mof),
    }
    if target_key is None:
        return ex
    y, raw_y = _target_from_meta(
        encoded_mof.meta,
        target_key=target_key,
        task_type=task_type,
        class_map=class_map,
    )
    ex["y"] = y
    if task_type == "classification":
        ex["raw_label"] = str(raw_y)
    else:
        ex["raw_y"] = float(raw_y)
    return ex


def encoded_mof_to_embedding_example(encoded_mof, target_key="U", task_type="regression", class_map=None):
    """
    Build token example without pretrained node/linker/HierAE latents.

    The model receives dummy continuous features h plus token_type_value IDs;
    GraphHierCGCNN can then learn motif/linker/node embeddings internally.

    Token order is kept identical to encoded_mof_to_example:
        motif tokens, linker tokens, node tokens.
    """
    h_list = []
    pos_list = []
    type_list = []
    token_type_values = []

    fgs_by_parent = _fgs_by_parent_linker(encoded_mof)

    for linker in encoded_mof.linker_instances:
        for fg in fgs_by_parent.get(int(linker.fragment_inst_id), []):
            h_list.append(np.zeros((1,), dtype=np.float32))
            pos_list.append(np.asarray(fg.com, dtype=np.float32))
            type_list.append(0)
            token_type_values.append(int(fg.fg_type_id))

    for linker in encoded_mof.linker_instances:
        h_list.append(np.zeros((1,), dtype=np.float32))
        pos_list.append(np.asarray(linker.com, dtype=np.float32))
        type_list.append(1)
        token_type_values.append(int(linker.linker_type_id))

    for node in encoded_mof.node_instances:
        h_list.append(np.zeros((1,), dtype=np.float32))
        pos_list.append(np.asarray(node.com, dtype=np.float32))
        type_list.append(2)
        token_type_values.append(int(node.node_type_id))

    if len(h_list) == 0:
        raise ValueError(f"MOF {encoded_mof.qmof_id} has no tokens")

    y, raw_y = _target_from_meta(
        encoded_mof.meta,
        target_key=target_key,
        task_type=task_type,
        class_map=class_map,
    )

    ex = {
        "h": np.stack(h_list, axis=0).astype(np.float32),
        "pos": np.stack(pos_list, axis=0).astype(np.float32),
        "type": np.asarray(type_list, dtype=np.int32),
        "token_type_value": np.asarray(token_type_values, dtype=np.int32),
        "y": y,
        "cell": np.asarray(encoded_mof.lattice, dtype=np.float32),
        "qmof_id": encoded_mof.qmof_id,
        "uses_pretrained_latents": False,
        "task_type": task_type,
        "token_parent_idx": _build_token_parent_idx(encoded_mof),
    }
    if task_type == "classification":
        ex["raw_label"] = str(raw_y)
    else:
        ex["raw_y"] = float(raw_y)
    return ex


def _segmentation_atom_token_assignments(frame, encoded_mof, ex):
    """Build physical-atom to motif/linker/node token assignments."""
    atom_z, atom_pos, real_indices = _real_atom_arrays_from_frame(frame)
    arrays = frame.arrays

    fg_inst_id = np.asarray(arrays["fg_inst_id"], dtype=np.int32)[real_indices]
    node_type_id = np.asarray(arrays["node_type_id"], dtype=np.int32)[real_indices]
    linker_type_id = np.asarray(arrays["linker_type_id"], dtype=np.int32)[real_indices]
    fragment_inst_id = np.asarray(
        arrays["fragment_inst_id"], dtype=np.int32
    )[real_indices]

    motif_map, linker_map, node_map = _build_token_instance_maps(
        encoded_mof,
        ex,
    )

    n_atoms = len(atom_z)
    atom_motif_token_idx = np.full(n_atoms, -1, dtype=np.int32)
    atom_linker_token_idx = np.full(n_atoms, -1, dtype=np.int32)
    atom_node_token_idx = np.full(n_atoms, -1, dtype=np.int32)

    for i in range(n_atoms):
        fragment_id = int(fragment_inst_id[i])
        motif_id = int(fg_inst_id[i])

        if int(node_type_id[i]) > 0:
            atom_node_token_idx[i] = node_map.get(fragment_id, -1)
            continue

        if int(linker_type_id[i]) > 0:
            atom_linker_token_idx[i] = linker_map.get(fragment_id, -1)
            if motif_id > 0:
                atom_motif_token_idx[i] = motif_map.get(motif_id, -1)
            continue

        if motif_id > 0:
            atom_motif_token_idx[i] = motif_map.get(motif_id, -1)

    atom_token_idx = np.where(
        atom_node_token_idx >= 0,
        atom_node_token_idx,
        np.where(
            atom_motif_token_idx >= 0,
            atom_motif_token_idx,
            atom_linker_token_idx,
        ),
    ).astype(np.int32)

    return (
        atom_z,
        atom_pos,
        atom_token_idx,
        atom_motif_token_idx,
        atom_linker_token_idx,
        atom_node_token_idx,
    )

def _remap_token_indices_after_filter(old_idx, keep):
    keep = np.asarray(keep, dtype=bool)
    old_idx = np.asarray(old_idx, dtype=np.int32)

    old_to_new = np.full((len(keep),), -1, dtype=np.int32)
    old_to_new[np.where(keep)[0]] = np.arange(np.sum(keep), dtype=np.int32)

    out = np.full_like(old_idx, -1)
    valid = (old_idx >= 0) & (old_idx < len(keep))
    out[valid] = old_to_new[old_idx[valid]]
    return out.astype(np.int32)


def _choose_atom_token_idx_for_mode(ex, token_mode):
    """Choose the atom-token assignment after optional token filtering."""
    node = np.asarray(ex.get("atom_node_token_idx", []), dtype=np.int32)
    motif = np.asarray(ex.get("atom_motif_token_idx", []), dtype=np.int32)
    linker = np.asarray(ex.get("atom_linker_token_idx", []), dtype=np.int32)

    if len(node) == 0:
        return np.asarray(ex.get("atom_token_idx", []), dtype=np.int32)

    if token_mode == "node_linker":
        return np.where(node >= 0, node, linker).astype(np.int32)

    # node_motif and node_motif_linker/full both use motif for linker atoms.
    return np.where(
        node >= 0,
        node,
        np.where(motif >= 0, motif, linker),
    ).astype(np.int32)


def prepare_frame_motif_rows(frame, motif_row_field):
    """Expose one explicit motif-row array under the canonical parser name.

    ``source_motif_id`` is accepted only when requested explicitly. It is the
    native row in the source processed-linker catalog, not a guessed mapping.
    Combined-ID datasets must carry the remapped ``motif_row_id`` array.
    """
    valid_fields = {"motif_row_id", "source_motif_id"}
    if motif_row_field not in valid_fields:
        raise ValueError(
            f"Unknown motif_row_field={motif_row_field!r}; expected one of "
            f"{sorted(valid_fields)}"
        )
    if motif_row_field not in frame.arrays:
        frame_name = frame.info.get(
            "qmof_id",
            frame.info.get("mof_id", "unknown_mof"),
        )
        available_row_fields = sorted(
            name
            for name in ("motif_row_id", "source_motif_id")
            if name in frame.arrays
        )
        raise KeyError(
            f"{frame_name}: required motif-row array {motif_row_field!r} is "
            f"missing; available explicit motif-row arrays: "
            f"{available_row_fields}. Select the intended array with "
            "--motif-row-field; no automatic fallback is permitted"
        )

    type_id_space = str(frame.info.get("type_id_space", "")).lower()
    if motif_row_field == "source_motif_id" and type_id_space.startswith("combined"):
        raise ValueError(
            "source_motif_id cannot be used with a combined-ID extxyz; use "
            "its remapped motif_row_id array"
        )

    selected_rows = np.asarray(frame.arrays[motif_row_field], dtype=np.int32)
    prepared = frame.copy()
    if "motif_row_id" in prepared.arrays:
        if motif_row_field == "source_motif_id":
            existing_rows = np.asarray(prepared.arrays["motif_row_id"], dtype=np.int32)
            if not np.array_equal(existing_rows, selected_rows):
                raise ValueError(
                    "Both source_motif_id and motif_row_id exist but differ; "
                    "refusing to replace the final encoder-row mapping"
                )
        prepared.set_array("motif_row_id", selected_rows)
    else:
        prepared.new_array("motif_row_id", selected_rows)
    return prepared


def _filter_frames_with_target(frames, target_key):
    indexed_frames = []
    missing_target_frames = []
    for frame_index, frame in enumerate(frames):
        frame_id = frame.info.get(
            "qmof_id",
            frame.info.get(
                "mof_id",
                frame.info.get("name", f"frame_{frame_index}"),
            ),
        )
        if target_key not in frame.info:
            missing_target_frames.append((frame_index, str(frame_id)))
        else:
            indexed_frames.append((frame_index, frame))

    if missing_target_frames:
        print(
            "WARNING: target filtering excluded "
            f"{len(missing_target_frames)}/{len(frames)} MOFs because label "
            f"{target_key!r} is missing."
        )
        for frame_index, frame_id in missing_target_frames[:20]:
            print(f"  missing label at frame {frame_index}: {frame_id}")
        if len(missing_target_frames) > 20:
            print(f"  ... and {len(missing_target_frames) - 20} more")

    if not indexed_frames:
        raise ValueError(
            f"No MOFs contain the required target label {target_key!r}."
        )

    return indexed_frames


def _iter_extxyz_frames(dataset_path):
    """Parse sequential frames without ASE's whole-file index and gzip seeks."""
    path = Path(dataset_path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        header = handle.readline()
        frame_index = 0
        while header:
            if not header.strip():
                header = handle.readline()
                continue
            try:
                atom_count = int(header.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid extxyz atom count at frame {frame_index}: {header.strip()!r}"
                ) from exc
            comment = handle.readline()
            atom_lines = [handle.readline() for _ in range(atom_count)]
            if not comment or any(not line for line in atom_lines):
                raise ValueError(f"Truncated extxyz frame {frame_index} in {path}")
            following = handle.readline()
            vector_lines = []
            while following.lstrip().startswith("VEC"):
                vector_lines.append(following)
                following = handle.readline()
            frame_text = header + comment + "".join(atom_lines + vector_lines)
            yield read(StringIO(frame_text), index=0, format="extxyz")
            frame_index += 1
            header = following


def _iter_frames_with_target(frames, target_key):
    total = 0
    matched = 0
    missing = []
    for frame_index, frame in enumerate(frames):
        total += 1
        if target_key in frame.info:
            matched += 1
            yield frame_index, frame
        else:
            frame_id = frame.info.get(
                "qmof_id", frame.info.get("mof_id", frame.info.get("name", f"frame_{frame_index}"))
            )
            if len(missing) < 20:
                missing.append((frame_index, str(frame_id)))
        if total % 2000 == 0:
            print(f"Parsed {total} extxyz frames; retained {matched} with {target_key}.", flush=True)
    if total != matched:
        print(
            f"WARNING: target filtering excluded {total - matched}/{total} MOFs "
            f"because label {target_key!r} is missing.",
            flush=True,
        )
        for frame_index, frame_id in missing:
            print(f"  missing label at frame {frame_index}: {frame_id}")
        if total - matched > len(missing):
            print(f"  ... and {total - matched - len(missing)} more")
    if not matched:
        raise ValueError(f"No MOFs contain the required target label {target_key!r}.")


def load_extxyz_dataset_with_latents(
    dataset_path,
    node_latent_lib,
    linker_latent_lib,
    fg_type_map,
    target_key="U",
    token_mode="node_motif_linker",
    task_type="regression",
    num_classes=None,
    motif_row_field="motif_row_id",
):
    """Load strict mapped examples, or label-free regression inputs with target_key=None."""
    print(f"Streaming extxyz frames from {dataset_path}", flush=True)
    frames = _iter_extxyz_frames(dataset_path)
    if target_key is None:
        if task_type != "regression" or node_latent_lib is None or linker_latent_lib is None:
            raise ValueError("Label-free loading requires regression with both frozen latent libraries")
        indexed_frames = enumerate(frames)
    elif task_type == "classification":
        indexed_frames = _filter_frames_with_target(list(frames), target_key)
    else:
        indexed_frames = _iter_frames_with_target(frames, target_key)

    dataset = []
    partial_assignment_structures = 0
    partial_assignment_atoms = 0
    class_info = None
    class_map = None
    if task_type == "classification":
        raw_labels = [
            str(frame.info[target_key])
            for _, frame in indexed_frames
        ]
        unique_labels = sorted(set(raw_labels))
        class_map = {label: i for i, label in enumerate(unique_labels)}
        if num_classes is not None and int(num_classes) != len(class_map):
            raise ValueError(
                f"num_classes={num_classes} but found {len(class_map)} classes in target {target_key}."
            )
        class_info = {
            "class_map": class_map,
            "id_to_class": {int(v): k for k, v in class_map.items()},
            "num_classes": int(len(class_map)),
            "target_key": target_key,
        }
        print("Classification target:")
        print("  target_key:", target_key)
        print("  num_classes:", len(class_map))
        print("  class_map:", class_map)

    use_pretrained_latents = (
        node_latent_lib is not None
        and linker_latent_lib is not None
    )

    if use_pretrained_latents:
        print("Using pretrained node/linker/motif latents.")
        print("Using explicit motif-row array:", motif_row_field)
        if "allow_unmatched" in inspect.signature(match_fg_to_motifs).parameters:
            raise RuntimeError(
                "MOFMOD/latents.py is outdated: its match_fg_to_motifs() "
                "still exposes allow_unmatched and uses heuristic motif "
                "assignment. Install the matching updated MOFMOD/latents.py "
                "with exact motif_row_id mapping; fallback matching is not "
                "permitted."
            )
    else:
        print("No pretrained encoders/latent libraries provided: using learned token embeddings.")

    for i, frame in indexed_frames:
        try:
            parse_frame = (
                prepare_frame_motif_rows(frame, motif_row_field)
                if use_pretrained_latents
                else frame
            )
            parsed = parse_segmented_frame(parse_frame)

            if use_pretrained_latents:
                encoded = attach_type_latents(
                    parsed,
                    node_latent_library=node_latent_lib,
                    linker_latent_library=linker_latent_lib,
                )
                encoded = match_fg_to_motifs(
                    encoded,
                    fg_type_map=fg_type_map,
                )
                ex = encoded_mof_to_pretrained_example(
                    encoded,
                    target_key=target_key,
                    task_type=task_type,
                    class_map=class_map,
                )
            else:
                encoded = parsed
                ex = encoded_mof_to_embedding_example(
                    encoded,
                    target_key=target_key,
                    task_type=task_type,
                    class_map=class_map,
                )

            (
                atom_z,
                atom_pos,
                atom_token_idx,
                atom_motif_token_idx,
                atom_linker_token_idx,
                atom_node_token_idx,
            ) = _segmentation_atom_token_assignments(frame, encoded, ex)

            ex["species"] = atom_z
            ex["atom_z"] = atom_z
            ex["atom_pos"] = atom_pos
            ex["atom_token_idx"] = atom_token_idx
            ex["atom_motif_token_idx"] = atom_motif_token_idx
            ex["atom_linker_token_idx"] = atom_linker_token_idx
            ex["atom_node_token_idx"] = atom_node_token_idx

            ex = filter_example_tokens(ex, token_mode=token_mode)

            final_atom_token_idx = np.asarray(
                ex.get("atom_token_idx", []), dtype=np.int32
            )
            final_atom_z = np.asarray(ex.get("atom_z", []), dtype=np.int32)

            if len(final_atom_token_idx) != len(final_atom_z):
                raise ValueError(
                    "atom_token_idx/atom_z length mismatch: "
                    f"{len(final_atom_token_idx)} vs {len(final_atom_z)}"
                )

            if len(final_atom_z) == 0:
                raise ValueError("MOF contains no physical atoms after filtering")

            unassigned_atom_count = int(np.sum(final_atom_token_idx < 0))
            allow_unassigned = bool(
                ex.get("_allow_unassigned_atom_tokens", False)
            )
            if unassigned_atom_count > 0 and not allow_unassigned:
                assigned = int(np.sum(final_atom_token_idx >= 0))
                total = int(len(final_atom_z))
                qmof_id = frame.info.get(
                    "qmof_id",
                    frame.info.get("mof_id", f"frame_{i}"),
                )
                raise ValueError(
                    f"{qmof_id}: atom-token assignment incomplete "
                    f"({assigned}/{total} physical atoms assigned, "
                    f"token_mode={token_mode})"
                )
            if unassigned_atom_count > 0:
                partial_assignment_structures += 1
                partial_assignment_atoms += unassigned_atom_count

            dataset.append(ex)

        except Exception as exc:
            qmof_id = frame.info.get(
                "qmof_id",
                frame.info.get("mof_id", f"frame_{i}"),
            )
            raise RuntimeError(
                f"Failed to load MOF {qmof_id!r} at frame {i}; strict dataset "
                "loading does not skip invalid or incompletely mapped frames."
            ) from exc

    print("dataset size:", len(dataset))
    if partial_assignment_structures:
        print(
            "Node-motif ablation: retained "
            f"{partial_assignment_atoms} non-motif linker atoms without a "
            "cross-level token assignment across "
            f"{partial_assignment_structures} structures. These atoms remain "
            "active in the atom graph."
        )
    return dataset, class_info

def pbc_recenter_positions_np(pos, cell, type_id=None):
    """
    Convert Cartesian COM positions into a locally unwrapped coordinate frame
    using minimum-image convention around a reference point.

    pos:     (N, 3) Cartesian coordinates
    cell:    (3, 3) ASE cell matrix
    type_id: (N,) token type, where 1=linker, 2=node
    """
    pos = np.asarray(pos, dtype=np.float32)
    cell = np.asarray(cell, dtype=np.float32)

    inv_cell = np.linalg.inv(cell)

    # Cartesian -> fractional
    frac = pos @ inv_cell

    # Use linker/node COMs as reference if available
    if type_id is not None:
        type_id = np.asarray(type_id)
        ref_mask = (type_id == 1) | (type_id == 2)
        if np.any(ref_mask):
            ref_frac = frac[ref_mask].mean(axis=0)
        else:
            ref_frac = frac.mean(axis=0)
    else:
        ref_frac = frac.mean(axis=0)

    # Minimum-image displacement from reference
    dfrac = frac - ref_frac
    dfrac = dfrac - np.round(dfrac)

    # Back to Cartesian local coordinates
    return dfrac @ cell


def collate_mofs(mof_list, max_tokens=256, max_atoms=None, include_atoms=False,
                 include_targets=True):
    """Pad hierarchical inputs, optionally omitting targets for strict label-free inference."""
    batch_size = len(mof_list)
    feat_dim = int(mof_list[0]["h"].shape[1])
    task_type = mof_list[0].get("task_type", "regression")

    h_batch = np.zeros((batch_size, max_tokens, feat_dim), dtype=np.float32)
    pos_batch = np.zeros((batch_size, max_tokens, 3), dtype=np.float32)
    type_batch = np.zeros((batch_size, max_tokens), dtype=np.int32)
    token_type_value_batch = np.zeros((batch_size, max_tokens), dtype=np.int32)
    has_token_type_value = "token_type_value" in mof_list[0]
    token_parent_idx_batch = np.full((batch_size, max_tokens), -1, dtype=np.int32)
    has_token_parent_idx = "token_parent_idx" in mof_list[0]
    mask_batch = np.zeros((batch_size, max_tokens), dtype=np.float32)
    cell_batch = np.zeros((batch_size, 3, 3), dtype=np.float32)

    if include_targets:
        target_dtype = np.int32 if task_type == "classification" else np.float32
        target_batch = np.zeros((batch_size,), dtype=target_dtype)
        target_raw_batch = np.zeros((batch_size,), dtype=np.float32)

    has_atoms = bool(include_atoms) and "atom_z" in mof_list[0]

    if has_atoms:
        if max_atoms is None:
            max_atoms = int(max(ex.get("_max_atoms", len(ex["atom_z"])) for ex in mof_list))

        atom_z_batch = np.zeros((batch_size, max_atoms), dtype=np.int32)
        atom_pos_batch = np.zeros((batch_size, max_atoms, 3), dtype=np.float32)
        atom_mask_batch = np.zeros((batch_size, max_atoms), dtype=np.float32)
        atom_token_idx_batch = np.full((batch_size, max_atoms), -1, dtype=np.int32)

    for i, mof in enumerate(mof_list):
        h = np.asarray(mof["h"], dtype=np.float32)
        pos = np.asarray(mof["pos"], dtype=np.float32)
        type_id = np.asarray(mof["type"], dtype=np.int32)
        cell = np.asarray(mof["cell"], dtype=np.float32)

        pos = pbc_recenter_positions_np(pos, cell, type_id)

        if not include_targets and ("y" in mof or "raw_y" in mof):
            raise ValueError("Label-free batching must not contain target labels")
        if not include_targets and len(h) > max_tokens:
            raise ValueError("Label-free inference forbids token truncation")
        n = min(int(h.shape[0]), max_tokens)
        cell_batch[i] = cell

        h_batch[i, :n] = h[:n]
        pos_batch[i, :n] = pos[:n]
        type_batch[i, :n] = type_id[:n]
        if has_token_type_value:
            token_type_value = np.asarray(mof["token_type_value"], dtype=np.int32)
            token_type_value_batch[i, :n] = token_type_value[:n]
        if has_token_parent_idx:
            token_parent_idx = np.asarray(mof["token_parent_idx"], dtype=np.int32)
            token_parent_idx_batch[i, :n] = token_parent_idx[:n]
            token_parent_idx_batch[i, :n] = np.where(
                token_parent_idx_batch[i, :n] < n,
                token_parent_idx_batch[i, :n],
                -1,
            )
        mask_batch[i, :n] = 1.0

        if not include_targets:
            pass
        elif task_type == "classification":
            target_batch[i] = int(mof["y"])
        else:
            target_batch[i] = float(mof["y"])
            target_raw_batch[i] = float(mof.get("raw_y", mof["y"]))

        if has_atoms:
            atom_z = np.asarray(mof["atom_z"], dtype=np.int32)
            atom_pos = np.asarray(mof["atom_pos"], dtype=np.float32)
            atom_token_idx = np.asarray(mof["atom_token_idx"], dtype=np.int32)

            atom_pos = pbc_recenter_positions_np(atom_pos, cell, type_id=None)

            if len(atom_z) > max_atoms:
                raise ValueError(
                    f"MOF {mof.get('qmof_id', i)!r} has {len(atom_z)} atoms, "
                    f"which exceeds batch max_atoms={max_atoms}. Atom "
                    "truncation is forbidden; filter the complete MOF before "
                    "batching or disable the atom cap."
                )

            na = len(atom_z)
            atom_z_batch[i, :na] = atom_z[:na]
            atom_pos_batch[i, :na] = atom_pos[:na]
            atom_mask_batch[i, :na] = 1.0
            atom_token_idx_batch[i, :na] = atom_token_idx[:na]

            atom_token_idx_batch[i, :na] = np.where(
                atom_token_idx_batch[i, :na] < n,
                atom_token_idx_batch[i, :na],
                -1,
            )

            has_unassigned = np.any(atom_token_idx_batch[i, :na] < 0)
            allow_unassigned = bool(
                mof.get("_allow_unassigned_atom_tokens", False)
            )
            if has_unassigned and not allow_unassigned:
                raise ValueError(
                    "Incomplete atom-token assignment reached collate_mofs. "
                    "Only validated non-motif linker atoms in the node_motif "
                    "ablation may remain unassigned."
                )

    batch = {
        "h": jnp.asarray(h_batch),
        "pos": jnp.asarray(pos_batch),
        "type_id": jnp.asarray(type_batch),
        "cell": jnp.asarray(cell_batch),
        "token_mask": jnp.asarray(mask_batch),
    }
    if include_targets:
        batch["target"] = jnp.asarray(target_batch)
        batch["target_raw"] = jnp.asarray(target_raw_batch)

    if has_token_type_value:
        batch["token_type_value"] = jnp.asarray(token_type_value_batch)

    if has_token_parent_idx:
        batch["token_parent_idx"] = jnp.asarray(token_parent_idx_batch)

    if has_atoms:
        batch.update({
            "atom_z": jnp.asarray(atom_z_batch),
            "atom_pos": jnp.asarray(atom_pos_batch),
            "atom_mask": jnp.asarray(atom_mask_batch),
            "atom_token_idx": jnp.asarray(atom_token_idx_batch),
        })

    return batch

def split_dataset(dataset, train_frac=0.8, val_frac=0.1, seed=0, stratified=False):
    n = len(dataset)
    indices = np.arange(n)

    if stratified:
        from sklearn.model_selection import train_test_split

        labels = np.asarray([int(example["y"]) for example in dataset])
        n_train, n_val = int(train_frac * n), int(val_frac * n)
        train_idx, remaining = train_test_split(
            indices, train_size=n_train, stratify=labels, random_state=seed,
        )
        val_idx, test_idx = train_test_split(
            remaining, train_size=n_val, stratify=labels[remaining], random_state=seed,
        )
        return tuple([dataset[i] for i in selected] for selected in (train_idx, val_idx, test_idx))

    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_dataset = [dataset[i] for i in train_idx]
    val_dataset = [dataset[i] for i in val_idx]
    test_dataset = [dataset[i] for i in test_idx]

    return train_dataset, val_dataset, test_dataset


def split_id_digest(dataset):
    ids = [str(example["qmof_id"]) for example in dataset]
    encoded = json.dumps(ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_split_reference(digests, path, seed, target_key):
    """Fail before training if ordered membership differs from the saved WS24 run."""
    reference = json.loads(Path(path).read_text())
    if (reference.get("seed") != seed or reference.get("target_key") != target_key
            or not digests or reference.get("split_digests") != digests):
        raise ValueError(f"Exact split membership differs from reference: {path}")


def write_split_manifest(save_dir, train, validation, test, digests, *, protocol="recorded_training_split"):
    partitions = {name: [str(example["qmof_id"]) for example in examples]
                  for name, examples in (("train", train), ("validation", validation), ("test", test))}
    ids = [key for values in partitions.values() for key in values]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs or leakage between dataset partitions")
    manifest = {"protocol": protocol, "partitions": partitions, "split_digests": digests}
    path = Path(save_dir) / "split_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Saved split manifest differs from current membership")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(manifest, indent=2))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def select_training_prefix(train_dataset, *, train_fraction=1.0, train_size=None):
    if train_size is not None:
        selected_size = int(train_size)
        if selected_size < 1:
            raise ValueError("train_size must be positive")
        if selected_size > len(train_dataset):
            raise ValueError(
                f"train_size={selected_size} exceeds the available training "
                f"split of {len(train_dataset)} examples"
            )
    else:
        selected_size = max(1, int(np.floor(len(train_dataset) * train_fraction)))
    return train_dataset[:selected_size]


def filter_examples_by_atom_limit(
    dataset,
    max_atoms_cap=None,
    max_atoms_percentile=100,
):
    """Apply an optional atom-count limit without truncating any MOF.

    With the default ``max_atoms_cap=None`` and percentile 100, atom-count
    filtering is disabled and batching uses the largest complete MOF. If a
    cap or sub-100 percentile is explicitly requested, complete examples over
    the resulting limit are removed before the train/validation/test split.
    """
    if not dataset or "atom_z" not in dataset[0]:
        return list(dataset), {
            "enabled": False,
            "limit": None,
            "max_atoms": None,
            "raw_max_atoms": 0,
            "removed": 0,
            "removed_fraction": 0.0,
        }

    if max_atoms_cap is not None and int(max_atoms_cap) <= 0:
        raise ValueError("max_atoms_cap must be a positive integer or None")

    percentile = float(max_atoms_percentile)
    if not 0.0 < percentile <= 100.0:
        raise ValueError("max_atoms_percentile must be in the interval (0, 100]")

    atom_counts = np.asarray(
        [len(example["atom_z"]) for example in dataset],
        dtype=np.int32,
    )
    raw_max_atoms = int(atom_counts.max())

    limits = []
    if max_atoms_cap is not None:
        limits.append(int(max_atoms_cap))
    if percentile < 100.0:
        limits.append(max(1, int(np.percentile(atom_counts, percentile))))

    if not limits:
        return list(dataset), {
            "enabled": False,
            "limit": None,
            "max_atoms": raw_max_atoms,
            "raw_max_atoms": raw_max_atoms,
            "removed": 0,
            "removed_fraction": 0.0,
        }

    atom_limit = min(limits)
    kept = [
        example
        for example, atom_count in zip(dataset, atom_counts)
        if int(atom_count) <= atom_limit
    ]
    removed = len(dataset) - len(kept)
    if not kept:
        raise ValueError(
            f"Atom limit {atom_limit} removed every MOF. Increase or disable "
            "--max-atoms-cap."
        )

    max_atoms = max(len(example["atom_z"]) for example in kept)
    return kept, {
        "enabled": True,
        "limit": int(atom_limit),
        "max_atoms": int(max_atoms),
        "raw_max_atoms": raw_max_atoms,
        "removed": int(removed),
        "removed_fraction": float(removed / len(dataset)),
    }



TOKEN_TYPE_NAMES = {
    0: "motif",
    1: "linker",
    2: "node",
}
PER_TOKEN_TYPE_NORMALIZATION = "per_token_type_per_feature"
LEGACY_GLOBAL_NORMALIZATION = "global_per_feature"


def _validated_token_features(example, feature_dim=None):
    h = np.asarray(example["h"])
    type_id = np.asarray(example["type"], dtype=np.int32)
    mof_id = example.get("qmof_id", "unknown_mof")

    if h.ndim != 2:
        raise ValueError(
            f"{mof_id}: token feature h must be rank 2, got shape {h.shape}"
        )
    if type_id.ndim != 1 or len(type_id) != len(h):
        raise ValueError(
            f"{mof_id}: token type must have one entry per h row; got "
            f"type shape {type_id.shape} and h shape {h.shape}"
        )
    if feature_dim is not None and h.shape[1] != feature_dim:
        raise ValueError(
            f"{mof_id}: inconsistent token feature width {h.shape[1]}; "
            f"expected {feature_dim}"
        )

    unknown_types = sorted(set(type_id.tolist()) - set(TOKEN_TYPE_NAMES))
    if unknown_types:
        raise ValueError(
            f"{mof_id}: unknown token type IDs {unknown_types}; expected "
            f"{sorted(TOKEN_TYPE_NAMES)}"
        )
    return h, type_id


def _fit_per_token_type_normalizer(train_dataset):
    """Fit per-feature moments independently for motif/linker/node tokens."""
    if not train_dataset:
        raise ValueError("Cannot fit token normalization on an empty training split")

    first_h, _ = _validated_token_features(train_dataset[0])
    feature_dim = int(first_h.shape[1])
    n_types = len(TOKEN_TYPE_NAMES)
    sums = np.zeros((n_types, feature_dim), dtype=np.float64)
    sum_squares = np.zeros_like(sums)
    counts = np.zeros(n_types, dtype=np.int64)

    # Accumulate moments without concatenating every token latent in memory.
    for example in train_dataset:
        h, type_id = _validated_token_features(example, feature_dim=feature_dim)
        for token_type in TOKEN_TYPE_NAMES:
            selected = np.asarray(h[type_id == token_type], dtype=np.float64)
            if len(selected) == 0:
                continue
            counts[token_type] += len(selected)
            sums[token_type] += selected.sum(axis=0, dtype=np.float64)
            sum_squares[token_type] += np.square(selected).sum(
                axis=0,
                dtype=np.float64,
            )

    mean = np.zeros_like(sums)
    std = np.ones_like(sums)
    for token_type in TOKEN_TYPE_NAMES:
        count = int(counts[token_type])
        if count == 0:
            continue
        mean[token_type] = sums[token_type] / count
        variance = sum_squares[token_type] / count - np.square(mean[token_type])
        variance = np.maximum(variance, 0.0)
        type_std = np.sqrt(variance)
        # Constant coordinates should stay zero after centering, not be
        # amplified by division through numerical noise.
        std[token_type] = np.where(type_std > 1e-8, type_std, 1.0)

    return mean.astype(np.float32), std.astype(np.float32), counts


def restore_feature_dataset(datasets, model_dir):
    """Apply the checkpoint's saved encoder-input scaling without fitting moments."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    info = dict(config.get("latent_normalization") or {})
    scheme = info.get("scheme", LEGACY_GLOBAL_NORMALIZATION)
    if scheme not in (PER_TOKEN_TYPE_NORMALIZATION, LEGACY_GLOBAL_NORMALIZATION):
        raise ValueError(f"Unsupported saved feature normalization scheme: {scheme}")
    mean = np.load(model_dir / "latent_mean.npy", allow_pickle=False)
    std = np.load(model_dir / "latent_std.npy", allow_pickle=False)
    expected_rows = len(TOKEN_TYPE_NAMES) if scheme == PER_TOKEN_TYPE_NORMALIZATION else 1
    if (mean.ndim != 2 or mean.shape[0] != expected_rows or mean.shape[1] == 0
            or mean.shape != std.shape or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(std)) or np.any(std <= 0)):
        raise ValueError("Invalid saved encoder-input scaling arrays")

    restored = []
    for dataset in datasets:
        normalized = []
        for example in dataset:
            h, kind = _validated_token_features(example, feature_dim=mean.shape[1])
            if scheme == PER_TOKEN_TYPE_NORMALIZATION:
                normalized_h = (h - mean[kind]) / std[kind]
            else:
                normalized_h = (h - mean) / std
            normalized.append({**example, "h": jnp.asarray(normalized_h, dtype=jnp.float32)})
        restored.append(normalized)
    info.setdefault("scheme", scheme)
    info.setdefault("token_counts", {})
    return (*restored, mean, std, info)


def normalize_feature_dataset(
    train_dataset,
    val_dataset,
    test_dataset,
    normalization_scheme=PER_TOKEN_TYPE_NORMALIZATION,
    return_info=False,
):
    """Normalize h using training-only statistics.

    The current scheme treats motif, linker, and node encoder outputs as three
    different latent distributions. The legacy scheme remains available only
    so tools can reconstruct checkpoints trained before this correction.
    """
    allowed_schemes = {
        PER_TOKEN_TYPE_NORMALIZATION,
        LEGACY_GLOBAL_NORMALIZATION,
    }
    if normalization_scheme not in allowed_schemes:
        raise ValueError(
            f"Unknown feature normalization scheme {normalization_scheme!r}; "
            f"expected one of {sorted(allowed_schemes)}"
        )
    if not train_dataset:
        raise ValueError("Cannot fit token normalization on an empty training split")

    if normalization_scheme == PER_TOKEN_TYPE_NORMALIZATION:
        mean, std, counts = _fit_per_token_type_normalizer(train_dataset)

        def _normalize_h(h, type_id, mof_id):
            missing_train_types = sorted(
                token_type
                for token_type in set(type_id.tolist())
                if counts[token_type] == 0
            )
            if missing_train_types:
                names = [TOKEN_TYPE_NAMES[token_type] for token_type in missing_train_types]
                raise ValueError(
                    f"{mof_id}: token types {names} occur outside the training split "
                    "but have no training normalization statistics"
                )
            return (h - mean[type_id]) / std[type_id]

    else:
        all_train_h = np.concatenate(
            [np.asarray(x["h"], dtype=np.float32) for x in train_dataset],
            axis=0,
        )
        mean = all_train_h.mean(axis=0, keepdims=True)
        std = all_train_h.std(axis=0, keepdims=True) + 1e-8
        counts = np.zeros(len(TOKEN_TYPE_NAMES), dtype=np.int64)
        for example in train_dataset:
            _, type_id = _validated_token_features(
                example,
                feature_dim=int(all_train_h.shape[1]),
            )
            counts += np.bincount(type_id, minlength=len(TOKEN_TYPE_NAMES))

        def _normalize_h(h, type_id, mof_id):
            del type_id, mof_id
            return (h - mean) / std

    feature_dim = int(mean.shape[1])

    def _norm(dataset):
        out = []
        for example in dataset:
            h, type_id = _validated_token_features(
                example,
                feature_dim=feature_dim,
            )
            normalized_h = _normalize_h(
                h,
                type_id,
                example.get("qmof_id", "unknown_mof"),
            )
            normalized_example = dict(example)
            normalized_example["h"] = jnp.asarray(
                normalized_h,
                dtype=jnp.float32,
            )
            out.append(normalized_example)
        return out

    result = (
        _norm(train_dataset),
        _norm(val_dataset),
        _norm(test_dataset),
        mean,
        std,
    )
    if not return_info:
        return result

    info = {
        "scheme": normalization_scheme,
        "fit_split": "train",
        "token_type_ids": {
            name: token_type for token_type, name in TOKEN_TYPE_NAMES.items()
        },
        "token_counts": {
            TOKEN_TYPE_NAMES[token_type]: int(counts[token_type])
            for token_type in TOKEN_TYPE_NAMES
        },
        "feature_dim": feature_dim,
        "statistics_shape": list(mean.shape),
    }
    return (*result, info)



# Batching
def data_loader(
    dataset,
    batch_size,
    max_tokens,
    shuffle=True,
    max_atoms=None,
    include_atoms=False,
    shuffle_seed=None,
):
    idx = np.arange(len(dataset))

    if shuffle:
        if shuffle_seed is None:
            np.random.shuffle(idx)
        else:
            np.random.default_rng(int(shuffle_seed)).shuffle(idx)

    for i in range(0, len(dataset), batch_size):
        batch_idx = idx[i:i + batch_size]
        mof_list = [dataset[j] for j in batch_idx]
        yield collate_mofs(
            mof_list,
            max_tokens=max_tokens,
            max_atoms=max_atoms,
            include_atoms=include_atoms,
        )



def make_batches(dataset, batch_size, max_tokens, drop_last=True, max_atoms=None, include_atoms=False):
    n = len(dataset)
    batches = []

    if drop_last:
        end = n - batch_size + 1
        for i in range(0, end, batch_size):
            batch_list = [dataset[j] for j in range(i, i + batch_size)]
            batches.append(collate_mofs(
                batch_list,
                max_tokens=max_tokens,
                max_atoms=max_atoms,
                include_atoms=include_atoms,
            ))
    else:
        for i in range(0, n, batch_size):
            batch_list = [dataset[j] for j in range(i, min(i + batch_size, n))]
            batches.append(collate_mofs(
                batch_list,
                max_tokens=max_tokens,
                max_atoms=max_atoms,
                include_atoms=include_atoms,
            ))

    return batches


def device_put_batches(batches, device=None):
    if device is None:
        device = jax.devices()[0]
    return [jax.device_put(batch, device=device) for batch in batches]


LARGE_DATASET_STREAMING_THRESHOLD = 30_000


def should_stream_dataset_batches(train_dataset, val_dataset, test_dataset):
    dataset_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
    return dataset_size > LARGE_DATASET_STREAMING_THRESHOLD


def stream_device_batches(batches, device=None):
    """Transfer one batch at a time without retaining the full dataset on GPU."""
    if device is None:
        device = jax.devices()[0]
    for batch in batches:
        yield jax.device_put(batch, device=device)

# Model init

def create_train_state(
    rng,
    sample_batch,
    model_config,
    optimizer,
    model_name="cgcnn",
):
    ModelClass = get_model_class(model_name)
    model_config = dict(model_config)
    model_config.pop("drop" + "out", None)
    if model_name.lower() in ("atom_cgcnn", "atom_alignn"):
        from MOFMOD.atom_training import prepare_model_config
        model_config = prepare_model_config(model_name, model_config)

    accepted = set(inspect.signature(ModelClass).parameters)
    if "normalization" in accepted:
        # Historical configs passed directly to this loader must retain their function.
        model_config.setdefault("normalization", "legacy_batch")
        validate_normalization(model_config["normalization"])
    unsupported = sorted(set(model_config) - accepted)
    if unsupported:
        raise ValueError(
            f"Unsupported model arguments for {ModelClass.__name__}: "
            f"{unsupported}. Accepted arguments: {sorted(accepted)}"
        )

    model = ModelClass(**model_config)

    if getattr(model, "requires_atomic_inputs", False) or model_name.lower() in ["hier_cgcnn_full_3body", "hier_full_3body", "cgcnn_hier_full_3body", "hier_alignn", "mofmod_alignn", "alignn_hier"]:
        extra_kwargs = {}
        if "token_type_value" in sample_batch:
            extra_kwargs["token_type_value"] = sample_batch["token_type_value"]
        if "token_parent_idx" in sample_batch:
            extra_kwargs["token_parent_idx"] = sample_batch["token_parent_idx"]

        variables = model.init(
            rng,
            sample_batch["h"],
            sample_batch["pos"],
            sample_batch["cell"],
            sample_batch["type_id"],
            sample_batch["token_mask"],
            sample_batch["atom_z"],
            sample_batch["atom_pos"],
            sample_batch["atom_mask"],
            sample_batch["atom_token_idx"],
            **extra_kwargs,
            train=True,
        )
    else:
        variables = model.init(
            rng,
            sample_batch["h"],
            sample_batch["pos"],
            sample_batch["cell"],
            sample_batch["type_id"],
            sample_batch["token_mask"],
            train=True,
        )

    state = TrainState.create(
        apply_fn=model.apply,
        params=variables["params"],
        tx=optimizer,
        batch_stats=freeze(variables["batch_stats"]) if "batch_stats" in variables else None,
        classification_head=getattr(model, "classification_head", "softmax"),
    )

    return state, model


# Train / eval steps


def apply_model(state_or_apply_fn, params, batch, train, rng=None, axis_name=None,
                batch_stats=None, mutable=False):
    """Apply standard token models or the hierarchical atom+token model."""
    if hasattr(state_or_apply_fn, "apply_fn"):
        apply_fn = state_or_apply_fn.apply_fn
    else:
        apply_fn = state_or_apply_fn

    variables = {"params": params}
    if batch_stats is None:
        batch_stats = getattr(state_or_apply_fn, "batch_stats", None)
    if batch_stats is not None:
        variables["batch_stats"] = batch_stats
    kwargs = {"train": train}
    if rng is not None:
        kwargs["rngs"] = {"dropout": rng}
    if train and getattr(state_or_apply_fn, "head_only", False):
        if getattr(state_or_apply_fn, "freeze_features", False):
            kwargs["train"] = False
        else:
            kwargs["backbone_train"] = False
    if mutable:
        kwargs["mutable"] = ["batch_stats"]
    if axis_name is not None:
        kwargs["axis_name"] = axis_name

    if "atom_z" in batch:
        extra_kwargs = {}
        if "token_type_value" in batch:
            extra_kwargs["token_type_value"] = batch["token_type_value"]
        if "token_parent_idx" in batch:
            extra_kwargs["token_parent_idx"] = batch["token_parent_idx"]

        return apply_fn(
            variables,
            batch["h"],
            batch["pos"],
            batch["cell"],
            batch["type_id"],
            batch["token_mask"],
            batch["atom_z"],
            batch["atom_pos"],
            batch["atom_mask"],
            batch["atom_token_idx"],
            **extra_kwargs,
            **kwargs,
        )

    return apply_fn(
        variables,
        batch["h"],
        batch["pos"],
        batch["cell"],
        batch["type_id"],
        batch["token_mask"],
        **kwargs,
    )



def mse_loss_fn(preds, batch):
    loss = jnp.mean((preds - batch["target"]) ** 2)
    return loss, {"loss_total": loss, "preds": preds}


def fit_class_balancing(train_dataset, num_classes, method="none", classification_head="softmax",
                        power=1.0):
    """Fit loss weights or Balanced Softmax counts using training labels only."""
    validate_classification_head(classification_head)
    if method not in ("none", "balanced", "balanced_softmax"):
        raise ValueError(f"Unknown class balancing method: {method}")
    power = validate_class_weight_power(power, method)
    if method == "none":
        return None
    if not train_dataset or num_classes is None or int(num_classes) < 2:
        raise ValueError("Class balancing requires a nonempty multiclass training set")
    labels = np.asarray([example["y"] for example in train_dataset])
    if (not np.all(np.isfinite(labels)) or np.any(labels != np.floor(labels))
            or np.any(labels < 0) or np.any(labels >= int(num_classes))):
        raise ValueError("Class balancing requires encoded labels in 0..num_classes-1")
    counts = np.bincount(labels.astype(np.int32), minlength=int(num_classes))
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training split for balanced loss")
    if method == "balanced_softmax":
        return {
            "method": method,
            "fit_split": "train",
            "class_counts": counts.tolist(),
            "class_weights": None,
            "reduction": "mean_of_examples",
            "training_loss": "cross_entropy_logits_plus_log_training_counts",
            "evaluation_loss": "unweighted_cross_entropy",
            "prediction_logits": "unadjusted",
        }
    weights = (len(labels) / (int(num_classes) * counts)).astype(np.float32)
    if power != 1:
        weights = counts.astype(np.float64) ** -power
        weights /= np.dot(counts, weights) / len(labels)
        weights = weights.astype(np.float32)
    info = {
        "method": method,
        "fit_split": "train",
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
        "reduction": "mean_of_weighted_examples",
        "evaluation_loss": "unweighted_cross_entropy",
    }
    if power != 1:
        info["power"] = power
    return info


def classification_loss_fn(logits, batch, class_weights=None, classification_head="softmax",
                           label_smoothing=0.0, class_counts=None):
    labels = batch["target"].astype(jnp.int32)
    per_example = classification_example_losses(logits, labels, classification_head, class_weights,
                                                label_smoothing, class_counts)
    loss = jnp.mean(per_example)
    pred_class = classification_predictions(logits, classification_head)
    accuracy = jnp.mean((pred_class == labels).astype(jnp.float32))
    return loss, {
        "loss_total": loss,
        "cross_entropy": loss,
        "accuracy": accuracy,
        "preds": pred_class,
    }


def apply_optimizer_step(state, grads):
    if not state.head_only:
        return state.apply_gradients(grads=grads)
    if "fc_out" not in state.params:
        raise ValueError("Head-only training requires an fc_out classification layer")

    def head_values(tree):
        return jax.tree_util.tree_map_with_path(
            lambda path, value: value if path[0].key == "fc_out" else jnp.zeros_like(value), tree,
        )

    updates, opt_state = state.tx.update(head_values(grads), state.opt_state, state.params)
    # Mask updates as well as gradients so AdamW cannot decay frozen weights.
    params = optax.apply_updates(state.params, head_values(updates))
    return state.replace(step=state.step + 1, params=params, opt_state=opt_state)


def calibrate_batch_statistics(state, train_dataset, batch_size, max_tokens, *, max_atoms=None,
                               include_atoms=False, seed=0):
    if state.batch_stats is None:
        raise ValueError("BatchNorm calibration requires running-statistics normalization")
    batches = 0
    for batch in data_loader(train_dataset, batch_size, max_tokens, shuffle=False,
                             max_atoms=max_atoms, include_atoms=include_atoms):
        _, updated = apply_model(state, state.params, batch, train=True,
                                 rng=jax.random.PRNGKey(seed), mutable=True)
        state = state.replace(batch_stats=freeze(updated["batch_stats"]))
        batches += 1
    if not batches:
        raise ValueError("BatchNorm calibration requires nonempty training inputs")
    if not all(np.all(np.isfinite(value)) for value in jax.tree_util.tree_leaves(state.batch_stats)):
        raise FloatingPointError("Non-finite running statistics after training-only calibration")
    return state, {"fit_split": "train", "examples": len(train_dataset), "batches": batches,
                   "method": "one deterministic training-input pass with masked EMA moments"}


def training_controls(selection_metric="loss", early_stopping_patience=0,
                      early_stopping_min_delta=0.0, head_only_epochs=0, classifier_only=False,
                      checkpoint_tiebreak="first"):
    if selection_metric not in ("loss", "macro_f1"):
        raise ValueError("Selection metric must be loss or macro_f1")
    if early_stopping_patience < 0 or head_only_epochs < 0:
        raise ValueError("Patience and head-only epoch count must be nonnegative")
    if not np.isfinite(early_stopping_min_delta) or early_stopping_min_delta < 0:
        raise ValueError("Early-stopping minimum improvement must be finite and nonnegative")
    if classifier_only and (head_only_epochs or early_stopping_patience):
        raise ValueError("Classifier-only refinement requires a fixed budget without head warmup or early stopping")
    if checkpoint_tiebreak not in ("first", "validation_loss"):
        raise ValueError("Checkpoint tie-break must be first or validation_loss")
    if checkpoint_tiebreak != "first" and (selection_metric != "macro_f1" or early_stopping_patience
                                           or early_stopping_min_delta):
        raise ValueError("Validation-loss tie-breaking requires macro-F1 selection and no early stopping")
    controls = {"selection_metric": selection_metric, "early_stopping_patience": early_stopping_patience,
                "early_stopping_min_delta": early_stopping_min_delta, "head_only_epochs": head_only_epochs}
    if classifier_only:
        controls["classifier_only"] = True
    if checkpoint_tiebreak != "first":
        controls["checkpoint_tiebreak"] = checkpoint_tiebreak
    return controls


def checkpoint_improved(score, val_loss, best_score, best_val_loss, *,
                        selection_metric="loss", min_delta=0.0, tiebreak="first"):
    if not np.isfinite(score) or not np.isfinite(val_loss):
        raise FloatingPointError("Validation returned non-finite checkpoint-selection metrics")
    if selection_metric == "loss":
        return score < best_score - min_delta
    return (score > best_score + min_delta or
            (tiebreak == "validation_loss" and score == best_score and val_loss < best_val_loss))


@jax.jit
def train_step(state, batch, rng, class_weights=None, class_counts=None):
    def _loss_fn(params):
        if state.batch_stats is not None:
            preds, updated = apply_model(state, params, batch, train=True, rng=rng, mutable=True)
            batch_stats = freeze(updated["batch_stats"])
        else:
            preds = apply_model(state, params, batch, train=True, rng=rng)
            batch_stats = None
        if preds.ndim == 2:
            loss, metrics = classification_loss_fn(preds, batch, class_weights, state.classification_head,
                                                   state.label_smoothing, class_counts)
        else:
            loss, metrics = mse_loss_fn(preds, batch)
        return loss, (metrics, batch_stats)

    (loss, (metrics, batch_stats)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    grad_norm = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)]))
    state = apply_optimizer_step(state, grads).replace(batch_stats=batch_stats)

    out = {"loss_total": metrics["loss_total"], "grad_norm": grad_norm}
    if "accuracy" in metrics:
        out["accuracy"] = metrics["accuracy"]
    else:
        out["mae"] = jnp.mean(
            jnp.abs(metrics["preds"] - batch["target"])
        )
    return state, out


def _data_parallel_train_step(
    state,
    batch,
    rng,
    *,
    num_devices,
    sync_batch_norm,
    class_weights=None,
    class_counts=None,
):
    """One synchronous data-parallel optimization step for a single host."""
    axis_name = "mofmod_devices"
    example_mask = batch["example_mask"].astype(jnp.float32)

    def _loss_fn(params):
        if state.batch_stats is not None:
            preds, updated = apply_model(state, params, batch, train=True, rng=rng,
                                         axis_name=axis_name, mutable=True)
            batch_stats = freeze(updated["batch_stats"])
        else:
            preds = apply_model(state, params, batch, train=True, rng=rng,
                                axis_name=axis_name if sync_batch_norm else None)
            batch_stats = None
        targets = batch["target"]
        if preds.ndim == 2:
            labels = targets.astype(jnp.int32)
            per_example_loss = classification_example_losses(
                preds, labels, state.classification_head, class_weights, state.label_smoothing, class_counts,
            )
            per_example_accuracy = (
                classification_predictions(preds, state.classification_head) == labels
            ).astype(jnp.float32)
            per_example_mae = None
        else:
            difference = preds - targets
            per_example_loss = difference**2
            per_example_mae = jnp.abs(difference)

        local_count = jnp.sum(example_mask)
        global_count = jax.lax.psum(local_count, axis_name)
        local_loss_sum = jnp.sum(per_example_loss * example_mask)
        # pmean below averages device gradients, so scale each local sum by D.
        objective = local_loss_sum * num_devices / global_count
        aux = {"loss_sum": local_loss_sum, "count": local_count}
        if preds.ndim == 2:
            aux["correct_sum"] = jnp.sum(per_example_accuracy * example_mask)
        else:
            aux["mae_sum"] = jnp.sum(per_example_mae * example_mask)
        return objective, (aux, batch_stats)

    (objective, (aux, batch_stats)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
        state.params
    )
    grads = jax.lax.pmean(grads, axis_name)
    grad_norm = jnp.sqrt(
        sum(jnp.sum(gradient**2) for gradient in jax.tree_util.tree_leaves(grads))
    )
    state = apply_optimizer_step(state, grads).replace(batch_stats=batch_stats)

    global_count = jax.lax.psum(aux["count"], axis_name)
    global_loss = jax.lax.psum(aux["loss_sum"], axis_name) / global_count
    out = {"loss_total": global_loss, "grad_norm": grad_norm}
    if "correct_sum" in aux:
        out["accuracy"] = (
            jax.lax.psum(aux["correct_sum"], axis_name) / global_count
        )
    else:
        out["mae"] = jax.lax.psum(aux["mae_sum"], axis_name) / global_count
    return state, out


def _shard_batch_for_devices(batch, devices):
    """Pad a global batch and place equal sized shards on local devices."""
    num_devices = len(devices)
    real_count = int(batch["target"].shape[0])
    if real_count < 1:
        raise ValueError("Cannot shard an empty MOFMOD batch")
    per_device_count = (real_count + num_devices - 1) // num_devices
    padded_count = per_device_count * num_devices
    padding = padded_count - real_count

    sharded = {}
    for name, value in batch.items():
        array = jnp.asarray(value)
        if array.ndim == 0 or array.shape[0] != real_count:
            raise ValueError(
                f"Batch field {name!r} has shape {array.shape}; expected leading "
                f"batch dimension {real_count} for data-parallel training"
            )
        if padding:
            if name in {"token_mask", "atom_mask"}:
                padding_rows = jnp.zeros(
                    (padding,) + array.shape[1:],
                    dtype=array.dtype,
                )
            elif name == "atom_token_idx":
                padding_rows = jnp.full(
                    (padding,) + array.shape[1:],
                    -1,
                    dtype=array.dtype,
                )
            else:
                padding_rows = jnp.repeat(array[-1:], padding, axis=0)
            array = jnp.concatenate([array, padding_rows], axis=0)
        shards = [
            array[index * per_device_count : (index + 1) * per_device_count]
            for index in range(num_devices)
        ]
        sharded[name] = jax.device_put_sharded(shards, devices)

    example_mask = jnp.concatenate(
        [
            jnp.ones((real_count,), dtype=jnp.float32),
            jnp.zeros((padding,), dtype=jnp.float32),
        ]
    ).reshape(num_devices, per_device_count)
    sharded["example_mask"] = jax.device_put_sharded(
        [example_mask[index] for index in range(num_devices)],
        devices,
    )
    return sharded, real_count


def _unreplicate_train_state(state):
    return jax.tree_util.tree_map(lambda value: value[0], state)


def collect_predictions(
    state,
    dataset,
    batch_size,
    max_tokens,
    max_atoms=None,
    include_atoms=False,
    target_normalizer=None,
    return_probabilities=False,
    return_logits=False,
):
    preds_all = []
    targets_all = []
    probabilities_all = []
    logits_all = []

    for batch in data_loader(
        dataset,
        batch_size=batch_size,
        max_tokens=max_tokens,
        shuffle=False,
        max_atoms=max_atoms,
        include_atoms=include_atoms,
    ):
        preds = apply_model(state, state.params, batch, train=False)
        preds_np = np.asarray(preds)

        if preds_np.ndim == 2:
            pred_np = np.asarray(classification_predictions(preds, state.classification_head))
            target_np = np.asarray(batch["target"], dtype=np.int32)
            if return_probabilities:
                probabilities_all.append(np.asarray(classification_probabilities(preds, state.classification_head)))
            if return_logits:
                logits_all.append(preds_np)
        elif target_normalizer is not None:
            if return_probabilities or return_logits:
                raise ValueError("Class probabilities and logits require classification")
            pred_np = decode_predictions(preds_np, target_normalizer)
            target_np = np.asarray(batch.get("target_raw", batch["target"]))
        else:
            if return_probabilities or return_logits:
                raise ValueError("Class probabilities and logits require classification")
            pred_np = preds_np
            target_np = np.asarray(batch["target"])

        preds_all.append(pred_np)
        targets_all.append(target_np)

    result = (np.concatenate(targets_all, axis=0), np.concatenate(preds_all, axis=0))
    if return_probabilities:
        result = (*result, np.concatenate(probabilities_all, axis=0))
    if return_logits:
        result = (*result, np.concatenate(logits_all, axis=0))
    return result

def remove_rare_atom_examples(dataset, threshold=10):
    """
    Remove MOF examples containing atom species that appear fewer than threshold
    times across the dataset.

    dataset: list of examples, each with:
        ex["species"] : (num_atoms,) atomic numbers
    """

    all_species = np.concatenate([
        np.asarray(ex["species"], dtype=np.int32)
        for ex in dataset
        if "species" in ex and len(ex["species"]) > 0
    ])

    unique_atoms, counts = np.unique(all_species, return_counts=True)

    rare_atoms = set(unique_atoms[counts < threshold].tolist())

    if not rare_atoms:
        print("No rare atom types found.")
        return dataset, {
            "rare_atoms": [],
            "threshold": threshold,
        }

    print(f"Removing structures containing rare atoms: {rare_atoms}")

    filtered = []
    removed = 0

    for ex in dataset:
        species = set(np.asarray(ex["species"], dtype=np.int32).tolist())

        if species.intersection(rare_atoms):
            removed += 1
            continue

        filtered.append(ex)

    print(f"Rare atom filtering: kept {len(filtered)}/{len(dataset)} samples.")
    print(f"Removed: {removed}")

    info = {
        "rare_atoms": sorted(list(rare_atoms)),
        "threshold": threshold,
        "input_size": len(dataset),
        "output_size": len(filtered),
        "removed": removed,
    }

    return filtered, info

def replicate_mof_examples_for_cutoff(
    dataset,
    r_cutoff,
    max_tokens_cap=None,
    scale_target=True,
):
    """
    Replicate tokenized MOF examples so each cell vector length is >= 2*r_cutoff.

    Each example must contain:
      h:    (N, D)
      pos:  (N, 3), Cartesian token COMs
      type: (N,)
      cell: (3, 3)
      y: scalar target
      species: atom numbers, optional but recommended

    For total energy targets, use scale_target=True.
    """

    replicated = []
    removed = 0

    for ex in dataset:
        h = np.asarray(ex["h"], dtype=np.float32)
        pos = np.asarray(ex["pos"], dtype=np.float32)
        type_id = np.asarray(ex["type"], dtype=np.int32)
        cell = np.asarray(ex["cell"], dtype=np.float32)

        box_lengths = np.linalg.norm(cell, axis=1)

        reps = np.maximum(
            np.ceil((2.0 * r_cutoff) / box_lengths).astype(np.int32),
            1,
        )

        total_rep = int(np.prod(reps))
        new_n = int(h.shape[0] * total_rep)

        if max_tokens_cap is not None and new_n > max_tokens_cap:
            removed += 1
            continue

        h_list = []
        pos_list = []
        type_list = []

        for ia in range(reps[0]):
            for ib in range(reps[1]):
                for ic in range(reps[2]):
                    shift = (
                        ia * cell[0]
                        + ib * cell[1]
                        + ic * cell[2]
                    )

                    h_list.append(h)
                    pos_list.append(pos + shift[None, :])
                    type_list.append(type_id)

        new_ex = dict(ex)
        new_ex["h"] = np.concatenate(h_list, axis=0)
        new_ex["pos"] = np.concatenate(pos_list, axis=0)
        new_ex["type"] = np.concatenate(type_list, axis=0)
        if "token_type_value" in ex:
            new_ex["token_type_value"] = np.tile(
                np.asarray(ex["token_type_value"], dtype=np.int32),
                total_rep,
            )

        if "token_parent_idx" in ex:
            parent_idx = np.asarray(ex["token_parent_idx"], dtype=np.int32)
            parent_list = []
            token_offset = 0
            for _ in range(total_rep):
                parent_list.append(np.where(parent_idx >= 0, parent_idx + token_offset, -1))
                token_offset += h.shape[0]
            new_ex["token_parent_idx"] = np.concatenate(parent_list, axis=0).astype(np.int32)

        new_cell = cell.copy()
        new_cell[0] *= reps[0]
        new_cell[1] *= reps[1]
        new_cell[2] *= reps[2]
        new_ex["cell"] = new_cell

        if "atom_z" in ex and "atom_pos" in ex:
            atom_z = np.asarray(ex["atom_z"], dtype=np.int32)
            atom_pos = np.asarray(ex["atom_pos"], dtype=np.float32)

            atom_index_keys = [
                "atom_token_idx",
                "atom_motif_token_idx",
                "atom_linker_token_idx",
                "atom_node_token_idx",
            ]
            atom_indices = {
                key: np.asarray(ex.get(key, np.full(len(atom_z), -1)), dtype=np.int32)
                for key in atom_index_keys
            }

            atom_z_list = []
            atom_pos_list = []
            atom_index_lists = {key: [] for key in atom_index_keys}

            token_offset = 0
            for ia in range(reps[0]):
                for ib in range(reps[1]):
                    for ic in range(reps[2]):
                        shift = ia * cell[0] + ib * cell[1] + ic * cell[2]
                        atom_z_list.append(atom_z)
                        atom_pos_list.append(atom_pos + shift[None, :])

                        for key in atom_index_keys:
                            idx = atom_indices[key]
                            atom_index_lists[key].append(
                                np.where(idx >= 0, idx + token_offset, -1)
                            )

                        token_offset += h.shape[0]

            new_ex["atom_z"] = np.concatenate(atom_z_list, axis=0)
            new_ex["atom_pos"] = np.concatenate(atom_pos_list, axis=0)
            for key in atom_index_keys:
                new_ex[key] = np.concatenate(atom_index_lists[key], axis=0)

        if "species" in ex:
            new_ex["species"] = np.tile(
                np.asarray(ex["species"], dtype=np.int32),
                total_rep,
            )

        if scale_target:
            new_ex["y"] = float(ex["y"]) * total_rep

            if "raw_y" in ex:
                new_ex["raw_y"] = float(ex["raw_y"]) * total_rep

            if "composition_baseline" in ex:
                new_ex["composition_baseline"] = (
                    float(ex["composition_baseline"]) * total_rep
                )

        new_ex["reps"] = reps.astype(np.int32)
        new_ex["total_rep"] = total_rep

        replicated.append(new_ex)

    print("MOF replication:")
    print(f"  input samples:  {len(dataset)}")
    print(f"  output samples: {len(replicated)}")
    print(f"  removed:        {removed}")
    print(f"  r_cutoff:       {r_cutoff}")

    return replicated

@jax.jit
def eval_step(state, batch):
    preds = apply_model(state, state.params, batch, train=False)

    if preds.ndim == 2:
        return classification_loss_fn(preds, batch, classification_head=state.classification_head)[1]

    loss = jnp.mean((preds - batch["target"]) ** 2)
    mae = jnp.mean(jnp.abs(preds - batch["target"]))
    return {"loss_total": loss, "mae": mae}

def evaluate_dataset(state, dataset, batch_size, max_tokens, max_atoms=None, include_atoms=False):
    losses = []
    maes = []

    for batch in data_loader(
        dataset,
        batch_size=batch_size,
        max_tokens=max_tokens,
        shuffle=False,
        max_atoms=max_atoms,
        include_atoms=include_atoms,
    ):
        metrics = eval_step(state, batch)
        losses.append(float(metrics["loss_total"]))
        maes.append(float(metrics["mae"]))

    return {
        "loss_total": float(np.mean(losses)),
        "mae": float(np.mean(maes)),
    }


def evaluate_model_from_batches(state, batches, target_normalizer=None):
    loss_sum = 0.0
    mae_sum = 0.0
    raw_mse_sum = 0.0
    raw_mae_sum = 0.0
    example_count = 0
    all_true_cls = []
    all_pred_cls = []

    for batch in batches:
        metrics = eval_step(state, batch)
        batch_size = int(np.asarray(batch["target"]).shape[0])
        example_count += batch_size
        loss_sum += float(metrics["loss_total"]) * batch_size

        if "accuracy" in metrics:
            pred_class = np.asarray(metrics["preds"], dtype=np.int32)
            labels = np.asarray(batch["target"], dtype=np.int32)
            all_pred_cls.append(pred_class)
            all_true_cls.append(labels)
        else:
            mae_sum += float(metrics["mae"]) * batch_size
            if target_normalizer is not None:
                target_std = float(target_normalizer["std"])
                raw_mse_sum += (
                    float(metrics["loss_total"])
                    * target_std**2
                    * batch_size
                )
                raw_mae_sum += (
                    float(metrics["mae"])
                    * abs(target_std)
                    * batch_size
                )

    if example_count == 0:
        raise ValueError("Cannot evaluate an empty batch collection")

    out = {"loss_total": float(loss_sum / example_count)}

    if all_true_cls:
        y_true = np.concatenate(all_true_cls, axis=0)
        y_pred = np.concatenate(all_pred_cls, axis=0)
        out["accuracy"] = float(np.mean(y_true == y_pred))
        out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        return out

    out["mae"] = float(mae_sum / example_count)
    if target_normalizer is not None:
        out["raw_mse"] = float(raw_mse_sum / example_count)
        out["raw_mae"] = float(raw_mae_sum / example_count)
    return out

def filter_example_tokens(ex, token_mode="node_motif_linker"):
    """
    Filter tokenized MOF example by token type while preserving chemically
    meaningful atom-token assignments.

    type:
      0 = motif
      1 = linker
      2 = node

    Nodes are always kept. Linker atoms are assigned to motif tokens when
    motif tokens are present, because linkers are composed of motifs. For
    node_linker ablations, linker atoms fall back to linker tokens.
    """
    if token_mode in [None, "all"]:
        token_mode = "node_motif_linker"

    type_id = np.asarray(ex["type"], dtype=np.int32)

    if token_mode == "node_motif_linker":
        keep = np.ones_like(type_id, dtype=bool)
    elif token_mode == "node_linker":
        keep = (type_id == 2) | (type_id == 1)
    elif token_mode == "node_motif":
        keep = (type_id == 2) | (type_id == 0)
    else:
        raise ValueError(
            f"Unknown token_mode={token_mode}. "
            "Use: all, node_motif_linker, node_linker, node_motif."
        )

    if not np.any(type_id == 2):
        raise ValueError("Example has no node tokens; nodes are required.")

    if not np.any(keep):
        raise ValueError(f"No tokens left after token_mode={token_mode}")

    out = dict(ex)
    original_linker_assignment = np.asarray(
        ex.get("atom_linker_token_idx", []),
        dtype=np.int32,
    ) >= 0
    old_pos = np.asarray(ex["pos"], dtype=np.float32)

    out["h"] = np.asarray(ex["h"])[keep]
    out["pos"] = old_pos[keep]
    out["type"] = np.asarray(ex["type"])[keep]
    if "token_type_value" in ex:
        out["token_type_value"] = np.asarray(ex["token_type_value"], dtype=np.int32)[keep]

    if "token_parent_idx" in ex:
        old_parent = np.asarray(ex["token_parent_idx"], dtype=np.int32)
        out["token_parent_idx"] = _remap_token_indices_after_filter(old_parent, keep)[keep]

    for key in [
        "atom_motif_token_idx",
        "atom_linker_token_idx",
        "atom_node_token_idx",
        "atom_token_idx",
    ]:
        if key in ex:
            out[key] = _remap_token_indices_after_filter(
                np.asarray(ex[key], dtype=np.int32),
                keep,
            )

    if "atom_z" in ex:
        out["atom_token_idx"] = _choose_atom_token_idx_for_mode(out, token_mode)
        unassigned = np.asarray(out["atom_token_idx"], dtype=np.int32) < 0
        if token_mode == "node_motif" and np.any(unassigned):
            if len(original_linker_assignment) != len(unassigned):
                raise ValueError(
                    "Cannot validate partial node-motif atom assignments: "
                    "linker assignment length does not match atom count."
                )
            invalid = unassigned & ~original_linker_assignment
            if np.any(invalid):
                raise ValueError(
                    "node_motif produced unassigned atoms that were not valid "
                    "linker atoms before token filtering."
                )
            out["_allow_unassigned_atom_tokens"] = True
            out["_unassigned_atom_count"] = int(np.sum(unassigned))
        else:
            out["_allow_unassigned_atom_tokens"] = False
            out["_unassigned_atom_count"] = 0

    return out

def fit_target_normalizer(train_dataset):
    y = np.asarray([float(x["y"]) for x in train_dataset], dtype=np.float32)
    normalizer = {"mean": float(np.mean(y)), "std": float(np.std(y) + 1e-8)}
    print("Target normalizer:")
    print("  mean:", normalizer["mean"])
    print("  std:", normalizer["std"])
    return normalizer


def apply_target_normalizer(dataset, normalizer):
    out = []
    mean = normalizer["mean"]
    std = normalizer["std"]
    for ex in dataset:
        y = dict(ex)
        y["raw_y"] = float(ex["y"])
        y["y"] = (float(ex["y"]) - mean) / std
        out.append(y)
    return out


def infer_target_normalizer_from_dataset(dataset):
    """
    Infer raw = norm * std + mean from examples that contain both normalized
    y and raw_y. Returns None if targets are not normalized.
    """
    if len(dataset) == 0 or "raw_y" not in dataset[0]:
        return None

    y_norm = np.asarray([float(x["y"]) for x in dataset], dtype=np.float64)
    y_raw = np.asarray([float(x["raw_y"]) for x in dataset], dtype=np.float64)

    norm_std = float(np.std(y_norm))
    if norm_std < 1e-12:
        return None

    std = float(np.std(y_raw) / (norm_std + 1e-12))
    mean = float(np.mean(y_raw - y_norm * std))

    return {"mean": mean, "std": std}


def decode_predictions(preds, target_normalizer):
    preds = np.asarray(preds)
    if target_normalizer is None:
        return preds
    return preds * target_normalizer["std"] + target_normalizer["mean"]



def print_metrics_block(name, metrics):
    print(f"\nFinal {name}:")
    print(f"  loss_total : {metrics['loss_total']:.6f}")
    if "accuracy" in metrics:
        print(f"  accuracy   : {metrics['accuracy']:.6f}")
        print(f"  macro_f1   : {metrics['macro_f1']:.6f}")
        return
    print(f"  mae        : {metrics['mae']:.6f}")
    if "raw_mse" in metrics:
        print(f"  raw_mse    : {metrics['raw_mse']:.6f}")
        print(f"  raw_mae    : {metrics['raw_mae']:.6f}")

def validate_strict_hierarchy_examples(dataset):
    """
    Remove examples that cannot be represented by the strict
    atom -> motif -> linker hierarchy.

    Token types:
      0 = motif
      1 = linker
      2 = node
    """
    valid_examples = []
    invalid = []

    for ex in dataset:
        qmof_id = ex.get("qmof_id", "unknown")
        type_id = np.asarray(ex["type"], dtype=np.int32)
        parent_idx = np.asarray(
            ex.get("token_parent_idx", []),
            dtype=np.int32,
        )

        reason = None

        if len(parent_idx) != len(type_id):
            reason = "token_parent_idx length mismatch"
        else:
            motif_indices = np.flatnonzero(type_id == 0)
            linker_indices = np.flatnonzero(type_id == 1)
            node_indices = np.flatnonzero(type_id == 2)

            if len(motif_indices) == 0:
                reason = "no motif tokens"
            elif len(linker_indices) == 0:
                reason = "no linker tokens"
            elif len(node_indices) == 0:
                reason = "no node tokens"
            else:
                motif_parents = parent_idx[motif_indices]
                valid_parent = (
                    (motif_parents >= 0)
                    & (motif_parents < len(type_id))
                )

                if not np.all(valid_parent):
                    reason = "motif without valid parent linker"
                elif not np.all(type_id[motif_parents] == 1):
                    reason = "motif parent is not a linker token"

        if reason is None:
            valid_examples.append(ex)
        else:
            invalid.append((qmof_id, reason))

    if invalid:
        print(
            "Strict hierarchy filtering: removed "
            f"{len(invalid)} MOFs that cannot be represented."
        )
        for qmof_id, reason in invalid[:20]:
            print(f"  skipping {qmof_id}: {reason}")
        if len(invalid) > 20:
            print(f"  ... and {len(invalid) - 20} more")

    print(
        "Strict hierarchy filtering: kept "
        f"{len(valid_examples)}/{len(dataset)} MOFs."
    )

    return valid_examples


def initialize_training(
    dataset_path,
    save_dir,
    node_latent_lib,
    linker_latent_lib,
    fg_type_map,
    batch_size=8,
    lr=1e-4,
    weight_decay=1e-5,
    epochs=50,
    model_config=None,
    seed=0,
    target_key="U",
    max_tokens_cap=256,
    max_tokens_percentile=99,
    remove_rare_atoms=True,
    rare_atom_threshold=10,
    per_species_baseline=False,
    model_name="cgcnn",
    token_mode="node_motif_linker",
    task_type="regression",
    num_classes=None,
    normalize_target=False,
    max_atoms_cap=None,
    max_atoms_percentile=100,
    train_fraction=1.0,
    motif_row_field="motif_row_id",
    replicate_for_cutoff=False,
    replication_cutoff=6.0,
    feature_normalization=PER_TOKEN_TYPE_NORMALIZATION,
    resume=False,
    train_size=None,
    common_hierarchy_filter=False,
    init_from_model=None,
    transfer_remove_normalization=False,
    transfer_calibrate_batchnorm=False,
    transfer_reset_batchnorm=False,
    feature_normalizer_dir=None,
    stratified_split=False,
    split_file=None,
    class_balance="none",
    selection_metric="loss",
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    head_only_epochs=0,
    label_smoothing=0.0,
    split_reference_config=None,
    split_seed=None,
    class_weight_power=1.0,
    transfer_reset_readout=False,
    warmup_epochs=None,
    end_lr_scale=0.05,
    saved_preprocessing_dir=None,
    classifier_only=False,
    checkpoint_tiebreak="first",
    calibrate_temperature=False,
    cv_refit_selection=None,
    cv_refit_stage="main",
):
    validate_training_restart_request(save_dir, resume=resume)
    cv_refit = None
    if cv_refit_selection is not None:
        from mofmod_experiments.ws24_cv import load_refit_selection
        cv_refit = load_refit_selection(cv_refit_selection, cv_refit_stage, split_file=split_file,
                                       budget=None if saved_preprocessing_dir is not None else epochs)
        declared_model = json.loads(Path(cv_refit_selection).read_text()).get("model", "hier_alignn")
        if (split_file is None or task_type != "classification"
                or model_name not in ("hier_alignn", "hier_cgcnn_full_3body") or declared_model != model_name
                or (model_config or {}).get("normalization") != "batch" or early_stopping_patience
                or seed != cv_refit["outer_seed"] or calibrate_temperature
                or (saved_preprocessing_dir is None and bool(classifier_only) != (cv_refit_stage == "refinement"))):
            raise ValueError("CV refits require the matching backbone and declared corrected-BN protocol")
    saved_preprocessing = None
    if saved_preprocessing_dir is not None:
        if feature_normalizer_dir is not None:
            raise ValueError("Choose saved inference preprocessing or source feature scaling")
        saved_preprocessing = json.loads(
            (Path(saved_preprocessing_dir) / "config.json").read_text()
        )
        if saved_preprocessing.get("target_key") != target_key:
            raise ValueError("Saved preprocessing target differs from the requested target")
        if bool(saved_preprocessing.get("normalize_target", False)) != bool(normalize_target):
            raise ValueError("Saved target normalization policy differs from the requested policy")
    classification_head = validate_classification_head(
        (model_config or {}).get("classification_head", "softmax"),
    )
    label_smoothing = validate_label_smoothing(label_smoothing, task_type, classification_head)
    controls = training_controls(selection_metric, early_stopping_patience,
                                 early_stopping_min_delta, head_only_epochs, classifier_only, checkpoint_tiebreak)
    if calibrate_temperature and (task_type != "classification"
            or model_name not in ("hier_cgcnn_full_3body", "hier_alignn")
            or (model_config or {}).get("normalization") != "batch"):
        raise ValueError("WS24 temperature calibration requires a corrected-BatchNorm hierarchical softmax classifier")
    if classifier_only and (task_type != "classification" or init_from_model is None
                            or feature_normalizer_dir is None or split_reference_config is None
                            or transfer_remove_normalization or transfer_calibrate_batchnorm
                            or transfer_reset_batchnorm or transfer_reset_readout):
        raise ValueError("Classifier-only refinement requires a classification source, its saved scaler and split reference")
    if selection_metric == "macro_f1" and task_type != "classification":
        raise ValueError("Macro-F1 selection requires classification")
    if head_only_epochs and (init_from_model is None or head_only_epochs >= epochs):
        raise ValueError("Head-only warmup requires a transfer source and fewer epochs than the budget")
    if transfer_reset_readout and (init_from_model is None or head_only_epochs):
        raise ValueError("Full readout reset requires transfer with end-to-end training from epoch one")
    training_schedule_settings(1, epochs, warmup_epochs, end_lr_scale)
    if transfer_calibrate_batchnorm and (init_from_model is None or transfer_remove_normalization):
        raise ValueError("BatchNorm conversion requires a source and cannot remove normalization")
    if transfer_reset_batchnorm and (init_from_model is None or transfer_remove_normalization
                                    or transfer_calibrate_batchnorm
                                    or (model_config or {}).get("normalization") != "batch"):
        raise ValueError("Resetting transfer moments requires a corrected-BatchNorm source and target")
    if class_balance not in ("none", "balanced", "balanced_softmax"):
        raise ValueError(f"Unknown class balancing method: {class_balance}")
    class_weight_power = validate_class_weight_power(class_weight_power, class_balance)
    if split_seed is not None and (int(split_seed) != split_seed or int(split_seed) < 0):
        raise ValueError("split_seed must be a nonnegative integer")
    if split_seed is not None and split_file is not None:
        raise ValueError("Choose split_seed or explicit split_file, not both")
    membership_seed = seed if split_seed is None else int(split_seed)
    if class_balance != "none" and task_type != "classification":
        raise ValueError("Class balancing requires classification")
    if stratified_split and task_type != "classification":
        raise ValueError("Stratified splits require classification")
    if transfer_remove_normalization and init_from_model is None:
        raise ValueError("Normalization removal requires an initialization checkpoint")
    allow_explicit_prefix = False
    if split_file is not None:
        from MOFMOD.benchmark import read_split
        prepared_membership, _ = read_split(split_file)
        allow_explicit_prefix = (prepared_membership.get("protocol") == "qmof_scaling_three_seeds_batch_v1"
                                 and prepared_membership.get("allow_training_prefix") is True)
    if split_file is not None and (stratified_split or (train_size is not None and not allow_explicit_prefix)
                                   or train_fraction != 1.0):
        raise ValueError("Explicit benchmark membership cannot be combined with random stratification or training subsampling")
    if split_file is not None:
        from MOFMOD.benchmark import read_split

        membership, _ = read_split(split_file)
        if "dataset_sha256" in membership:
            digest = hashlib.sha256()
            with open(dataset_path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_digest = digest.hexdigest()
            if actual_digest != membership["dataset_sha256"]:
                raise ValueError("Benchmark dataset checksum differs from the prepared split manifest")
    if not 0.0 < float(train_fraction) <= 1.0:
        raise ValueError("train_fraction must be in the interval (0, 1]")
    if train_size is not None:
        if int(train_size) != train_size or int(train_size) < 1:
            raise ValueError("train_size must be a positive integer")
        if float(train_fraction) != 1.0:
            raise ValueError("train_size and train_fraction cannot both be set")
    strict_three_level = model_name.lower() in [
        "hier_cgcnn_full_3body",
        "hier_full_3body",
        "cgcnn_hier_full_3body",
        "hier_alignn",
        "mofmod_alignn",
        "alignn_hier",
    ]

    allowed_hierarchy_modes = {"all", "node_motif_linker"}
    if model_name.lower() in ("hier_cgcnn_full_3body", "hier_full_3body", "cgcnn_hier_full_3body"):
        allowed_hierarchy_modes.update({"node_linker", "node_motif"})
    if strict_three_level and token_mode not in allowed_hierarchy_modes:
        raise ValueError(
            "The strict three-level hier_cgcnn requires motif, linker, and "
            "node tokens. Use token_mode='node_motif_linker'."
        )

    if strict_three_level and token_mode == "all":
        token_mode = "node_motif_linker"

    # Establish the same full-hierarchy cohort and capacity limits before ablation.
    defer_token_filter = (strict_three_level or common_hierarchy_filter) and token_mode in (
        "node_linker", "node_motif",
    )
    dataset, class_info = load_extxyz_dataset_with_latents(
        dataset_path=dataset_path,
        node_latent_lib=node_latent_lib,
        linker_latent_lib=linker_latent_lib,
        fg_type_map=fg_type_map,
        target_key=target_key,
        token_mode="node_motif_linker" if defer_token_filter else token_mode,
        task_type=task_type,
        num_classes=num_classes,
        motif_row_field=motif_row_field,
    )

    if strict_three_level or common_hierarchy_filter:
        dataset = validate_strict_hierarchy_examples(dataset)

    if len(dataset) == 0:
        raise ValueError(
            "Dataset is empty after parsing and atom-token assignment."
        )

    uses_pretrained_latents = all(
        bool(example.get("uses_pretrained_latents", False))
        for example in dataset
    )
    if uses_pretrained_latents:
        examples_with_raw_identity_input = [
            example.get("qmof_id", "unknown_mof")
            for example in dataset
            if "token_type_value" in example
        ]
        if examples_with_raw_identity_input:
            raise ValueError(
                "Pretrained-latent examples must not carry token_type_value; "
                "raw motif/linker/node IDs are lookup keys, not MOFMOD input "
                f"features. First affected MOF: {examples_with_raw_identity_input[0]}"
            )
        if model_config is not None and model_config.get(
            "use_token_type_value_embedding", False
        ):
            model_config = dict(model_config)
            model_config["use_token_type_value_embedding"] = False
            print(
                "Disabled raw token identity embeddings: pretrained encoder "
                "latent h is the token feature input."
            )

    if task_type == "classification":
        normalize_target = False
        per_species_baseline = False
        inferred_num_classes = int(class_info["num_classes"])
        if model_config is None:
            model_config = {}
        else:
            model_config = dict(model_config)
        model_config["task_type"] = "classification"
        model_config["num_classes"] = inferred_num_classes
        print("Using inferred num_classes:", inferred_num_classes)


    if remove_rare_atoms:
        dataset, rare_atom_info = remove_rare_atom_examples(
            dataset,
            threshold=rare_atom_threshold,
            )
    else:
        rare_atom_info = {
            "rare_atoms": [],
            "threshold": rare_atom_threshold,
            "removed": 0,
        }

    if per_species_baseline:
        dataset, species_baseline_info = subtract_per_species_energy_baseline(dataset,target_key=target_key,alpha=1e-6,)
        print("\nPer-species energy baseline info:")
        print("  species:", species_baseline_info["species"])

    replication_info = {
        "enabled": bool(replicate_for_cutoff),
        "cutoff": float(replication_cutoff),
        "input_size": int(len(dataset)),
        "output_size": int(len(dataset)),
        "removed": 0,
    }
    if replicate_for_cutoff:
        if float(replication_cutoff) <= 0.0:
            raise ValueError("replication_cutoff must be positive")
        replication_input_size = len(dataset)
        dataset = replicate_mof_examples_for_cutoff(
            dataset,
            r_cutoff=float(replication_cutoff),
            max_tokens_cap=max_tokens_cap,
            scale_target=False,
        )
        replication_info["output_size"] = int(len(dataset))
        replication_info["removed"] = int(replication_input_size - len(dataset))
        if not dataset:
            raise ValueError(
                "Cell replication removed every MOF because the replicated "
                "token counts exceeded max_tokens_cap. Increase the token "
                "cap or disable --replicate-for-cutoff."
            )
    else:
        print("MOF replication: disabled")



    token_counts = np.array([int(x["h"].shape[0]) for x in dataset], dtype=np.int32)

    raw_max_tokens = int(token_counts.max())
    percentile_tokens = int(np.percentile(token_counts, max_tokens_percentile))

    max_tokens = min(percentile_tokens, max_tokens_cap)

    num_truncated = int(np.sum(token_counts > max_tokens))
    frac_truncated = num_truncated / len(token_counts)

    print("Token stats:")
    print("  min:", int(token_counts.min()))
    print("  mean:", float(token_counts.mean()))
    print("  median:", float(np.median(token_counts)))
    print("  p95:", int(np.percentile(token_counts, 95)))
    print("  raw max:", raw_max_tokens)
    print("  using max_tokens:", max_tokens)
    print("  truncated:", num_truncated, f"({frac_truncated:.2%})")

    is_hier_model = model_name.lower() in ["hier_cgcnn_full_3body", "hier_full_3body", "cgcnn_hier_full_3body", "hier_alignn", "mofmod_alignn", "alignn_hier"]
    if is_hier_model or common_hierarchy_filter:
        before = len(dataset)
        dataset = [x for x in dataset if int(x["h"].shape[0]) <= max_tokens]
        removed_for_token_truncation = before - len(dataset)
        if removed_for_token_truncation > 0:
            print(
                "Strict token filtering: removed "
                f"{removed_for_token_truncation} MOFs that would require token truncation."
            )
        if len(dataset) == 0:
            raise ValueError(
                "All MOFs were removed by strict hierarchical filtering. "
                "Increase max_tokens_cap or max_tokens_percentile."
            )
    else:
        removed_for_token_truncation = 0

    dataset, atom_limit_info = filter_examples_by_atom_limit(
        dataset,
        max_atoms_cap=max_atoms_cap,
        max_atoms_percentile=max_atoms_percentile,
    )
    if atom_limit_info["max_atoms"] is not None:
        if atom_limit_info["enabled"]:
            print("Atom filtering:")
            print("  limit:", atom_limit_info["limit"])
            print("  input max:", atom_limit_info["raw_max_atoms"])
            print("  removed complete MOFs:", atom_limit_info["removed"])
            print("  batching max_atoms:", atom_limit_info["max_atoms"])
        else:
            print("Atom filtering: disabled")
            print("  batching max_atoms:", atom_limit_info["max_atoms"])

    if defer_token_filter:
        dataset = [filter_example_tokens(example, token_mode=token_mode) for example in dataset]
        print(f"Applied {token_mode} ablation after common full-hierarchy filtering.")

    benchmark_info = None
    if split_file is None:
        train_dataset, val_dataset, test_dataset = split_dataset(
            dataset, train_frac=0.8, val_frac=0.1, seed=membership_seed, stratified=stratified_split,
        )
    else:
        from MOFMOD.benchmark import split_by_membership

        train_dataset, val_dataset, test_dataset, benchmark_info = split_by_membership(dataset, split_file)
        print("Fixed benchmark split:", json.dumps(benchmark_info, indent=2))
        if benchmark_info["protocol"] == "ws24_outer_refit_cv" and cv_refit is None:
            raise ValueError("An empty-validation refit requires its CV selection contract")
        if cv_refit is not None and any(
                item["training_eligible"] != item["requested"] for item in benchmark_info["partitions"].values()):
            raise ValueError("CV refit cohort changed after filtering")
    full_train_split_size = len(train_dataset)
    record_split_digests = (train_size is not None or common_hierarchy_filter or stratified_split
                            or split_file is not None or split_reference_config is not None
                            or split_seed is not None)
    full_train_digest = split_id_digest(train_dataset) if record_split_digests else None
    train_dataset = select_training_prefix(
        train_dataset, train_fraction=float(train_fraction), train_size=train_size
    )
    class_balancing = fit_class_balancing(
        train_dataset, None if class_info is None else class_info["num_classes"], class_balance,
        classification_head, power=class_weight_power,
    )
    if class_balancing is not None:
        print("Training-only class balancing:", json.dumps(class_balancing, indent=2))
    split_digests = None
    if record_split_digests:
        split_digests = {
            "full_train": full_train_digest,
            "train": split_id_digest(train_dataset),
            "validation": split_id_digest(val_dataset),
            "test": split_id_digest(test_dataset),
        }
    if split_reference_config is not None:
        verify_split_reference(split_digests, split_reference_config, membership_seed, target_key)
    print(
        "Training split scaling: using "
        f"{len(train_dataset)}/{full_train_split_size} examples "
        f"({len(train_dataset) / full_train_split_size:.2%} selected); validation and test "
        "splits are unchanged."
    )

    target_normalizer = None
    if normalize_target and task_type == "regression":
        if saved_preprocessing is None:
            target_normalizer = fit_target_normalizer(train_dataset)
        else:
            target_normalizer = saved_preprocessing.get("target_normalizer")
            if (not isinstance(target_normalizer, dict)
                    or not np.isfinite(target_normalizer.get("mean", np.nan))
                    or not np.isfinite(target_normalizer.get("std", np.nan))
                    or target_normalizer["std"] <= 0):
                raise ValueError("Invalid or missing saved target normalization statistics")
            print("Restored target normalization from:", saved_preprocessing_dir)
        train_dataset = apply_target_normalizer(train_dataset, target_normalizer)
        val_dataset = apply_target_normalizer(val_dataset, target_normalizer)
        test_dataset = apply_target_normalizer(test_dataset, target_normalizer)

    has_atoms = len(train_dataset) > 0 and "atom_z" in train_dataset[0]
    if has_atoms:
        raw_max_atoms = int(atom_limit_info["raw_max_atoms"])
        max_atoms = int(atom_limit_info["max_atoms"])
        atom_num_truncated = 0
        atom_frac_truncated = 0.0
        for ds in (train_dataset, val_dataset, test_dataset):
            for ex in ds:
                ex["_max_atoms"] = int(max_atoms)
    else:
        raw_max_atoms = 0
        max_atoms = None
        atom_num_truncated = 0
        atom_frac_truncated = 0.0

    if saved_preprocessing_dir is not None:
        normalized_features = restore_feature_dataset(
            (train_dataset, val_dataset, test_dataset), saved_preprocessing_dir,
        )
        print("Restored token latent scaling from:", saved_preprocessing_dir)
    elif feature_normalizer_dir is None:
        normalized_features = normalize_feature_dataset(
            train_dataset, val_dataset, test_dataset,
            normalization_scheme=feature_normalization, return_info=True,
        )
    else:
        from MOFMOD.transfer import apply_source_scaling

        normalized_features = apply_source_scaling(
            (train_dataset, val_dataset, test_dataset), feature_normalizer_dir,
        )

    (
        train_dataset,
        val_dataset,
        test_dataset,
        h_mean,
        h_std,
        latent_normalization_info,
    ) = normalized_features
    print(
        "Token latent normalization:",
        latent_normalization_info["scheme"],
        latent_normalization_info["token_counts"],
    )

    if model_config is None:
        model_config = dict(
            d_model=256,
            n_layers=6,
            n_types=3,
        )
    model_config = dict(model_config)
    if "normalization" in inspect.signature(get_model_class(model_name)).parameters:
        model_config.setdefault("normalization", DEFAULT_NORMALIZATION)
        validate_normalization(model_config["normalization"])

    steps_per_epoch = len(train_dataset) // batch_size
    if warmup_epochs is not None or end_lr_scale != 0.05:
        # The training loader retains a final partial batch. Keep legacy schedules unchanged.
        steps_per_epoch = (len(train_dataset) + batch_size - 1) // batch_size
    total_steps, warmup_steps = training_schedule_settings(steps_per_epoch, epochs, warmup_epochs, end_lr_scale)

    optimizer = create_optimizer(
        lr=lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_lr_scale=end_lr_scale,
        clip_norm=1.0,
        weight_decay=weight_decay,
        type="ADAMW",
        schedule_type="cosine",
    )

    include_atoms = model_name.lower() in [
        "atom_cgcnn", "atom_alignn",
        "hier_cgcnn_full_3body",
        "hier_full_3body",
        "cgcnn_hier_full_3body",
        "hier_alignn",
        "mofmod_alignn",
        "alignn_hier",
    ]
    loader_max_atoms = max_atoms if include_atoms else None

    sample_batch = next(data_loader(
        train_dataset,
        batch_size=batch_size,
        max_tokens=max_tokens,
        max_atoms=loader_max_atoms,
        include_atoms=include_atoms,
        shuffle=False,
    ))

    rng = jax.random.PRNGKey(seed)

    state, model = create_train_state(
        rng=rng,
        sample_batch=sample_batch,
        model_config=model_config,
        optimizer=optimizer,
        model_name=model_name,
    )
    if label_smoothing:
        state = state.replace(label_smoothing=label_smoothing)

    transfer_report = None
    if classifier_only:
        from MOFMOD.transfer import validate_classifier_refinement

        source_config = validate_classifier_refinement(
            init_from_model, model_name, model_config, type(model), target_key,
            class_info, split_digests, feature_normalizer_dir,
        )
        state = load_best_model_state(state, init_from_model)
        state = state.replace(opt_state=state.tx.init(state.params), step=0,
                              head_only=True, freeze_features=True)
        transfer_report = {
            "source_dir": str(Path(init_from_model).resolve()),
            "source_target": source_config["target_key"],
            "checkpoint_sha256": hashlib.sha256(
                (Path(init_from_model) / "best_model_state.msgpack").read_bytes()).hexdigest(),
            "trainable_modules": ["fc_out"], "optimizer": "fresh",
            "backbone_frozen": True, "batchnorm_moments": "restored_and_frozen",
            "scaler": "restored_without_refitting", "output_layer": "retained",
        }
    elif init_from_model is not None:
        from MOFMOD.transfer import initialize_parameters, initialize_batch_statistics

        params, transfer_report = initialize_parameters(
            state.params, init_from_model, model_name, model_config, type(model),
            remove_normalization=transfer_remove_normalization,
            calibrate_batch_norm=transfer_calibrate_batchnorm,
            reset_readout=transfer_reset_readout,
        )
        state = state.replace(params=params, opt_state=state.tx.init(params), step=0)
        if state.batch_stats is not None and not transfer_calibrate_batchnorm:
            state = state.replace(batch_stats=initialize_batch_statistics(
                state.batch_stats, init_from_model, reset=transfer_reset_batchnorm,
            ))
        if transfer_calibrate_batchnorm or transfer_reset_batchnorm:
            state, calibration = calibrate_batch_statistics(
                state, train_dataset, batch_size, max_tokens,
                max_atoms=loader_max_atoms, include_atoms=include_atoms, seed=seed,
            )
            transfer_report["batchnorm_calibration"] = calibration
            if transfer_reset_batchnorm:
                transfer_report["batchnorm_initialization"] = "reset moments, then target-training calibration"
        if head_only_epochs:
            transfer_report.update(initial_head_only_epochs=head_only_epochs,
                                   initially_trainable_modules=["fc_out"],
                                   all_loaded_parameters_trainable=False,
                                   all_loaded_parameters_trainable_after_warmup=True)
        print("Parameter-only transfer:", json.dumps(transfer_report, indent=2))

    os.makedirs(save_dir, exist_ok=True)

    config = {
        "dataset_path": dataset_path,
        "target_key": target_key,
        "model_name": model_name,
        "seed": int(seed),
        "token_mode": token_mode,
        "motif_row_field": motif_row_field,
        "task_type": task_type,
        "class_info": class_info,
        "normalize_target": normalize_target,
        "target_normalizer": target_normalizer,
        "batch_size": batch_size,
        "max_tokens": int(max_tokens),
        "max_tokens_cap": int(max_tokens_cap),
        "max_tokens_percentile": float(max_tokens_percentile),
        "raw_max_tokens": int(raw_max_tokens),
        "num_truncated": int(num_truncated),
        "frac_truncated": float(frac_truncated),
        "removed_for_token_truncation": int(removed_for_token_truncation),
        "max_atoms": None if max_atoms is None else int(max_atoms),
        "max_atoms_cap": None if max_atoms_cap is None else int(max_atoms_cap),
        "max_atoms_percentile": float(max_atoms_percentile),
        "raw_max_atoms": int(raw_max_atoms),
        "atom_num_truncated": int(atom_num_truncated),
        "atom_frac_truncated": float(atom_frac_truncated),
        "atom_limit_info": atom_limit_info,
        "replication_info": replication_info,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps": int(total_steps),
        "warmup_steps": int(warmup_steps),
        "model_config": model_config,
        "train_size": len(train_dataset),
        "full_train_split_size": int(full_train_split_size),
        "train_fraction": float(train_fraction),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "rare_atom_info": rare_atom_info,
        "uses_pretrained_latents": bool(dataset[0].get("uses_pretrained_latents", True)) if len(dataset) else None,
        "token_feature_source": (
            "pretrained_encoder_h"
            if uses_pretrained_latents
            else "learned_raw_id_embedding"
        ),
        "latent_normalization": latent_normalization_info,
        #"species_baseline_info": species_baseline_info,
    }
    if warmup_epochs is not None or end_lr_scale != 0.05:
        config["learning_rate_schedule"] = {
            "type": "warmup_cosine", "warmup_epochs": warmup_epochs,
            "start_lr": 0.0, "peak_lr": lr, "end_lr_scale": end_lr_scale,
        }
    if train_size is not None:
        config["requested_train_size"] = int(train_size)
    if split_seed is not None:
        config["split_seed"] = int(split_seed)
    if record_split_digests:
        config["split_digests"] = split_digests
    if label_smoothing:
        config["label_smoothing"] = label_smoothing
    if split_reference_config is not None:
        config["split_reference_config"] = str(Path(split_reference_config).resolve())
    if model_name in ("atom_cgcnn", "atom_alignn"):
        config["uses_pretrained_latents"] = False
        config["token_feature_source"] = "not_used_atom_only"
        config["hierarchy_preprocessing_only"] = True
    if stratified_split:
        config["split_strategy"] = "stratified_80_10_10"
    if class_balancing is not None:
        config["class_balancing"] = class_balancing
    if benchmark_info is not None:
        config["benchmark"] = benchmark_info
    if cv_refit is not None:
        config["cv_refit"] = cv_refit
    if transfer_report is not None:
        config["parameter_initialization"] = transfer_report
    if controls != training_controls():
        config["training_control"] = controls
    if calibrate_temperature:
        config["temperature_calibration"] = {"fit_split": "validation", "method": "positive_scalar_temperature",
                                             "selection": "after_raw_validation_checkpoint_selection"}
    if common_hierarchy_filter:
        config["common_hierarchy_filter"] = True
    if "normalization" in model_config:
        config["normalization"] = model_config["normalization"]
    if per_species_baseline:
        config["species_baseline_info"] = species_baseline_info

    # Compare the same JSON-compatible representation that is persisted on disk.
    config = json.loads(json.dumps(config))

    config_path = os.path.join(save_dir, "config.json")
    if resume:
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Cannot resume because the saved run config is missing: {config_path}"
            )
        with open(config_path, encoding="utf-8") as handle:
            saved_config = json.load(handle)
        saved_config.setdefault("seed", int(seed))
        if "normalization" in model_config:
            saved_mode = saved_normalization(saved_config)
            saved_config["normalization"] = saved_mode
            saved_config.setdefault("model_config", {}).setdefault("normalization", saved_mode)
        if saved_config != config:
            changed = []
            for key in sorted(set(saved_config) | set(config)):
                if saved_config.get(key) != config.get(key):
                    changed.append(
                        f"{key}: saved={saved_config.get(key)!r}, "
                        f"current={config.get(key)!r}"
                    )
            raise ValueError(
                "Current arguments do not match the saved run config:\n  "
                + "\n  ".join(changed)
            )
        print(f"Validated resume configuration: {config_path}")
    else:
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    np.save(os.path.join(save_dir, "latent_mean.npy"), h_mean)
    np.save(os.path.join(save_dir, "latent_std.npy"), h_std)
    if record_split_digests:
        write_split_manifest(save_dir, train_dataset, val_dataset, test_dataset, split_digests,
                             protocol="ws24_outer_refit_cv" if cv_refit is not None else "recorded_training_split")

    return (
        model,
        state,
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size,
        epochs,
        max_tokens,
    )

def save_loss_plot(loss_history, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.plot(loss_history["train_total"], label="train_total")

    if "train_mae" in loss_history:
        plt.plot(loss_history["train_mae"], label="train_mae")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, "train_loss.png"))
    plt.close()

    plt.figure(figsize=(10, 6))

    plt.plot(loss_history["val_total"], label="val_total")

    if "val_mae" in loss_history:
        plt.plot(loss_history["val_mae"], label="val_mae")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, "val_loss.png"))
    plt.close()

    plt.figure(figsize=(10, 6))

    plt.plot(loss_history["train_total"], label="train_total")
    plt.plot(loss_history["val_total"], label="val_total")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, "train_vs_val.png"))
    plt.close()


def train_model(
    model,
    state,
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size,
    max_tokens,
    epochs,
    save_dir="models/MOF_cgcnn_1",
    seed=0,
    max_atoms=None,
    include_atoms=False,
    resume=False,
    class_balance="none",
    selection_metric="loss",
    early_stopping_patience=0,
    early_stopping_min_delta=0.0,
    head_only_epochs=0,
    class_weight_power=1.0,
    classifier_only=False,
    checkpoint_tiebreak="first",
    calibrate_temperature=False,
    defer_test_evaluation=False,
    cv_refit_selection=None,
    cv_refit_stage="main",
):
    controls = training_controls(selection_metric, early_stopping_patience,
                                 early_stopping_min_delta, head_only_epochs, classifier_only, checkpoint_tiebreak)
    cv_refit = None
    if cv_refit_selection is not None:
        from mofmod_experiments.ws24_cv import load_refit_selection
        cv_refit = load_refit_selection(cv_refit_selection, cv_refit_stage, budget=epochs)
        if (len(val_dataset) or early_stopping_patience or calibrate_temperature
                or selection_metric != "macro_f1" or seed != cv_refit["outer_seed"]
                or bool(classifier_only) != (cv_refit_stage == "refinement")):
            raise ValueError("CV refits require no validation holdout, no early stopping and their saved seed")
        expected = json.loads(Path(cv_refit_selection).read_text())["partitions"]
        for name, examples in (("train", train_dataset), ("test", test_dataset)):
            if [str(ex["qmof_id"]) for ex in examples] != expected[name]:
                raise ValueError("Refit dataset membership differs from the CV contract")
        controls["cv_refit"] = cv_refit
    if defer_test_evaluation:
        if calibrate_temperature:
            raise ValueError("Deferred outer-test evaluation cannot calibrate on test exports")
        controls["defer_test_evaluation"] = True
    validate_classification_head(state.classification_head)
    if calibrate_temperature and (getattr(model, "task_type", "regression") != "classification"
            or getattr(model, "num_classes", None) != 4
            or getattr(model, "normalization", None) != "batch" or state.batch_stats is None):
        raise ValueError("WS24 temperature calibration requires four classes and corrected BatchNorm")
    if classifier_only:
        from MOFMOD.AtomicModels import MOF_AtomicBaseline_Model
        if (getattr(model, "task_type", "regression") != "classification"
                or ("backbone_train" not in inspect.signature(model.__call__).parameters
                    and not isinstance(model, MOF_AtomicBaseline_Model))):
            raise ValueError("Classifier-only refinement requires a supported classifier")
    state = state.replace(freeze_features=classifier_only)
    if selection_metric == "macro_f1" and getattr(model, "task_type", "regression") != "classification":
        raise ValueError("Macro-F1 selection requires classification")
    if head_only_epochs and (head_only_epochs >= epochs or "backbone_train" not in inspect.signature(model.__call__).parameters):
        raise ValueError("Head-only warmup requires a supported model and a shorter warmup than the epoch budget")
    os.makedirs(save_dir, exist_ok=True)
    if class_balance != "none" and getattr(model, "task_type", "regression") != "classification":
        raise ValueError("Class balancing requires classification")
    class_balancing = fit_class_balancing(
        train_dataset, getattr(model, "num_classes", None), class_balance,
        getattr(model, "classification_head", "softmax"), power=class_weight_power,
    )
    class_weights = (None if class_balancing is None or class_balancing["class_weights"] is None else
                     jnp.asarray(class_balancing["class_weights"], dtype=jnp.float32))
    class_counts = (jnp.asarray(class_balancing["class_counts"], dtype=jnp.float32)
                    if class_balance == "balanced_softmax" else None)

    model_class_name = model.__class__.__name__.lower()
    sync_batch_norm = state.batch_stats is not None or (
        model_class_name == "mof_hiercgcnn_full3body_model"
        and getattr(model, "normalization", "legacy_batch") == "legacy_batch"
    )

    local_devices = jax.local_devices()
    gpu_devices = [device for device in local_devices if device.platform == "gpu"]
    devices = gpu_devices if gpu_devices else local_devices[:1]
    num_devices = len(devices)
    data_parallel = num_devices > 1
    device = devices[0]
    if data_parallel:
        print(
            f"Data-parallel training enabled on {num_devices} GPUs; "
            f"global batch size={batch_size}, per-device batch tensor size="
            f"{(batch_size + num_devices - 1) // num_devices}."
        )
        parallel_train_step = jax.pmap(
            lambda replicated_state, sharded_batch, sharded_rng: (
                _data_parallel_train_step(
                    replicated_state,
                    sharded_batch,
                    sharded_rng,
                    num_devices=num_devices,
                    sync_batch_norm=sync_batch_norm,
                    class_weights=class_weights,
                    class_counts=class_counts,
                )
            ),
            axis_name="mofmod_devices",
            devices=devices,
        )
    else:
        parallel_train_step = None

    is_hier_model = model_class_name in [
        "mof_hiercgcnn_full3body_model",
        "mof_hieralignn_model",
    ] or (
        "hier" in model_class_name
        and ("cgcnn" in model_class_name or "alignn" in model_class_name)
    )

    if is_hier_model or getattr(model, "requires_atomic_inputs", False):
        include_atoms = True

        if max_atoms is None:
            if len(train_dataset) == 0 or "atom_z" not in train_dataset[0]:
                raise ValueError(
                    "Hierarchical model requires atom fields in the dataset, "
                    "but atom_z is missing."
                )

            if "_max_atoms" in train_dataset[0]:
                max_atoms = int(train_dataset[0]["_max_atoms"])
            else:
                all_sets = list(train_dataset) + list(val_dataset) + list(test_dataset)
                max_atoms = int(max(len(ex["atom_z"]) for ex in all_sets))

        print("Batching physical atom fields.")
        print(f"  max_atoms: {max_atoms}")
    else:
        include_atoms = False
        max_atoms = None

    dataset_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
    stream_batches = should_stream_dataset_batches(
        train_dataset,
        val_dataset,
        test_dataset,
    )

    def _stream_split(dataset, *, shuffle, shuffle_seed=None):
        return stream_device_batches(
            data_loader(
                dataset,
                batch_size=batch_size,
                max_tokens=max_tokens,
                shuffle=shuffle,
                max_atoms=max_atoms if include_atoms else None,
                include_atoms=include_atoms,
                shuffle_seed=shuffle_seed,
            ),
            device=device,
        )

    if stream_batches:
        val_batches = None
        test_batches = None
        print(
            "Large-dataset streaming enabled: "
            f"{dataset_size:,} molecules exceeds "
            f"{LARGE_DATASET_STREAMING_THRESHOLD:,}."
        )
        print("  Only the current batch is retained on the accelerator.")
    else:
        val_batches = device_put_batches(
            make_batches(
                val_dataset,
                batch_size=batch_size,
                max_tokens=max_tokens,
                drop_last=False,
                max_atoms=max_atoms if include_atoms else None,
                include_atoms=include_atoms,
            ),
            device=device,
        )
        test_batches = device_put_batches(
            make_batches(
                test_dataset,
                batch_size=batch_size,
                max_tokens=max_tokens,
                drop_last=False,
                max_atoms=max_atoms if include_atoms else None,
                include_atoms=include_atoms,
            ),
            device=device,
        )
        print(
            "Preloaded batching enabled: "
            f"{dataset_size:,} molecules does not exceed "
            f"{LARGE_DATASET_STREAMING_THRESHOLD:,}."
        )

    print(
        "Per-epoch metrics: training loss is accumulated during optimization; "
        "validation uses one complete evaluation pass."
    )


    best_val_loss = np.inf
    best_params = state.params
    best_batch_stats = state.batch_stats
    rng = jax.random.PRNGKey(seed)

    target_normalizer = infer_target_normalizer_from_dataset(train_dataset)
    if target_normalizer is not None:
        print("Using target denormalization for reporting:")
        print(f"  mean: {target_normalizer['mean']:.6f}")
        print(f"  std:  {target_normalizer['std']:.6f}")

    loss_history = {
        "train_total": [],
        "train_optimization_total": [],
        "val_total": [],
        "train_mae": [],
        "val_mae": [],
    }

    checkpoint_path = validate_training_restart_request(
        save_dir,
        resume=resume,
    )
    run_signature = {
        "model_class": model.__class__.__name__,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "max_tokens": int(max_tokens),
        "max_atoms": None if max_atoms is None else int(max_atoms),
        "seed": int(seed),
        "train_size": len(train_dataset),
        "validation_size": len(val_dataset),
        "test_size": len(test_dataset),
    }
    if hasattr(model, "normalization"):
        run_signature["normalization"] = validate_normalization(model.normalization)
    if class_balancing is not None:
        run_signature["class_balancing"] = class_balancing
    if controls != training_controls():
        run_signature["training_control"] = controls
    if getattr(model, "readout_dropout", 0):
        run_signature["readout_dropout"] = model.readout_dropout
    if state.label_smoothing:
        run_signature["label_smoothing"] = state.label_smoothing
    if getattr(model, "requires_atomic_inputs", False):
        run_signature["atomic_backbone"] = model.backbone
    if data_parallel:
        run_signature["num_devices"] = num_devices
        run_signature["sync_batch_norm"] = sync_batch_norm
    start_epoch = 0
    control_state = {"best_score": -np.inf if selection_metric == "macro_f1" else np.inf,
                     "best_epoch": None, "bad_epochs": 0, "stopped_early": False}
    if resume:
        restored = load_training_state_checkpoint(
            checkpoint_path,
            state_template=state,
            expected_signature=run_signature,
        )
        state = restored["state"]
        start_epoch = restored["next_epoch"]
        rng = restored["rng"]
        best_val_loss = restored["best_val_loss"]
        best_params = restored["best_params"]
        best_batch_stats = restored["best_batch_stats"]
        loss_history = restored["loss_history"]
        if restored["control_state"] is not None:
            control_state = restored["control_state"]
        elif controls != training_controls():
            raise ValueError("Checkpoint is missing early-stopping state")
        else:
            control_state["best_score"] = best_val_loss
        if start_epoch < 0 or start_epoch > epochs:
            raise ValueError(
                f"Checkpoint next_epoch={start_epoch} is outside 0..{epochs}."
            )
        print(
            f"Resumed exact training state at epoch {start_epoch}/{epochs} "
            f"(optimizer step {int(state.step)}; best val {best_val_loss:.6f})."
        )

    if data_parallel:
        state = jax.device_put_replicated(state, devices)

    stop_epoch = start_epoch if control_state["stopped_early"] else epochs
    for epoch in range(start_epoch, stop_epoch):
        state = state.replace(head_only=classifier_only or epoch < head_only_epochs)

        epoch_start = time.time()
        if stream_batches:
            train_batches = _stream_split(
                train_dataset,
                shuffle=True,
                shuffle_seed=seed + epoch,
            )
        else:
            train_batches = device_put_batches(
                data_loader(
                    train_dataset,
                    batch_size=batch_size,
                    max_tokens=max_tokens,
                    max_atoms=max_atoms if include_atoms else None,
                    include_atoms=include_atoms,
                    shuffle=True,
                    shuffle_seed=seed + epoch,
                ),
                device=device,
            )
        epoch_loss_sum = 0.0
        epoch_mae_sum = 0.0
        epoch_accuracy_sum = 0.0
        epoch_example_count = 0
        has_train_mae = False
        has_train_accuracy = False
        grad_norms = []

        for step, batch in enumerate(train_batches):
            rng, step_rng = jax.random.split(rng)
            if data_parallel:
                sharded_batch, current_batch_size = _shard_batch_for_devices(
                    batch,
                    devices,
                )
                per_device_rngs = jax.random.split(step_rng, num_devices)
                sharded_rngs = jax.device_put_sharded(
                    [per_device_rngs[index] for index in range(num_devices)],
                    devices,
                )
                state, metrics = parallel_train_step(
                    state,
                    sharded_batch,
                    sharded_rngs,
                )
            else:
                if class_counts is not None:
                    state, metrics = train_step(state, batch, step_rng, class_counts=class_counts)
                elif class_weights is None:
                    state, metrics = train_step(state, batch, step_rng)
                else:
                    state, metrics = train_step(state, batch, step_rng, class_weights)
                current_batch_size = int(batch["target"].shape[0])

            def metric_scalar(name):
                values = np.asarray(jax.device_get(metrics[name]))
                return float(values[0] if data_parallel else values)

            epoch_example_count += current_batch_size
            epoch_loss_sum += (
                metric_scalar("loss_total") * current_batch_size
            )
            if "mae" in metrics:
                has_train_mae = True
                epoch_mae_sum += metric_scalar("mae") * current_batch_size
            if "accuracy" in metrics:
                has_train_accuracy = True
                epoch_accuracy_sum += (
                    metric_scalar("accuracy") * current_batch_size
                )
            grad_norms.append(metric_scalar("grad_norm"))

        if epoch_example_count == 0:
            raise ValueError("Training epoch contained no examples")

        train_total = float(epoch_loss_sum / epoch_example_count)
        train_metrics = {"loss_total": train_total}
        if has_train_mae:
            train_metrics["mae"] = float(epoch_mae_sum / epoch_example_count)
        if has_train_accuracy:
            train_metrics["accuracy"] = float(
                epoch_accuracy_sum / epoch_example_count
            )
        if target_normalizer is not None and "mae" in train_metrics:
            target_std = float(target_normalizer["std"])
            train_metrics["raw_mse"] = float(train_total * target_std**2)
            train_metrics["raw_mae"] = float(
                train_metrics["mae"] * abs(target_std)
            )

        current_val_batches = (
            _stream_split(val_dataset, shuffle=False)
            if stream_batches
            else val_batches
        )
        evaluation_state = (
            _unreplicate_train_state(state) if data_parallel else state
        )
        val_metrics = {} if cv_refit is not None else evaluate_model_from_batches(
            evaluation_state,
            current_val_batches,
            target_normalizer=target_normalizer,
        )

        val_total = val_metrics.get("loss_total")

        if cv_refit is not None:
            print(f"epoch {epoch:03d} | time {time.time() - epoch_start:.2f}s | "
                  f"train_ce {train_total:.6f} | no validation holdout | CV checkpoint epoch "
                  f"{cv_refit['selected_epoch_one_based']}")
        elif "accuracy" in val_metrics:
            train_loss_name = ("train_balanced_softmax_ce" if class_counts is not None else
                               "train_ce" if class_weights is None else "train_weighted_ce")
            print(
                f"epoch {epoch:03d} | "
                f"time {time.time() - epoch_start:.2f}s | "
                f"{train_loss_name} {train_total:.6f} | "
                f"val_ce {val_total:.6f} | "
                f"train_acc {train_metrics['accuracy']:.6f} | "
                f"val_acc {val_metrics['accuracy']:.6f} | "
                f"val_macro_f1 {val_metrics['macro_f1']:.6f} | "
                f"grad {np.mean(grad_norms):.4f}"
            )
        elif target_normalizer is not None:
            print(
                f"epoch {epoch:03d} | "
                f"time {time.time() - epoch_start:.2f}s | "
                f"train_total_norm {train_total:.6f} | "
                f"val_total_norm {val_total:.6f} | "
                f"train_mae_norm {train_metrics['mae']:.6f} | "
                f"val_mae_norm {val_metrics['mae']:.6f} | "
                f"train_raw_mse {train_metrics['raw_mse']:.6f} | "
                f"val_raw_mse {val_metrics['raw_mse']:.6f} | "
                f"train_raw_mae {train_metrics['raw_mae']:.6f} | "
                f"val_raw_mae {val_metrics['raw_mae']:.6f} | "
                f"grad {np.mean(grad_norms):.4f}"
            )
        else:
            print(
                f"epoch {epoch:03d} | "
                f"time {time.time() - epoch_start:.2f}s | "
                f"train_total {train_total:.6f} | "
                f"val_total {val_total:.6f} | "
                f"train_mae {train_metrics['mae']:.6f} | "
                f"val_mae {val_metrics['mae']:.6f} | "
                f"grad {np.mean(grad_norms):.4f}"
            )

        loss_history["train_total"].append(train_total)
        # Backward-compatible alias: the conventional train loss is the
        # example-weighted optimization loss accumulated during this epoch.
        loss_history["train_optimization_total"].append(train_total)
        loss_history["val_total"].append(val_total)
        if "mae" in train_metrics:
            loss_history["train_mae"].append(train_metrics["mae"])
        if "mae" in val_metrics:
            loss_history["val_mae"].append(val_metrics["mae"])
        if "accuracy" in train_metrics:
            loss_history.setdefault("train_accuracy", []).append(train_metrics["accuracy"])
        if "accuracy" in val_metrics:
            loss_history.setdefault("val_accuracy", []).append(val_metrics["accuracy"])
            loss_history.setdefault("val_macro_f1", []).append(val_metrics["macro_f1"])
        if "raw_mse" in train_metrics:
            loss_history.setdefault("train_raw_mse", []).append(train_metrics["raw_mse"])
            loss_history.setdefault("train_raw_mae", []).append(train_metrics["raw_mae"])
        if "raw_mse" in val_metrics:
            loss_history.setdefault("val_raw_mse", []).append(val_metrics["raw_mse"])
            loss_history.setdefault("val_raw_mae", []).append(val_metrics["raw_mae"])


        score = 0.0 if cv_refit is not None else float(val_metrics["macro_f1"] if selection_metric == "macro_f1" else val_total)
        best_score = control_state["best_score"]
        if cv_refit is not None:
            improved = epoch + 1 == cv_refit["selected_epoch_one_based"]
        else:
            improved = checkpoint_improved(score, val_total, best_score, best_val_loss,
                selection_metric=selection_metric, min_delta=early_stopping_min_delta,
                tiebreak=checkpoint_tiebreak)
        if improved:
            best_val_loss = 0.0 if cv_refit is not None else val_total
            control_state.update(best_score=score, best_epoch=epoch, bad_epochs=0)
            best_params = jax.tree_util.tree_map(
                lambda x: x.copy(), evaluation_state.params
            )
            best_batch_stats = evaluation_state.batch_stats
            save_model(best_params, os.path.join(save_dir, "best_model.msgpack"))
            save_model_statistics(best_params, best_batch_stats, save_dir)
            print("Saved precommitted inner-CV checkpoint" if cv_refit is not None else
                  f"Saved best model (validation {selection_metric}={score:.6f})")
        else:
            control_state["bad_epochs"] += 1
        control_state["stopped_early"] = bool(
            early_stopping_patience and control_state["bad_epochs"] >= early_stopping_patience
            and epoch + 1 >= head_only_epochs
        )

        save_training_state_checkpoint(
            checkpoint_path,
            state=evaluation_state,
            next_epoch=epoch + 1,
            rng=rng,
            best_val_loss=best_val_loss,
            best_params=best_params,
            loss_history=loss_history,
            run_signature=run_signature,
            best_batch_stats=best_batch_stats,
            control_state=control_state,
        )
        with open(os.path.join(save_dir, "history.json"), "w") as handle:
            json.dump(loss_history, handle, indent=2)
        print(f"Saved resume checkpoint after epoch {epoch:03d}")
        if control_state["stopped_early"]:
            print(f"Early stopping after {epoch + 1} epochs with {control_state['bad_epochs']} stale epochs")
            break

    final_state = _unreplicate_train_state(state) if data_parallel else state
    save_checkpoint(
        final_state.params,
        final_state.opt_state,
        os.path.join(save_dir, "last.ckpt"),
    )
    save_loss_plot(loss_history, save_dir)

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(loss_history, f, indent=2)

    best_state = final_state.replace(params=best_params, batch_stats=best_batch_stats,
                                     head_only=False, freeze_features=False)
    if controls != training_controls():
        summary = {**controls, **control_state, "epochs_completed": len(loss_history["val_total"]),
                   "epoch_budget": epochs, "epoch_indexing": "zero_based",
                   "best_checkpoint_validation_loss": None if cv_refit is not None else float(best_val_loss)}
        with open(os.path.join(save_dir, "training_summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
    if calibrate_temperature and (Path(save_dir) / "temperature_scaling/temperature_scaling.json").is_file():
        published = load_best_model_state(best_state, save_dir)
        expected = jax.tree_util.tree_leaves((best_params, best_batch_stats))
        existing = jax.tree_util.tree_leaves((published.params, published.batch_stats))
        if len(expected) != len(existing) or not all(np.array_equal(a, b) for a, b in zip(expected, existing)):
            raise ValueError("Selected checkpoint changed after calibration. Use a new run directory")
        # Restoring can reorder serialized keys without changing the arrays.
        # Keep the checkpoint bytes that identify the completed calibration.
    else:
        save_model(best_params, f"{save_dir}/best_model.msgpack")
        save_model_statistics(best_params, best_batch_stats, save_dir)

    if stream_batches:
        final_train_batches = _stream_split(train_dataset, shuffle=False)
        final_val_batches = _stream_split(val_dataset, shuffle=False)
        final_test_batches = _stream_split(test_dataset, shuffle=False)
    else:
        final_train_batches = device_put_batches(
            make_batches(
                train_dataset,
                batch_size=batch_size,
                max_tokens=max_tokens,
                drop_last=False,
                max_atoms=max_atoms if include_atoms else None,
                include_atoms=include_atoms,
            ),
            device=device,
        )
        final_val_batches = val_batches
        final_test_batches = test_batches
    final_train = evaluate_model_from_batches(
        best_state,
        final_train_batches,
        target_normalizer=target_normalizer,
    )
    final_val = {} if cv_refit is not None else evaluate_model_from_batches(
        best_state,
        final_val_batches,
        target_normalizer=target_normalizer,
    )
    final_test = {} if defer_test_evaluation else evaluate_model_from_batches(
        best_state,
        final_test_batches,
        target_normalizer=target_normalizer,
    )

    print_metrics_block("train", final_train)
    if cv_refit is None:
        print_metrics_block("validation", final_val)
    if not defer_test_evaluation:
        print_metrics_block("test", final_test)

    with open(os.path.join(save_dir, "final_metrics.json"), "w") as handle:
        json.dump(
            {
                "train": final_train,
                "validation": final_val,
                "test": final_test,
            },
            handle,
            indent=2,
        )

    if defer_test_evaluation:
        if val_dataset and getattr(model, "task_type", "regression") == "classification":
            truth, prediction, probability = collect_predictions(
                best_state, val_dataset, batch_size, max_tokens,
                max_atoms=max_atoms if include_atoms else None, include_atoms=include_atoms,
                return_probabilities=True,
            )
            np.savez(os.path.join(save_dir, "classification_predictions_validation.npz"),
                y_true=truth, y_pred=prediction, probabilities=probability,
                qmof_id=np.asarray([str(example["qmof_id"]) for example in val_dataset]))
        print("Outer test evaluation deferred. Validation-only artifacts saved.")
        return best_state

    if final_test.get("accuracy") is not None:
        collected = collect_predictions(
            best_state,
            test_dataset,
            batch_size=batch_size,
            max_tokens=max_tokens,
            max_atoms=max_atoms if include_atoms else None,
            include_atoms=include_atoms,
            target_normalizer=None,
            return_probabilities=True,
            return_logits=calibrate_temperature,
        )
        y_true, y_pred, probabilities = collected[:3]
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(model.num_classes))
        np.save(os.path.join(save_dir, "confusion_matrix_test.npy"), cm)
        identifiers = ({"qmof_id": np.asarray([str(example["qmof_id"]) for example in test_dataset])}
                       if all("qmof_id" in example for example in test_dataset) else {})
        logit_export = {}
        if calibrate_temperature:
            checkpoint_digest = hashlib.sha256((Path(save_dir) / "best_model_state.msgpack").read_bytes()).hexdigest()
            logit_export = {"logits": collected[3], "partition": np.asarray("test"),
                            "checkpoint_sha256": np.asarray(checkpoint_digest)}
        np.savez(
            os.path.join(save_dir, "classification_predictions_test.npz"),
            y_true=y_true,
            y_pred=y_pred,
            probabilities=probabilities,
            classification_head=np.asarray(state.classification_head),
            **identifiers,
            **logit_export,
        )
        if calibrate_temperature:
            truth, prediction, probability, logits = collect_predictions(
                best_state, val_dataset, batch_size, max_tokens,
                max_atoms=max_atoms if include_atoms else None, include_atoms=include_atoms,
                return_probabilities=True, return_logits=True,
            )
            np.savez(os.path.join(save_dir, "classification_predictions_validation.npz"),
                y_true=truth, y_pred=prediction, probabilities=probability, logits=logits,
                qmof_id=np.asarray([str(example["qmof_id"]) for example in val_dataset]),
                classification_head=np.asarray(state.classification_head), partition=np.asarray("validation"),
                checkpoint_sha256=np.asarray(checkpoint_digest))
            from mofmod_experiments.calibration import calibrate_ws24_run
            calibrate_ws24_run(save_dir)
        print("Saved classification predictions and confusion matrix.")
    else:
        y_true, y_pred = collect_predictions(
            best_state,
            test_dataset,
            batch_size=batch_size,
            max_tokens=max_tokens,
            max_atoms=max_atoms if include_atoms else None,
            include_atoms=include_atoms,
            target_normalizer=target_normalizer,
        )

        np.savez_compressed(
            os.path.join(save_dir, "regression_predictions_test.npz"),
            y_true=np.asarray(y_true),
            y_pred=np.asarray(y_pred),
            qmof_id=np.asarray([str(example["qmof_id"]) for example in test_dataset]),
        )
        save_parity_plot(
            y_true,
            y_pred,
            os.path.join(save_dir, "parity_test.png"),
        )

        y_true, y_pred = collect_predictions(
            best_state,
            train_dataset,
            batch_size=batch_size,
            max_tokens=max_tokens,
            max_atoms=max_atoms if include_atoms else None,
            include_atoms=include_atoms,
            target_normalizer=target_normalizer,
        )

        save_parity_plot(
            y_true,
            y_pred,
            os.path.join(save_dir, "parity_train.png"),
        )

        print("Saved parity plot.")

    return best_state




def subtract_per_species_energy_baseline(dataset, target_key="y", alpha=1e-6):
    """
    Fits a composition-only baseline:

        U ≈ sum_s N_s * eps_s

    Then replaces U with residual:

        U_residual = U - sum_s N_s * eps_s

    Each dataset item must contain:
        x["species"] : (num_atoms,) atomic numbers
        x[target_key] or x["y"] : scalar target
    """

    max_z = max(int(np.max(x["species"])) for x in dataset)
    species = np.arange(1, max_z + 1, dtype=np.int32)

    counts = np.zeros((len(dataset), max_z), dtype=np.float64)
    targets = np.zeros((len(dataset),), dtype=np.float64)

    for i, ex in enumerate(dataset):
        z = np.asarray(ex["species"], dtype=np.int32)
        counts[i] = np.sum(z[:, None] == species[None, :], axis=0)

        if target_key in ex:
            targets[i] = float(ex[target_key])
        else:
            targets[i] = float(ex["y"])

    model = linear_model.Ridge(
        alpha=alpha,
        fit_intercept=False,
        positive=True,
    )

    model.fit(-counts, targets)

    per_species_energy = -model.coef_
    baseline = counts @ per_species_energy

    print("Per-species energy baseline:")
    for z, e in zip(species, per_species_energy):
        if np.any(counts[:, z - 1] > 0):
            print(f"  Z={z}: {e:.8f}")

    print("Original target mean:", float(np.mean(targets)))
    print("Residual target mean:", float(np.mean(targets - baseline)))
    print("Residual target std:", float(np.std(targets - baseline)))

    corrected = []
    for ex, residual in zip(dataset, targets - baseline):
        y = dict(ex)
        y["raw_y"] = float(ex.get(target_key, ex.get("y")))
        y["composition_baseline"] = float(y["raw_y"] - residual)
        y["y"] = float(residual)
        corrected.append(y)

    baseline_info = {
        "species": species.tolist(),
        "per_species_energy": per_species_energy.tolist(),
        "alpha": alpha,
    }

    return corrected, baseline_info


def save_parity_plot(y_true, y_pred, save_path):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())

    plt.figure(figsize=(7, 7))

    plt.scatter(
        y_true,
        y_pred,
        s=12,
        alpha=0.6,
    )

    plt.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
    )

    plt.xlabel("Reference")
    plt.ylabel("Prediction")
    plt.title(f"Parity Plot\nMAE={mae:.6f}  RMSE={rmse:.6f}")

    plt.xlim(lo, hi)
    plt.ylim(lo, hi)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
