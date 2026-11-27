from __future__ import annotations
from dataclasses import dataclass
import pdb
from typing import Dict, Any, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn
import numpy as np
from collections import defaultdict, deque


MAX_VALENCE = {
    "C": 4,
    "N": 3,
    "O": 2,
    "S": 6,
    "P": 5,
    "F": 1,
    "Cl": 1,
    "Br": 1,
    "I": 1
}


# Config constants (set these from dataset stats)

MAX_ATOMS = 256
MAX_ATOM_EDGES = 256

MAX_MOTIFS = 64
MAX_MOTIF_EDGES = 128

MAX_STEPS = MAX_MOTIFS

MAX_NEW_ATOMS = 64
MAX_NEW_EDGES = 64

MAX_NEW_ANCHORS = 16
MAX_PART_ANCHORS = 32
NUM_BOND_TYPES = 4


# Padding helpers

def pad_mask(n: int, max_n: int) -> np.ndarray:
    out = np.zeros((max_n,), dtype=np.float32)
    out[: min(n, max_n)] = 1.0
    return out

def pad_int(arr, max_n: int) -> np.ndarray:
    out = np.zeros((max_n,), dtype=np.int32)
    n = min(len(arr), max_n)
    out[:n] = np.asarray(arr[:n], dtype=np.int32)
    return out

def pad_atoms(atom_x: np.ndarray) -> np.ndarray:
    F = atom_x.shape[1]
    out = np.zeros((MAX_ATOMS, F), dtype=np.float32)
    n = min(atom_x.shape[0], MAX_ATOMS)
    out[:n] = atom_x[:n]
    return out

def pad_edges(edges: np.ndarray, max_e: int) -> np.ndarray:
    out = np.zeros((max_e,), dtype=np.int32)
    n = min(len(edges), max_e)
    out[:n] = np.asarray(edges[:n], dtype=np.int32)
    return out

def pad_edge_feats(edge_feats: np.ndarray, max_e: int) -> np.ndarray:
    F = edge_feats.shape[1]
    out = np.zeros((max_e, F), dtype=edge_feats.dtype)
    n = min(edge_feats.shape[0], max_e)
    out[:n] = edge_feats[:n]
    return out

def pad_2d(arr: np.ndarray, max0: int, max1: int) -> np.ndarray:
    out = np.zeros((max0, max1), dtype=arr.dtype)
    n0 = min(arr.shape[0], max0)
    n1 = min(arr.shape[1], max1)
    out[:n0, :n1] = arr[:n0, :n1]
    return out

def pad_3d(arr: np.ndarray, max0: int, max1: int) -> np.ndarray:
    F = arr.shape[2]
    out = np.zeros((max0, max1, F), dtype=arr.dtype)
    n0 = min(arr.shape[0], max0)
    n1 = min(arr.shape[1], max1)
    out[:n0, :n1] = arr[:n0, :n1]
    return out

def pad_2d_int_fill(arr: np.ndarray, max0: int, max1: int, fill: int = -1) -> np.ndarray:
    out = np.full((max0, max1), fill, dtype=np.int32)
    n0 = min(arr.shape[0], max0)
    n1 = min(arr.shape[1], max1)
    out[:n0, :n1] = arr[:n0, :n1]
    return out

def pad_3d_float_fill(arr: np.ndarray, max0: int, max1: int, max2: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((max0, max1, max2), fill, dtype=np.float32)
    n0 = min(arr.shape[0], max0)
    n1 = min(arr.shape[1], max1)
    n2 = min(arr.shape[2], max2)
    out[:n0, :n1, :n2] = arr[:n0, :n1, :n2]
    return out


class PaddingCapacityError(ValueError):
    """A valid input exceeds the fixed checkpoint's tensor capacities."""


@dataclass(frozen=True)
class EncoderBatchPadding:
    """Inference-only graph capacities; decoder step tensors are not needed."""

    max_atoms: int = MAX_ATOMS
    max_atom_edges: int = MAX_ATOM_EDGES
    max_motifs: int = MAX_MOTIFS
    max_motif_edges: int = MAX_MOTIF_EDGES

    @classmethod
    def from_molecules(cls, molecules):
        return cls(
            max_atoms=max((int(mol.num_atoms) for mol in molecules), default=0),
            max_atom_edges=max((len(mol.atom_s) for mol in molecules), default=0),
            max_motifs=max((int(mol.num_motifs) for mol in molecules), default=0),
            max_motif_edges=max((len(mol.motif_s) for mol in molecules), default=0),
        )

    def to_dict(self):
        return {
            "max_atoms": self.max_atoms,
            "max_atom_edges": self.max_atom_edges,
            "max_motifs": self.max_motifs,
            "max_motif_edges": self.max_motif_edges,
        }


def build_encoder_batch(mol, padding: EncoderBatchPadding | None = None) -> Dict[str, np.ndarray]:
    """Pad only the graph inputs consumed by encode_full, without truncation."""
    padding = padding or EncoderBatchPadding()
    required = EncoderBatchPadding.from_molecules([mol])
    for name, actual in required.to_dict().items():
        limit = getattr(padding, name)
        if actual > limit:
            raise PaddingCapacityError(
                f"{name} requires {actual} entries but encoder padding allows "
                f"{limit}; refusing to truncate"
            )
    if getattr(mol, "motif_multigraph", False):
        if mol.motif_atom_edge_idx and max(mol.motif_atom_edge_idx) >= len(mol.atom_s):
            raise ValueError("motif multigraph references a missing atom edge")

    atom_x = pad_2d(
        np.asarray(mol.atom_x, dtype=np.float32),
        padding.max_atoms,
        mol.atom_x.shape[1],
    )
    atom_extra = getattr(mol, "atom_extra", None)
    if atom_extra is not None:
        extra = np.asarray(atom_extra, dtype=np.float32)
        if extra.shape[0] != mol.num_atoms:
            raise ValueError("atom_extra must have one row per atom")
        atom_x = np.concatenate(
            [atom_x, pad_2d(extra, padding.max_atoms, extra.shape[1])], axis=1
        )

    return {
        "atom_x": atom_x,
        "atom_s": pad_edges(mol.atom_s, padding.max_atom_edges),
        "atom_r": pad_edges(mol.atom_r, padding.max_atom_edges),
        "atom_e": pad_edge_feats(mol.atom_e, padding.max_atom_edges),
        "atom_node_mask": pad_mask(mol.num_atoms, padding.max_atoms),
        "atom_edge_mask": pad_mask(len(mol.atom_s), padding.max_atom_edges),
        "atom_to_motif": pad_int(mol.atom_to_motif, padding.max_atoms),
        "motif_type": pad_int(mol.motif_type, padding.max_motifs),
        "motif_mask": pad_mask(mol.num_motifs, padding.max_motifs),
        "motif_s": pad_edges(mol.motif_s, padding.max_motif_edges),
        "motif_r": pad_edges(mol.motif_r, padding.max_motif_edges),
        "motif_e": pad_edge_feats(mol.motif_e, padding.max_motif_edges),
        "motif_atom_edge_idx": pad_int(
            mol.motif_atom_edge_idx, padding.max_motif_edges
        ),
        "motif_edge_mask": pad_mask(len(mol.motif_s), padding.max_motif_edges),
        "n_motifs": np.int32(mol.num_motifs),
        "total_charge": np.asarray(mol.total_charge, dtype=np.float32),
        "logp": np.asarray(mol.logp, dtype=np.float32),
        "qed": np.asarray(getattr(mol, "qed", 0.0), dtype=np.float32),
        "sas": np.asarray(getattr(mol, "sas", 0.0), dtype=np.float32),
    }


def build_batch(mol) -> Dict[str, np.ndarray]:
    batch: Dict[str, np.ndarray] = {}

    limits = {
        "atoms": (int(mol.num_atoms), MAX_ATOMS),
        "atom edges": (len(mol.atom_s), MAX_ATOM_EDGES),
        "motifs": (int(mol.num_motifs), MAX_MOTIFS),
        "motif edges": (len(mol.motif_s), MAX_MOTIF_EDGES),
        "decode steps": (int(mol.T), MAX_STEPS),
    }
    for label, (actual, limit) in limits.items():
        if actual > limit:
            raise PaddingCapacityError(
                f"{label} requires {actual} entries but latent-utility "
                f"checkpoint padding allows {limit}; refusing to truncate"
            )
    for step in range(int(mol.T)):
        step_limits = {
            "new atoms": (len(mol.new_atom_x[step]), MAX_NEW_ATOMS),
            "new atom edges": (len(mol.new_atom_s[step]), MAX_NEW_EDGES),
            "new anchors": (len(mol.new_anchor_indices[step]), MAX_NEW_ANCHORS),
            "partial anchors": (len(mol.part_anchor_indices[step]), MAX_PART_ANCHORS),
        }
        for label, (actual, limit) in step_limits.items():
            if actual > limit:
                raise PaddingCapacityError(
                    f"step {step} {label} requires {actual} entries but "
                    f"latent-utility checkpoint padding allows {limit}; "
                    "refusing to truncate"
                )

    if getattr(mol, "motif_multigraph", False):
        if len(mol.motif_s) > MAX_MOTIF_EDGES:
            raise ValueError(
                f"motif multigraph has {len(mol.motif_s)} directed edges, "
                f"exceeding MAX_MOTIF_EDGES={MAX_MOTIF_EDGES}"
            )
        if mol.motif_atom_edge_idx and max(mol.motif_atom_edge_idx) >= MAX_ATOM_EDGES:
            raise ValueError(
                "motif multigraph references an atom edge beyond "
                f"MAX_ATOM_EDGES={MAX_ATOM_EDGES}"
            )

    # Base atom features [atomic_num, hydrogen]; optionally append extra
    # continuous per-atom channels (mol.atom_extra, e.g. SIMG features).
    atom_x = pad_atoms(mol.atom_x)
    atom_extra = getattr(mol, "atom_extra", None)
    if atom_extra is not None:
        K = atom_extra.shape[1]
        extra_pad = np.zeros((MAX_ATOMS, K), dtype=np.float32)
        ne = min(atom_extra.shape[0], MAX_ATOMS)
        extra_pad[:ne] = atom_extra[:ne]
        atom_x = np.concatenate([atom_x, extra_pad], axis=1)
    batch["atom_x"] = atom_x
    batch["atom_s"] = pad_edges(mol.atom_s, MAX_ATOM_EDGES)
    batch["atom_r"] = pad_edges(mol.atom_r, MAX_ATOM_EDGES)
    batch["atom_e"] = pad_edge_feats(mol.atom_e, MAX_ATOM_EDGES)

    batch["atom_node_mask"] = pad_mask(mol.num_atoms, MAX_ATOMS)
    batch["atom_edge_mask"] = pad_mask(len(mol.atom_s), MAX_ATOM_EDGES)
    batch["atom_to_motif"] = pad_int(mol.atom_to_motif, MAX_ATOMS)

    batch["motif_type"] = pad_int(mol.motif_type, MAX_MOTIFS)
    batch["motif_mask"] = pad_mask(mol.num_motifs, MAX_MOTIFS)

    batch["motif_s"] = pad_edges(mol.motif_s, MAX_MOTIF_EDGES)
    batch["motif_r"] = pad_edges(mol.motif_r, MAX_MOTIF_EDGES)
    batch["motif_e"] = pad_edge_feats(mol.motif_e, MAX_MOTIF_EDGES)
    batch["motif_atom_edge_idx"] = pad_int(
        mol.motif_atom_edge_idx, MAX_MOTIF_EDGES)
    batch["motif_edge_mask"] = pad_mask(len(mol.motif_s), MAX_MOTIF_EDGES)

    batch["root_id"] = np.int32(mol.root_id)
    batch["n_motifs"] = np.int32(mol.num_motifs)
    batch["total_charge"] = np.array(mol.total_charge, dtype=np.float32)
    # Optional per-molecule property targets; 0.0 for SMILES-only data. qed/sas
    # are cheap scalars carried for every batch (used by the extra property
    # heads and the multi-feature contrastive similarity when enabled).
    batch["logp"] = np.array(mol.logp, dtype=np.float32)
    batch["qed"] = np.array(getattr(mol, "qed", 0.0), dtype=np.float32)
    batch["sas"] = np.array(getattr(mol, "sas", 0.0), dtype=np.float32)

    # Optional structural fingerprint (n_bits,) -- only present when the builder
    # was created with_fingerprint=True (the graph-similarity contrastive run).
    fingerprint = getattr(mol, "fingerprint", None)
    if fingerprint is not None:
        batch["fp"] = np.asarray(fingerprint, dtype=np.float32)

    batch["step_mask"] = pad_mask(mol.T, MAX_STEPS)
    batch["last_motif_id"] = pad_int(mol.last_ids, MAX_STEPS)
    batch["y_next_motif_type"] = pad_int(mol.next_types, MAX_STEPS)

    part_atom_node_mask = np.zeros((MAX_STEPS, MAX_ATOMS), np.float32)
    part_atom_edge_mask = np.zeros((MAX_STEPS, MAX_ATOM_EDGES), np.float32)
    part_motif_mask = np.zeros((MAX_STEPS, MAX_MOTIFS), np.float32)
    part_motif_edge_mask = np.zeros((MAX_STEPS, MAX_MOTIF_EDGES), np.float32)

    # Match the (possibly widened) atom_x feature dim. Extra channels for the
    # new-motif atoms stay zero (only the base columns are filled below).
    _f0 = mol.atom_x.shape[-1]
    _kextra = atom_extra.shape[1] if atom_extra is not None else 0
    new_atom_x = np.zeros((MAX_STEPS, MAX_NEW_ATOMS, _f0 + _kextra), np.float32)
    new_atom_s = np.zeros((MAX_STEPS, MAX_NEW_EDGES), np.int32)
    new_atom_r = np.zeros((MAX_STEPS, MAX_NEW_EDGES), np.int32)
    # Match the (possibly widened, A1 bond arm) atom_e feature dim -- was
    # hardcoded to width 1, which mismatched a widened mol.atom_e and broke the
    # decoder's new-motif re-encoding path. Also follow atom_e's dtype: the SIMG
    # bond arm makes atom_e float32 (continuous orbital features), so new_atom_e
    # must be float32 too or the assignment below would truncate to int.
    _fb = mol.atom_e.shape[-1]
    new_atom_e = np.zeros((MAX_STEPS, MAX_NEW_EDGES, _fb), mol.atom_e.dtype)

    new_atom_node_mask = np.zeros((MAX_STEPS, MAX_NEW_ATOMS), np.float32)
    new_atom_edge_mask = np.zeros((MAX_STEPS, MAX_NEW_EDGES), np.float32)

    new_anchor_indices = np.full((MAX_STEPS, MAX_NEW_ANCHORS), -1, np.int32)
    part_anchor_indices = np.full((MAX_STEPS, MAX_PART_ANCHORS), -1, np.int32)
    part_anchor_use_count = np.zeros((MAX_STEPS, MAX_PART_ANCHORS), np.float32)

    new_anchor_role = np.full((MAX_STEPS, MAX_NEW_ANCHORS), -1, np.int32)
    part_anchor_role = np.full((MAX_STEPS, MAX_PART_ANCHORS), -1, np.int32)
    part_anchor_motif_type = np.full((MAX_STEPS, MAX_PART_ANCHORS), -1, np.int32)

    anchor_valence_mask = np.zeros(
        (MAX_STEPS, MAX_NEW_ANCHORS, MAX_PART_ANCHORS), np.float32
    )

    for t in range(min(mol.T, MAX_STEPS)):
        n = min(len(mol.part_atom_node_mask[t]), MAX_ATOMS)
        part_atom_node_mask[t, :n] = mol.part_atom_node_mask[t][:n]

        n = min(len(mol.part_atom_edge_mask[t]), MAX_ATOM_EDGES)
        part_atom_edge_mask[t, :n] = mol.part_atom_edge_mask[t][:n]

        n = min(len(mol.part_motif_mask[t]), MAX_MOTIFS)
        part_motif_mask[t, :n] = mol.part_motif_mask[t][:n]

        n = min(len(mol.part_motif_edge_mask[t]), MAX_MOTIF_EDGES)
        part_motif_edge_mask[t, :n] = mol.part_motif_edge_mask[t][:n]

        ax = mol.new_atom_x[t]
        n = min(len(ax), MAX_NEW_ATOMS)
        new_atom_x[t, :n, :_f0] = ax[:n]

        s = mol.new_atom_s[t]
        r = mol.new_atom_r[t]
        e = mol.new_atom_e[t]

        m = min(len(s), MAX_NEW_EDGES)
        new_atom_s[t, :m] = s[:m]
        new_atom_r[t, :m] = r[:m]

        if len(e) > 0:
            new_atom_e[t, :m] = e[:m]

        n = min(len(mol.new_atom_node_mask[t]), MAX_NEW_ATOMS)
        new_atom_node_mask[t, :n] = mol.new_atom_node_mask[t][:n]

        n = min(len(mol.new_atom_edge_mask[t]), MAX_NEW_EDGES)
        new_atom_edge_mask[t, :n] = mol.new_atom_edge_mask[t][:n]

        a = mol.new_anchor_indices[t]
        n = min(len(a), MAX_NEW_ANCHORS)
        new_anchor_indices[t, :n] = a[:n]

        a = mol.part_anchor_indices[t]
        n = min(len(a), MAX_PART_ANCHORS)
        part_anchor_indices[t, :n] = a[:n]

        c = mol.part_anchor_use_count[t]
        n = min(len(c), MAX_PART_ANCHORS)
        part_anchor_use_count[t, :n] = c[:n]

        nr = mol.new_anchor_role[t]
        n = min(len(nr), MAX_NEW_ANCHORS)
        new_anchor_role[t, :n] = np.asarray(nr[:n], dtype=np.int32)

        pr = mol.part_anchor_role[t]
        n = min(len(pr), MAX_PART_ANCHORS)
        part_anchor_role[t, :n] = np.asarray(pr[:n], dtype=np.int32)

        pt = mol.part_anchor_motif_type[t]
        n = min(len(pt), MAX_PART_ANCHORS)
        part_anchor_motif_type[t, :n] = np.asarray(pt[:n], dtype=np.int32)

        mask = mol.anchor_valence_mask[t]
        a = min(mask.shape[0], MAX_NEW_ANCHORS)
        b = min(mask.shape[1], MAX_PART_ANCHORS)
        anchor_valence_mask[t, :a, :b] = mask[:a, :b]

    batch["part_atom_node_mask"] = part_atom_node_mask
    batch["part_atom_edge_mask"] = part_atom_edge_mask
    batch["part_motif_mask"] = part_motif_mask
    batch["part_motif_edge_mask"] = part_motif_edge_mask

    batch["new_atom_x"] = new_atom_x
    batch["new_atom_s"] = new_atom_s
    batch["new_atom_r"] = new_atom_r
    batch["new_atom_e"] = new_atom_e

    batch["new_atom_node_mask"] = new_atom_node_mask
    batch["new_atom_edge_mask"] = new_atom_edge_mask

    batch["new_anchor_indices"] = new_anchor_indices
    batch["part_anchor_indices"] = part_anchor_indices
    batch["part_anchor_use_count"] = part_anchor_use_count

    batch["new_anchor_role"] = new_anchor_role
    batch["part_anchor_role"] = part_anchor_role
    batch["part_anchor_motif_type"] = part_anchor_motif_type

    batch["y_attach_i"] = pad_int(mol.attach_i, MAX_STEPS)
    batch["y_attach_j"] = pad_int(mol.attach_j, MAX_STEPS)
    batch["y_attach_bond_type"] = pad_int(
        getattr(mol, "attach_bond_type", [1] * mol.T), MAX_STEPS
    )

    batch["anchor_valence_mask"] = anchor_valence_mask

    return batch


class ChargeHead(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h_root: jnp.ndarray) -> jnp.ndarray:
        x = nn.Dense(self.hidden_dim)(h_root)
        x = nn.relu(x)
        x = nn.Dense(
            1,
            kernel_init=nn.initializers.normal(1e-3),
            bias_init=nn.initializers.zeros,
        )(x)
        return x.squeeze(-1)


class MPNLayer(nn.Module):
    hidden_dim: int
    # When True, aggregate neighbour messages with a learned attention weight
    # (GAT-style segment-softmax over edges sharing a receiver) instead of the
    # degree-mean. attention=False reproduces the original layer exactly.
    attention: bool = False
    # Independent receiver-normalised attention heads. One head preserves the
    # original attention parameter shapes and arithmetic exactly.
    num_heads: int = 1

    @nn.compact
    def __call__(self, h, s, r, e, node_mask, edge_mask):
        """
        h: (B, N, H)
        s: (B, E)
        r: (B, E)
        e: (B, E, F)
        node_mask: (B, N)
        edge_mask: (B, E)
        """
        B, N, _ = h.shape
        batch_idx = jnp.arange(B)[:, None]

        hs = jnp.take_along_axis(h, s[..., None], axis=1)
        hr = jnp.take_along_axis(h, r[..., None], axis=1)

        m_in = jnp.concatenate([hs, hr, e], axis=-1)
        m = nn.Dense(self.hidden_dim)(m_in)
        m = nn.relu(m)
        m = m * edge_mask[..., None]

        agg = jnp.zeros((B, N, self.hidden_dim), dtype=h.dtype)

        if self.attention:
            if self.hidden_dim % self.num_heads != 0:
                raise ValueError(
                    f"hidden_dim={self.hidden_dim} must be divisible by "
                    f"num_heads={self.num_heads}"
                )
            # Per-edge attention logit, normalised with a segment-softmax over
            # the edges that share a receiver r (max-shifted per receiver for
            # numerical stability). Padding edges (edge_mask=0) get logit -1e9
            # so their exp weight is 0 and they neither shift the max nor add to
            # the denominator -- the weighted sum then replaces the degree-mean.
            score = nn.Dense(self.num_heads)(m_in)
            score = jnp.where(edge_mask[..., None] > 0, score, -1e9)

            seg_max = jnp.full((B, N, self.num_heads), -1e9, dtype=h.dtype)
            seg_max = seg_max.at[batch_idx, r].max(score)
            score = score - jax.lax.stop_gradient(
                jnp.take_along_axis(seg_max, r[..., None], axis=1)
            )
            exp_score = jnp.exp(score) * edge_mask[..., None]

            denom = jnp.zeros((B, N, self.num_heads), dtype=h.dtype)
            denom = denom.at[batch_idx, r].add(exp_score)
            alpha = exp_score / jnp.maximum(
                jnp.take_along_axis(denom, r[..., None], axis=1), 1e-6
            )
            head_dim = self.hidden_dim // self.num_heads
            m_heads = m.reshape(B, m.shape[1], self.num_heads, head_dim)
            agg_heads = jnp.zeros(
                (B, N, self.num_heads, head_dim), dtype=h.dtype
            )
            agg_heads = agg_heads.at[batch_idx, r].add(
                m_heads * alpha[..., None]
            )
            agg = agg_heads.reshape(B, N, self.hidden_dim)
        else:
            agg = agg.at[batch_idx, r].add(m)
            deg = jnp.zeros((B, N), dtype=h.dtype)
            deg = deg.at[batch_idx, r].add(edge_mask)
            deg = jnp.maximum(deg, 1.0)
            agg = agg / deg[..., None]

        out = nn.Dense(self.hidden_dim)(jnp.concatenate([h, agg], axis=-1))
        out = nn.relu(out)
        out = out * node_mask[..., None]
        return out


def apply_extra_mask(extra, mask):
    """Gate optional feature columns off without changing the tensor width.

    `mask` is a per-column 0/1 tuple as long as `extra`'s last axis; the empty
    tuple means "every column active", which is what every hand-written
    experiment uses. Zeroing a column removes its contribution entirely (its
    projection weights then multiply zeros), leaving only the shared projection
    bias -- a learnable constant, not information.

    This is what lets the "general" HPO experiment build ONE dataset carrying the
    union of every optional feature block (RDKit atom/bond descriptors, predicted
    SIMG* atom/bond orbitals) and have each Optuna trial switch blocks on and off
    without rebuilding the dataset.
    """
    if not mask:
        return extra
    width = extra.shape[-1]
    if len(mask) != width:
        raise ValueError(
            f"extra-feature mask has {len(mask)} entries but the feature block is "
            f"{width} wide; the mask must name every column."
        )
    return extra * jnp.asarray(mask, dtype=extra.dtype)


class AtomMPN(nn.Module):
    hidden_dim: int
    embed_dim: int
    num_layers: int
    # Number of extra continuous per-atom features appended to atom_x after the
    # [atomic_num, hydrogen] columns (e.g. predicted SIMG electronic features).
    # 0 -> behaviour identical to the original model.
    n_extra: int = 0
    # Number of extra per-bond channels appended to atom_e after bond_type_id
    # (column 0), e.g. conjugation/ring/stereo/rotatable (see
    # Encoder/mol_builder.py _bond_extra_features -- the A1 "features only"
    # ablation). 0 -> behaviour identical to the original model (atom_e stays
    # (E, 1), only bond_type_id is embedded).
    bond_extra: int = 0
    # Optional per-column 0/1 gates over the n_extra / bond_extra blocks; see
    # apply_extra_mask. Empty (the default) = all columns active.
    n_extra_mask: Tuple[float, ...] = ()
    bond_extra_mask: Tuple[float, ...] = ()
    # Use attention-weighted message aggregation in each MPN layer.
    attention: bool = False
    attention_heads: int = 1

    def setup(self):
        self.atom_type_embed = nn.Embed(
            num_embeddings=100,
            features=self.embed_dim
        )

        self.hydrogen_embed = nn.Embed(
            num_embeddings=8,
            features=self.embed_dim // 2
        )

        self.atom_feature_mlp = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.hidden_dim),
        ])

        self.bond_type_embed = nn.Embed(
            num_embeddings=5,
            features=self.embed_dim // 2,
        )

        self.edge_feature_mlp = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.hidden_dim),
        ])
        if self.bond_extra > 0:
            self.bond_extra_proj = nn.Dense(
                self.hidden_dim, name="bond_extra_proj")

    def encode_edge_features(self, e, edge_mask):
        """Shared learned embedding for atom bonds and lifted motif edges."""
        bond_type = e[..., 0].astype(jnp.int32)
        e_emb = self.edge_feature_mlp(self.bond_type_embed(bond_type))

        if self.bond_extra > 0:
            extra_e = apply_extra_mask(
                e[..., 1:1 + self.bond_extra].astype(jnp.float32),
                self.bond_extra_mask,
            )
            e_emb = e_emb + self.bond_extra_proj(extra_e)
        return e_emb * edge_mask[..., None]

    @nn.compact
    def __call__(self, x, s, r, e, node_mask, edge_mask):
        atomic_num = x[..., 0].astype(jnp.int32)
        hydrogen = x[..., 1].astype(jnp.int32)

        h_type = self.atom_type_embed(atomic_num)
        h_h = self.hydrogen_embed(hydrogen)

        h = jnp.concatenate([h_type, h_h], axis=-1)
        h = self.atom_feature_mlp(h)

        # Inject extra continuous per-atom features (e.g. SIMG electronic
        # descriptors) sitting in columns 2 .. 2+n_extra of atom_x. Projected
        # and added to the atom embedding before message passing. New-motif
        # atoms (re-encoded during the pair loss) carry zeros here, which is a
        # consistent "no extra info" signal.
        if self.n_extra > 0:
            extra = apply_extra_mask(x[..., 2:2 + self.n_extra], self.n_extra_mask)
            h = h + nn.Dense(self.hidden_dim, name="atom_extra_proj")(extra)

        # Bond type plus optional RDKit/SIMG channels. The same encoder is reused
        # by the motif-multigraph lift, so orbital features are represented once
        # and shared across hierarchy levels.
        e_emb = self.encode_edge_features(e, edge_mask)

        h = nn.LayerNorm()(h)
        h = h * node_mask[..., None]
        h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        for _ in range(self.num_layers):
            dh = MPNLayer(
                self.hidden_dim,
                attention=self.attention,
                num_heads=self.attention_heads,
            )(
                h, s, r, e_emb, node_mask, edge_mask
            )
            h = h + dh
            h = nn.LayerNorm()(h)
            h = h * node_mask[..., None]
            h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        return h


class BondNodeMPN(nn.Module):
    """SIMG-inspired bond-as-node module (PLAN.md A2/A3, topology lever).

    Self-contained. Consumes the outputs of the EXISTING AtomMPN pass and derives
    one "bond node" per undirected bond directly from the directed edge tensors,
    exploiting the builder invariant that directed edges 2k and 2k+1 are the two
    orientations of the same undirected bond k (identical bond_feat, endpoints
    swapped) -- verified statically, see PLAN.md. No new MolData/builder fields.

    Given h_a (B,N,H), atom_s/atom_r (B,E), atom_e (B,E,F_b), atom_edge_mask (B,E):
      * init each bond node k from [h_a[s_k], h_a[r_k], bond_feat_embed_k] at the
        EVEN edge indices (0::2), one row per undirected bond;
      * run K rounds of bipartite atom<->bond message passing (degree-mean scatter,
        residual + LayerNorm -- the MPNLayer pattern), updating h_b and a LOCAL
        atom working copy only (never the h_a that feeds motif pooling);
      * return the masked-mean bond-node summary h_bond_global (B,H) for splicing
        into the z projection.

    F_b (atom_e.shape[-1]) is read at trace time: with bond_extra=0 only the
    bond-type-id column is embedded (A2, topology only); with bond_extra>0 the
    extra RDKit bond columns are projected in too (A3), no extra plumbing.
    """
    hidden_dim: int
    num_rounds: int = 2
    # Per-column 0/1 gate over the extra atom_e columns the bond node consumes
    # (everything after bond_type_id); see apply_extra_mask. Empty = all active.
    bond_extra_mask: Tuple[float, ...] = ()

    @nn.compact
    def __call__(self, h_a, atom_s, atom_r, atom_e, atom_edge_mask):
        B, N, H = h_a.shape
        E = atom_s.shape[1]
        Nb = E // 2
        batch_idx = jnp.arange(B)[:, None]

        # Static edge->bond map (directed edges 2k,2k+1 -> undirected bond k) and
        # the bond-node presence mask (a bond is real iff its even edge is real).
        edge_to_bond = (jnp.arange(E) // 2).astype(jnp.int32)
        eb = jnp.broadcast_to(edge_to_bond[None, :], (B, E))
        bond_node_mask = atom_edge_mask[:, 0::2]                       # (B, Nb)

        # --- bond-node init from the even (canonical) directed edge of each bond
        s_even = atom_s[:, 0::2]                                       # (B, Nb)
        r_even = atom_r[:, 0::2]
        e_even = atom_e[:, 0::2, :]                                    # (B, Nb, F_b)

        h_a_i = jnp.take_along_axis(h_a, s_even[..., None], axis=1)    # (B, Nb, H)
        h_a_j = jnp.take_along_axis(h_a, r_even[..., None], axis=1)

        bond_type = e_even[..., 0].astype(jnp.int32)
        feat = nn.Embed(num_embeddings=5, features=self.hidden_dim,
                        name="bond_type_embed")(bond_type)             # (B, Nb, H_b)
        # F_b read at trace time: extra RDKit bond columns (A3) projected in when
        # present; with only the type-id column (A2) this branch is skipped.
        if e_even.shape[-1] > 1:
            extra = apply_extra_mask(
                e_even[..., 1:].astype(jnp.float32), self.bond_extra_mask)
            feat = feat + nn.Dense(self.hidden_dim, name="bond_extra_proj")(extra)

        h_b = nn.Dense(self.hidden_dim, name="bond_init")(
            jnp.concatenate([h_a_i, h_a_j, feat], axis=-1))
        h_b = nn.relu(h_b)
        h_b = nn.LayerNorm(name="bond_init_norm")(h_b)
        h_b = h_b * bond_node_mask[..., None]

        # LOCAL atom working copy -- refreshed by bond->atom messages but NEVER
        # returned, so encode_full's h_a (motif pooling / decoder anchors) is safe.
        h_al = h_a

        em = atom_edge_mask                                           # (B, E)
        for k in range(self.num_rounds):
            # atom -> bond : message = sender atom embedding on every directed edge
            hs = jnp.take_along_axis(h_al, atom_s[..., None], axis=1)  # (B, E, H)
            m = nn.Dense(self.hidden_dim, name=f"a2b_msg_{k}")(hs)
            m = nn.relu(m) * em[..., None]
            agg_b = jnp.zeros((B, Nb, self.hidden_dim), dtype=h_b.dtype)
            agg_b = agg_b.at[batch_idx, eb].add(m)
            deg_b = jnp.zeros((B, Nb), dtype=h_b.dtype)
            deg_b = deg_b.at[batch_idx, eb].add(em)
            agg_b = agg_b / jnp.maximum(deg_b, 1.0)[..., None]
            db = nn.Dense(self.hidden_dim, name=f"bond_upd_{k}")(
                jnp.concatenate([h_b, agg_b], axis=-1))
            h_b = nn.LayerNorm(name=f"bond_norm_{k}")(h_b + nn.relu(db))
            h_b = h_b * bond_node_mask[..., None]

            # bond -> atom : broadcast each bond node back onto its two edges,
            # scatter into the receiver atom, degree-mean (receiver-degree).
            hb_e = jnp.take_along_axis(h_b, eb[..., None], axis=1)     # (B, E, H_b)
            m2 = nn.Dense(H, name=f"b2a_msg_{k}")(hb_e)
            m2 = nn.relu(m2) * em[..., None]
            agg_a = jnp.zeros((B, N, H), dtype=h_al.dtype)
            agg_a = agg_a.at[batch_idx, atom_r].add(m2)
            deg_a = jnp.zeros((B, N), dtype=h_al.dtype)
            deg_a = deg_a.at[batch_idx, atom_r].add(em)
            agg_a = agg_a / jnp.maximum(deg_a, 1.0)[..., None]
            da = nn.Dense(H, name=f"atom_upd_{k}")(
                jnp.concatenate([h_al, agg_a], axis=-1))
            h_al = nn.LayerNorm(name=f"atom_norm_{k}")(h_al + nn.relu(da))

        denom = jnp.maximum(jnp.sum(bond_node_mask, axis=1, keepdims=True), 1.0)
        h_bond_global = jnp.sum(h_b * bond_node_mask[..., None], axis=1) / denom
        return h_bond_global


class MotifMPN(nn.Module):
    hidden_dim: int
    num_layers: int
    # Use attention-weighted message aggregation in each MPN layer.
    attention: bool = False
    attention_heads: int = 1
    use_edge_features: bool = False

    @nn.compact
    def __call__(self, h_motif, s, r, e, node_mask, edge_mask):
        h = h_motif * node_mask[..., None]

        # MolBuilder's motif graph carries topology only: motif_e is a legacy
        # placeholder column filled entirely with ones. Feeding that constant
        # through MPNLayer creates trainable weights for a non-feature and makes
        # the nominal "no edge features" baseline misleading. New models keep
        # the edge indices/mask (the actual topology) but use a zero-width
        # attribute tensor; the opt-in legacy path exists only to load old
        # parameter shapes.
        edge_attributes = (e if self.use_edge_features
                           else jnp.zeros((*s.shape, 0), dtype=h.dtype))

        for _ in range(self.num_layers):
            dh = MPNLayer(
                self.hidden_dim,
                attention=self.attention,
                num_heads=self.attention_heads,
            )(
                h, s, r, edge_attributes, node_mask, edge_mask
            )
            h = h + dh
            h = h * node_mask[..., None]
            h = nn.LayerNorm(epsilon=1e-6)(h)

        h = h * node_mask[..., None]
        return h


class AtomToMotifAttention(nn.Module):
    hidden_dim: int
    num_heads: int = 1

    @nn.compact
    def __call__(self, h_atoms, atom_to_motif, n_motifs, atom_node_mask, n_motif_slots):
        B, N, H = h_atoms.shape
        M = n_motif_slots

        scores = nn.Dense(self.num_heads)(h_atoms)
        scores = jnp.where(atom_node_mask[..., None] > 0, scores, -1e9)

        scores_exp = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
        weights = jnp.zeros((B, M, self.num_heads), dtype=scores_exp.dtype)

        batch_idx = jnp.arange(B)[:, None]
        weights = weights.at[batch_idx, atom_to_motif].add(scores_exp)

        denom = jnp.maximum(weights, 1e-6)

        attn = scores_exp / jnp.take_along_axis(
            denom,
            atom_to_motif[..., None],
            axis=1
        )

        attn = attn * atom_node_mask[..., None]

        h_motif = jnp.zeros((B, M, self.num_heads, H), dtype=h_atoms.dtype)
        h_motif = h_motif.at[batch_idx, atom_to_motif].add(
            h_atoms[:, :, None, :] * attn[..., None]
        )

        motif_mask = (jnp.arange(M)[None, :] < n_motifs[:, None]).astype(h_atoms.dtype)
        h_motif = h_motif * motif_mask[:, :, None, None]

        return h_motif.reshape(B, M, self.num_heads * H)


def atom_to_motif_pool(h_atoms, atom_to_motif, n_motifs, atom_node_mask):
    B, N, H = h_atoms.shape
    M = MAX_MOTIFS

    safe_atom_to_motif = jnp.where(atom_node_mask > 0, atom_to_motif, 0)
    masked_h_atoms = h_atoms * atom_node_mask[..., None]

    h_motif = jnp.zeros((B, M, H), dtype=h_atoms.dtype)
    batch_idx = jnp.arange(B)[:, None]
    h_motif = h_motif.at[batch_idx, safe_atom_to_motif].add(masked_h_atoms)

    motif_mask = (jnp.arange(M)[None, :] < n_motifs[:, None]).astype(h_atoms.dtype)
    h_motif = h_motif * motif_mask[:, :, None]

    return h_motif


class NextMotifHead(nn.Module):
    hidden_dim: int
    out_dim: int

    @nn.compact
    def __call__(self, h_ctx: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([h_ctx, z], axis=-1)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.out_dim)(x)
        return x


def pair_multi_positive_loss(
    pair_logits: jnp.ndarray,
    positive_mask: jnp.ndarray,
) -> jnp.ndarray:
    """
    pair_logits: (A, B)
    positive_mask: (A, B), 1 for all duplicate-equivalent positives
    """
    flat_logits = jnp.reshape(pair_logits, (-1,))
    flat_pos = jnp.reshape(positive_mask, (-1,)) > 0

    flat_logits = flat_logits - jnp.max(flat_logits)
    logp = jax.nn.log_softmax(flat_logits)

    pos_logp = jnp.where(flat_pos, logp, -1e9)
    return -jax.nn.logsumexp(pos_logp)


def ce_loss_from_logits(logits: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    y = jnp.asarray(y, dtype=jnp.int32)
    n = logits.shape[0]
    y = jnp.clip(y, 0, n - 1)

    logits = jnp.where(jnp.isfinite(logits), logits, -1e9)
    logp = jax.nn.log_softmax(logits)
    return -logp[y]


def batched_take(x: jnp.ndarray, idx: jnp.ndarray) -> jnp.ndarray:
    return jnp.take_along_axis(x, idx[:, None, None], axis=1).squeeze(1)


class BondHead(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h_new, h_part, z, new_mask, part_mask):
        # Keep parameter creation outside jax.vmap. This is mathematically the
        # same per-example computation and preserves all learned shapes, while
        # remaining compatible with current Flax transform rules.
        unbatched = h_new.ndim == 2
        if unbatched:
            h_new = h_new[None, ...]
            h_part = h_part[None, ...]
            z = z[None, ...]
            new_mask = new_mask[None, ...]
            part_mask = part_mask[None, ...]

        h_new = nn.LayerNorm(epsilon=1e-6)(h_new)
        h_part = nn.LayerNorm(epsilon=1e-6)(h_part)
        z = nn.LayerNorm(epsilon=1e-6)(z)

        batch_size, num_new, _ = h_new.shape
        num_part = h_part.shape[1]
        hn = jnp.broadcast_to(
            h_new[:, :, None, :],
            (batch_size, num_new, num_part, h_new.shape[-1]),
        )
        hp = jnp.broadcast_to(
            h_part[:, None, :, :],
            (batch_size, num_new, num_part, h_part.shape[-1]),
        )
        zz = jnp.broadcast_to(
            z[:, None, None, :],
            (batch_size, num_new, num_part, z.shape[-1]),
        )

        pair_feat = jnp.concatenate(
            [hn, hp, hn * hp, jnp.abs(hn - hp), zz],
            axis=-1,
        )

        logits = nn.Dense(self.hidden_dim)(pair_feat)
        logits = nn.relu(logits)
        logits = nn.Dense(self.hidden_dim // 2)(logits)
        logits = nn.relu(logits)
        logits = nn.Dense(1)(logits).squeeze(-1)

        valid = (new_mask[:, :, None] * part_mask[:, None, :]) > 0
        logits = jnp.where(valid, logits, -1e4)
        return logits[0] if unbatched else logits


class BondTypeHead(nn.Module):
    """Predict the chemical bond class for one selected attachment pair."""

    hidden_dim: int

    @nn.compact
    def __call__(self, h_new, h_part, z):
        h_new = nn.LayerNorm(epsilon=1e-6)(h_new)
        h_part = nn.LayerNorm(epsilon=1e-6)(h_part)
        z = nn.LayerNorm(epsilon=1e-6)(z)
        x = jnp.concatenate(
            [h_new, h_part, h_new * h_part, jnp.abs(h_new - h_part), z],
            axis=-1,
        )
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim // 2)(x)
        x = nn.relu(x)
        return nn.Dense(NUM_BOND_TYPES)(x)


class HierAE(nn.Module):
    motif_vocab: int

    atom_dim: int = 128
    motif_dim: int = 256
    latent_dim: int = 128

    atom_embed_dim: int = 64
    motif_embed_dim: int = 128

    atom_layers: int = 3
    motif_layers: int = 2
    dropout: float = 0.0
    # Extra continuous per-atom feature channels appended to atom_x (0 = off,
    # original model). Used to feed predicted SIMG electronic features into the
    # atom message passing without otherwise changing the architecture.
    atom_extra: int = 0
    # Extra per-bond feature channels appended to atom_e after bond_type_id
    # (0 = off, original model, atom_e stays (E, 1)). A1 "features only"
    # ablation -- see AtomMPN.bond_extra / mol_builder._bond_extra_features.
    bond_extra: int = 0
    # Optional per-column 0/1 gates over the atom_extra / bond_extra blocks (see
    # apply_extra_mask). Empty (the default) leaves every column active, which is
    # what all the hand-written experiments use: each of them sizes atom_extra /
    # bond_extra to exactly the features it wants. The "general" HPO experiment
    # instead builds ONE dataset holding the union of every optional feature
    # block and uses these masks to let each trial pick a subset -- so the whole
    # feature-injection question becomes a searchable knob, no dataset rebuild.
    atom_extra_mask: Tuple[float, ...] = ()
    bond_extra_mask: Tuple[float, ...] = ()
    # Use attention-weighted message aggregation in both the atom and motif MPNs
    # (GAT-style) instead of the degree-mean. False = original model.
    mpn_attention: bool = False
    # Site-specific message-passing switches used by the attention ablations.
    # The legacy mpn_attention flag remains an alias for enabling both sites.
    atom_mpn_attention: bool = False
    motif_mpn_attention: bool = False
    # Multi-head pooling ablations. The baseline pooling at both hierarchy
    # boundaries is the original learned single-head attention.
    atom_pool_multihead: bool = False
    motif_pool_multihead: bool = False
    # Replace the decoder's masked-mean partial-motif summary with cross-attention
    # queried by the current focus motif. This is kept separate from encoder pools.
    context_pool_attention: bool = False
    # Per-site head counts. Zero means "use attention_heads", preserving the
    # shared-head configuration used by older attention experiments.
    atom_mpn_attention_heads: int = 0
    motif_mpn_attention_heads: int = 0
    atom_pool_attention_heads: int = 0
    motif_pool_attention_heads: int = 0
    context_pool_attention_heads: int = 0
    attention_heads: int = 1
    # Include the two masked-mean bypass summaries in z in addition to the
    # learned motif-to-linker summary. True preserves existing checkpoints.
    include_global_mean_pools: bool = True
    # Historical checkpoints learned from MolBuilder's constant-one motif_e
    # placeholder. Keep that path available for shape-compatible loading, while
    # new training configs explicitly set this False to train on topology only.
    use_motif_edge_features: bool = True
    # Preserve every inter-motif atom bond as its own directed motif edge and
    # lift the learned atom-edge + attachment-atom states into motif messages.
    # False preserves the historical simple motif graph and parameter tree.
    motif_multigraph: bool = False
    # SIMG-inspired bond-as-node branch (PLAN.md A2/A3, topology lever). When True,
    # a BondNodeMPN runs AFTER the atom MPN inside encode_full, derives one bond
    # node per undirected bond from the existing atom edge tensors, and appends a
    # pooled bond summary to z (decoder untouched). Composes with bond_extra: with
    # bond_extra=0 the bond node sees only the bond-type id (A2), with bond_extra>0
    # it sees the full RDKit bond vector (A3). False = A0/A1, byte-identical params.
    bond_nodes: bool = False
    # Predict the ROOT (first) motif from a learned projection of the latent z,
    # for EVERY molecule -- instead of teacher-forcing it and only training
    # next_head on 1-motif molecules via the pooled summary h_root. Makes the
    # decoder able to start generation from z alone (no hardcoded first motif).
    # False = original model.
    decode_from_z: bool = False
    # Give the next-motif TYPE head a pooled summary of ALL motifs assembled so
    # far (masked mean over h_f via part_motif_mask), in addition to the last
    # (focus) motif. The attachment POSITION is still decided by the bond head
    # over real atom anchors, so this only enriches *what* comes next, never
    # *where* it connects. False = original model (last motif only).
    decode_full_context: bool = False
    # Predict the SINGLE/DOUBLE/TRIPLE/AROMATIC class of the one supervised
    # parent-child attachment selected by MolBuilder's existing BFS trace.
    # False preserves historical checkpoints and reconstruction losses.
    predict_bond_type: bool = False
    # True variational bottleneck: the encoder predicts diagonal-Gaussian mean
    # and log-variance, samples during training, and decodes from the posterior
    # mean during evaluation. False preserves the deterministic latent and old
    # checkpoint parameter tree.
    variational: bool = False
    # Observed molecule-level scalars appended to z before decoder heads. The
    # default preserves the original charge-conditioned decoder. Experiments can
    # remove it or substitute CSV properties to measure their conditioning value.
    latent_append: Tuple[str, ...] = ("total_charge",)
    # Compatibility switch for historical leo-experiments checkpoints only.
    # New training must leave this False.
    allow_observed_property_conditioning: bool = False

    def setup(self):
        forbidden_observed_properties = {
            name for name in self.latent_append if name in {"logp", "qed", "sas"}
        }
        if forbidden_observed_properties and not self.allow_observed_property_conditioning:
            raise ValueError(
                "Observed molecular properties may not be appended to the decoder "
                "latent in the latent-utility model. These values are supervision "
                "targets only. Forbidden latent_append entries: "
                f"{sorted(forbidden_observed_properties)}"
            )
        allowed_append = {"total_charge"}
        if self.allow_observed_property_conditioning:
            allowed_append.update({"logp", "qed", "sas"})
        unsupported_append = set(self.latent_append) - allowed_append
        if unsupported_append:
            raise ValueError(
                "Unsupported latent_append entries for the latent-utility model: "
                f"{sorted(unsupported_append)}"
            )
        if self.attention_heads < 1:
            raise ValueError("attention_heads must be at least 1")
        atom_mpn_attention = self.mpn_attention or self.atom_mpn_attention
        motif_mpn_attention = self.mpn_attention or self.motif_mpn_attention
        atom_mpn_heads = self.atom_mpn_attention_heads or self.attention_heads
        motif_mpn_heads = self.motif_mpn_attention_heads or self.attention_heads
        effective_atom_pool_heads = (
            self.atom_pool_attention_heads or self.attention_heads
        )
        effective_motif_pool_heads = (
            self.motif_pool_attention_heads or self.attention_heads
        )
        context_pool_heads = self.context_pool_attention_heads or self.attention_heads
        self.atom_mpn = AtomMPN(
            hidden_dim=self.atom_dim,
            embed_dim=self.atom_embed_dim,
            num_layers=self.atom_layers,
            n_extra=self.atom_extra,
            bond_extra=self.bond_extra,
            n_extra_mask=self.atom_extra_mask,
            bond_extra_mask=self.bond_extra_mask,
            attention=atom_mpn_attention,
            attention_heads=atom_mpn_heads,
        )

        self.motif_mpn = MotifMPN(
            hidden_dim=self.motif_dim,
            num_layers=self.motif_layers,
            attention=motif_mpn_attention,
            attention_heads=motif_mpn_heads,
            use_edge_features=(self.motif_multigraph or self.use_motif_edge_features),
        )
        self.atom_to_motif_proj = nn.Dense(self.motif_dim)
        if self.motif_multigraph:
            self.motif_boundary_proj = nn.Sequential([
                nn.Dense(self.motif_dim),
                nn.tanh,
                nn.Dense(self.motif_dim),
            ])

        # Bond-as-node branch created ONLY when enabled, so the baseline (A0/A1)
        # parameter tree is byte-identical and old checkpoints stay loadable.
        if self.bond_nodes:
            self.bond_node_mpn = BondNodeMPN(hidden_dim=self.atom_dim,
                                             bond_extra_mask=self.bond_extra_mask)

        self.z_norm_in = nn.LayerNorm()
        self.z_norm_out = nn.LayerNorm()
        root_heads = effective_motif_pool_heads if self.motif_pool_multihead else 1
        self.root_attention = nn.Dense(root_heads)
        if root_heads > 1:
            self.root_attention_proj = nn.Dense(self.motif_dim)
        if self.context_pool_attention:
            if self.motif_dim % context_pool_heads != 0:
                raise ValueError(
                    f"motif_dim={self.motif_dim} must be divisible by "
                    f"context attention heads={context_pool_heads}"
                )
            self.context_query = nn.Dense(self.motif_dim, use_bias=False)
            self.context_key = nn.Dense(self.motif_dim, use_bias=False)
            self.context_value = nn.Dense(self.motif_dim, use_bias=False)
            self.context_out = nn.Dense(self.motif_dim)
        self.z_dense1 = nn.Dense(self.motif_dim)
        self.z_dense2 = nn.Dense(self.motif_dim)
        if self.variational:
            self.z_mean = nn.Dense(self.latent_dim)
            self.z_logvar = nn.Dense(
                self.latent_dim,
                kernel_init=nn.initializers.normal(1e-3),
                bias_init=nn.initializers.zeros,
            )
        else:
            self.z_dense3 = nn.Dense(self.latent_dim)

        self.z_dropout = nn.Dropout(self.dropout)

        atom_pool_heads = effective_atom_pool_heads if self.atom_pool_multihead else 1
        self.atom_to_motif = AtomToMotifAttention(
            self.atom_dim, num_heads=atom_pool_heads
        )

        self.motif_embed = nn.Embed(
            self.motif_vocab,
            self.motif_embed_dim
        )

        self.motif_embed_proj = nn.Dense(self.motif_dim)

        self.next_head = NextMotifHead(hidden_dim=self.motif_dim, out_dim=self.motif_vocab + 1)
        self.bond_head = BondHead(hidden_dim=self.motif_dim)
        if self.predict_bond_type:
            self.bond_type_head = BondTypeHead(hidden_dim=self.motif_dim)
        self.charge_head = ChargeHead(hidden_dim=self.motif_dim)

        # Learned projection of z into a "start context" for predicting the root
        # motif (decode_from_z). Only created when used so the default model's
        # parameter set is unchanged.
        if self.decode_from_z:
            self.z_to_root_ctx = nn.Dense(self.motif_dim)

        self.new_atom_proj = nn.Sequential([
            nn.Dense(self.atom_dim),
            nn.tanh,
            nn.Dense(self.atom_dim),
        ])

        self.new_atom_norm = nn.LayerNorm()

    def encode_full(self, batch: Dict[str, jnp.ndarray], train: bool = False) -> Dict[str, jnp.ndarray]:
        h_a = self.atom_mpn(
            batch["atom_x"],
            batch["atom_s"],
            batch["atom_r"],
            batch["atom_e"],
            batch["atom_node_mask"],
            batch["atom_edge_mask"],
        )

        h_f0 = self.atom_to_motif(
            h_a,
            batch["atom_to_motif"],
            batch["n_motifs"],
            batch["atom_node_mask"],
            batch["motif_type"].shape[1],
        )
        h_f0 = self.atom_to_motif_proj(h_f0)

        motif_type = batch["motif_type"]
        h_f0 += self.motif_embed_proj(self.motif_embed(motif_type))

        motif_edge_features = batch["motif_e"]
        if self.motif_multigraph:
            boundary_idx = batch["motif_atom_edge_idx"]
            atom_source = jnp.take_along_axis(
                batch["atom_s"], boundary_idx, axis=1)
            atom_receiver = jnp.take_along_axis(
                batch["atom_r"], boundary_idx, axis=1)
            source_h = jnp.take_along_axis(
                h_a, atom_source[..., None], axis=1)
            receiver_h = jnp.take_along_axis(
                h_a, atom_receiver[..., None], axis=1)
            atom_edge_features = self.atom_mpn.encode_edge_features(
                batch["atom_e"], batch["atom_edge_mask"])
            boundary_edge_h = jnp.take_along_axis(
                atom_edge_features, boundary_idx[..., None], axis=1)
            motif_edge_features = self.motif_boundary_proj(jnp.concatenate(
                [source_h, receiver_h, boundary_edge_h], axis=-1))
            motif_edge_features *= batch["motif_edge_mask"][..., None]

        h_f = self.motif_mpn(
            h_f0,
            batch["motif_s"],
            batch["motif_r"],
            motif_edge_features,
            batch["motif_mask"],
            batch["motif_edge_mask"],
        )

        motif_mask = batch["motif_mask"]

        scores = self.root_attention(h_f)
        scores = jnp.where(motif_mask[..., None] > 0, scores, -1e9)

        weights = jax.nn.softmax(scores, axis=1)
        weights = weights * motif_mask[..., None]
        weights = weights / jnp.maximum(
            jnp.sum(weights, axis=1, keepdims=True),
            1e-6
        )

        h_root_heads = jnp.sum(
            h_f[:, :, None, :] * weights[..., None], axis=1
        )
        motif_pool_heads = self.motif_pool_attention_heads or self.attention_heads
        if self.motif_pool_multihead and motif_pool_heads > 1:
            h_root = self.root_attention_proj(
                h_root_heads.reshape(h_f.shape[0], -1)
            )
        else:
            h_root = h_root_heads[:, 0, :]

        global_parts = [h_root]
        if self.include_global_mean_pools:
            atom_mask = batch["atom_node_mask"]
            h_atom_global = jnp.sum(
                h_a * atom_mask[..., None],
                axis=1
            ) / jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1.0)

            h_motif_global = jnp.sum(
                h_f * motif_mask[..., None],
                axis=1
            ) / jnp.maximum(jnp.sum(motif_mask, axis=1, keepdims=True), 1.0)
            global_parts.extend([h_atom_global, h_motif_global])

        # Bond-as-node summary (A2/A3): pooled bond-node embeddings appended to the
        # z projection input only when enabled, so z_norm_in/z_dense1's input width
        # (and hence the param shapes) grows for that config alone. Derived at
        # runtime from the existing atom edge tensors -- decoder path untouched.
        if self.bond_nodes:
            h_bond_global = self.bond_node_mpn(
                h_a,
                batch["atom_s"],
                batch["atom_r"],
                batch["atom_e"],
                batch["atom_edge_mask"],
            )
            global_parts.append(h_bond_global)

        h_global = jnp.concatenate(global_parts, axis=-1)

        h_global = self.z_norm_in(h_global)
        z = self.z_dense1(h_global)
        z = jnp.tanh(z)
        z = self.z_dropout(z, deterministic=not train)

        z = self.z_dense2(z)
        z = jnp.tanh(z)
        z = self.z_dropout(z, deterministic=not train)

        if self.variational:
            latent_mean = self.z_mean(z)
            latent_logvar = jnp.clip(self.z_logvar(z), -10.0, 10.0)
            if train:
                eps = jax.random.normal(
                    self.make_rng("latent"), latent_mean.shape, latent_mean.dtype
                )
                z = latent_mean + jnp.exp(0.5 * latent_logvar) * eps
            else:
                z = latent_mean
        else:
            z = self.z_dense3(z)
            latent_mean = z
            latent_logvar = jnp.zeros_like(z)
        z_latent = z

        append_values = []
        for name in self.latent_append:
            if name == "total_charge":
                append_values.append(batch[name][:, None] / 5.0)
            elif name == "logp" and self.allow_observed_property_conditioning:
                append_values.append(batch[name][:, None] / 5.0)
            elif name == "qed" and self.allow_observed_property_conditioning:
                append_values.append(batch[name][:, None])
            elif name == "sas" and self.allow_observed_property_conditioning:
                append_values.append(batch[name][:, None] / 10.0)
            else:
                raise ValueError(f"Unsupported latent append feature: {name}")
        if append_values:
            z = jnp.concatenate([z, *append_values], axis=-1)

        z = self.z_norm_out(z)

        return {
            "h_a": h_a,
            "h_f": h_f,
            "h_root": h_root,
            "z": z,
            "z_latent": z_latent,
            "z_mean": latent_mean,
            "z_logvar": latent_logvar,
            "motif_mask": batch["motif_mask"],
            "atom_mask": batch["atom_node_mask"],
        }

    def encode_new_motif_atoms(self, atom_x, s, r, e, node_mask, edge_mask):
        return self.atom_mpn(atom_x, s, r, e, node_mask, edge_mask)

    def partial_motif_summary(self, h_f, part_mask, h_focus):
        """Summarise an assembled partial motif graph for decoder type prediction."""
        if not self.context_pool_attention:
            denom = jnp.maximum(jnp.sum(part_mask, axis=1, keepdims=True), 1.0)
            return jnp.sum(h_f * part_mask[..., None], axis=1) / denom

        B, M, H = h_f.shape
        K = self.context_pool_attention_heads or self.attention_heads
        D = H // K
        q = self.context_query(h_focus).reshape(B, K, D)
        k = self.context_key(h_f).reshape(B, M, K, D)
        v = self.context_value(h_f).reshape(B, M, K, D)
        scores = jnp.einsum("bkd,bmkd->bmk", q, k) / jnp.sqrt(float(D))
        scores = jnp.where(part_mask[..., None] > 0, scores, -1e9)
        weights = jax.nn.softmax(scores, axis=1) * part_mask[..., None]
        weights = weights / jnp.maximum(
            jnp.sum(weights, axis=1, keepdims=True), 1e-6
        )
        summary = jnp.sum(v * weights[..., None], axis=1).reshape(B, H)
        return self.context_out(summary)

    def loss(self, batch: Dict[str, jnp.ndarray], train: bool = False) -> Dict[str, jnp.ndarray]:
        enc = self.encode_full(batch, train=train)
        h_a = enc["h_a"]
        h_f = enc["h_f"]
        h_root = enc["h_root"]
        z = enc["z"]

        target_charge = batch["total_charge"]

        pred_charge = self.charge_head(z)
        pred_charge = jnp.tanh(pred_charge) * 3.1

        loss_charge = jnp.mean(jnp.square(pred_charge - target_charge))

        T = batch["step_mask"].shape[1]

        loss_type_total = jnp.array(0.0, dtype=jnp.float32)
        loss_pair_total = jnp.array(0.0, dtype=jnp.float32)
        loss_bond_total = jnp.array(0.0, dtype=jnp.float32)

        num_motifs = batch["n_motifs"]
        single_mask = (num_motifs == 1).astype(jnp.float32)

        # Context fed to the next-motif TYPE head. With decode_full_context, every
        # type prediction also sees a pooled summary of the motifs assembled so far
        # (masked mean over h_f). The focus motif is kept as the first half, so the
        # head still knows *where* growth happens; attachment position is unchanged
        # (the bond head decides it over real atom anchors below). The root call has
        # no partial graph yet, so its summary half is zeros -- which also keeps
        # next_head's input width identical across every call in the model.
        def type_ctx(h_focus, part_mask_t):
            if not self.decode_full_context:
                return h_focus
            if part_mask_t is None:
                h_summary = jnp.zeros_like(h_focus)
            else:
                h_summary = self.partial_motif_summary(h_f, part_mask_t, h_focus)
            return jnp.concatenate([h_focus, h_summary], axis=-1)

        # ROOT (first) motif. Default: teacher-forced -- next_head is trained on
        # the root only for 1-motif molecules, via the pooled encoder summary
        # h_root. decode_from_z: predict the root for EVERY molecule from a learned
        # projection of z, so generation can start from z alone.
        if self.decode_from_z:
            h_init = self.z_to_root_ctx(z)
            root_id = batch["root_id"].astype(jnp.int32)
            root_y = jnp.take_along_axis(
                batch["motif_type"], root_id[:, None], axis=1
            ).squeeze(1).astype(jnp.int32)
            root_logits = self.next_head(type_ctx(h_init, None), z)
            root_loss = jax.vmap(ce_loss_from_logits)(root_logits, root_y)
            root_mask = (num_motifs >= 1).astype(jnp.float32)
            root_loss = jnp.where(root_mask > 0, root_loss, 0.0)
            loss_type_total = loss_type_total + jnp.sum(root_loss)
            num_root_targets = jnp.sum(root_mask)
        else:
            single_y = batch["motif_type"][:, 0].astype(jnp.int32)
            single_logits = self.next_head(type_ctx(h_root, None), z)
            single_type_loss = jax.vmap(ce_loss_from_logits)(single_logits, single_y)
            single_type_loss = jnp.where(single_mask > 0, single_type_loss, 0.0)
            loss_type_total = loss_type_total + jnp.sum(single_type_loss)
            num_root_targets = jnp.sum(single_mask)

        for t in range(T):
            step_mask = batch["step_mask"][:, t]

            last_id = batch["last_motif_id"][:, t].astype(jnp.int32)
            h_ctx = batched_take(h_f, last_id)

            part_mask_t = batch["part_motif_mask"][:, t] if self.decode_full_context else None
            logits_type = self.next_head(type_ctx(h_ctx, part_mask_t), z)
            y_type = batch["y_next_motif_type"][:, t].astype(jnp.int32)

            loss_type = jax.vmap(ce_loss_from_logits)(logits_type, y_type)
            loss_type = jnp.where(step_mask > 0, loss_type, 0.0)

            loss_type_total = loss_type_total + jnp.sum(loss_type)

            h_new = self.encode_new_motif_atoms(
                batch["new_atom_x"][:, t],
                batch["new_atom_s"][:, t],
                batch["new_atom_r"][:, t],
                batch["new_atom_e"][:, t],
                batch["new_atom_node_mask"][:, t],
                batch["new_atom_edge_mask"][:, t],
            )

            new_anchor_ids = batch["new_anchor_indices"][:, t]
            part_anchor_ids = batch["part_anchor_indices"][:, t]

            new_anchor_mask = (new_anchor_ids >= 0).astype(jnp.float32)
            part_anchor_mask = (part_anchor_ids >= 0).astype(jnp.float32)

            new_anchor_safe = jnp.where(new_anchor_ids >= 0, new_anchor_ids, 0).astype(jnp.int32)
            part_anchor_safe = jnp.where(part_anchor_ids >= 0, part_anchor_ids, 0).astype(jnp.int32)

            h_new_anchor = jnp.take_along_axis(
                h_new, new_anchor_safe[:, :, None], axis=1
            )
            h_part_anchor = jnp.take_along_axis(
                h_a, part_anchor_safe[:, :, None], axis=1
            )

            h_ctx_part = h_ctx[:, None, :].repeat(h_part_anchor.shape[1], axis=1)
            h_ctx_new = h_ctx[:, None, :].repeat(h_new_anchor.shape[1], axis=1)

            part_use = batch["part_anchor_use_count"][:, t][..., None]
            new_use = jnp.zeros(
                (h_new_anchor.shape[0], h_new_anchor.shape[1], 1),
                dtype=h_new_anchor.dtype,
            )

            h_part_anchor = jnp.concatenate(
                [h_part_anchor, h_ctx_part, part_use],
                axis=-1,
            )
            h_new_anchor = jnp.concatenate(
                [h_new_anchor, h_ctx_new, new_use],
                axis=-1,
            )

            pair_logits = self.bond_head(
                h_new_anchor,
                h_part_anchor,
                z,
                new_anchor_mask,
                part_anchor_mask,
            )

            anchor_valence_mask = batch["anchor_valence_mask"][:, t]
            valid_pair_mask = (
                new_anchor_mask[:, :, None] *
                part_anchor_mask[:, None, :] *
                anchor_valence_mask
            )

            y_i = batch["y_attach_i"][:, t].astype(jnp.int32)
            y_j = batch["y_attach_j"][:, t].astype(jnp.int32)

            batch_idx = jnp.arange(valid_pair_mask.shape[0])

            target_valid = valid_pair_mask[batch_idx, y_i, y_j]

            valid_pair_mask = valid_pair_mask.at[batch_idx, y_i, y_j].set(
                jnp.where(step_mask > 0, 1.0, target_valid)
            )

            valid_any = jnp.any(valid_pair_mask > 0, axis=(1, 2))
            safe_valid_pair_mask = jnp.where(
                valid_any[:, None, None],
                valid_pair_mask,
                jnp.ones_like(valid_pair_mask)
            )

            pair_logits = jnp.where(safe_valid_pair_mask > 0, pair_logits, -1e4)

            # Duplicate-aware multi-positive mask
            new_anchor_role = batch["new_anchor_role"][:, t]
            part_anchor_role = batch["part_anchor_role"][:, t]
            part_anchor_motif_type = batch["part_anchor_motif_type"][:, t]
            part_anchor_use_count = batch["part_anchor_use_count"][:, t].astype(jnp.int32)

            target_new_role = new_anchor_role[batch_idx, y_i]
            target_part_role = part_anchor_role[batch_idx, y_j]
            target_part_type = part_anchor_motif_type[batch_idx, y_j]
            target_part_use = part_anchor_use_count[batch_idx, y_j]

            pos_mask = (
                (new_anchor_role[:, :, None] == target_new_role[:, None, None]) &
                (part_anchor_role[:, None, :] == target_part_role[:, None, None]) &
                (part_anchor_motif_type[:, None, :] == target_part_type[:, None, None]) &
                (part_anchor_use_count[:, None, :] == target_part_use[:, None, None])
            ).astype(jnp.float32)

            pos_mask = pos_mask * safe_valid_pair_mask

            pos_any = jnp.any(pos_mask > 0, axis=(1, 2))
            safe_pos_mask = jnp.where(
                pos_any[:, None, None],
                pos_mask,
                jnp.zeros_like(pos_mask),
            )

            safe_pair_logits = jnp.where(
                ((step_mask > 0) & valid_any & pos_any)[:, None, None],
                pair_logits,
                jnp.zeros_like(pair_logits),
            )

            loss_pair = jax.vmap(pair_multi_positive_loss)(
                safe_pair_logits,
                safe_pos_mask,
            )
            loss_pair = jnp.where((step_mask > 0) & valid_any & pos_any, loss_pair, 0.0)

            loss_pair_total = loss_pair_total + jnp.sum(loss_pair)

            if self.predict_bond_type:
                # Bond class is teacher-forced on the supervised attachment pair.
                # At generation time the same head can be called on the selected
                # pair; keeping it separate avoids changing the established pair
                # scoring grid or old checkpoint parameter shapes.
                h_bond_new = batched_take(h_new_anchor, y_i)
                h_bond_part = batched_take(h_part_anchor, y_j)
                logits_bond = self.bond_type_head(h_bond_new, h_bond_part, z)
                y_bond = batch["y_attach_bond_type"][:, t].astype(jnp.int32) - 1
                loss_bond = jax.vmap(ce_loss_from_logits)(logits_bond, y_bond)
                loss_bond = jnp.where(step_mask > 0, loss_bond, 0.0)
                loss_bond_total = loss_bond_total + jnp.sum(loss_bond)

        num_step_targets = jnp.sum(batch["step_mask"])

        # Root targets: 1-motif molecules in the default model, every molecule when
        # decode_from_z predicts the root for all of them.
        num_type_targets = jnp.maximum(num_step_targets + num_root_targets, 1.0)
        num_pair_targets = jnp.maximum(num_step_targets, 1.0)

        loss_type_total = loss_type_total / num_type_targets
        loss_pair_total = loss_pair_total / num_pair_targets
        loss_bond_total = loss_bond_total / num_pair_targets

        recon = loss_type_total + loss_pair_total + loss_bond_total
        loss_total = recon + loss_charge

        return {
            "loss_total": loss_total,
            "loss_recon": recon,
            "loss_type": loss_type_total,
            "loss_pair": loss_pair_total,
            "loss_bond": loss_bond_total,
            "loss_charge": loss_charge,
        }

    def encode_latents(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        enc = self.encode_full(batch)
        return {
            "motif_latents": enc["h_f"],
            "motif_mask": enc["motif_mask"],
            "molecule_latent": enc["z"],
            # Learned encoder output before observed decoder-conditioning
            # scalars are appended. Latent regularisers must act here rather
            # than on total_charge/logP/QED/SAS supplied by the dataset.
            "learned_molecule_latent": enc["z_latent"],
            "latent_mean": enc["z_mean"],
            "latent_logvar": enc["z_logvar"],
        }

    def decode_metrics(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Teacher-forced reconstruction accuracy (read-only; no new parameters).

        Mirrors `loss` step-for-step, but at each decision takes the model's own
        ARGMAX and checks it against the ground-truth decode sequence instead of
        accumulating a cross-entropy. This is decision-level fidelity on the
        ground-truth decode scaffold, not free-running graph reconstruction: the
        decoder is still handed each target motif's atom structure and does not
        predict extra inter-motif bonds or ring closures.

        TYPE and ATTACHMENT are scored per non-root step. BOND TYPE is also
        scored when predict_bond_type is enabled. The ROOT motif is scored only
        for decode_from_z models.

        Returns per-molecule (B,) float arrays:
          type_correct/type_targets, pair_correct/pair_targets,
          bond_correct/bond_targets,
          root_correct/root_targets, and mol_exact (1.0 iff every scored decision
          for that molecule is correct).
        """
        enc = self.encode_full(batch, train=False)
        h_a = enc["h_a"]
        h_f = enc["h_f"]
        h_root = enc["h_root"]
        z = enc["z"]

        B = z.shape[0]
        T = batch["step_mask"].shape[1]
        num_motifs = batch["n_motifs"]

        zeros = jnp.zeros((B,), dtype=jnp.float32)
        type_correct = zeros
        type_targets = zeros
        pair_correct = zeros
        pair_targets = zeros
        bond_correct = zeros
        bond_targets = zeros
        root_correct = zeros
        root_targets = zeros

        # Per-step decision outcomes (B, T), for error-localised visualisation.
        # These mirror the accumulators above exactly, so a plot built from them
        # agrees with the scalar metrics (including duplicate-aware pair matching).
        root_pred_out = jnp.full((B,), -1, dtype=jnp.int32)
        type_step_correct_list = []
        type_step_scored_list = []
        pair_step_correct_list = []
        pair_step_scored_list = []

        # Identical to the type context used in `loss` (see there for rationale).
        def type_ctx(h_focus, part_mask_t):
            if not self.decode_full_context:
                return h_focus
            if part_mask_t is None:
                h_summary = jnp.zeros_like(h_focus)
            else:
                h_summary = self.partial_motif_summary(h_f, part_mask_t, h_focus)
            return jnp.concatenate([h_focus, h_summary], axis=-1)

        # ROOT motif -- scored only when the model predicts it from z.
        if self.decode_from_z:
            h_init = self.z_to_root_ctx(z)
            root_id = batch["root_id"].astype(jnp.int32)
            root_y = jnp.take_along_axis(
                batch["motif_type"], root_id[:, None], axis=1
            ).squeeze(1).astype(jnp.int32)
            root_logits = self.next_head(type_ctx(h_init, None), z)
            root_pred = jnp.argmax(root_logits, axis=-1).astype(jnp.int32)
            root_pred_out = root_pred
            root_mask = (num_motifs >= 1).astype(jnp.float32)
            rc = (root_pred == root_y).astype(jnp.float32) * root_mask
            root_correct = root_correct + rc
            root_targets = root_targets + root_mask
            type_correct = type_correct + rc
            type_targets = type_targets + root_mask

        for t in range(T):
            step_mask = batch["step_mask"][:, t]

            last_id = batch["last_motif_id"][:, t].astype(jnp.int32)
            h_ctx = batched_take(h_f, last_id)

            part_mask_t = batch["part_motif_mask"][:, t] if self.decode_full_context else None
            logits_type = self.next_head(type_ctx(h_ctx, part_mask_t), z)
            y_type = batch["y_next_motif_type"][:, t].astype(jnp.int32)
            type_pred = jnp.argmax(logits_type, axis=-1).astype(jnp.int32)
            tc = (type_pred == y_type).astype(jnp.float32) * step_mask
            type_correct = type_correct + tc
            type_targets = type_targets + step_mask
            type_step_correct_list.append(tc)
            type_step_scored_list.append(step_mask.astype(jnp.float32))

            # --- Attachment: rebuild the exact pair grid + masks used in `loss` ---
            h_new = self.encode_new_motif_atoms(
                batch["new_atom_x"][:, t],
                batch["new_atom_s"][:, t],
                batch["new_atom_r"][:, t],
                batch["new_atom_e"][:, t],
                batch["new_atom_node_mask"][:, t],
                batch["new_atom_edge_mask"][:, t],
            )

            new_anchor_ids = batch["new_anchor_indices"][:, t]
            part_anchor_ids = batch["part_anchor_indices"][:, t]

            new_anchor_mask = (new_anchor_ids >= 0).astype(jnp.float32)
            part_anchor_mask = (part_anchor_ids >= 0).astype(jnp.float32)

            new_anchor_safe = jnp.where(new_anchor_ids >= 0, new_anchor_ids, 0).astype(jnp.int32)
            part_anchor_safe = jnp.where(part_anchor_ids >= 0, part_anchor_ids, 0).astype(jnp.int32)

            h_new_anchor = jnp.take_along_axis(h_new, new_anchor_safe[:, :, None], axis=1)
            h_part_anchor = jnp.take_along_axis(h_a, part_anchor_safe[:, :, None], axis=1)

            h_ctx_part = h_ctx[:, None, :].repeat(h_part_anchor.shape[1], axis=1)
            h_ctx_new = h_ctx[:, None, :].repeat(h_new_anchor.shape[1], axis=1)

            part_use = batch["part_anchor_use_count"][:, t][..., None]
            new_use = jnp.zeros(
                (h_new_anchor.shape[0], h_new_anchor.shape[1], 1), dtype=h_new_anchor.dtype)

            h_part_anchor = jnp.concatenate([h_part_anchor, h_ctx_part, part_use], axis=-1)
            h_new_anchor = jnp.concatenate([h_new_anchor, h_ctx_new, new_use], axis=-1)

            pair_logits = self.bond_head(
                h_new_anchor, h_part_anchor, z, new_anchor_mask, part_anchor_mask)

            anchor_valence_mask = batch["anchor_valence_mask"][:, t]
            valid_pair_mask = (
                new_anchor_mask[:, :, None]
                * part_anchor_mask[:, None, :]
                * anchor_valence_mask
            )

            y_i = batch["y_attach_i"][:, t].astype(jnp.int32)
            y_j = batch["y_attach_j"][:, t].astype(jnp.int32)
            batch_idx = jnp.arange(valid_pair_mask.shape[0])

            target_valid = valid_pair_mask[batch_idx, y_i, y_j]
            valid_pair_mask = valid_pair_mask.at[batch_idx, y_i, y_j].set(
                jnp.where(step_mask > 0, 1.0, target_valid))

            valid_any = jnp.any(valid_pair_mask > 0, axis=(1, 2))
            safe_valid_pair_mask = jnp.where(
                valid_any[:, None, None], valid_pair_mask, jnp.ones_like(valid_pair_mask))

            pair_logits = jnp.where(safe_valid_pair_mask > 0, pair_logits, -1e4)

            new_anchor_role = batch["new_anchor_role"][:, t]
            part_anchor_role = batch["part_anchor_role"][:, t]
            part_anchor_motif_type = batch["part_anchor_motif_type"][:, t]
            part_anchor_use_count = batch["part_anchor_use_count"][:, t].astype(jnp.int32)

            target_new_role = new_anchor_role[batch_idx, y_i]
            target_part_role = part_anchor_role[batch_idx, y_j]
            target_part_type = part_anchor_motif_type[batch_idx, y_j]
            target_part_use = part_anchor_use_count[batch_idx, y_j]

            pos_mask = (
                (new_anchor_role[:, :, None] == target_new_role[:, None, None])
                & (part_anchor_role[:, None, :] == target_part_role[:, None, None])
                & (part_anchor_motif_type[:, None, :] == target_part_type[:, None, None])
                & (part_anchor_use_count[:, None, :] == target_part_use[:, None, None])
            ).astype(jnp.float32)
            pos_mask = pos_mask * safe_valid_pair_mask

            pos_any = jnp.any(pos_mask > 0, axis=(1, 2))

            # argmax over the flattened valid pair grid; a hit is when that cell is
            # in the (duplicate-aware) positive set -- the same notion of "correct
            # attachment" the multi-positive training loss rewards.
            A, P = pair_logits.shape[1], pair_logits.shape[2]
            flat_logits = pair_logits.reshape(B, A * P)
            flat_pos = pos_mask.reshape(B, A * P)
            pred_idx = jnp.argmax(flat_logits, axis=-1)
            hit = jnp.take_along_axis(flat_pos, pred_idx[:, None], axis=1).squeeze(1)

            step_scored = (step_mask > 0) & valid_any & pos_any
            step_scored_f = step_scored.astype(jnp.float32)
            pair_step_hit = (hit > 0).astype(jnp.float32) * step_scored_f
            pair_correct = pair_correct + pair_step_hit
            pair_targets = pair_targets + step_scored_f
            pair_step_correct_list.append(pair_step_hit)
            pair_step_scored_list.append(step_scored_f)

            if self.predict_bond_type:
                h_bond_new = batched_take(h_new_anchor, y_i)
                h_bond_part = batched_take(h_part_anchor, y_j)
                logits_bond = self.bond_type_head(h_bond_new, h_bond_part, z)
                bond_pred = jnp.argmax(logits_bond, axis=-1).astype(jnp.int32)
                y_bond = batch["y_attach_bond_type"][:, t].astype(jnp.int32) - 1
                bond_scored = step_mask.astype(jnp.float32)
                bond_correct = bond_correct + (
                    (bond_pred == y_bond).astype(jnp.float32) * bond_scored
                )
                bond_targets = bond_targets + bond_scored

        # A molecule is exactly reconstructed iff every scored decision is correct.
        type_ok = (type_targets - type_correct) < 0.5
        pair_ok = (pair_targets - pair_correct) < 0.5
        bond_ok = (bond_targets - bond_correct) < 0.5
        mol_exact = (type_ok & pair_ok & bond_ok).astype(jnp.float32)

        # (B, T) per-step stacks; empty T guarded for safety.
        def _stack(lst):
            return (jnp.stack(lst, axis=1) if lst
                    else jnp.zeros((B, 0), dtype=jnp.float32))

        return {
            "type_correct": type_correct,
            "type_targets": type_targets,
            "pair_correct": pair_correct,
            "pair_targets": pair_targets,
            "bond_correct": bond_correct,
            "bond_targets": bond_targets,
            "root_correct": root_correct,
            "root_targets": root_targets,
            "mol_exact": mol_exact,
            "root_pred": root_pred_out,
            "type_step_correct": _stack(type_step_correct_list),
            "type_step_scored": _stack(type_step_scored_list),
            "pair_step_correct": _stack(pair_step_correct_list),
            "pair_step_scored": _stack(pair_step_scored_list),
        }
