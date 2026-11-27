from __future__ import annotations
from dataclasses import dataclass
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


@dataclass(frozen=True)
class BatchPadding:
    """Fixed tensor sizes used by one encoder training run.

    The values are derived from every successfully validated molecule before
    training starts.  They therefore remove padding only; they never cap,
    truncate, or discard a molecule.
    """

    max_atoms: int = MAX_ATOMS
    max_atom_edges: int = MAX_ATOM_EDGES
    max_motifs: int = MAX_MOTIFS
    max_motif_edges: int = MAX_MOTIF_EDGES
    max_steps: int = MAX_STEPS
    max_new_atoms: int = MAX_NEW_ATOMS
    max_new_edges: int = MAX_NEW_EDGES
    max_new_anchors: int = MAX_NEW_ANCHORS
    max_part_anchors: int = MAX_PART_ANCHORS

    @classmethod
    def from_molecules(cls, molecules) -> "BatchPadding":
        molecules = list(molecules)
        if not molecules:
            raise ValueError("Cannot derive encoder padding from an empty dataset")

        max_motifs = max(int(mol.num_motifs) for mol in molecules)
        if max_motifs > MAX_MOTIFS:
            raise ValueError(
                f"Dataset requires {max_motifs} motifs, but HierAE currently "
                f"supports at most {MAX_MOTIFS}. Refusing to truncate motifs."
            )

        def nested_max(attribute: str) -> int:
            return max(
                (len(value) for mol in molecules for value in getattr(mol, attribute)),
                default=0,
            )

        return cls(
            max_atoms=max(1, max(int(mol.num_atoms) for mol in molecules)),
            max_atom_edges=max(1, max(len(mol.atom_s) for mol in molecules)),
            # AtomToMotifAttention currently has a fixed MAX_MOTIFS output.
            # Retaining this dimension keeps the model architecture unchanged.
            max_motifs=MAX_MOTIFS,
            max_motif_edges=max(1, max(len(mol.motif_s) for mol in molecules)),
            max_steps=max(1, max(int(mol.T) for mol in molecules)),
            max_new_atoms=max(1, nested_max("new_atom_x")),
            max_new_edges=max(1, nested_max("new_atom_s")),
            max_new_anchors=max(1, nested_max("new_anchor_indices")),
            max_part_anchors=max(1, nested_max("part_anchor_indices")),
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "max_atoms": self.max_atoms,
            "max_atom_edges": self.max_atom_edges,
            "max_motifs": self.max_motifs,
            "max_motif_edges": self.max_motif_edges,
            "max_steps": self.max_steps,
            "max_new_atoms": self.max_new_atoms,
            "max_new_edges": self.max_new_edges,
            "max_new_anchors": self.max_new_anchors,
            "max_part_anchors": self.max_part_anchors,
        }


DEFAULT_BATCH_PADDING = BatchPadding()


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

def pad_atoms(atom_x: np.ndarray, max_atoms: int) -> np.ndarray:
    F = atom_x.shape[1]
    out = np.zeros((max_atoms, F), dtype=np.float32)
    n = min(atom_x.shape[0], max_atoms)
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


def _require_at_most(label: str, actual: int, limit: int) -> None:
    if actual > limit:
        raise ValueError(
            f"{label} requires {actual} entries but padding allows {limit}; "
            "refusing to truncate encoder input"
        )


def validate_batch_padding(mol, padding: BatchPadding) -> None:
    if padding.max_motifs != MAX_MOTIFS:
        raise ValueError(
            f"max_motifs must remain {MAX_MOTIFS} to preserve the current "
            "HierAE architecture"
        )

    _require_at_most("atoms", int(mol.num_atoms), padding.max_atoms)
    _require_at_most("atom edges", len(mol.atom_s), padding.max_atom_edges)
    _require_at_most("motifs", int(mol.num_motifs), padding.max_motifs)
    _require_at_most("motif edges", len(mol.motif_s), padding.max_motif_edges)
    _require_at_most("decode steps", int(mol.T), padding.max_steps)

    step_fields = (
        "part_atom_node_mask",
        "part_atom_edge_mask",
        "part_motif_mask",
        "part_motif_edge_mask",
        "new_atom_x",
        "new_atom_s",
        "new_atom_r",
        "new_atom_e",
        "new_atom_node_mask",
        "new_atom_edge_mask",
        "new_anchor_indices",
        "part_anchor_indices",
        "part_anchor_use_count",
        "new_anchor_role",
        "part_anchor_role",
        "part_anchor_motif_type",
        "attach_i",
        "attach_j",
        "anchor_valence_mask",
    )
    for field in step_fields:
        if len(getattr(mol, field)) != int(mol.T):
            raise ValueError(
                f"{field} has {len(getattr(mol, field))} steps but mol.T={mol.T}"
            )

    for t in range(int(mol.T)):
        _require_at_most(
            f"step {t} partial atom mask",
            len(mol.part_atom_node_mask[t]),
            padding.max_atoms,
        )
        _require_at_most(
            f"step {t} partial atom-edge mask",
            len(mol.part_atom_edge_mask[t]),
            padding.max_atom_edges,
        )
        _require_at_most(
            f"step {t} partial motif mask",
            len(mol.part_motif_mask[t]),
            padding.max_motifs,
        )
        _require_at_most(
            f"step {t} partial motif-edge mask",
            len(mol.part_motif_edge_mask[t]),
            padding.max_motif_edges,
        )
        _require_at_most(
            f"step {t} new atoms",
            len(mol.new_atom_x[t]),
            padding.max_new_atoms,
        )
        _require_at_most(
            f"step {t} new atom edges",
            len(mol.new_atom_s[t]),
            padding.max_new_edges,
        )
        _require_at_most(
            f"step {t} new anchors",
            len(mol.new_anchor_indices[t]),
            padding.max_new_anchors,
        )
        _require_at_most(
            f"step {t} partial anchors",
            len(mol.part_anchor_indices[t]),
            padding.max_part_anchors,
        )

        anchor_mask = np.asarray(mol.anchor_valence_mask[t])
        expected_anchor_shape = (
            len(mol.new_anchor_indices[t]),
            len(mol.part_anchor_indices[t]),
        )
        if anchor_mask.shape != expected_anchor_shape:
            raise ValueError(
                f"step {t} anchor_valence_mask has shape {anchor_mask.shape}, "
                f"expected {expected_anchor_shape}"
            )
        if not 0 <= int(mol.attach_i[t]) < expected_anchor_shape[0]:
            raise ValueError(f"step {t} attach_i is outside the new-anchor array")
        if not 0 <= int(mol.attach_j[t]) < expected_anchor_shape[1]:
            raise ValueError(f"step {t} attach_j is outside the partial-anchor array")


def build_batch(
    mol,
    padding: BatchPadding | None = None,
) -> Dict[str, np.ndarray]:
    padding = padding or DEFAULT_BATCH_PADDING
    validate_batch_padding(mol, padding)

    batch: Dict[str, np.ndarray] = {}

    batch["atom_x"] = pad_atoms(mol.atom_x, padding.max_atoms)
    batch["atom_s"] = pad_edges(mol.atom_s, padding.max_atom_edges)
    batch["atom_r"] = pad_edges(mol.atom_r, padding.max_atom_edges)
    batch["atom_e"] = pad_edge_feats(mol.atom_e, padding.max_atom_edges)

    batch["atom_node_mask"] = pad_mask(mol.num_atoms, padding.max_atoms)
    batch["atom_edge_mask"] = pad_mask(len(mol.atom_s), padding.max_atom_edges)
    batch["atom_to_motif"] = pad_int(mol.atom_to_motif, padding.max_atoms)

    batch["motif_type"] = pad_int(mol.motif_type, padding.max_motifs)
    batch["motif_mask"] = pad_mask(mol.num_motifs, padding.max_motifs)

    batch["motif_s"] = pad_edges(mol.motif_s, padding.max_motif_edges)
    batch["motif_r"] = pad_edges(mol.motif_r, padding.max_motif_edges)
    batch["motif_e"] = pad_edge_feats(mol.motif_e, padding.max_motif_edges)
    batch["motif_edge_mask"] = pad_mask(len(mol.motif_s), padding.max_motif_edges)

    batch["root_id"] = np.int32(mol.root_id)
    batch["n_motifs"] = np.int32(mol.num_motifs)
    batch["total_charge"] = np.array(mol.total_charge, dtype=np.float32)
    batch["logp"] = np.array(getattr(mol, "logp", 0.0), dtype=np.float32)
    batch["qed"] = np.array(getattr(mol, "qed", 0.0), dtype=np.float32)
    batch["sas"] = np.array(getattr(mol, "sas", 0.0), dtype=np.float32)

    batch["step_mask"] = pad_mask(mol.T, padding.max_steps)
    batch["last_motif_id"] = pad_int(mol.last_ids, padding.max_steps)
    batch["y_next_motif_type"] = pad_int(mol.next_types, padding.max_steps)

    part_atom_node_mask = np.zeros((padding.max_steps, padding.max_atoms), np.float32)
    part_atom_edge_mask = np.zeros((padding.max_steps, padding.max_atom_edges), np.float32)
    part_motif_mask = np.zeros((padding.max_steps, padding.max_motifs), np.float32)
    part_motif_edge_mask = np.zeros(
        (padding.max_steps, padding.max_motif_edges), np.float32
    )

    new_atom_x = np.zeros(
        (padding.max_steps, padding.max_new_atoms, mol.atom_x.shape[-1]),
        np.float32,
    )
    new_atom_s = np.zeros((padding.max_steps, padding.max_new_edges), np.int32)
    new_atom_r = np.zeros((padding.max_steps, padding.max_new_edges), np.int32)
    new_atom_e = np.zeros((padding.max_steps, padding.max_new_edges, 1), np.int32)

    new_atom_node_mask = np.zeros(
        (padding.max_steps, padding.max_new_atoms), np.float32
    )
    new_atom_edge_mask = np.zeros(
        (padding.max_steps, padding.max_new_edges), np.float32
    )

    new_anchor_indices = np.full(
        (padding.max_steps, padding.max_new_anchors), -1, np.int32
    )
    part_anchor_indices = np.full(
        (padding.max_steps, padding.max_part_anchors), -1, np.int32
    )
    part_anchor_use_count = np.zeros(
        (padding.max_steps, padding.max_part_anchors), np.float32
    )

    new_anchor_role = np.full(
        (padding.max_steps, padding.max_new_anchors), -1, np.int32
    )
    part_anchor_role = np.full(
        (padding.max_steps, padding.max_part_anchors), -1, np.int32
    )
    part_anchor_motif_type = np.full(
        (padding.max_steps, padding.max_part_anchors), -1, np.int32
    )

    anchor_valence_mask = np.zeros(
        (
            padding.max_steps,
            padding.max_new_anchors,
            padding.max_part_anchors,
        ),
        np.float32,
    )

    for t in range(mol.T):
        n = len(mol.part_atom_node_mask[t])
        part_atom_node_mask[t, :n] = mol.part_atom_node_mask[t][:n]

        n = len(mol.part_atom_edge_mask[t])
        part_atom_edge_mask[t, :n] = mol.part_atom_edge_mask[t][:n]

        n = len(mol.part_motif_mask[t])
        part_motif_mask[t, :n] = mol.part_motif_mask[t][:n]

        n = len(mol.part_motif_edge_mask[t])
        part_motif_edge_mask[t, :n] = mol.part_motif_edge_mask[t][:n]

        ax = mol.new_atom_x[t]
        n = len(ax)
        new_atom_x[t, :n] = ax[:n]

        s = mol.new_atom_s[t]
        r = mol.new_atom_r[t]
        e = mol.new_atom_e[t]

        m = len(s)
        new_atom_s[t, :m] = s[:m]
        new_atom_r[t, :m] = r[:m]

        if len(e) > 0:
            new_atom_e[t, :m] = e[:m]

        n = len(mol.new_atom_node_mask[t])
        new_atom_node_mask[t, :n] = mol.new_atom_node_mask[t][:n]

        n = len(mol.new_atom_edge_mask[t])
        new_atom_edge_mask[t, :n] = mol.new_atom_edge_mask[t][:n]

        a = mol.new_anchor_indices[t]
        n = len(a)
        new_anchor_indices[t, :n] = a[:n]

        a = mol.part_anchor_indices[t]
        n = len(a)
        part_anchor_indices[t, :n] = a[:n]

        c = mol.part_anchor_use_count[t]
        n = len(c)
        part_anchor_use_count[t, :n] = c[:n]

        nr = mol.new_anchor_role[t]
        n = len(nr)
        new_anchor_role[t, :n] = np.asarray(nr[:n], dtype=np.int32)

        pr = mol.part_anchor_role[t]
        n = len(pr)
        part_anchor_role[t, :n] = np.asarray(pr[:n], dtype=np.int32)

        pt = mol.part_anchor_motif_type[t]
        n = len(pt)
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

    batch["y_attach_i"] = pad_int(mol.attach_i, padding.max_steps)
    batch["y_attach_j"] = pad_int(mol.attach_j, padding.max_steps)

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

        hs = jnp.take_along_axis(h, s[..., None], axis=1)
        hr = jnp.take_along_axis(h, r[..., None], axis=1)

        m_in = jnp.concatenate([hs, hr, e], axis=-1)
        m = nn.Dense(self.hidden_dim)(m_in)
        m = nn.relu(m)
        m = m * edge_mask[..., None]

        agg = jnp.zeros((B, N, self.hidden_dim), dtype=h.dtype)
        batch_idx = jnp.arange(B)[:, None]
        agg = agg.at[batch_idx, r].add(m)

        deg = jnp.zeros((B, N), dtype=h.dtype)
        deg = deg.at[batch_idx, r].add(edge_mask)
        deg = jnp.maximum(deg, 1.0)
        agg = agg / deg[..., None]

        out = nn.Dense(self.hidden_dim)(jnp.concatenate([h, agg], axis=-1))
        out = nn.relu(out)
        out = out * node_mask[..., None]
        return out


class AtomMPN(nn.Module):
    hidden_dim: int
    embed_dim: int
    num_layers: int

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

    @nn.compact
    def __call__(self, x, s, r, e, node_mask, edge_mask):
        atomic_num = x[..., 0].astype(jnp.int32)
        hydrogen = x[..., 1].astype(jnp.int32)

        h_type = self.atom_type_embed(atomic_num)
        h_h = self.hydrogen_embed(hydrogen)

        h = jnp.concatenate([h_type, h_h], axis=-1)
        h = self.atom_feature_mlp(h)

        bond_type = e[..., 0].astype(jnp.int32)
        e_emb = self.bond_type_embed(bond_type)
        e_emb = self.edge_feature_mlp(e_emb)
        e_emb = e_emb * edge_mask[..., None]

        h = nn.LayerNorm()(h)
        h = h * node_mask[..., None]
        h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        for _ in range(self.num_layers):
            dh = MPNLayer(self.hidden_dim)(h, s, r, e_emb, node_mask, edge_mask)
            h = h + dh
            h = nn.LayerNorm()(h)
            h = h * node_mask[..., None]
            h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        return h


class MotifMPN(nn.Module):
    hidden_dim: int
    num_layers: int

    @nn.compact
    def __call__(self, h_motif, s, r, e, node_mask, edge_mask):
        h = h_motif * node_mask[..., None]

        for _ in range(self.num_layers):
            dh = MPNLayer(self.hidden_dim)(h, s, r, e, node_mask, edge_mask)
            h = h + dh
            h = h * node_mask[..., None]
            h = nn.LayerNorm(epsilon=1e-6)(h)

        h = h * node_mask[..., None]
        return h


class AtomToMotifAttention(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h_atoms, atom_to_motif, n_motifs, atom_node_mask):
        B, N, H = h_atoms.shape
        M = MAX_MOTIFS

        scores = nn.Dense(1)(h_atoms).squeeze(-1)
        scores = jnp.where(atom_node_mask > 0, scores, -1e9)

        scores_exp = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
        weights = jnp.zeros_like(scores_exp)

        batch_idx = jnp.arange(B)[:, None]
        weights = weights.at[batch_idx, atom_to_motif].add(scores_exp)

        denom = jnp.maximum(weights, 1e-6)

        attn = scores_exp / jnp.take_along_axis(
            denom,
            atom_to_motif,
            axis=1
        )

        attn = attn * atom_node_mask

        h_motif = jnp.zeros((B, M, H), dtype=h_atoms.dtype)
        h_motif = h_motif.at[batch_idx, atom_to_motif].add(
            h_atoms * attn[..., None]
        )

        motif_mask = (jnp.arange(M)[None, :] < n_motifs[:, None]).astype(h_atoms.dtype)
        h_motif = h_motif * motif_mask[:, :, None]

        return h_motif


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
        h_new = nn.LayerNorm(epsilon=1e-6)(h_new)
        h_part = nn.LayerNorm(epsilon=1e-6)(h_part)
        z = nn.LayerNorm(epsilon=1e-6)(z)

        A = h_new.shape[0]
        B = h_part.shape[0]

        hn = jnp.broadcast_to(h_new[:, None, :], (A, B, h_new.shape[-1]))
        hp = jnp.broadcast_to(h_part[None, :, :], (A, B, h_part.shape[-1]))
        zz = jnp.broadcast_to(z[None, None, :], (A, B, z.shape[-1]))

        pair_feat = jnp.concatenate(
            [hn, hp, hn * hp, jnp.abs(hn - hp), zz],
            axis=-1,
        )

        logits = nn.Dense(self.hidden_dim)(pair_feat)
        logits = nn.relu(logits)
        logits = nn.Dense(self.hidden_dim // 2)(logits)
        logits = nn.relu(logits)
        logits = nn.Dense(1)(logits).squeeze(-1)

        valid = (new_mask[:, None] * part_mask[None, :]) > 0
        logits = jnp.where(valid, logits, -1e4)
        return logits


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
    latent_head_layers: int = 3
    variational: bool = False
    latent_append: Tuple[str, ...] = ("total_charge",)

    def setup(self):
        if self.latent_head_layers not in (2, 3):
            raise ValueError("latent_head_layers must be either 2 or 3")

        self.atom_mpn = AtomMPN(
            hidden_dim=self.atom_dim,
            embed_dim=self.atom_embed_dim,
            num_layers=self.atom_layers
        )

        self.motif_mpn = MotifMPN(
            hidden_dim=self.motif_dim,
            num_layers=self.motif_layers
        )
        self.atom_to_motif_proj = nn.Dense(self.motif_dim)

        self.z_norm_in = nn.LayerNorm()
        self.z_norm_out = nn.LayerNorm()
        self.root_attention = nn.Dense(1)
        self.z_dense1 = nn.Dense(self.motif_dim)
        self.z_dense2 = nn.Dense(
            self.motif_dim
            if self.variational or self.latent_head_layers == 3
            else self.latent_dim
        )
        if self.variational:
            self.z_mean = nn.Dense(self.latent_dim)
            self.z_logvar = nn.Dense(
                self.latent_dim,
                kernel_init=nn.initializers.normal(1e-3),
                bias_init=nn.initializers.zeros,
            )
        elif self.latent_head_layers == 3:
            self.z_dense3 = nn.Dense(self.latent_dim)

        self.z_dropout = nn.Dropout(self.dropout)

        self.atom_to_motif = AtomToMotifAttention(self.atom_dim)

        self.motif_embed = nn.Embed(
            self.motif_vocab,
            self.motif_embed_dim
        )

        self.motif_embed_proj = nn.Dense(self.motif_dim)

        self.next_head = NextMotifHead(hidden_dim=self.motif_dim, out_dim=self.motif_vocab + 1)
        self.bond_head = BondHead(hidden_dim=self.motif_dim)
        self.charge_head = ChargeHead(hidden_dim=self.motif_dim)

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
            batch["atom_node_mask"]
        )
        h_f0 = self.atom_to_motif_proj(h_f0)

        motif_type = batch["motif_type"]
        h_f0 += self.motif_embed_proj(self.motif_embed(motif_type))

        h_f = self.motif_mpn(
            h_f0,
            batch["motif_s"],
            batch["motif_r"],
            batch["motif_e"],
            batch["motif_mask"],
            batch["motif_edge_mask"],
        )

        motif_mask = batch["motif_mask"]

        scores = self.root_attention(h_f).squeeze(-1)
        scores = jnp.where(motif_mask > 0, scores, -1e9)

        weights = jax.nn.softmax(scores, axis=1)
        weights = weights * motif_mask
        weights = weights / jnp.maximum(
            jnp.sum(weights, axis=1, keepdims=True),
            1e-6
        )

        h_root = jnp.sum(
            h_f * weights[..., None],
            axis=1
        )

        atom_mask = batch["atom_node_mask"]
        h_atom_global = jnp.sum(
            h_a * atom_mask[..., None],
            axis=1
        ) / jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1.0)

        motif_mask = batch["motif_mask"]
        h_motif_global = jnp.sum(
            h_f * motif_mask[..., None],
            axis=1
        ) / jnp.maximum(jnp.sum(motif_mask, axis=1, keepdims=True), 1.0)

        h_global = jnp.concatenate(
            [h_root, h_atom_global, h_motif_global],
            axis=-1
        )

        h_global = self.z_norm_in(h_global)
        z = self.z_dense1(h_global)
        z = jnp.tanh(z)
        z = self.z_dropout(z, deterministic=not train)

        z = self.z_dense2(z)
        if self.variational:
            z = jnp.tanh(z)
            z = self.z_dropout(z, deterministic=not train)
            latent_mean = self.z_mean(z)
            latent_logvar = jnp.clip(self.z_logvar(z), -10.0, 10.0)
            if train:
                eps = jax.random.normal(
                    self.make_rng("latent"),
                    latent_mean.shape,
                    latent_mean.dtype,
                )
                z = latent_mean + jnp.exp(0.5 * latent_logvar) * eps
            else:
                z = latent_mean
        elif self.latent_head_layers == 3:
            z = jnp.tanh(z)
            z = self.z_dropout(z, deterministic=not train)
            z = self.z_dense3(z)
            latent_mean = z
            latent_logvar = jnp.zeros_like(z)
        else:
            latent_mean = z
            latent_logvar = jnp.zeros_like(z)
        z_latent = z

        append_values = []
        for name in self.latent_append:
            if name == "total_charge":
                append_values.append(batch[name][:, None] / 5.0)
            elif name == "logp":
                append_values.append(batch[name][:, None] / 5.0)
            elif name == "qed":
                append_values.append(batch[name][:, None])
            elif name == "sas":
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

        num_motifs = batch["n_motifs"]
        single_mask = (num_motifs == 1).astype(jnp.float32)

        single_y = batch["motif_type"][:, 0].astype(jnp.int32)
        single_logits = self.next_head(h_root, z)

        single_type_loss = jax.vmap(ce_loss_from_logits)(single_logits, single_y)
        single_type_loss = jnp.where(single_mask > 0, single_type_loss, 0.0)

        loss_type_total = loss_type_total + jnp.sum(single_type_loss)

        for t in range(T):
            step_mask = batch["step_mask"][:, t]

            last_id = batch["last_motif_id"][:, t].astype(jnp.int32)
            h_ctx = batched_take(h_f, last_id)

            logits_type = self.next_head(h_ctx, z)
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

            def bond_apply(hn, hp, zz, nm, pm):
                return self.bond_head(hn, hp, zz, nm, pm)

            pair_logits = jax.vmap(bond_apply)(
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

        num_step_targets = jnp.sum(batch["step_mask"])
        num_single_targets = jnp.sum(single_mask)

        num_type_targets = jnp.maximum(num_step_targets + num_single_targets, 1.0)
        num_pair_targets = jnp.maximum(num_step_targets, 1.0)

        loss_type_total = loss_type_total / num_type_targets
        loss_pair_total = loss_pair_total / num_pair_targets

        recon = loss_type_total + loss_pair_total
        loss_total = recon + loss_charge

        return {
            "loss_total": loss_total,
            "loss_recon": recon,
            "loss_type": loss_type_total,
            "loss_pair": loss_pair_total,
            "loss_charge": loss_charge,
        }

    def encode_latents(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        enc = self.encode_full(batch)
        return {
            "motif_latents": enc["h_f"],
            "motif_mask": enc["motif_mask"],
            "molecule_latent": enc["z"],
        }
