from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import linen as nn

from MOFMOD.normalization import MaskedFeatureNorm, layer_norm_or_identity
from MOFMOD.classification import validate_classification_head

MOTIF, LINKER, NODE = 0, 1, 2


def gaussian_distance_expansion(dist, dmin=0.0, radius=8.0, step=0.2):
    n = int(math.floor((radius - dmin) / step)) + 1
    centers = jnp.asarray(dmin + step * jnp.arange(n), dtype=dist.dtype)
    return jnp.exp(-((dist[..., None] - centers) ** 2) / (step**2 + 1e-8))


def build_shift_vectors(max_image_number, dtype=jnp.float32):
    m = int(max_image_number)
    return jnp.asarray(
        [[i, j, k] for i in range(-m, m + 1)
         for j in range(-m, m + 1)
         for k in range(-m, m + 1)],
        dtype=dtype,
    )


def periodic_directed_neighbor_graph_with_vectors(
    pos,
    cell,
    receiver_mask,
    sender_mask,
    max_neighbors,
    radius,
    max_image_number,
):
    b, n, _ = pos.shape
    dtype = pos.dtype
    shifts = build_shift_vectors(max_image_number, dtype=dtype)
    s = shifts.shape[0]
    shift_cart = jnp.einsum("sr,brk->bsk", shifts, cell)

    rel = (
        pos[:, None, :, None, :]
        + shift_cart[:, None, None, :, :]
        - pos[:, :, None, None, :]
    )
    dist = jnp.linalg.norm(rel, axis=-1)

    valid = (
        (receiver_mask[:, :, None, None] > 0)
        & (sender_mask[:, None, :, None] > 0)
    )
    zero_shift = jnp.all(shifts == 0, axis=-1)
    self_zero = (
        jnp.eye(n, dtype=bool)[None, :, :, None]
        & zero_shift[None, None, None, :]
    )
    valid = valid & (~self_zero) & (dist <= radius)

    large = jnp.asarray(1e6, dtype=dtype)
    sortable = jnp.where(valid, dist, large).reshape(b, n, n * s)
    flat_dist = dist.reshape(b, n, n * s)
    flat_rel = rel.reshape(b, n, n * s, 3)
    order = jnp.argsort(sortable, axis=-1)[:, :, :max_neighbors]

    nbr_dist = jnp.take_along_axis(flat_dist, order, axis=-1)
    selected = jnp.take_along_axis(sortable, order, axis=-1)
    nbr_mask = (selected < large * 0.5).astype(dtype)
    nbr_idx = (order // s).astype(jnp.int32)
    nbr_vec = jnp.take_along_axis(flat_rel, order[..., None], axis=2)
    nbr_vec = nbr_vec * nbr_mask[..., None]
    return nbr_idx, nbr_dist, nbr_mask, nbr_vec


def normalized_lattice_gram_descriptor(cell, eps=1e-8):
    gram = jnp.einsum("bij,bkj->bik", cell, cell)
    volume = jnp.abs(jnp.linalg.det(cell))
    scale_sq = jnp.maximum(volume, eps) ** (2.0 / 3.0)
    gram = gram / scale_sq[:, None, None]
    return jnp.stack(
        [
            gram[:, 0, 0],
            gram[:, 1, 1],
            gram[:, 2, 2],
            gram[:, 0, 1],
            gram[:, 0, 2],
            gram[:, 1, 2],
        ],
        axis=-1,
    )


class ThreeBodyDirectedCGCNNLayer(nn.Module):
    d_model: int
    angle_basis_size: int = 8
    angular_hidden_dim: int = 32
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        x,
        nbr_fea,
        nbr_idx,
        nbr_dist,
        nbr_vec,
        nbr_mask,
        receiver_mask,
        cutoff,
        axis_name=None,
        train=True,
    ):
        b, n, d = x.shape
        m = nbr_idx.shape[-1]

        all_x = jnp.broadcast_to(x[:, None, :, :], (b, n, n, d))
        nbr_x = jnp.take_along_axis(all_x, nbr_idx[..., None], axis=2)
        center_x = jnp.broadcast_to(x[:, :, None, :], (b, n, m, d))

        norm = jnp.maximum(nbr_dist, 1e-8)
        unit = nbr_vec / norm[..., None]
        cos_theta = jnp.einsum("bnjd,bnkd->bnjk", unit, unit)
        cos_theta = jnp.clip(cos_theta, -1.0, 1.0)
        theta = jnp.arccos(cos_theta)

        orders = jnp.arange(1, self.angle_basis_size + 1, dtype=x.dtype)
        angle_basis = jnp.cos(theta[..., None] * orders)

        pair_mask = nbr_mask[..., :, None] * nbr_mask[..., None, :]
        off_diag = 1.0 - jnp.eye(m, dtype=x.dtype)[None, None, :, :]
        triplet_mask = pair_mask * off_diag

        envelope = 0.5 * (
            jnp.cos(jnp.pi * jnp.clip(nbr_dist / cutoff, 0.0, 1.0)) + 1.0
        )
        triplet_weight = (
            triplet_mask
            * envelope[..., :, None]
            * envelope[..., None, :]
        )

        center_triplet = nn.Dense(
            self.angular_hidden_dim,
            use_bias=False,
            name="triplet_center_projection",
        )(x)[:, :, None, None, :]

        neighbor_projection = nn.Dense(
            self.angular_hidden_dim,
            use_bias=False,
            name="triplet_neighbor_projection",
        )(nbr_x)
        neighbor_j = neighbor_projection[:, :, :, None, :]
        neighbor_k = neighbor_projection[:, :, None, :, :]

        radial_projection = nn.Dense(
            self.angular_hidden_dim,
            use_bias=False,
            name="triplet_radial_projection",
        )(nbr_fea)
        radial_j = radial_projection[:, :, :, None, :]
        radial_k = radial_projection[:, :, None, :, :]

        angle_projection = nn.Dense(
            self.angular_hidden_dim,
            use_bias=True,
            name="triplet_angle_projection",
        )(angle_basis)

        triplet_hidden = (
            center_triplet
            + neighbor_j
            + neighbor_k
            + radial_j
            + radial_k
            + angle_projection
        )
        triplet_hidden = nn.softplus(triplet_hidden)
        triplet_hidden = nn.Dense(
            self.angular_hidden_dim,
            name="triplet_output_projection",
        )(triplet_hidden)
        triplet_hidden = nn.softplus(triplet_hidden)

        weighted_triplets = triplet_hidden * triplet_weight[..., None]
        denom = jnp.maximum(
            jnp.sum(triplet_weight, axis=3, keepdims=False)[..., None],
            1.0,
        )
        angular_context = jnp.sum(weighted_triplets, axis=3) / denom
        angular_context = angular_context * nbr_mask[..., None]

        total = jnp.concatenate(
            [center_x, nbr_x, nbr_fea, angular_context],
            axis=-1,
        )
        gated = nn.Dense(2 * self.d_model, name="fc_full")(total)
        gated = MaskedFeatureNorm(normalization=self.normalization, name="neighbor_norm")(
            gated, nbr_mask, axis_name=axis_name, train=train
        )
        filt, core = jnp.split(gated, 2, axis=-1)

        msg = nn.sigmoid(filt) * nn.softplus(core)
        msg = msg * nbr_mask[..., None]
        summed = jnp.sum(msg, axis=2)
        summed = MaskedFeatureNorm(normalization=self.normalization, name="receiver_norm")(
            summed, receiver_mask, axis_name=axis_name, train=train
        )
        updated = nn.softplus(x + summed)
        return jnp.where(receiver_mask[..., None] > 0, updated, x)


class PairwiseDirectedCGCNNLayer(nn.Module):
    """Three-body layer ablation with the angular context removed."""

    d_model: int
    normalization: str = "layer"

    @nn.compact
    def __call__(self, x, nbr_fea, nbr_idx, nbr_mask, receiver_mask, axis_name=None, train=True):
        b, n, d = x.shape
        m = nbr_idx.shape[-1]

        all_x = jnp.broadcast_to(x[:, None, :, :], (b, n, n, d))
        nbr_x = jnp.take_along_axis(all_x, nbr_idx[..., None], axis=2)
        center_x = jnp.broadcast_to(x[:, :, None, :], (b, n, m, d))

        total = jnp.concatenate([center_x, nbr_x, nbr_fea], axis=-1)
        gated = nn.Dense(2 * self.d_model, name="fc_full")(total)
        gated = MaskedFeatureNorm(normalization=self.normalization, name="neighbor_norm")(
            gated, nbr_mask, axis_name=axis_name, train=train
        )
        filt, core = jnp.split(gated, 2, axis=-1)

        msg = nn.sigmoid(filt) * nn.softplus(core)
        msg = msg * nbr_mask[..., None]
        summed = jnp.sum(msg, axis=2)
        summed = MaskedFeatureNorm(normalization=self.normalization, name="receiver_norm")(
            summed, receiver_mask, axis_name=axis_name, train=train
        )
        updated = nn.softplus(x + summed)
        return jnp.where(receiver_mask[..., None] > 0, updated, x)


class TokenKindFusion(nn.Module):
    d_model: int
    hidden_dim: int
    n_kinds: int = 3
    kind_dim: int = 32
    normalization: str = "layer"

    @nn.compact
    def __call__(self, token_h, type_id, token_mask):
        safe_type_id = jnp.clip(type_id.astype(jnp.int32), 0, self.n_kinds - 1)
        kind_h = nn.Embed(
            num_embeddings=self.n_kinds,
            features=self.kind_dim,
            name="token_kind_embedding",
        )(safe_type_id)

        token_norm = layer_norm_or_identity(token_h, normalization=self.normalization, name="token_norm")
        kind_norm = layer_norm_or_identity(kind_h, normalization=self.normalization, name="kind_norm")
        fusion_input = jnp.concatenate([token_norm, kind_norm], axis=-1)
        hidden = nn.Dense(self.hidden_dim, name="fusion_hidden")(fusion_input)
        hidden = nn.gelu(hidden)
        fused = nn.Dense(self.d_model, name="fusion_out")(hidden)
        fused = jnp.tanh(fused)
        gate = nn.Dense(
            self.d_model,
            name="fusion_gate",
            bias_init=nn.initializers.constant(-6.0),
        )(hidden)
        gate = nn.sigmoid(gate)
        token_h = token_h + gate * fused
        return token_h * token_mask[..., None]


class AtomMotifNodeCrossLevelBlock(nn.Module):
    d_model: int
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        atom_h,
        token_h,
        atom_token_idx,
        atom_mask,
        token_mask,
        type_id,
        axis_name=None,
        train=True,
    ):
        B, A, D = atom_h.shape
        T = token_h.shape[1]

        base_valid = (
            (atom_token_idx >= 0)
            & (atom_token_idx < T)
            & (atom_mask > 0)
        )

        safe_idx = jnp.where(
            base_valid,
            atom_token_idx,
            0,
        ).astype(jnp.int32)

        assigned_type = jnp.take_along_axis(
            type_id,
            safe_idx,
            axis=1,
        )

        valid_assign = (
            base_valid
            & (
                (assigned_type == MOTIF)
                | (assigned_type == LINKER)
                | (assigned_type == NODE)
            )
        )

        safe_idx = jnp.where(
            valid_assign,
            atom_token_idx,
            0,
        ).astype(jnp.int32)

        all_token_h = jnp.broadcast_to(
            token_h[:, None, :, :],
            (B, A, T, D),
        )

        assigned_token_h = jnp.take_along_axis(
            all_token_h,
            safe_idx[..., None, None],
            axis=2,
        )[:, :, 0, :]

        atom_token_pair = jnp.concatenate(
            [
                atom_h,
                assigned_token_h,
                #atom_h * assigned_token_h,
            ],
            axis=-1,
        )

        attn_hidden = nn.Dense(
            self.d_model,
            name="atom_to_token_attn_dense",
        )(atom_token_pair)
        attn_hidden = nn.softplus(attn_hidden)

        attn_score = nn.Dense(
            1,
            name="atom_to_token_attn_score",
        )(attn_hidden).squeeze(-1)

        attn_score = jnp.where(
            valid_assign,
            attn_score,
            jnp.asarray(-1e9, dtype=atom_h.dtype),
        )

        assignment = jax.nn.one_hot(
            safe_idx,
            T,
            dtype=atom_h.dtype,
        )
        assignment *= valid_assign[..., None].astype(atom_h.dtype)

        batch_max = jnp.max(
            attn_score,
            axis=1,
            keepdims=True,
        )

        exp_score = (
            jnp.exp(attn_score - batch_max)
            * valid_assign.astype(atom_h.dtype)
        )

        denominator = jnp.einsum(
            "bat,ba->bt",
            assignment,
            exp_score,
        )[..., None]

        token_atom_message = jnp.einsum(
            "bat,bad->btd",
            assignment,
            atom_h * exp_score[..., None],
        )

        token_atom_message = (
            token_atom_message
            / jnp.maximum(denominator, 1e-6)
        )

        token_atom_message *= token_mask[..., None]

        token_update = nn.Dense(
            self.d_model,
            name="atom_to_token_dense1",
        )(token_atom_message)
        token_update = nn.softplus(token_update)

        token_update = nn.Dense(
            self.d_model,
            name="atom_to_token_dense2",
        )(token_update)

        token_gate = nn.Dense(
            self.d_model,
            name="atom_to_token_gate",
        )(
            jnp.concatenate(
                [token_h, token_update],
                axis=-1,
            )
        )
        token_gate = nn.sigmoid(token_gate)

        source_count = jnp.sum(
            assignment,
            axis=1,
        )

        token_update_mask = (
            (source_count > 0)
            & (
                (type_id == MOTIF)
                | (type_id == LINKER)
                | (type_id == NODE)
            )
            & (token_mask > 0)
        ).astype(token_h.dtype)

        token_h = (
            token_h
            + token_update_mask[..., None]
            * token_gate
            * token_update
        )

        token_h = MaskedFeatureNorm(
            normalization=self.normalization,
            name="token_cross_bn",
        )(token_h, token_mask, axis_name=axis_name, train=train)

        token_h *= token_mask[..., None]

        # Updated motif/node token → assigned atom
        all_token_h = jnp.broadcast_to(
            token_h[:, None, :, :],
            (B, A, T, D),
        )

        assigned_token_h = jnp.take_along_axis(
            all_token_h,
            safe_idx[..., None, None],
            axis=2,
        )[:, :, 0, :]

        atom_update = nn.Dense(
            self.d_model,
            name="token_to_atom_dense1",
        )(assigned_token_h)
        atom_update = nn.softplus(atom_update)

        atom_update = nn.Dense(
            self.d_model,
            name="token_to_atom_dense2",
        )(atom_update)

        atom_gate = nn.Dense(
            self.d_model,
            name="token_to_atom_gate",
        )(
            jnp.concatenate(
                [atom_h, atom_update],
                axis=-1,
            )
        )
        atom_gate = nn.sigmoid(atom_gate)

        atom_h = (
            atom_h
            + valid_assign[..., None].astype(atom_h.dtype)
            * atom_gate
            * atom_update
        )

        atom_h = MaskedFeatureNorm(
            normalization=self.normalization,
            name="atom_cross_bn",
        )(atom_h, atom_mask, axis_name=axis_name, train=train)

        atom_h *= atom_mask[..., None]

        return atom_h, token_h


class MotifLinkerCrossLevelBlock(nn.Module):
    d_model: int
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        token_h,
        token_parent_idx,
        type_id,
        token_mask,
        train=True,
        axis_name=None,
    ):

        B, T, D = token_h.shape

        valid_motif = (
            (token_parent_idx >= 0)
            & (token_parent_idx < T)
            & (type_id == MOTIF)
            & (token_mask > 0)
        )

        safe_parent = jnp.where(
            valid_motif,
            token_parent_idx,
            0,
        ).astype(jnp.int32)

        parent_type = jnp.take_along_axis(
            type_id,
            safe_parent,
            axis=1,
        )

        parent_mask = jnp.take_along_axis(
            token_mask,
            safe_parent,
            axis=1,
        )

        valid_motif = (
            valid_motif
            & (parent_type == LINKER)
            & (parent_mask > 0)
        )

        safe_parent = jnp.where(
            valid_motif,
            token_parent_idx,
            0,
        ).astype(jnp.int32)

        batch_idx = jnp.arange(B)[:, None]

        all_token_h = jnp.broadcast_to(
            token_h[:, None, :, :],
            (B, T, T, D),
        )

        parent_h = jnp.take_along_axis(
            all_token_h,
            safe_parent[..., None, None],
            axis=2,
        )[:, :, 0, :]

        # Motif → linker
        motif_linker_pair = jnp.concatenate(
            [
                token_h,
                parent_h,
                #token_h * parent_h,
            ],
            axis=-1,
        )

        attn_hidden = nn.Dense(
            self.d_model,
            name="motif_to_linker_attn_dense",
        )(motif_linker_pair)
        attn_hidden = nn.softplus(attn_hidden)

        attn_score = nn.Dense(
            1,
            name="motif_to_linker_attn_score",
        )(attn_hidden).squeeze(-1)

        attn_score = jnp.where(
            valid_motif,
            attn_score,
            jnp.asarray(-1e9, dtype=token_h.dtype),
        )

        batch_max = jnp.max(
            attn_score,
            axis=1,
            keepdims=True,
        )

        exp_score = (
            jnp.exp(attn_score - batch_max)
            * valid_motif.astype(token_h.dtype)
        )

        denominator = jnp.zeros(
            (B, T),
            dtype=token_h.dtype,
        )

        denominator = denominator.at[
            batch_idx,
            safe_parent,
        ].add(exp_score)

        pooled_motifs = jnp.zeros(
            (B, T, D),
            dtype=token_h.dtype,
        )

        pooled_motifs = pooled_motifs.at[
            batch_idx,
            safe_parent,
        ].add(
            token_h
            * exp_score[..., None]
            * valid_motif[..., None].astype(token_h.dtype)
        )

        pooled_motifs = pooled_motifs / jnp.maximum(
            denominator[..., None],
            1e-6,
        )

        linker_update = nn.Dense(
            self.d_model,
            name="motif_to_linker_dense1",
        )(pooled_motifs)
        linker_update = nn.softplus(linker_update)

        linker_update = nn.Dense(
            self.d_model,
            name="motif_to_linker_dense2",
        )(linker_update)

        linker_gate = nn.Dense(
            self.d_model,
            name="motif_to_linker_gate",
        )(
            jnp.concatenate(
                [
                    token_h,
                    linker_update,
                ],
                axis=-1,
            )
        )
        linker_gate = nn.sigmoid(linker_gate)

        child_count = jnp.zeros(
            (B, T),
            dtype=token_h.dtype,
        )

        child_count = child_count.at[
            batch_idx,
            safe_parent,
        ].add(
            valid_motif.astype(token_h.dtype)
        )

        linker_update_mask = (
            (type_id == LINKER)
            & (token_mask > 0)
            & (child_count > 0)
        ).astype(token_h.dtype)

        token_h = (
            token_h
            + linker_update_mask[..., None]
            * linker_gate
            * linker_update
        )

        token_h = MaskedFeatureNorm(
            normalization=self.normalization,
            name="motif_to_linker_bn",
        )(token_h, token_mask, axis_name=axis_name, train=train)

        token_h = token_h * token_mask[..., None]

        # Updated linker → motif
        all_token_h = jnp.broadcast_to(
            token_h[:, None, :, :],
            (B, T, T, D),
        )

        updated_parent_h = jnp.take_along_axis(
            all_token_h,
            safe_parent[..., None, None],
            axis=2,
        )[:, :, 0, :]

        motif_update = nn.Dense(
            self.d_model,
            name="linker_to_motif_dense1",
        )(updated_parent_h)
        motif_update = nn.softplus(motif_update)

        motif_update = nn.Dense(
            self.d_model,
            name="linker_to_motif_dense2",
        )(motif_update)

        motif_gate = nn.Dense(
            self.d_model,
            name="linker_to_motif_gate",
        )(
            jnp.concatenate(
                [
                    token_h,
                    motif_update,
                    #token_h * motif_update,
                ],
                axis=-1,
            )
        )
        motif_gate = nn.sigmoid(motif_gate)

        motif_update_mask = valid_motif.astype(
            token_h.dtype,
        )[..., None]

        token_h = (
            token_h
            + motif_update_mask
            * motif_gate
            * motif_update
        )

        token_h = MaskedFeatureNorm(
            normalization=self.normalization,
            name="linker_to_motif_bn",
        )(token_h, token_mask, axis_name=axis_name, train=train)

        return token_h * token_mask[..., None]


class LinkerToMotifPool(nn.Module):
    d_model: int
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        token_h,
        token_parent_idx,
        type_id,
        token_mask,
        train=True,
        axis_name=None,
    ):
        """Update motif tokens from their explicit parent linker token."""

        B, T, D = token_h.shape
        valid_motif = (
            (token_parent_idx >= 0)
            & (token_parent_idx < T)
            & (type_id == MOTIF)
            & (token_mask > 0)
        )
        safe_parent = jnp.where(
            valid_motif,
            token_parent_idx,
            0,
        ).astype(jnp.int32)

        all_token_h = jnp.broadcast_to(
            token_h[:, None, :, :],
            (B, T, T, D),
        )
        parent_h = jnp.take_along_axis(
            all_token_h,
            safe_parent[..., None, None],
            axis=2,
        )[:, :, 0, :]

        update = nn.Dense(
            self.d_model,
            name="linker_to_motif_dense1",
        )(parent_h)
        update = nn.softplus(update)
        update = nn.Dense(
            self.d_model,
            name="linker_to_motif_dense2",
        )(update)

        gate = nn.Dense(
            self.d_model,
            name="linker_to_motif_gate",
        )(
            jnp.concatenate(
                [token_h, update ],
                #token_h * update],
                axis=-1,
            )
        )
        gate = nn.sigmoid(gate)

        motif_update_mask = valid_motif.astype(token_h.dtype)[..., None]
        token_h = token_h + motif_update_mask * gate * update
        token_h = MaskedFeatureNorm(
            normalization=self.normalization,
            name="linker_to_motif_bn",
        )(token_h, token_mask, axis_name=axis_name, train=train)

        return token_h * token_mask[..., None]


class GatedContributionPool(nn.Module):
    hidden_dim: int
    out_dim: int

    @nn.compact
    def __call__(self, x, mask):
        mask = mask.astype(x.dtype)
        h = nn.Dense(self.hidden_dim, name="dense1")(x)
        h = nn.softplus(h)

        value = nn.Dense(self.out_dim, name="value")(h)
        gate = nn.Dense(1, name="gate")(h)
        gate = nn.sigmoid(gate) * mask[..., None]

        weighted = jnp.sum(value * gate, axis=1)
        denom = jnp.maximum(jnp.sum(gate, axis=1), 1e-6)
        return weighted / denom


class MOF_HierCGCNN_Full3Body_Model(nn.Module):
    d_model: int = 64

    atom_layers: int = 2
    motif_layers: int = 2
    linker_layers: int = 2

    atom_cutoff: float = 6.0
    motif_cutoff: Optional[float] = None
    linker_cutoff: Optional[float] = None

    atom_max_neighbors: int = 24
    motif_max_neighbors: Optional[int] = None
    linker_max_neighbors: Optional[int] = None

    atom_max_image_number: int = 1
    motif_max_image_number: Optional[int] = None
    linker_max_image_number: Optional[int] = None

    dmin: float = 0.0
    step: float = 0.2

    atom_embed_dim: int = 64
    max_atomic_number: int = 118

    use_token_type_value_embedding: bool = True
    token_value_embed_dim: int = 32
    max_motif_type_id: int = 400
    max_linker_type_id: int = 30000
    max_node_type_id: int = 10000

    readout_hidden_dim: int = 128
    n_h: int = 1
    readout_dropout: float = 0.0

    atom_angle_basis_size: int = 8
    atom_angular_hidden_dim: int = 32
    motif_angle_basis_size: int = 8
    motif_angular_hidden_dim: int = 32
    linker_angle_basis_size: int = 8
    linker_angular_hidden_dim: int = 32
    lattice_gram_hidden_dim: int = 64
    use_lattice_descriptor: bool = True
    use_three_body: bool = True
    atom_only: bool = False

    task_type: str = "regression"
    num_classes: Optional[int] = None
    classification_head: str = "softmax"

    token_layers: int = 2
    cross_layers: int = 1
    token_cutoff: float = 8.0
    token_max_neighbors: int = 16
    token_max_image_number: int = 1
    n_types: int = 3
    type_embed_dim: int = 16
    token_attention_layers: int = 0
    token_attention_heads: int = 4
    readout_attention_layers: int = 0
    readout_attention_heads: int = 4
    contribution_dim: Optional[int] = None
    motif_linker_communication: str = "bidirectional"
    motif_linker_rounds: int = 1
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        h,
        pos,
        cell,
        type_id,
        token_mask,
        atom_z,
        atom_pos,
        atom_mask,
        atom_token_idx,
        token_type_value=None,
        token_parent_idx=None,
        train=True,
        axis_name=None,
        backbone_train=None,
    ):
        validate_classification_head(self.classification_head)
        readout_train = train
        if backbone_train is not None:
            train = backbone_train
        if not 0 <= self.readout_dropout < 1:
            raise ValueError("readout_dropout must be in [0, 1)")
        motif_cutoff = self.token_cutoff if self.motif_cutoff is None else self.motif_cutoff
        linker_cutoff = self.token_cutoff if self.linker_cutoff is None else self.linker_cutoff
        motif_max_neighbors = (
            self.token_max_neighbors
            if self.motif_max_neighbors is None
            else self.motif_max_neighbors
        )
        linker_max_neighbors = (
            self.token_max_neighbors
            if self.linker_max_neighbors is None
            else self.linker_max_neighbors
        )
        motif_max_image_number = (
            self.token_max_image_number
            if self.motif_max_image_number is None
            else self.motif_max_image_number
        )
        linker_max_image_number = (
            self.token_max_image_number
            if self.linker_max_image_number is None
            else self.linker_max_image_number
        )

        motif_mask = token_mask * (type_id == MOTIF).astype(token_mask.dtype)
        linker_mask = token_mask * (type_id == LINKER).astype(token_mask.dtype)
        node_mask = token_mask * (type_id == NODE).astype(token_mask.dtype)

        atom_h = nn.Embed(
            num_embeddings=self.max_atomic_number + 1,
            features=self.atom_embed_dim,
            name="atom_embedding",
        )(atom_z)
        atom_h = nn.Dense(self.d_model, name="atom_projection")(atom_h)
        atom_h = atom_h * atom_mask[..., None]

        atom_idx, atom_dist, atom_edge_mask, atom_vec = periodic_directed_neighbor_graph_with_vectors(
            atom_pos,
            cell,
            atom_mask,
            atom_mask,
            self.atom_max_neighbors,
            self.atom_cutoff,
            self.atom_max_image_number,
        )
        atom_edge = gaussian_distance_expansion(
            atom_dist,
            self.dmin,
            self.atom_cutoff,
            self.step,
        ) * atom_edge_mask[..., None]

        if self.atom_only:
            for i in range(max(self.atom_layers, 0)):
                if self.use_three_body:
                    atom_h = ThreeBodyDirectedCGCNNLayer(
                        normalization=self.normalization,
                        d_model=self.d_model,
                        angle_basis_size=self.atom_angle_basis_size,
                        angular_hidden_dim=self.atom_angular_hidden_dim,
                        name=f"atom_3body_convs_{i}",
                    )(
                        atom_h,
                        atom_edge,
                        atom_idx,
                        atom_dist,
                        atom_vec,
                        atom_edge_mask,
                        atom_mask,
                        cutoff=self.atom_cutoff,
                        axis_name=axis_name,
                        train=train,
                    )
                else:
                    atom_h = PairwiseDirectedCGCNNLayer(
                        normalization=self.normalization,
                        d_model=self.d_model,
                        name=f"atom_pairwise_convs_{i}",
                    )(
                        atom_h,
                        atom_edge,
                        atom_idx,
                        atom_edge_mask,
                        atom_mask,
                        axis_name=axis_name,
                        train=train,
                    )

            atom_readout_h = GatedContributionPool(
                hidden_dim=self.readout_hidden_dim,
                out_dim=64,
                name="mlp_readout_atom",
            )(atom_h, atom_mask)
            readout_parts = [atom_readout_h]
            if self.use_lattice_descriptor:
                lattice_gram = normalized_lattice_gram_descriptor(cell)
                lattice_h = nn.Dense(
                    self.lattice_gram_hidden_dim,
                    name="lattice_gram_dense1",
                )(lattice_gram)
                lattice_h = nn.gelu(lattice_h)
                lattice_h = nn.Dense(
                    self.lattice_gram_hidden_dim,
                    name="lattice_gram_dense2",
                )(lattice_h)
                readout_parts.append(nn.gelu(lattice_h))

            crystal_h = jnp.concatenate(readout_parts, axis=-1)
            crystal_h = nn.Dense(
                self.readout_hidden_dim,
                name="readout_fusion_hidden",
            )(crystal_h)
            crystal_h = nn.gelu(crystal_h)
            crystal_h = nn.Dense(
                self.d_model,
                name="readout_fusion_out",
            )(crystal_h)
            crystal_h = nn.gelu(crystal_h)

            x = nn.Dense(self.readout_hidden_dim, name="conv_to_fc")(crystal_h)
            x = nn.gelu(x)
            for i in range(max(self.n_h - 1, 0)):
                x = nn.Dense(self.readout_hidden_dim, name=f"fcs_{i}")(x)
                x = nn.gelu(x)

            x = nn.Dropout(self.readout_dropout, name="readout_dropout")(
                x, deterministic=not readout_train,
            )
            if self.task_type == "classification":
                if self.num_classes is None:
                    raise ValueError("num_classes must be provided for classification.")
                return nn.Dense(int(self.num_classes), name="fc_out")(x)
            return nn.Dense(1, name="fc_out")(x).squeeze(-1)

        if token_type_value is not None and self.use_token_type_value_embedding:
            values = jnp.asarray(token_type_value, dtype=jnp.int32)

            motif_h = nn.Embed(
                self.max_motif_type_id + 1,
                self.token_value_embed_dim,
                name="motif_type_embedding",
            )(jnp.clip(values, 0, self.max_motif_type_id))

            linker_h = nn.Embed(
                self.max_linker_type_id + 1,
                self.token_value_embed_dim,
                name="linker_type_embedding",
            )(jnp.clip(values, 0, self.max_linker_type_id))

            node_h = nn.Embed(
                self.max_node_type_id + 1,
                self.token_value_embed_dim,
                name="node_type_embedding",
            )(jnp.clip(values, 0, self.max_node_type_id))

            motif_h = nn.Dense(self.d_model, name="motif_embedding_projection")(motif_h)
            linker_h = nn.Dense(self.d_model, name="linker_embedding_projection")(linker_h)
            node_h = nn.Dense(self.d_model, name="node_embedding_projection")(node_h)
        else:
            motif_h = nn.Dense(self.d_model, name="motif_latent_projection")(h)
            linker_h = nn.Dense(self.d_model, name="linker_latent_projection")(h)
            node_h = nn.Dense(self.d_model, name="node_latent_projection")(h)

        token_h = jnp.where(
            (type_id == MOTIF)[..., None],
            motif_h,
            jnp.where((type_id == LINKER)[..., None], linker_h, node_h),
        )
        token_h = token_h * token_mask[..., None]

        token_h = TokenKindFusion(
            d_model=self.d_model,
            hidden_dim=self.d_model,
            normalization=self.normalization,
            name="token_kind_fusion",
        )(token_h, type_id, token_mask)
        token_h = layer_norm_or_identity(token_h, normalization=self.normalization, name="initial_token_norm")
        token_h = token_h * token_mask[..., None]

        for i in range(max(self.atom_layers, 0)):
            if self.use_three_body:
                atom_h = ThreeBodyDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    angle_basis_size=self.atom_angle_basis_size,
                    angular_hidden_dim=self.atom_angular_hidden_dim,
                    name=f"atom_3body_convs_{i}",
                )(
                    atom_h,
                    atom_edge,
                    atom_idx,
                    atom_dist,
                    atom_vec,
                    atom_edge_mask,
                    atom_mask,
                    cutoff=self.atom_cutoff,
                    axis_name=axis_name,
                    train=train,
                )
            else:
                atom_h = PairwiseDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    name=f"atom_pairwise_convs_{i}",
                )(
                    atom_h,
                    atom_edge,
                    atom_idx,
                    atom_edge_mask,
                    atom_mask,
                    axis_name=axis_name,
                    train=train,
                )

            atom_h, token_h = AtomMotifNodeCrossLevelBlock(
                normalization=self.normalization,
                d_model=self.d_model,
                name=f"atom_motif_node_cross_{i}",
            )(
                atom_h,
                token_h,
                atom_token_idx,
                atom_mask,
                token_mask,
                type_id,
                axis_name=axis_name,
                train=train,
            )

        motif_node_mask = jnp.clip(motif_mask + node_mask, 0.0, 1.0)
        motif_idx, motif_dist, motif_edge_mask, motif_vec = periodic_directed_neighbor_graph_with_vectors(
            pos,
            cell,
            motif_node_mask,
            motif_node_mask,
            motif_max_neighbors,
            motif_cutoff,
            motif_max_image_number,
        )
        motif_edge = gaussian_distance_expansion(
            motif_dist,
            self.dmin,
            motif_cutoff,
            self.step,
        ) * motif_edge_mask[..., None]

        for i in range(max(self.motif_layers, 0)):
            if self.use_three_body:
                token_h = ThreeBodyDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    angle_basis_size=self.motif_angle_basis_size,
                    angular_hidden_dim=self.motif_angular_hidden_dim,
                    name=f"motif_node_3body_convs_{i}",
                )(
                    token_h,
                    motif_edge,
                    motif_idx,
                    motif_dist,
                    motif_vec,
                    motif_edge_mask,
                    motif_node_mask,
                    cutoff=motif_cutoff,
                    axis_name=axis_name,
                    train=train,
                )
            else:
                token_h = PairwiseDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    name=f"motif_node_pairwise_convs_{i}",
                )(
                    token_h,
                    motif_edge,
                    motif_idx,
                    motif_edge_mask,
                    motif_node_mask,
                    axis_name=axis_name,
                    train=train,
                )

            token_h = MotifLinkerCrossLevelBlock(
                normalization=self.normalization,
                d_model=self.d_model,
                name=f"motif_linker_cross_level_{i}",
            )(token_h, token_parent_idx, type_id, token_mask, axis_name=axis_name, train=train)

        if token_parent_idx is None:
            raise ValueError(
                "token_parent_idx is required: every motif must map to its unique parent linker."
            )

        linker_node_mask = jnp.clip(linker_mask + node_mask, 0.0, 1.0)
        linker_idx, linker_dist, linker_edge_mask, linker_vec = periodic_directed_neighbor_graph_with_vectors(
            pos,
            cell,
            linker_node_mask,
            linker_node_mask,
            linker_max_neighbors,
            linker_cutoff,
            linker_max_image_number,
        )
        linker_edge = gaussian_distance_expansion(
            linker_dist,
            self.dmin,
            linker_cutoff,
            self.step,
        ) * linker_edge_mask[..., None]

        for i in range(max(self.linker_layers, 0)):
            if self.use_three_body:
                token_h = ThreeBodyDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    angle_basis_size=self.linker_angle_basis_size,
                    angular_hidden_dim=self.linker_angular_hidden_dim,
                    name=f"linker_node_3body_convs_{i}",
                )(
                    token_h,
                    linker_edge,
                    linker_idx,
                    linker_dist,
                    linker_vec,
                    linker_edge_mask,
                    linker_node_mask,
                    cutoff=linker_cutoff,
                    axis_name=axis_name,
                    train=train,
                )
            else:
                token_h = PairwiseDirectedCGCNNLayer(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    name=f"linker_node_pairwise_convs_{i}",
                )(
                    token_h,
                    linker_edge,
                    linker_idx,
                    linker_edge_mask,
                    linker_node_mask,
                    axis_name=axis_name,
                    train=train,
                )

        token_h = LinkerToMotifPool(
            normalization=self.normalization,
            d_model=self.d_model,
            name="linker_to_motif_pool",
        )(token_h, token_parent_idx, type_id, token_mask, axis_name=axis_name, train=train)

        node_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="mlp_readout_node",
        )(
            token_h,
            node_mask,
        )

        linker_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="mlp_readout_linker",
        )(
            token_h,
            linker_mask,
        )

        motif_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="motif_readout",
        )(token_h, motif_mask)

        readout_parts = [linker_readout_h, node_readout_h, motif_readout_h]
        if self.use_lattice_descriptor:
            lattice_gram = normalized_lattice_gram_descriptor(cell)
            lattice_h = nn.Dense(
                self.lattice_gram_hidden_dim,
                name="lattice_gram_dense1",
            )(lattice_gram)
            lattice_h = nn.gelu(lattice_h)
            lattice_h = nn.Dense(
                self.lattice_gram_hidden_dim,
                name="lattice_gram_dense2",
            )(lattice_h)
            readout_parts.append(nn.gelu(lattice_h))

        crystal_h = jnp.concatenate(readout_parts, axis=-1)
        crystal_h = nn.Dense(
            self.readout_hidden_dim,
            name="readout_fusion_hidden",
        )(crystal_h)
        crystal_h = nn.gelu(crystal_h)
        crystal_h = nn.Dense(
            self.d_model,
            name="readout_fusion_out",
        )(crystal_h)
        crystal_h = nn.gelu(crystal_h)

        x = nn.Dense(self.readout_hidden_dim, name="conv_to_fc")(crystal_h)
        x = nn.gelu(x)

        for i in range(max(self.n_h - 1, 0)):
            x = nn.Dense(self.readout_hidden_dim, name=f"fcs_{i}")(x)
            x = nn.gelu(x)

        x = nn.Dropout(self.readout_dropout, name="readout_dropout")(
            x, deterministic=not readout_train,
        )
        if self.task_type == "classification":
            if self.num_classes is None:
                raise ValueError("num_classes must be provided for classification.")
            return nn.Dense(int(self.num_classes), name="fc_out")(x)

        return nn.Dense(1, name="fc_out")(x).squeeze(-1)
