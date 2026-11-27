# MOFMOD/GraphCGCNN.py
import math
import jax.numpy as jnp
from flax import linen as nn

from MOFMOD.normalization import MaskedFeatureNorm


def gaussian_distance_expansion(dist, dmin=0.0, radius=8.0, step=0.2):
    n = int(math.floor((radius - dmin) / step)) + 1
    centers = jnp.asarray(dmin + step * jnp.arange(n), dtype=dist.dtype)
    return jnp.exp(-((dist[..., None] - centers) ** 2) / (step ** 2 + 1e-8))


def build_shift_vectors(max_image_number, dtype=jnp.float32):
    m = int(max_image_number)
    return jnp.asarray(
        [[i, j, k]
         for i in range(-m, m + 1)
         for j in range(-m, m + 1)
         for k in range(-m, m + 1)],
        dtype=dtype,
    )


def periodic_neighbor_graph(pos, cell, token_mask, max_neighbors=12, radius=8.0, max_image_number=1):
    """
    Periodic-image CGCNN neighbor list for token COMs.

    Returns:
        nbr_idx:  (B, T, M)
        nbr_dist: (B, T, M)
        nbr_mask: (B, T, M)
    """
    B, T, _ = pos.shape
    dtype = pos.dtype

    shifts = build_shift_vectors(max_image_number, dtype=dtype)
    S = shifts.shape[0]

    shift_cart = jnp.einsum("sr,brk->bsk", shifts, cell)

    rel = (
        pos[:, None, :, None, :]
        + shift_cart[:, None, None, :, :]
        - pos[:, :, None, None, :]
    )
    dist = jnp.linalg.norm(rel, axis=-1)

    valid_tokens = (token_mask[:, :, None, None] > 0) & (token_mask[:, None, :, None] > 0)

    zero_shift = jnp.all(shifts == 0, axis=-1)
    same_token = jnp.eye(T, dtype=bool)[None, :, :, None]
    valid = valid_tokens & (~(same_token & zero_shift[None, None, None, :])) & (dist <= radius)

    large = jnp.asarray(1e6, dtype=dtype)
    dist_for_sort = jnp.where(valid, dist, large)

    dist_flat = dist_for_sort.reshape(B, T, T * S)
    order = jnp.argsort(dist_flat, axis=-1)[:, :, :max_neighbors]

    nbr_dist = jnp.take_along_axis(dist.reshape(B, T, T * S), order, axis=-1)
    nbr_valid_dist = jnp.take_along_axis(dist_flat, order, axis=-1)
    nbr_mask = (nbr_valid_dist < large * 0.5).astype(dtype)
    nbr_idx = (order // S).astype(jnp.int32)

    return nbr_idx, nbr_dist, nbr_mask


class ConvLayer(nn.Module):
    atom_fea_len: int
    normalization: str = "layer"

    @nn.compact
    def __call__(self, atom_in_fea, nbr_fea, nbr_fea_idx, nbr_mask, token_mask, train=True, axis_name=None):
        B, T, D = atom_in_fea.shape
        M = nbr_fea_idx.shape[-1]

        all_atom_nbr_fea = jnp.broadcast_to(atom_in_fea[:, None, :, :], (B, T, T, D))

        atom_nbr_fea = jnp.take_along_axis(
            all_atom_nbr_fea,
            nbr_fea_idx[..., None],
            axis=2,
        )

        atom_i_fea = jnp.broadcast_to(atom_in_fea[:, :, None, :], (B, T, M, D))

        total_nbr_fea = jnp.concatenate([atom_i_fea, atom_nbr_fea, nbr_fea], axis=-1)

        total_gated_fea = nn.Dense(2 * self.atom_fea_len, name="fc_full")(total_nbr_fea)
        total_gated_fea = MaskedFeatureNorm(normalization=self.normalization, name="bn1_like")(total_gated_fea, nbr_mask, train=train, axis_name=axis_name)

        nbr_filter, nbr_core = jnp.split(total_gated_fea, 2, axis=-1)
        nbr_filter = nn.sigmoid(nbr_filter)
        nbr_core = nn.softplus(nbr_core)

        nbr_msg = nbr_filter * nbr_core
        nbr_msg = nbr_msg * nbr_mask[..., None]

        nbr_sumed = jnp.sum(nbr_msg, axis=2)
        nbr_sumed = MaskedFeatureNorm(normalization=self.normalization, name="bn2_like")(nbr_sumed, token_mask, train=train, axis_name=axis_name)



        out = nn.softplus(atom_in_fea + nbr_sumed)
        return out * token_mask[..., None]


class MOF_CGCNN_Model(nn.Module):
    atom_fea_len: int = 64
    n_conv: int = 3
    h_fea_len: int = 128
    n_h: int = 1

    radius: float = 8.0
    max_neighbors: int = 12
    dmin: float = 0.0
    step: float = 0.2
    max_image_number: int = 1

    d_model: int = 64
    n_layers: int = 3
    n_types: int = 3
    cutoff: float = 8.0
    readout_hidden_dim: int = 128

    use_type_embedding: bool = True
    type_embed_dim: int = 16
    normalization: str = "layer"

    @nn.compact
    def __call__(self, h, pos, cell, type_id, token_mask, train=True, axis_name=None):
        atom_fea_len = self.d_model if self.d_model is not None else self.atom_fea_len
        n_conv = self.n_layers if self.n_layers is not None else self.n_conv
        radius = self.cutoff if self.cutoff is not None else self.radius
        h_fea_len = self.readout_hidden_dim if self.readout_hidden_dim is not None else self.h_fea_len

        if self.use_type_embedding:
            type_emb = nn.Embed(
                num_embeddings=self.n_types,
                features=self.type_embed_dim,
                name="type_embedding",
            )(type_id)
            atom_fea = jnp.concatenate([h, type_emb], axis=-1)
        else:
            atom_fea = h

        atom_fea = nn.Dense(atom_fea_len, name="embedding")(atom_fea)
        atom_fea = atom_fea * token_mask[..., None]

        nbr_fea_idx, nbr_dist, nbr_mask = periodic_neighbor_graph(
            pos=pos,
            cell=cell,
            token_mask=token_mask,
            max_neighbors=self.max_neighbors,
            radius=radius,
            max_image_number=self.max_image_number,
        )

        nbr_fea = gaussian_distance_expansion(
            nbr_dist,
            dmin=self.dmin,
            radius=radius,
            step=self.step,
        )
        nbr_fea = nbr_fea * nbr_mask[..., None]

        for i in range(n_conv):
            atom_fea = ConvLayer(
                normalization=self.normalization,
                atom_fea_len=atom_fea_len,
                name=f"convs_{i}",
            )(
                atom_fea,
                nbr_fea,
                nbr_fea_idx,
                nbr_mask,
                token_mask,
                train=train,
                axis_name=axis_name,
            )

        denom = jnp.maximum(jnp.sum(token_mask, axis=1, keepdims=True), 1.0)
        crys_fea = jnp.sum(atom_fea * token_mask[..., None], axis=1) / denom

        crys_fea = nn.Dense(h_fea_len, name="conv_to_fc")(nn.softplus(crys_fea))
        crys_fea = nn.softplus(crys_fea)

        for i in range(max(self.n_h - 1, 0)):
            crys_fea = nn.Dense(h_fea_len, name=f"fcs_{i}")(crys_fea)
            crys_fea = nn.softplus(crys_fea)

        return nn.Dense(1, name="fc_out")(crys_fea).squeeze(-1)
