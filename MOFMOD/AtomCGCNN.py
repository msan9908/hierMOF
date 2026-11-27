# MOFMOD/AtomCGCNN.py

import math
import jax
import jax.numpy as jnp
from flax import linen as nn

from MOFMOD.normalization import MaskedFeatureNorm


class RunningBatchNorm(nn.Module):
    """Masked BatchNorm with training-only running moments for the paper baseline."""

    momentum: float = 0.9
    epsilon: float = 1e-5

    @nn.compact
    def __call__(self, x, mask, *, train):
        width = x.shape[-1]
        running_mean = self.variable("batch_stats", "mean", jnp.zeros, (width,))
        running_var = self.variable("batch_stats", "var", jnp.ones, (width,))
        values = jnp.where(mask[..., None] > 0, x, 0)
        if train:
            axes = tuple(range(x.ndim - 1))
            count = jnp.maximum(jnp.sum(mask), 1)
            mean = jnp.sum(values, axis=axes) / count
            centered = jnp.where(mask[..., None] > 0, values - mean, 0)
            var = jnp.sum(centered ** 2, axis=axes) / count
            if not self.is_initializing():
                running_mean.value = self.momentum * running_mean.value + (1 - self.momentum) * mean
                unbiased = var * count / jnp.maximum(count - 1, 1)
                running_var.value = self.momentum * running_var.value + (1 - self.momentum) * unbiased
        else:
            mean, var = running_mean.value, running_var.value
        scale = self.param("scale", nn.initializers.ones, (width,))
        bias = self.param("bias", nn.initializers.zeros, (width,))
        result = (values - mean) * jax.lax.rsqrt(var + self.epsilon) * scale + bias
        return jnp.where(mask[..., None] > 0, result, 0)


def _conv_norm(x, mask, *, normalization, name, train, corrected_batchnorm=False, axis_name=None):
    if corrected_batchnorm:
        return MaskedFeatureNorm(normalization=normalization, name=name)(
            x, mask, train=train, axis_name=axis_name)
    if normalization == "batch":
        return RunningBatchNorm(name=name)(x, mask, train=train)
    return MaskedFeatureNorm(normalization=normalization, name=name)(x, mask)


def make_gaussian_centers(dmin=0.0, radius=8.0, step=0.2, dtype=jnp.float32):
    n = int(math.floor((radius - dmin) / step)) + 1
    return jnp.asarray(dmin + step * jnp.arange(n), dtype=dtype)


def gaussian_distance_expansion(dist, dmin=0.0, radius=8.0, step=0.2):
    centers = make_gaussian_centers(dmin=dmin, radius=radius, step=step, dtype=dist.dtype)
    return jnp.exp(-((dist[..., None] - centers) ** 2) / (step ** 2 + 1e-8))


def build_shift_vectors(max_image_number, dtype=jnp.float32):
    m = int(max_image_number)
    shifts = [
        [i, j, k]
        for i in range(-m, m + 1)
        for j in range(-m, m + 1)
        for k in range(-m, m + 1)
    ]
    return jnp.asarray(shifts, dtype=dtype)


def periodic_neighbor_graph(
    pos,
    cell,
    atom_mask,
    max_neighbors=12,
    radius=8.0,
    max_image_number=1,
):
    """Build a periodic CGCNN-style neighbor list by explicit image enumeration."""
    batch_size, n_atoms, _ = pos.shape
    dtype = pos.dtype

    shifts = build_shift_vectors(max_image_number, dtype=dtype)
    n_shifts = shifts.shape[0]
    shift_cart = jnp.einsum("sr,brk->bsk", shifts, cell)

    rel = (
        pos[:, None, :, None, :]
        + shift_cart[:, None, None, :, :]
        - pos[:, :, None, None, :]
    )
    dist = jnp.linalg.norm(rel, axis=-1)

    valid_atoms = (
        (atom_mask[:, :, None, None] > 0)
        & (atom_mask[:, None, :, None] > 0)
    )

    zero_shift = jnp.all(shifts == 0, axis=-1)
    same_atom = jnp.eye(n_atoms, dtype=bool)[None, :, :, None]
    self_zero = same_atom & zero_shift[None, None, None, :]

    valid = valid_atoms & (~self_zero) & (dist <= radius)
    large = jnp.asarray(1e6, dtype=dtype)
    dist_for_sort = jnp.where(valid, dist, large)

    dist_flat = dist_for_sort.reshape(batch_size, n_atoms, n_atoms * n_shifts)
    order = jnp.argsort(dist_flat, axis=-1)[:, :, :max_neighbors]

    nbr_dist = jnp.take_along_axis(
        dist.reshape(batch_size, n_atoms, n_atoms * n_shifts),
        order,
        axis=-1,
    )
    nbr_valid_dist = jnp.take_along_axis(dist_flat, order, axis=-1)
    nbr_mask = (nbr_valid_dist < large * 0.5).astype(dtype)
    nbr_atom_idx = order // n_shifts

    return nbr_atom_idx.astype(jnp.int32), nbr_dist, nbr_mask




class ConvLayer(nn.Module):
    atom_fea_len: int
    normalization: str = "layer"
    corrected_batchnorm: bool = False

    @nn.compact
    def __call__(self, atom_in_fea, nbr_fea, nbr_fea_idx, nbr_mask, atom_mask, train=True, axis_name=None):
        batch_size, n_atoms, feature_dim = atom_in_fea.shape
        max_neighbors = nbr_fea_idx.shape[-1]

        all_atom_nbr_fea = jnp.broadcast_to(
            atom_in_fea[:, None, :, :],
            (batch_size, n_atoms, n_atoms, feature_dim),
        )
        atom_nbr_fea = jnp.take_along_axis(
            all_atom_nbr_fea,
            nbr_fea_idx[..., None],
            axis=2,
        )
        atom_i_fea = jnp.broadcast_to(
            atom_in_fea[:, :, None, :],
            (batch_size, n_atoms, max_neighbors, feature_dim),
        )

        total_nbr_fea = jnp.concatenate(
            [atom_i_fea, atom_nbr_fea, nbr_fea],
            axis=-1,
        )
        total_gated_fea = nn.Dense(
            2 * self.atom_fea_len,
            name="fc_full",
        )(total_nbr_fea)
        total_gated_fea = _conv_norm(
            total_gated_fea, nbr_mask, normalization=self.normalization,
            name="bn1_like", train=train,
            corrected_batchnorm=self.corrected_batchnorm, axis_name=axis_name,
        )

        nbr_filter, nbr_core = jnp.split(total_gated_fea, 2, axis=-1)
        nbr_filter = nn.sigmoid(nbr_filter)
        nbr_core = nn.softplus(nbr_core)

        nbr_msg = nbr_filter * nbr_core * nbr_mask[..., None]
        nbr_sum = jnp.sum(nbr_msg, axis=2)
        nbr_sum = _conv_norm(
            nbr_sum, atom_mask, normalization=self.normalization, name="bn2_like", train=train,
            corrected_batchnorm=self.corrected_batchnorm, axis_name=axis_name,
        )

        out = nn.softplus(atom_in_fea + nbr_sum)
        return out * atom_mask[..., None]


class MOF_AtomCGCNN_Model(nn.Module):
    d_model: int = 64
    n_layers: int = 3
    cutoff: float = 8.0
    max_neighbors: int = 12
    dmin: float = 0.0
    step: float = 0.2
    max_image_number: int = 1
    atom_embed_dim: int = 64
    readout_hidden_dim: int = 128
    n_h: int = 1
    max_atomic_number: int = 118
    task_type: str = "regression"
    num_classes: int | None = None
    normalization: str = "layer"
    corrected_batchnorm: bool = False

    @nn.compact
    def __call__(self, atom_z, pos, cell, atom_mask, train=True, *, atom_features=None, neighbor_graph=None):
        if atom_features is None:
            atom_fea = nn.Embed(
                num_embeddings=self.max_atomic_number + 1,
                features=self.atom_embed_dim,
                name="atom_embedding",
            )(atom_z)
        else:
            # Fixed elemental descriptors used by the reference QMOF CGCNN.
            atom_fea = atom_features
        atom_fea = nn.Dense(self.d_model, name="embedding")(atom_fea)
        atom_fea = atom_fea * atom_mask[..., None]

        if neighbor_graph is None:
            nbr_fea_idx, nbr_dist, nbr_mask = periodic_neighbor_graph(
                pos=pos, cell=cell, atom_mask=atom_mask,
                max_neighbors=self.max_neighbors, radius=self.cutoff,
                max_image_number=self.max_image_number,
            )
        else:
            nbr_fea_idx, nbr_dist, nbr_mask = neighbor_graph

        nbr_fea = gaussian_distance_expansion(
            nbr_dist,
            dmin=self.dmin,
            radius=self.cutoff,
            step=self.step,
        )
        nbr_fea = nbr_fea * nbr_mask[..., None]

        for i in range(self.n_layers):
            atom_fea = ConvLayer(
                normalization=self.normalization,
                corrected_batchnorm=self.corrected_batchnorm,
                atom_fea_len=self.d_model,
                name=f"convs_{i}",
            )(
                atom_fea,
                nbr_fea,
                nbr_fea_idx,
                nbr_mask,
                atom_mask,
                train=train,
            )

        denom = jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1.0)
        crystal_fea = jnp.sum(atom_fea * atom_mask[..., None], axis=1) / denom

        crystal_fea = nn.Dense(
            self.readout_hidden_dim,
            name="conv_to_fc",
        )(nn.softplus(crystal_fea))
        crystal_fea = nn.softplus(crystal_fea)

        for i in range(max(self.n_h - 1, 0)):
            crystal_fea = nn.Dense(
                self.readout_hidden_dim,
                name=f"fcs_{i}",
            )(crystal_fea)
            crystal_fea = nn.softplus(crystal_fea)

        if self.task_type == "classification":
            if self.num_classes is None or int(self.num_classes) < 2:
                raise ValueError("num_classes must be at least 2 for classification")
            return nn.Dense(int(self.num_classes), name="fc_out")(crystal_fea)

        return nn.Dense(1, name="fc_out")(crystal_fea).squeeze(-1)
