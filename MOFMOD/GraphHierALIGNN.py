"""Hierarchical MOFMOD with ALIGNN-style graph and line-graph updates.

This is a native JAX/Flax adaptation for the existing MOFMOD training and data
pipeline.  It preserves the atom -> motif -> linker hierarchy and pretrained
token inputs while replacing the per-level CGCNN updates with alternating
edge-gated graph and bond-angle line-graph convolutions.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp
from flax import linen as nn

from MOFMOD.normalization import MaskedFeatureNorm, layer_norm_or_identity
from MOFMOD.classification import validate_classification_head

from MOFMOD.GraphHierCGCNNFull3Body import (
    LINKER,
    MOTIF,
    NODE,
    AtomMotifNodeCrossLevelBlock,
    GatedContributionPool,
    LinkerToMotifPool,
    MotifLinkerCrossLevelBlock,
    TokenKindFusion,
    normalized_lattice_gram_descriptor,
    periodic_directed_neighbor_graph_with_vectors,
)


def rbf_expansion(values, vmin: float, vmax: float, bins: int):
    """SchNet-style Gaussian expansion used by the reference ALIGNN model."""
    if bins < 2:
        raise ValueError("ALIGNN RBF expansion requires at least two bins")
    centers = jnp.linspace(vmin, vmax, int(bins), dtype=values.dtype)
    spacing = (vmax - vmin) / float(bins - 1)
    gamma = 1.0 / max(spacing, 1e-8)
    return jnp.exp(-gamma * (values[..., None] - centers) ** 2)


def line_graph_geometry(nbr_dist, nbr_vec, nbr_mask):
    """Build dense angle features for pairs of bonds sharing one center."""
    unit = nbr_vec / jnp.maximum(nbr_dist[..., None], 1e-8)
    cos_theta = jnp.einsum("bnid,bnjd->bnij", unit, unit)
    cos_theta = jnp.clip(cos_theta, -1.0, 1.0)

    n_neighbors = nbr_mask.shape[-1]
    off_diagonal = 1.0 - jnp.eye(n_neighbors, dtype=nbr_mask.dtype)
    triplet_mask = (
        nbr_mask[..., :, None]
        * nbr_mask[..., None, :]
        * off_diagonal[None, None, :, :]
    )
    return cos_theta, triplet_mask


def capped_line_graph_geometry(
    nbr_dist,
    nbr_vec,
    nbr_mask,
    max_line_neighbors: int,
):
    """Select a bounded number of valid angle neighbors for each bond."""
    cos_theta, full_triplet_mask = line_graph_geometry(
        nbr_dist,
        nbr_vec,
        nbr_mask,
    )
    n_bonds = int(nbr_mask.shape[-1])
    if max_line_neighbors < 1:
        raise ValueError("alignn_line_graph_neighbors must be positive")
    line_width = min(int(max_line_neighbors), max(n_bonds - 1, 1))

    # Crystal-graph neighbors are already sorted by distance. Selecting the
    # lowest valid slot indices therefore keeps the closest bond partners.
    candidate_index = jnp.arange(n_bonds, dtype=jnp.int32)
    candidate_index = jnp.broadcast_to(
        candidate_index,
        full_triplet_mask.shape,
    )
    invalid_index = jnp.asarray(n_bonds + 1, dtype=jnp.int32)
    sortable = jnp.where(
        full_triplet_mask > 0,
        candidate_index,
        invalid_index,
    )
    line_nbr_idx = jnp.argsort(sortable, axis=-1)[..., :line_width]
    selected_cosines = jnp.take_along_axis(
        cos_theta,
        line_nbr_idx,
        axis=-1,
    )
    selected_mask = jnp.take_along_axis(
        full_triplet_mask,
        line_nbr_idx,
        axis=-1,
    )
    return selected_cosines, selected_mask, line_nbr_idx


class ALIGNNFeatureEmbedding(nn.Module):
    hidden_dim: int
    embedding_dim: int
    name_prefix: str
    normalization: str = "layer"

    @nn.compact
    def __call__(self, features, mask, train=True, axis_name=None):
        x = nn.Dense(self.embedding_dim, name=f"{self.name_prefix}_dense1")(
            features
        )
        x = MaskedFeatureNorm(normalization=self.normalization, name=f"{self.name_prefix}_norm1")(x, mask, train=train, axis_name=axis_name)
        x = nn.silu(x)
        x = nn.Dense(self.hidden_dim, name=f"{self.name_prefix}_dense2")(x)
        x = MaskedFeatureNorm(normalization=self.normalization, name=f"{self.name_prefix}_norm2")(x, mask, train=train, axis_name=axis_name)
        return nn.silu(x) * mask[..., None]


class DenseEdgeGatedGraphConv(nn.Module):
    """ALIGNN edge-gated convolution on a fixed-width neighbor graph."""

    hidden_dim: int
    normalization: str = "layer"

    @nn.compact
    def __call__(self, node_h, edge_h, nbr_idx, edge_mask, node_mask, train=True, axis_name=None):
        batch_size, n_nodes, hidden_dim = node_h.shape
        n_neighbors = nbr_idx.shape[-1]

        all_nodes = jnp.broadcast_to(
            node_h[:, None, :, :],
            (batch_size, n_nodes, n_nodes, hidden_dim),
        )
        sender_h = jnp.take_along_axis(
            all_nodes,
            nbr_idx[..., None],
            axis=2,
        )
        receiver_h = jnp.broadcast_to(
            node_h[:, :, None, :],
            (batch_size, n_nodes, n_neighbors, hidden_dim),
        )

        gate_logits = (
            nn.Dense(self.hidden_dim, name="receiver_gate")(receiver_h)
            + nn.Dense(self.hidden_dim, name="sender_gate")(sender_h)
            + nn.Dense(self.hidden_dim, name="edge_gate")(edge_h)
        )
        gate = nn.sigmoid(gate_logits) * edge_mask[..., None]
        sender_value = nn.Dense(self.hidden_dim, name="sender_update")(sender_h)
        aggregate = jnp.sum(gate * sender_value, axis=2)
        aggregate = aggregate / jnp.maximum(jnp.sum(gate, axis=2), 1e-6)

        node_delta = (
            nn.Dense(self.hidden_dim, name="receiver_update")(node_h)
            + aggregate
        )
        node_delta = MaskedFeatureNorm(normalization=self.normalization, name="node_norm")(node_delta, node_mask, train=train, axis_name=axis_name)
        node_delta = nn.silu(node_delta) * node_mask[..., None]

        edge_delta = MaskedFeatureNorm(normalization=self.normalization, name="edge_norm")(
            gate_logits, edge_mask, train=train, axis_name=axis_name
        )
        edge_delta = nn.silu(edge_delta) * edge_mask[..., None]

        node_h = jnp.where(
            node_mask[..., None] > 0,
            node_h + node_delta,
            node_h,
        )
        edge_h = (edge_h + edge_delta) * edge_mask[..., None]
        return node_h, edge_h


class DenseLineGraphConv(nn.Module):
    """Edge-gated convolution where bonds are nodes and angles are edges."""

    hidden_dim: int
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self, bond_h, angle_h, line_nbr_idx, bond_mask, triplet_mask, train=True, axis_name=None
    ):
        n_bonds = bond_h.shape[-2]
        n_line_neighbors = line_nbr_idx.shape[-1]
        receiver_h = jnp.broadcast_to(
            bond_h[..., :, None, :],
            (*bond_h.shape[:-2], n_bonds, n_line_neighbors, bond_h.shape[-1]),
        )
        all_sender_h = jnp.broadcast_to(
            bond_h[..., None, :, :],
            (*bond_h.shape[:-2], n_bonds, n_bonds, bond_h.shape[-1]),
        )
        sender_h = jnp.take_along_axis(
            all_sender_h,
            line_nbr_idx[..., None],
            axis=-2,
        )

        gate_logits = (
            nn.Dense(self.hidden_dim, name="receiver_gate")(receiver_h)
            + nn.Dense(self.hidden_dim, name="sender_gate")(sender_h)
            + nn.Dense(self.hidden_dim, name="angle_gate")(angle_h)
        )
        gate = nn.sigmoid(gate_logits) * triplet_mask[..., None]
        sender_value = nn.Dense(self.hidden_dim, name="sender_update")(sender_h)
        aggregate = jnp.sum(gate * sender_value, axis=-2)
        aggregate = aggregate / jnp.maximum(jnp.sum(gate, axis=-2), 1e-6)

        bond_delta = (
            nn.Dense(self.hidden_dim, name="receiver_update")(bond_h)
            + aggregate
        )
        bond_delta = MaskedFeatureNorm(normalization=self.normalization, name="bond_norm")(bond_delta, bond_mask, train=train, axis_name=axis_name)
        bond_delta = nn.silu(bond_delta) * bond_mask[..., None]

        angle_delta = MaskedFeatureNorm(normalization=self.normalization, name="angle_norm")(
            gate_logits, triplet_mask, train=train, axis_name=axis_name
        )
        angle_delta = nn.silu(angle_delta) * triplet_mask[..., None]

        bond_h = (bond_h + bond_delta) * bond_mask[..., None]
        angle_h = (angle_h + angle_delta) * triplet_mask[..., None]
        return bond_h, angle_h


class DenseALIGNNLayer(nn.Module):
    """One crystal-graph update followed by its bond-angle line graph."""

    hidden_dim: int
    normalization: str = "layer"

    @nn.compact
    def __call__(
        self,
        node_h,
        bond_h,
        angle_h,
        nbr_idx,
        line_nbr_idx,
        bond_mask,
        triplet_mask,
        node_mask,
        train=True,
        axis_name=None,
    ):
        node_h, bond_h = DenseEdgeGatedGraphConv(
            normalization=self.normalization,
            hidden_dim=self.hidden_dim,
            name="graph_update",
        )(node_h, bond_h, nbr_idx, bond_mask, node_mask, train=train, axis_name=axis_name)
        bond_h, angle_h = DenseLineGraphConv(
            normalization=self.normalization,
            hidden_dim=self.hidden_dim,
            name="line_graph_update",
        )(bond_h, angle_h, line_nbr_idx, bond_mask, triplet_mask, train=train, axis_name=axis_name)
        return node_h, bond_h, angle_h


class MOF_HierALIGNN_Model(nn.Module):
    """MOFMOD hierarchy with ALIGNN graph/line-graph convolutions."""

    d_model: int = 64

    atom_layers: int = 2
    motif_layers: int = 2
    linker_layers: int = 2
    atom_gcn_layers: int = 1
    motif_gcn_layers: int = 1
    linker_gcn_layers: int = 1

    atom_cutoff: float = 6.0
    motif_cutoff: Optional[float] = None
    linker_cutoff: Optional[float] = None

    atom_max_neighbors: int = 24
    motif_max_neighbors: Optional[int] = None
    linker_max_neighbors: Optional[int] = None

    atom_max_image_number: int = 1
    motif_max_image_number: Optional[int] = None
    linker_max_image_number: Optional[int] = None

    atom_embed_dim: int = 64
    max_atomic_number: int = 118
    alignn_edge_bins: int = 80
    alignn_triplet_bins: int = 40
    alignn_embedding_dim: int = 64
    alignn_line_graph_neighbors: int = 8

    use_token_type_value_embedding: bool = True
    token_value_embed_dim: int = 32
    max_motif_type_id: int = 400
    max_linker_type_id: int = 30000
    max_node_type_id: int = 10000

    readout_hidden_dim: int = 128
    n_h: int = 1
    readout_dropout: float = 0.0
    lattice_gram_hidden_dim: int = 64

    task_type: str = "regression"
    num_classes: Optional[int] = None
    classification_head: str = "softmax"

    token_cutoff: float = 8.0
    token_max_neighbors: int = 16
    token_max_image_number: int = 1
    normalization: str = "layer"

    def _initialize_alignn_level(
        self,
        positions,
        cell,
        node_mask,
        cutoff,
        max_neighbors,
        max_image_number,
        level_name,
        train=True,
        axis_name=None,
    ):
        nbr_idx, nbr_dist, bond_mask, nbr_vec = (
            periodic_directed_neighbor_graph_with_vectors(
                positions,
                cell,
                node_mask,
                node_mask,
                max_neighbors,
                cutoff,
                max_image_number,
            )
        )

        bond_rbf = rbf_expansion(
            nbr_dist,
            0.0,
            cutoff,
            self.alignn_edge_bins,
        )
        bond_h = ALIGNNFeatureEmbedding(
            normalization=self.normalization,
            hidden_dim=self.d_model,
            embedding_dim=self.alignn_embedding_dim,
            name_prefix="bond",
            name=f"{level_name}_bond_embedding",
        )(bond_rbf, bond_mask, train=train, axis_name=axis_name)

        cos_theta, triplet_mask, line_nbr_idx = capped_line_graph_geometry(
            nbr_dist,
            nbr_vec,
            bond_mask,
            self.alignn_line_graph_neighbors,
        )
        angle_rbf = rbf_expansion(
            cos_theta,
            -1.0,
            1.0,
            self.alignn_triplet_bins,
        )
        angle_h = ALIGNNFeatureEmbedding(
            normalization=self.normalization,
            hidden_dim=self.d_model,
            embedding_dim=self.alignn_embedding_dim,
            name_prefix="angle",
            name=f"{level_name}_angle_embedding",
        )(angle_rbf, triplet_mask, train=train, axis_name=axis_name)

        return (
            nbr_idx,
            line_nbr_idx,
            bond_mask,
            triplet_mask,
            bond_h,
            angle_h,
        )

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
        if token_parent_idx is None:
            raise ValueError(
                "token_parent_idx is required: every motif must map to its "
                "unique parent linker"
            )

        motif_cutoff = (
            self.token_cutoff if self.motif_cutoff is None else self.motif_cutoff
        )
        linker_cutoff = (
            self.token_cutoff if self.linker_cutoff is None else self.linker_cutoff
        )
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
            motif_h = nn.Dense(self.d_model, name="motif_embedding_projection")(
                motif_h
            )
            linker_h = nn.Dense(self.d_model, name="linker_embedding_projection")(
                linker_h
            )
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

        (
            atom_nbr_idx,
            atom_line_nbr_idx,
            atom_bond_mask,
            atom_triplet_mask,
            atom_bond_h,
            atom_angle_h,
        ) = self._initialize_alignn_level(
            atom_pos,
            cell,
            atom_mask,
            self.atom_cutoff,
            self.atom_max_neighbors,
            self.atom_max_image_number,
            "atom",
            train=train,
            axis_name=axis_name,
        )
        atom_layer_count = max(self.atom_layers, 0)
        for layer_index in range(atom_layer_count):
            atom_h, atom_bond_h, atom_angle_h = DenseALIGNNLayer(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"atom_alignn_{layer_index}",
            )(
                atom_h,
                atom_bond_h,
                atom_angle_h,
                atom_nbr_idx,
                atom_line_nbr_idx,
                atom_bond_mask,
                atom_triplet_mask,
                atom_mask,
                train=train,
                axis_name=axis_name,
            )
            if layer_index + 1 < atom_layer_count:
                atom_h, token_h = AtomMotifNodeCrossLevelBlock(
                    normalization=self.normalization,
                    d_model=self.d_model,
                    name=f"atom_motif_node_cross_{layer_index}",
                )(
                    atom_h,
                    token_h,
                    atom_token_idx,
                    atom_mask,
                    token_mask,
                    type_id,
                    train=train,
                    axis_name=axis_name,
                )
        for layer_index in range(max(self.atom_gcn_layers, 0)):
            atom_h, atom_bond_h = DenseEdgeGatedGraphConv(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"atom_gcn_{layer_index}",
            )(
                atom_h,
                atom_bond_h,
                atom_nbr_idx,
                atom_bond_mask,
                atom_mask,
                train=train,
                axis_name=axis_name,
            )
        if atom_layer_count or self.atom_gcn_layers > 0:
            atom_h, token_h = AtomMotifNodeCrossLevelBlock(
                normalization=self.normalization,
                d_model=self.d_model,
                name=f"atom_motif_node_cross_{max(atom_layer_count - 1, 0)}",
            )(
                atom_h,
                token_h,
                atom_token_idx,
                atom_mask,
                token_mask,
                type_id,
                train=train,
                axis_name=axis_name,
            )

        motif_node_mask = jnp.clip(motif_mask + node_mask, 0.0, 1.0)
        (
            motif_nbr_idx,
            motif_line_nbr_idx,
            motif_bond_mask,
            motif_triplet_mask,
            motif_bond_h,
            motif_angle_h,
        ) = self._initialize_alignn_level(
            pos,
            cell,
            motif_node_mask,
            motif_cutoff,
            motif_max_neighbors,
            motif_max_image_number,
            "motif_node",
            train=train,
            axis_name=axis_name,
        )
        for layer_index in range(max(self.motif_layers, 0)):
            token_h, motif_bond_h, motif_angle_h = DenseALIGNNLayer(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"motif_node_alignn_{layer_index}",
            )(
                token_h,
                motif_bond_h,
                motif_angle_h,
                motif_nbr_idx,
                motif_line_nbr_idx,
                motif_bond_mask,
                motif_triplet_mask,
                motif_node_mask,
                train=train,
                axis_name=axis_name,
            )
            token_h = MotifLinkerCrossLevelBlock(
                normalization=self.normalization,
                d_model=self.d_model,
                name=f"motif_linker_cross_level_{layer_index}",
            )(token_h, token_parent_idx, type_id, token_mask, train=train, axis_name=axis_name)
        for layer_index in range(max(self.motif_gcn_layers, 0)):
            token_h, motif_bond_h = DenseEdgeGatedGraphConv(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"motif_node_gcn_{layer_index}",
            )(
                token_h,
                motif_bond_h,
                motif_nbr_idx,
                motif_bond_mask,
                motif_node_mask,
                train=train,
                axis_name=axis_name,
            )

        linker_node_mask = jnp.clip(linker_mask + node_mask, 0.0, 1.0)
        (
            linker_nbr_idx,
            linker_line_nbr_idx,
            linker_bond_mask,
            linker_triplet_mask,
            linker_bond_h,
            linker_angle_h,
        ) = self._initialize_alignn_level(
            pos,
            cell,
            linker_node_mask,
            linker_cutoff,
            linker_max_neighbors,
            linker_max_image_number,
            "linker_node",
            train=train,
            axis_name=axis_name,
        )
        for layer_index in range(max(self.linker_layers, 0)):
            token_h, linker_bond_h, linker_angle_h = DenseALIGNNLayer(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"linker_node_alignn_{layer_index}",
            )(
                token_h,
                linker_bond_h,
                linker_angle_h,
                linker_nbr_idx,
                linker_line_nbr_idx,
                linker_bond_mask,
                linker_triplet_mask,
                linker_node_mask,
                train=train,
                axis_name=axis_name,
            )
        for layer_index in range(max(self.linker_gcn_layers, 0)):
            token_h, linker_bond_h = DenseEdgeGatedGraphConv(
                normalization=self.normalization,
                hidden_dim=self.d_model,
                name=f"linker_node_gcn_{layer_index}",
            )(
                token_h,
                linker_bond_h,
                linker_nbr_idx,
                linker_bond_mask,
                linker_node_mask,
                train=train,
                axis_name=axis_name,
            )
        token_h = LinkerToMotifPool(
            normalization=self.normalization,
            d_model=self.d_model,
            name="linker_to_motif_pool",
        )(token_h, token_parent_idx, type_id, token_mask, train=train, axis_name=axis_name)

        node_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="mlp_readout_node",
        )(token_h, node_mask)
        linker_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="mlp_readout_linker",
        )(token_h, linker_mask)
        motif_readout_h = GatedContributionPool(
            hidden_dim=self.readout_hidden_dim,
            out_dim=64,
            name="motif_readout",
        )(token_h, motif_mask)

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
        lattice_h = nn.gelu(lattice_h)

        crystal_h = jnp.concatenate(
            [linker_readout_h, node_readout_h, motif_readout_h, lattice_h],
            axis=-1,
        )
        crystal_h = nn.Dense(
            self.readout_hidden_dim,
            name="readout_fusion_hidden",
        )(crystal_h)
        crystal_h = nn.gelu(crystal_h)
        crystal_h = nn.Dense(self.d_model, name="readout_fusion_out")(crystal_h)
        crystal_h = nn.gelu(crystal_h)

        output_h = nn.Dense(self.readout_hidden_dim, name="conv_to_fc")(
            crystal_h
        )
        output_h = nn.gelu(output_h)
        for layer_index in range(max(self.n_h - 1, 0)):
            output_h = nn.Dense(
                self.readout_hidden_dim,
                name=f"fcs_{layer_index}",
            )(output_h)
            output_h = nn.gelu(output_h)

        output_h = nn.Dropout(self.readout_dropout, name="readout_dropout")(
            output_h, deterministic=not readout_train,
        )
        if self.task_type == "classification":
            if self.num_classes is None:
                raise ValueError("num_classes must be provided for classification")
            return nn.Dense(int(self.num_classes), name="fc_out")(output_h)

        return nn.Dense(1, name="fc_out")(output_h).squeeze(-1)
