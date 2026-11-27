"""Learned-element atom-only CGCNN and ALIGNN model definitions.

The segmented batch interface keeps dataset eligibility identical to that of
the hierarchical controls. The forward pass only uses elements, positions,
cell and atom masks. AtomCGCNN also provides the separate reference-feature
scaling model, while GraphHierALIGNN provides the full hierarchical model.
The shared trainer obtains the model configuration from MOFMOD.atom_training.
"""

import jax.numpy as jnp
from flax import linen as nn

from MOFMOD.AtomCGCNN import ConvLayer, gaussian_distance_expansion
from MOFMOD.GraphHierCGCNNFull3Body import periodic_directed_neighbor_graph_with_vectors
from MOFMOD.GraphHierALIGNN import (
    ALIGNNFeatureEmbedding, DenseALIGNNLayer, DenseEdgeGatedGraphConv,
    capped_line_graph_geometry, rbf_expansion,
)


class MOF_AtomicBaseline_Model(nn.Module):
    backbone: str = "cgcnn"
    d_model: int = 64
    atom_layers: int = 2
    atom_gcn_layers: int = 1
    atom_cutoff: float = 4.0
    atom_max_neighbors: int = 36
    atom_max_image_number: int = 1
    atom_embed_dim: int = 64
    dmin: float = 0.1
    step: float = 0.1
    alignn_edge_bins: int = 80
    alignn_triplet_bins: int = 40
    alignn_embedding_dim: int = 64
    alignn_line_graph_neighbors: int = 8
    readout_hidden_dim: int = 64
    n_h: int = 2
    readout_dropout: float = 0.1
    task_type: str = "classification"
    num_classes: int = 4
    normalization: str = "batch"

    @property
    def requires_atomic_inputs(self):
        return True

    @nn.compact
    def __call__(self, h, pos, cell, type_id, token_mask, atom_z, atom_pos,
                 atom_mask, atom_token_idx, *, train=True, axis_name=None,
                 token_parent_idx=None, token_type_value=None):
        # Token fields are present only to reuse identical data eligibility and batching.
        # No token values, memberships, COMs or encoder representations enter this model.
        del h, pos, type_id, token_mask, atom_token_idx, token_parent_idx, token_type_value
        if self.backbone not in ("cgcnn", "alignn"):
            raise ValueError("Atomic backbone must be cgcnn or alignn")
        if self.atom_layers < 1 or self.atom_gcn_layers < 0:
            raise ValueError("Atomic layer counts are invalid")
        if not 0 <= self.readout_dropout < 1:
            raise ValueError("Readout dropout must be in [0, 1)")
        node_h = nn.Embed(119, self.atom_embed_dim, name="atom_embedding")(atom_z)
        node_h = nn.Dense(self.d_model, name="atom_projection")(node_h) * atom_mask[..., None]
        nbr_idx, distances, bond_mask, vectors = periodic_directed_neighbor_graph_with_vectors(
            atom_pos, cell, atom_mask, atom_mask, radius=self.atom_cutoff,
            max_neighbors=self.atom_max_neighbors, max_image_number=self.atom_max_image_number,
        )
        if self.backbone == "cgcnn":
            edges = gaussian_distance_expansion(distances, self.dmin, self.atom_cutoff, self.step)
            edges = edges * bond_mask[..., None]
            for index in range(self.atom_layers):
                node_h = ConvLayer(self.d_model, normalization=self.normalization,
                                   corrected_batchnorm=True, name=f"convs_{index}")(
                    node_h, edges, nbr_idx, bond_mask, atom_mask, train=train, axis_name=axis_name)
        else:
            cosines, triplet_mask, line_idx = capped_line_graph_geometry(
                distances, vectors, bond_mask, self.alignn_line_graph_neighbors)
            bond_h = ALIGNNFeatureEmbedding(self.d_model, self.alignn_embedding_dim, "bond",
                                           normalization=self.normalization, name="bond_embedding")(
                rbf_expansion(distances, 0., self.atom_cutoff, self.alignn_edge_bins),
                bond_mask, train=train, axis_name=axis_name)
            angle_h = ALIGNNFeatureEmbedding(self.d_model, self.alignn_embedding_dim, "angle",
                                            normalization=self.normalization, name="angle_embedding")(
                rbf_expansion(cosines, -1., 1., self.alignn_triplet_bins),
                triplet_mask, train=train, axis_name=axis_name)
            for index in range(self.atom_layers):
                node_h, bond_h, angle_h = DenseALIGNNLayer(
                    self.d_model, normalization=self.normalization, name=f"alignn_{index}")(
                    node_h, bond_h, angle_h, nbr_idx, line_idx, bond_mask, triplet_mask,
                    atom_mask, train=train, axis_name=axis_name)
            for index in range(self.atom_gcn_layers):
                node_h, bond_h = DenseEdgeGatedGraphConv(
                    self.d_model, normalization=self.normalization, name=f"gcn_{index}")(
                    node_h, bond_h, nbr_idx, bond_mask, atom_mask, train=train, axis_name=axis_name)
        pooled = jnp.sum(node_h * atom_mask[..., None], axis=1)
        pooled = pooled / jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1.)
        for index in range(self.n_h):
            pooled = nn.softplus(nn.Dense(self.readout_hidden_dim, name=f"readout_{index}")(pooled))
            pooled = nn.Dropout(self.readout_dropout, name=f"dropout_{index}")(pooled, deterministic=not train)
        if self.task_type == "classification":
            if self.num_classes < 2:
                raise ValueError("Classification requires at least two classes")
            return nn.Dense(self.num_classes, name="fc_out")(pooled)
        return nn.Dense(1, name="fc_out")(pooled).squeeze(-1)
