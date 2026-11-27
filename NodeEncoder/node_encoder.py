import jax
import jax.numpy as jnp
from flax import linen as nn

class DenseMPNLayer(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h, adj, node_mask):
        hs = jnp.expand_dims(h, 1)
        hr = jnp.expand_dims(h, 2)

        e = jnp.expand_dims(adj, -1)

        m = jnp.concatenate([
            hr.repeat(h.shape[1], axis=2),
            hs.repeat(h.shape[1], axis=1),
            e,
        ], axis=-1)

        m = nn.Dense(self.hidden_dim)(m)
        m = nn.relu(m)

        agg = jnp.sum(m * e, axis=2)

        out = nn.Dense(self.hidden_dim)(
            jnp.concatenate([h, agg], axis=-1)
        )
        out = nn.relu(out)

        out = out * node_mask[..., None]
        out = jnp.where(node_mask[..., None] > 0, out, 0.0)

        return out

class AtomMPN(nn.Module):
    hidden_dim: int
    embed_dim: int
    num_layers: int
    num_atom_types: int

    def setup(self):
        self.atom_type_embed = nn.Embed(
            num_embeddings=self.num_atom_types,
            features=self.embed_dim,
        )

        self.atom_feature_mlp = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.hidden_dim),
        ])

        self.layers = [
            DenseMPNLayer(self.hidden_dim)
            for _ in range(self.num_layers)
        ]

        self.norms = [
            nn.LayerNorm()
            for _ in range(self.num_layers + 1)
        ]

    def __call__(self, x, adj, node_mask):
        """
        x: one-hot atom features [B, N, F]
        adj: adjacency [B, N, N]
        node_mask: [B, N]
        """

        # convert one-hot atom features to integer atom ids
        atom_idx = x.astype(jnp.int32)
        h = self.atom_type_embed(atom_idx)
        h = self.atom_feature_mlp(h)

        h = self.norms[0](h)
        h = h * node_mask[..., None]
        h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        for layer, norm in zip(self.layers, self.norms[1:]):
            dh = layer(h, adj, node_mask)
            h = h + dh
            h = norm(h)
            h = h * node_mask[..., None]
            h = jnp.where(node_mask[..., None] > 0, h, 0.0)

        return h


class GraphLatentAutoencoder(nn.Module):
    atom_in_dim: int
    coord_out_dim: int

    hidden_dim: int = 256
    latent_dim: int = 64
    atom_layers: int = 3
    embed_dim: int = 64
    max_nodes: int = 8
    

    def setup(self):
        self.atom_mpn = AtomMPN(
            hidden_dim=self.hidden_dim,
            embed_dim=self.embed_dim,
            num_layers=self.atom_layers,
            num_atom_types=self.atom_in_dim + 1,  # +1 for padding 
        )

        self.graph_token = self.param(
            "graph_token",
            nn.initializers.normal(stddev=0.02),
            (1, 1, self.hidden_dim),
        )

        self.z_head = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.latent_dim),
        ])

        self.node_dec_dense1 = nn.Dense(self.hidden_dim)
        self.node_dec_dropout = nn.Dropout(rate=0.1)
        self.node_dec_dense2 = nn.Dense(self.max_nodes * self.hidden_dim)

        self.atom_type_head = nn.Dense(self.atom_in_dim + 1)

        self.coord_head = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.coord_out_dim),
        ])
        self.token_mpn = DenseMPNLayer(self.hidden_dim)
        self.token_norm = nn.LayerNorm()    

        self.node_presence_head = nn.Dense(1)

        self.edge_dim = self.hidden_dim // 2
        self.edge_q = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.edge_dim),
        ])

        self.edge_k = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.edge_dim),
        ])
        self.edge_node_bias = nn.Dense(1, use_bias=False)
        self.edge_bias = self.param(
            "edge_bias",
            nn.initializers.zeros,
            (1,)
        )

        self.decoded_atom_embed = nn.Embed(
            num_embeddings=self.atom_in_dim + 1,
            features=self.embed_dim,
        )

        self.decoder_refine = DenseMPNLayer(self.hidden_dim)
        self.decoder_refine_norm = nn.LayerNorm()

    def add_graph_token_hidden(self, h, adj, node_mask):
        """
        Add graph token after node embeddings are built.
        """
        b, n, _ = h.shape

        token_h = jnp.tile(self.graph_token, (b, 1, 1))
        h_aug = jnp.concatenate([h, token_h], axis=1)

        adj_aug = jnp.pad(adj, ((0, 0), (0, 1), (0, 1)))

        token_idx = n
        valid = node_mask

        adj_aug = adj_aug.at[:, token_idx, :n].set(valid)
        adj_aug = adj_aug.at[:, :n, token_idx].set(valid)

        node_mask_aug = jnp.concatenate(
            [node_mask, jnp.ones((b, 1), dtype=node_mask.dtype)],
            axis=1
        )

        return h_aug, adj_aug, node_mask_aug

    def encode(self, batch):
        x = batch["node_x"]
        adj = batch["adj"]
        node_mask = batch["node_mask"]

        h_nodes = self.atom_mpn(x, adj, node_mask)

        h_aug, adj_aug, node_mask_aug = self.add_graph_token_hidden(
            h_nodes, adj, node_mask
        )

        # one more message-passing refinement including graph token
        dh = self.token_mpn(h_aug, adj_aug, node_mask_aug)
        h = h_aug + dh
        h = self.token_norm(h)
        h = h * node_mask_aug[..., None]
        h = jnp.where(node_mask_aug[..., None] > 0, h, 0.0)

        h_graph = h[:, -1, :]
        z_graph = self.z_head(h_graph)

        return {
            "h_all": h,
            "h_graph": h_graph,
            "z_graph": z_graph,
        }

    def decode(self, z_graph, deterministic=True):
        b = z_graph.shape[0]

        node_h = self.node_dec_dense1(z_graph)
        node_h = nn.relu(node_h)
        node_h = self.node_dec_dropout(node_h, deterministic=deterministic)
        node_h = self.node_dec_dense2(node_h)

        node_h = node_h.reshape(
            b,
            self.max_nodes,
            self.hidden_dim
        )

        full_mask = jnp.ones((b, self.max_nodes), dtype=node_h.dtype)
        full_adj = jnp.ones((b, self.max_nodes, self.max_nodes), dtype=node_h.dtype)
        full_adj = full_adj * (1.0 - jnp.eye(self.max_nodes)[None, :, :])

        dh = self.decoder_refine(node_h, full_adj, full_mask)
        node_h = node_h + dh
        node_h = self.decoder_refine_norm(node_h)

        atom_logits = self.atom_type_head(node_h)
        node_presence_logits = self.node_presence_head(node_h).squeeze(-1)

        atom_prob = jax.nn.softmax(atom_logits, axis=-1)

        # [num_atom_classes, embed_dim]
        atom_embed_table = self.decoded_atom_embed.embedding

        # [B, N, embed_dim]
        soft_atom_embed = jnp.einsum("bnc,ce->bne", atom_prob, atom_embed_table)

        # edge head sees both decoded node state and predicted atom-type info
        edge_input = jnp.concatenate([node_h, soft_atom_embed], axis=-1)

        q = self.edge_q(edge_input)
        k = self.edge_k(edge_input)

        pair_logits = jnp.einsum("bid,bjd->bij", q, k)

        node_bias = self.edge_node_bias(edge_input).squeeze(-1)

        adj_logits = (
            pair_logits
            + node_bias[:, :, None]
            + node_bias[:, None, :]
            + self.edge_bias
        )

        adj_logits = 0.5 * (
            adj_logits + jnp.swapaxes(adj_logits, -1, -2)
        )

        eye = jnp.eye(self.max_nodes)[None, :, :]
        adj_logits = adj_logits * (1 - eye) - 1e9 * eye

        coord_logits = self.coord_head(z_graph)

        return {
            "atom_logits": atom_logits,
            "node_presence_logits": node_presence_logits,
            "adj_logits": adj_logits,
            "coord_logits": coord_logits,
        }

    def __call__(self, batch, deterministic=True):
        enc = self.encode(batch)
        dec = self.decode(enc["z_graph"], deterministic=deterministic)
        return {**enc, **dec}