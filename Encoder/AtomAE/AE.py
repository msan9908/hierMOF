from __future__ import annotations
from typing import Dict

import jax
import jax.numpy as jnp
from flax import linen as nn
import numpy as np
import optax

MAX_EDGES = 256
MAX_STEPS = 128
MAX_ATOMS = 128
NUM_BOND_TYPES = 5  # 0 pad/unknown, 1 single, 2 double, 3 triple, 4 aromatic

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
    f = atom_x.shape[1]
    out = np.zeros((MAX_ATOMS, f), dtype=np.float32)
    n = min(atom_x.shape[0], MAX_ATOMS)
    out[:n] = atom_x[:n]
    return out


def pad_edges(arr, max_e: int) -> np.ndarray:
    out = np.zeros((max_e,), dtype=np.int32)
    n = min(len(arr), max_e)
    out[:n] = np.asarray(arr[:n], dtype=np.int32)
    return out


def pad_edge_feats(edge_feats: np.ndarray, max_e: int) -> np.ndarray:
    f = edge_feats.shape[1]
    out = np.zeros((max_e, f), dtype=edge_feats.dtype)
    n = min(edge_feats.shape[0], max_e)
    out[:n] = edge_feats[:n]
    return out

def build_batch(mol) -> Dict[str, np.ndarray]:
    batch: Dict[str, np.ndarray] = {}

    batch["atom_x"] = pad_atoms(mol.atom_x)
    batch["atom_s"] = pad_edges(mol.atom_s, MAX_EDGES)
    batch["atom_r"] = pad_edges(mol.atom_r, MAX_EDGES)
    batch["atom_e"] = pad_edge_feats(mol.atom_e, MAX_EDGES)

    batch["atom_node_mask"] = pad_mask(mol.num_atoms, MAX_ATOMS)
    batch["atom_edge_mask"] = pad_mask(len(mol.atom_s), MAX_EDGES)
    batch["total_charge"] = np.array(mol.total_charge, dtype=np.float32)

    batch["step_mask"] = pad_mask(mol.T, MAX_STEPS)
    batch["last_atom_id"] = pad_int(mol.last_atom_id, MAX_STEPS)
    batch["y_next_atom_type"] = pad_int(mol.y_next_atom_type, MAX_STEPS)
    batch["y_attach_idx"] = pad_int(mol.y_attach_idx, MAX_STEPS)
    batch["y_bond_type"] = pad_int(mol.y_bond_type, MAX_STEPS)
    batch["new_atom_id"] = pad_int(mol.new_atom_id, MAX_STEPS)

    part_atom_node_mask = np.zeros((MAX_STEPS, MAX_ATOMS), np.float32)
    part_atom_edge_mask = np.zeros((MAX_STEPS, MAX_EDGES), np.float32)
    part_atom_use_count = np.zeros((MAX_STEPS, MAX_ATOMS), np.float32)

    closure_target_mask = np.zeros((MAX_STEPS, MAX_ATOMS), np.float32)
    closure_bond_type = np.zeros((MAX_STEPS, MAX_ATOMS), np.int32)

    for t in range(min(mol.T, MAX_STEPS)):
        n = min(len(mol.part_atom_node_mask[t]), MAX_ATOMS)
        part_atom_node_mask[t, :n] = mol.part_atom_node_mask[t][:n]

        n = min(len(mol.part_atom_edge_mask[t]), MAX_EDGES)
        part_atom_edge_mask[t, :n] = mol.part_atom_edge_mask[t][:n]

        n = min(len(mol.part_atom_use_count[t]), MAX_ATOMS)
        part_atom_use_count[t, :n] = mol.part_atom_use_count[t][:n]

        n = min(len(mol.closure_target_mask[t]), MAX_ATOMS)
        closure_target_mask[t, :n] = mol.closure_target_mask[t][:n]

        n = min(len(mol.closure_bond_type[t]), MAX_ATOMS)
        closure_bond_type[t, :n] = mol.closure_bond_type[t][:n]

    batch["part_atom_node_mask"] = part_atom_node_mask
    batch["part_atom_edge_mask"] = part_atom_edge_mask
    batch["part_atom_use_count"] = part_atom_use_count

    batch["closure_target_mask"] = closure_target_mask
    batch["closure_bond_type"] = closure_bond_type

    return batch


def ce_loss_from_logits(logits: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    y = jnp.asarray(y, dtype=jnp.int32)
    n = logits.shape[0]
    y = jnp.clip(y, 0, n - 1)

    logits = jnp.where(jnp.isfinite(logits), logits, -1e9)
    logp = jax.nn.log_softmax(logits)
    return -logp[y]


def multi_positive_ce_from_logits(
    logits: jnp.ndarray,
    positive_mask: jnp.ndarray,
) -> jnp.ndarray:
    logits = jnp.where(jnp.isfinite(logits), logits, -1e9)
    logits = logits - jnp.max(logits)
    logp = jax.nn.log_softmax(logits)

    pos = positive_mask > 0
    pos_logp = jnp.where(pos, logp, -1e9)
    return -jax.nn.logsumexp(pos_logp)


def batched_take(x: jnp.ndarray, idx: jnp.ndarray) -> jnp.ndarray:
    return jnp.take_along_axis(x, idx[:, None, None], axis=1).squeeze(1)


def masked_degree_from_edges(
    r: jnp.ndarray,
    edge_mask: jnp.ndarray,
    num_nodes: int,
) -> jnp.ndarray:
    b = r.shape[0]
    deg = jnp.zeros((b, num_nodes), dtype=edge_mask.dtype)
    batch_idx = jnp.arange(b)[:, None]
    deg = deg.at[batch_idx, r].add(edge_mask)
    return deg


class MPNLayer(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h, s, r, e, node_mask, edge_mask):
        b, n, _ = h.shape

        hs = jnp.take_along_axis(h, s[..., None], axis=1)
        hr = jnp.take_along_axis(h, r[..., None], axis=1)

        m_in = jnp.concatenate([hs, hr, e], axis=-1)
        m = nn.Dense(self.hidden_dim)(m_in)
        m = nn.relu(m)
        m = m * edge_mask[..., None]

        agg = jnp.zeros((b, n, self.hidden_dim), dtype=h.dtype)
        batch_idx = jnp.arange(b)[:, None]
        agg = agg.at[batch_idx, r].add(m)

        deg = jnp.zeros((b, n), dtype=h.dtype)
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
            num_embeddings=128,
            features=self.embed_dim,
        )
        self.hydrogen_embed = nn.Embed(
            num_embeddings=8,
            features=self.embed_dim // 2,
        )

        self.atom_feature_mlp = nn.Sequential([
            nn.Dense(self.hidden_dim),
            nn.relu,
            nn.Dense(self.hidden_dim),
        ])

        self.bond_type_embed = nn.Embed(
            num_embeddings=NUM_BOND_TYPES,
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


class NextAtomHead(nn.Module):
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


class BondTypeHead(nn.Module):
    hidden_dim: int
    out_dim: int = NUM_BOND_TYPES

    @nn.compact
    def __call__(self, h_ctx: jnp.ndarray, h_attach: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([h_ctx, h_attach, z], axis=-1)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.out_dim)(x)
        return x


class AttachHead(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, h_ctx, h_part, z, part_mask):
        h_ctx = nn.LayerNorm(epsilon=1e-6)(h_ctx)
        h_part = nn.LayerNorm(epsilon=1e-6)(h_part)
        z = nn.LayerNorm(epsilon=1e-6)(z)

        n = h_part.shape[0]

        hc = jnp.broadcast_to(h_ctx[None, :], (n, h_ctx.shape[-1]))
        zz = jnp.broadcast_to(z[None, :], (n, z.shape[-1]))

        hp_base = h_part[..., :hc.shape[-1]]

        feat = jnp.concatenate(
            [hc, h_part, hc * hp_base, jnp.abs(hc - hp_base), zz],
            axis=-1,
        )

        x = nn.Dense(self.hidden_dim)(feat)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim // 2)(x)
        x = nn.relu(x)
        logits = nn.Dense(1)(x).squeeze(-1)

        logits = jnp.where(part_mask > 0, logits, -1e4)
        return logits

class RingClosureHead(nn.Module):
    hidden_dim: int
    num_bond_types: int = NUM_BOND_TYPES

    @nn.compact
    def __call__(self, h_new, h_part, z, part_mask):
        """
        h_new:   (H,)       embedding of newly added atom
        h_part:  (N, H)     candidate existing atom embeddings
        z:       (Z,)       molecule latent
        part_mask: (N,)     active partial-graph atoms

        Returns:
            exists_logit: (N,)
            bond_logits:  (N, num_bond_types)
        """
        h_new = nn.LayerNorm(epsilon=1e-6)(h_new)
        h_part = nn.LayerNorm(epsilon=1e-6)(h_part)
        z = nn.LayerNorm(epsilon=1e-6)(z)

        n = h_part.shape[0]

        hn = jnp.broadcast_to(h_new[None, :], (n, h_new.shape[-1]))
        zz = jnp.broadcast_to(z[None, :], (n, z.shape[-1]))

        feat = jnp.concatenate(
            [
                hn,
                h_part,
                hn * h_part,
                jnp.abs(hn - h_part),
                zz,
            ],
            axis=-1,
        )

        x = nn.Dense(self.hidden_dim)(feat)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        exists_logit = nn.Dense(1)(x).squeeze(-1)
        bond_logits = nn.Dense(self.num_bond_types)(x)

        exists_logit = jnp.where(part_mask > 0, exists_logit, -1e4)
        bond_logits = jnp.where(part_mask[:, None] > 0, bond_logits, -1e4)

        return exists_logit, bond_logits


class AtomOnlyAE(nn.Module):
    atom_vocab: int

    atom_dim: int = 128
    latent_dim: int = 128
    atom_embed_dim: int = 64
    atom_layers: int = 3
    dropout: float = 0.1

    def setup(self):
        self.atom_mpn = AtomMPN(
            hidden_dim=self.atom_dim,
            embed_dim=self.atom_embed_dim,
            num_layers=self.atom_layers,
        )

        self.root_attention = nn.Dense(1)

        self.z_norm_in = nn.LayerNorm()
        self.z_norm_out = nn.LayerNorm()
        self.z_dense1 = nn.Dense(self.atom_dim)
        self.z_dense2 = nn.Dense(self.atom_dim)
        self.z_dense3 = nn.Dense(self.latent_dim)
        self.z_dropout = nn.Dropout(self.dropout)

        self.next_atom_head = NextAtomHead(
            hidden_dim=self.atom_dim,
            out_dim=self.atom_vocab,
        )
        self.attach_head = AttachHead(hidden_dim=self.atom_dim)
        self.bond_type_head = BondTypeHead(hidden_dim=self.atom_dim)

        # Added, but not used in loss yet
        self.ring_closure_head = RingClosureHead(
            hidden_dim=self.atom_dim,
            num_bond_types=NUM_BOND_TYPES,
        )

        self.charge_head = nn.Sequential([
            nn.Dense(self.atom_dim),
            nn.relu,
            nn.Dense(1),
        ])

    def encode_full(self, batch: Dict[str, jnp.ndarray], train: bool = False) -> Dict[str, jnp.ndarray]:
        h_a = self.atom_mpn(
            batch["atom_x"],
            batch["atom_s"],
            batch["atom_r"],
            batch["atom_e"],
            batch["atom_node_mask"],
            batch["atom_edge_mask"],
        )

        atom_mask = batch["atom_node_mask"]

        scores = self.root_attention(h_a).squeeze(-1)
        scores = jnp.where(atom_mask > 0, scores, -1e9)

        weights = jax.nn.softmax(scores, axis=1)
        weights = weights * atom_mask
        weights = weights / jnp.maximum(
            jnp.sum(weights, axis=1, keepdims=True),
            1e-6,
        )

        h_root = jnp.sum(h_a * weights[..., None], axis=1)

        h_atom_global = jnp.sum(
            h_a * atom_mask[..., None],
            axis=1,
        ) / jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1.0)

        h_global = jnp.concatenate([h_root, h_atom_global], axis=-1)

        h_global = self.z_norm_in(h_global)
        z = self.z_dense1(h_global)
        z = jnp.tanh(z)
        z = self.z_dropout(z, deterministic=not train)

        z = self.z_dense2(z)
        z = jnp.tanh(z)
        z = self.z_dropout(z, deterministic=not train)

        z = self.z_dense3(z)

        charge = batch["total_charge"][:, None] / 5.0
        z = jnp.concatenate([z, charge], axis=-1)
        z = self.z_norm_out(z)

        return {
            "h_a": h_a,
            "h_root": h_root,
            "z": z,
            "atom_mask": atom_mask,
        }

    def loss(self, batch: Dict[str, jnp.ndarray], train: bool = False) -> Dict[str, jnp.ndarray]:
        enc = self.encode_full(batch, train=train)
        h_a = enc["h_a"]
        h_root = enc["h_root"]
        z = enc["z"]

        target_charge = batch["total_charge"]

        pred_charge = self.charge_head(z).squeeze(-1)
        pred_charge = jnp.tanh(pred_charge) * 3.0
        loss_charge = jnp.mean(jnp.square(pred_charge - target_charge))

        t_steps = batch["step_mask"].shape[1]

        loss_type_total = jnp.array(0.0, dtype=jnp.float32)
        loss_attach_total = jnp.array(0.0, dtype=jnp.float32)
        loss_bond_total = jnp.array(0.0, dtype=jnp.float32)

        for t in range(t_steps):
            step_mask = batch["step_mask"][:, t]

            last_id = batch["last_atom_id"][:, t].astype(jnp.int32)
            h_ctx = batched_take(h_a, last_id)

            logits_type = self.next_atom_head(h_ctx, z)
            y_type = batch["y_next_atom_type"][:, t].astype(jnp.int32)

            loss_type = jax.vmap(ce_loss_from_logits)(logits_type, y_type)
            loss_type = jnp.where(step_mask > 0, loss_type, 0.0)
            loss_type_total = loss_type_total + jnp.sum(loss_type)

            part_mask = batch["part_atom_node_mask"][:, t]
            part_use = batch["part_atom_use_count"][:, t][..., None]

            atom_type_ids = batch["atom_x"][..., 0].astype(jnp.int32)

            part_deg = masked_degree_from_edges(
                batch["atom_r"],
                batch["part_atom_edge_mask"][:, t],
                MAX_ATOMS,
            ).astype(jnp.int32)

            part_use_int = batch["part_atom_use_count"][:, t].astype(jnp.int32)

            h_ctx_part = h_ctx[:, None, :].repeat(MAX_ATOMS, axis=1)
            h_part = jnp.concatenate([h_a, h_ctx_part, part_use], axis=-1)

            def attach_apply(hc, hp, zz, pm):
                return self.attach_head(hc, hp, zz, pm)

            attach_logits = jax.vmap(attach_apply)(
                h_ctx,
                h_part,
                z,
                part_mask,
            )

            y_attach = batch["y_attach_idx"][:, t].astype(jnp.int32)

            batch_idx = jnp.arange(attach_logits.shape[0])

            target_atom_type = atom_type_ids[batch_idx, y_attach]
            target_deg = part_deg[batch_idx, y_attach]
            target_use = part_use_int[batch_idx, y_attach]

            pos_mask = (
                (atom_type_ids == target_atom_type[:, None]) &
                (part_deg == target_deg[:, None]) &
                (part_use_int == target_use[:, None]) &
                (part_mask > 0)
            ).astype(jnp.float32)

            pos_any = jnp.any(pos_mask > 0, axis=1)

            safe_logits = jnp.where(
                ((step_mask > 0) & pos_any)[:, None],
                attach_logits,
                jnp.zeros_like(attach_logits),
            )

            safe_pos_mask = jnp.where(
                pos_any[:, None],
                pos_mask,
                jnp.zeros_like(pos_mask),
            )

            loss_attach = jax.vmap(multi_positive_ce_from_logits)(
                safe_logits,
                safe_pos_mask,
            )
            loss_attach = jnp.where((step_mask > 0) & pos_any, loss_attach, 0.0)
            loss_attach_total = loss_attach_total + jnp.sum(loss_attach)

            safe_attach = jnp.where(step_mask > 0, y_attach, 0)
            h_attach = batched_take(h_a, safe_attach)

            logits_bond = self.bond_type_head(h_ctx, h_attach, z)
            y_bond = batch["y_bond_type"][:, t].astype(jnp.int32)

            loss_bond = jax.vmap(ce_loss_from_logits)(logits_bond, y_bond)
            loss_bond = jnp.where(step_mask > 0, loss_bond, 0.0)
            loss_bond_total = loss_bond_total + jnp.sum(loss_bond)
            new_atom_id = batch["new_atom_id"][:, t].astype(jnp.int32)
            h_new_atom = batched_take(h_a, new_atom_id)

            closure_target = batch["closure_target_mask"][:, t]
            closure_bond_type = batch["closure_bond_type"][:, t].astype(jnp.int32)

            def closure_apply(hn, hp, zz, pm):
                return self.ring_closure_head(hn, hp, zz, pm)

            closure_exists_logits, closure_bond_logits = jax.vmap(closure_apply)(
                h_new_atom,
                h_a,
                z,
                part_mask,
            )

            loss_closure_exists = optax.sigmoid_binary_cross_entropy(
                closure_exists_logits,
                closure_target,
            )
            loss_closure_exists = loss_closure_exists * part_mask
            loss_closure_exists = jnp.sum(loss_closure_exists, axis=1) / jnp.maximum(
                jnp.sum(part_mask, axis=1), 1.0
            )

            def closure_bond_loss_one(logits, y, target):
                ce = jax.vmap(ce_loss_from_logits)(logits, y)
                ce = ce * target
                return jnp.sum(ce) / jnp.maximum(jnp.sum(target), 1.0)

            loss_closure_bond = jax.vmap(closure_bond_loss_one)(
                closure_bond_logits,
                closure_bond_type,
                closure_target,
            )

            loss_closure_exists = jnp.where(step_mask > 0, loss_closure_exists, 0.0)
            loss_closure_bond = jnp.where(step_mask > 0, loss_closure_bond, 0.0)

            loss_bond_total = (
                loss_bond_total
                + jnp.sum(loss_closure_exists)
                + jnp.sum(loss_closure_bond)
            )

        num_targets = jnp.maximum(jnp.sum(batch["step_mask"]), 1.0)

        loss_type_total = loss_type_total / num_targets
        loss_attach_total = loss_attach_total / num_targets
        loss_bond_total = loss_bond_total / num_targets

        recon = loss_type_total + loss_attach_total + loss_bond_total
        loss_total = recon + loss_charge

        return {
            "loss_total": loss_total,
            "loss_recon": recon,
            "loss_type": loss_type_total,
            "loss_attach": loss_attach_total,
            "loss_bond": loss_bond_total,
            "loss_charge": loss_charge,
        }

    def score_ring_closures(
        self,
        batch: Dict[str, jnp.ndarray],
        new_atom_id: jnp.ndarray,
        step_id: int,
        train: bool = False,
    ):
        """
        Optional helper for later inference/training.

        new_atom_id: (B,)
        step_id: Python int

        Returns:
            exists_logits: (B, MAX_ATOMS)
            bond_logits:   (B, MAX_ATOMS, NUM_BOND_TYPES)
        """
        enc = self.encode_full(batch, train=train)
        h_a = enc["h_a"]
        z = enc["z"]

        h_new = batched_take(h_a, new_atom_id.astype(jnp.int32))
        part_mask = batch["part_atom_node_mask"][:, step_id]

        def closure_apply(hn, hp, zz, pm):
            return self.ring_closure_head(hn, hp, zz, pm)

        exists_logits, bond_logits = jax.vmap(closure_apply)(
            h_new,
            h_a,
            z,
            part_mask,
        )

        return exists_logits, bond_logits

    def encode_latents(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        enc = self.encode_full(batch)
        return {
            "atom_latents": enc["h_a"],
            "atom_mask": enc["atom_mask"],
            "molecule_latent": enc["z"],
        }