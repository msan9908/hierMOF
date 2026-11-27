"""
Leo model + joint-training helpers (JAX/Flax).

This module holds the reusable training machinery shared by all Leo experiments.
A single training condition is: a HierAE encoder, a logP head, and (optionally) a
supervised-contrastive head, trained together so the auxiliary losses shape the
encoder's molecule latent `z`.

  * LogPHead / ContrastHead -- small MLP heads applied to the molecule latent z
  * supcon_loss             -- supervised contrastive loss (positives = |ΔlogP|<thr)
  * build_model_and_params  -- build a HierAE + init params for a model config
  * init_logp_head          -- init the logP head from one encoded batch
  * init_contrast_head      -- init the ContrastHead from one encoded batch
  * prepare_training_data   -- build the dataset ONCE (train/val/test + motif vocab)
  * train_step / eval_step  -- the jitted optimisation / evaluation kernels
  * evaluate                -- reconstruction loss + logP fit (+ optional SupCon)
  * train                   -- the training loop (logP head always, SupCon optional)
  * plot_history            -- loss curves (adds a SupCon panel when present)

The heads are applied to the encoder's molecule latent `z`; their gradients flow
back through `z` into the encoder during training. The saved encoder
(best_model.msgpack) stays compatible with cg_latens_smiles.py; the heads are
discarded at inference.

The contrastive objective is enabled simply by passing a `contrast_head` to
`train`/`evaluate`. When it is None the contrastive branch is traced out of the
jitted kernels, so logP-only training is the exact same code path minus one term.
"""

import functools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn
from flax import serialization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from MOFENC.training import (
    initialize_training,
    iter_gpu_batches,
    collate,
    save_model,
    build_model_config,
)
from MOFENC.optimizers import create_optimizer as _create_optimizer_raw
from MOFENC.HierAE import HierAE
from MOFENC.helper_process import (
    make_profiler,
    dump_profile,
    perf_now,
    iter_timed_batches,
    write_timing_summary,
    EpochTimer,
)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def create_optimizer(lr, warmup_steps, decay_steps, end_lr_scale, clip_norm,
                     weight_decay, b1, b2, eps, type, schedule_type, power, nesterov):
    """Cached wrapper: same numeric args → same Python object → JAX JIT cache hit."""
    return _create_optimizer_raw(
        lr=lr, warmup_steps=warmup_steps, decay_steps=decay_steps,
        end_lr_scale=end_lr_scale, clip_norm=clip_norm, weight_decay=weight_decay,
        b1=b1, b2=b2, eps=eps, type=type, schedule_type=schedule_type,
        power=power, nesterov=nesterov,
    )


def build_optimizer(lr, weight_decay, total_steps):
    """The fixed warmup→polynomial-decay schedule used by every Leo training run."""
    return create_optimizer(
        lr=lr,
        warmup_steps=max(1, total_steps // 10),
        decay_steps=max(2, total_steps),
        end_lr_scale=0.05,
        clip_norm=1.0,
        weight_decay=weight_decay,
        b1=0.9, b2=0.99, eps=1e-8,
        type="ADAM", schedule_type="polynomial", power=1, nesterov=True,
    )  # lru_cached: same numeric args → same Python object → no JIT recompile


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _tree_copy(tree):
    return jax.tree_util.tree_map(lambda x: x.copy(), tree)


def _fmt(value, decimals=4):
    """Format a metric, showing 'n/a' for NaN (e.g. logP on a no-label dataset)."""
    return "n/a" if value != value else f"{value:.{decimals}f}"


def count_parameters(params):
    """Exact number of scalar parameters in an instantiated JAX/Flax tree."""
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


# ---------------------------------------------------------------------------
# Heads applied to the molecule latent z
# ---------------------------------------------------------------------------

class LogPHead(nn.Module):
    """Tiny MLP that predicts a scalar logP from the molecule latent z."""
    hidden: int = 64

    @nn.compact
    def __call__(self, z):
        h = nn.tanh(nn.Dense(self.hidden)(z))
        return nn.Dense(1)(h).squeeze(-1)


class PropHead(nn.Module):
    """Tiny MLP predicting a scalar molecular property from the latent z.

    Structurally identical to LogPHead; used for the auxiliary qed/sas heads.
    logP keeps its own dedicated LogPHead so all the existing logP reporting,
    latent colouring and checkpoint naming stay untouched -- these extra heads
    are pure add-ons that regularise z the same way the logP head does.
    """
    hidden: int = 64

    @nn.compact
    def __call__(self, z):
        h = nn.tanh(nn.Dense(self.hidden)(z))
        return nn.Dense(1)(h).squeeze(-1)


class ContrastHead(nn.Module):
    """Two-layer MLP projection head for supervised contrastive learning.

    Output is L2-normalised so dot-product equals cosine similarity. Following
    SimCLR / SupCon best practice the contrastive loss acts on these projections,
    not directly on z, so the encoder stays free to organise z for reconstruction.
    """
    proj_dim: int = 64
    hidden: int = 128

    @nn.compact
    def __call__(self, z):
        h = nn.relu(nn.Dense(self.hidden)(z))
        h = nn.Dense(self.proj_dim)(h)
        return h / (jnp.linalg.norm(h, axis=-1, keepdims=True) + 1e-8)


# The contrastive "similarity sources" that decide which in-batch pairs are
# positives. `sim_mode` selects one of these; it is a static (Python) arg so the
# chosen branch is resolved at JIT trace time.
CONTRASTIVE_SIM_MODES = ("logp", "props", "fingerprint")


PROPS_SIM_KEYS = ("logp", "qed", "sas")   # property vector for the "props" mode


def contrastive_positive_mask(sim_mode, batch, threshold, prop_norm=None):
    """Build the (N, N) positive-pair mask for SupCon under one similarity mode.

    The self-diagonal is always excluded. Returned mask is float32 {0, 1}.

      * "logp"        -- positives where |ΔlogP| < threshold (original SupCon).
      * "props"       -- positives where the *standardised* Euclidean distance
                         over the full property vector [logP, qed, SAS] is
                         < threshold. Each property is z-scored by dataset-level
                         (mean, std) -- passed in as `prop_norm` -- so the notion
                         of "similar" is stable across batches; this lets the
                         contrastive objective use more than logP. Falls back to
                         in-batch z-scoring only if prop_norm is None.
      * "fingerprint" -- positives where the Tanimoto similarity of the Morgan
                         fingerprints is > threshold, i.e. structurally /
                         "graph" similar molecules (needs batch["fp"]).

    `prop_norm` is a (mean, std) pair of shape-(P,) arrays aligned with
    PROPS_SIM_KEYS; used only by the "props" mode.

    Note the threshold is a *distance ceiling* for logp/props but a *similarity
    floor* for fingerprint -- pick the search range accordingly per experiment.
    """
    N = batch["logp"].shape[0]
    mask_not_self = 1.0 - jnp.eye(N)

    if sim_mode == "logp":
        logp = batch["logp"]
        d = jnp.abs(logp[:, None] - logp[None, :])
        pos = (d < threshold).astype(jnp.float32)
    elif sim_mode == "props":
        feats = jnp.stack([batch[k] for k in PROPS_SIM_KEYS], axis=-1)           # (N, P)
        if prop_norm is not None:
            mu, sd = prop_norm                                                   # dataset-level (P,)
            mu = jnp.asarray(mu); sd = jnp.asarray(sd)
        else:
            mu = jnp.mean(feats, axis=0)
            sd = jnp.std(feats, axis=0) + 1e-6
        zf = (feats - mu) / sd
        d2 = jnp.sum((zf[:, None, :] - zf[None, :, :]) ** 2, axis=-1)            # (N, N)
        d = jnp.sqrt(d2 + 1e-12)
        pos = (d < threshold).astype(jnp.float32)
    elif sim_mode == "fingerprint":
        fp = batch["fp"]                                                         # (N, B) 0/1
        inter = jnp.dot(fp, fp.T)
        cnt = jnp.sum(fp, axis=1)
        union = cnt[:, None] + cnt[None, :] - inter
        tani = inter / jnp.where(union > 0, union, 1.0)
        pos = (tani > threshold).astype(jnp.float32)
    else:
        raise ValueError(f"unknown contrastive sim_mode={sim_mode!r}; "
                         f"expected one of {CONTRASTIVE_SIM_MODES}")

    return pos * mask_not_self


def compute_prop_norm(entries, keys=PROPS_SIM_KEYS):
    """Dataset-level (mean, std) per property for the "props" contrastive mode.

    Stats are computed once over the processed entries so the standardisation
    that defines "similar" pairs is fixed (not batch-dependent). Returns a
    (mean, std) pair of float32 arrays aligned with `keys`; std is floored to
    avoid divide-by-zero on a constant property. Missing values are ignored.
    """
    mean, std = [], []
    for k in keys:
        vals = np.array([float(e[k]) for e in entries if k in e and e[k] is not None],
                        dtype=np.float64)
        if vals.size == 0:
            mean.append(0.0); std.append(1.0)
        else:
            mean.append(float(vals.mean()))
            std.append(float(vals.std()) + 1e-6)
    return np.array(mean, dtype=np.float32), np.array(std, dtype=np.float32)


def supcon_loss(projections, pos_mask, *, temperature):
    """Supervised contrastive loss (SupCon) for a precomputed positive mask.

    For each anchor i, positives are the j with pos_mask[i, j] == 1; all other
    in-batch pairs are negatives. Loss is averaged over anchors that have at
    least one positive in the batch.

    projections: (N, D) L2-normalised vectors (output of ContrastHead).
    pos_mask:    (N, N) float32 {0, 1}, self-diagonal already excluded
                 (see `contrastive_positive_mask`).
    temperature: softmax temperature τ (typical: 0.07).

    Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.
    """
    N = projections.shape[0]
    sim = jnp.dot(projections, projections.T) / temperature          # (N, N)

    mask_not_self = 1.0 - jnp.eye(N)
    # log Σ_{k≠i} exp(sim_ik / τ)  -- mask diagonal with large negative
    log_denom = jax.nn.logsumexp(sim - (1.0 - mask_not_self) * 1e9, axis=1)  # (N,)

    log_prob = sim - log_denom[:, None]                              # (N, N)
    n_pos = jnp.sum(pos_mask, axis=1)                               # (N,)
    loss_per_anchor = -jnp.sum(pos_mask * log_prob, axis=1) / jnp.where(n_pos > 0, n_pos, 1.0)
    has_pos = (n_pos > 0).astype(jnp.float32)
    n_valid = jnp.sum(has_pos)
    return jnp.sum(loss_per_anchor * has_pos) / jnp.where(n_valid > 0, n_valid, 1.0)


# ---------------------------------------------------------------------------
# Model / data / head construction
# ---------------------------------------------------------------------------

def prepare_training_data(processed_json, save_dir, *, batch_size, base_model_config,
                          min_motif_count, lr, weight_decay, epochs, seed=0,
                          atom_feat_cache=None, with_fingerprint=False,
                          atom_feat_dim=None, bond_extra_feats=False,
                          simg_bond_feat_cache=None, fixed_motif_vocab=None,
                          stable_molecule_split=False, retain_source_entries=True,
                          precompute_padded=True, compact_intermediates=False):
    """Build the dataset ONCE (so HPO trials can reuse it instead of rebuilding).

    Returns (train_ds, val_ds, test_ds, motif_vocab, sample_batch, batch_size, setup_stats).
    The model returned by initialize_training is discarded; each HPO trial builds
    its own model from the trial's config via build_model_and_params.

    `atom_feat_cache` (optional dict {smiles: per-atom feature array}) widens
    atom_x with extra continuous channels. Must be paired with an `atom_extra`
    entry in base_model_config so the model allocates matching input channels.
    `atom_feat_dim` overrides the cache width MolBuilder reads (None ->
    MolBuilder.N_ATOM_FEAT_CACHE, the original SIMG*-cache width of 4); set it to
    len(cache row) for a differently-sized cache (e.g. RDKIT_ATOM_FEAT_DIM).

    `bond_extra_feats=True` widens atom_e with cheap RDKit-derivable per-bond
    channels (see mol_builder._bond_extra_features). Must be paired with a
    `bond_extra` entry in base_model_config (N_BOND_EXTRA_FEATS) so the model
    allocates the matching bond_extra_proj input width.

    `simg_bond_feat_cache` (optional dict {smiles: {(i, j): array}}) appends
    predicted SIMG* bond-orbital features + a validity flag to atom_e (after any
    bond_extra_feats columns). Its width (N_SIMG_BOND_FEATS + 1) must be ADDED to
    the `bond_extra` entry in base_model_config so AtomMPN reads all extra bond
    columns; composes with bond_extra_feats and with HierAE(bond_nodes=True).
    """
    setup_t0 = perf_now()
    init_kwargs = {
        "dataset_path": processed_json,
        "save_dir": save_dir,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "model_config": base_model_config,
        "min_motif_count": min_motif_count,
        "seed": seed,
        "atom_feat_cache": atom_feat_cache,
        "with_fingerprint": with_fingerprint,
        "atom_feat_dim": atom_feat_dim,
        "bond_extra_feats": bond_extra_feats,
        "simg_bond_feat_cache": simg_bond_feat_cache,
    }
    # Older MOFENC training.py versions do not define these optional controls.
    # Omitting their default values preserves the historical behavior, while
    # explicitly requested non-default behavior still reaches the initializer.
    if fixed_motif_vocab is not None:
        init_kwargs["fixed_motif_vocab"] = fixed_motif_vocab
    if stable_molecule_split:
        init_kwargs["stable_molecule_split"] = True
    if not retain_source_entries:
        init_kwargs["retain_source_entries"] = False
    if not precompute_padded:
        init_kwargs["precompute_padded"] = False
    if compact_intermediates:
        init_kwargs["compact_intermediates"] = True
    _model, _params, _opt, train_ds, val_ds, test_ds, b_size, _ep = initialize_training(
        **init_kwargs
    )
    initialize_seconds = perf_now() - setup_t0
    with open(os.path.join(save_dir, "motif_vocab.json")) as f:
        motif_vocab = json.load(f)
    sample_t0 = perf_now()
    sample_batch = collate([train_ds[i] for i in range(b_size)])
    sample_batch_seconds = perf_now() - sample_t0

    dataset_build_stats = getattr(getattr(train_ds, "dataset", None), "build_stats", None)
    setup_stats = {
        "initialize_training_seconds": initialize_seconds,
        "sample_batch_seconds": sample_batch_seconds,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "batch_size": b_size,
    }
    if dataset_build_stats is not None:
        setup_stats["dataset_build"] = dataset_build_stats

    return train_ds, val_ds, test_ds, motif_vocab, sample_batch, b_size, setup_stats


def build_model_and_params(model_config, motif_vocab, sample_batch, seed=0):
    cfg = {**model_config, "motif_vocab": len(motif_vocab)}
    model = HierAE(**cfg)
    # init runs the forward with concrete (untraced) inputs, so a numpy batch
    # stays numpy and `.at[...]` updates inside loss() fail. Promote to jax
    # arrays for init only; the jitted training step abstracts numpy on its own.
    sample_batch = jax.tree_util.tree_map(jnp.asarray, sample_batch)
    params = model.init(jax.random.PRNGKey(seed), sample_batch, method=model.loss)
    return model, params


def _encode_latents(model, enc_params, batch):
    return model.apply(enc_params, batch, method=model.encode_latents)


def _encode_z(model, enc_params, batch):
    return _encode_latents(model, enc_params, batch)["molecule_latent"]


def latent_kl_loss(z, eps=1e-6):
    """KL of the batch's diagonal-Gaussian latent fit to N(0, I).

    HierAE is deterministic, so this is an aggregate-posterior regulariser, not
    a variational sampling term. It acts only on the learned molecule latent;
    observed decoder-conditioning scalars are deliberately excluded upstream.
    """
    mean = jnp.mean(z, axis=0)
    variance = jnp.mean(jnp.square(z - mean), axis=0)
    variance = jnp.maximum(variance, eps)
    return 0.5 * jnp.mean(jnp.square(mean) + variance - jnp.log(variance) - 1.0)


def vae_kl_loss(mean, logvar):
    """Mean per-example KL(q(z|x) || N(0, I)) for a diagonal Gaussian."""
    per_example = -0.5 * jnp.sum(
        1.0 + logvar - jnp.square(mean) - jnp.exp(logvar), axis=-1
    )
    return jnp.mean(per_example)


def latent_regularisation_loss(model, latents):
    """Use true posterior KL for VAE models; preserve legacy aggregate KL."""
    if getattr(model, "variational", False):
        return vae_kl_loss(latents["latent_mean"], latents["latent_logvar"])
    return latent_kl_loss(latents["learned_molecule_latent"])


def init_logp_head(model, params, sample_batch, hidden=64, seed=0):
    head = LogPHead(hidden=hidden)
    head_params = head.init(jax.random.PRNGKey(seed), _encode_z(model, params, sample_batch))
    return head, head_params


def init_contrast_head(model, params, sample_batch, proj_dim=64, hidden=128, seed=0):
    head = ContrastHead(proj_dim=proj_dim, hidden=hidden)
    head_params = head.init(jax.random.PRNGKey(seed), _encode_z(model, params, sample_batch))
    return head, head_params


def init_extra_prop_heads(model, params, sample_batch, names, hidden=64, seed=0):
    """Build one PropHead per extra property `name` (e.g. ("qed", "sas")).

    Returns (heads, head_params):
      * heads       -- tuple of (name, module) pairs. Hashable, so it can be a
                       JIT static arg (the module structure is fixed at trace).
      * head_params -- {name: params}, stored under params["props"] in `train`.

    Empty `names` -> ((), {}), i.e. no extra heads (the default for every
    experiment that does not opt in).
    """
    z = _encode_z(model, params, sample_batch)
    heads, head_params = [], {}
    for i, name in enumerate(names):
        h = PropHead(hidden=hidden)
        head_params[name] = h.init(jax.random.PRNGKey(seed + 1 + i), z)
        heads.append((name, h))
    return tuple(heads), head_params


# ---------------------------------------------------------------------------
# Jitted train / eval kernels
#
# `contrast_head` is a static arg: when None, the contrastive branch is traced
# away, so logP-only and logP+SupCon share one kernel. The contrastive scalars
# (gamma_contrastive, temperature, threshold) are passed regardless but unused
# in the None case.
# ---------------------------------------------------------------------------

@functools.partial(jax.jit, static_argnames=(
    "model", "head", "contrast_head", "optimizer", "extra_prop_heads", "contrastive_sim"))
def train_step(model, head, contrast_head, optimizer, params, opt_state, batch, rng,
               gamma_type, gamma_pair, gamma_charge, gamma_prop, gamma_kl,
               gamma_contrastive, temperature, threshold,
               extra_prop_heads=(), extra_prop_gammas=(), contrastive_sim="logp",
               prop_norm=None):
    """One optimisation step on the encoder + logP head (+ optional extra prop /
    contrastive heads).

    loss = reconstruction(+charge) + gamma_prop * MSE(logP)
           + gamma_kl * latent prior loss
           [+ Σ gamma_p * MSE(p)            for each extra prop head p (qed/sas)]
           [+ gamma_contrastive * SupCon    when contrast_head is not None]
    All terms back-propagate through the molecule latent z into the encoder.

    `extra_prop_heads` is a static tuple of (name, module); `extra_prop_gammas`
    is the matching (traced) tuple of weights. `contrastive_sim` selects how the
    SupCon positive pairs are defined (see `contrastive_positive_mask`).
    """
    rng, dropout_key, latent_key = jax.random.split(rng, 3)

    def loss_fn(p):
        m = model.apply(p["enc"], batch, method=model.loss, train=True,
                        rngs={"dropout": dropout_key, "latent": latent_key})
        loss_ae = (m["loss_type"] * gamma_type
                   + m["loss_pair"] * gamma_pair
                   + m["loss_bond"] * gamma_pair
                   + gamma_charge * m["loss_charge"])
        latents = _encode_latents(model, p["enc"], batch)
        z = latents["molecule_latent"]
        loss_kl = latent_regularisation_loss(model, latents)
        pred_logp = head.apply(p["head"], z)
        loss_logp = jnp.mean(jnp.square(pred_logp - batch["logp"]))
        total = loss_ae + gamma_prop * loss_logp + gamma_kl * loss_kl
        aux = {**m, "loss_logp": loss_logp, "loss_kl": loss_kl}
        for (name, ph), g in zip(extra_prop_heads, extra_prop_gammas):
            pred_p = ph.apply(p["props"][name], z)
            loss_p = jnp.mean(jnp.square(pred_p - batch[name]))
            total = total + g * loss_p
            aux[f"loss_{name}"] = loss_p
        if contrast_head is not None:
            proj = contrast_head.apply(p["contrast"], z)
            pos_mask = contrastive_positive_mask(contrastive_sim, batch, threshold,
                                                 prop_norm=prop_norm)
            loss_contra = supcon_loss(proj, pos_mask, temperature=temperature)
            total = total + gamma_contrastive * loss_contra
            aux["loss_contrastive"] = loss_contra
        return total, aux

    (loss, m), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, {**m, "grad_norm": optax.global_norm(grads)}, rng


@functools.partial(jax.jit, static_argnames=(
    "model", "head", "contrast_head", "extra_prop_heads", "contrastive_sim"))
def eval_step(model, head, contrast_head, params, batch, temperature, threshold,
              extra_prop_heads=(), contrastive_sim="logp", prop_norm=None):
    m = model.apply(params["enc"], batch, method=model.loss)
    latents = _encode_latents(model, params["enc"], batch)
    z = latents["molecule_latent"]
    loss_kl = latent_regularisation_loss(model, latents)
    pred_logp = head.apply(params["head"], z)
    extra_preds = {name: ph.apply(params["props"][name], z)
                   for name, ph in extra_prop_heads}
    loss_contra = None
    if contrast_head is not None:
        proj = contrast_head.apply(params["contrast"], z)
        pos_mask = contrastive_positive_mask(contrastive_sim, batch, threshold,
                                             prop_norm=prop_norm)
        loss_contra = supcon_loss(proj, pos_mask, temperature=temperature)
    return m, pred_logp, loss_contra, extra_preds, loss_kl


@functools.partial(jax.jit, static_argnames=("model",))
def recon_metrics_step(model, params, batch):
    """Per-molecule teacher-forced reconstruction correctness for one batch.

    Reuses the encoder + decoder heads (params["enc"]) via HierAE.decode_metrics;
    adds no parameters. Returns the per-molecule (B,) count arrays that evaluate()
    aggregates into scale-free reconstruction accuracies.
    """
    return model.apply(params["enc"], batch, method=model.decode_metrics)


def _mse_r2(preds, targs):
    """(MSE, R²) of a scalar fit, or (nan, nan) when targets have ~no variance
    (e.g. logP all-0 on the SMILES-only JSON dataset, where a fit is meaningless)."""
    if float(np.std(targs)) < 1e-6:
        return float("nan"), float("nan")
    mse = float(np.mean((preds - targs) ** 2))
    ss_res = float(np.sum((targs - preds) ** 2))
    ss_tot = float(np.sum((targs - targs.mean()) ** 2))
    return mse, float(1.0 - ss_res / ss_tot)


def evaluate(model, head, params, dataset, batch_size, device, *,
             contrast_head=None, temperature=0.07, threshold=1.0,
             extra_prop_heads=(), contrastive_sim="logp", prop_norm=None,
             with_recon=False):
    """Mean reconstruction loss + logP fit (MSE, R²) over a dataset.

    When `contrast_head` is given, also reports the mean SupCon loss. For each
    extra property head (qed/sas) the fit (`<name>_mse`, `<name>_r2`) is reported
    too. logP/property metrics are NaN when the targets have ~no variance (e.g.
    the JSON dataset, whose logP is all 0), since the fit would be meaningless.

    With `with_recon=True`, also computes the scale-free teacher-forced
    reconstruction accuracies (recon_exact = fraction of molecules whose every
    decode decision is correct; type/pair/bond accuracies are per-decision;
    recon_root_acc is NaN for non-decode_from_z models).
    Off by default since it adds a forward pass; enabled for the final test eval.
    """
    recon, total, charge, contra, kl = [], [], [], [], []
    type_, pair_, bond_ = [], [], []
    preds, targs = [], []
    extra_names = [name for name, _ in extra_prop_heads]
    extra_preds = {name: [] for name in extra_names}
    extra_targs = {name: [] for name in extra_names}
    # Reconstruction-accuracy accumulators (summed over molecules/decisions).
    rc = {k: 0.0 for k in ("type_correct", "type_targets", "pair_correct",
                           "pair_targets", "bond_correct", "bond_targets",
                           "root_correct", "root_targets",
                           "mol_exact", "n_mols")}
    for batch in iter_gpu_batches(dataset, batch_size=batch_size, drop_last=True, device=device):
        m, pred, lc, ep, lk = eval_step(
            model, head, contrast_head, params, batch, temperature, threshold,
            extra_prop_heads=extra_prop_heads,
            contrastive_sim=contrastive_sim, prop_norm=prop_norm)
        recon.append(float(m["loss_recon"]))
        total.append(float(m["loss_total"]))
        charge.append(float(m["loss_charge"]))
        kl.append(float(lk))
        # The unweighted CE terms that sum to loss_recon. loss_bond is zero for
        # historical models that do not enable bond-class prediction.
        type_.append(float(m["loss_type"]))
        pair_.append(float(m["loss_pair"]))
        bond_.append(float(m["loss_bond"]))
        if lc is not None:
            contra.append(float(lc))
        preds.append(np.asarray(pred))
        targs.append(np.asarray(batch["logp"]))
        for name in extra_names:
            extra_preds[name].append(np.asarray(ep[name]))
            extra_targs[name].append(np.asarray(batch[name]))
        if with_recon:
            rm = recon_metrics_step(model, params, batch)
            for k in ("type_correct", "type_targets", "pair_correct",
                      "pair_targets", "bond_correct", "bond_targets",
                      "root_correct", "root_targets", "mol_exact"):
                rc[k] += float(np.sum(np.asarray(rm[k])))
            rc["n_mols"] += float(np.asarray(rm["mol_exact"]).shape[0])

    out = dict(loss_recon=float("nan"), loss_total=float("nan"), loss_charge=float("nan"),
               loss_kl=float("nan"),
               loss_type=float("nan"), loss_pair=float("nan"), loss_bond=float("nan"),
               logp_mse=float("nan"), logp_r2=float("nan"))
    for name in extra_names:
        out[f"{name}_mse"] = float("nan")
        out[f"{name}_r2"] = float("nan")
    if contrast_head is not None:
        out["loss_contrastive"] = float("nan")
    if with_recon:
        _safe = lambda num, den: float(num / den) if den > 0 else float("nan")
        out["recon_exact"] = _safe(rc["mol_exact"], rc["n_mols"])
        out["recon_type_acc"] = _safe(rc["type_correct"], rc["type_targets"])
        out["recon_pair_acc"] = _safe(rc["pair_correct"], rc["pair_targets"])
        out["recon_bond_acc"] = _safe(rc["bond_correct"], rc["bond_targets"])
        out["recon_root_acc"] = _safe(rc["root_correct"], rc["root_targets"])
    if not recon:
        return out

    out["loss_recon"] = float(np.mean(recon))
    out["loss_total"] = float(np.mean(total))
    out["loss_charge"] = float(np.mean(charge))
    out["loss_kl"] = float(np.mean(kl))
    out["loss_type"] = float(np.mean(type_))
    out["loss_pair"] = float(np.mean(pair_))
    out["loss_bond"] = float(np.mean(bond_))
    if contrast_head is not None:
        out["loss_contrastive"] = float(np.mean(contra))

    out["logp_mse"], out["logp_r2"] = _mse_r2(np.concatenate(preds), np.concatenate(targs))
    for name in extra_names:
        out[f"{name}_mse"], out[f"{name}_r2"] = _mse_r2(
            np.concatenate(extra_preds[name]), np.concatenate(extra_targs[name]))
    return out


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _new_history(use_contrastive, extra_names=()):
    """Empty metric-history dict. Timing keys are added by EpochTimer.append_history."""
    history = {"train_recon": [], "val_recon": [], "train_kl": [], "val_kl": [],
               "val_logp_mse": [], "val_logp_r2": [],
               "train_type": [], "val_type": [], "train_pair": [], "val_pair": [],
               "train_bond": [], "val_bond": []}
    if use_contrastive:
        history["train_contrastive"] = []
        history["val_contrastive"] = []
    for name in extra_names:
        history[f"train_{name}"] = []
        history[f"val_{name}_mse"] = []
        history[f"val_{name}_r2"] = []
    return history


def _is_stagnating(history, min_delta, patience):
    """Return True if val_recon has not improved by more than `min_delta` over
    the last `patience` consecutive epochs."""
    val = history["val_recon"]
    if len(val) < patience + 1:
        return False
    reference = val[-(patience + 1)]
    if not np.isfinite(reference):
        return False
    for v in val[-patience:]:
        if not np.isfinite(v):
            return False
        if reference - v > min_delta:  # improved enough at least once
            return False
    return True


def _is_diverging(history, divergence_ratio, patience):
    """Return True if val_recon has exceeded train_recon by `divergence_ratio` for
    the last `patience` consecutive epochs.  Requires finite values on both sides."""
    train = history["train_recon"]
    val = history["val_recon"]
    if len(train) < patience:
        return False
    for i in range(-patience, 0):
        t, v = train[i], val[i]
        if not (np.isfinite(t) and np.isfinite(v) and t > 0):
            return False
        if (v - t) / t <= divergence_ratio:
            return False
    return True


class TrainingSegmentComplete(RuntimeError):
    """A wall-time segment ended after a durable epoch checkpoint."""


def _atomic_write_bytes(path, payload):
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path, payload):
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _save_training_resume(
    save_dir,
    *,
    params,
    opt_state,
    rng,
    best_params,
    best_recon,
    history,
    timings,
    next_epoch,
    epochs,
    batch_size,
    training_seed,
    early_stopping,
    training_finished=False,
):
    """Atomically save every state needed for an exact epoch-boundary resume."""
    state = {
        "format_version": 1,
        "params": serialization.to_state_dict(jax.device_get(params)),
        "opt_state": serialization.to_state_dict(jax.device_get(opt_state)),
        "rng": serialization.to_state_dict(jax.device_get(rng)),
        "best_params": serialization.to_state_dict(jax.device_get(best_params)),
        "best_recon": float(best_recon),
        "history": history,
        "timings": timings,
        "next_epoch": int(next_epoch),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "training_seed": int(training_seed),
        "early_stopping": bool(early_stopping),
        "training_finished": bool(training_finished),
    }
    checkpoint_path = os.path.join(save_dir, "training_resume.msgpack")
    _atomic_write_bytes(checkpoint_path, serialization.msgpack_serialize(state))
    _atomic_write_json(
        os.path.join(save_dir, "training_status.json"),
        {
            "complete": False,
            "next_epoch": int(next_epoch),
            "target_epochs": int(epochs),
            "checkpoint": os.path.basename(checkpoint_path),
            "ready_for_finalization": bool(training_finished),
            "early_stopping": bool(early_stopping),
        },
    )


def _load_training_resume(
    save_dir,
    *,
    params_template,
    opt_state_template,
    rng_template,
    best_params_template,
    epochs,
    batch_size,
    training_seed,
    early_stopping,
):
    path = os.path.join(save_dir, "training_resume.msgpack")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        state = serialization.msgpack_restore(handle.read())
    if ("contrast" in state["params"]) != ("contrast" in params_template):
        raise ValueError("Cannot resume across contrastive/no-contrastive objectives; use a new save directory")
    expected = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "training_seed": int(training_seed),
        # Old checkpoints predate this field and used early stopping.
        "early_stopping": bool(early_stopping),
    }
    for key, value in expected.items():
        observed = state.get(key, True) if key == "early_stopping" else state.get(key, -1)
        if observed != value:
            raise ValueError(
                f"Resume checkpoint {path} has {key}={state.get(key)!r}, "
                f"but this run requests {value}; refusing an incompatible resume"
            )
    return {
        "params": serialization.from_state_dict(params_template, state["params"]),
        "opt_state": serialization.from_state_dict(
            opt_state_template, state["opt_state"]
        ),
        "rng": serialization.from_state_dict(rng_template, state["rng"]),
        "best_params": serialization.from_state_dict(
            best_params_template, state["best_params"]
        ),
        "best_recon": float(state["best_recon"]),
        "history": {key: list(value) for key, value in state["history"].items()},
        "timings": {key: list(value) for key, value in state["timings"].items()},
        "next_epoch": int(state["next_epoch"]),
        "training_finished": bool(state.get("training_finished", False)),
    }


def train(model, head, init_enc, init_head, train_ds, val_ds, test_ds,
          *, batch_size, epochs, lr, weight_decay, gammas, gamma_prop, gamma_kl=0.0,
          save_dir, motif_vocab, label,
          contrast_head=None, init_contrast=None,
          gamma_contrastive=0.0, temperature=0.07, threshold=1.0,
          contrastive_sim="logp", prop_norm=None,
          extra_prop_heads=(), init_extra_props=None, extra_prop_gammas=(),
          eval_batch_size=None, profile=False, profile_out_path=None,
          profile_top_n=40, profile_epoch_limit=None, setup_stats=None,
          divergence_ratio=0.3, divergence_patience=3,
          stagnation_min_delta=0.02, stagnation_patience=3,
          min_epochs=6, on_epoch_end=None, extra_config=None,
          resume=False, max_runtime_seconds=None, training_seed=0,
          early_stopping=True):
    """Train the encoder + logP head, optionally with a supervised-contrastive head.

    The contrastive objective is enabled iff `contrast_head` is given (then
    `init_contrast` must be too); positives are molecule pairs with
    |ΔlogP| < threshold (SupCon, Khosla et al. 2020). With no contrast head the
    objective is reconstruction(+charge) + gamma_prop * MSE(logP)
    + gamma_kl * latent KL. Setting both auxiliary weights to zero reduces that
    to the pure-reconstruction baseline.

    `eval_batch_size` controls validation/test batch size; it defaults to half
    the train batch size as cheap defence-in-depth against validation OOM (the
    BFC allocator in run_hpo_smiles.py is the real fix). Batches are fixed-shape
    (build_batch pads to global MAX_* constants), so this is not about recompiles.

    Optional profiling:
      * profile=True wraps the Python training loop in cProfile.
      * profile_out_path writes raw stats (.prof) + a readable top list (.txt).
      * profile_epoch_limit profiles only the first N epochs (None = all).

    `on_epoch_end(epoch, val_recon)` is called after every validation pass. It is
    the hook the general HPO experiment uses to feed Optuna's median pruner: the
    callback may raise (optuna.TrialPruned) to abandon a losing trial mid-run, and
    that exception is deliberately NOT caught here -- artefacts are saved after
    the loop, so a pruned trial writes no checkpoint or test metrics.

    `extra_config` is merged into the saved config.json. The general experiment
    passes its trial's raw Optuna params there, so a searched *condition*
    (atom_features, contrastive_sim, ...) is recorded alongside the architecture --
    which is what the winning-params table in the top-trials plot reads.

    Saves into save_dir: best_model.msgpack (encoder, cg_latens-compatible),
    logp_head.msgpack, [contrast_head.msgpack], config.json,
    loss_history.json, loss_curves.png, timing_summary.json, test_metrics.json.

    Returns (best_params, history, test_metrics, best_val_recon).
    """
    use_contrastive = contrast_head is not None
    extra_names = [name for name, _ in extra_prop_heads]
    os.makedirs(save_dir, exist_ok=True)
    eval_bs = eval_batch_size or max(1, batch_size // 2)

    params = {"enc": _tree_copy(init_enc), "head": _tree_copy(init_head)}
    if use_contrastive:
        params["contrast"] = _tree_copy(init_contrast)
    if extra_prop_heads:
        params["props"] = _tree_copy(init_extra_props)

    # Count the concrete trees that are actually handed to the optimizer. This
    # is exact for this trial (including only the heads it instantiated), and is
    # recorded before retention can delete a checkpoint.
    encoder_parameters = count_parameters(params["enc"])
    total_parameters = count_parameters(params)

    n_train_batches = max(1, len(train_ds) // batch_size)
    optimizer = build_optimizer(lr, weight_decay, total_steps=n_train_batches * epochs)
    opt_state = optimizer.init(params)

    device = jax.devices()[0]
    rng = jax.random.PRNGKey(0)
    history = _new_history(use_contrastive, extra_names)
    timings = {}                              # per-epoch wall-clock; written once at end
    best_recon = np.inf
    best_params = _tree_copy(params)
    start_epoch = 0
    segment_started = time.monotonic()

    if resume:
        restored = _load_training_resume(
            save_dir,
            params_template=params,
            opt_state_template=opt_state,
            rng_template=rng,
            best_params_template=best_params,
            epochs=epochs,
            batch_size=batch_size,
            training_seed=training_seed,
            early_stopping=early_stopping,
        )
        if restored is not None:
            params = restored["params"]
            opt_state = restored["opt_state"]
            rng = restored["rng"]
            best_params = restored["best_params"]
            best_recon = restored["best_recon"]
            history = restored["history"]
            timings = restored["timings"]
            start_epoch = restored["next_epoch"]
            if restored["training_finished"]:
                start_epoch = epochs
            print(
                f"[{label}] resumed complete state at epoch {start_epoch}/{epochs}",
                flush=True,
            )

    profiler = make_profiler(profile)
    profiled_epochs = 0

    def run_eval(p, ds, with_recon=False):
        return evaluate(model, head, p, ds, eval_bs, device, contrast_head=contrast_head,
                        temperature=temperature, threshold=threshold,
                        extra_prop_heads=extra_prop_heads, contrastive_sim=contrastive_sim,
                        prop_norm=prop_norm, with_recon=with_recon)

    objective = f"gamma_prop={gamma_prop}, gamma_kl={gamma_kl}"
    for (name, _), g in zip(extra_prop_heads, extra_prop_gammas):
        objective += f", gamma_{name}={g}"
    if use_contrastive:
        objective += (f", gamma_contrastive={gamma_contrastive}, sim={contrastive_sim}, "
                      f"T={temperature}, threshold={threshold}")
    print(f"\n[{label}] training ({objective}) | "
          f"{n_train_batches} batches/epoch x {epochs} epochs")

    try:
        segmented = False
        for epoch in range(start_epoch, epochs):
            timer = EpochTimer()
            recon_ep, contra_ep, kl_ep = [], [], []
            type_ep, pair_ep, bond_ep = [], [], []
            extra_ep = {name: [] for name in extra_names}

            profile_this = profiler is not None and (
                profile_epoch_limit is None or profiled_epochs < profile_epoch_limit
            )
            if profile_this:
                profiler.enable()

            # Epoch-derived order makes an epoch-boundary resume bitwise
            # reproducible without serializing NumPy's process-global RNG.
            idx = np.random.default_rng(training_seed + epoch).permutation(
                len(train_ds)
            )
            timer.start_train_loop()
            for batch, meta in iter_timed_batches(
                train_ds, batch_size=batch_size, collate_fn=collate,
                indices=idx, drop_last=True, device=device,
            ):
                timer.record_batch(meta)
                with timer.time_step():
                    params, opt_state, m, rng = train_step(
                        model, head, contrast_head, optimizer, params, opt_state, batch, rng,
                        gammas["gamma_type"], gammas["gamma_pair"], gammas["gamma_charge"],
                        gamma_prop, gamma_kl, gamma_contrastive, temperature, threshold,
                        extra_prop_heads=extra_prop_heads,
                        extra_prop_gammas=tuple(extra_prop_gammas),
                        contrastive_sim=contrastive_sim, prop_norm=prop_norm,
                    )
                    # JAX dispatches accelerator work asynchronously. Fetch all
                    # scalar metrics together while the train-step timer is active;
                    # this synchronises device execution and avoids one host transfer
                    # per float conversion below.
                    m = jax.device_get(m)
                recon_ep.append(float(m["loss_recon"]))
                type_ep.append(float(m["loss_type"]))
                pair_ep.append(float(m["loss_pair"]))
                bond_ep.append(float(m["loss_bond"]))
                kl_ep.append(float(m["loss_kl"]))
                if use_contrastive:
                    contra_ep.append(float(m["loss_contrastive"]))
                for name in extra_names:
                    extra_ep[name].append(float(m[f"loss_{name}"]))
            timer.end_train_loop()

            if profile_this:
                profiler.disable()
                profiled_epochs += 1

            with timer.time_eval():
                val = run_eval(params, val_ds)
            train_recon = float(np.mean(recon_ep))

            history["train_recon"].append(train_recon)
            history["val_recon"].append(val["loss_recon"])
            history["train_kl"].append(float(np.mean(kl_ep)))
            history["val_kl"].append(val["loss_kl"])
            history["val_logp_mse"].append(val["logp_mse"])
            history["val_logp_r2"].append(val["logp_r2"])
            history["train_type"].append(float(np.mean(type_ep)))
            history["val_type"].append(val["loss_type"])
            history["train_pair"].append(float(np.mean(pair_ep)))
            history["val_pair"].append(val["loss_pair"])
            history["train_bond"].append(float(np.mean(bond_ep)))
            history["val_bond"].append(val["loss_bond"])
            if use_contrastive:
                history["train_contrastive"].append(float(np.mean(contra_ep)))
                history["val_contrastive"].append(val["loss_contrastive"])
            for name in extra_names:
                history[f"train_{name}"].append(float(np.mean(extra_ep[name])))
                history[f"val_{name}_mse"].append(val[f"{name}_mse"])
                history[f"val_{name}_r2"].append(val[f"{name}_r2"])

            with timer.time_io():
                with open(os.path.join(save_dir, "loss_history.json"), "w") as f:
                    json.dump(history, f, indent=2)
            timer.finalize()
            timer.append_history(timings)

            metrics = (f"train_recon {train_recon:.4f} | "
                       f"val_recon {val['loss_recon']:.4f} | "
                       f"val_kl {val['loss_kl']:.4f} | ")
            if use_contrastive:
                metrics += (f"train_supcon {history['train_contrastive'][-1]:.4f} | "
                            f"val_supcon {_fmt(val['loss_contrastive'])} | ")
            metrics += (f"val_logP_mse {_fmt(val['logp_mse'])} | "
                        f"val_logP_R2 {_fmt(val['logp_r2'], 3)}")
            for name in extra_names:
                metrics += f" | val_{name}_R2 {_fmt(val[f'{name}_r2'], 3)}"
            print(f"[{label}] {timer.format(epoch)} | {metrics}")

            if val["loss_recon"] < best_recon:
                best_recon = val["loss_recon"]
                best_params = _tree_copy(params)

            # Reported AFTER the best-params bookkeeping so a pruning callback
            # cannot discard an epoch we already counted, and BEFORE the early-stop
            # checks so the pruner sees every epoch the trial actually ran.
            if on_epoch_end is not None:
                on_epoch_end(epoch, val["loss_recon"])

            early_stop = False
            # These Leo-style validation rules are optional training policy,
            # not part of the architecture or loss. Keep them enabled by
            # default for backward-compatible runs; fixed-epoch experiments
            # can disable both while retaining best-validation checkpointing.
            if early_stopping and epoch + 1 > min_epochs:
                if _is_diverging(history, divergence_ratio, divergence_patience):
                    gap_pct = 100.0 * (val["loss_recon"] - train_recon) / max(train_recon, 1e-9)
                    print(f"[{label}] early stop at epoch {epoch}: "
                          f"val_recon={val['loss_recon']:.4f} > train_recon={train_recon:.4f} "
                          f"(+{gap_pct:.1f}%) for {divergence_patience} consecutive epochs")
                    early_stop = True

                if _is_stagnating(history, stagnation_min_delta, stagnation_patience):
                    print(f"[{label}] early stop at epoch {epoch}: "
                          f"val_recon has not improved by >{stagnation_min_delta} "
                          f"over {stagnation_patience} consecutive epochs")
                    early_stop = True

            _save_training_resume(
                save_dir,
                params=params,
                opt_state=opt_state,
                rng=rng,
                best_params=best_params,
                best_recon=best_recon,
                history=history,
                timings=timings,
                next_epoch=epoch + 1,
                epochs=epochs,
                batch_size=batch_size,
                training_seed=training_seed,
                early_stopping=early_stopping,
                training_finished=early_stop,
            )

            if early_stop:
                break

            if max_runtime_seconds and epoch + 1 < epochs:
                elapsed = time.monotonic() - segment_started
                observed = timings.get("epoch_seconds", [])
                predicted_epoch = float(np.median(observed[-3:])) if observed else 0.0
                safety_margin = max(900.0, 1.5 * predicted_epoch)
                if elapsed + safety_margin >= float(max_runtime_seconds):
                    print(
                        f"[{label}] allocation segment complete after epoch "
                        f"{epoch + 1}; durable resume checkpoint saved",
                        flush=True,
                    )
                    segmented = True
                    break
    finally:
        if profiler is not None:
            profiler.disable()  # safe if already disabled
            if profile_out_path:
                dump_profile(profiler, profile_out_path, top_n=profile_top_n)
                print(f"[{label}] cProfile saved: {profile_out_path}")

    if segmented:
        raise TrainingSegmentComplete(
            f"training paused at epoch {len(history['val_recon'])}/{epochs}"
        )

    _save_artefacts(best_params, model, save_dir, motif_vocab, history, timings, label,
                    batch_size=batch_size, epochs=epochs, lr=lr, gamma_prop=gamma_prop,
                    gamma_kl=gamma_kl, gammas=gammas, use_contrastive=use_contrastive,
                    gamma_contrastive=gamma_contrastive, temperature=temperature,
                    threshold=threshold, contrastive_sim=contrastive_sim,
                    extra_prop_heads=extra_prop_heads,
                    extra_prop_gammas=tuple(extra_prop_gammas), setup_stats=setup_stats,
                    encoder_parameters=encoder_parameters,
                    total_parameters=total_parameters,
                    extra_config={
                        **(extra_config or {}),
                        "early_stopping": bool(early_stopping),
                    })

    test = run_eval(best_params, test_ds, with_recon=True)
    test["encoder_parameters"] = encoder_parameters
    test["total_parameters"] = total_parameters
    test_line = f"[{label}] TEST | recon {test['loss_recon']:.4f} | "
    if use_contrastive:
        test_line += f"supcon {_fmt(test['loss_contrastive'])} | "
    test_line += f"logP_mse {_fmt(test['logp_mse'])} | logP_R2 {_fmt(test['logp_r2'], 3)}"
    for name in extra_names:
        test_line += f" | {name}_R2 {_fmt(test[f'{name}_r2'], 3)}"
    # Scale-free teacher-forced reconstruction fidelity (comparable across experiments).
    test_line += (f" | recon_exact {_fmt(test.get('recon_exact', float('nan')), 3)} "
                  f"(type {_fmt(test.get('recon_type_acc', float('nan')), 3)}, "
                  f"pair {_fmt(test.get('recon_pair_acc', float('nan')), 3)}, "
                  f"bond {_fmt(test.get('recon_bond_acc', float('nan')), 3)})")
    print(test_line)
    with open(os.path.join(save_dir, "test_metrics.json"), "w") as f:
        json.dump(test, f, indent=2)

    _atomic_write_json(
        os.path.join(save_dir, "training_status.json"),
        {
            "complete": True,
            "completed_epochs": len(history["val_recon"]),
            "target_epochs": int(epochs),
            "best_validation_reconstruction": float(best_recon),
            "early_stopping": bool(early_stopping),
        },
    )

    best_val_recon = float(np.min(history["val_recon"])) if history["val_recon"] else float("inf")
    return best_params, history, test, best_val_recon


def _save_artefacts(best_params, model, save_dir, motif_vocab, history, timings, label, *,
                    batch_size, epochs, lr, gamma_prop, gamma_kl, gammas, use_contrastive,
                    gamma_contrastive, temperature, threshold, setup_stats,
                    contrastive_sim="logp", extra_prop_heads=(), extra_prop_gammas=(),
                    encoder_parameters=None, total_parameters=None,
                    extra_config=None):
    """Persist the best encoder/head(s), config, vocab, loss curves and timings."""
    save_model(best_params["enc"], os.path.join(save_dir, "best_model.msgpack"))
    save_model(best_params["head"], os.path.join(save_dir, "logp_head.msgpack"))
    # Pair the motif vocabulary with THIS trial's weights. The experiment-level
    # motif_vocab.json is overwritten by later runs, so a per-trial copy is what
    # makes the standalone latent plot able to rebuild the encoder correctly.
    with open(os.path.join(save_dir, "motif_vocab.json"), "w") as f:
        json.dump(motif_vocab, f)
    if use_contrastive:
        save_model(best_params["contrast"], os.path.join(save_dir, "contrast_head.msgpack"))
    for name, _ in extra_prop_heads:
        save_model(best_params["props"][name], os.path.join(save_dir, f"{name}_head.msgpack"))

    config = build_model_config(model)
    config.update(batch_size=batch_size, epochs=epochs, lr=lr, gamma_prop=gamma_prop,
                  gamma_kl=gamma_kl, encoder_parameters=encoder_parameters,
                  total_parameters=total_parameters, **gammas)
    if use_contrastive:
        config.update(gamma_contrastive=gamma_contrastive, contrastive_sim=contrastive_sim,
                      temperature=temperature, threshold=threshold)
    for (name, _), g in zip(extra_prop_heads, extra_prop_gammas):
        config[f"gamma_{name}"] = g
    # Searched knobs that are not HierAE fields (the general experiment's
    # condition choices) go in last, so config.json describes the whole trial.
    if extra_config:
        config.update(extra_config)
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)

    plot_history(history, label, os.path.join(save_dir, "loss_curves.png"))
    write_timing_summary(save_dir, label, timings, setup_stats)


def plot_history(history, label, save_path):
    """Loss curves: reconstruction, its type/pair decomposition, logP R²; a SupCon
    panel is added when present. Panels are kept small (and dpi modest) so the PNG
    stays light even with the extra decomposition subplot."""
    has_contra = bool(history.get("train_contrastive"))
    has_decomp = bool(history.get("val_type"))
    has_kl = bool(history.get("train_kl"))
    # Extra property heads (e.g. qed, sas) each get one val-R² panel.
    extra_names = [k[len("val_"):-len("_r2")] for k in history
                   if k.startswith("val_") and k.endswith("_r2") and k != "val_logp_r2"]
    n = (2 + (1 if has_decomp else 0) + (1 if has_kl else 0)
         + (1 if has_contra else 0) + len(extra_names))
    fig, ax = plt.subplots(1, n, figsize=(4.5 * n, 3.4))
    epochs = range(len(history["train_recon"]))
    i = 0

    ax[i].plot(epochs, history["train_recon"], label="train recon")
    ax[i].plot(epochs, history["val_recon"], label="val recon")
    ax[i].set_xlabel("epoch"); ax[i].set_ylabel("reconstruction loss")
    ax[i].set_title(f"{label}: reconstruction"); ax[i].legend(); ax[i].grid(True)
    i += 1

    # Decomposition: which decoder action CE dominates reconstruction.
    if has_decomp:
        ax[i].plot(epochs, history["val_type"], label="val type", color="tab:red")
        ax[i].plot(epochs, history["val_pair"], label="val pair", color="tab:blue")
        ax[i].plot(epochs, history["train_type"], label="train type",
                   color="tab:red", ls="--", alpha=0.6)
        ax[i].plot(epochs, history["train_pair"], label="train pair",
                   color="tab:blue", ls="--", alpha=0.6)
        ax[i].plot(epochs, history["val_bond"], label="val bond", color="tab:purple")
        ax[i].plot(epochs, history["train_bond"], label="train bond",
                   color="tab:purple", ls="--", alpha=0.6)
        ax[i].set_xlabel("epoch"); ax[i].set_ylabel("CE loss")
        ax[i].set_title(f"{label}: recon = type + pair + bond"); ax[i].legend(); ax[i].grid(True)
        i += 1

    if has_kl:
        ax[i].plot(epochs, history["train_kl"], label="train KL")
        ax[i].plot(epochs, history["val_kl"], label="val KL")
        ax[i].set_xlabel("epoch"); ax[i].set_ylabel("latent KL")
        ax[i].set_title(f"{label}: latent prior"); ax[i].legend(); ax[i].grid(True)
        i += 1

    ax[i].plot(epochs, history["val_logp_r2"], color="tab:green")
    ax[i].set_xlabel("epoch"); ax[i].set_ylabel("val logP R²")
    ax[i].set_title(f"{label}: logP fit"); ax[i].grid(True)
    i += 1

    if has_contra:
        ax[i].plot(epochs, history["train_contrastive"], label="train SupCon")
        ax[i].plot(epochs, history["val_contrastive"], label="val SupCon")
        ax[i].set_xlabel("epoch"); ax[i].set_ylabel("SupCon loss")
        ax[i].set_title(f"{label}: contrastive"); ax[i].legend(); ax[i].grid(True)
        i += 1

    for name in extra_names:
        ax[i].plot(epochs, history[f"val_{name}_r2"], color="tab:purple")
        ax[i].set_xlabel("epoch"); ax[i].set_ylabel(f"val {name} R²")
        ax[i].set_title(f"{label}: {name} fit"); ax[i].grid(True)
        i += 1

    fig.tight_layout(); fig.savefig(save_path, dpi=110); plt.close(fig)
