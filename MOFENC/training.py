import jax
import optax
import jax.numpy as jnp
from functools import partial
import flax
import pickle
from flax import serialization
import os 
import numpy as np
import json
import time
import matplotlib.pyplot as plt
from collections import Counter
from MOFENC.mol_builder import (
    MolBuilder,
    build_motif_vocab_json,
    SmilesDataset,
    has_motif_edge,
    normalize_group
)
from MOFENC.HierAE import HierAE
from MOFENC.optimizers import create_optimizer

def save_model(params, path):
    with open(path, "wb") as f:
        f.write(serialization.to_bytes(params))


def load_model(params, path):
    with open(path, "rb") as f:
        params = serialization.from_bytes(params, f.read())
    return params


def save_checkpoint(params, opt_state, path):
    checkpoint = {
        "params": params,
        "opt_state": opt_state
    }

    with open(path, "wb") as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(path):
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)

    return checkpoint["params"], checkpoint["opt_state"]


class DatasetSubset:
    """
    Lazy dataset subset.

    Stores only integer indices and does not materialize all samples.
    This avoids building train/val/test arrays during initialization, so each
    sample is only built when iter_gpu_batches actually requests it.
    """
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[int(self.indices[idx])]


def split_dataset(dataset, train_frac=0.8, val_frac=0.1, seed=0):
    n = len(dataset)
    indices = np.arange(n)

    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (
        DatasetSubset(dataset, train_idx),
        DatasetSubset(dataset, val_idx),
        DatasetSubset(dataset, test_idx),
    )


def split_dataset_by_molecule(dataset, seed=42):
    """Keep each molecule in the same encoder partition as corpora expand."""
    import hashlib
    from MOFSEG.chemistry import canonical_linker
    source = getattr(dataset, "source_entries", None)
    if source is None or len(source) != len(dataset):
        raise ValueError("Stable encoder splitting requires retained source records")
    parts, seen = {"train": [], "validation": [], "test": []}, set()
    for index, row in enumerate(source):
        key = canonical_linker(row["standardized_smiles"])
        if key in seen:
            raise ValueError("Controlled encoder splitting requires unique canonical molecules")
        seen.add(key)
        value = int.from_bytes(hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "big") / 2**64
        part = "train" if value < .8 else "validation" if value < .9 else "test"
        parts[part].append(index)
    if not all(parts.values()):
        raise ValueError("An encoder partition is empty under the stable molecule split")
    return tuple(DatasetSubset(dataset, parts[key]) for key in ("train", "validation", "test"))


def filter_rare_motif_entries(smiles_list, min_count=20):
    motif_counter = Counter()

    # count normalized motif names over the raw entries
    for entry in smiles_list:
        for group_name in entry["groups"].keys():
            motif_counter[normalize_group(group_name)] += 1

    rare_motifs = {
        motif for motif, count in motif_counter.items()
        if count < min_count
    }

    filtered = []
    for entry in smiles_list:
        motifs_in_entry = {
            normalize_group(group_name)
            for group_name in entry["groups"].keys()
        }

        if any(m in rare_motifs for m in motifs_in_entry):
            continue

        filtered.append(entry)

    print(f"Rare motifs (<{min_count} occurrences): {len(rare_motifs)}")
    print(f"Entries filtered: {len(smiles_list)} -> {len(filtered)}")

    return filtered, rare_motifs


def resolve_motif_vocabulary(smiles_list, fixed=None):
    observed = build_motif_vocab_json(smiles_list)
    if fixed is None:
        return observed
    vocab = dict(fixed)
    if (vocab.get("<PAD>") != 0 or set(vocab.values()) != set(range(len(vocab)))
            or not set(observed) <= set(vocab)):
        raise ValueError("Fixed motif vocabulary must be contiguous, PAD-zero and cover every retained motif")
    return vocab

@partial(jax.jit, static_argnames=("model", "optimizer"))
def train_step(
    model,
    params,
    opt_state,
    batch,
    optimizer,
    rng,
    gamma_type=0.01,
    gamma_pair=0.01,
    gamma_charge=0.1,
    l2_weight=1e-6,
):
    rng, dropout_key, latent_key = jax.random.split(rng, 3)

    def loss_fn(p):
        metrics = model.apply(
            p,
            batch,
            method=model.loss,
            train=True,
            rngs={"dropout": dropout_key, "latent": latent_key},
        )

        loss_recon = (
            metrics["loss_type"] * gamma_type
            + metrics["loss_pair"] * gamma_pair
            + metrics["loss_bond"] * gamma_pair
        )

        loss_total = loss_recon + gamma_charge * metrics["loss_charge"]

        return loss_total, metrics

    (loss, metrics), grads = jax.value_and_grad(
        loss_fn,
        has_aux=True
    )(params)

    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    grad_norm = optax.global_norm(grads)

    metrics = {
        **metrics,
        "grad_norm": grad_norm,
    }

    return params, opt_state, metrics, rng
@partial(jax.jit, static_argnames=("model",))
def eval_step(model, params, batch):
    outputs = model.apply(
        params,
        batch,
        method=model.loss
    )
    return outputs


def evaluate_model_streaming_gpu(model, params, dataset, batch_size, device=None):
    """
    Evaluate by allocating one GPU batch at a time.
    """
    epoch_losses = {
        "loss_total": [],
        "loss_recon": [],
        "loss_type": [],
        "loss_pair": [],
        "loss_bond": [],
        "loss_charge": [],
    }

    for batch in iter_gpu_batches(
        dataset,
        batch_size=batch_size,
        drop_last=True,
        device=device,
    ):
        metrics = eval_step(model, params, batch)

        for k in epoch_losses:
            epoch_losses[k].append(float(metrics[k]))

    if len(epoch_losses["loss_total"]) == 0:
        return {k: float("nan") for k in epoch_losses}

    return {k: float(np.mean(v)) for k, v in epoch_losses.items()}


def evaluate_model(model, params, dataset, batch_size, device=None):
    return evaluate_model_streaming_gpu(
        model=model,
        params=params,
        dataset=dataset,
        batch_size=batch_size,
        device=device,
    )


def evaluate_model_from_batches(model, params, batches):
    """
    Compatibility wrapper. Prefer evaluate_model_streaming_gpu for large datasets.
    """
    epoch_losses = {
        "loss_total": [],
        "loss_recon": [],
        "loss_type": [],
        "loss_pair": [],
        "loss_bond": [],
        "loss_charge": [],
    }

    for batch in batches:
        metrics = eval_step(model, params, batch)

        for k in epoch_losses:
            epoch_losses[k].append(float(metrics[k]))

    return {
        k: float(np.mean(v)) for k, v in epoch_losses.items()
    }

def _plot_losses(loss_history, keys, title, ylabel, save_path, log_scale=False):
    plt.figure(figsize=(10, 6))
    for key in keys:
        plt.plot(loss_history[key], label=key.split("_", 1)[1])
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc="upper right")
    plt.grid(True, which="both" if log_scale else "major")
    if log_scale:
        plt.yscale("log")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_loss_plot(loss_history, save_dir):
    train_keys = ["train_total", "train_recon", "train_type", "train_pair", "train_bond", "train_charge"]
    val_keys   = ["val_total",   "val_recon",   "val_type",   "val_pair",   "val_bond",   "val_charge"]

    _plot_losses(loss_history, train_keys, "Training Loss",   "Loss", os.path.join(save_dir, "train_loss.png"))
    _plot_losses(loss_history, val_keys,   "Validation Loss", "Loss", os.path.join(save_dir, "val_loss.png"))
    _plot_losses(loss_history, train_keys, "Training Loss (log)",   "Loss (log)", os.path.join(save_dir, "train_loss_log.png"), log_scale=True)
    _plot_losses(loss_history, val_keys,   "Validation Loss (log)", "Loss (log)", os.path.join(save_dir, "val_loss_log.png"),   log_scale=True)

def build_model_config(model):
    return {
        "motif_vocab": model.motif_vocab,

        "atom_dim": model.atom_dim,
        "motif_dim": model.motif_dim,
        "latent_dim": model.latent_dim,

        "atom_embed_dim": model.atom_embed_dim,
        "motif_embed_dim": model.motif_embed_dim,

        "atom_layers": model.atom_layers,
        "motif_layers": model.motif_layers,

        "dropout": getattr(model, "dropout", 0.0),
        "atom_extra": getattr(model, "atom_extra", 0),
        "bond_extra": getattr(model, "bond_extra", 0),
        "mpn_attention": getattr(model, "mpn_attention", False),
        "atom_mpn_attention": getattr(model, "atom_mpn_attention", False),
        "motif_mpn_attention": getattr(model, "motif_mpn_attention", False),
        "atom_pool_multihead": getattr(model, "atom_pool_multihead", False),
        "motif_pool_multihead": getattr(model, "motif_pool_multihead", False),
        "context_pool_attention": getattr(model, "context_pool_attention", False),
        "atom_mpn_attention_heads": getattr(model, "atom_mpn_attention_heads", 0),
        "motif_mpn_attention_heads": getattr(model, "motif_mpn_attention_heads", 0),
        "atom_pool_attention_heads": getattr(model, "atom_pool_attention_heads", 0),
        "motif_pool_attention_heads": getattr(model, "motif_pool_attention_heads", 0),
        "context_pool_attention_heads": getattr(model, "context_pool_attention_heads", 0),
        "attention_heads": getattr(model, "attention_heads", 1),
        "include_global_mean_pools": getattr(model, "include_global_mean_pools", True),
        "use_motif_edge_features": getattr(model, "use_motif_edge_features", True),
        "motif_multigraph": getattr(model, "motif_multigraph", False),
        "bond_nodes": getattr(model, "bond_nodes", False),
        # Per-column gates over the optional atom/bond feature blocks. Empty for
        # every hand-written experiment (each sizes atom_extra/bond_extra to
        # exactly the features it wants); the "general" experiment instead ships
        # one superset dataset and gates blocks off per trial, so the mask is the
        # only record of which features that trial actually consumed.
        "atom_extra_mask": list(getattr(model, "atom_extra_mask", ()) or ()),
        "bond_extra_mask": list(getattr(model, "bond_extra_mask", ()) or ()),
        # Decoder-side flags. Needed to rebuild the FULL param tree (best_model.msgpack
        # is saved from a model.init(method=model.loss) tree, so a loader must know
        # these to match structure). latent_append is serialised as a list for JSON.
        "decode_from_z": getattr(model, "decode_from_z", False),
        "decode_full_context": getattr(model, "decode_full_context", False),
        "predict_bond_type": getattr(model, "predict_bond_type", False),
        "variational": getattr(model, "variational", False),
        "latent_append": list(getattr(model, "latent_append", ("total_charge",))),
        "allow_observed_property_conditioning": getattr(
            model, "allow_observed_property_conditioning", False
        ),
    }

def train_model(
    model,
    params,
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size,
    epochs,
    optimizer,
    gamma_type=1.0,
    gamma_pair=1.0,
    gamma_charge=1.0,
    save_dir="checkpoints"
):

    os.makedirs(save_dir, exist_ok=True)

    loss_history = {
            "train_total": [],
            "train_recon": [],
            "train_type": [],
            "train_pair": [],
            "train_bond": [],
            "train_charge": [],

            "val_total": [],
            "val_recon": [],
            "val_type": [],
            "val_pair": [],
            "val_bond": [],
            "val_charge": [],
        }

    config = build_model_config(model)
    config["batch_size"] = batch_size
    config["epochs"] = epochs
    config["gamma_type"] = gamma_type
    config["gamma_pair"] = gamma_pair
    config["gamma_charge"] = gamma_charge

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    opt_state = optimizer.init(params)
    best_loss = np.inf
    best_params = jax.tree_util.tree_map(lambda x: x.copy(), params)

    device = jax.devices()[0]

    n_train_batches = len(train_dataset) // batch_size
    n_val_batches = len(val_dataset) // batch_size
    n_test_batches = len(test_dataset) // batch_size

    print(f"Train batches streamed to device: {n_train_batches}")
    print(f"Val batches streamed to device: {n_val_batches}")
    print(f"Test batches streamed to device: {n_test_batches}")

    rng = jax.random.PRNGKey(0)

    for epoch in range(epochs):
        epoch_start = time.time()

        epoch_losses = {
            "loss_total": [],
            "loss_recon": [],
            "loss_type": [],
            "loss_pair": [],
            "loss_bond": [],
            "loss_charge": [],
            "grad_norm": [],
        }

        train_indices = np.random.permutation(len(train_dataset))

        for batch in iter_gpu_batches(
            train_dataset,
            batch_size=batch_size,
            indices=train_indices,
            drop_last=True,
            device=device,
        ):
            params, opt_state, metrics, rng = train_step(
                model,
                params,
                opt_state,
                batch,
                optimizer,
                rng,
                gamma_type,
                gamma_pair,
                gamma_charge,
            )

            for k in epoch_losses:
                epoch_losses[k].append(float(metrics[k]))

        val_metrics = evaluate_model_streaming_gpu(
            model=model,
            params=params,
            dataset=val_dataset,
            batch_size=batch_size,
            device=device,
        )

        epoch_time = time.time() - epoch_start
        train_total = float(np.mean(epoch_losses["loss_total"]))
        val_total = val_metrics["loss_total"]

        print(
            f"epoch {epoch:03d} | "
            f"time {epoch_time:.2f}s | "
            f"train_total {train_total:.4f} | "
            f"train_recon {np.mean(epoch_losses['loss_recon']):.4f} | "
            f"train_type {np.mean(epoch_losses['loss_type']):.4f} | "
            f"train_pair {np.mean(epoch_losses['loss_pair']):.4f} | "
            f"train_bond {np.mean(epoch_losses['loss_bond']):.4f} | "
            f"train_charge {np.mean(epoch_losses['loss_charge']):.4f} | "
            f"val_total {val_metrics['loss_total']:.4f} | "
            f"val_recon {val_metrics['loss_recon']:.4f} | "
            f"val_type {val_metrics['loss_type']:.4f} | "
            f"val_pair {val_metrics['loss_pair']:.4f} | "
            f"val_bond {val_metrics['loss_bond']:.4f} | "
            f"val_charge {val_metrics['loss_charge']:.4f} | "
            f"grad {np.mean(epoch_losses['grad_norm']):.4f}"
        )

        loss_history["train_total"].append(train_total)
        loss_history["train_recon"].append(np.mean(epoch_losses["loss_recon"]))
        loss_history["train_type"].append(np.mean(epoch_losses["loss_type"]))
        loss_history["train_pair"].append(np.mean(epoch_losses["loss_pair"]))
        loss_history["train_bond"].append(np.mean(epoch_losses["loss_bond"]))
        loss_history["train_charge"].append(np.mean(epoch_losses["loss_charge"]))

        loss_history["val_total"].append(val_metrics["loss_total"])
        loss_history["val_recon"].append(val_metrics["loss_recon"])
        loss_history["val_type"].append(val_metrics["loss_type"])
        loss_history["val_pair"].append(val_metrics["loss_pair"])
        loss_history["val_bond"].append(val_metrics["loss_bond"])
        loss_history["val_charge"].append(val_metrics["loss_charge"])

        with open(os.path.join(save_dir, "loss_history.json"), "w") as f:
            json.dump(loss_history, f, indent=2)

        save_loss_plot(loss_history, save_dir)

        if val_total < best_loss:
            best_loss = val_total
            best_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
            save_model(best_params, f"{save_dir}/best_model.msgpack")
            print(f"Saved best model (best val loss={best_loss:.4f})")

    save_checkpoint(params, opt_state, f"{save_dir}/last.ckpt")

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    save_model(best_params, f"{save_dir}/best_model.msgpack")
    print(f"Saved best model (best val loss={best_loss:.4f})")

    best_params = load_model(best_params, f"{save_dir}/best_model.msgpack")

    final_val_metrics = evaluate_model_streaming_gpu(
        model=model,
        params=best_params,
        dataset=val_dataset,
        batch_size=batch_size,
        device=device,
    )

    final_test_metrics = evaluate_model_streaming_gpu(
        model=model,
        params=best_params,
        dataset=test_dataset,
        batch_size=batch_size,
        device=device,
    )

    print("\nFinal validation losses:")
    print("------------------------")
    print(f"total  : {final_val_metrics['loss_total']:.6f}")
    print(f"recon  : {final_val_metrics['loss_recon']:.6f}")
    print(f"type   : {final_val_metrics['loss_type']:.6f}")
    print(f"pair   : {final_val_metrics['loss_pair']:.6f}")
    print(f"bond   : {final_val_metrics['loss_bond']:.6f}")
    print(f"charge : {final_val_metrics['loss_charge']:.6f}")

    print("\nFinal test losses:")
    print("------------------")
    print(f"total  : {final_test_metrics['loss_total']:.6f}")
    print(f"recon  : {final_test_metrics['loss_recon']:.6f}")
    print(f"type   : {final_test_metrics['loss_type']:.6f}")
    print(f"pair   : {final_test_metrics['loss_pair']:.6f}")
    print(f"bond   : {final_test_metrics['loss_bond']:.6f}")
    print(f"charge : {final_test_metrics['loss_charge']:.6f}")

    return best_params

def get_latents(model, params, batch):
    outputs = model.apply(
        params,
        batch,
        method=model.encode_latents,
    )
    return outputs
     
def collate(batch_list):
    """
    Stack one batch as numpy arrays.

    Keeps batch building on the CPU (numpy releases the GIL, no JAX sync point).
    JAX accepts numpy arrays transparently when the batch is used in a jit-compiled
    step, so no explicit device_put is needed here.
    """
    batch = {}

    for key in batch_list[0]:
        batch[key] = np.stack(
            [np.asarray(item[key]) for item in batch_list],
            axis=0,
        )

    return batch


def iter_gpu_batches(dataset, batch_size, indices=None, drop_last=True, device=None):
    """
    Yield one GPU batch at a time.

    This still allocates batches on GPU, but never stores all GPU batches
    simultaneously.
    """
    n = len(dataset)

    if indices is None:
        indices = np.arange(n)
    else:
        indices = np.asarray(indices)

    n_indices = len(indices)

    if drop_last:
        end = n_indices - batch_size + 1
    else:
        end = n_indices

    for start in range(0, end, batch_size):
        stop = min(start + batch_size, n_indices)

        if drop_last and stop - start < batch_size:
            continue

        batch_list = [
            dataset[int(indices[j])]
            for j in range(start, stop)
        ]

        batch = collate(batch_list)

        if device is not None:
            batch = jax.device_put(batch, device=device)

        yield batch


def make_batches(dataset, batch_size, drop_last=True):
    """
    Compatibility wrapper.

    Do not use this in training for large datasets, because returning a list
    still stores all batches. Kept only so old code does not break.
    """
    return list(iter_gpu_batches(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        device=None,
    ))


def device_put_batches(batches, device=None):
    """
    Compatibility wrapper.

    Avoid this for large datasets. Use iter_gpu_batches(..., device=device)
    instead, so only one batch is on the GPU at a time.
    """
    if device is None:
        device = jax.devices()[0]

    return [jax.device_put(batch, device=device) for batch in batches]

def load_processed_dataset(path):
    with open(path) as f:
        data = json.load(f)

    filtered = []

    for entry in data:
        n_groups = len(entry["groups"])

        if n_groups < 1:
            continue

        # allow true single-motif molecules
        if n_groups == 1:
            filtered.append(entry)
            continue

        # for multi-motif molecules, require at least one motif edge
        if has_motif_edge(entry):
            filtered.append(entry)

    print("dataset size:", len(filtered))
    return filtered

def inspect_step_masks(dataset, name="dataset", max_show=10):
    backing = getattr(dataset, "dataset", None)
    indices = getattr(dataset, "indices", None)
    raw_items = getattr(backing, "data", None)
    if (
        indices is not None
        and raw_items
        and len(raw_items) > 0
        and not isinstance(raw_items[0], dict)
        and hasattr(raw_items[0], "T")
    ):
        # Avoid materializing large fixed-padding arrays just to inspect the
        # number of decoding steps in a compact, lazily padded dataset.
        step_counts = [int(raw_items[int(i)].T) for i in indices]
    else:
        step_counts = [int(np.sum(item["step_mask"])) for item in dataset]

    print(f"{name} step-mask stats:")
    print(f"  size      : {len(step_counts)}")
    print(f"  min steps : {np.min(step_counts)}")
    print(f"  max steps : {np.max(step_counts)}")
    print(f"  mean steps: {np.mean(step_counts):.4f}")
    print(f"  zero-step : {np.sum(np.array(step_counts) == 0)}")

    print(f"  first {max_show} step counts: {step_counts[:max_show]}")

def initialize_training(
    dataset_path,
    save_dir,
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-5,
    epochs=10,
    model_config=None,
    seed=0,
    min_motif_count=20,
    atom_feat_cache=None,
    with_fingerprint=False,
    atom_feat_dim=None,
    bond_extra_feats=False,
    simg_bond_feat_cache=None,
    fixed_motif_vocab=None,
    stable_molecule_split=False,
    retain_source_entries=True,
    precompute_padded=True,
    compact_intermediates=False,
):


    smiles_list = load_processed_dataset(dataset_path)

    smiles_list, rare_motifs = filter_rare_motif_entries(smiles_list, min_count=min_motif_count)

    motif_vocab = resolve_motif_vocabulary(smiles_list, fixed_motif_vocab)

    print("Motif vocab size:", len(motif_vocab))
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "motif_vocab.json"), "w") as f:
        json.dump(motif_vocab, f, indent=2)

    # Builder + dataset

    builder = MolBuilder(
        motif_vocab=motif_vocab,
        atom_feat_cache=atom_feat_cache,
        with_fingerprint=with_fingerprint,
        atom_feat_dim=atom_feat_dim,
        bond_extra_feats=bond_extra_feats,
        simg_bond_feat_cache=simg_bond_feat_cache,
        motif_multigraph=bool(model_config and model_config.get("motif_multigraph", False)),
    )

    dataset = SmilesDataset(
        smiles_list,
        builder,
        retain_source_entries=retain_source_entries,
        precompute_padded=precompute_padded,
        compact_intermediates=compact_intermediates,
    )

    print("Dataset size:", len(dataset))

    if stable_molecule_split:
        train_dataset, val_dataset, test_dataset = split_dataset_by_molecule(dataset, seed=seed)
    else:
        train_dataset, val_dataset, test_dataset = split_dataset(
            dataset, train_frac=0.8, val_frac=0.1, seed=seed)
    inspect_step_masks(train_dataset, "train")
    inspect_step_masks(val_dataset, "val")
    inspect_step_masks(test_dataset, "test")

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))

    # Default model config
    
    if model_config is None:
        model_config = dict(
            atom_dim=128,
            motif_dim=256,
            latent_dim=128,
            atom_embed_dim=64,
            motif_embed_dim=128,
            atom_layers=3,
            motif_layers=2,
        )
    # inject motif vocab
    model_config = {
        **model_config,
        "motif_vocab": len(motif_vocab)
    }

    # Build batch for init
    
    samples = [train_dataset[i] for i in range(batch_size)]
    batch = collate(samples)
    # init runs the forward with concrete (untraced) inputs, so numpy stays
    # numpy and `.at[...]` updates fail. Promote to jax arrays for init only;
    # the jitted training step abstracts numpy inputs to tracers on its own.
    batch = jax.tree_util.tree_map(jnp.asarray, batch)

    # Initialize model
    
    model = HierAE(**model_config)

    rng = jax.random.PRNGKey(seed)

    params = model.init(
        rng,
        batch,
        method=model.loss
    )

    print("Model initialized")
    print("Motif vocab size:", len(motif_vocab))

    
    # Optimizer
    

    optimizer = create_optimizer(
    
    lr=lr,
    warmup_steps=1000,
    decay_steps=30000,
    end_lr_scale=0.05,
    clip_norm=None,
    weight_decay=weight_decay,
    b1=0.9,
    b2=0.99,
    eps=1e-8,
    type="ADAM",
    schedule_type="polynomial",
    power=1,
    nesterov=True,
    parameter_block_norm=False,
)

    
    # Save config
    

    
    config = {
        "dataset_path": dataset_path,
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "model_config": model_config,
        "motif_vocab_size": len(motif_vocab),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }


    return model, params, optimizer, train_dataset, val_dataset, test_dataset, batch_size, epochs
