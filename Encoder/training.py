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
from collections import Counter, deque
from collections.abc import Mapping
from pathlib import Path
from Encoder.mol_builder import (
    MolBuilder,
    build_motif_vocab_json,
    SmilesDataset,
    has_motif_edge,
    normalize_group
)
from Encoder.HierAE import BatchPadding, HierAE, build_batch
from Encoder.optimizers import create_optimizer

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

    @property
    def padding(self):
        return getattr(self.dataset, "padding", None)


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

def weighted_loss_metrics(metrics, gamma_type, gamma_pair, gamma_charge):
    """Apply the configured weights to both optimization and reporting."""
    loss_recon = (
        metrics["loss_type"] * gamma_type
        + metrics["loss_pair"] * gamma_pair
    )
    loss_total = loss_recon + gamma_charge * metrics["loss_charge"]
    return {
        **metrics,
        "loss_recon": loss_recon,
        "loss_total": loss_total,
    }


@partial(
    jax.jit,
    static_argnames=("model", "optimizer"),
    donate_argnums=(1, 2),
)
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

        metrics = weighted_loss_metrics(
            metrics,
            gamma_type=gamma_type,
            gamma_pair=gamma_pair,
            gamma_charge=gamma_charge,
        )

        return metrics["loss_total"], metrics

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
def eval_step(
    model,
    params,
    batch,
    gamma_type=1.0,
    gamma_pair=1.0,
    gamma_charge=1.0,
):
    metrics = model.apply(
        params,
        batch,
        method=model.loss
    )
    return weighted_loss_metrics(
        metrics,
        gamma_type=gamma_type,
        gamma_pair=gamma_pair,
        gamma_charge=gamma_charge,
    )


class DeviceMetricAccumulator:
    """Bounded asynchronous metric collection with infrequent host syncs."""

    def __init__(self, keys, sync_interval=512):
        self.keys = tuple(keys)
        self.sync_interval = max(1, int(sync_interval))
        self.rows = []
        self.host_sums = {key: 0.0 for key in self.keys}
        self.count = 0

    def add(self, metrics):
        self.rows.append(metrics)
        if len(self.rows) >= self.sync_interval:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        chunk_values = {
            key: jnp.stack([row[key] for row in self.rows])
            for key in self.keys
        }
        chunk_values = jax.device_get(chunk_values)
        for key, values in chunk_values.items():
            self.host_sums[key] += float(np.sum(values, dtype=np.float64))
        self.count += len(self.rows)
        self.rows.clear()

    def mean(self):
        self.flush()
        if self.count == 0:
            return {key: float("nan") for key in self.keys}
        return {
            key: self.host_sums[key] / self.count
            for key in self.keys
        }


def mean_device_metrics(metric_rows, keys):
    accumulator = DeviceMetricAccumulator(keys, sync_interval=len(metric_rows) or 1)
    for row in metric_rows:
        accumulator.add(row)
    return accumulator.mean()


def evaluate_model_streaming_gpu(
    model,
    params,
    dataset,
    batch_size,
    device=None,
    gamma_type=1.0,
    gamma_pair=1.0,
    gamma_charge=1.0,
):
    """
    Evaluate by allocating one GPU batch at a time.
    """
    metric_keys = (
        "loss_total",
        "loss_recon",
        "loss_type",
        "loss_pair",
        "loss_charge",
    )
    metric_accumulator = DeviceMetricAccumulator(metric_keys)

    for batch in iter_gpu_batches(
        dataset,
        batch_size=batch_size,
        drop_last=True,
        device=device,
    ):
        metric_accumulator.add(
            eval_step(
                model,
                params,
                batch,
                gamma_type=gamma_type,
                gamma_pair=gamma_pair,
                gamma_charge=gamma_charge,
            )
        )

    return metric_accumulator.mean()


def evaluate_model(
    model,
    params,
    dataset,
    batch_size,
    device=None,
    gamma_type=1.0,
    gamma_pair=1.0,
    gamma_charge=1.0,
):
    return evaluate_model_streaming_gpu(
        model=model,
        params=params,
        dataset=dataset,
        batch_size=batch_size,
        device=device,
        gamma_type=gamma_type,
        gamma_pair=gamma_pair,
        gamma_charge=gamma_charge,
    )


def evaluate_model_from_batches(
    model,
    params,
    batches,
    gamma_type=1.0,
    gamma_pair=1.0,
    gamma_charge=1.0,
):
    """
    Compatibility wrapper. Prefer evaluate_model_streaming_gpu for large datasets.
    """
    metric_keys = (
        "loss_total",
        "loss_recon",
        "loss_type",
        "loss_pair",
        "loss_charge",
    )
    metric_accumulator = DeviceMetricAccumulator(metric_keys)

    for batch in batches:
        metric_accumulator.add(
            eval_step(
                model,
                params,
                batch,
                gamma_type=gamma_type,
                gamma_pair=gamma_pair,
                gamma_charge=gamma_charge,
            )
        )

    return metric_accumulator.mean()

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
    train_keys = ["train_total", "train_recon", "train_type", "train_pair", "train_charge"]
    val_keys   = ["val_total",   "val_recon",   "val_type",   "val_pair",   "val_charge"]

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
        "latent_head_layers": model.latent_head_layers,
        "variational": model.variational,
        "latent_append": list(model.latent_append),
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
    save_dir="checkpoints",
    plot_every=0,
):

    os.makedirs(save_dir, exist_ok=True)

    loss_history = {
            "train_total": [],
            "train_recon": [],
            "train_type": [],
            "train_pair": [],
            "train_charge": [],

            "val_total": [],
            "val_recon": [],
            "val_type": [],
            "val_pair": [],
            "val_charge": [],
        }

    config = build_model_config(model)
    config["batch_size"] = batch_size
    config["epochs"] = epochs
    config["gamma_type"] = gamma_type
    config["gamma_pair"] = gamma_pair
    config["gamma_charge"] = gamma_charge
    config["plot_every"] = int(plot_every)
    padding = getattr(train_dataset, "padding", None)
    if padding is not None:
        config["batch_padding"] = padding.to_dict()

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    opt_state = optimizer.init(params)
    best_loss = np.inf
    best_path = os.path.join(save_dir, "best_model.msgpack")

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

        metric_keys = (
            "loss_total",
            "loss_recon",
            "loss_type",
            "loss_pair",
            "loss_charge",
            "grad_norm",
        )
        metric_accumulator = DeviceMetricAccumulator(metric_keys)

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

            metric_accumulator.add(metrics)

        train_metrics = metric_accumulator.mean()

        val_metrics = evaluate_model_streaming_gpu(
            model=model,
            params=params,
            dataset=val_dataset,
            batch_size=batch_size,
            device=device,
            gamma_type=gamma_type,
            gamma_pair=gamma_pair,
            gamma_charge=gamma_charge,
        )

        epoch_time = time.time() - epoch_start
        train_total = train_metrics["loss_total"]
        val_total = val_metrics["loss_total"]

        print(
            f"epoch {epoch:03d} | "
            f"time {epoch_time:.2f}s | "
            f"train_total {train_total:.4f} | "
            f"train_recon {train_metrics['loss_recon']:.4f} | "
            f"train_type {train_metrics['loss_type']:.4f} | "
            f"train_pair {train_metrics['loss_pair']:.4f} | "
            f"train_charge {train_metrics['loss_charge']:.4f} | "
            f"val_total {val_metrics['loss_total']:.4f} | "
            f"val_recon {val_metrics['loss_recon']:.4f} | "
            f"val_type {val_metrics['loss_type']:.4f} | "
            f"val_pair {val_metrics['loss_pair']:.4f} | "
            f"val_charge {val_metrics['loss_charge']:.4f} | "
            f"grad {train_metrics['grad_norm']:.4f}"
        )

        loss_history["train_total"].append(train_total)
        loss_history["train_recon"].append(train_metrics["loss_recon"])
        loss_history["train_type"].append(train_metrics["loss_type"])
        loss_history["train_pair"].append(train_metrics["loss_pair"])
        loss_history["train_charge"].append(train_metrics["loss_charge"])

        loss_history["val_total"].append(val_metrics["loss_total"])
        loss_history["val_recon"].append(val_metrics["loss_recon"])
        loss_history["val_type"].append(val_metrics["loss_type"])
        loss_history["val_pair"].append(val_metrics["loss_pair"])
        loss_history["val_charge"].append(val_metrics["loss_charge"])

        with open(os.path.join(save_dir, "loss_history.json"), "w") as f:
            json.dump(loss_history, f, indent=2)

        if plot_every and (epoch + 1) % int(plot_every) == 0:
            save_loss_plot(loss_history, save_dir)

        if val_total < best_loss:
            best_loss = val_total
            save_model(params, best_path)
            print(f"Saved best model (best val loss={best_loss:.4f})")

    save_checkpoint(params, opt_state, f"{save_dir}/last.ckpt")

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    save_loss_plot(loss_history, save_dir)

    if not os.path.exists(best_path):
        raise RuntimeError("No best encoder checkpoint was produced")
    best_params = load_model(params, best_path)
    print(f"Loaded best model (best val loss={best_loss:.4f})")

    final_val_metrics = evaluate_model_streaming_gpu(
        model=model,
        params=best_params,
        dataset=val_dataset,
        batch_size=batch_size,
        device=device,
        gamma_type=gamma_type,
        gamma_pair=gamma_pair,
        gamma_charge=gamma_charge,
    )

    final_test_metrics = evaluate_model_streaming_gpu(
        model=model,
        params=best_params,
        dataset=test_dataset,
        batch_size=batch_size,
        device=device,
        gamma_type=gamma_type,
        gamma_pair=gamma_pair,
        gamma_charge=gamma_charge,
    )

    print("\nFinal validation losses:")
    print("------------------------")
    print(f"total  : {final_val_metrics['loss_total']:.6f}")
    print(f"recon  : {final_val_metrics['loss_recon']:.6f}")
    print(f"type   : {final_val_metrics['loss_type']:.6f}")
    print(f"pair   : {final_val_metrics['loss_pair']:.6f}")
    print(f"charge : {final_val_metrics['loss_charge']:.6f}")

    print("\nFinal test losses:")
    print("------------------")
    print(f"total  : {final_test_metrics['loss_total']:.6f}")
    print(f"recon  : {final_test_metrics['loss_recon']:.6f}")
    print(f"type   : {final_test_metrics['loss_type']:.6f}")
    print(f"pair   : {final_test_metrics['loss_pair']:.6f}")
    print(f"charge : {final_test_metrics['loss_charge']:.6f}")

    return best_params

def get_latents(model, params, batch):
    outputs = model.apply(
        params,
        batch,
        method=model.encode_latents,
    )
    return outputs
     
def collate(batch_list, padding: BatchPadding | None = None):
    """
    Build one contiguous host batch.

    MolData objects stay unpadded in memory and are padded only here.  Existing
    callers that pass already-padded dictionaries remain supported.
    """
    if not batch_list:
        raise ValueError("Cannot collate an empty encoder batch")

    if isinstance(batch_list[0], Mapping):
        padded = batch_list
    else:
        if padding is None:
            raise ValueError("BatchPadding is required when collating MolData")
        padded = [build_batch(item, padding=padding) for item in batch_list]

    return {
        key: np.ascontiguousarray(
            np.stack([np.asarray(item[key]) for item in padded], axis=0)
        )
        for key in padded[0]
    }


def _prefetch(iterator, size):
    if size <= 0:
        yield from iterator
        return

    queue = deque()
    for _ in range(size):
        try:
            queue.append(next(iterator))
        except StopIteration:
            break

    while queue:
        yield queue.popleft()
        try:
            queue.append(next(iterator))
        except StopIteration:
            pass


def iter_gpu_batches(
    dataset,
    batch_size,
    indices=None,
    drop_last=True,
    device=None,
    prefetch_size=2,
):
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

    padding = getattr(dataset, "padding", None)

    def placed_batches():
        for start in range(0, end, batch_size):
            stop = min(start + batch_size, n_indices)

            if drop_last and stop - start < batch_size:
                continue

            batch_list = [
                dataset[int(indices[j])]
                for j in range(start, stop)
            ]

            batch = collate(batch_list, padding=padding)

            if device is not None:
                batch = jax.device_put(batch, device=device)

            yield batch

    yield from _prefetch(iter(placed_batches()), prefetch_size)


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
    step_counts = [
        int(np.sum(item["step_mask"]))
        if isinstance(item, Mapping)
        else int(item.T)
        for item in dataset
    ]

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
    use_preprocessing_cache=True,
    debug_visualizations=0,
):


    smiles_list = load_processed_dataset(dataset_path)

    smiles_list, rare_motifs = filter_rare_motif_entries(smiles_list, min_count=min_motif_count)

    motif_vocab = build_motif_vocab_json(
        smiles_list,
    )

    print("Motif vocab size:", len(motif_vocab))
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "motif_vocab.json"), "w") as f:
        json.dump(motif_vocab, f, indent=2)

    # Builder + dataset

    builder = MolBuilder(
        motif_vocab=motif_vocab
    )

    dataset_file = Path(dataset_path).resolve()
    dataset_stat = dataset_file.stat()
    cache_metadata = {
        "dataset_path": str(dataset_file),
        "dataset_size_bytes": int(dataset_stat.st_size),
        "dataset_mtime_ns": int(dataset_stat.st_mtime_ns),
        "min_motif_count": int(min_motif_count),
    }
    cache_path = (
        Path(save_dir) / "validated_moldata.pkl"
        if use_preprocessing_cache
        else None
    )

    dataset = SmilesDataset(
        smiles_list,
        builder,
        cache_path=cache_path,
        cache_metadata=cache_metadata,
        debug_visualizations=debug_visualizations,
    )

    print("Dataset size:", len(dataset))

    train_dataset, val_dataset, test_dataset = split_dataset(
        dataset,
        train_frac=0.8,
        val_frac=0.1,
        seed=seed,
    )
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
    batch = collate(samples, padding=dataset.padding)
    # collate() intentionally keeps batches as NumPy arrays on the host so the
    # prefetch path does not allocate every queued batch through JAX.  Model
    # initialization, however, executes HierAE.loss directly and therefore
    # requires JAX arrays for indexed updates such as ``array.at[...].set``.
    # This restores the placement performed by the old JAX-based collate()
    # without changing the optimized training-batch path.
    batch = jax.device_put(batch)
    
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
        "batch_padding": dataset.padding.to_dict(),
        "preprocessing_cache": str(cache_path) if cache_path is not None else None,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }


    return model, params, optimizer, train_dataset, val_dataset, test_dataset, batch_size, epochs
