import jax
import optax
import jax.numpy as jnp
from functools import partial
import pickle
from flax import serialization
import os
import numpy as np
import json
import time
import matplotlib.pyplot as plt

from Encoder.AtomAE.atom_mol_builder import AtomMolBuilder, AtomSmilesDataset
from Encoder.AtomAE.AE import AtomOnlyAE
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


@partial(jax.jit, static_argnames=("model", "optimizer"))
def train_step(
    model,
    params,
    opt_state,
    batch,
    optimizer,
    rng,
    gamma_type=1.0,
    gamma_attach=1.0,
    gamma_bond=1.0,
    gamma_charge=1.0,
):
    rng, dropout_key = jax.random.split(rng)

    def loss_fn(p):
        metrics = model.apply(
            p,
            batch,
            method=model.loss,
            train=True,
            rngs={"dropout": dropout_key},
        )

        loss_recon = (
            metrics["loss_type"] * gamma_type
            + metrics["loss_attach"] * gamma_attach
            + metrics["loss_bond"] * gamma_bond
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
    return model.apply(
        params,
        batch,
        method=model.loss
    )


def evaluate_model(model, params, dataset, batch_size, device=None):
    return evaluate_model_streaming_gpu(
        model=model,
        params=params,
        dataset=dataset,
        batch_size=batch_size,
        device=device,
    )


def evaluate_model_streaming_gpu(model, params, dataset, batch_size, device=None):
    """
    Evaluate by allocating one GPU batch at a time.
    """
    epoch_losses = {
        "loss_total": [],
        "loss_recon": [],
        "loss_type": [],
        "loss_attach": [],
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


def save_loss_plot(loss_history, save_dir):
    # ---------- TRAIN PLOT ----------
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history["train_total"], label="total")
    plt.plot(loss_history["train_recon"], label="recon")
    plt.plot(loss_history["train_type"], label="type")
    plt.plot(loss_history["train_attach"], label="attach")
    plt.plot(loss_history["train_bond"], label="bond")
    plt.plot(loss_history["train_charge"], label="charge")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "train_loss.png"))
    plt.close()

    # ---------- VALIDATION PLOT ----------
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history["val_total"], label="total")
    plt.plot(loss_history["val_recon"], label="recon")
    plt.plot(loss_history["val_type"], label="type")
    plt.plot(loss_history["val_attach"], label="attach")
    plt.plot(loss_history["val_bond"], label="bond")
    plt.plot(loss_history["val_charge"], label="charge")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "val_loss.png"))
    plt.close()


def build_model_config(model):
    return {
        "atom_vocab": model.atom_vocab,
        "atom_dim": model.atom_dim,
        "latent_dim": model.latent_dim,
        "atom_embed_dim": model.atom_embed_dim,
        "atom_layers": model.atom_layers,
    }


def collate(batch_list):
    """
    Stack one batch as JAX arrays.

    Called inside iter_gpu_batches(), so only this single batch is allocated
    through JAX at a time.
    """
    batch = {}

    for key in batch_list[0]:
        batch[key] = jnp.stack(
            [jnp.asarray(item[key]) for item in batch_list],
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


def load_smiles_dataset(path):
    """
    Load the raw dataset.

    Supports:
      - .smi / .txt / .smiles : one SMILES per line
      - .json                 : list[str] or list[dict]
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in [".smi", ".txt", ".smiles"]:
        items = []
        with open(path) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                # allow "SMILES name" format by taking first token
                items.append(s.split()[0])
        print("dataset size:", len(items))
        return items

    if ext == ".json":
        with open(path) as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list")

        filtered = []
        for item in data:
            if isinstance(item, str):
                filtered.append(item)
            elif isinstance(item, dict):
                if any(k in item for k in ("smiles", "standardized_smiles", "original_smiles")):
                    filtered.append(item)
        print("dataset size:", len(filtered))
        return filtered

    raise ValueError(f"Unsupported dataset extension: {ext}")


def inspect_step_masks(dataset, name="dataset", max_show=10):
    step_counts = [int(np.sum(item["step_mask"])) for item in dataset]

    print(f"{name} step-mask stats:")
    print(f"  size      : {len(step_counts)}")
    print(f"  min steps : {np.min(step_counts)}")
    print(f"  max steps : {np.max(step_counts)}")
    print(f"  mean steps: {np.mean(step_counts):.4f}")
    print(f"  zero-step : {np.sum(np.array(step_counts) == 0)}")
    print(f"  first {max_show} step counts: {step_counts[:max_show]}")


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
    gamma_attach=1.0,
    gamma_bond=1.0,
    gamma_charge=1.0,
    weight_decay=None,
    save_dir="checkpoints_atom",
):
    os.makedirs(save_dir, exist_ok=True)

    loss_history = {
        "train_total": [],
        "train_recon": [],
        "train_type": [],
        "train_attach": [],
        "train_bond": [],
        "train_charge": [],
        "val_total": [],
        "val_recon": [],
        "val_type": [],
        "val_attach": [],
        "val_bond": [],
        "val_charge": [],
    }

    config = build_model_config(model)
    config["batch_size"] = batch_size
    config["epochs"] = epochs
    config["gamma_type"] = gamma_type
    config["gamma_attach"] = gamma_attach
    config["gamma_bond"] = gamma_bond
    config["gamma_charge"] = gamma_charge
    config["weight_decay"] = weight_decay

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
            "loss_attach": [],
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
                gamma_attach,
                gamma_bond,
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
            f"train_attach {np.mean(epoch_losses['loss_attach']):.4f} | "
            f"train_bond {np.mean(epoch_losses['loss_bond']):.4f} | "
            f"train_charge {np.mean(epoch_losses['loss_charge']):.4f} | "
            f"val_total {val_metrics['loss_total']:.4f} | "
            f"val_recon {val_metrics['loss_recon']:.4f} | "
            f"val_type {val_metrics['loss_type']:.4f} | "
            f"val_attach {val_metrics['loss_attach']:.4f} | "
            f"val_bond {val_metrics['loss_bond']:.4f} | "
            f"val_charge {val_metrics['loss_charge']:.4f} | "
            f"grad {np.mean(epoch_losses['grad_norm']):.4f}"
        )

        loss_history["train_total"].append(train_total)
        loss_history["train_recon"].append(np.mean(epoch_losses["loss_recon"]))
        loss_history["train_type"].append(np.mean(epoch_losses["loss_type"]))
        loss_history["train_attach"].append(np.mean(epoch_losses["loss_attach"]))
        loss_history["train_bond"].append(np.mean(epoch_losses["loss_bond"]))
        loss_history["train_charge"].append(np.mean(epoch_losses["loss_charge"]))

        loss_history["val_total"].append(val_metrics["loss_total"])
        loss_history["val_recon"].append(val_metrics["loss_recon"])
        loss_history["val_type"].append(val_metrics["loss_type"])
        loss_history["val_attach"].append(val_metrics["loss_attach"])
        loss_history["val_bond"].append(val_metrics["loss_bond"])
        loss_history["val_charge"].append(val_metrics["loss_charge"])

        if val_total < best_loss:
            best_loss = val_total
            best_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
            save_model(best_params, f"{save_dir}/best_model.msgpack")
            print(f"Saved best model (best val loss={best_loss:.4f})")

    save_checkpoint(params, opt_state, f"{save_dir}/last.ckpt")
    save_loss_plot(loss_history, save_dir)

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)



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
    print(f"attach : {final_val_metrics['loss_attach']:.6f}")
    print(f"bond   : {final_val_metrics['loss_bond']:.6f}")
    print(f"charge : {final_val_metrics['loss_charge']:.6f}")

    print("\nFinal test losses:")
    print("------------------")
    print(f"total  : {final_test_metrics['loss_total']:.6f}")
    print(f"recon  : {final_test_metrics['loss_recon']:.6f}")
    print(f"type   : {final_test_metrics['loss_type']:.6f}")
    print(f"attach : {final_test_metrics['loss_attach']:.6f}")
    print(f"bond   : {final_test_metrics['loss_bond']:.6f}")
    print(f"charge : {final_test_metrics['loss_charge']:.6f}")

    return best_params


def initialize_training(
    dataset_path,
    save_dir,
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-5,
    epochs=10,
    model_config=None,
    seed=0,
):
    # Load the raw SMILES dataset. AtomOnly works on the atom level, so there
    # is no motif vocabulary here at all.
    items = load_smiles_dataset(dataset_path)

    builder = AtomMolBuilder()
    dataset = AtomSmilesDataset(items, builder)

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

    if model_config is None:
        model_config = dict(
            atom_dim=128,
            latent_dim=128,
            atom_embed_dim=64,
            atom_layers=3,
        )

    model_config = {
        **model_config,
        "atom_vocab": 128,
    }

    samples = [train_dataset[i] for i in range(batch_size)]
    batch = collate(samples)

    model = AtomOnlyAE(**model_config)

    rng = jax.random.PRNGKey(seed)
    params = model.init(rng, batch, method=model.loss)

    print("Model initialized")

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
        power=1.0,
        nesterov=True,
        parameter_block_norm=False,
    )

    os.makedirs(save_dir, exist_ok=True)
    config = {
        "dataset_path": dataset_path,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "model_config": model_config,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }
    with open(f"{save_dir}/init_config.json", "w") as f:
        json.dump(config, f, indent=2)

    return model, params, optimizer, train_dataset, val_dataset, test_dataset, batch_size, epochs