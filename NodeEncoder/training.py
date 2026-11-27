import jax
import os
import json
import time
import pickle
from flax import serialization
import optax
import numpy as np
import jax.numpy as jnp 
from collections import deque
from MOFMOD.optimizers import create_optimizer
from NodeEncoder.node_encoder import GraphLatentAutoencoder
from functools import partial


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
        "opt_state": opt_state,
    }
    with open(path, "wb") as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(path):
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    return checkpoint["params"], checkpoint["opt_state"]


def count_batches(dataset, batch_size, drop_last=True):
    if drop_last:
        return len(dataset) // batch_size
    return int(np.ceil(len(dataset) / batch_size))


def collate(batch_list, batch_builder, max_nodes):
    """Build one node batch. Kept as a named wrapper to match atom_training structure."""
    return batch_builder(batch_list, max_nodes)

def build_model_config(model):
    return {
        "atom_in_dim": model.atom_in_dim,
        "coord_out_dim": model.coord_out_dim,
        "hidden_dim": model.hidden_dim,
        "latent_dim": model.latent_dim,
        "atom_layers": model.atom_layers,
        "max_nodes": model.max_nodes,
    }



class DatasetSubset:
    """
    Lazy dataset subset.

    Stores only integer indices. Samples are fetched from the original
    dataset only when a batch requests them. This avoids materializing
    train/val/test datasets during splitting.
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
    collate_fn,
    indices=None,
    drop_last=True,
    device=None,
    prefetch_size=2,
):
    """
    Yield one JAX/GPU batch at a time.

    The batch is still built as JAX arrays by collate_fn and can be placed
    on the selected device, but batches are not stored in a full list.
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

    def placed_batches():
        for start in range(0, end, batch_size):
            stop = min(start + batch_size, n_indices)

            if drop_last and stop - start < batch_size:
                continue

            batch_list = [
                dataset[int(indices[j])]
                for j in range(start, stop)
            ]

            batch = collate_fn(batch_list)

            if device is not None:
                batch = jax.device_put(batch, device=device)

            yield batch

    yield from _prefetch(iter(placed_batches()), prefetch_size)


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


def evaluate_model_streaming_gpu(
    model,
    params,
    dataset,
    batch_size,
    collate_fn,
    device=None,
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=1.0,
):
    """Evaluate by streaming one GPU batch at a time."""
    metric_keys = (
        "loss_total",
        "loss_node",
        "loss_adj",
        "loss_coord",
        "loss_presence",
    )
    metric_accumulator = DeviceMetricAccumulator(metric_keys)

    for batch in iter_gpu_batches(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        drop_last=True,
        device=device,
    ):
        metric_accumulator.add(
            eval_step(
                model,
                params,
                batch,
                node_loss_weight=node_loss_weight,
                adj_loss_weight=adj_loss_weight,
                coord_loss_weight=coord_loss_weight,
                presence_loss_weight=presence_loss_weight,
            )
        )

    return metric_accumulator.mean()


def evaluate_model(
    model,
    params,
    dataset,
    batch_size,
    collate_fn,
    device=None,
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=1.0,
):
    return evaluate_model_streaming_gpu(
        model=model,
        params=params,
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        device=device,
        node_loss_weight=node_loss_weight,
        adj_loss_weight=adj_loss_weight,
        coord_loss_weight=coord_loss_weight,
        presence_loss_weight=presence_loss_weight,
    )


def evaluate_model_from_batches(
    model,
    params,
    batches,
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=1.0,
):
    metric_keys = (
        "loss_total",
        "loss_node",
        "loss_adj",
        "loss_coord",
        "loss_presence",
    )
    metric_accumulator = DeviceMetricAccumulator(metric_keys)

    for batch in batches:
        metric_accumulator.add(
            eval_step(
                model,
                params,
                batch,
                node_loss_weight=node_loss_weight,
                adj_loss_weight=adj_loss_weight,
                coord_loss_weight=coord_loss_weight,
                presence_loss_weight=presence_loss_weight,
            )
        )

    return metric_accumulator.mean()

def compute_loss(
    outputs,
    batch,
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=1.0,
    adj_pos_weight=3.0,
):
    atom_logits = outputs["atom_logits"]
    adj_logits = outputs["adj_logits"]
    coord_logits = outputs["coord_logits"]
    node_presence_logits = outputs["node_presence_logits"]

    node_x = batch["node_x"]
    adj = batch["adj"]
    node_mask = batch["node_mask"]
    coord_target = batch["coord_target"]

    # atom reconstruction loss
    logp = jax.nn.log_softmax(atom_logits, axis=-1)

    node_loss = -jnp.take_along_axis(
        logp,
        node_x[..., None],
        axis=-1
    ).squeeze(-1)

    node_loss = node_loss * node_mask
    node_loss = jnp.sum(node_loss) / jnp.maximum(jnp.sum(node_mask), 1.0)

    # adjacency reconstruction loss
    # positive edge reweighting

    # weighted BCE
    pos_loss = -adj * jax.nn.log_sigmoid(adj_logits) * adj_pos_weight
    neg_loss = -(1.0 - adj) * jax.nn.log_sigmoid(-adj_logits)

    bce_adj = pos_loss + neg_loss

    valid = node_mask[:, :, None] * node_mask[:, None, :]
    upper = jnp.triu(jnp.ones_like(adj[0]), k=1)[None, :, :]
    valid = valid * upper

    adj_loss = jnp.sum(bce_adj * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    # coordination loss
    coord_loss = jnp.mean(
        optax.sigmoid_binary_cross_entropy(coord_logits, coord_target)
    )


    # node presence loss
    
    presence_target = node_mask
    presence_bce = optax.sigmoid_binary_cross_entropy(
        node_presence_logits,
        presence_target
    )
    presence_loss = jnp.mean(presence_bce)

    
    # total loss
    
    loss_total = (
        node_loss_weight * node_loss
        + adj_loss_weight * adj_loss
        + coord_loss_weight * coord_loss
        + presence_loss_weight * presence_loss
    )

    return loss_total, {
        "loss_total": loss_total,
        "loss_node": node_loss,
        "loss_adj": adj_loss,
        "loss_coord": coord_loss,
        "loss_presence": presence_loss,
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
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=0.5,
):
    def loss_fn(p):
        outputs = model.apply(
            p,
            batch,
            deterministic=False,
            rngs={"dropout": rng},
        )
        loss, metrics = compute_loss(
            outputs,
            batch,
            node_loss_weight=node_loss_weight,
            adj_loss_weight=adj_loss_weight,
            coord_loss_weight=coord_loss_weight,
            presence_loss_weight=presence_loss_weight,
        )
        return loss, metrics

    (loss, metrics), grads = jax.value_and_grad(
        loss_fn,
        has_aux=True
    )(params)

    grad_norm = optax.global_norm(grads)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    metrics = {
        "loss_total": loss,
        "loss_node": metrics["loss_node"],
        "loss_adj": metrics["loss_adj"],
        "loss_coord": metrics["loss_coord"],
        "loss_presence": metrics["loss_presence"],
        "grad_norm": grad_norm,
    }

    return params, opt_state, metrics


@partial(jax.jit, static_argnames=("model",))
def eval_step(
    model,
    params,
    batch,
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=1.0,
):
    outputs = model.apply(params, batch, deterministic=True)
    _, metrics = compute_loss(
        outputs,
        batch,
        node_loss_weight=node_loss_weight,
        adj_loss_weight=adj_loss_weight,
        coord_loss_weight=coord_loss_weight,
        presence_loss_weight=presence_loss_weight,
    )
    return metrics
    
def save_loss_plot(loss_history, save_dir):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    for key, values in loss_history["train"].items():
        plt.plot(values, label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_train.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    for key, values in loss_history["val"].items():
        plt.plot(values, label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_val.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(loss_history["train"]["total"], label="train_total")
    plt.plot(loss_history["val"]["total"], label="val_total")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation Total Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_total.png"))
    plt.close()

def make_batches(dataset, batch_size, collate_fn, drop_last=True):
    """
    Compatibility wrapper.

    Avoid this for large datasets because it returns a list and stores all
    batches. The training loop below uses iter_gpu_batches instead.
    """
    return list(iter_gpu_batches(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        drop_last=drop_last,
        device=None,
    ))


def device_put_batches(batches, device=None):
    """Compatibility wrapper. Prefer iter_gpu_batches(..., device=device)."""
    if device is None:
        device = jax.devices()[0]

    return [jax.device_put(batch, device=device) for batch in batches]

def train_model(
    model,
    params,
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size,
    epochs,
    optimizer,
    batch_builder,
    save_dir="checkpoints",
    node_loss_weight=1.0,
    adj_loss_weight=1.0,
    coord_loss_weight=1.0,
    presence_loss_weight=0.5,
    keep_best_params_in_memory=False,
    compute_example_latent=False,
    plot_losses=True,
):
    os.makedirs(save_dir, exist_ok=True)

    loss_history = {
        "train": {
            "total": [],
            "node": [],
            "adj": [],
            "coord": [],
            "presence": [],
        },
        "val": {
            "total": [],
            "node": [],
            "adj": [],
            "coord": [],
            "presence": [],
        }
    }

    config = build_model_config(model)
    config["batch_size"] = batch_size
    config["epochs"] = epochs
    config["train_size"] = len(train_dataset)
    config["val_size"] = len(val_dataset)
    config["test_size"] = len(test_dataset)
    config["node_loss_weight"] = node_loss_weight
    config["adj_loss_weight"] = adj_loss_weight
    config["coord_loss_weight"] = coord_loss_weight
    config["presence_loss_weight"] = presence_loss_weight

    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    opt_state = optimizer.init(params)
    device = jax.devices()[0]

    def collate_fn(batch_list):
        return collate(batch_list, batch_builder, model.max_nodes)

    n_train_batches = count_batches(train_dataset, batch_size, drop_last=True)
    n_val_batches = count_batches(val_dataset, batch_size, drop_last=True)
    n_test_batches = count_batches(test_dataset, batch_size, drop_last=True)

    print(f"Train batches streamed to device: {n_train_batches}")
    print(f"Val batches streamed to device: {n_val_batches}")
    print(f"Test batches streamed to device: {n_test_batches}")

    # Node batches are small enough to cache. Reusing these fixed validation
    # and test batches removes repeated host padding and transfers each epoch.
    val_batches = device_put_batches(
        make_batches(
            val_dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            drop_last=True,
        ),
        device=device,
    )
    test_batches = device_put_batches(
        make_batches(
            test_dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            drop_last=True,
        ),
        device=device,
    )

    best_loss = np.inf
    best_path = os.path.join(save_dir, "best_model.msgpack")
    best_params = None
    rng = jax.random.PRNGKey(0)

    for epoch in range(epochs):
        epoch_start = time.time()

        metric_keys = (
            "loss_total",
            "loss_node",
            "loss_adj",
            "loss_coord",
            "loss_presence",
            "grad_norm",
        )
        metric_accumulator = DeviceMetricAccumulator(metric_keys)

        train_indices = np.random.permutation(len(train_dataset))

        for batch in iter_gpu_batches(
            train_dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            indices=train_indices,
            drop_last=True,
            device=device,
        ):
            rng, step_rng = jax.random.split(rng)

            params, opt_state, metrics = train_step(
                model,
                params,
                opt_state,
                batch,
                optimizer,
                step_rng,
                node_loss_weight=node_loss_weight,
                adj_loss_weight=adj_loss_weight,
                coord_loss_weight=coord_loss_weight,
                presence_loss_weight=presence_loss_weight,
            )

            metric_accumulator.add(metrics)

        train_metrics = metric_accumulator.mean()

        val_metrics = evaluate_model_from_batches(
            model=model,
            params=params,
            batches=val_batches,
            node_loss_weight=node_loss_weight,
            adj_loss_weight=adj_loss_weight,
            coord_loss_weight=coord_loss_weight,
            presence_loss_weight=presence_loss_weight,
        )

        epoch_time = time.time() - epoch_start

        train_total = train_metrics["loss_total"]
        train_node = train_metrics["loss_node"]
        train_adj = train_metrics["loss_adj"]
        train_coord = train_metrics["loss_coord"]
        train_grad = train_metrics["grad_norm"]
        train_presence = train_metrics["loss_presence"]

        print(
            f"epoch {epoch:03d} | "
            f"time {epoch_time:.2f}s | "
            f"train_total {train_total:.4f} | "
            f"train_node {train_node:.4f} | "
            f"train_adj {train_adj:.4f} | "
            f"train_coord {train_coord:.4f} | "
            f"train_presence {train_presence:.4f} | "
            f"val_total {val_metrics['loss_total']:.4f} | "
            f"val_node {val_metrics['loss_node']:.4f} | "
            f"val_adj {val_metrics['loss_adj']:.4f} | "
            f"val_coord {val_metrics['loss_coord']:.4f} | "
            f"val_presence {val_metrics['loss_presence']:.4f} | "
            f"grad {train_grad:.4f}"
        )

        loss_history["train"]["total"].append(train_total)
        loss_history["train"]["node"].append(train_node)
        loss_history["train"]["adj"].append(train_adj)
        loss_history["train"]["coord"].append(train_coord)
        loss_history["train"]["presence"].append(train_presence)

        loss_history["val"]["total"].append(val_metrics["loss_total"])
        loss_history["val"]["node"].append(val_metrics["loss_node"])
        loss_history["val"]["adj"].append(val_metrics["loss_adj"])
        loss_history["val"]["coord"].append(val_metrics["loss_coord"])
        loss_history["val"]["presence"].append(val_metrics["loss_presence"])

        if val_metrics["loss_total"] < best_loss:
            best_loss = val_metrics["loss_total"]

            if keep_best_params_in_memory:
                best_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
                save_model(best_params, best_path)
            else:
                save_model(params, best_path)

            print(f"Saved best model (best val loss={best_loss:.4f})")

    save_checkpoint(params, opt_state, os.path.join(save_dir, "last.ckpt"))
    if plot_losses:
        save_loss_plot(loss_history, save_dir)

    if os.path.exists(best_path):
        best_params = load_model(params, best_path)
    elif best_params is None:
        best_params = params

    final_val_metrics = evaluate_model_from_batches(
        model=model,
        params=best_params,
        batches=val_batches,
        node_loss_weight=node_loss_weight,
        adj_loss_weight=adj_loss_weight,
        coord_loss_weight=coord_loss_weight,
        presence_loss_weight=presence_loss_weight,
    )

    final_test_metrics = evaluate_model_from_batches(
        model=model,
        params=best_params,
        batches=test_batches,
        node_loss_weight=node_loss_weight,
        adj_loss_weight=adj_loss_weight,
        coord_loss_weight=coord_loss_weight,
        presence_loss_weight=presence_loss_weight,
    )

    print("\nFinal validation losses:")
    print("------------------------")
    print(f"total : {final_val_metrics['loss_total']:.6f}")
    print(f"node  : {final_val_metrics['loss_node']:.6f}")
    print(f"adj   : {final_val_metrics['loss_adj']:.6f}")
    print(f"coord : {final_val_metrics['loss_coord']:.6f}")
    print(f"presence : {final_val_metrics['loss_presence']:.6f}")

    print("\nFinal test losses:")
    print("------------------")
    print(f"total : {final_test_metrics['loss_total']:.6f}")
    print(f"node  : {final_test_metrics['loss_node']:.6f}")
    print(f"adj   : {final_test_metrics['loss_adj']:.6f}")
    print(f"coord : {final_test_metrics['loss_coord']:.6f}")
    print(f"presence : {final_test_metrics['loss_presence']:.6f}")

    if compute_example_latent:
        first_sample = train_dataset[0]
        first_batch = collate_fn([first_sample])
        first_batch = jax.device_put(first_batch, device=device)
        latent_outputs = model.apply(best_params, first_batch)
        first_latent = np.array(latent_outputs["z_graph"][0])
        print("First molecule latent shape:", first_latent.shape)

    return best_params


def initialize_model(batch, atom_vocab_size, coord_vocab_size, hidden_dim=128, latent_dim=128, atom_layers=3, embed_dim=64, seed=0):

    model = GraphLatentAutoencoder(

        atom_in_dim=atom_vocab_size,
        coord_out_dim=coord_vocab_size,

        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        atom_layers=atom_layers,
        embed_dim=embed_dim,

        max_nodes=batch["node_x"].shape[1]
    )

    rng = jax.random.PRNGKey(seed)

    params = model.init(
        rng,
        batch
    )

    return model, params


def initialize_training(
    dataset,
    batch_builder,
    save_dir,
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-5,
    epochs=10,
    atom_vocab_size=None,
    coord_vocab_size=None,
    model_config=None,
    seed=0,
):
    """
    Node-encoder initialization matching atom_training's API style.

    The dataset is expected to already contain node samples. The batch_builder
    must convert a list of samples into the padded node batch expected by
    GraphLatentAutoencoder.
    """
    os.makedirs(save_dir, exist_ok=True)

    if model_config is None:
        model_config = dict(
            hidden_dim=128,
            latent_dim=128,
            atom_layers=3,
            embed_dim=64,
        )

    if atom_vocab_size is None:
        atom_vocab_size = model_config.get("atom_vocab_size")
    if coord_vocab_size is None:
        coord_vocab_size = model_config.get("coord_vocab_size")

    if atom_vocab_size is None or coord_vocab_size is None:
        raise ValueError(
            "atom_vocab_size and coord_vocab_size must be provided either as "
            "arguments or inside model_config."
        )

    train_dataset, val_dataset, test_dataset = split_dataset(
        dataset,
        train_frac=0.8,
        val_frac=0.1,
        seed=seed,
    )

    print("Dataset size:", len(dataset))
    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))

    sample_items = [train_dataset[i] for i in range(batch_size)]

    max_nodes = model_config.get("max_nodes")
    if max_nodes is None:
        try:
            max_nodes = max(int(np.asarray(item["node_x"]).shape[0]) for item in sample_items)
        except Exception as exc:
            raise ValueError(
                "model_config['max_nodes'] is required unless node count can be "
                "inferred from sample['node_x']."
            ) from exc

    sample_batch = batch_builder(sample_items, max_nodes)

    model, params = initialize_model(
        sample_batch,
        atom_vocab_size=atom_vocab_size,
        coord_vocab_size=coord_vocab_size,
        hidden_dim=model_config.get("hidden_dim", 128),
        latent_dim=model_config.get("latent_dim", 128),
        atom_layers=model_config.get("atom_layers", 3),
        embed_dim=model_config.get("embed_dim", 64),
        seed=seed,
    )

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

    config = {
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "model_config": model_config,
        "atom_vocab_size": atom_vocab_size,
        "coord_vocab_size": coord_vocab_size,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }
    with open(os.path.join(save_dir, "init_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    return model, params, optimizer, train_dataset, val_dataset, test_dataset, batch_size, epochs
