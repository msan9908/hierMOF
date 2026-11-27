"""Atomic model setup and the historical standalone CGCNN trainer.

The learned-element CGCNN and ALIGNN use the shared MOFMOD training loop.
The standalone CGCNN keeps its original data, optimizer and checkpoint format.
"""

import json
import os
import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from ase.io import read
from flax.training import train_state
from sklearn.metrics import confusion_matrix, f1_score

from MOFMOD.AtomCGCNN import MOF_AtomCGCNN_Model
from MOFMOD.normalization import DEFAULT_NORMALIZATION


ATOMIC_MODEL_NAMES = frozenset({"atom_cgcnn", "atom_alignn"})


def _atomic_backbone(model_name):
    name = model_name.lower()
    if name not in ATOMIC_MODEL_NAMES:
        raise ValueError(f"Unknown atomic model: {model_name}. Use atom_cgcnn or atom_alignn.")
    return name.removeprefix("atom_")


def get_model_class(model_name):
    """Resolve the learned-element atomic architecture for the shared trainer."""
    _atomic_backbone(model_name)
    from MOFMOD.AtomicModels import MOF_AtomicBaseline_Model

    return MOF_AtomicBaseline_Model


def prepare_model_config(model_name, model_config):
    """Keep saved architecture settings and fill only atomic-model defaults."""
    backbone = _atomic_backbone(model_name)
    config = dict(model_config)
    if config.setdefault("backbone", backbone) != backbone:
        raise ValueError("Atomic model name and backbone differ")
    config.setdefault("normalization", DEFAULT_NORMALIZATION)
    return config


def get_model_config(args):
    """Build the atomic architecture settings from the common training CLI."""
    backbone = _atomic_backbone(args.model)
    config = {
        "backbone": backbone,
        "d_model": args.d_model,
        "atom_layers": args.atom_layers,
        "atom_cutoff": args.atom_cutoff,
        "atom_max_neighbors": args.atom_max_neighbors,
        "atom_max_image_number": args.atom_max_image_number,
        "atom_embed_dim": args.atom_embed_dim,
        "readout_hidden_dim": args.readout_hidden_dim,
        "n_h": args.n_h,
        "readout_dropout": args.readout_dropout,
        "task_type": args.task_type,
        "num_classes": args.num_classes,
    }
    if backbone == "alignn":
        config.update(
            atom_gcn_layers=args.atom_gcn_layers,
            alignn_edge_bins=args.alignn_edge_bins,
            alignn_triplet_bins=args.alignn_triplet_bins,
            alignn_embedding_dim=args.alignn_embedding_dim,
            alignn_line_graph_neighbors=args.alignn_line_graph_neighbors,
        )
    else:
        config.update(dmin=args.dmin, step=args.step)
    return config


class TrainState(train_state.TrainState):
    pass


def _physical_atom_arrays(frame):
    symbols = np.asarray(frame.get_chemical_symbols(), dtype=str)
    numbers = np.asarray(frame.get_atomic_numbers(), dtype=np.int32)
    positions = np.asarray(frame.get_positions(), dtype=np.float32)
    normalized = np.char.upper(np.char.strip(symbols))
    real_mask = (numbers > 0) & (normalized != "X")
    return numbers[real_mask], positions[real_mask]


def _regression_target(frame, target_key):
    value = float(frame.info[target_key])
    if target_key == "U":
        return np.float32(value * 10000.0)
    if target_key == "bandgap":
        return np.float32(value * 1000.0)
    return np.float32(value)


def load_extxyz_atom_dataset(
    dataset_path,
    target_key="bandgap",
    task_type="regression",
    num_classes=None,
):
    frames = read(dataset_path, index=":")
    dataset = []
    class_info = None
    class_map = None

    if task_type == "classification":
        labels = [str(frame.info[target_key]).strip() for frame in frames]
        unique_labels = sorted(set(labels))
        class_map = {label: i for i, label in enumerate(unique_labels)}

        if num_classes is not None and int(num_classes) != len(class_map):
            raise ValueError(
                f"num_classes={num_classes}, but target {target_key!r} contains "
                f"{len(class_map)} classes: {unique_labels}"
            )

        class_info = {
            "class_map": class_map,
            "id_to_class": {int(v): k for k, v in class_map.items()},
            "num_classes": len(class_map),
            "target_key": target_key,
        }
        print("Classification target:")
        print("  target_key:", target_key)
        print("  num_classes:", len(class_map))
        print("  class_map:", class_map)

    for i, frame in enumerate(frames):
        try:
            atom_z, pos = _physical_atom_arrays(frame)
            if len(atom_z) == 0:
                raise ValueError("structure contains no physical atoms")

            if task_type == "classification":
                raw_label = str(frame.info[target_key]).strip()
                y = np.int32(class_map[raw_label])
            else:
                raw_label = None
                y = _regression_target(frame, target_key)

            ex = {
                "atom_z": atom_z.astype(np.int32),
                "pos": pos.astype(np.float32),
                "cell": np.asarray(frame.cell.array, dtype=np.float32),
                "y": y,
                "num_atoms": len(atom_z),
                "task_type": task_type,
                "qmof_id": str(frame.info.get("qmof_id", f"frame_{i}")),
            }
            if raw_label is not None:
                ex["raw_label"] = raw_label
            dataset.append(ex)
        except Exception as exc:
            print(f"Skipping frame {i}: {exc}")

    print("Atom dataset size:", len(dataset))
    return dataset, class_info


def split_dataset(dataset, train_frac=0.8, val_frac=0.1, seed=0):
    indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_train = int(train_frac * len(dataset))
    n_val = int(val_frac * len(dataset))

    train_dataset = [dataset[i] for i in indices[:n_train]]
    val_dataset = [dataset[i] for i in indices[n_train:n_train + n_val]]
    test_dataset = [dataset[i] for i in indices[n_train + n_val:]]
    return train_dataset, val_dataset, test_dataset


def filter_by_max_atoms(dataset, max_atoms):
    kept = [x for x in dataset if x["num_atoms"] <= max_atoms]
    print(f"Atom filtering with max_atoms={max_atoms}")
    print(f"  kept:    {len(kept)}")
    print(f"  removed: {len(dataset) - len(kept)}")
    return kept


def pbc_recenter_positions_np(pos, cell):
    pos = np.asarray(pos, dtype=np.float32)
    cell = np.asarray(cell, dtype=np.float32)
    frac = pos @ np.linalg.inv(cell)
    ref_frac = frac.mean(axis=0)
    dfrac = frac - ref_frac
    dfrac -= np.round(dfrac)
    return dfrac @ cell


def collate_atom_crystals(crystal_list, max_atoms):
    batch_size = len(crystal_list)
    task_type = crystal_list[0].get("task_type", "regression")

    atom_z_batch = np.zeros((batch_size, max_atoms), dtype=np.int32)
    pos_batch = np.zeros((batch_size, max_atoms, 3), dtype=np.float32)
    atom_mask_batch = np.zeros((batch_size, max_atoms), dtype=np.float32)
    cell_batch = np.zeros((batch_size, 3, 3), dtype=np.float32)
    target_dtype = np.int32 if task_type == "classification" else np.float32
    target_batch = np.zeros((batch_size,), dtype=target_dtype)

    for i, ex in enumerate(crystal_list):
        atom_z = np.asarray(ex["atom_z"], dtype=np.int32)
        pos = pbc_recenter_positions_np(ex["pos"], ex["cell"])
        cell = np.asarray(ex["cell"], dtype=np.float32)
        n_atoms = min(len(atom_z), max_atoms)

        atom_z_batch[i, :n_atoms] = atom_z[:n_atoms]
        pos_batch[i, :n_atoms] = pos[:n_atoms]
        atom_mask_batch[i, :n_atoms] = 1.0
        cell_batch[i] = cell
        target_batch[i] = ex["y"]

    return {
        "atom_z": jnp.asarray(atom_z_batch),
        "pos": jnp.asarray(pos_batch),
        "cell": jnp.asarray(cell_batch),
        "atom_mask": jnp.asarray(atom_mask_batch),
        "target": jnp.asarray(target_batch),
    }


def data_loader(dataset, batch_size, max_atoms, shuffle=True):
    indices = np.arange(len(dataset))
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, len(dataset), batch_size):
        batch_indices = indices[start:start + batch_size]
        yield collate_atom_crystals(
            [dataset[i] for i in batch_indices],
            max_atoms=max_atoms,
        )


def create_train_state(
    rng,
    sample_batch,
    model_config,
    lr=2e-4,
    weight_decay=1e-5,
    warmup_steps=1000,
    total_steps=100000,
    optimizer="adamw",
):
    model_config = dict(model_config)
    model_config.setdefault("normalization", "legacy_batch")
    model = MOF_AtomCGCNN_Model(**model_config)
    params = model.init(
        rng,
        sample_batch["atom_z"],
        sample_batch["pos"],
        sample_batch["cell"],
        sample_batch["atom_mask"],
        train=True,
    )["params"]

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=max(int(warmup_steps), 1),
        decay_steps=max(int(total_steps), int(warmup_steps) + 1),
        end_value=lr * 0.01,
    )

    if optimizer == "adamw":
        base_optimizer = optax.adamw(schedule, weight_decay=weight_decay)
    elif optimizer == "sgd":
        base_optimizer = optax.sgd(schedule, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    tx = optax.chain(optax.clip_by_global_norm(1.0), base_optimizer)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    return model, state


def _apply_model(state, params, batch, train):
    return state.apply_fn(
        {"params": params},
        batch["atom_z"],
        batch["pos"],
        batch["cell"],
        batch["atom_mask"],
        train=train,
    )


def regression_loss_fn(params, state, batch):
    preds = _apply_model(state, params, batch, train=True)
    loss = jnp.mean((preds - batch["target"]) ** 2)
    return loss, {"loss_total": loss}


def classification_loss_fn(params, state, batch):
    logits = _apply_model(state, params, batch, train=True)
    labels = batch["target"].astype(jnp.int32)
    loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))
    accuracy = jnp.mean((jnp.argmax(logits, axis=-1) == labels).astype(jnp.float32))
    return loss, {"loss_total": loss, "accuracy": accuracy}


@partial(jax.jit, static_argnames=("task_type",))
def train_step(state, batch, task_type):
    def loss_fn(params):
        if task_type == "classification":
            return classification_loss_fn(params, state, batch)
        return regression_loss_fn(params, state, batch)

    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    grad_norm = optax.global_norm(grads)
    state = state.apply_gradients(grads=grads)
    output = {"loss_total": metrics["loss_total"], "grad_norm": grad_norm}
    if "accuracy" in metrics:
        output["accuracy"] = metrics["accuracy"]
    return state, output


def evaluate_dataset(state, dataset, batch_size, max_atoms, task_type):
    losses = []
    predictions = []
    targets = []

    for batch in data_loader(dataset, batch_size, max_atoms, shuffle=False):
        outputs = _apply_model(state, state.params, batch, train=False)
        target = np.asarray(batch["target"])

        if task_type == "classification":
            logits = outputs
            loss = jnp.mean(
                optax.softmax_cross_entropy_with_integer_labels(
                    logits,
                    batch["target"].astype(jnp.int32),
                )
            )
            pred = np.asarray(jnp.argmax(logits, axis=-1), dtype=np.int32)
        else:
            loss = jnp.mean((outputs - batch["target"]) ** 2)
            pred = np.asarray(outputs)

        losses.append(float(loss))
        predictions.append(pred)
        targets.append(target)

    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    metrics = {"loss_total": float(np.mean(losses))}

    if task_type == "classification":
        metrics["accuracy"] = float(np.mean(y_true == y_pred))
        metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    else:
        metrics["mae"] = float(np.mean(np.abs(y_pred - y_true)))

    return metrics, y_true, y_pred


def save_params(path, params):
    with open(path, "wb") as handle:
        pickle.dump(params, handle)


def initialize_atom_training(
    dataset_path,
    save_dir,
    target_key="bandgap",
    batch_size=2,
    lr=2e-4,
    weight_decay=1e-5,
    epochs=70,
    warmup_steps=1000,
    max_atoms_cap=512,
    model_config=None,
    seed=0,
    optimizer="adamw",
    task_type="regression",
    num_classes=None,
):
    os.makedirs(save_dir, exist_ok=True)

    dataset, class_info = load_extxyz_atom_dataset(
        dataset_path,
        target_key=target_key,
        task_type=task_type,
        num_classes=num_classes,
    )
    if not dataset:
        raise ValueError("Atom dataset is empty after parsing")

    atom_counts = np.asarray([x["num_atoms"] for x in dataset])
    print("Atom stats:")
    print("  min:", int(atom_counts.min()))
    print("  mean:", float(atom_counts.mean()))
    print("  median:", float(np.median(atom_counts)))
    print("  p95:", int(np.percentile(atom_counts, 95)))
    print("  max:", int(atom_counts.max()))

    dataset = filter_by_max_atoms(dataset, max_atoms_cap)
    if not dataset:
        raise ValueError("Atom dataset is empty after max-atom filtering")

    train_dataset, val_dataset, test_dataset = split_dataset(dataset, seed=seed)
    if not train_dataset or not val_dataset or not test_dataset:
        raise ValueError(
            "Train/validation/test split produced an empty subset. "
            "Use a larger dataset or change split fractions."
        )

    model_config = dict(model_config or {})
    model_config.setdefault("normalization", "layer")
    model_config["task_type"] = task_type
    if task_type == "classification":
        inferred_classes = int(class_info["num_classes"])
        model_config["num_classes"] = inferred_classes
    else:
        model_config["num_classes"] = None

    steps_per_epoch = max(int(np.ceil(len(train_dataset) / batch_size)), 1)
    total_steps = steps_per_epoch * epochs
    sample_batch = next(data_loader(train_dataset, batch_size, max_atoms_cap, shuffle=False))

    model, state = create_train_state(
        rng=jax.random.PRNGKey(seed),
        sample_batch=sample_batch,
        model_config=model_config,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        optimizer=optimizer,
    )

    config = {
        "dataset_path": dataset_path,
        "target_key": target_key,
        "task_type": task_type,
        "class_info": class_info,
        "batch_size": batch_size,
        "max_atoms_cap": max_atoms_cap,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": optimizer,
        "epochs": epochs,
        "warmup_steps": warmup_steps,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "seed": seed,
        "model_config": model_config,
        "normalization": model_config["normalization"],
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }
    with open(os.path.join(save_dir, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)

    return (
        model,
        state,
        train_dataset,
        val_dataset,
        test_dataset,
        class_info,
        batch_size,
        epochs,
        max_atoms_cap,
    )


def train_atom_model(
    model,
    state,
    train_dataset,
    val_dataset,
    test_dataset,
    class_info,
    batch_size,
    max_atoms,
    epochs,
    save_dir,
    seed=0,
    task_type="regression",
):
    del model, seed
    best_val = float("inf")
    best_params = None

    print("Starting atom-only CGCNN training...")

    for epoch in range(epochs):
        start_time = time.time()
        train_losses = []
        train_accuracies = []
        grad_norms = []

        for batch in data_loader(train_dataset, batch_size, max_atoms, shuffle=True):
            state, metrics = train_step(state, batch, task_type)
            train_losses.append(float(metrics["loss_total"]))
            grad_norms.append(float(metrics["grad_norm"]))
            if "accuracy" in metrics:
                train_accuracies.append(float(metrics["accuracy"]))

        val_metrics, _, _ = evaluate_dataset(
            state,
            val_dataset,
            batch_size,
            max_atoms,
            task_type,
        )

        message = (
            f"epoch {epoch:03d} | time {time.time() - start_time:.2f}s | "
            f"train_total {np.mean(train_losses):.6f} | "
            f"val_total {val_metrics['loss_total']:.6f} | "
        )
        if task_type == "classification":
            message += (
                f"train_acc {np.mean(train_accuracies):.4f} | "
                f"val_acc {val_metrics['accuracy']:.4f} | "
                f"val_macro_f1 {val_metrics['macro_f1']:.4f} | "
            )
        else:
            message += f"val_mae {val_metrics['mae']:.6f} | "
        message += f"grad {np.mean(grad_norms):.4f}"
        print(message)

        if val_metrics["loss_total"] < best_val:
            best_val = val_metrics["loss_total"]
            best_params = jax.device_get(state.params)
            save_params(os.path.join(save_dir, "best_model.pkl"), best_params)
            print(f"Saved best model. best val loss={best_val:.6f}")

    if best_params is not None:
        state = state.replace(params=best_params)

    final_metrics = {}
    predictions = {}
    for split_name, split_dataset_ in (
        ("train", train_dataset),
        ("val", val_dataset),
        ("test", test_dataset),
    ):
        metrics, y_true, y_pred = evaluate_dataset(
            state,
            split_dataset_,
            batch_size,
            max_atoms,
            task_type,
        )
        final_metrics[split_name] = metrics
        predictions[split_name] = {
            "target": y_true.tolist(),
            "prediction": y_pred.tolist(),
        }
        print(f"\nFinal {split_name}:")
        for key, value in metrics.items():
            print(f"  {key:12s}: {value:.6f}")

        if task_type == "classification":
            labels = list(range(int(class_info["num_classes"])))
            predictions[split_name]["confusion_matrix"] = confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
            ).tolist()

    with open(os.path.join(save_dir, "final_metrics.json"), "w") as handle:
        json.dump(final_metrics, handle, indent=2)
    with open(os.path.join(save_dir, "predictions.json"), "w") as handle:
        json.dump(predictions, handle, indent=2)

    return state, final_metrics
