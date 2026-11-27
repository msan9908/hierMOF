#!/usr/bin/env python3
"""Train the node autoencoder without post-training UMAP or loss plots."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Processed node topologies JSON")
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="GPU ID. Defaults to the current environment")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.epochs, args.lr) <= 0:
        parser.error("batch size, epochs and learning rate must be positive")
    if args.weight_decay < 0 or args.seed < 0:
        parser.error("weight decay and seed must be nonnegative")

    dataset_path = args.dataset.expanduser().resolve()
    save_dir = args.save_dir.expanduser().resolve()
    if not dataset_path.is_file():
        parser.error(f"Node topology dataset does not exist: {dataset_path}")
    if save_dir.exists() and (not save_dir.is_dir() or any(save_dir.iterdir())):
        parser.error(f"Training output already exists: {save_dir}. Use a fresh directory")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")

    from NodeEncoder.node_data import NodeTopologyDataset, build_batch
    from NodeEncoder.training import initialize_training, train_model

    dataset = NodeTopologyDataset(dataset_path)
    n_train, n_val = int(len(dataset) * .8), int(len(dataset) * .1)
    if min(n_train, n_val, len(dataset) - n_train - n_val) < args.batch_size:
        parser.error("Each 80/10/10 split needs at least one full batch. Reduce --batch-size")

    model, params, optimizer, train, val, test, batch_size, epochs = initialize_training(
        dataset,
        build_batch,
        str(save_dir),
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        atom_vocab_size=len(dataset.atom_vocab),
        coord_vocab_size=len(dataset.coord_vocab),
        model_config={
            "hidden_dim": 128,
            "latent_dim": 128,
            "atom_layers": 4,
            "embed_dim": 64,
            "max_nodes": max(graph.num_nodes for graph in dataset.graphs),
        },
        seed=args.seed,
    )
    for filename, vocab in (("atom_vocab.json", dataset.atom_vocab),
                            ("coord_vocab.json", dataset.coord_vocab)):
        (save_dir / filename).write_text(json.dumps(vocab, indent=2) + "\n", encoding="utf-8")

    train_model(
        model, params, train, val, test,
        batch_size=batch_size,
        epochs=epochs,
        optimizer=optimizer,
        batch_builder=build_batch,
        save_dir=str(save_dir),
        node_loss_weight=1.0,
        adj_loss_weight=2.0,
        coord_loss_weight=10.0,
        presence_loss_weight=10.0,
        plot_losses=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
