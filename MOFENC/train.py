#!/usr/bin/env python3
"""Train the report-selected MOFENC linker model without property leakage.

This package-level CLI uses the ``MOFENC`` implementation. The legacy
``Encoder.HierAE`` remains available for historical checkpoints.

Ground-truth logP/QED/SAS values are used only as supervision for the logP head
and property-distance contrastive loss. They are never concatenated to the
decoder latent. Only total charge is used as observed decoder conditioning,
matching the selected report trial.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import Crippen, QED


def parse_args(*, contrastive: bool = True) -> argparse.Namespace:
    description = __doc__ if contrastive else (
        "Train MOFENC with logP prediction and reconstruction unchanged, but "
        "without a contrastive head or loss. --gamma-contrastive is forced to "
        "zero in this entry point. Use a separate save directory."
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-motif-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-motif-vocab", type=Path,
                        help="Optional shared chemical-type alphabet for controlled pretraining comparisons.")
    parser.add_argument("--record-pretraining-membership", action="store_true",
                        help="Record retained canonical molecules in each encoder split for exposure auditing.")
    parser.add_argument("--stable-molecule-split", action="store_true",
                        help="Use a fixed SMILES-hash split so pretraining membership stays nested as pools expand.")
    parser.add_argument("--gamma-type", type=float, default=100.0)
    parser.add_argument("--gamma-pair", type=float, default=100.0)
    parser.add_argument("--gamma-charge", type=float, default=10.0)
    parser.add_argument("--gamma-logp", type=float, default=10.0)
    parser.add_argument("--gamma-contrastive", type=float, default=10.0)
    parser.add_argument("--contrastive-temperature", type=float, default=0.05)
    parser.add_argument("--contrastive-threshold", type=float, default=1.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue from save-dir/training_resume.msgpack, restoring model, "
            "heads, optimizer, RNG, best parameters and completed epoch."
        ),
    )
    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
        help=(
            "Run to --epochs instead of stopping on Leo-style validation "
            "divergence/stagnation; best-validation checkpoint selection "
            "remains enabled."
        ),
    )
    parser.add_argument(
        "--max-runtime-hours",
        type=float,
        default=0.0,
        help=(
            "Stop at a safe epoch boundary before this process runtime and "
            "exit 75 after writing a resumable checkpoint; 0 disables it."
        ),
    )
    parser.add_argument(
        "--memory-efficient-preprocessing",
        action="store_true",
        help=(
            "Trade preprocessing throughput for lower peak RAM by padding "
            "samples on demand and rebuilding deterministic traversal masks. "
            "Off by default for the faster precomputed path."
        ),
    )
    return parser.parse_args()


def property_targets(entries: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return logP/QED/SAS normalization for the entries passed in.

    Prepared MOFENC samples already carry all three targets, so their SMILES
    are not reparsed here. Raw records are still supported; RDKit is invoked
    only when a target must be derived from a valid standardized SMILES.
    """
    rows = []
    for index, entry in enumerate(entries):
        mol = None

        def molecule_for_missing_target():
            nonlocal mol
            if mol is None:
                mol = Chem.MolFromSmiles(
                    str(entry.get("standardized_smiles", ""))
                )
                if mol is None:
                    record_id = next(
                        (
                            entry[key]
                            for key in ("mof_id", "id", "source_id")
                            if entry.get(key) is not None
                        ),
                        index,
                    )
                    raise ValueError(
                        f"Record {record_id!r} is missing a property target and "
                        "has invalid standardized_smiles"
                    )
            return mol

        logp = (
            float(entry["logp"])
            if entry.get("logp") is not None
            else float(Crippen.MolLogP(molecule_for_missing_target()))
        )
        qed = (
            float(entry["qed"])
            if entry.get("qed") is not None
            else float(QED.qed(molecule_for_missing_target()))
        )
        if entry.get("sas") is not None:
            sas = float(entry["sas"])
        else:
            from rdkit.Contrib.SA_Score import sascorer
            sas = float(sascorer.calculateScore(molecule_for_missing_target()))
        rows.append((logp, qed, sas))
    values = np.asarray(rows, dtype=np.float32)
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6)


def property_normalization_for_training_subset(train_dataset):
    """Compute property scales from successfully built training samples only.

    Dataset preparation filters rare-motif entries and rejects records that
    cannot be built within the encoder's fixed padding. The prepared examples
    live on the shared backing dataset referenced by each split subset. Use
    the training subset's indices into that retained population, rather than
    re-reading raw JSON rows or including validation/test targets in the
    normalization statistics.
    """
    backing_dataset = getattr(train_dataset, "dataset", None)
    retained_entries = getattr(backing_dataset, "data", None)
    train_indices = getattr(train_dataset, "indices", None)
    if retained_entries is None or train_indices is None:
        raise RuntimeError(
            "Prepared training split does not expose its backing MOFENC "
            "dataset and indices; refusing to normalize properties from raw "
            "input rows"
        )
    if len(train_indices) == 0:
        raise ValueError("No successfully prepared entries for property normalization")
    training_entries = [retained_entries[int(i)] for i in train_indices]
    return property_targets(training_entries), len(training_entries)


def main(*, contrastive: bool = True, rdkit_regularization: bool = True) -> int:
    args = parse_args(contrastive=contrastive)
    if not contrastive:
        args.gamma_contrastive = 0.0
    if not rdkit_regularization:
        args.gamma_logp = 0.0
        args.gamma_contrastive = 0.0
        args.disable_early_stopping = True
        marker = args.save_dir / "training_variant.json"
        expected_variant = {
            "contrastive": False,
            "property_prediction": False,
            "rdkit_atom_bond_features": False,
        }
        if args.save_dir.exists() and any(args.save_dir.iterdir()):
            if not marker.is_file():
                raise ValueError("This training variant requires a new save directory or its own resumable checkpoint")
            with marker.open() as handle:
                if json.load(handle) != expected_variant:
                    raise ValueError("Save directory belongs to a different training variant")
            if not args.resume:
                raise ValueError("Output directory already exists; use --resume or a new directory")
        args.save_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(expected_variant, indent=2) + "\n")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")

    # Import JAX-dependent modules only after selecting the requested GPU.
    import jax

    from MOFENC.helper_model import (
        TrainingSegmentComplete,
        build_model_and_params,
        init_contrast_head,
        init_logp_head,
        prepare_training_data,
        train,
    )
    from MOFENC.mol_builder import build_rdkit_atom_feat_cache

    import flax
    import optax

    print(
        "Runtime packages: "
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
        f"RDKit {rdkit.__version__}, JAX {jax.__version__}, "
        f"Flax {flax.__version__}, Optax {optax.__version__}",
        flush=True,
    )

    # Reproduce the report trial's 16-wide atom feature superset:
    # RDKit(10) + five deliberately disabled slots + cache-validity(1).
    atom_cache = None
    if rdkit_regularization:
        with args.data.expanduser().resolve().open() as handle:
            entries = json.load(handle)
        if not isinstance(entries, list) or not entries:
            raise ValueError("--data must contain a non-empty JSON list")
        rdkit_cache = build_rdkit_atom_feat_cache(entries)
        atom_cache = {}
        for smiles, features in rdkit_cache.items():
            features = np.asarray(features, dtype=np.float32)
            if features.ndim != 2 or features.shape[1] != 10:
                raise ValueError(
                    f"Unexpected RDKit atom-feature shape for {smiles!r}: "
                    f"{features.shape}; expected (n_atoms, 10)"
                )
            padded = np.zeros((features.shape[0], 15), dtype=np.float32)
            padded[:, :10] = features
            atom_cache[smiles] = padded

    model_config = {
        "atom_dim": 256,
        "motif_dim": 128,
        "latent_dim": 64,
        "atom_embed_dim": 128,
        "motif_embed_dim": 64,
        "atom_layers": 2,
        "motif_layers": 1,
        "dropout": 0.1,
        "atom_extra": 16 if rdkit_regularization else 0,
        "bond_extra": 5 if rdkit_regularization else 0,
        "atom_extra_mask": (
            (1.0,) * 10 + (0.0,) * 5 + (1.0,) if rdkit_regularization else ()
        ),
        "bond_extra_mask": (1.0,) * 5 if rdkit_regularization else (),
        "decode_from_z": True,
        "decode_full_context": True,
        "context_pool_attention": True,
        "attention_heads": 2,
        "include_global_mean_pools": True,
        "use_motif_edge_features": False,
        "motif_multigraph": False,
        "bond_nodes": True,
        "predict_bond_type": False,
        "variational": False,
        # The only observed decoder-side scalar. Property targets are forbidden.
        "latent_append": ("total_charge",),
    }

    args.save_dir.mkdir(parents=True, exist_ok=True)
    preparation_kwargs = {
        "batch_size": args.batch_size,
        "base_model_config": model_config,
        "min_motif_count": args.min_motif_count,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "seed": args.seed,
        "atom_feat_cache": atom_cache,
        "atom_feat_dim": 15 if rdkit_regularization else None,
        "bond_extra_feats": rdkit_regularization,
        "with_fingerprint": False,
    }
    fixed_vocab_path = getattr(args, "fixed_motif_vocab", None)
    if fixed_vocab_path is not None:
        preparation_kwargs["fixed_motif_vocab"] = json.loads(fixed_vocab_path.read_text())
    if getattr(args, "stable_molecule_split", False):
        preparation_kwargs["stable_molecule_split"] = True
    # The ordinary random split needs only the built graph batches. Preserve
    # source JSON rows only when stable splitting or exposure auditing needs
    # their canonical SMILES after preprocessing.
    preparation_kwargs["retain_source_entries"] = bool(
        getattr(args, "stable_molecule_split", False)
        or getattr(args, "record_pretraining_membership", False)
    )
    # The precomputed path is fastest and remains the default. Large corpora on
    # memory-constrained hosts may opt in to lower-RAM preprocessing, which
    # pads samples on demand and reconstructs deterministic masks per batch.
    memory_efficient_preprocessing = bool(
        getattr(args, "memory_efficient_preprocessing", False)
    )
    preparation_kwargs["precompute_padded"] = not memory_efficient_preprocessing
    preparation_kwargs["compact_intermediates"] = memory_efficient_preprocessing

    train_ds, val_ds, test_ds, motif_vocab, sample_batch, batch_size, setup_stats = (
        prepare_training_data(
            str(args.data.expanduser().resolve()),
            str(args.save_dir.expanduser().resolve()),
            **preparation_kwargs,
        )
    )
    if getattr(args, "record_pretraining_membership", False):
        import hashlib
        from MOFSEG.chemistry import canonical_linker

        def digest(path):
            checksum = hashlib.sha256()
            with Path(path).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    checksum.update(chunk)
            return checksum.hexdigest()

        membership = {}
        for name, subset in (("train", train_ds), ("validation", val_ds), ("test", test_ds)):
            backing = getattr(subset.dataset, "source_entries", None)
            if backing is None:
                raise ValueError("Retained encoder source records are required for exposure auditing")
            membership[name] = [canonical_linker(backing[int(index)]["standardized_smiles"])
                                for index in subset.indices]
        value = {"partitions": membership, "source_data_sha256": digest(args.data),
                 "fixed_vocab_sha256": digest(args.fixed_motif_vocab) if args.fixed_motif_vocab else None,
                 "train_means_gradient_updates_only": True,
                 "partition_policy": ("canonical_smiles_hash_80_10_10" if getattr(args, "stable_molecule_split", False)
                                      else "historical_permutation_80_10_10")}
        path = args.save_dir / "pretraining_membership.json"
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError("Encoder membership changed across a restart")
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)

    model, enc_params = build_model_and_params(
        model_config, motif_vocab, sample_batch, seed=args.seed
    )
    logp_head, logp_params = init_logp_head(
        model, enc_params, sample_batch, seed=args.seed
    )
    contrast_head = contrast_params = prop_norm = None
    if contrastive:
        contrast_head, contrast_params = init_contrast_head(
            model, enc_params, sample_batch, seed=args.seed + 1
        )
        prop_norm, property_entry_count = property_normalization_for_training_subset(train_ds)
        print(
            "Property-target normalization uses "
            f"{property_entry_count} successfully prepared, retained entries",
            flush=True,
        )

    print("JAX devices:", jax.devices())
    print("Architecture: latent_utility_v1")
    print("Observed decoder conditioning: total_charge only")
    print(
        "Early stopping:",
        "disabled (fixed epoch target)" if args.disable_early_stopping
        else "enabled (Leo-style divergence/stagnation)",
        flush=True,
    )
    if not rdkit_regularization:
        print("RDKit-derived atom/bond descriptors: disabled")
        print("RDKit-property prediction and contrastive losses: disabled")
        print("RDKit remains required for parsing molecular graphs")
    else:
        print("Property supervision: " + (
            "predicted logP + logP/QED/SAS distance contrastive"
            if contrastive else "predicted logP retained; contrastive loss disabled"
        ))

    try:
        train(
            model,
            logp_head,
            enc_params,
            logp_params,
            train_ds,
            val_ds,
            test_ds,
            batch_size=batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            gammas={
                "gamma_type": args.gamma_type,
                "gamma_pair": args.gamma_pair,
                "gamma_charge": args.gamma_charge,
            },
            gamma_prop=args.gamma_logp,
            gamma_kl=0.0,
            save_dir=str(args.save_dir.expanduser().resolve()),
            motif_vocab=motif_vocab,
            label="latent_utility_v1",
            contrast_head=contrast_head,
            init_contrast=contrast_params,
            gamma_contrastive=args.gamma_contrastive,
            temperature=args.contrastive_temperature,
            threshold=args.contrastive_threshold,
            contrastive_sim="props",
            prop_norm=prop_norm,
            setup_stats=setup_stats,
            extra_config={
                "architecture_family": "latent_utility_v1",
                "observed_property_conditioning": False,
                "property_targets_appended_to_decoder": False,
                "property_supervision": bool(rdkit_regularization and args.gamma_logp > 0),
                "contrastive_enabled": contrastive,
                "gamma_contrastive": args.gamma_contrastive,
                "rdkit_atom_bond_features": bool(rdkit_regularization),
                "memory_efficient_preprocessing": memory_efficient_preprocessing,
                "property_target_usage": (
                    (["logp_head"] if args.gamma_logp > 0 else [])
                    + (["property_distance_contrastive"] if contrastive else [])
                ),
                "source_architecture": "leo-experiments/eccf9f8d",
            },
            resume=args.resume,
            max_runtime_seconds=(
                args.max_runtime_hours * 3600.0
                if args.max_runtime_hours > 0
                else None
            ),
            training_seed=args.seed,
            early_stopping=not args.disable_early_stopping,
        )
    except TrainingSegmentComplete as exc:
        print(f"MOFENC_SEGMENT_COMPLETE: {exc}", flush=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
