from __future__ import annotations

import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"

import argparse
import warnings

from MOFINT.runner import run_attribution


def parse_args():
    parser = argparse.ArgumentParser(
        description="Substructure attribution for a trained MOFMOD model."
    )

    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Optional explicit .extxyz path. Otherwise resolved from "
            "--data-dir by mofmod_train."
        ),
    )
    parser.add_argument(
        "--fg-type-map",
        default=None,
        help=(
            "Optional explicit fg_type_map.json path. Otherwise resolved "
            "from --data-dir."
        ),
    )
    parser.add_argument("--node-model-dir", default="models/NodeAE_v4")
    parser.add_argument("--linker-model-dir", default="models/HierAE_v4_2")

    parser.add_argument("--node-config", default=None)
    parser.add_argument("--node-topologies", default=None)
    parser.add_argument("--node-checkpoint", default=None)
    parser.add_argument("--node-atom-vocab", default=None)
    parser.add_argument("--node-coord-vocab", default=None)
    parser.add_argument("--linker-config", default=None)
    parser.add_argument("--linker-map", default=None)
    parser.add_argument("--motif-vocab", default=None)
    parser.add_argument("--linker-checkpoint", default=None)
    parser.add_argument(
        "--motif-row-field",
        choices=["motif_row_id", "source_motif_id"],
        default=None,
        help=(
            "Exact motif-row array used by training. Normally recovered from "
            "the trained config; required explicitly only for older configs."
        ),
    )

    parser.add_argument("--save-dir", required=True)
    parser.add_argument(
        "--resume", action="store_true",
        help="Save each completed structure atomically and resume matching attribution runs.",
    )

    parser.add_argument("--target-key", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--split-file",
        default=None,
        help=(
            "Saved training split or original benchmark manifest, if relocated. "
            "Otherwise model-dir/split_manifest.json is restored automatically."
        ),
    )
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--ids-file", default=None)

    parser.add_argument(
        "--methods",
        default="token_ig,conditional_ig,tgcv,token_eg,motif_masking",
        help=(
            "Comma-separated: token_ig,conditional_ig,tgcv,token_eg,"
            "motif_masking"
        ),
    )
    parser.add_argument(
        "--token-types",
        default="linker,node,motif",
        help="Comma-separated: linker,node,motif",
    )

    parser.add_argument("--ig-steps", type=int, default=64)
    parser.add_argument(
        "--attribution-group-batch-size",
        type=int,
        default=4,
        help=(
            "Number of independent substructure IG references evaluated in "
            "parallel. Reduce this if GPU memory is insufficient."
        ),
    )
    parser.add_argument(
        "--masking-batch-size",
        type=int,
        default=16,
        help=(
            "Number of motif-masking counterfactuals evaluated in one model "
            "batch. Reduce this if GPU memory is insufficient."
        ),
    )
    parser.add_argument(
        "--ig-baseline",
        choices=["type_mean", "zero"],
        default="type_mean",
        help=(
            "Reference used by token_ig and conditional_ig. type_mean is the "
            "training mean of the broad token kind (motif, linker, or node)."
        ),
    )
    parser.add_argument(
        "--tgcv-covariance",
        choices=["full", "diag"],
        default="full",
    )
    parser.add_argument("--eg-references", type=int, default=32)
    parser.add_argument(
        "--eg-batch-size",
        type=int,
        default=4,
        help=(
            "Number of Expected-Gradients references evaluated in parallel. "
            "Reduce this if GPU memory is insufficient."
        ),
    )
    parser.add_argument("--reference-pool-size", type=int, default=4096)
    parser.add_argument(
        "--gradient-check-coordinates",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--gradient-check-epsilon", type=float, default=1e-3,
                        help=argparse.SUPPRESS)
    parser.add_argument(
        "--randomize-parameters",
        choices=["none", "head", "all"],
        default="none",
        help=(
            "Sanity control: randomize only fc_out or all floating model "
            "parameters before attribution. Save this to a separate directory."
        ),
    )

    parser.add_argument(
        "--seed", type=int, default=0,
        help="Attribution sampling and randomization seed. Training membership uses the saved model seed.",
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--node-latent-batch-size", type=int, default=64)
    parser.add_argument("--linker-latent-batch-size", type=int, default=32)
    parser.add_argument(
        "--no-remove-rare-atoms", action="store_true",
        help="Confirm disabled rare-element filtering. Must agree with the saved training policy.",
    )

    args = parser.parse_args()
    if args.gradient_check_coordinates != 0 or args.gradient_check_epsilon != 1e-3:
        warnings.warn(
            "Finite-difference validation has been removed. Legacy "
            "--gradient-check-* options are accepted but ignored.",
            FutureWarning,
            stacklevel=2,
        )
    return args


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run_attribution(args)


if __name__ == "__main__":
    main()
