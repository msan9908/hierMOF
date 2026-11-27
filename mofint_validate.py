from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from MOFINT.validation import (
    compare_run_configs,
    completeness_summary,
    faithfulness_against_reference,
    json_safe,
    load_run_config,
    method_agreement,
    prediction_agreement_between_runs,
    randomization_against_run,
    read_csv_rows,
    stability_against_run,
    validate_external_counterfactual_rows,
    write_csv_rows,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Validate MOFINT attribution outputs using completeness, direct "
            "interventions, repeated-run stability, and parameter randomization."
        )
    )
    parser.add_argument(
        "--run-dir",
        nargs="+",
        required=True,
        help=(
            "One or more MOFINT output directories. The first is the primary "
            "run; additional directories are treated as repeated runs."
        ),
    )
    parser.add_argument(
        "--randomized-run",
        nargs="*",
        default=[],
        help=(
            "MOFINT output directories generated with --randomize-parameters "
            "head or all. These are evaluated as model-dependence sanity "
            "controls, not as repeated-run stability."
        ),
    )
    parser.add_argument("--save-dir", required=True)
    parser.add_argument(
        "--external-counterfactuals",
        default=None,
        help=(
            "Optional CSV describing chemically valid counterfactuals. Required "
            "columns are sample_id, kind, instance_id and either "
            "observed_property_change or prediction_change_property_units. "
            "Optional columns are parent_instance_id, chemically_valid, "
            "relaxed, source and counterfactual_id."
        ),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--completeness-tolerance", type=float, default=0.05)
    parser.add_argument("--completeness-absolute-floor", type=float, default=1e-6)
    parser.add_argument(
        "--randomization-max-abs-spearman",
        type=float,
        default=0.3,
        help=(
            "Maximum absolute attribution Spearman correlation with a "
            "randomized model for the model-dependence sanity check."
        ),
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _plot_bar(rows, *, field, label_field, ylabel, title, path, color):
    finite_rows = [
        row
        for row in rows
        if row.get(field) is not None and np.isfinite(float(row.get(field)))
    ]
    if not finite_rows:
        return
    import matplotlib.pyplot as plt

    labels = [str(row[label_field]) for row in finite_rows]
    values = [float(row[field]) for row in finite_rows]
    width = max(7.0, 0.7 * len(labels))
    fig, ax = plt.subplots(figsize=(width, 5.2))
    ax.bar(np.arange(len(labels)), values, color=color, width=0.72)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=15, weight="bold")
    ax.tick_params(axis="both", labelsize=11, width=1.8, color="black")
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _make_plots(
    save_dir,
    completeness,
    faithfulness,
    stability,
    randomization,
):
    plots = save_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    _plot_bar(
        completeness,
        field="p95_relative_residual",
        label_field="method",
        ylabel="95th percentile relative residual",
        title="Attribution completeness",
        path=plots / "completeness",
        color="#ff7b7b",
    )
    perturbation_rows = [
        row
        for row in faithfulness
        if row.get("independent_reference") and row.get("kind") == "all"
    ]
    _plot_bar(
        perturbation_rows,
        field="spearman",
        label_field="method",
        ylabel="Spearman correlation",
        title="Attribution agreement with predictor perturbations",
        path=plots / "intervention_faithfulness",
        color="#34a264",
    )
    stable_all = [row for row in stability if row.get("kind") == "all"]
    for row in stable_all:
        row["plot_label"] = f"{row['method']} | {row['repeated_run']}"
    _plot_bar(
        stable_all,
        field="spearman",
        label_field="plot_label",
        ylabel="Spearman correlation",
        title="Repeated-run stability",
        path=plots / "stability",
        color="#e2c06c",
    )
    randomized_all = [row for row in randomization if row.get("kind") == "all"]
    for row in randomized_all:
        row["plot_label"] = f"{row['method']} | {row['randomized_run']}"
        row["absolute_spearman"] = abs(float(row["spearman"]))
    _plot_bar(
        randomized_all,
        field="absolute_spearman",
        label_field="plot_label",
        ylabel="Absolute Spearman correlation",
        title="Model-randomization sanity check (lower is better)",
        path=plots / "parameter_randomization",
        color="#5f7db7",
    )


def validate(args):
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    if args.bootstrap < 0:
        raise ValueError("--bootstrap cannot be negative")
    if args.completeness_tolerance < 0.0:
        raise ValueError("--completeness-tolerance cannot be negative")
    if args.completeness_absolute_floor <= 0.0:
        raise ValueError("--completeness-absolute-floor must be positive")
    randomization_threshold = float(
        getattr(args, "randomization_max_abs_spearman", 0.3)
    )
    if not 0.0 <= randomization_threshold <= 1.0:
        raise ValueError("--randomization-max-abs-spearman must be in [0, 1]")

    run_dirs = [Path(path).expanduser().resolve() for path in args.run_dir]
    explicit_randomized_dirs = [
        Path(path).expanduser().resolve()
        for path in getattr(args, "randomized_run", [])
    ]
    primary_dir = run_dirs[0]
    save_dir = Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    primary_rows = read_csv_rows(primary_dir / "per_substructure_attributions.csv")
    diagnostics = read_csv_rows(
        primary_dir / "method_diagnostics.csv",
        required=False,
    )
    conditional_rows = read_csv_rows(
        primary_dir / "conditional_counterfactuals.csv",
        required=False,
    )
    masking_rows = read_csv_rows(
        primary_dir / "motif_masking_counterfactuals.csv",
        required=False,
    )
    completeness = completeness_summary(
        diagnostics,
        conditional_rows,
        relative_tolerance=args.completeness_tolerance,
        absolute_floor=args.completeness_absolute_floor,
    )
    faithfulness = []
    if masking_rows:
        faithfulness.extend(
            faithfulness_against_reference(
                primary_rows,
                masking_rows,
                reference_name="motif_masking",
                independent_reference=True,
                excluded_methods={"motif_masking"},
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
        )
    if conditional_rows:
        faithfulness.extend(
            faithfulness_against_reference(
                primary_rows,
                conditional_rows,
                reference_name="conditional_latent_replacement",
                independent_reference=False,
                excluded_methods={"conditional_ig"},
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
        )
    external_counterfactual_diagnostics = None
    if args.external_counterfactuals:
        external_rows = read_csv_rows(args.external_counterfactuals)
        external_rows, external_counterfactual_diagnostics = (
            validate_external_counterfactual_rows(external_rows)
        )
        faithfulness.extend(
            faithfulness_against_reference(
                primary_rows,
                external_rows,
                reference_name="external_chemical_counterfactual",
                independent_reference=True,
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
        )

    agreement = method_agreement(
        primary_rows,
        top_k=args.top_k,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )

    primary_config = load_run_config(primary_dir)
    stability = []
    randomization = []
    randomization_predictions = []
    run_compatibility = []
    for repeated_dir in run_dirs[1:]:
        repeated_rows = read_csv_rows(
            repeated_dir / "per_substructure_attributions.csv"
        )
        repeated_name = repeated_dir.name
        repeated_config = load_run_config(repeated_dir)
        randomization_mode = repeated_config.get("randomize_parameters", "none")
        if randomization_mode != "none":
            randomized_rows = randomization_against_run(
                primary_rows,
                repeated_rows,
                randomized_run=repeated_name,
                randomization_mode=randomization_mode,
                max_abs_spearman=randomization_threshold,
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
            randomization.extend(randomized_rows)
            randomization_predictions.append(
                prediction_agreement_between_runs(
                    primary_rows,
                    repeated_rows,
                    comparison_run=repeated_name,
                )
            )
            comparison_type = "parameter_randomization"
        else:
            repeated_stability = stability_against_run(
                primary_rows,
                repeated_rows,
                repeated_run=repeated_name,
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
            for row in repeated_stability:
                row["comparison_type"] = "repeated_attribution"
            stability.extend(repeated_stability)
            comparison_type = "repeated_attribution"
        compatibility = compare_run_configs(
            primary_config,
            repeated_config,
        )
        compatibility["repeated_run"] = repeated_name
        compatibility["comparison_type"] = comparison_type
        run_compatibility.append(compatibility)

    already_processed = set(run_dirs[1:])
    for randomized_dir in explicit_randomized_dirs:
        if randomized_dir in already_processed:
            continue
        randomized_rows = read_csv_rows(
            randomized_dir / "per_substructure_attributions.csv"
        )
        randomized_name = randomized_dir.name
        randomized_config = load_run_config(randomized_dir)
        randomization_mode = randomized_config.get("randomize_parameters", "none")
        if randomization_mode == "none":
            raise ValueError(
                f"{randomized_dir} is not marked as a randomized run in "
                "interpret_config.json"
            )
        randomization.extend(
            randomization_against_run(
                primary_rows,
                randomized_rows,
                randomized_run=randomized_name,
                randomization_mode=randomization_mode,
                max_abs_spearman=randomization_threshold,
                top_k=args.top_k,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
        )
        randomization_predictions.append(
            prediction_agreement_between_runs(
                primary_rows,
                randomized_rows,
                comparison_run=randomized_name,
            )
        )
        compatibility = compare_run_configs(primary_config, randomized_config)
        compatibility["repeated_run"] = randomized_name
        compatibility["comparison_type"] = "parameter_randomization"
        run_compatibility.append(compatibility)

    write_csv_rows(save_dir / "completeness_summary.csv", completeness)
    write_csv_rows(save_dir / "faithfulness_summary.csv", faithfulness)
    write_csv_rows(save_dir / "method_agreement.csv", agreement)
    write_csv_rows(save_dir / "stability_summary.csv", stability)
    write_csv_rows(save_dir / "randomization_summary.csv", randomization)
    write_csv_rows(
        save_dir / "randomization_prediction_summary.csv",
        randomization_predictions,
    )

    report = {
        "primary_run": str(primary_dir),
        "repeated_runs": [
            str(path)
            for path in run_dirs[1:]
            if load_run_config(path).get("randomize_parameters", "none") == "none"
        ],
        "randomized_runs": [
            str(path)
            for path in [*run_dirs[1:], *explicit_randomized_dirs]
            if load_run_config(path).get("randomize_parameters", "none") != "none"
        ],
        "external_counterfactuals": args.external_counterfactuals,
        "external_counterfactual_diagnostics": (
            external_counterfactual_diagnostics
        ),
        "settings": {
            "top_k": args.top_k,
            "bootstrap": args.bootstrap,
            "seed": args.seed,
            "completeness_tolerance": args.completeness_tolerance,
            "completeness_absolute_floor": args.completeness_absolute_floor,
            "randomization_max_abs_spearman": randomization_threshold,
        },
        "run_compatibility": run_compatibility,
        "completeness": completeness,
        "faithfulness": faithfulness,
        "method_agreement": agreement,
        "stability": stability,
        "randomization": randomization,
        "randomization_predictions": randomization_predictions,
        "interpretation": {
            "motif_masking": (
                "Predictive occlusion of motif tokens and assigned atoms. "
                "Agreement compares attribution techniques, not independent "
                "chemical ground truth or relaxed chemical deletions."
            ),
            "conditional_latent_replacement": (
                "Non-independent endpoint used by conditional IG; agreement "
                "with conditional IG itself would be tautological."
            ),
            "loo_ranking_gain_auc": (
                "Ranking quality based on individual leave-one-out effects, not "
                "a cumulative deletion AUC."
            ),
            "randomization": (
                "Low attribution agreement after parameter randomization is "
                "desired and indicates dependence on learned model weights."
            ),
        },
    }
    with (save_dir / "validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(json_safe(report), handle, indent=2, allow_nan=False)

    if not args.no_plots:
        _make_plots(
            save_dir,
            completeness,
            faithfulness,
            stability,
            randomization,
        )

    print(f"Validated primary run: {primary_dir}")
    print(f"Saved validation report: {save_dir / 'validation_summary.json'}")
    if not masking_rows:
        print(
            "NOTE: no motif_masking_counterfactuals.csv was found; independent "
            "intervention faithfulness could not be evaluated."
        )
    if not stability:
        print(
            "NOTE: provide additional --run-dir values to evaluate seed, "
            "reference, or integration-step stability."
        )
    if not randomization:
        print(
            "NOTE: provide --randomized-run outputs generated with "
            "--randomize-parameters head/all for model-dependence checks."
        )
    if not args.external_counterfactuals:
        print(
            "NOTE: no chemistry-preserving external counterfactuals were "
            "provided."
        )
    return report


def main():
    validate(parse_args())


if __name__ == "__main__":
    main()
