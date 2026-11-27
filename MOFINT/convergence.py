"""Paired integration-resolution checks without changing existing MOFINT runs."""

from __future__ import annotations

from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from .validation import (
    compare_run_configs, completeness_summary, instance_key, json_safe,
    paired_metrics, read_csv_rows, write_csv_rows,
)


def integration_convergence(
    coarse_rows, fine_rows, coarse_config, fine_config, *,
    absolute_tolerance=1e-4, relative_tolerance=0.05, top_k=5,
):
    """Compare identical physical instances at two IG resolutions."""
    coarse_steps, fine_steps = int(coarse_config["ig_steps"]), int(fine_config["ig_steps"])
    if not 0 < coarse_steps < fine_steps:
        raise ValueError("Integration steps must be positive and strictly increasing")
    if not np.isfinite([absolute_tolerance, relative_tolerance]).all() or min(absolute_tolerance, relative_tolerance) < 0:
        raise ValueError("Convergence tolerances must be nonnegative")
    compatibility = compare_run_configs(coarse_config, fine_config)
    extra = ("ig_baseline", "seed", "randomize_parameters")
    if not compatibility["compatible"] or any(coarse_config.get(k) != fine_config.get(k) for k in extra):
        raise ValueError("Convergence runs differ in more than integration resolution")

    def index(rows):
        result = {}
        for row in rows:
            if row.get("method") not in {"token_ig", "conditional_ig"}:
                continue
            key = (row["method"], instance_key(row))
            if key in result:
                raise ValueError("Duplicate physical instance in convergence input")
            if not np.isfinite(float(row["score_property_units"])):
                raise ValueError("Nonfinite attribution in convergence input")
            result[key] = row
        return result

    coarse, fine = index(coarse_rows), index(fine_rows)
    if not coarse or set(coarse) != set(fine):
        raise ValueError("Convergence comparisons require identical complete instance coverage")
    grouped = defaultdict(list)
    for key, row in coarse.items():
        if "prediction_property_units" in row and "prediction_property_units" in fine[key]:
            if not np.isclose(float(row["prediction_property_units"]),
                              float(fine[key]["prediction_property_units"]), rtol=1e-6, atol=1e-6):
                raise ValueError("Observed predictions changed across integration resolutions")
        pair = {"sample_id": row["sample_id"], "score": float(row["score_property_units"]),
                "reference": float(fine[key]["score_property_units"])}
        grouped[(row["method"], "all")].append(pair)
        grouped[(row["method"], row["kind"])].append(pair)
    output = []
    for (method, kind), pairs in sorted(grouped.items()):
        difference = np.abs(np.asarray([p["score"] - p["reference"] for p in pairs]))
        reference = np.abs(np.asarray([p["reference"] for p in pairs]))
        limits = absolute_tolerance + relative_tolerance * reference
        output.append({
            "method": method, "kind": kind, "coarse_steps": coarse_steps,
            "fine_steps": fine_steps,
            **paired_metrics(pairs, top_k=top_k, bootstrap=0),
            "p95_absolute_score_change": float(np.quantile(difference, 0.95)),
            "max_absolute_score_change": float(np.max(difference)),
            "fraction_within_tolerance": float(np.mean(difference <= limits)),
            "absolute_tolerance_property_units": absolute_tolerance,
            "relative_tolerance": relative_tolerance,
        })
    return output


def _check_steps(steps):
    if len(steps) < 2 or any(step < 1 for step in steps) or sorted(set(steps)) != steps:
        raise ValueError("Provide at least two strictly increasing positive --steps values")


def _prepare_output(args, plan):
    from run_mofint_qmof_jupiter import digest, write_json

    root = Path(plan["output_root"])
    if args.output_root.is_relative_to(root):
        raise ValueError("Convergence output must be separate from the original run and snapshots")
    args.output_root.mkdir(parents=True, exist_ok=True)
    contract = {"source_plan": str(args.plan), "source_plan_sha256": digest(args.plan),
                "methods": "token_ig,conditional_ig"}
    with (args.output_root / "convergence.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = args.output_root / "convergence_plan.json"
        if path.exists():
            if json.loads(path.read_text()) != contract:
                raise ValueError("Convergence output belongs to different frozen inputs")
        else:
            allowed = {"logs", "cache", "convergence.lock"}
            if any(item.name not in allowed for item in args.output_root.iterdir()):
                raise ValueError("Convergence output already contains unrelated artifacts")
            write_json(path, contract)


def convergence_commands(plan, worker_index, gpu, output_root, steps):
    from run_mofint_qmof_jupiter import worker_commands

    _check_steps(steps)
    primary = list(worker_commands(plan, worker_index, gpu)[1][1])
    model = plan["models"][worker_index // 2]
    commands = []
    for count in steps:
        command = list(primary)
        output = output_root / model["label"] / f"shard_{worker_index % 2}" / f"ig_{count}"
        for flag, value in (("--methods", "token_ig,conditional_ig"),
                            ("--ig-steps", str(count)), ("--save-dir", str(output))):
            command[command.index(flag) + 1] = value
        commands.append((output, command))
    return commands


def run_convergence(args):
    from run_mofint_qmof_jupiter import digest, read_json, write_json

    _check_steps(args.steps)
    plan = read_json(args.plan)
    _prepare_output(args, plan)
    model = plan["models"][args.index // 2]
    required = {"config.json", "best_model_state.msgpack", "latent_mean.npy", "latent_std.npy"}
    if not required.issubset(model["snapshot_hashes"]):
        raise ValueError("Frozen snapshot hash manifest is incomplete")
    for name, expected in model["snapshot_hashes"].items():
        if digest(Path(model["snapshot"]) / name) != expected:
            raise ValueError("Frozen model snapshot changed")
    config = read_json(Path(model["snapshot"]) / "config.json")
    if config.get("target_key") != "outputs.pbe.bandgap":
        raise ValueError("This convergence workflow is restricted to QMOF band-gap inference")
    with (args.output_root / f"worker{args.index}.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A convergence worker is already active for this shard") from exc
        for output, command in convergence_commands(plan, args.index, args.gpu, args.output_root, args.steps):
            signature = hashlib.sha256(json.dumps(command).encode()).hexdigest()
            marker = output / "stage_complete.json"
            if marker.exists():
                if read_json(marker).get("command_sha256") != signature:
                    raise ValueError("Completed convergence stage settings changed")
                continue
            subprocess.run(command, check=True)
            write_json(marker, {"command_sha256": signature})


def summarize_convergence(args):
    from run_mofint_qmof_jupiter import merge_shards, read_json, write_json

    _check_steps(args.steps)
    plan = read_json(args.plan)
    _prepare_output(args, plan)
    for model in plan["models"]:
        base = args.output_root / model["label"]
        runs, complete = [], []
        for count in args.steps:
            output = base / f"ig_{count}"
            config = merge_shards(
                [base / f"shard_{index}" / f"ig_{count}" for index in range(2)],
                output, model["test_size"],
            )
            rows = read_csv_rows(output / "per_substructure_attributions.csv")
            runs.append((config, rows))
            for row in completeness_summary(
                read_csv_rows(output / "method_diagnostics.csv"),
                read_csv_rows(output / "conditional_counterfactuals.csv"),
            ):
                complete.append({"ig_steps": count, **row})
        comparisons = []
        for (coarse_config, coarse_rows), (fine_config, fine_rows) in zip(runs, runs[1:]):
            comparisons.extend(integration_convergence(
                coarse_rows, fine_rows, coarse_config, fine_config,
                absolute_tolerance=args.absolute_tolerance,
                relative_tolerance=args.relative_tolerance,
            ))
        write_csv_rows(base / "integration_convergence.csv", comparisons)
        write_csv_rows(base / "integration_completeness.csv", complete)
        write_json(base / "integration_convergence.json", json_safe({
            "source_plan": str(args.plan), "model": model["label"],
            "snapshot_hashes": model["snapshot_hashes"],
            "completeness_units": "normalized_output",
            "steps": args.steps, "comparisons": comparisons, "completeness": complete,
            "note": "Resolution stability is assessed separately from completeness and chemical validity.",
        }))
