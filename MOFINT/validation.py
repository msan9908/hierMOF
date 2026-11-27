from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


INSTANCE_KEY_FIELDS = (
    "sample_id",
    "kind",
    "instance_id",
    "parent_instance_id",
)


def read_csv_rows(path: str | Path, *, required: bool = True) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: str | Path, rows: Sequence[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(value, default=np.nan) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _normalized_key_value(value):
    if value in (None, "", "None", "nan"):
        return None
    text = str(value)
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def instance_key(row: Mapping) -> tuple:
    return tuple(_normalized_key_value(row.get(field)) for field in INSTANCE_KEY_FIELDS)


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    left = left[valid]
    right = right[valid]
    if len(left) < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return _correlation(_rankdata(left), _rankdata(right))


def _top_k_overlap(
    sample_ids: Sequence[str],
    scores: np.ndarray,
    references: np.ndarray,
    top_k: int,
) -> float:
    by_sample = defaultdict(list)
    for index, sample_id in enumerate(sample_ids):
        by_sample[str(sample_id)].append(index)
    overlaps = []
    for indices in by_sample.values():
        if len(indices) < 2:
            continue
        k = min(int(top_k), len(indices))
        predicted = set(
            np.asarray(indices)[np.argsort(-np.abs(scores[indices]))[:k]].tolist()
        )
        expected = set(
            np.asarray(indices)[np.argsort(-np.abs(references[indices]))[:k]].tolist()
        )
        overlaps.append(len(predicted & expected) / k)
    return float(np.mean(overlaps)) if overlaps else float("nan")


def _top_k_overlap_calibrated(
    sample_ids: Sequence[str],
    scores: np.ndarray,
    references: np.ndarray,
    top_k: int,
) -> tuple[float, float, float, int]:
    """Top-k overlap corrected for the overlap expected from random rankings."""
    by_sample = defaultdict(list)
    for index, sample_id in enumerate(sample_ids):
        by_sample[str(sample_id)].append(index)

    overlaps = []
    random_expectations = []
    for indices in by_sample.values():
        n_items = len(indices)
        k = min(int(top_k), n_items)
        if n_items < 2 or k >= n_items:
            continue
        local = np.asarray(indices)
        predicted = set(local[np.argsort(-np.abs(scores[indices]))[:k]].tolist())
        expected = set(
            local[np.argsort(-np.abs(references[indices]))[:k]].tolist()
        )
        overlaps.append(len(predicted & expected) / k)
        random_expectations.append(k / n_items)

    if not overlaps:
        return float("nan"), float("nan"), float("nan"), 0
    observed = float(np.mean(overlaps))
    random_expected = float(np.mean(random_expectations))
    denominator = 1.0 - random_expected
    gain = (
        (observed - random_expected) / denominator
        if denominator > 1e-12
        else float("nan")
    )
    return observed, random_expected, float(gain), len(overlaps)


def _within_structure_spearman(
    sample_ids: Sequence[str],
    scores: np.ndarray,
    references: np.ndarray,
) -> dict:
    by_sample = defaultdict(list)
    for index, sample_id in enumerate(sample_ids):
        by_sample[str(sample_id)].append(index)

    values = []
    for indices in by_sample.values():
        if len(indices) < 3:
            continue
        value = _spearman(scores[indices], references[indices])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return {
            "within_structure_spearman_n": 0,
            "within_structure_spearman_mean": float("nan"),
            "within_structure_spearman_median": float("nan"),
            "within_structure_spearman_q25": float("nan"),
            "within_structure_spearman_q75": float("nan"),
            "within_structure_positive_fraction": float("nan"),
        }
    array = np.asarray(values, dtype=float)
    return {
        "within_structure_spearman_n": len(values),
        "within_structure_spearman_mean": float(np.mean(array)),
        "within_structure_spearman_median": float(np.median(array)),
        "within_structure_spearman_q25": float(np.quantile(array, 0.25)),
        "within_structure_spearman_q75": float(np.quantile(array, 0.75)),
        "within_structure_positive_fraction": float(np.mean(array > 0.0)),
    }


def _ranking_gain_auc(
    sample_ids: Sequence[str],
    scores: np.ndarray,
    references: np.ndarray,
) -> float:
    """Normalized LOO-importance gain AUC; this is not cumulative deletion."""
    by_sample = defaultdict(list)
    for index, sample_id in enumerate(sample_ids):
        by_sample[str(sample_id)].append(index)
    normalized_aucs = []
    for indices in by_sample.values():
        if len(indices) < 2:
            continue
        truth = np.abs(references[indices])
        total = float(np.sum(truth))
        if total <= 0.0:
            continue
        predicted_order = np.argsort(-np.abs(scores[indices]))
        oracle_order = np.argsort(-truth)
        predicted_curve = np.concatenate([[0.0], np.cumsum(truth[predicted_order]) / total])
        oracle_curve = np.concatenate([[0.0], np.cumsum(truth[oracle_order]) / total])
        x = np.linspace(0.0, 1.0, len(predicted_curve))
        predicted_auc = float(np.trapz(predicted_curve, x))
        oracle_auc = float(np.trapz(oracle_curve, x))
        random_auc = 0.5
        denominator = oracle_auc - random_auc
        if denominator > 1e-12:
            normalized_aucs.append((predicted_auc - random_auc) / denominator)
    return float(np.mean(normalized_aucs)) if normalized_aucs else float("nan")


def _bootstrap_spearman(
    sample_ids: Sequence[str],
    scores: np.ndarray,
    references: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, int]:
    if replicates < 1:
        return float("nan"), float("nan"), 0
    grouped = defaultdict(list)
    for index, sample_id in enumerate(sample_ids):
        grouped[str(sample_id)].append(index)
    unique = sorted(grouped)
    if len(unique) < 2:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = [index for sample_id in sampled for index in grouped[sample_id]]
        value = _spearman(scores[indices], references[indices])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), 0
    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
        len(values),
    )


def paired_metrics(
    pairs: Sequence[Mapping],
    *,
    top_k: int = 5,
    bootstrap: int = 500,
    seed: int = 0,
) -> dict:
    valid = [
        row
        for row in pairs
        if np.isfinite(_float(row.get("score")))
        and np.isfinite(_float(row.get("reference")))
    ]
    if not valid:
        return {
            "n_instances": 0,
            "n_structures": 0,
            "pearson": float("nan"),
            "spearman": float("nan"),
            "spearman_ci_low": float("nan"),
            "spearman_ci_high": float("nan"),
            "bootstrap_valid": 0,
            "sign_agreement": float("nan"),
            "mae": float("nan"),
            "normalized_mae": float("nan"),
            "top_k_overlap": float("nan"),
            "top_k_overlap_nontrivial": float("nan"),
            "top_k_random_expectation": float("nan"),
            "top_k_overlap_gain": float("nan"),
            "top_k_nontrivial_structures": 0,
            "loo_ranking_gain_auc": float("nan"),
            **_within_structure_spearman([], np.asarray([]), np.asarray([])),
        }

    scores = np.asarray([_float(row["score"]) for row in valid], dtype=float)
    references = np.asarray(
        [_float(row["reference"]) for row in valid], dtype=float
    )
    sample_ids = [str(row["sample_id"]) for row in valid]
    nonzero_reference = np.abs(references) > 1e-12
    if np.any(nonzero_reference):
        sign_agreement = float(
            np.mean(
                np.sign(scores[nonzero_reference])
                == np.sign(references[nonzero_reference])
            )
        )
    else:
        sign_agreement = float("nan")
    ci_low, ci_high, bootstrap_valid = _bootstrap_spearman(
        sample_ids,
        scores,
        references,
        replicates=bootstrap,
        seed=seed,
    )
    mae = float(np.mean(np.abs(scores - references)))
    reference_scale = float(np.mean(np.abs(references)))
    top_k_nontrivial, top_k_random, top_k_gain, top_k_n = (
        _top_k_overlap_calibrated(
            sample_ids,
            scores,
            references,
            top_k,
        )
    )
    return {
        "n_instances": len(valid),
        "n_structures": len(set(sample_ids)),
        "pearson": _correlation(scores, references),
        "spearman": _spearman(scores, references),
        "spearman_ci_low": ci_low,
        "spearman_ci_high": ci_high,
        "bootstrap_valid": bootstrap_valid,
        "sign_agreement": sign_agreement,
        "mae": mae,
        "normalized_mae": mae / max(reference_scale, 1e-12),
        "top_k_overlap": _top_k_overlap(
            sample_ids,
            scores,
            references,
            top_k,
        ),
        "top_k_overlap_nontrivial": top_k_nontrivial,
        "top_k_random_expectation": top_k_random,
        "top_k_overlap_gain": top_k_gain,
        "top_k_nontrivial_structures": top_k_n,
        "loo_ranking_gain_auc": _ranking_gain_auc(
            sample_ids,
            scores,
            references,
        ),
        **_within_structure_spearman(sample_ids, scores, references),
    }


def completeness_summary(
    diagnostics: Sequence[Mapping],
    conditional_rows: Sequence[Mapping] = (),
    *,
    relative_tolerance: float = 0.05,
    absolute_floor: float = 1e-6,
) -> list[dict]:
    records = []
    for row in diagnostics:
        delta = _float(row.get("prediction_minus_baseline_model_units"))
        residual = _float(row.get("completeness_residual_model_units"))
        if np.isfinite(delta) and np.isfinite(residual):
            records.append((str(row.get("method", "unknown")), delta, residual))
    for row in conditional_rows:
        delta = _float(row.get("prediction_change_model_units"))
        residual = _float(row.get("completeness_residual_model_units"))
        if np.isfinite(delta) and np.isfinite(residual):
            records.append((str(row.get("method", "conditional_ig")), delta, residual))

    grouped = defaultdict(list)
    for method, delta, residual in records:
        relative = abs(residual) / max(abs(delta), float(absolute_floor))
        grouped[method].append((abs(residual), relative))

    out = []
    for method, values in sorted(grouped.items()):
        absolute = np.asarray([value[0] for value in values], dtype=float)
        relative = np.asarray([value[1] for value in values], dtype=float)
        out.append({
            "method": method,
            "n": len(values),
            "median_absolute_residual": float(np.median(absolute)),
            "p95_absolute_residual": float(np.quantile(absolute, 0.95)),
            "median_relative_residual": float(np.median(relative)),
            "p95_relative_residual": float(np.quantile(relative, 0.95)),
            "max_relative_residual": float(np.max(relative)),
            "fraction_within_tolerance": float(
                np.mean(relative <= relative_tolerance)
            ),
            "relative_tolerance": float(relative_tolerance),
            "passes_p95_tolerance": bool(
                np.quantile(relative, 0.95) <= relative_tolerance
            ),
        })
    return out


def _reference_lookup(
    rows: Sequence[Mapping],
    *,
    value_fields: Sequence[str],
) -> tuple[dict[tuple, float], dict[tuple, float]]:
    exact = {}
    parent_agnostic = {}
    for row in rows:
        value = float("nan")
        for field in value_fields:
            value = _float(row.get(field))
            if np.isfinite(value):
                break
        if np.isfinite(value):
            key = instance_key(row)
            exact[key] = value
            parent_agnostic[key[:3]] = value
    return exact, parent_agnostic


def faithfulness_against_reference(
    attribution_rows: Sequence[Mapping],
    reference_rows: Sequence[Mapping],
    *,
    reference_name: str,
    reference_value_fields: Sequence[str] = (
        "observed_property_change",
        "prediction_change_property_units",
        "score_property_units",
    ),
    independent_reference: bool,
    excluded_methods: Iterable[str] = (),
    top_k: int = 5,
    bootstrap: int = 500,
    seed: int = 0,
) -> list[dict]:
    lookup, parent_agnostic_lookup = _reference_lookup(
        reference_rows,
        value_fields=reference_value_fields,
    )
    excluded = {str(method) for method in excluded_methods}
    grouped = defaultdict(list)
    for row in attribution_rows:
        method = str(row.get("method", "unknown"))
        if method in excluded:
            continue
        key = instance_key(row)
        reference = lookup.get(key, parent_agnostic_lookup.get(key[:3]))
        if reference is None:
            continue
        score = _float(row.get("score_property_units"))
        if not np.isfinite(score):
            continue
        kind = str(row.get("kind", "unknown"))
        pair = {
            "sample_id": str(row.get("sample_id")),
            "score": score,
            "reference": reference,
        }
        grouped[(method, "all")].append(pair)
        grouped[(method, kind)].append(pair)

    output = []
    for (method, kind), pairs in sorted(grouped.items()):
        row = {
            "reference": reference_name,
            "independent_reference": bool(independent_reference),
            "method": method,
            "kind": kind,
        }
        row.update(
            paired_metrics(
                pairs,
                top_k=top_k,
                bootstrap=bootstrap,
                seed=seed,
            )
        )
        output.append(row)
    return output


def method_agreement(
    attribution_rows: Sequence[Mapping],
    *,
    top_k: int = 5,
    bootstrap: int = 500,
    seed: int = 0,
) -> list[dict]:
    methods = sorted({str(row.get("method")) for row in attribution_rows})
    output = []
    for left_method, right_method in combinations(methods, 2):
        left_rows = [
            row for row in attribution_rows if str(row.get("method")) == left_method
        ]
        right_lookup = {
            instance_key(row): _float(row.get("score_property_units"))
            for row in attribution_rows
            if str(row.get("method")) == right_method
        }
        grouped = defaultdict(list)
        for row in left_rows:
            key = instance_key(row)
            if key not in right_lookup:
                continue
            kind = str(row.get("kind", "unknown"))
            pair = {
                "sample_id": str(row.get("sample_id")),
                "score": _float(row.get("score_property_units")),
                "reference": right_lookup[key],
            }
            grouped["all"].append(pair)
            grouped[kind].append(pair)
        for kind, pairs in sorted(grouped.items()):
            result = {
                "method_a": left_method,
                "method_b": right_method,
                "kind": kind,
            }
            result.update(
                paired_metrics(
                    pairs,
                    top_k=top_k,
                    bootstrap=bootstrap,
                    seed=seed,
                )
            )
            output.append(result)
    return output


def stability_against_run(
    primary_rows: Sequence[Mapping],
    repeated_rows: Sequence[Mapping],
    *,
    repeated_run: str,
    top_k: int = 5,
    bootstrap: int = 500,
    seed: int = 0,
) -> list[dict]:
    repeated_lookup = {
        (str(row.get("method")), instance_key(row)): _float(
            row.get("score_property_units")
        )
        for row in repeated_rows
    }
    grouped = defaultdict(list)
    for row in primary_rows:
        method = str(row.get("method", "unknown"))
        key = (method, instance_key(row))
        if key not in repeated_lookup:
            continue
        kind = str(row.get("kind", "unknown"))
        pair = {
            "sample_id": str(row.get("sample_id")),
            "score": _float(row.get("score_property_units")),
            "reference": repeated_lookup[key],
        }
        grouped[(method, "all")].append(pair)
        grouped[(method, kind)].append(pair)

    output = []
    for (method, kind), pairs in sorted(grouped.items()):
        result = {
            "repeated_run": repeated_run,
            "method": method,
            "kind": kind,
        }
        result.update(
            paired_metrics(
                pairs,
                top_k=top_k,
                bootstrap=bootstrap,
                seed=seed,
            )
        )
        output.append(result)
    return output


def randomization_against_run(
    primary_rows: Sequence[Mapping],
    randomized_rows: Sequence[Mapping],
    *,
    randomized_run: str,
    randomization_mode: str,
    max_abs_spearman: float = 0.3,
    top_k: int = 5,
    bootstrap: int = 500,
    seed: int = 0,
) -> list[dict]:
    """Measure whether explanations change after model-parameter randomization."""
    rows = stability_against_run(
        primary_rows,
        randomized_rows,
        repeated_run=randomized_run,
        top_k=top_k,
        bootstrap=bootstrap,
        seed=seed,
    )
    output = []
    for row in rows:
        result = dict(row)
        result["randomized_run"] = result.pop("repeated_run")
        result["randomization_mode"] = str(randomization_mode)
        spearman = _float(result.get("spearman"))
        result["max_abs_spearman"] = float(max_abs_spearman)
        result["passes_model_dependence"] = bool(
            np.isfinite(spearman) and abs(spearman) <= max_abs_spearman
        )
        output.append(result)
    return output


def prediction_agreement_between_runs(
    primary_rows: Sequence[Mapping],
    comparison_rows: Sequence[Mapping],
    *,
    comparison_run: str,
) -> dict:
    """Compare one prediction per structure between two attribution runs."""
    primary = {}
    comparison = {}
    for row in primary_rows:
        value = _float(row.get("prediction_property_units"))
        if np.isfinite(value):
            primary.setdefault(str(row.get("sample_id")), value)
    for row in comparison_rows:
        value = _float(row.get("prediction_property_units"))
        if np.isfinite(value):
            comparison.setdefault(str(row.get("sample_id")), value)
    shared = sorted(set(primary) & set(comparison))
    if not shared:
        return {
            "comparison_run": comparison_run,
            "n_structures": 0,
            "prediction_pearson": float("nan"),
            "prediction_mae": float("nan"),
            "prediction_mean_signed_change": float("nan"),
        }
    left = np.asarray([primary[key] for key in shared], dtype=float)
    right = np.asarray([comparison[key] for key in shared], dtype=float)
    absolute_change = np.abs(left - right)
    return {
        "comparison_run": comparison_run,
        "n_structures": len(shared),
        "prediction_pearson": _correlation(left, right),
        "prediction_mae": float(np.mean(absolute_change)),
        "prediction_mean_signed_change": float(np.mean(right - left)),
    }


def _bool(value, *, default: bool | None = None) -> bool | None:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot interpret {value!r} as a boolean")


def validate_external_counterfactual_rows(
    rows: Sequence[Mapping],
) -> tuple[list[dict], dict]:
    """Validate and filter chemistry-preserving counterfactual observations."""
    required = {"sample_id", "kind", "instance_id"}
    value_fields = (
        "observed_property_change",
        "prediction_change_property_units",
    )
    valid = []
    excluded_invalid = 0
    relaxed = 0
    sources = defaultdict(int)
    for index, row in enumerate(rows, start=2):
        missing = sorted(
            field for field in required if row.get(field) in (None, "")
        )
        if missing:
            raise ValueError(
                f"External counterfactual row {index} is missing {missing}"
            )
        if not any(np.isfinite(_float(row.get(field))) for field in value_fields):
            raise ValueError(
                f"External counterfactual row {index} has no finite property change"
            )
        chemically_valid = _bool(row.get("chemically_valid"), default=True)
        if not chemically_valid:
            excluded_invalid += 1
            continue
        if _bool(row.get("relaxed"), default=False):
            relaxed += 1
        source = str(row.get("source") or "unspecified")
        sources[source] += 1
        valid.append(dict(row))

    diagnostics = {
        "n_rows": len(rows),
        "n_chemically_valid": len(valid),
        "n_excluded_invalid": excluded_invalid,
        "n_relaxed": relaxed,
        "sources": dict(sorted(sources.items())),
    }
    return valid, diagnostics


def _binary_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    positive = labels == 1
    negative = labels == 0
    if not np.any(positive) or not np.any(negative):
        return float("nan")
    ranks = _rankdata(scores)
    n_positive = int(np.sum(positive))
    n_negative = int(np.sum(negative))
    rank_sum = float(np.sum(ranks[positive]))
    return (
        rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)


def json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def load_run_config(run_dir: str | Path) -> dict:
    path = Path(run_dir) / "interpret_config.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def compare_run_configs(primary: Mapping, repeated: Mapping) -> dict:
    fields = (
        "model_dir",
        "node_model_dir",
        "linker_model_dir",
        "resolved_dataset",
        "model_name",
        "target_key",
        "target_mean",
        "target_scale",
        "split",
        "token_types",
        "selected_structures",
        "motif_row_field",
        "training_seed",
        "split_seed",
        "dataset_split_digests",
        "selected_ids_sha256",
        "normalization",
        "feature_normalization",
        "latent_normalizer_hashes",
        "remove_rare_atoms",
        "common_hierarchy_filter",
    )
    differences = {
        field: {"primary": primary.get(field), "repeated": repeated.get(field)}
        for field in fields
        if primary.get(field) != repeated.get(field)
    }
    return {"compatible": not differences, "differences": differences}
