"""Validate and restore saved train/validation/test membership without replacement."""

import hashlib
import json
from pathlib import Path


def read_split(path):
    content = Path(path).read_bytes()
    manifest = json.loads(content)
    partitions = manifest.get("partitions", {})
    if set(partitions) != {"train", "validation", "test"}:
        raise ValueError("Split file must define train, validation and test partitions")
    seen = set()
    for name, ids in partitions.items():
        allow_empty = name == "validation" and manifest.get("protocol") == "ws24_outer_refit_cv"
        if not isinstance(ids, list) or (not ids and not allow_empty) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError(f"Invalid IDs in {name}")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate IDs or leakage between benchmark partitions")
        seen.update(ids)
        if "segmented_available" in manifest:
            available = manifest["segmented_available"].get(name, [])
            if len(set(available)) != len(available) or not set(available).issubset(ids):
                raise ValueError("Segmented IDs must be a unique subset of the requested partition")
    return manifest, hashlib.sha256(content).hexdigest()


def split_by_membership(dataset, path):
    manifest, digest = read_split(path)
    lookup = {}
    for example in dataset:
        key = str(example["qmof_id"])
        if key in lookup:
            raise ValueError(f"Duplicate dataset ID: {key}")
        lookup[key] = example
    splits, report = [], {}
    for name in ("train", "validation", "test"):
        requested = manifest["partitions"][name]
        retained = [key for key in requested if key in lookup]
        if manifest.get("require_all_ids") and len(retained) != len(requested):
            raise ValueError(f"Required benchmark cohort changed after filtering: {name}")
        if not retained and not (name == "validation" and manifest.get("protocol") == "ws24_outer_refit_cv"):
            raise ValueError(f"No eligible examples in benchmark {name}")
        splits.append([lookup[key] for key in retained])
        segmented = set(manifest.get("segmented_available", {}).get(name, requested))
        report[name] = {"requested": len(requested), "segmented_available": len(segmented),
                        "training_eligible": len(retained),
                        "missing_after_all_filters": [key for key in requested if key not in lookup]}
    info = {"protocol": manifest.get("protocol", "explicit_ids"),
            "split_sha256": digest, "reference": manifest.get("reference"),
            "membership": "fixed_across_training_seeds", "partitions": report,
            "replacement": False}
    if "dataset_sha256" in manifest:
        info["dataset_sha256"] = manifest["dataset_sha256"]
    return (*splits, info)
