from __future__ import annotations

import csv
import gzip
import hashlib
import inspect
import json
import os
import tempfile
from collections import defaultdict
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np


KIND_NAME = {0: "motif", 1: "linker", 2: "node"}
NAME_KIND = {v: k for k, v in KIND_NAME.items()}
_RETIRED_GRADIENT_OPTIONS = ("gradient_check_coordinates", "gradient_check_epsilon")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, value):
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _comparison_contract(contract):
    normalized = json.loads(json.dumps(contract))
    arguments = normalized.get("arguments")
    if isinstance(arguments, dict):
        for name in _RETIRED_GRADIENT_OPTIONS:
            arguments.pop(name, None)
    return normalized


class AttributionProgress:
    """Save complete per-MOF scores and reject incompatible restarts."""

    def __init__(self, directory, contract):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "contract.json"
        if not path.exists():
            _atomic_json(path, contract)
        elif _comparison_contract(load_json(path)) != _comparison_contract(contract):
            raise ValueError(
                "Attribution resume settings or checkpoint inputs changed. "
                "Use the original inputs or a new save directory."
            )

    def _path(self, sample_id):
        digest = hashlib.sha256(str(sample_id).encode()).hexdigest()
        return self.directory / f"{digest}.json"

    def load(self, sample_id):
        path = self._path(sample_id)
        if not path.exists():
            return None
        payload = load_json(path)
        if payload.get("sample_id") != str(sample_id):
            raise ValueError(f"Attribution progress ID mismatch: {path}")
        return payload["rows"]

    def save(self, sample_id, rows):
        _atomic_json(self._path(sample_id), {"sample_id": str(sample_id), "rows": rows})


def randomize_model_parameters(params, *, mode, seed):
    """Randomize the output head or all floating leaves for sanity controls."""
    mode = str(mode).lower()
    if mode == "none":
        return params
    if mode not in {"head", "all"}:
        raise ValueError(f"Unsupported parameter-randomization mode: {mode!r}")

    import jax
    import jax.numpy as jnp
    from flax import core
    from flax.traverse_util import flatten_dict, unflatten_dict

    was_frozen = isinstance(params, core.FrozenDict)
    flattened = flatten_dict(core.unfreeze(params))
    selected = []
    for path, value in flattened.items():
        is_float = jnp.issubdtype(jnp.asarray(value).dtype, jnp.floating)
        is_selected = mode == "all" or (path and path[0] == "fc_out")
        if is_float and is_selected:
            selected.append(path)
    if not selected:
        raise ValueError(
            f"Parameter randomization mode {mode!r} selected no floating leaves"
        )

    keys = jax.random.split(jax.random.PRNGKey(int(seed)), len(selected))
    randomized = dict(flattened)
    for path, key in zip(selected, keys):
        value = jnp.asarray(flattened[path])
        scale = jnp.std(value)
        scale = jnp.where(scale > 1e-8, scale, jnp.asarray(0.02, value.dtype))
        randomized[path] = jax.random.normal(
            key,
            shape=value.shape,
            dtype=value.dtype,
        ) * scale

    output = unflatten_dict(randomized)
    return core.freeze(output) if was_frozen else output


def _optional_int(value, *, field_name):
    """Convert a saved optional integer without turning disabled into a cap."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Saved config field {field_name!r} must be an integer or null; "
            f"got {value!r}"
        ) from exc


def _resolve_motif_row_field(cfg, explicit_value=None):
    """Resolve the exact saved row field; never infer from frame contents."""
    saved_value = cfg.get("motif_row_field")
    if explicit_value is not None and saved_value is not None:
        if str(explicit_value) != str(saved_value):
            raise ValueError(
                "The requested --motif-row-field conflicts with the trained "
                f"model config: requested={explicit_value!r}, "
                f"saved={saved_value!r}"
            )
    value = explicit_value if explicit_value is not None else saved_value
    allowed = {"motif_row_id", "source_motif_id"}
    if value not in allowed:
        raise ValueError(
            "MOFINT requires the exact motif-row field used during training. "
            "The saved config does not provide a valid motif_row_field; pass "
            "--motif-row-field explicitly. Automatic fallback is forbidden."
        )
    return str(value)


def _resolve_replication_settings(cfg):
    """Recover the explicit cell-replication policy saved by training."""
    info = cfg.get("replication_info")
    if not isinstance(info, dict):
        raise ValueError(
            "The trained config is missing replication_info, so MOFINT cannot "
            "know whether training replicated unit cells. Re-run with a model "
            "config produced by the current trainer; no replication fallback "
            "is permitted."
        )
    if "enabled" not in info or "cutoff" not in info:
        raise ValueError(
            "Saved replication_info must contain both 'enabled' and 'cutoff'"
        )
    enabled = bool(info["enabled"])
    cutoff = float(info["cutoff"])
    if cutoff <= 0.0:
        raise ValueError(f"Saved replication cutoff must be positive, got {cutoff}")
    return enabled, cutoff


def _resolve_feature_normalization(cfg):
    """Recover the latent normalization used to train the checkpoint."""
    info = cfg.get("latent_normalization")
    if info is None:
        # Configs predating per-token-type normalization were unambiguously
        # trained with one global per-feature statistic.
        return "global_per_feature"
    if not isinstance(info, dict) or "scheme" not in info:
        raise ValueError(
            "Saved latent_normalization must be an object containing 'scheme'"
        )
    scheme = str(info["scheme"])
    allowed = {"per_token_type_per_feature", "global_per_feature"}
    if scheme not in allowed:
        raise ValueError(
            f"Unsupported saved latent normalization scheme {scheme!r}; "
            f"expected one of {sorted(allowed)}"
        )
    return scheme


def _resolve_dataset_settings(cfg, args, model_dir):
    """Recover training membership independently of attribution randomness."""
    from MOFMOD.benchmark import read_split

    if cfg.get("seed") is None:
        raise ValueError("The saved model config is missing its training seed")
    settings = {
        "seed": int(cfg["seed"]),
        "common_hierarchy_filter": bool(cfg.get("common_hierarchy_filter", False)),
        "train_fraction": float(cfg.get("train_fraction", 1.0)),
        "train_size": _optional_int(
            cfg.get("requested_train_size", cfg.get("train_subset_size")),
            field_name="requested_train_size",
        ),
    }
    rare_info = cfg.get("rare_atom_info") or {}
    if "remove_rare_atoms" in cfg:
        remove_rare_atoms = bool(cfg["remove_rare_atoms"])
    elif "enabled" in rare_info:
        remove_rare_atoms = bool(rare_info["enabled"])
    elif rare_info:
        # Training records input_size when filtering removes species. If none
        # are rare, the enabled branch omits removed and the disabled one sets 0.
        remove_rare_atoms = (
            "input_size" in rare_info
            or bool(rare_info.get("rare_atoms"))
            or "removed" not in rare_info
        )
    elif getattr(args, "no_remove_rare_atoms", False):
        remove_rare_atoms = False
    else:
        raise ValueError("The saved model config is missing its rare-element filtering policy")
    if getattr(args, "no_remove_rare_atoms", False) and remove_rare_atoms:
        raise ValueError("--no-remove-rare-atoms conflicts with the saved training policy")
    settings["remove_rare_atoms"] = remove_rare_atoms

    explicit_split = getattr(args, "split_file", None)
    recorded_split = Path(model_dir) / "split_manifest.json"
    split_path = (
        Path(explicit_split).expanduser().resolve() if explicit_split
        else recorded_split if recorded_split.is_file()
        else Path(cfg["split_file"]).expanduser() if cfg.get("split_file")
        else None
    )
    if split_path is not None:
        manifest, digest = read_split(split_path)
        recorded = (manifest.get("protocol") == "recorded_training_split"
                    or bool(cfg.get("cv_refit")) and split_path == recorded_split)
        expected_digest = (cfg.get("benchmark") or {}).get("split_sha256")
        if expected_digest and not recorded and digest != expected_digest:
            raise ValueError("The supplied split file differs from the saved benchmark split")
        if settings["train_size"] is not None or settings["train_fraction"] != 1.0:
            if not recorded:
                raise ValueError("A subsampled model requires its recorded split_manifest.json")
        settings.update(split_file=str(split_path), train_fraction=1.0, train_size=None)
        if cfg.get("cv_refit"):
            raise ValueError(
                "This standalone release does not load private cross-validation workflows. "
                "Use a standard training snapshot with its saved preprocessing and split."
            )
    else:
        if cfg.get("benchmark"):
            raise FileNotFoundError(
                "The model uses an explicit benchmark split. Restore split_manifest.json "
                "in the model directory or provide the original --split-file."
            )
        settings["split_seed"] = _optional_int(
            cfg.get("split_seed"), field_name="split_seed"
        )
    return settings


def _verify_dataset_membership(cfg, datasets, training, split_file=None):
    """Reject missing, reordered or reassigned training and evaluation MOFs."""
    names = ("train", "validation", "test")
    counts = ("train_size", "val_size", "test_size")
    digests = {}
    expected_digests = cfg.get("split_digests") or {}
    manifest = load_json(split_file) if split_file is not None else None
    for name, count_key, dataset in zip(names, counts, datasets):
        if cfg.get(count_key) is not None and len(dataset) != int(cfg[count_key]):
            raise ValueError(f"Reconstructed {name} size differs from saved {count_key}")
        digests[name] = training.split_id_digest(dataset)
        if name in expected_digests and digests[name] != expected_digests[name]:
            raise ValueError(f"Reconstructed {name} membership differs from the saved split digest")
        if manifest is not None and manifest.get("protocol") == "recorded_training_split":
            ids = [str(example["qmof_id"]) for example in dataset]
            if ids != manifest["partitions"][name]:
                raise ValueError(f"Reconstructed {name} membership differs from the recorded split")
    return digests


def _build_mofmod_helper_args(train_cli, args):
    """Build path/latent arguments from the current mofmod_train CLI defaults.

    This deliberately avoids maintaining a second hand-written Namespace in
    MOFINT. If mofmod_train adds a new path field, parse_args() supplies its
    default automatically. MOFINT then overrides only values relevant to the
    attribution run.
    """
    import sys

    old_argv = sys.argv
    try:
        sys.argv = [getattr(train_cli, "__file__", "mofmod_train.py")]
        helper_args = train_cli.parse_args()
    finally:
        sys.argv = old_argv

    override_fields = (
        "data_dir",
        "dataset",
        "fg_type_map",
        "node_model_dir",
        "linker_model_dir",
        "node_config",
        "node_topologies",
        "node_checkpoint",
        "node_atom_vocab",
        "node_coord_vocab",
        "linker_config",
        "linker_map",
        "motif_vocab",
        "linker_checkpoint",
        "node_latent_batch_size",
        "linker_latent_batch_size",
    )

    for name in override_fields:
        if not hasattr(args, name):
            continue
        value = getattr(args, name)
        if value is not None:
            setattr(helper_args, name, value)

    return helper_args




def _extract_model_config(cfg, train_cli, helper_args, model_dir, model_name, task_type):
    """Recover MOFMOD architecture kwargs from nested or flat saved configs.

    Preferred layout is cfg["model_config"]. Older runs may store architecture
    fields directly at the top level. We start from the current mofmod_train
    defaults for the requested model, then overlay every saved architecture key.
    """
    candidate_dicts = []

    def recover_normalization(candidate, source):
        from MOFMOD.normalization import saved_normalization

        result = dict(candidate)
        combined = {**cfg, **source, "model_config": result}
        result["normalization"] = saved_normalization(combined)
        return result

    nested = cfg.get("model_config")
    if isinstance(nested, dict) and nested:
        print("MOFINT config layout: nested model_config")
        return recover_normalization(nested, cfg)

    for key in ("model_kwargs", "architecture", "model_args", "config"):
        value = cfg.get(key)
        if isinstance(value, dict):
            candidate_dicts.append((f"config.json:{key}", value))

    for filename in ("model_config.json", "training_config.json", "args.json"):
        path = model_dir / filename
        if not path.is_file():
            continue
        try:
            extra = load_json(path)
        except Exception:
            continue
        if not isinstance(extra, dict):
            continue
        nested_extra = extra.get("model_config")
        if isinstance(nested_extra, dict) and nested_extra:
            print(f"MOFINT config layout: {filename}:model_config")
            return recover_normalization(nested_extra, extra)
        candidate_dicts.append((filename, extra))

    helper_args.model = model_name
    helper_args.task_type = task_type
    helper_args.num_classes = cfg.get("num_classes", getattr(helper_args, "num_classes", None))

    try:
        defaults = dict(train_cli.get_model_config(helper_args))
    except Exception as exc:
        raise RuntimeError(
            "Could not construct default model_config from the current "
            "mofmod_train.py. The trained config also has no nested "
            f"model_config. Original error: {exc}"
        ) from exc

    sources = [("config.json top level", cfg)] + candidate_dicts
    # Do not inherit the new training default when recovering a historical flat config.
    defaults["normalization"] = "legacy_batch"
    used = []
    for source_name, source in sources:
        for key in tuple(defaults.keys()):
            if key in source and source[key] is not None:
                defaults[key] = source[key]
                used.append((source_name, key))

    if used:
        source_names = sorted({name for name, _ in used})
        print("MOFINT config layout: flat/partial architecture fields")
        print("  architecture sources:", ", ".join(source_names))
        print("  recovered saved fields:", ", ".join(sorted({k for _, k in used})))
    else:
        print("WARNING: config.json contains no recognizable architecture fields.")
        print("MOFINT is falling back to current mofmod_train.py defaults for", model_name)
        print("If checkpoint deserialization fails, the trained architecture differs")
        print("from those defaults and its original model configuration is required.")

    return recover_normalization(defaults, {})


def _frame_id(frame):
    return str(
        frame.info.get(
            "qmof_id",
            frame.info.get("record_id", frame.info.get("name", "")),
        )
    )


def _filter_meta_for_token_mode(meta, token_mode):
    if token_mode in (None, "all", "node_motif_linker"):
        return meta
    if token_mode == "node_linker":
        return [x for x in meta if x["kind_id"] in (1, 2)]
    if token_mode == "node_motif":
        return [x for x in meta if x["kind_id"] in (0, 2)]
    raise ValueError(f"Unsupported token_mode for metadata: {token_mode}")


def build_base_token_metadata(
    frame,
    node_latent_lib,
    linker_latent_lib,
    fg_type_map,
    motif_row_field,
    training,
    latents,
):
    prepared_frame = training.prepare_frame_motif_rows(frame, motif_row_field)
    parsed = latents.parse_segmented_frame(prepared_frame)
    encoded = latents.attach_type_latents(
        parsed,
        node_latent_library=node_latent_lib,
        linker_latent_library=linker_latent_lib,
    )
    encoded = latents.match_fg_to_motifs(
        encoded,
        fg_type_map=fg_type_map,
    )

    fg_by_id = {int(fg.fg_inst_id): fg for fg in encoded.fg_instances}
    out = []

    for linker in encoded.linker_instances:
        for motif in training._matched_motifs(linker):
            fg_id = int(motif.fg_inst_id)
            fg = fg_by_id.get(fg_id)
            out.append({
                "kind_id": 0,
                "kind": "motif",
                "type_value": None if fg is None else int(fg.fg_type_id),
                "instance_id": fg_id,
                "parent_instance_id": int(linker.fragment_inst_id),
                "label": str(getattr(motif, "motif_type", "")),
            })

    for linker in encoded.linker_instances:
        out.append({
            "kind_id": 1,
            "kind": "linker",
            "type_value": int(linker.linker_type_id),
            "instance_id": int(linker.fragment_inst_id),
            "parent_instance_id": None,
            "label": "",
        })

    for node in encoded.node_instances:
        out.append({
            "kind_id": 2,
            "kind": "node",
            "type_value": int(node.node_type_id),
            "instance_id": int(node.fragment_inst_id),
            "parent_instance_id": None,
            "label": "",
        })

    return out


def collect_metadata_for_ids(
    dataset_path,
    wanted_ids,
    node_latent_lib,
    linker_latent_lib,
    fg_type_map,
    token_mode,
    motif_row_field,
    training,
    latents,
    *,
    metadata_api=None,
):
    """Scan extxyz forward and parse only the requested frames."""
    from ase.io import read
    from ase.io.extxyz import key_val_str_to_dict

    wanted = {str(value) for value in wanted_ids}
    if not wanted:
        return {}
    if metadata_api is None:
        frame_id = _frame_id
        build = build_base_token_metadata
        filter_mode = _filter_meta_for_token_mode
    else:
        frame_id = metadata_api._frame_id
        build = metadata_api.build_base_token_metadata
        filter_mode = metadata_api._filter_meta_for_token_mode

    path = Path(dataset_path)
    opener = gzip.open if path.suffix == ".gz" else open
    found = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        header = handle.readline()
        frame_index = 0
        while header:
            if not header.strip():
                header = handle.readline()
                continue
            try:
                count = int(header)
                if count < 0:
                    raise ValueError("negative atom count")
            except ValueError as exc:
                raise ValueError(f"Invalid extxyz atom count at frame {frame_index}") from exc
            comment = handle.readline()
            atoms = [handle.readline() for _ in range(count)]
            if not comment or any(not line for line in atoms):
                raise ValueError(f"Truncated extxyz frame {frame_index} in {path}")
            following = handle.readline()
            vectors = []
            while following.lstrip().startswith("VEC"):
                vectors.append(following)
                following = handle.readline()
            sid = frame_id(SimpleNamespace(info=key_val_str_to_dict(comment)))
            if sid in wanted:
                frame_text = header + comment + "".join(atoms + vectors)
                frame = read(StringIO(frame_text), index=0, format="extxyz")
                meta = build(
                    frame, node_latent_lib, linker_latent_lib, fg_type_map,
                    motif_row_field, training, latents,
                )
                found[sid] = filter_mode(meta, token_mode)
                print(f"Metadata: {len(found)}/{len(wanted)} selected structures "
                      f"after {frame_index + 1} frames", flush=True)
                if len(found) == len(wanted):
                    return found
            frame_index += 1
            if frame_index % 2000 == 0:
                print(f"Metadata scan: {frame_index} frames, "
                      f"{len(found)}/{len(wanted)} found", flush=True)
            header = following
    missing = sorted(wanted - found.keys())
    raise ValueError(f"Metadata missing for {len(missing)} requested structures: {missing[:10]}")


def make_replicated_metadata(base_meta, ex):
    total_rep = int(ex.get("total_rep", 1))
    n_actual = int(np.asarray(ex["h"]).shape[0])
    if not base_meta:
        return []
    if len(base_meta) * total_rep != n_actual:
        raise ValueError(
            f"Token metadata mismatch for {ex.get('qmof_id')}: "
            f"base={len(base_meta)}, replicas={total_rep}, h_tokens={n_actual}."
        )

    out = []
    token_index = 0
    for rep in range(total_rep):
        for item in base_meta:
            row = dict(item)
            row["replica_index"] = rep
            row["token_index"] = token_index
            out.append(row)
            token_index += 1
    return out


def group_physical_instances(metadata, selected_kinds):
    """Group token metadata by physical instance across periodic replicas."""
    selected = {int(kind) for kind in selected_kinds}
    groups = defaultdict(list)
    for item in metadata:
        if int(item["kind_id"]) not in selected:
            continue
        key = (
            int(item["kind_id"]),
            item["instance_id"],
            item["parent_instance_id"],
        )
        groups[key].append(item)
    return list(groups.values())


def build_ig_baseline(h, type_id, token_mask, selected_kinds, baseline_mode, stats, jnp):
    baseline = h
    for k in selected_kinds:
        reference = 0 if baseline_mode == "zero" else stats[int(k)].mean
        mask = (type_id == int(k)) & (token_mask > 0)
        baseline = jnp.where(mask[..., None], jnp.asarray(reference, dtype=h.dtype), baseline)
    return baseline


def _padded_groups(groups, size):
    """Keep batch shapes fixed and return the unpadded group count."""
    for start in range(0, len(groups), size):
        chunk = groups[start : start + size]
        yield chunk + [chunk[-1]] * (size - len(chunk)), len(chunk)


def _token_indices(group):
    return [int(item["token_index"]) for item in group]


def _score_diagnostic(sample_id, method, prediction, scores):
    return {
        "sample_id": sample_id,
        "method": method,
        "prediction_model_units": prediction,
        "baseline_prediction_model_units": "",
        "attribution_sum_model_units": float(np.sum(scores)),
        "prediction_minus_baseline_model_units": "",
        "completeness_residual_model_units": "",
        "completeness_residual_property_units": "",
    }


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fieldnames})


def aggregate_instances(token_rows):
    groups = defaultdict(list)
    for r in token_rows:
        key = (
            r["sample_id"], r["method"], r["kind"], r["kind_id"],
            r["type_value"], r["instance_id"], r["parent_instance_id"], r["label"],
        )
        groups[key].append(r)

    out = []
    for key, rows in groups.items():
        sample_id, method, kind, kind_id, type_value, instance_id, parent_id, label = key
        scores_model = np.asarray([float(x["score_model_units"]) for x in rows])
        scores_raw = np.asarray([float(x["score_property_units"]) for x in rows])
        out.append({
            "sample_id": sample_id,
            "method": method,
            "kind": kind,
            "kind_id": kind_id,
            "type_value": type_value,
            "instance_id": instance_id,
            "parent_instance_id": parent_id,
            "label": label,
            "n_periodic_copies": len(rows),
            "score_model_units": float(scores_model.sum()),
            "score_property_units": float(scores_raw.sum()),
            "abs_score_property_units": float(abs(scores_raw.sum())),
            "prediction_property_units": rows[0]["prediction_property_units"],
            "target_property_units": rows[0]["target_property_units"],
        })
    return out


def aggregate_types(instance_rows):
    groups = defaultdict(list)
    for r in instance_rows:
        key = (r["method"], r["kind"], r["kind_id"], r["type_value"], r["label"])
        groups[key].append(r)

    out = []
    for key, rows in groups.items():
        method, kind, kind_id, type_value, label = key
        vals = np.asarray([float(x["score_property_units"]) for x in rows], dtype=float)
        structures = {x["sample_id"] for x in rows}
        out.append({
            "method": method,
            "kind": kind,
            "kind_id": kind_id,
            "type_value": type_value,
            "label": label,
            "n_instances": len(rows),
            "n_structures": len(structures),
            "mean_score": float(vals.mean()),
            "median_score": float(np.median(vals)),
            "std_score": float(vals.std()),
            "mean_abs_score": float(np.mean(np.abs(vals))),
            "median_abs_score": float(np.median(np.abs(vals))),
            "positive_fraction": float(np.mean(vals > 0)),
        })
    return out


def run_attribution(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")

    import jax
    import jax.numpy as jnp

    import mofmod_train as train_cli
    import MOFMOD.training as training
    import MOFMOD.latents as latents

    from .token_ig import build_batched_integrated_gradients
    from .motif_masking import motif_substructure_masking_batched
    from .tgcv import fit_token_distribution_stats, save_token_distribution_stats, tgcv_attribution
    from .token_expected_gradients import build_reference_pools, token_expected_gradients

    model_dir = Path(args.model_dir).expanduser().resolve()
    save_dir = Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_json(model_dir / "config.json")
    if not bool(cfg.get("uses_pretrained_latents", True)):
        raise ValueError(
            "This implementation attributes continuous pretrained token latents. "
            "The checkpoint config says uses_pretrained_latents=False."
        )

    model_name = cfg.get("model_name", "hier_cgcnn_full_3body")
    supported_models = {
        "hier_cgcnn_full_3body", "hier_full_3body", "cgcnn_hier_full_3body",
        "hier_alignn", "mofmod_alignn", "alignn_hier",
    }
    if model_name.lower() not in supported_models:
        raise ValueError(f"Expected hierarchical MOFMOD CGCNN or ALIGNN, got {model_name!r}")

    target_key = args.target_key or cfg.get("target_key")
    if target_key is None:
        raise ValueError(
            "The saved config does not contain target_key. Pass it explicitly, e.g. "
            "--target-key ads_CO2_T298_P2.5."
        )
    if cfg.get("target_key") is not None and target_key != cfg["target_key"]:
        raise ValueError("--target-key conflicts with the saved model target")
    token_mode = cfg.get("token_mode", "node_motif_linker")
    task_type = cfg.get("task_type", "regression")
    if task_type != "regression":
        raise ValueError("This attribution runner currently targets scalar regression models.")

    motif_row_field = _resolve_motif_row_field(
        cfg,
        getattr(args, "motif_row_field", None),
    )
    replicate_for_cutoff, replication_cutoff = _resolve_replication_settings(cfg)
    feature_normalization = _resolve_feature_normalization(cfg)
    dataset_settings = _resolve_dataset_settings(cfg, args, model_dir)
    print(f"Saved training seed: {dataset_settings['seed']}, attribution seed: {args.seed}")

    helper_args = _build_mofmod_helper_args(train_cli, args)
    helper_args = train_cli.resolve_input_paths(
        helper_args,
        require_latent_models=True,
    )

    rng = jax.random.PRNGKey(dataset_settings["seed"])
    print("Building pretrained node latent library...")
    node_latent_lib = train_cli.build_node_latent_library(helper_args, rng)
    print("Building pretrained linker/motif latent library...")
    linker_latent_lib = train_cli.build_linker_latent_library(helper_args, rng)

    fg_type_map = load_json(helper_args.fg_type_map)
    model_config = _extract_model_config(
        cfg=cfg,
        train_cli=train_cli,
        helper_args=helper_args,
        model_dir=model_dir,
        model_name=model_name,
        task_type=task_type,
    )
    print("Recovered model config:")
    print(json.dumps(model_config, indent=2))

    init_kwargs = dict(
        dataset_path=helper_args.dataset,
        node_latent_lib=node_latent_lib,
        linker_latent_lib=linker_latent_lib,
        fg_type_map=fg_type_map,
        batch_size=int(cfg.get("batch_size", 4)),
        lr=float(cfg.get("lr", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-5)),
        epochs=1,
        warmup_epochs=0.0,
        model_config=model_config,
        target_key=target_key,
        max_tokens_cap=int(
            cfg.get("max_tokens_cap", helper_args.max_tokens_cap)
        ),
        max_tokens_percentile=float(
            cfg.get(
                "max_tokens_percentile",
                helper_args.max_tokens_percentile,
            )
        ),
        rare_atom_threshold=int(
            cfg.get("rare_atom_info", {}).get(
                "threshold",
                helper_args.rare_atom_threshold,
            )
        ),
        per_species_baseline="species_baseline_info" in cfg,
        model_name=model_name,
        token_mode=token_mode,
        task_type=task_type,
        num_classes=model_config.get("num_classes"),
        normalize_target=bool(cfg.get("normalize_target", False)),
        max_atoms_cap=_optional_int(
            cfg.get("max_atoms_cap", helper_args.max_atoms_cap),
            field_name="max_atoms_cap",
        ),
        max_atoms_percentile=float(
            cfg.get(
                "max_atoms_percentile",
                helper_args.max_atoms_percentile,
            )
        ),
        saved_preprocessing_dir=model_dir,
        **dataset_settings,
    )

    sig = inspect.signature(training.initialize_training)
    required_current_parameters = {
        "motif_row_field",
        "replicate_for_cutoff",
        "replication_cutoff",
        "feature_normalization",
        "saved_preprocessing_dir",
        "common_hierarchy_filter",
        "train_size",
        "split_file",
        "split_seed",
        "warmup_epochs",
    }
    missing_parameters = sorted(required_current_parameters - set(sig.parameters))
    if missing_parameters:
        raise RuntimeError(
            "MOFINT requires the current MOFMOD training API; "
            f"initialize_training is missing: {missing_parameters}"
        )
    init_kwargs["motif_row_field"] = motif_row_field
    init_kwargs["replicate_for_cutoff"] = replicate_for_cutoff
    init_kwargs["replication_cutoff"] = replication_cutoff
    init_kwargs["feature_normalization"] = feature_normalization

    with tempfile.TemporaryDirectory(prefix="mofmod_interpret_init_") as tmp:
        model, state, train_dataset, val_dataset, test_dataset, batch_size, _, max_tokens = training.initialize_training(
            save_dir=tmp,
            **init_kwargs,
        )

    dataset_split_digests = _verify_dataset_membership(
        cfg,
        (train_dataset, val_dataset, test_dataset),
        training,
        split_file=dataset_settings.get("split_file"),
    )
    try:
        state = training.load_best_model_state(state, model_dir)
        best_params = state.params
    except Exception as exc:
        raise RuntimeError(
            "The checkpoint could not be deserialized into the reconstructed model. "
            "This usually means the flat/legacy config did not contain every non-default "
            "architecture setting used during training. Inspect the printed 'Recovered "
            "model config' and compare it with the original training command/config. "
            f"Original error: {exc}"
        ) from exc
    randomization_mode = getattr(args, "randomize_parameters", "none")
    if randomization_mode != "none":
        best_params = randomize_model_parameters(
            best_params,
            mode=randomization_mode,
            seed=args.seed,
        )
        print(
            "MOFINT sanity control: randomized model parameters "
            f"({randomization_mode})."
        )
    state = state.replace(params=best_params)

    split_map = {"train": train_dataset, "val": val_dataset, "test": test_dataset}
    selected_dataset = list(split_map[args.split])

    requested_ids = set(args.ids or [])
    if args.ids_file:
        with open(args.ids_file) as f:
            requested_ids.update(x.strip() for x in f if x.strip())
    if requested_ids:
        selected_dataset = [x for x in selected_dataset if str(x.get("qmof_id")) in requested_ids]
    if args.subset > 0:
        selected_dataset = selected_dataset[: args.subset]
    shard_count = int(getattr(args, "shard_count", 1))
    shard_index = int(getattr(args, "shard_index", 0))
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("Shard index must be in [0, shard-count)")
    selected_sample_indices = list(range(len(selected_dataset)))[shard_index::shard_count]
    selected_dataset = selected_dataset[shard_index::shard_count]
    if not selected_dataset:
        raise ValueError("No structures selected for attribution.")

    selected_kinds = []
    for name in args.token_types.split(","):
        name = name.strip().lower()
        if name:
            selected_kinds.append(NAME_KIND[name])
    methods = [x.strip().lower() for x in args.methods.split(",") if x.strip()]
    supported_methods = {
        "token_ig",
        "conditional_ig",
        "tgcv",
        "token_eg",
        "motif_masking",
    }
    unknown_methods = sorted(set(methods) - supported_methods)
    if unknown_methods:
        raise ValueError(
            f"Unsupported MOFINT methods {unknown_methods}; expected a subset of "
            f"{sorted(supported_methods)}"
        )
    if "motif_masking" in methods and 0 not in selected_kinds:
        raise ValueError(
            "motif_masking requires motif to be included in --token-types"
        )
    attribution_group_batch_size = int(
        getattr(args, "attribution_group_batch_size", 4)
    )
    masking_batch_size = int(getattr(args, "masking_batch_size", 16))
    eg_batch_size = int(getattr(args, "eg_batch_size", 4))
    if attribution_group_batch_size < 1:
        raise ValueError("--attribution-group-batch-size must be positive")
    if masking_batch_size < 1:
        raise ValueError("--masking-batch-size must be positive")
    if eg_batch_size < 1:
        raise ValueError("--eg-batch-size must be positive")

    need_stats = "tgcv" in methods or (
        ({"token_ig", "conditional_ig"} & set(methods))
        and args.ig_baseline == "type_mean"
    )
    stats = None
    if need_stats:
        print("Fitting token distribution statistics on the training split...")
        stats = fit_token_distribution_stats(
            train_dataset,
            token_kinds=(0, 1, 2),
            diagonal=(args.tgcv_covariance == "diag"),
        )
        save_token_distribution_stats(str(save_dir / "token_distribution_stats.npz"), stats)

    reference_pools = None
    if "token_eg" in methods:
        print("Building same-kind reference pools for Expected Gradients...")
        reference_pools = build_reference_pools(
            train_dataset,
            pool_size=args.reference_pool_size,
            token_kinds=(0, 1, 2),
            seed=args.seed,
        )
        np.savez(
            save_dir / "token_reference_pools.npz",
            **{f"kind_{k}": v for k, v in reference_pools.items()},
        )

    target_normalizer = cfg.get("target_normalizer")
    if target_normalizer is None:
        target_scale = 1.0
        target_mean = 0.0
    else:
        target_scale = float(target_normalizer["std"])
        target_mean = float(target_normalizer["mean"])

    max_atoms = cfg.get("max_atoms")
    sample_ids = [str(x.get("qmof_id")) for x in selected_dataset]
    print(f"Collecting token metadata for {len(sample_ids)} structures...")
    metadata_by_id = collect_metadata_for_ids(
        helper_args.dataset,
        sample_ids,
        node_latent_lib,
        linker_latent_lib,
        fg_type_map,
        token_mode,
        motif_row_field,
        training,
        latents,
    )

    def predict_batch_uncompiled(local_batch):
        return training.apply_model(
            state,
            state.params,
            local_batch,
            train=False,
        )

    def predict_from_h_uncompiled(h_override, local_batch):
        replaced_batch = dict(local_batch)
        replaced_batch["h"] = h_override
        return jnp.asarray(predict_batch_uncompiled(replaced_batch)).squeeze()

    # Compile these functions once and reuse them for every padded MOF batch.
    predict_batch_fn = jax.jit(predict_batch_uncompiled)
    predict_from_h_fn = jax.jit(predict_from_h_uncompiled)
    gradient_from_h_fn = jax.jit(
        jax.grad(predict_from_h_uncompiled, argnums=0)
    )
    batched_gradient_from_h_fn = None
    if "token_eg" in methods:
        batched_gradient_from_h_fn = jax.jit(jax.vmap(
            jax.grad(predict_from_h_uncompiled, argnums=0),
            in_axes=(0, None),
        ))
    batched_ig_fn = None
    if {"token_ig", "conditional_ig"} & set(methods):
        batched_ig_fn = build_batched_integrated_gradients(
            predict_from_h_uncompiled,
            steps=args.ig_steps,
        )

    token_rows = []
    diagnostics = []
    conditional_rows = []
    motif_masking_rows = []
    row_collections = {
        "token_rows": token_rows,
        "diagnostics": diagnostics,
        "conditional_rows": conditional_rows,
        "motif_masking_rows": motif_masking_rows,
    }
    progress = None
    if getattr(args, "resume", False):
        execution_only = {
            "resume", "gpu", "attribution_group_batch_size", "eg_batch_size",
            "masking_batch_size", "node_latent_batch_size", "linker_latent_batch_size",
        }
        inputs = {
            "model": model_dir / (
                "best_model_state.msgpack" if state.batch_stats is not None else "best_model.msgpack"
            ),
            "latent_mean": model_dir / "latent_mean.npy",
            "latent_std": model_dir / "latent_std.npy",
            "node_encoder": Path(helper_args.node_checkpoint),
            "linker_encoder": Path(helper_args.linker_checkpoint),
        }
        progress = AttributionProgress(save_dir / "progress", {
            "version": 1,
            "arguments": {key: value for key, value in vars(args).items() if key not in execution_only},
            "model_config": cfg,
            "input_hashes": {name: file_sha256(path) for name, path in inputs.items()},
            "dataset_split_digests": dataset_split_digests,
            "selected_ids_sha256": training.split_id_digest(selected_dataset),
        })

    for sample_index, ex in enumerate(selected_dataset):
        sample_id = str(ex.get("qmof_id", f"sample_{sample_index}"))
        print(f"[{sample_index + 1}/{len(selected_dataset)}] {sample_id}")
        if progress is not None:
            restored_rows = progress.load(sample_id)
            if restored_rows is not None:
                for name, rows in row_collections.items():
                    rows.extend(restored_rows[name])
                print("  Restored completed attribution")
                continue
            row_offsets = {name: len(rows) for name, rows in row_collections.items()}

        batch = next(training.data_loader(
            [ex],
            batch_size=1,
            max_tokens=max_tokens,
            shuffle=False,
            max_atoms=max_atoms,
            include_atoms=True,
        ))
        batch = jax.device_put(batch)

        h = batch["h"]
        type_id = batch["type_id"]
        token_mask = batch["token_mask"]

        def predict_fn(h_override):
            return predict_from_h_fn(h_override, batch)

        def grad_fn(h_override):
            return gradient_from_h_fn(h_override, batch)

        def batched_grad_fn(h_overrides):
            return batched_gradient_from_h_fn(h_overrides, batch)

        pred_model_array = predict_batch_fn(batch)
        pred_model = float(np.asarray(jax.device_get(pred_model_array)).item())
        pred_raw = pred_model * target_scale + target_mean
        target_raw = float(ex.get("raw_y", ex.get("y")))

        base_meta = metadata_by_id.get(sample_id)
        if base_meta is None:
            raise KeyError(f"Could not recover substructure metadata for {sample_id}")
        rep_meta = make_replicated_metadata(base_meta, ex)

        actual_n = int(np.sum(np.asarray(jax.device_get(token_mask[0])) > 0))
        if actual_n != len(rep_meta):
            raise ValueError(
                f"Metadata/token-mask mismatch for {sample_id}: "
                f"metadata={len(rep_meta)}, valid_tokens={actual_n}"
            )

        method_outputs = {}
        if "token_ig" in methods:
            baseline = build_ig_baseline(
                h,
                type_id,
                token_mask,
                selected_kinds,
                args.ig_baseline,
                stats,
                jnp,
            )
            result = jax.device_get(batched_ig_fn(
                h,
                baseline[None, ...],
                token_mask,
                batch,
            ))
            method_outputs["token_ig"] = np.asarray(result.token_scores[0, 0])
            diagnostics.append({
                "sample_id": sample_id,
                "method": "token_ig",
                "prediction_model_units": pred_model,
                "baseline_prediction_model_units": float(result.baseline_prediction[0]),
                "attribution_sum_model_units": float(result.completeness_sum[0]),
                "prediction_minus_baseline_model_units": float(result.completeness_delta[0]),
                "completeness_residual_model_units": float(result.completeness_residual[0]),
                "completeness_residual_property_units": float(result.completeness_residual[0]) * target_scale,
            })

        if "conditional_ig" in methods:
            conditional_scores = np.zeros(h.shape[1], dtype=np.float64)
            physical_groups = group_physical_instances(rep_meta, selected_kinds)
            h_np = np.asarray(jax.device_get(h))
            batches = _padded_groups(physical_groups, attribution_group_batch_size)
            for chunk, valid_count in batches:
                indices = [_token_indices(group) for group in chunk]
                baselines = []
                for group, token_indices in zip(chunk, indices):
                    kind_id = int(group[0]["kind_id"])
                    baseline_np = h_np.copy()
                    if args.ig_baseline == "zero":
                        baseline_np[0, token_indices, :] = 0.0
                    else:
                        baseline_np[0, token_indices, :] = stats[kind_id].mean
                    baselines.append(baseline_np)

                result = jax.device_get(batched_ig_fn(
                    h,
                    jnp.asarray(np.stack(baselines), dtype=h.dtype),
                    token_mask,
                    batch,
                ))

                for group_index, group in enumerate(chunk[:valid_count]):
                    token_indices = indices[group_index]
                    scores = np.asarray(result.token_scores[group_index, 0])
                    conditional_scores[token_indices] = scores[token_indices]

                    prediction_model = float(result.prediction)
                    counterfactual_model = float(
                        result.baseline_prediction[group_index]
                    )
                    prediction_change_model = float(
                        result.completeness_delta[group_index]
                    )
                    attribution_sum_model = float(
                        result.completeness_sum[group_index]
                    )
                    residual_model = float(
                        result.completeness_residual[group_index]
                    )
                    meta = group[0]
                    conditional_rows.append({
                        "sample_id": sample_id,
                        "method": "conditional_ig",
                        "reference": args.ig_baseline,
                        "kind": meta["kind"],
                        "kind_id": int(meta["kind_id"]),
                        "type_value": meta["type_value"],
                        "instance_id": meta["instance_id"],
                        "parent_instance_id": meta["parent_instance_id"],
                        "label": meta["label"],
                        "n_periodic_copies": len(group),
                        "prediction_model_units": prediction_model,
                        "counterfactual_prediction_model_units": counterfactual_model,
                        "prediction_change_model_units": prediction_change_model,
                        "attribution_sum_model_units": attribution_sum_model,
                        "completeness_residual_model_units": residual_model,
                        "prediction_property_units": (
                            prediction_model * target_scale + target_mean
                        ),
                        "counterfactual_prediction_property_units": (
                            counterfactual_model * target_scale + target_mean
                        ),
                        "prediction_change_property_units": (
                            prediction_change_model * target_scale
                        ),
                        "attribution_sum_property_units": (
                            attribution_sum_model * target_scale
                        ),
                        "completeness_residual_property_units": (
                            residual_model * target_scale
                        ),
                    })

            method_outputs["conditional_ig"] = conditional_scores

        if "tgcv" in methods:
            result = tgcv_attribution(
                predict_fn,
                h,
                type_id,
                token_mask,
                stats,
                selected_kinds=selected_kinds,
                grad_fn=grad_fn,
            )
            scores = np.asarray(jax.device_get(result["token_scores"][0]))
            method_outputs["tgcv"] = scores
            diagnostics.append(_score_diagnostic(sample_id, "tgcv", pred_model, scores))

        if "token_eg" in methods:
            result = token_expected_gradients(
                predict_fn,
                h,
                type_id,
                token_mask,
                reference_pools,
                selected_kinds=selected_kinds,
                references=args.eg_references,
                seed=args.seed + selected_sample_indices[sample_index],
                grad_fn=grad_fn,
                batched_grad_fn=batched_grad_fn,
                gradient_batch_size=eg_batch_size,
            )
            scores = np.asarray(jax.device_get(result.token_scores[0]))
            method_outputs["token_eg"] = scores
            diagnostics.append(_score_diagnostic(sample_id, "token_eg", pred_model, scores))

        if "motif_masking" in methods:
            masking_scores = np.zeros(h.shape[1], dtype=np.float64)
            sample_masking_scores = []
            motif_groups = group_physical_instances(rep_meta, selected_kinds=(0,))
            for chunk, valid_count in _padded_groups(motif_groups, masking_batch_size):
                token_index_groups = [_token_indices(group) for group in chunk]
                result = jax.device_get(motif_substructure_masking_batched(
                    predict_batch_fn=predict_batch_fn,
                    batch=batch,
                    motif_token_index_groups=token_index_groups,
                    prediction=pred_model_array,
                ))

                for group_index, group in enumerate(chunk[:valid_count]):
                    token_indices = token_index_groups[group_index]
                    prediction_change_model = float(
                        result.prediction_change[group_index]
                    )
                    score_per_copy = prediction_change_model / len(token_indices)
                    masking_scores[token_indices] = score_per_copy
                    sample_masking_scores.append(prediction_change_model)

                    meta = group[0]
                    counterfactual_model = float(
                        result.counterfactual_prediction[group_index]
                    )
                    motif_masking_rows.append({
                        "sample_id": sample_id,
                        "method": "motif_masking",
                        "kind": meta["kind"],
                        "kind_id": int(meta["kind_id"]),
                        "type_value": meta["type_value"],
                        "instance_id": meta["instance_id"],
                        "parent_instance_id": meta["parent_instance_id"],
                        "label": meta["label"],
                        "n_periodic_copies": len(group),
                        "n_masked_atoms": result.n_masked_atoms[group_index],
                        "prediction_model_units": pred_model,
                        "counterfactual_prediction_model_units": counterfactual_model,
                        "prediction_change_model_units": prediction_change_model,
                        "prediction_property_units": pred_raw,
                        "counterfactual_prediction_property_units": (
                            counterfactual_model * target_scale + target_mean
                        ),
                        "prediction_change_property_units": (
                            prediction_change_model * target_scale
                        ),
                    })

            method_outputs["motif_masking"] = masking_scores
            diagnostics.append(_score_diagnostic(
                sample_id, "motif_masking", pred_model, sample_masking_scores,
            ))

        for method, scores in method_outputs.items():
            for meta in rep_meta:
                t = int(meta["token_index"])
                if int(meta["kind_id"]) not in selected_kinds:
                    continue
                if method == "motif_masking" and int(meta["kind_id"]) != 0:
                    continue
                score_model = float(scores[t])
                token_rows.append({
                    "sample_id": sample_id,
                    "method": method,
                    "token_index": t,
                    "replica_index": int(meta["replica_index"]),
                    "kind": meta["kind"],
                    "kind_id": int(meta["kind_id"]),
                    "type_value": meta["type_value"],
                    "instance_id": meta["instance_id"],
                    "parent_instance_id": meta["parent_instance_id"],
                    "label": meta["label"],
                    "score_model_units": score_model,
                    "score_property_units": score_model * target_scale,
                    "abs_score_property_units": abs(score_model * target_scale),
                    "prediction_property_units": pred_raw,
                    "target_property_units": target_raw,
                })

        if progress is not None:
            progress.save(sample_id, {
                name: rows[row_offsets[name]:] for name, rows in row_collections.items()
            })

    instance_rows = aggregate_instances(token_rows)
    type_rows = aggregate_types(instance_rows)

    token_fields = [
        "sample_id", "method", "token_index", "replica_index", "kind", "kind_id",
        "type_value", "instance_id", "parent_instance_id", "label",
        "score_model_units", "score_property_units", "abs_score_property_units",
        "prediction_property_units", "target_property_units",
    ]
    instance_fields = [
        "sample_id", "method", "kind", "kind_id", "type_value", "instance_id",
        "parent_instance_id", "label", "n_periodic_copies", "score_model_units",
        "score_property_units", "abs_score_property_units", "prediction_property_units",
        "target_property_units",
    ]
    type_fields = [
        "method", "kind", "kind_id", "type_value", "label", "n_instances", "n_structures",
        "mean_score", "median_score", "std_score", "mean_abs_score", "median_abs_score",
        "positive_fraction",
    ]
    diag_fields = [
        "sample_id", "method", "prediction_model_units", "baseline_prediction_model_units",
        "attribution_sum_model_units", "prediction_minus_baseline_model_units",
        "completeness_residual_model_units", "completeness_residual_property_units",
    ]
    conditional_fields = [
        "sample_id", "method", "reference", "kind", "kind_id", "type_value",
        "instance_id", "parent_instance_id", "label", "n_periodic_copies",
        "prediction_model_units", "counterfactual_prediction_model_units",
        "prediction_change_model_units", "attribution_sum_model_units",
        "completeness_residual_model_units", "prediction_property_units",
        "counterfactual_prediction_property_units",
        "prediction_change_property_units", "attribution_sum_property_units",
        "completeness_residual_property_units",
    ]
    motif_masking_fields = [
        "sample_id", "method", "kind", "kind_id", "type_value",
        "instance_id", "parent_instance_id", "label", "n_periodic_copies",
        "n_masked_atoms", "prediction_model_units",
        "counterfactual_prediction_model_units", "prediction_change_model_units",
        "prediction_property_units", "counterfactual_prediction_property_units",
        "prediction_change_property_units",
    ]
    write_csv(save_dir / "per_token_attributions.csv", token_rows, token_fields)
    write_csv(save_dir / "per_substructure_attributions.csv", instance_rows, instance_fields)
    write_csv(save_dir / "aggregate_by_substructure_type.csv", type_rows, type_fields)
    write_csv(save_dir / "method_diagnostics.csv", diagnostics, diag_fields)
    if conditional_rows:
        write_csv(
            save_dir / "conditional_counterfactuals.csv",
            conditional_rows,
            conditional_fields,
        )
    if motif_masking_rows:
        write_csv(
            save_dir / "motif_masking_counterfactuals.csv",
            motif_masking_rows,
            motif_masking_fields,
        )

    run_cfg = vars(args).copy()
    for retired_option in _RETIRED_GRADIENT_OPTIONS:
        run_cfg.pop(retired_option, None)
    run_cfg.update({
        "resolved_dataset": helper_args.dataset,
        "model_name": model_name,
        "target_key": target_key,
        "target_scale": target_scale,
        "target_mean": target_mean,
        "motif_row_field": motif_row_field,
        "replicate_for_cutoff": replicate_for_cutoff,
        "replication_cutoff": replication_cutoff,
        "selected_structures": len(selected_dataset),
        "selected_ids": sample_ids,
        "selected_sample_indices": selected_sample_indices,
        "training_seed": dataset_settings["seed"],
        "split_seed": int(cfg.get("split_seed") if cfg.get("split_seed") is not None else dataset_settings["seed"]),
        "dataset_split_digests": dataset_split_digests,
        "selected_ids_sha256": training.split_id_digest(selected_dataset),
        "normalization": model_config["normalization"],
        "feature_normalization": feature_normalization,
        "latent_normalizer_hashes": {
            name: hashlib.sha256((model_dir / filename).read_bytes()).hexdigest()
            for name, filename in (("mean", "latent_mean.npy"), ("std", "latent_std.npy"))
        },
        "remove_rare_atoms": dataset_settings["remove_rare_atoms"],
        "common_hierarchy_filter": dataset_settings["common_hierarchy_filter"],
        "note": "Attributions are predictive model attributions, not causal chemical effects.",
        "conditional_ig_note": (
            "Conditional IG replaces one physical substructure at a time; all "
            "periodic copies of that instance are changed together."
        ),
        "motif_masking_note": (
            "Each score is the original prediction minus the prediction after "
            "masking one chemically segmented motif token, all of its periodic "
            "copies, and their assigned atoms. The parent linker latent and "
            "the remaining framework are held fixed; this is a predictive "
            "occlusion, not a relaxed or causal chemical deletion."
        ),
        "tgcv_note": "TGCV in this package means Token Gradient x Covariance and is a custom diagnostic without IG completeness.",
    })
    with open(save_dir / "interpret_config.json", "w") as f:
        json.dump(run_cfg, f, indent=2)

    print("Saved:")
    print(" ", save_dir / "per_token_attributions.csv")
    print(" ", save_dir / "per_substructure_attributions.csv")
    print(" ", save_dir / "aggregate_by_substructure_type.csv")
    print(" ", save_dir / "method_diagnostics.csv")
    if conditional_rows:
        print(" ", save_dir / "conditional_counterfactuals.csv")
    if motif_masking_rows:
        print(" ", save_dir / "motif_masking_counterfactuals.csv")
