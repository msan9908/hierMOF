import os
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"
import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp
from flax import serialization

from MOFMOD.training import initialize_training, train_model
from MOFMOD.latents import (
    load_node_latent_library,
    load_linker_latent_library,
)
from NodeEncoder.node_encoder import GraphLatentAutoencoder
from NodeEncoder.node_data import NodeTopologyDataset, build_batch as build_node_batch

NORMALIZATION_MODELS = {"cgcnn", "hier_cgcnn_full_3body", "hier_alignn", "atom_cgcnn", "atom_alignn"}

def load_config(path):
    with open(path) as f:
        return json.load(f)


def inspect_linker_latent_architecture(checkpoint_path):
    """Infer the linker bottleneck architecture from learned parameter shapes."""
    with open(checkpoint_path, "rb") as handle:
        state = serialization.msgpack_restore(handle.read())
    params = state.get("params", state) if isinstance(state, dict) else state
    if not isinstance(params, dict):
        raise ValueError(
            f"Could not inspect linker checkpoint parameters: {checkpoint_path}"
        )
    has_mean = "z_mean" in params
    has_logvar = "z_logvar" in params
    if has_mean != has_logvar:
        raise ValueError(
            "Linker checkpoint must contain both z_mean and z_logvar for a "
            f"variational bottleneck: {checkpoint_path}"
        )
    if has_mean:
        if "z_dense3" in params:
            raise ValueError(
                "Linker checkpoint contains both variational and deterministic "
                f"output heads: {checkpoint_path}"
            )
        variational = True
        latent_head_layers = 2
        output_layer = "z_mean"
    elif "z_dense3" in params:
        variational = False
        latent_head_layers = 3
        output_layer = "z_dense3"
    elif "z_dense1" in params and "z_dense2" in params:
        variational = False
        latent_head_layers = 2
        output_layer = "z_dense2"
    else:
        raise ValueError(
            "Linker checkpoint does not contain a recognized two- or three-layer "
            f"latent head: {checkpoint_path}"
        )

    try:
        latent_dim = int(params[output_layer]["kernel"].shape[-1])
        normalized_dim = int(params["z_norm_out"]["scale"].shape[-1])
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError(
            "Could not infer linker latent dimensions from checkpoint parameters: "
            f"{checkpoint_path}"
        ) from error

    appended_scalar_dim = normalized_dim - latent_dim
    if latent_dim < 1 or appended_scalar_dim < 0:
        raise ValueError(
            "Invalid linker latent dimensions inferred from checkpoint: "
            f"latent_dim={latent_dim}, normalized_dim={normalized_dim}"
        )
    return {
        "variational": variational,
        "latent_head_layers": latent_head_layers,
        "latent_dim": latent_dim,
        "appended_scalar_dim": appended_scalar_dim,
    }


def infer_linker_latent_head_layers(checkpoint_path):
    """Backward-compatible accessor for the inferred latent-head depth."""
    return inspect_linker_latent_architecture(checkpoint_path)[
        "latent_head_layers"
    ]


def resolve_linker_latent_append(config, appended_scalar_dim, config_path):
    """Recover the ordered scalar conditioning contract for a linker model."""
    supported = ("total_charge", "logp", "qed", "sas")
    configured = config.get("latent_append")
    if configured is None:
        legacy_defaults = {
            0: (),
            1: ("total_charge",),
            4: supported,
        }
        if appended_scalar_dim not in legacy_defaults:
            raise ValueError(
                f"{config_path}: checkpoint contains {appended_scalar_dim} appended "
                "latent scalars, but latent_append is missing from its config."
            )
        resolved = legacy_defaults[appended_scalar_dim]
        print(
            "WARNING: linker checkpoint config has no latent_append metadata; "
            f"using the legacy {list(resolved)} contract inferred from its "
            "parameter dimensions."
        )
    else:
        if not isinstance(configured, (list, tuple)):
            raise TypeError(
                f"{config_path}: latent_append must be a list, got "
                f"{type(configured).__name__}"
            )
        resolved = tuple(str(name) for name in configured)

    unknown = [name for name in resolved if name not in supported]
    if unknown:
        raise ValueError(
            f"{config_path}: unsupported latent_append fields {unknown}; "
            f"supported fields are {list(supported)}"
        )
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{config_path}: latent_append contains duplicate fields")
    if len(resolved) != appended_scalar_dim:
        raise ValueError(
            f"{config_path}: latent_append declares {len(resolved)} fields, but "
            f"the checkpoint contains {appended_scalar_dim} appended dimensions."
        )
    return resolved


def load_linker_batch_padding(config, config_path):
    """Load the encoder's padding contract, preserving legacy checkpoints."""
    from Encoder.HierAE import BatchPadding, DEFAULT_BATCH_PADDING

    raw_padding = config.get("batch_padding")
    if raw_padding is None:
        print(
            "WARNING: linker checkpoint config has no batch_padding metadata; "
            "starting from the legacy HierAE padding and expanding it, without "
            "truncation, if the requested linker catalog requires more. "
            f"Config: {config_path}"
        )
        return DEFAULT_BATCH_PADDING
    if not isinstance(raw_padding, dict):
        raise TypeError(
            f"{config_path}: batch_padding must be a JSON object, got "
            f"{type(raw_padding).__name__}"
        )

    field_names = tuple(BatchPadding.__dataclass_fields__)
    missing = [name for name in field_names if name not in raw_padding]
    if missing:
        raise ValueError(
            f"{config_path}: batch_padding is missing required fields {missing}"
        )
    values = {name: int(raw_padding[name]) for name in field_names}
    nonpositive = {name: value for name, value in values.items() if value < 1}
    if nonpositive:
        raise ValueError(
            f"{config_path}: batch_padding fields must be positive: {nonpositive}"
        )
    return BatchPadding(**values)


def _require_file(directory, filename, label):
    path = Path(directory).expanduser().resolve() / filename
    if not path.is_file():
        raise FileNotFoundError(f"Could not find {label}: {path}")
    return str(path)


def _require_explicit_file(path, label):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Could not find {label}: {resolved}")
    return str(resolved)


def _resolve_file(explicit_path, directory, filename, label):
    if explicit_path is not None:
        return _require_explicit_file(explicit_path, label)
    return _require_file(directory, filename, label)


def _resolve_dataset_file(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data directory does not exist: {data_dir}")

    preferred_names = (
        "qmof_labeled_graph_fg.extxyz",
        "qmof_labeled_graph_fg.extxyz.gz",
    )
    for preferred_name in preferred_names:
        preferred = data_dir / preferred_name
        if preferred.is_file():
            return str(preferred)

    candidates = sorted(
        set(data_dir.glob("*.extxyz"))
        | set(data_dir.glob("*.extxyz.gz"))
    )
    if len(candidates) == 1:
        return str(candidates[0])
    if not candidates:
        raise FileNotFoundError(
            f"No .extxyz or .extxyz.gz dataset found in {data_dir}. Expected "
            "qmof_labeled_graph_fg.extxyz[.gz] or exactly one such file."
        )
    candidate_names = ", ".join(path.name for path in candidates)
    raise ValueError(
        f"Multiple extxyz datasets found in {data_dir}: {candidate_names}. "
        "Pass --dataset explicitly or rename the intended dataset to "
        "qmof_labeled_graph_fg.extxyz."
    )


def resolve_input_paths(args, require_latent_models):
    """Resolve convenient directories while retaining explicit path overrides."""
    data_dir = Path(args.data_dir).expanduser().resolve()
    needs_data_dir = (
        args.dataset is None
        or args.fg_type_map is None
        or (
            require_latent_models
            and (args.node_topologies is None or args.linker_map is None)
        )
    )
    if needs_data_dir and not data_dir.is_dir():
        raise NotADirectoryError(f"Data directory does not exist: {data_dir}")

    args.dataset = (
        _require_explicit_file(args.dataset, "MOFMOD extxyz dataset")
        if args.dataset is not None
        else _resolve_dataset_file(data_dir)
    )
    args.fg_type_map = _resolve_file(
        args.fg_type_map,
        data_dir,
        "fg_type_map.json",
        "functional-group type map",
    )

    if not require_latent_models:
        return args

    node_model_dir = Path(args.node_model_dir).expanduser().resolve()
    linker_model_dir = Path(args.linker_model_dir).expanduser().resolve()
    if not node_model_dir.is_dir() and (
        args.node_config is None
        or args.node_checkpoint is None
        or args.node_atom_vocab is None
        or args.node_coord_vocab is None
    ):
        raise NotADirectoryError(
            f"Node-model directory does not exist: {node_model_dir}"
        )
    if not linker_model_dir.is_dir() and (
        args.linker_config is None
        or args.motif_vocab is None
        or args.linker_checkpoint is None
    ):
        raise NotADirectoryError(
            f"Linker-model directory does not exist: {linker_model_dir}"
        )

    args.node_topologies = _resolve_file(
        args.node_topologies,
        data_dir,
        "processed_node_topologies.json",
        "processed node topologies",
    )
    args.linker_map = _resolve_file(
        args.linker_map,
        data_dir,
        "processed_linker_map.json",
        "processed linker map",
    )
    args.node_config = _resolve_file(
        args.node_config,
        node_model_dir,
        "config.json",
        "node-model config",
    )
    args.node_checkpoint = _resolve_file(
        args.node_checkpoint,
        node_model_dir,
        "best_model.msgpack",
        "node-model checkpoint",
    )
    args.node_atom_vocab = _resolve_file(
        args.node_atom_vocab,
        node_model_dir,
        "atom_vocab.json",
        "node-model atom vocabulary",
    )
    args.node_coord_vocab = _resolve_file(
        args.node_coord_vocab,
        node_model_dir,
        "coord_vocab.json",
        "node-model coordination vocabulary",
    )
    args.linker_config = _resolve_file(
        args.linker_config,
        linker_model_dir,
        "config.json",
        "linker-model config",
    )
    args.motif_vocab = _resolve_file(
        args.motif_vocab,
        linker_model_dir,
        "motif_vocab.json",
        "linker motif vocabulary",
    )
    args.linker_checkpoint = _resolve_file(
        args.linker_checkpoint,
        linker_model_dir,
        "best_model.msgpack",
        "linker-model checkpoint",
    )
    return args


def build_node_latent_library(args, rng):
    node_cfg = load_config(args.node_config)
    node_atom_vocab = load_config(args.node_atom_vocab)
    node_coord_vocab = load_config(args.node_coord_vocab)

    expected_atom_dim = int(node_cfg.get("atom_in_dim", len(node_atom_vocab)))
    expected_coord_dim = int(node_cfg.get("coord_out_dim", len(node_coord_vocab)))
    if len(node_atom_vocab) != expected_atom_dim:
        raise ValueError(
            f"Node checkpoint config expects atom_in_dim={expected_atom_dim}, "
            f"but {args.node_atom_vocab} contains {len(node_atom_vocab)} entries"
        )
    if len(node_coord_vocab) != expected_coord_dim:
        raise ValueError(
            f"Node checkpoint config expects coord_out_dim={expected_coord_dim}, "
            f"but {args.node_coord_vocab} contains {len(node_coord_vocab)} entries"
        )

    node_dataset = NodeTopologyDataset(
        args.node_topologies,
        atom_vocab=node_atom_vocab,
        coord_vocab=node_coord_vocab,
    )
    catalog_max_nodes = max(g.num_nodes for g in node_dataset.graphs)
    node_max_nodes = int(node_cfg.get("max_nodes", catalog_max_nodes))
    if catalog_max_nodes > node_max_nodes:
        raise ValueError(
            f"Node catalog requires max_nodes={catalog_max_nodes}, but the "
            f"checkpoint config uses max_nodes={node_max_nodes}"
        )

    node_dummy_batch = build_node_batch(
        [node_dataset[0]],
        max_nodes=node_max_nodes,
    )

    node_model = GraphLatentAutoencoder(
        atom_in_dim=expected_atom_dim,
        coord_out_dim=expected_coord_dim,
        hidden_dim=node_cfg["hidden_dim"],
        latent_dim=node_cfg["latent_dim"],
        atom_layers=node_cfg["atom_layers"],
        embed_dim=node_cfg.get("embed_dim", 64),
        max_nodes=node_max_nodes,
    )

    node_params_template = node_model.init(rng, node_dummy_batch)

    return load_node_latent_library(
        node_topologies_path=args.node_topologies,
        node_model=node_model,
        params_template=node_params_template,
        checkpoint_path=args.node_checkpoint,
        batch_size=args.node_latent_batch_size,
        atom_vocab=node_atom_vocab,
        coord_vocab=node_coord_vocab,
        max_nodes=node_max_nodes,
    )


def build_linker_latent_library(args, rng):
    linker_cfg = load_config(args.linker_config)
    architecture_family = linker_cfg.get("architecture_family")
    if architecture_family is None:
        leo_keys = {
            "decode_from_z", "decode_full_context", "bond_nodes",
            "context_pool_attention", "atom_extra", "bond_extra",
        }
        architecture_family = (
            "leo_experiments_legacy"
            if leo_keys.intersection(linker_cfg)
            else "legacy"
        )
    if architecture_family in {"latent_utility_v1", "leo_experiments_legacy"}:
        return build_latent_utility_linker_library(
            args,
            rng,
            linker_cfg,
            allow_historical_property_conditioning=(
                architecture_family == "leo_experiments_legacy"
            ),
        )
    if architecture_family != "legacy":
        raise ValueError(
            f"Unsupported linker architecture_family={architecture_family!r}. "
            "Expected 'legacy', 'latent_utility_v1', or "
            "'leo_experiments_legacy'."
        )
    from Encoder.HierAE import BatchPadding, HierAE
    from Encoder.HierAE import build_batch as build_cg_batch
    from Encoder.mol_builder import MolBuilder

    linker_padding = load_linker_batch_padding(linker_cfg, args.linker_config)
    checkpoint_architecture = inspect_linker_latent_architecture(
        args.linker_checkpoint
    )
    latent_head_layers = checkpoint_architecture["latent_head_layers"]
    checkpoint_latent_dim = checkpoint_architecture["latent_dim"]
    appended_scalar_dim = checkpoint_architecture["appended_scalar_dim"]
    variational = checkpoint_architecture["variational"]
    configured_head_layers = linker_cfg.get("latent_head_layers")
    if (
        not variational
        and configured_head_layers is not None
        and int(configured_head_layers) != latent_head_layers
    ):
        raise ValueError(
            "Linker config/checkpoint mismatch: config declares "
            f"latent_head_layers={configured_head_layers}, but the checkpoint "
            f"contains a {latent_head_layers}-layer latent head."
        )
    configured_variational = bool(linker_cfg.get("variational", False))
    if configured_variational != variational:
        print(
            "WARNING: linker config variational="
            f"{configured_variational} does not match checkpoint parameters; "
            f"using variational={variational}."
        )
    print(
        "Linker latent head: "
        f"{'variational' if variational else 'deterministic'}, "
        f"{latent_head_layers} hidden/output projection layers"
    )
    configured_latent_dim = int(linker_cfg["latent_dim"])
    if configured_latent_dim != checkpoint_latent_dim:
        print(
            "WARNING: linker config latent_dim="
            f"{configured_latent_dim} does not match the checkpoint's learned "
            f"latent width {checkpoint_latent_dim}; using the checkpoint width."
        )
    latent_append = resolve_linker_latent_append(
        linker_cfg,
        appended_scalar_dim,
        args.linker_config,
    )
    print(
        "Linker latent dimensions: "
        f"{checkpoint_latent_dim} learned + {appended_scalar_dim} conditioned "
        f"({', '.join(latent_append) or 'none'})"
    )

    with open(args.linker_map) as f:
        linker_entries = json.load(f)

    with open(args.motif_vocab) as f:
        motif_vocab = json.load(f)

    builder = MolBuilder(motif_vocab)

    dummy_mol = builder.build(linker_entries[0])
    # Padding dimensions do not define learned parameters. Use the exact first-
    # molecule requirement for initialization; the full catalog is resolved in
    # load_linker_latent_library before any latent batch is encoded.
    dummy_np_batch = build_cg_batch(
        dummy_mol,
        padding=BatchPadding.from_molecules([dummy_mol]),
    )

    dummy_batch = {}
    for k, v in dummy_np_batch.items():
        arr = jnp.asarray(v)
        dummy_batch[k] = arr[None, ...] if arr.ndim >= 1 else jnp.asarray([v])

    linker_model = HierAE(
        motif_vocab=len(motif_vocab),
        atom_dim=linker_cfg["atom_dim"],
        motif_dim=linker_cfg["motif_dim"],
        latent_dim=checkpoint_latent_dim,
        atom_embed_dim=linker_cfg["atom_embed_dim"],
        motif_embed_dim=linker_cfg["motif_embed_dim"],
        atom_layers=linker_cfg["atom_layers"],
        motif_layers=linker_cfg["motif_layers"],
        latent_head_layers=latent_head_layers,
        variational=variational,
        latent_append=latent_append,
    )

    linker_params_template = linker_model.init(
        rng,
        dummy_batch,
        method=linker_model.encode_full,
    )

    return load_linker_latent_library(
        processed_linker_map_path=args.linker_map,
        linker_model=linker_model,
        params_template=linker_params_template,
        motif_vocab=motif_vocab,
        checkpoint_path=args.linker_checkpoint,
        mol_builder_cls=MolBuilder,
        cg_build_batch_fn=build_cg_batch,
        cg_batch_padding=linker_padding,
        linker_type_key="id",
        batch_size=args.linker_latent_batch_size,
    )


def build_latent_utility_linker_library(
    args,
    rng,
    linker_cfg,
    *,
    allow_historical_property_conditioning=False,
):
    """Load the report-selected encoder without changing legacy reconstruction.

    Historical Leo configs have no architecture_family and are recognized by
    their saved architecture fields. New latent-utility checkpoints opt in
    explicitly.
    """
    import inspect
    import numpy as np

    from MOFENC.HierAE import EncoderBatchPadding, HierAE as UtilityHierAE
    from MOFENC.HierAE import build_batch as utility_build_batch
    from MOFENC.HierAE import build_encoder_batch as utility_build_encoder_batch
    from MOFENC.mol_builder import (
        MolBuilder as UtilityMolBuilder,
        build_rdkit_atom_feat_cache,
    )

    if (
        linker_cfg.get("property_targets_appended_to_decoder", False)
        and not allow_historical_property_conditioning
    ):
        raise ValueError(
            "Refusing to load a latent-utility checkpoint that appends observed "
            "property targets to the decoder."
        )
    raw_latent_append = linker_cfg.get("latent_append", ("total_charge",))
    legacy_append_names = {
        "charge": ("total_charge",),
        "none": (),
        "props": ("logp", "qed", "sas"),
    }
    if isinstance(raw_latent_append, str):
        if raw_latent_append not in legacy_append_names:
            raise ValueError(
                f"Unknown historical latent_append={raw_latent_append!r}"
            )
        latent_append = legacy_append_names[raw_latent_append]
    else:
        latent_append = tuple(raw_latent_append)
    forbidden = sorted(set(latent_append) & {"logp", "qed", "sas"})
    if forbidden and not allow_historical_property_conditioning:
        raise ValueError(
            "Observed property conditioning is forbidden for latent_utility_v1: "
            f"{forbidden}"
        )

    with open(args.linker_map) as handle:
        linker_entries = json.load(handle)
    with open(args.motif_vocab) as handle:
        motif_vocab = json.load(handle)

    atom_extra = int(linker_cfg.get("atom_extra", 0))
    atom_cache = None
    atom_feat_dim = None
    if atom_extra in {11, 16}:
        rdkit_cache = build_rdkit_atom_feat_cache(linker_entries)
        atom_cache = {}
        atom_feat_dim = atom_extra - 1
        for smiles, features in rdkit_cache.items():
            features = np.asarray(features, dtype=np.float32)
            padded = np.zeros((features.shape[0], atom_feat_dim), dtype=np.float32)
            padded[:, :10] = features[:, :10]
            atom_cache[smiles] = padded
    elif atom_extra != 0:
        raise ValueError(
            "This historical leo-experiments checkpoint requires an external "
            f"atom feature cache (atom_extra={atom_extra}). Only plain, RDKit-10 "
            "and the report's 16-wide superset configurations can be rebuilt "
            "deterministically from the linker map."
        )
    builder_kwargs = {
        "atom_feat_cache": atom_cache,
        "atom_feat_dim": atom_feat_dim,
        "bond_extra_feats": int(linker_cfg.get("bond_extra", 0)) == 5,
        "motif_multigraph": bool(linker_cfg.get("motif_multigraph", False)),
    }

    accepted = set(inspect.signature(UtilityHierAE).parameters)
    model_kwargs = {
        key: value
        for key, value in linker_cfg.items()
        if key in accepted and key != "motif_vocab"
    }
    model_kwargs["latent_append"] = latent_append
    model_kwargs["allow_observed_property_conditioning"] = bool(
        allow_historical_property_conditioning
    )
    utility_model = UtilityHierAE(
        motif_vocab=len(motif_vocab),
        **model_kwargs,
    )

    builder = UtilityMolBuilder(motif_vocab, **builder_kwargs)
    dummy_mol = builder.build(linker_entries[0])
    dummy_np = utility_build_batch(dummy_mol)
    dummy_batch = {
        key: jnp.asarray(value)[None, ...]
        if np.asarray(value).ndim >= 1
        else jnp.asarray([value])
        for key, value in dummy_np.items()
    }
    params_template = utility_model.init(
        rng,
        dummy_batch,
        method=utility_model.loss,
    )

    family_label = (
        "leo_experiments_legacy"
        if allow_historical_property_conditioning
        else "latent_utility_v1"
    )
    print(f"Linker architecture: {family_label}")
    if forbidden:
        print(
            "WARNING: loading a historical checkpoint whose trained decoder "
            f"used observed property conditioning: {forbidden}. New training "
            "forbids this, but reproducing this checkpoint requires its original "
            "input contract."
        )
    else:
        print("Observed property conditioning: disabled")
    return load_linker_latent_library(
        processed_linker_map_path=args.linker_map,
        linker_model=utility_model,
        params_template=params_template,
        motif_vocab=motif_vocab,
        checkpoint_path=args.linker_checkpoint,
        mol_builder_cls=UtilityMolBuilder,
        mol_builder_kwargs=builder_kwargs,
        cg_build_batch_fn=utility_build_encoder_batch,
        cg_batch_padding=EncoderBatchPadding(),
        linker_type_key="id",
        batch_size=args.linker_latent_batch_size,
    )


def get_model_config(args):
    from MOFMOD.classification import validate_classification_head

    validate_classification_head(getattr(args, "classification_head", "softmax"))
    config = _get_model_config(args)
    if args.model in NORMALIZATION_MODELS:
        from MOFMOD.normalization import DEFAULT_NORMALIZATION, validate_normalization

        config["normalization"] = validate_normalization(getattr(args, "normalization", None) or DEFAULT_NORMALIZATION)
    return config


def _get_model_config(args):
    if args.model in ("atom_cgcnn", "atom_alignn"):
        from MOFMOD.atom_training import get_model_config as get_atomic_model_config
        return get_atomic_model_config(args)
    if args.model == "cgcnn":
        return dict(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_types=3,
            cutoff=args.cgcnn_cutoff,
            max_neighbors=args.max_neighbors,
            dmin=args.dmin,
            step=args.step,
            max_image_number=args.max_image_number,
            readout_hidden_dim=args.readout_hidden_dim,
            n_h=args.n_h,
            use_type_embedding=not args.no_type_embedding,
            type_embed_dim=args.type_embed_dim,
        )

    if args.model == "hier_cgcnn_full_3body":
        motif_angle_basis_size = (
            args.motif_angle_basis_size
            if args.motif_angle_basis_size is not None
            else args.token_angle_basis_size
        )

        motif_angular_hidden_dim = (
            args.motif_angular_hidden_dim
            if args.motif_angular_hidden_dim is not None
            else args.token_angular_hidden_dim
        )

        linker_angle_basis_size = (
            args.linker_angle_basis_size
            if args.linker_angle_basis_size is not None
            else args.token_angle_basis_size
        )

        linker_angular_hidden_dim = (
            args.linker_angular_hidden_dim
            if args.linker_angular_hidden_dim is not None
            else args.token_angular_hidden_dim
        )

        config = {
            "d_model": args.d_model,

            "atom_layers": args.atom_layers,
            "motif_layers": args.motif_layers,
            "linker_layers": args.linker_layers,

            "atom_cutoff": args.atom_cutoff,
            "motif_cutoff": args.motif_cutoff,
            "linker_cutoff": args.linker_cutoff,

            "atom_max_neighbors": args.atom_max_neighbors,
            "motif_max_neighbors": args.motif_max_neighbors,
            "linker_max_neighbors": args.linker_max_neighbors,

            "atom_max_image_number": args.atom_max_image_number,
            "motif_max_image_number": args.motif_max_image_number,
            "linker_max_image_number": args.linker_max_image_number,

            "dmin": args.dmin,
            "step": args.step,

            "atom_embed_dim": args.atom_embed_dim,

            "readout_hidden_dim": args.readout_hidden_dim,
            "n_h": args.n_h,

            "atom_angle_basis_size": args.atom_angle_basis_size,
            "atom_angular_hidden_dim": args.atom_angular_hidden_dim,

            "motif_angle_basis_size": motif_angle_basis_size,
            "motif_angular_hidden_dim": motif_angular_hidden_dim,

            "linker_angle_basis_size": linker_angle_basis_size,
            "linker_angular_hidden_dim": linker_angular_hidden_dim,

            "lattice_gram_hidden_dim": args.lattice_gram_hidden_dim,
            "use_lattice_descriptor": not args.no_lattice_descriptor,
            "use_three_body": not args.pairwise_convolutions,
            "atom_only": args.atom_only,

            "token_value_embed_dim": args.token_value_embed_dim,
            "use_token_type_value_embedding": not args.no_type_embedding,

            "task_type": args.task_type,
            "num_classes": args.num_classes,
        }
        if getattr(args, "explicit_token_vocab_limits", False):
            if args.no_type_embedding:
                raise ValueError("Explicit token vocabulary limits require learned token embeddings")
            for key in ("max_motif_type_id", "max_linker_type_id", "max_node_type_id"):
                value = int(getattr(args, key))
                if value < 1:
                    raise ValueError(f"{key} must be positive")
                config[key] = value
        config.pop("token_angle_basis_size", None)
        config.pop("token_angular_hidden_dim", None)

        return config

    if args.model == "hier_alignn":
        config = {
            "d_model": args.d_model,
            "atom_layers": args.atom_layers,
            "motif_layers": args.motif_layers,
            "linker_layers": args.linker_layers,
            "atom_gcn_layers": args.atom_gcn_layers,
            "motif_gcn_layers": args.motif_gcn_layers,
            "linker_gcn_layers": args.linker_gcn_layers,
            "atom_cutoff": args.atom_cutoff,
            "motif_cutoff": args.motif_cutoff,
            "linker_cutoff": args.linker_cutoff,
            "atom_max_neighbors": args.atom_max_neighbors,
            "motif_max_neighbors": args.motif_max_neighbors,
            "linker_max_neighbors": args.linker_max_neighbors,
            "atom_max_image_number": args.atom_max_image_number,
            "motif_max_image_number": args.motif_max_image_number,
            "linker_max_image_number": args.linker_max_image_number,
            "atom_embed_dim": args.atom_embed_dim,
            "alignn_edge_bins": args.alignn_edge_bins,
            "alignn_triplet_bins": args.alignn_triplet_bins,
            "alignn_embedding_dim": args.alignn_embedding_dim,
            "alignn_line_graph_neighbors": args.alignn_line_graph_neighbors,
            "readout_hidden_dim": args.readout_hidden_dim,
            "n_h": args.n_h,
            "lattice_gram_hidden_dim": args.lattice_gram_hidden_dim,
            "token_value_embed_dim": args.token_value_embed_dim,
            "use_token_type_value_embedding": not args.no_type_embedding,
            "task_type": args.task_type,
            "num_classes": args.num_classes,
        }
        return config

    raise ValueError(f"Unknown model: {args.model}")

def default_save_dir(args):
    target = args.target_key.lower()

    return f"models/MOF_{args.model}_{target}"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--normalization", choices=["layer", "legacy_batch", "none", "batch"], default=None,
        help="batch is the default masked training-only running BatchNorm. Historical --resume recovers the saved mode.",
    )

    parser.add_argument(
        "--model",
        choices=["cgcnn", "hier_cgcnn_full_3body", "hier_alignn", "atom_cgcnn", "atom_alignn"],
        default="hier_cgcnn_full_3body",
    )

    parser.add_argument(
        "--gpu",
        default="3",
        help=(
            "GPU ID or comma-separated GPU IDs. For example, --gpu 0,1 enables "
            "synchronous data-parallel training across two visible GPUs."
        ),
    )

    parser.add_argument(
        "--data-dir",
        default="Data_v4",
        help=(
            "Directory containing the extxyz dataset, fg_type_map.json, and "
            "by default the processed node/linker catalogs"
        ),
    )

    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional explicit extxyz path overriding --data-dir discovery",
    )

    parser.add_argument(
        "--node-model-dir",
        default="models/NodeAE_v4",
        help="Directory containing node config.json and best_model.msgpack",
    )

    parser.add_argument(
        "--linker-model-dir",
        default="models/HierAE_v4_2",
        help=(
            "Directory containing linker config.json, motif_vocab.json, and "
            "best_model.msgpack"
        ),
    )

    parser.add_argument(
        "--target-key",
        default="bandgap",
    )

    parser.add_argument(
        "--save-dir",
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume exactly from save-dir/training_state.ckpt. The current "
            "arguments must match the saved run configuration."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument("--split-seed", type=int,
                        help="Optional membership seed independent of model initialization and training seed.")
    parser.add_argument("--warmup-epochs", type=float,
                        help="Explicit learning-rate warmup length. Default preserves the historical 5 percent schedule.")
    parser.add_argument("--end-lr-scale", type=float, default=0.05,
                        help="Final cosine-schedule learning rate divided by peak learning rate.")
    parser.add_argument("--readout-dropout", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Training-only uniform softmax label smoothing. Evaluation uses hard-label loss.")
    parser.add_argument("--split-reference-config", type=Path,
                        help="Require exact ordered split hashes from this historical config before training.")
    parser.add_argument("--selection-metric", choices=["loss", "macro_f1"], default="loss")
    parser.add_argument("--checkpoint-tiebreak", choices=["first", "validation_loss"], default="first",
                        help="Optional lower validation cross-entropy tie-break among identical best macro-F1 scores.")
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--stratified-split", action="store_true",
                        help="Classification-only stratified 80/10/10 split.")
    parser.add_argument("--class-balance", choices=["none", "balanced", "balanced_softmax"], default="none",
                        help="Training-only class balancing: weighted CE or Balanced Softmax with log class counts.")
    parser.add_argument("--class-weight-power", type=float, default=1.0,
                        help="Balanced-loss frequency exponent in [0,1]. Zero gives uniform weights, 0.5 square-root weights.")
    parser.add_argument("--split-file", type=Path,
                        help="Fixed JSON train/validation/test structure IDs; independent of training seed.")

    parser.add_argument(
        "--batch-size",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=70,
    )

    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help=(
            "Fraction of the fixed training split to use; validation and "
            "test splits remain unchanged"
        ),
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="Exact number of examples from the fixed training split to use.",
    )
    parser.add_argument(
        "--common-hierarchy-filter",
        action="store_true",
        help=(
            "Apply the same hierarchy and token-cap eligibility filters to "
            "all model types for controlled cross-architecture comparisons."
        ),
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--max-tokens-cap",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-tokens-percentile",
        type=float,
        default=100,
    )

    parser.add_argument(
        "--d-model",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--n-layers",
        type=int,
        default=1,
    )



    parser.add_argument(
        "--no-remove-rare-atoms",
        action="store_true",
    )

    parser.add_argument(
        "--rare-atom-threshold",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--per-species-baseline",
        action="store_true",
    )

    parser.add_argument(
        "--node-config",
        default=None,
        help="Optional explicit override for --node-model-dir/config.json",
    )

    parser.add_argument(
        "--node-topologies",
        default=None,
        help="Optional explicit processed node-topology path",
    )

    parser.add_argument(
        "--node-checkpoint",
        default=None,
        help="Optional explicit override for the node checkpoint",
    )

    parser.add_argument(
        "--node-atom-vocab",
        default=None,
        help="Optional explicit override for --node-model-dir/atom_vocab.json",
    )

    parser.add_argument(
        "--node-coord-vocab",
        default=None,
        help="Optional explicit override for --node-model-dir/coord_vocab.json",
    )

    parser.add_argument(
        "--linker-config",
        default=None,
        help="Optional explicit override for --linker-model-dir/config.json",
    )

    parser.add_argument(
        "--linker-map",
        default=None,
        help="Optional explicit processed linker-map path",
    )

    parser.add_argument(
        "--motif-vocab",
        default=None,
        help="Optional explicit override for the linker motif vocabulary",
    )

    parser.add_argument(
        "--linker-checkpoint",
        default=None,
        help="Optional explicit override for the linker checkpoint",
    )

    parser.add_argument(
        "--fg-type-map",
        default=None,
        help="Optional explicit functional-group type-map path",
    )

    parser.add_argument(
        "--node-latent-batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--linker-latent-batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--token-mode",
        choices=[
            "all",
            "node_motif_linker",
            "node_linker",
            "node_motif",
        ],
        default="node_motif_linker",
    )
    parser.add_argument(
        "--motif-row-field",
        choices=["motif_row_id", "source_motif_id"],
        default="source_motif_id",
        help=(
            "Explicit extxyz array containing the motif latent row. Use "
            "source_motif_id only with a source-native processed_linker_map; "
            "combined/remapped datasets must use motif_row_id. This option is "
            "required when pretrained latent libraries are enabled; no field "
            "is selected automatically."
        ),
    )

    parser.add_argument(
        "--cgcnn-cutoff",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--readout-hidden-dim",
        type=int,
        default=128,
    )
    parser.add_argument(
    "--token-value-embed-dim",
    type=int,
    default=32,
)

    parser.add_argument(
        "--no-normalize-messages",
        action="store_true",
    )

    parser.add_argument("--task-type", choices=["regression", "classification"], default="regression",)
    parser.add_argument("--num-classes", type=int, default=None,)
    # Existing experiment commands may still explicitly select the default head.
    parser.add_argument("--classification-head", choices=["softmax"], default="softmax",
                        help=argparse.SUPPRESS)

    parser.add_argument("--node-latent-lib", type=str, default=None)
    parser.add_argument("--linker-latent-lib", type=str, default=None)
    parser.add_argument("--max-neighbors", type=int, default=None)
    parser.add_argument("--dmin", type=float, default=0.1)
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--max-image-number", type=int, default=1)

    parser.add_argument("--n-h", type=int, default=1)

    parser.add_argument("--no-type-embedding", action="store_true")
    parser.add_argument("--type-embed-dim", type=int, default=16)

    parser.add_argument("--normalize-target", action="store_true")

    parser.add_argument("--atom-layers", type=int, default=3)
    parser.add_argument("--motif-layers", type=int, default=2)
    parser.add_argument("--linker-layers", type=int, default=2)

    parser.add_argument("--atom-gcn-layers", type=int, default=1)
    parser.add_argument("--motif-gcn-layers", type=int, default=1)
    parser.add_argument("--linker-gcn-layers", type=int, default=1)
    parser.add_argument("--alignn-edge-bins", type=int, default=80)
    parser.add_argument("--alignn-triplet-bins", type=int, default=40)
    parser.add_argument("--alignn-embedding-dim", type=int, default=64)
    parser.add_argument("--alignn-line-graph-neighbors", type=int, default=8)

    parser.add_argument("--atom-cutoff", type=float, default=6.0)
    parser.add_argument("--motif-cutoff", type=float, default=8.0)
    parser.add_argument("--linker-cutoff", type=float, default=12.0)

    parser.add_argument("--atom-max-neighbors", type=int, default=24)
    parser.add_argument("--motif-max-neighbors", type=int, default=16)
    parser.add_argument("--linker-max-neighbors", type=int, default=16)

    parser.add_argument("--atom-max-image-number", type=int, default=1)
    parser.add_argument("--motif-max-image-number", type=int, default=1)
    parser.add_argument("--linker-max-image-number", type=int, default=1)


    parser.add_argument("--atom-embed-dim", type=int, default=64)


    parser.add_argument(
    "--atom-angle-basis-size",
    type=int,
    default=8,
    help="Number of angular basis functions for the atom-level 3-body graph.",
        )
    
    parser.add_argument("--explicit-token-vocab-limits", action="store_true",
                        help="Opt in to saving the supplied maximum token IDs in the full CGCNN model config. Historical defaults are unchanged.")
    parser.add_argument(
        "--max-motif-type-id",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--max-linker-type-id",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--max-node-type-id",
        type=int,
        default=10000,
    )

    parser.add_argument(
    "--atom-angular-hidden-dim",
    type=int,
    default=32,
    help="Hidden dimension of the atom-level triplet network.",
        )

    parser.add_argument(
    "--motif-angle-basis-size",
    type=int,
    default=None,
    help=(
        "Number of angular basis functions for the motif/node 3-body graph. "
        "Falls back to --token-angle-basis-size when omitted."
    ),
        )

    parser.add_argument(
    "--motif-angular-hidden-dim",
    type=int,
    default=None,
    help=(
        "Hidden dimension of the motif/node triplet network. "
        "Falls back to --token-angular-hidden-dim when omitted."
    ),
        )

    parser.add_argument("--linker-angle-basis-size",type=int,default=None,help=(
    "Number of angular basis functions for the linker/node 3-body graph. "
    "Falls back to --token-angle-basis-size when omitted."),)

    parser.add_argument("--linker-angular-hidden-dim",type=int,default=None,
    help=(
    "Hidden dimension of the linker/node triplet network. "
    "Falls back to --token-angular-hidden-dim when omitted."),)

    # Legacy shared-token options retained for older 3-body models.
    parser.add_argument("--token-angle-basis-size",type=int,default=8,)

    parser.add_argument("--token-angular-hidden-dim",type=int,default=32,)

    parser.add_argument("--lattice-gram-hidden-dim",type=int,default=64, )
    parser.add_argument(
        "--no-lattice-descriptor",
        action="store_true",
        help="Exclude the normalized lattice Gram descriptor from readout.",
    )
    parser.add_argument(
        "--pairwise-convolutions",
        action="store_true",
        help="Use pairwise CGCNN layers without angular triplet context.",
    )
    parser.add_argument(
        "--atom-only",
        action="store_true",
        help="Bypass all hierarchy levels and read out the atom graph directly.",
    )

    parser.add_argument(
        "--max-atoms-cap",
        type=int,
        default=None,
        help=(
            "Optional whole-MOF atom-count limit. MOFs above the limit are "
            "removed before splitting; atoms are never truncated. Disabled "
            "by default."
        ),
    )
    parser.add_argument("--max-atoms-percentile", type=float, default=100)

    parser.add_argument(
        "--readout-attention-layers",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--readout-attention-heads",
        type=int,
        default=4,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    from MOFMOD.normalization import resolve_run_normalization
    from MOFMOD.classification import validate_label_smoothing

    validate_label_smoothing(args.label_smoothing, args.task_type, args.classification_head)

    if args.model in NORMALIZATION_MODELS:
        saved_config = None
        if args.resume:
            saved_config = load_config(Path(args.save_dir or default_save_dir(args)) / "config.json")
        args.normalization = resolve_run_normalization(args.normalization, saved_config)
        print("Model normalization:", args.normalization)
    elif args.normalization is not None:
        raise ValueError("--normalization selects the CGCNN/ALIGNN normalization policy only")

    gpu_ids = [device_id.strip() for device_id in str(args.gpu).split(",")]
    if not gpu_ids or any(not device_id for device_id in gpu_ids):
        raise ValueError("--gpu must contain one or more comma-separated device IDs")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"--gpu contains duplicate device IDs: {args.gpu!r}")
    args.gpu = ",".join(gpu_ids)

    ablation_only_flags = {
        "--no-lattice-descriptor": args.no_lattice_descriptor,
        "--pairwise-convolutions": args.pairwise_convolutions,
        "--atom-only": args.atom_only,
    }
    enabled_ablation_flags = [
        name for name, enabled in ablation_only_flags.items() if enabled
    ]
    if enabled_ablation_flags and args.model != "hier_cgcnn_full_3body":
        raise ValueError(
            f"{', '.join(enabled_ablation_flags)} require "
            "--model hier_cgcnn_full_3body."
        )

    if not 0.0 < args.train_fraction <= 1.0:
        raise ValueError("--train-fraction must be in the interval (0, 1]")
    if args.train_size is not None and args.train_size < 1:
        raise ValueError("--train-size must be positive")
    if args.train_size is not None and args.train_fraction != 1.0:
        raise ValueError("--train-size cannot be combined with --train-fraction")
    if args.model in ("hier_alignn", "atom_alignn"):
        layer_values = {
            "atom_layers": args.atom_layers,
            "motif_layers": args.motif_layers,
            "linker_layers": args.linker_layers,
            "atom_gcn_layers": args.atom_gcn_layers,
            "motif_gcn_layers": args.motif_gcn_layers,
            "linker_gcn_layers": args.linker_gcn_layers,
        }
        negative_layers = {
            name: value for name, value in layer_values.items() if value < 0
        }
        if negative_layers:
            raise ValueError(
                f"ALIGNN layer counts must be non-negative: {negative_layers}"
            )
        if args.alignn_edge_bins < 2 or args.alignn_triplet_bins < 2:
            raise ValueError("ALIGNN edge and triplet RBF bins must be at least 2")
        if args.alignn_embedding_dim < 1:
            raise ValueError("--alignn-embedding-dim must be positive")
        if args.alignn_line_graph_neighbors < 1:
            raise ValueError("--alignn-line-graph-neighbors must be positive")

    if args.node_latent_lib in ["None", "none", "null", "", "False", "false"]:
        args.node_latent_lib = None

    if args.linker_latent_lib in ["None", "none", "null", "", "False", "false"]:
        args.linker_latent_lib = None

    if (args.node_latent_lib is None) != (args.linker_latent_lib is None):
        raise ValueError(
            "Provide both --node-latent-lib and --linker-latent-lib, "
            "or provide neither to use learned embeddings."
        )

    use_pretrained_latents = (
        args.node_latent_lib is not None
        and args.linker_latent_lib is not None
    )
    if use_pretrained_latents and args.motif_row_field is None:
        raise ValueError(
            "Pretrained latent libraries require an explicit motif-row "
            "mapping. Pass --motif-row-field source_motif_id for a "
            "source-native extxyz/catalog pair, or --motif-row-field "
            "motif_row_id for a combined/remapped pair. No automatic "
            "fallback is permitted."
        )
    args = resolve_input_paths(
        args,
        require_latent_models=use_pretrained_latents,
    )

    allowed_hierarchy_modes = {"all", "node_motif_linker"}
    if args.model == "hier_cgcnn_full_3body":
        allowed_hierarchy_modes.update({"node_linker", "node_motif"})
    if args.model in ["hier_cgcnn_full_3body", "hier_alignn"] and args.token_mode not in allowed_hierarchy_modes:
        raise ValueError(
            "The strict three-level hierarchical model requires motif, linker, and "
            "node tokens. Use --token-mode node_motif_linker."
        )

    if args.model in ["hier_cgcnn_full_3body", "hier_alignn"] and args.token_mode == "all":
        args.token_mode = "node_motif_linker"

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    visible_devices = jax.local_devices()
    visible_gpus = [device for device in visible_devices if device.platform == "gpu"]
    if len(gpu_ids) > 1 and len(visible_gpus) != len(gpu_ids):
        raise RuntimeError(
            f"Requested {len(gpu_ids)} GPUs via --gpu {args.gpu!r}, but JAX sees "
            f"{len(visible_gpus)} local GPU device(s): {visible_gpus}. Check that "
            "the requested devices are available and visible to this process."
        )
    print("JAX devices:", visible_devices)
    print("Selected model:", args.model)
    print("Data directory:", Path(args.data_dir).expanduser().resolve())
    print("Resolved dataset:", args.dataset)
    if use_pretrained_latents:
        print("Node-model directory:", Path(args.node_model_dir).expanduser().resolve())
        print("Linker-model directory:", Path(args.linker_model_dir).expanduser().resolve())
        print("Explicit motif-row field:", args.motif_row_field)
    print("Training-split fraction:", args.train_fraction)
    if args.train_size is not None:
        print("Requested training examples:", args.train_size)

    rng = jax.random.PRNGKey(args.seed)

    if use_pretrained_latents:
        print("Using pretrained token representations.")

        print("Building node latent library...")
        node_latent_lib = build_node_latent_library(args, rng)

        print("Building linker latent library...")
        linker_latent_lib = build_linker_latent_library(args, rng)

    else:
        print("Using learned token embeddings; no pretrained latent libraries.")
        node_latent_lib = None
        linker_latent_lib = None

    with open(args.fg_type_map) as f:
        fg_type_map = json.load(f)

    if args.task_type == "classification" and args.model not in ["hier_cgcnn_full_3body", "hier_alignn", "atom_cgcnn", "atom_alignn"]:
        raise ValueError("Classification requires a hierarchical or atom-only model in this script.")

    model_config = get_model_config(args)
    if args.readout_dropout:
        if args.model not in ("hier_cgcnn_full_3body", "hier_alignn", "atom_cgcnn", "atom_alignn"):
            raise ValueError("Readout dropout requires full three-body CGCNN, ALIGNN or an atom-only control")
        if not 0 <= args.readout_dropout < 1:
            raise ValueError("Readout dropout must be in [0, 1)")
        model_config["readout_dropout"] = args.readout_dropout

    save_dir = args.save_dir or default_save_dir(args)

    print("Model config:")
    print(json.dumps(model_config, indent=2))

    print("Save dir:", save_dir)

    model, state, train_dataset, val_dataset, test_dataset, batch_size, epochs, max_tokens = initialize_training(
        dataset_path=args.dataset,
        save_dir=save_dir,
        node_latent_lib=node_latent_lib,
        linker_latent_lib=linker_latent_lib,
        fg_type_map=fg_type_map,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        model_config=model_config,
        seed=args.seed,
        target_key=args.target_key,
        max_tokens_cap=args.max_tokens_cap,
        max_tokens_percentile=args.max_tokens_percentile,
        remove_rare_atoms=not args.no_remove_rare_atoms,
        rare_atom_threshold=args.rare_atom_threshold,
        per_species_baseline=args.per_species_baseline,
        model_name=args.model,
        token_mode=args.token_mode,
        task_type=args.task_type,
        num_classes=args.num_classes,
        normalize_target=args.normalize_target,
        max_atoms_cap=args.max_atoms_cap,
        max_atoms_percentile=args.max_atoms_percentile,
        train_fraction=args.train_fraction,
        train_size=args.train_size,
        common_hierarchy_filter=args.common_hierarchy_filter,
        motif_row_field=args.motif_row_field,
        resume=args.resume,
        warmup_epochs=args.warmup_epochs,
        end_lr_scale=args.end_lr_scale,
        stratified_split=args.stratified_split,
        split_file=args.split_file,
        class_balance=args.class_balance,
        selection_metric=args.selection_metric,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        checkpoint_tiebreak=args.checkpoint_tiebreak,
        label_smoothing=args.label_smoothing,
        split_reference_config=args.split_reference_config,
        split_seed=args.split_seed,
        class_weight_power=args.class_weight_power,
    )

    parameter_count = sum(
        int(parameter.size)
        for parameter in jax.tree_util.tree_leaves(state.params)
    )
    print(f"Number of trainable parameters: {parameter_count:,}")

    print("Starting training...")

    best_state = train_model(
        model=model,
        state=state,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        max_tokens=max_tokens,
        epochs=epochs,
        save_dir=save_dir,
        seed=args.seed,
        resume=args.resume,
        class_balance=args.class_balance,
        class_weight_power=args.class_weight_power,
        selection_metric=args.selection_metric,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        checkpoint_tiebreak=args.checkpoint_tiebreak,
    )

    return best_state


if __name__ == "__main__":
    main()
