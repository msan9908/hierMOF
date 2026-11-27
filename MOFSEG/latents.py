
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from io import StringIO
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import json
import math

import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
from ase import Atoms
from ase.io import read
from NodeEncoder.node_data import normalize_atom_label, normalize_coordination


class LatentMappingError(ValueError):
    """Raised when a segmented MOF cannot be mapped exactly to latent rows."""


# Dataclasses


@dataclass
class NodeInstance:
    fragment_inst_id: int
    node_type_id: int
    atom_indices: List[int]
    com: np.ndarray
    latent: Optional[np.ndarray] = None


@dataclass
class FGInstance:
    fg_inst_id: int
    fg_type_id: int
    atom_indices: List[int]
    com: np.ndarray
    parent_linker_fragment_inst_id: Optional[int] = None
    motif_row_id: Optional[int] = None
    matched_motif_id: Optional[int] = None
    matched_motif_type: Optional[str] = None
    matched_motif_latent: Optional[np.ndarray] = None


@dataclass
class MotifAttachment:
    motif_id: int
    motif_type: str
    latent: np.ndarray
    fg_inst_id: Optional[int] = None
    position: Optional[np.ndarray] = None
    atom_indices: Optional[List[int]] = None


@dataclass
class LinkerInstance:
    fragment_inst_id: int
    linker_type_id: int
    atom_indices: List[int]
    com: np.ndarray
    z_linker: Optional[np.ndarray] = None
    motifs: List[MotifAttachment] = field(default_factory=list)


@dataclass
class EncodedMOF:
    qmof_id: str
    lattice: np.ndarray
    pbc: np.ndarray
    node_instances: List[NodeInstance]
    linker_instances: List[LinkerInstance]
    fg_instances: List[FGInstance]
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_serializable(self) -> Dict[str, Any]:
        def _conv(x: Any) -> Any:
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, list):
                return [_conv(v) for v in x]
            if isinstance(x, dict):
                return {k: _conv(v) for k, v in x.items()}
            if hasattr(x, "__dataclass_fields__"):
                return _conv(asdict(x))
            return x

        return _conv(asdict(self))

# Checkpoint helpers
def _ensure_variables_dict(params_or_variables):
    if isinstance(params_or_variables, dict) and "params" in params_or_variables:
        return params_or_variables
    return {"params": params_or_variables}

def load_model(params_template: Any, path: Union[str, Path]) -> Any:
    """Load Flax parameters serialized via flax.serialization.to_bytes."""
    with open(path, "rb") as f:
        return serialization.from_bytes(params_template, f.read())


def _batched(iterable: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]


def load_config(path):
    with open(path) as f:
        return json.load(f)



@dataclass
class _NodeRecord:
    node_id: int
    smiles: str
    atoms: List[Dict[str, Any]]
    bonds: List[Dict[str, int]]
    coordination: Dict[str, Any]


def _load_node_records(json_path: Union[str, Path]) -> List[_NodeRecord]:
    with open(json_path) as f:
        data = json.load(f)

    out: List[_NodeRecord] = []
    for d in data:
        atoms = [
            {**atom, "symbol": normalize_atom_label(atom["symbol"])}
            for atom in d.get("atoms", [])
        ]
        out.append(
            _NodeRecord(
                node_id=int(d.get("node_id", -1)),
                smiles=d.get("smiles", ""),
                atoms=atoms,
                bonds=d.get("bonds", []),
                coordination=normalize_coordination(d.get("coordination", {})),
            )
        )
    return out


def _build_atom_vocab(records: Sequence[_NodeRecord]) -> Dict[str, int]:
    syms = sorted({a["symbol"] for r in records for a in r.atoms})
    return {s: i + 1 for i, s in enumerate(syms)}  # 0 reserved for padding


def _build_coord_vocab(records: Sequence[_NodeRecord], max_cn: int = 12) -> Dict[str, int]:
    keys = set()
    for r in records:
        for elem, vals in r.coordination.items():
            for entry in vals:
                cn = min(int(entry["coordination_number"]), max_cn)
                keys.add(f"{elem}_CN{cn}")
    return {k: i for i, k in enumerate(sorted(keys))}


def _record_to_graph(
    rec: _NodeRecord,
    atom_vocab: Mapping[str, int],
    coord_vocab: Mapping[str, int],
    max_cn: int = 12,
) -> Dict[str, Any]:
    n = len(rec.atoms)
    c = len(coord_vocab)

    idx_map = {a["idx"]: i for i, a in enumerate(rec.atoms)}

    node_x = np.zeros((n,), dtype=np.int32)
    for i, a in enumerate(rec.atoms):
        node_x[i] = atom_vocab[a["symbol"]]

    adj = np.zeros((n, n), dtype=np.float32)
    for b in rec.bonds:
        u = idx_map[b["u"]]
        v = idx_map[b["v"]]
        adj[u, v] = 1.0
        adj[v, u] = 1.0

    coord_target = np.zeros((c,), dtype=np.float32)
    for elem, vals in rec.coordination.items():
        for entry in vals:
            cn = min(int(entry["coordination_number"]), max_cn)
            key = f"{elem}_CN{cn}"
            if key in coord_vocab:
                coord_target[coord_vocab[key]] = 1.0

    return {
        "node_x": node_x,
        "adj": adj,
        "coord_target": coord_target,
        "num_nodes": n,
        "node_id": rec.node_id,
        "smiles": rec.smiles,
    }


def _build_node_batch(samples: Sequence[Dict[str, Any]], max_nodes: int) -> Dict[str, jnp.ndarray]:
    batch = {"node_x": [], "adj": [], "node_mask": [], "coord_target": []}

    for s in samples:
        n = int(s["num_nodes"])
        pad = max_nodes - n

        node_x = jnp.pad(jnp.asarray(s["node_x"], dtype=jnp.int32), ((0, pad),), constant_values=0)
        adj = jnp.pad(jnp.asarray(s["adj"], dtype=jnp.float32), ((0, pad), (0, pad)))
        mask = jnp.concatenate(
            [jnp.ones(n, dtype=jnp.float32), jnp.zeros(pad, dtype=jnp.float32)], axis=0
        )

        batch["node_x"].append(node_x)
        batch["adj"].append(adj)
        batch["node_mask"].append(mask)
        batch["coord_target"].append(jnp.asarray(s["coord_target"], dtype=jnp.float32))

    return {k: jnp.stack(v) for k, v in batch.items()}



# node latents


def load_node_latent_library(
    node_topologies_path: Union[str, Path],
    node_model: Any,
    params_template: Any,
    checkpoint_path: Union[str, Path],
    batch_size: int = 64,
    atom_vocab: Optional[Mapping[str, int]] = None,
    coord_vocab: Optional[Mapping[str, int]] = None,
    max_nodes: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Build a lookup: node_type_id -> node latent (z_graph).

    Parameters
    ----------
    node_topologies_path:
        Path to node_topologies.json.
    node_model:
        Initialized Flax model instance exposing encode(batch) -> {"z_graph": ...}
        or __call__(batch) returning {"z_graph": ...}.
    params_template:
        Template params from model.init(...), used for deserialization shape.
    checkpoint_path:
        Saved Flax params path produced by serialization.to_bytes(params).
    batch_size:
        Number of node types encoded per forward pass.

    Returns
    -------
    dict[int, np.ndarray]
        Mapping from node_id to latent vector.
    """
    records = _load_node_records(node_topologies_path)
    atom_vocab = (
        {str(key): int(value) for key, value in atom_vocab.items()}
        if atom_vocab is not None
        else _build_atom_vocab(records)
    )
    coord_vocab = (
        {str(key): int(value) for key, value in coord_vocab.items()}
        if coord_vocab is not None
        else _build_coord_vocab(records)
    )
    graphs = [_record_to_graph(r, atom_vocab, coord_vocab) for r in records]
    catalog_max_nodes = max(g["num_nodes"] for g in graphs)
    if max_nodes is None:
        max_nodes = catalog_max_nodes
    else:
        max_nodes = int(max_nodes)
        if catalog_max_nodes > max_nodes:
            raise ValueError(
                "Node topology catalog contains a graph with "
                f"{catalog_max_nodes} atoms, but the checkpoint was trained "
                f"with max_nodes={max_nodes}"
            )

    params = load_model(params_template, checkpoint_path)
    vars_dict = _ensure_variables_dict(params)

    latent_lib: Dict[int, np.ndarray] = {}
    for chunk in _batched(graphs, batch_size):
        batch = _build_node_batch(chunk, max_nodes=max_nodes)

        if not hasattr(node_model, "apply"):
            raise ValueError("node_model must be a Flax module with .apply(...)")
        if hasattr(node_model, "encode"):
            enc = node_model.apply(vars_dict, batch, method=node_model.encode)
        else:
            enc = node_model.apply(vars_dict, batch)

        z = np.asarray(enc["z_graph"])
        for sample, zi in zip(chunk, z):
            latent_lib[int(sample["node_id"])] = zi

    return latent_lib



# Linker latent library


def normalize_group(name: str) -> str:
    import re
    m = re.match(r"(.*)_\d+$", name)
    return m.group(1) if m else name


def build_motif_vocab_from_entries(entries: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    vocab = {"<PAD>": 0}
    for entry in entries:
        for group_name in entry["groups"].keys():
            group_name = normalize_group(group_name)
            if group_name not in vocab:
                vocab[group_name] = len(vocab)
    return vocab


def _load_json(path: Union[str, Path]) -> Any:
    with open(path) as f:
        return json.load(f)


def load_linker_latent_library(
    processed_linker_map_path: Union[str, Path],
    linker_model: Any,
    params_template: Any,
    motif_vocab: Dict[str, int],
    checkpoint_path: Union[str, Path],
    mol_builder_cls: Any,
    cg_build_batch_fn: Callable[[Any], Dict[str, np.ndarray]],
    linker_type_key: str = "id",
    batch_size: int = 32,
) -> Dict[int, Dict[str, Any]]:
    raw_entries = _load_json(processed_linker_map_path)
    if isinstance(raw_entries, dict):
        entries = list(raw_entries.values())
    else:
        entries = list(raw_entries)

    builder = mol_builder_cls(motif_vocab)
    params = load_model(params_template, checkpoint_path)
    vars_dict = _ensure_variables_dict(params)

    # Build once, keep entry together with mol
    mol_records = []
    for entry_index, entry in enumerate(entries):
        try:
            mol = builder.build(entry)
        except Exception as exc:
            group_indices = [
                int(atom_index)
                for atom_indices in entry.get("groups", {}).values()
                for atom_index in atom_indices
            ]
            raise ValueError(
                "Failed to build linker latent-library record "
                f"index={entry_index}, "
                f"{linker_type_key}={entry.get(linker_type_key)!r}, "
                f"declared_num_atoms={entry.get('num_atoms')!r}, "
                f"maximum_group_atom_index="
                f"{max(group_indices) if group_indices else None!r}, "
                f"standardized_smiles={entry.get('standardized_smiles')!r}. "
                "Verify that --linker-map points to the model-compatible "
                "_mofmod/processed_linker_map.json from the same combined "
                "training run as the linker checkpoint."
            ) from exc
        mol_records.append((entry, mol))

    latent_lib: Dict[int, Dict[str, Any]] = {}

    for chunk in _batched(mol_records, batch_size):
        entry_chunk = [entry for entry, _ in chunk]
        mol_chunk = [mol for _, mol in chunk]

        batch_list = [cg_build_batch_fn(mol) for mol in mol_chunk]

        batch = {}
        for key in batch_list[0].keys():
            batch[key] = jnp.stack([jnp.asarray(b[key]) for b in batch_list])

        enc = linker_model.apply(
            vars_dict,
            batch,
            method=linker_model.encode_full,
        )

        z = np.asarray(enc["z"])
        h_f = np.asarray(enc["h_f"])

        for i, (entry, mol) in enumerate(chunk):
            linker_type_id = int(entry[linker_type_key])

            if linker_type_id in latent_lib:
                raise ValueError(
                    "Duplicate linker type ID in processed linker map: "
                    f"{linker_type_id}. MOFMOD requires exactly one motif-row "
                    "assignment per linker type."
                )

            expected_atom_to_motif = entry.get("atom_to_motif_id")
            if expected_atom_to_motif is not None and list(
                map(int, expected_atom_to_motif)
            ) != list(map(int, mol.atom_to_motif)):
                raise ValueError(
                    f"linker_type_id={linker_type_id}: stored atom_to_motif_id "
                    "does not match the motif row ordering built for the encoder"
                )

            expected_instances = entry.get("motif_instances")
            if expected_instances is not None:
                for motif_id, motif_info in mol.motif_instances.items():
                    expected = expected_instances.get(
                        str(motif_id), expected_instances.get(motif_id)
                    )
                    if expected is None:
                        raise ValueError(
                            f"linker_type_id={linker_type_id}: missing explicit "
                            f"metadata for motif_id={motif_id}"
                        )
                    if (
                        list(map(int, expected["atom_indices"]))
                        != list(map(int, motif_info["atoms"]))
                        or normalize_group(str(expected["motif_type"]))
                        != normalize_group(str(motif_info["type"]))
                    ):
                        raise ValueError(
                            f"linker_type_id={linker_type_id}, motif_id={motif_id}: "
                            "stored motif atoms/type do not match the encoded motif row"
                        )

            latent_lib[linker_type_id] = {
                "z_linker": z[i],
                "motif_latents": h_f[i, : mol.num_motifs],
                "motif_instances": mol.motif_instances,
                "motif_type_ids": np.asarray(mol.motif_type, dtype=np.int32),
                "entry": entry,
            }

    return latent_lib


# Segmented frame parsing


def _parse_properties_from_atoms(atoms: Atoms) -> Dict[str, np.ndarray]:
    props = {}
    for name in [
        "fg_type_id",
        "fg_inst_id",
        "role",
        "node_type_id",
        "linker_type_id",
        "fragment_inst_id",
    ]:
        if name not in atoms.arrays:
            raise KeyError(f"Missing required array '{name}' in segmented frame.")
        props[name] = np.asarray(atoms.arrays[name])
    props["motif_row_id"] = np.asarray(
        atoms.arrays.get("motif_row_id", np.full(len(atoms), -1, dtype=int)),
        dtype=int,
    )
    return props


def _is_fragment_com(
    species: str,
    fg_inst_id: int,
    node_type_id: int,
    linker_type_id: int,
) -> bool:
    return (
        species == "X"
        and fg_inst_id == 0
        and (node_type_id > 0 or linker_type_id > 0)
    )


def _is_fg_com(species: str, fragment_inst_id: int, fg_inst_id: int) -> bool:
    return species == "X" and fragment_inst_id == 0 and fg_inst_id != 0


def parse_segmented_frame(
    frame: Union[str, Path, Atoms],
    frame_index: int = 0,
) -> EncodedMOF:
    """
    Parse a segmented extxyz frame into node/linker/FG instances.

    Parameters
    ----------
    frame:
        Either an ASE Atoms object, a path to an extxyz file, or a raw extxyz string.
    frame_index:
        Frame index if reading from a multi-frame extxyz file.

    Returns
    -------
    EncodedMOF
        Parsed MOF structure with instances but without latents attached yet.
    """
    if isinstance(frame, Atoms):
        atoms = frame
    else:
        frame = str(frame)
        if "\n" in frame and "Properties=" in frame:
            atoms = read(StringIO(frame), format="extxyz", index=0)
        else:
            atoms = read(frame, format="extxyz", index=frame_index)

    props = _parse_properties_from_atoms(atoms)

    species = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    lattice = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)

    is_original_atom = species != "X"
    is_fragment_com = np.asarray(
        [
            _is_fragment_com(
                str(symbol),
                int(fg_id),
                int(node_id),
                int(linker_id),
            )
            for symbol, fg_id, node_id, linker_id in zip(
                species,
                props["fg_inst_id"],
                props["node_type_id"],
                props["linker_type_id"],
            )
        ],
        dtype=bool,
    )
    is_fg_com = np.array(
        [_is_fg_com(s, int(fid), int(gid)) for s, fid, gid in zip(species, props["fragment_inst_id"], props["fg_inst_id"])],
        dtype=bool,
    )

    original_indices = np.where(is_original_atom)[0]

    # Build fragment COM map from pseudo-atoms.
    fragment_com_map: Dict[int, np.ndarray] = {}
    for idx in np.where(is_fragment_com)[0]:
        fid = int(props["fragment_inst_id"][idx])
        fragment_com_map[fid] = pos[idx].copy()

    fg_com_map: Dict[int, np.ndarray] = {}
    for idx in np.where(is_fg_com)[0]:
        gid = int(props["fg_inst_id"][idx])
        fg_com_map[gid] = pos[idx].copy()

    # Recover node and linker instances from original atoms.
    node_groups: Dict[int, List[int]] = {}
    linker_groups: Dict[int, List[int]] = {}
    fg_groups: Dict[int, List[int]] = {}

    for idx in original_indices:
        fid = int(props["fragment_inst_id"][idx])
        nid = int(props["node_type_id"][idx])
        lid = int(props["linker_type_id"][idx])
        gid = int(props["fg_inst_id"][idx])

        if nid > 0:
            node_groups.setdefault(fid, []).append(int(idx))

        if lid > 0:
            linker_groups.setdefault(fid, []).append(int(idx))
        if gid > 0:
            fg_groups.setdefault(gid, []).append(int(idx))

    node_instances: List[NodeInstance] = []
    for fid, atom_ids in sorted(node_groups.items()):
        nid = int(props["node_type_id"][atom_ids[0]])
        com = fragment_com_map.get(fid, pos[atom_ids].mean(axis=0))
        node_instances.append(
            NodeInstance(
                fragment_inst_id=fid,
                node_type_id=nid,
                atom_indices=sorted(atom_ids),
                com=np.asarray(com, dtype=float),
            )
        )

    linker_instances: List[LinkerInstance] = []
    for fid, atom_ids in sorted(linker_groups.items()):
        lid = int(props["linker_type_id"][atom_ids[0]])
        com = fragment_com_map.get(fid, pos[atom_ids].mean(axis=0))
        linker_instances.append(
            LinkerInstance(
                fragment_inst_id=fid,
                linker_type_id=lid,
                atom_indices=sorted(atom_ids),
                com=np.asarray(com, dtype=float),
            )
        )

    fg_instances: List[FGInstance] = []
    for gid, atom_ids in sorted(fg_groups.items()):
        fg_type_id = int(props["fg_type_id"][atom_ids[0]])
        com = fg_com_map.get(gid, pos[atom_ids].mean(axis=0))

        parent_linker_fragment_inst_id: Optional[int] = None
        parent_candidates = [
            int(props["fragment_inst_id"][i])
            for i in atom_ids
            if int(props["linker_type_id"][i]) > 0
        ]
        if parent_candidates:
            # Most FG atoms should live on exactly one linker fragment.
            vals, counts = np.unique(parent_candidates, return_counts=True)
            parent_linker_fragment_inst_id = int(vals[np.argmax(counts)])

        motif_rows = sorted(
            {
                int(props["motif_row_id"][i])
                for i in atom_ids
                if int(props["motif_row_id"][i]) >= 0
            }
        )
        if len(motif_rows) > 1:
            raise LatentMappingError(
                f"FG instance {gid} contains multiple motif_row_id values: {motif_rows}"
            )

        fg_instances.append(
            FGInstance(
                fg_inst_id=gid,
                fg_type_id=fg_type_id,
                atom_indices=sorted(atom_ids),
                com=np.asarray(com, dtype=float),
                parent_linker_fragment_inst_id=parent_linker_fragment_inst_id,
                motif_row_id=motif_rows[0] if motif_rows else None,
            )
        )

    qmof_id = atoms.info.get("qmof_id", "unknown_qmof_id")
    meta = {k: v for k, v in atoms.info.items() if k != "qmof_id"}

    return EncodedMOF(
        qmof_id=str(qmof_id),
        lattice=lattice,
        pbc=pbc,
        node_instances=node_instances,
        linker_instances=linker_instances,
        fg_instances=fg_instances,
        meta=meta,
    )



# Latent attachment + motif matching


def attach_type_latents(
    parsed_mof: EncodedMOF,
    node_latent_library: Mapping[int, np.ndarray],
    linker_latent_library: Mapping[int, Mapping[str, Any]],
) -> EncodedMOF:
    """
    Attach type-level node/linker latents to a parsed MOF object.

    Node instances receive `latent`.
    Linker instances receive `z_linker` and motif tables (motif latents + motif metadata).
    """
    for node in parsed_mof.node_instances:
        if node.node_type_id not in node_latent_library:
            raise LatentMappingError(
                f"Missing node latent for node_type_id={node.node_type_id}"
            )
        node.latent = np.asarray(node_latent_library[node.node_type_id], dtype=float)

    for linker in parsed_mof.linker_instances:
        if linker.linker_type_id not in linker_latent_library:
            raise LatentMappingError(
                f"Missing linker latent for linker_type_id={linker.linker_type_id}"
            )

        info = linker_latent_library[linker.linker_type_id]
        linker.z_linker = np.asarray(info["z_linker"], dtype=float)
        linker.motifs = []

        motif_latents = np.asarray(info["motif_latents"], dtype=float)
        motif_instances = info["motif_instances"]

        for motif_id, motif_info in sorted(motif_instances.items()):
            linker.motifs.append(
                MotifAttachment(
                    motif_id=int(motif_id),
                    motif_type=str(motif_info["type"]),
                    latent=np.asarray(motif_latents[int(motif_id)], dtype=float),
                    atom_indices=list(motif_info.get("atoms", [])),
                )
            )

    return parsed_mof


def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def match_fg_to_motifs(
    parsed_mof: EncodedMOF,
    fg_type_map: Optional[Mapping[Union[int, str], Union[int, str]]] = None,
) -> EncodedMOF:
    """
    Match every segmented FG to its explicitly stored encoder motif row.

    ``motif_row_id`` is mandatory.  Labels are used only as a validation
    check; they are never used to guess a row.  Any missing, duplicated,
    out-of-range, or type-incompatible mapping is a hard error.
    """
    id_to_label: Dict[int, str] = {}
    if fg_type_map is not None:
        # Accept either {label: id} or {id: label}
        for k, v in fg_type_map.items():
            if isinstance(k, str) and isinstance(v, int):
                id_to_label[int(v)] = k
            elif isinstance(k, int) and isinstance(v, str):
                id_to_label[int(k)] = v
            elif isinstance(k, str) and isinstance(v, str):
                # ignore ambiguous all-string maps
                continue

    linker_by_fragment = {lk.fragment_inst_id: lk for lk in parsed_mof.linker_instances}

    for fg in parsed_mof.fg_instances:
        parent = fg.parent_linker_fragment_inst_id
        if parent is None or parent not in linker_by_fragment:
            raise LatentMappingError(
                f"FG {fg.fg_inst_id} has no valid parent linker"
            )

        linker = linker_by_fragment[parent]
        if not linker.motifs:
            raise LatentMappingError(
                f"Linker fragment {parent} has no motif latent rows"
            )

        if fg.motif_row_id is None:
            raise LatentMappingError(
                f"FG {fg.fg_inst_id} on linker type {linker.linker_type_id} "
                "is missing required motif_row_id"
            )

        fg_label = id_to_label.get(fg.fg_type_id, None)
        if fg_label is None:
            raise LatentMappingError(
                f"FG {fg.fg_inst_id} has fg_type_id={fg.fg_type_id}, which "
                "is absent from fg_type_map"
            )
        fg_label = normalize_group(fg_label)

        candidate_indices = [
            i for i, motif in enumerate(linker.motifs)
            if motif.fg_inst_id is None
        ]

        if not candidate_indices:
            raise LatentMappingError(
                f"No unmatched motif row remains for FG {fg.fg_inst_id} "
                f"on linker fragment {parent}"
            )

        direct = [
            i
            for i in candidate_indices
            if int(linker.motifs[i].motif_id) == int(fg.motif_row_id)
        ]
        if len(direct) != 1:
            raise LatentMappingError(
                f"FG {fg.fg_inst_id} requests motif_row_id={fg.motif_row_id}, "
                f"but linker type {linker.linker_type_id} has no unique, "
                "unused matching row"
            )

        motif = linker.motifs[direct[0]]
        motif_label = normalize_group(motif.motif_type)
        if motif_label != fg_label:
            raise LatentMappingError(
                f"FG {fg.fg_inst_id} type {fg_label!r} requests row "
                f"{fg.motif_row_id} of linker type {linker.linker_type_id}, "
                f"but that row has motif type {motif_label!r}"
            )

        motif.fg_inst_id = fg.fg_inst_id
        motif.position = fg.com.copy()

        fg.matched_motif_id = motif.motif_id
        fg.matched_motif_type = motif.motif_type
        fg.matched_motif_latent = motif.latent.copy()

    return parsed_mof

def _matched_motifs_for_example(linker):
    """Return matched motif attachments in deterministic FG-instance order."""
    return sorted(
        [
            motif
            for motif in (getattr(linker, "motifs", None) or [])
            if getattr(motif, "fg_inst_id", None) is not None
        ],
        key=lambda motif: (
            int(motif.fg_inst_id),
            int(getattr(motif, "motif_id", 0)),
        ),
    )


def encoded_mof_to_example(encoded_mof, target_key="U", target_value=None):
    motif_feats = []
    motif_pos = []

    linker_feats = []
    linker_pos = []

    node_feats = []
    node_pos = []

    # motifs: only actual matched MOF motif instances become tokens
    for linker in encoded_mof.linker_instances:
        for motif in _matched_motifs_for_example(linker):
            motif_feats.append(np.asarray(motif.latent, dtype=np.float32))

            if motif.position is not None:
                motif_pos.append(np.asarray(motif.position, dtype=np.float32))
            else:
                motif_pos.append(np.asarray(linker.com, dtype=np.float32))

    # linkers
    for linker in encoded_mof.linker_instances:
        linker_feats.append(np.asarray(linker.z_linker, dtype=np.float32))
        linker_pos.append(np.asarray(linker.com, dtype=np.float32))

    # nodes
    for node in encoded_mof.node_instances:
        node_feats.append(np.asarray(node.latent, dtype=np.float32))
        node_pos.append(np.asarray(node.com, dtype=np.float32))

    all_feats = motif_feats + linker_feats + node_feats
    if len(all_feats) == 0:
        raise ValueError(f"MOF {encoded_mof.qmof_id} has no tokens")

    # unify feature dims (pad)
    dims = [x.shape[0] for x in all_feats]
    max_dim = max(dims)

    def pad(x):
        if x.shape[0] == max_dim:
            return x
        out = np.zeros((max_dim,), dtype=np.float32)
        out[:x.shape[0]] = x
        return out

    motif_feats = [pad(x) for x in motif_feats]
    linker_feats = [pad(x) for x in linker_feats]
    node_feats = [pad(x) for x in node_feats]

    h_list = motif_feats + linker_feats + node_feats
    pos_list = motif_pos + linker_pos + node_pos
    type_list = (
        [0] * len(motif_feats) +
        [1] * len(linker_feats) +
        [2] * len(node_feats)
    )

    h = np.stack(h_list, axis=0)
    pos = np.stack(pos_list, axis=0)
    type_id = np.asarray(type_list, dtype=np.int32)
    if target_value is not None:
        y = target_value
    elif target_key == "U":
        y = float(encoded_mof.meta[target_key]) * 10000.0
    elif target_key == "bandgap":
        y = float(encoded_mof.meta[target_key]) * 1000.0
    else:
        y = float(encoded_mof.meta[target_key])
    

    return {
        "h": jnp.asarray(h),
        "pos": jnp.asarray(pos),
        "type": jnp.asarray(type_id),
        "y": jnp.asarray(y),
        "cell": jnp.asarray(encoded_mof.lattice, dtype=jnp.float32),
        "qmof_id": encoded_mof.qmof_id,
    }
