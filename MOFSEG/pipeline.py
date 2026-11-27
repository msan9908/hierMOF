import os
import json
import gzip
import pickle
import sqlite3
import tempfile
import zlib
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    as_completed,
    wait,
)

import numpy as np
import pandas as pd

from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from ase import Atoms
from ase.io import write

from MOFSEG.connectivity import (
    build_linker_bond_graph,
    extract_linker_components,
    merge_spatially_close_node_clusters,
    build_global_bond_graph,
)
from MOFSEG.classify_fragments import (
    merge_singletons_to_nodes,
    reclassify_linker_smiles_as_nodes_new,
)
from MOFSEG.node_utils import (
    build_node_env_smiles,
    extract_atomic_symbols_from_smiles,
    convert_node_dict_to_topologies,
)
from MOFSEG.com import fragment_com, compute_functional_group_coms
from MOFSEG.linker_utils import process_linker_map

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="CrystalNN: cannot locate an appropriate radius",
)

FORBIDDEN_IN_LINKERS = {
    "He", "Li", "Ne", "Ar", "Kr", "Xe", "Rn",
    "Na", "K", "Rb", "Cs", "Fr",
    "Al", "Ga", "In", "Tl", "Nh",
    "Si", "Ge", "Sn", "Pb", "Fl",
    "As", "Sb", "Bi", "Mc",
    "Se", "Te", "Po", "Lv",
    "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
    "Sc", "Y", "La", "Ac",
    "Ti", "Zr", "Hf", "Rf",
    "V", "Nb", "Ta", "Db",
    "Cr", "Mo", "W", "Sg",
    "Mn", "Tc", "Re", "Bh",
    "Ru", "Rh", "Ir", "Mt",
    "Pd", "Pt", "Ds",
    "Au", "Rg",
    "Cd", "Hg", "Cn",
    "Fm", "Md", "No", "Lr",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Th", "U", "Np", "Pu",
    "Ag",
    "Fe", "Co", "Ni", "Cu", "Zn", "Os",
}

DEFAULT_RECLASSIFY_SMILES = [
    "[H]O[H]", "[H]O", "[OH2:2]",
    "[H][O:2][H:1]", "[H][O:1]", "[O:1][H]",
    "O", "OH", "H2O", "OH-", "[OH-]",
#    "C(=[O:1])[O-:2]",
#    "C(#[S+:1])[N-2:2]",
#    "[C-]#[N:1]",
]

QMOF_PROPERTY_MAP = {
    "U": "outputs.pbe.energy_total",
    "bandgap": "outputs.pbe.bandgap",
    "cbm": "outputs.pbe.cbm",
    "vbm": "outputs.pbe.vbm",
    "Density": "info.density",
    "spacegroup": "info.spacegroup",
}


@dataclass
class MofRecord:
    record_id: str
    structure: Structure
    properties: dict[str, Any] = field(default_factory=dict)
    node_smiles: Optional[list[str]] = None
    linker_smiles: Optional[list[str]] = None


@dataclass
class SegmentationConfig:
    bond_buffer: float = 1.3
    max_node_size: int = 80
    split_large_nodes: bool = False
    forbidden_in_linkers: set[str] = field(default_factory=lambda: set(FORBIDDEN_IN_LINKERS))
    reclassify_smiles: list[str] = field(default_factory=lambda: list(DEFAULT_RECLASSIFY_SMILES))
    try_charges_for_metal_free_nodes: bool = True
    # Optional exact graph-identity -> processed-linker-record overrides.
    # Empty by default, so normal MOFSEG behavior is unchanged.
    linker_partition_overrides: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )


def _json_safe_adjacency(graph):
    return {
        int(i): [int(j) for j in neighs]
        for i, neighs in graph.items()
    }


def _connected_components_from_adj(indices, adj):
    visited = set()
    components = []

    for i in indices:
        i = int(i)

        if i in visited:
            continue

        stack = [i]
        comp = []

        while stack:
            u = stack.pop()

            if u in visited:
                continue

            visited.add(u)
            comp.append(u)

            for v in adj.get(u, []):
                v = int(v)

                if v not in visited:
                    stack.append(v)

        components.append(sorted(comp))

    return components


def _assign_local_ids(keys):
    key_to_id = {}

    for key in keys:
        if key not in key_to_id:
            key_to_id[key] = len(key_to_id) + 1

    return key_to_id


def _load_qmof_records(dataset_dir: str) -> list[MofRecord]:
    with open(os.path.join(dataset_dir, "qmof.json"), "r") as f:
        qmof_df = pd.json_normalize(json.load(f)).set_index("qmof_id")

    with gzip.open(os.path.join(dataset_dir, "qmof_structure_data.json.gz")) as f:
        raw_structs = json.load(f)

    structures = {
        e["qmof_id"]: Structure.from_dict(e["structure"])
        for e in raw_structs
    }

    common_ids = sorted(set(qmof_df.index) & set(structures.keys()))
    records = []

    for qmof_id in common_ids:
        row = qmof_df.loc[qmof_id]

        node_smiles = []
        val = row.get("info.mofid.smiles_nodes", None)

        if isinstance(val, list):
            node_smiles = [x for x in val if x is not None]

        properties = {}

        for out_key, qmof_key in QMOF_PROPERTY_MAP.items():
            properties[out_key] = row.get(qmof_key, 9_999_999)

        records.append(
            MofRecord(
                record_id=qmof_id,
                structure=structures[qmof_id],
                properties=properties,
                node_smiles=node_smiles,
            )
        )

    return records


def _record_to_task(record: MofRecord, config: SegmentationConfig) -> dict[str, Any]:
    return {
        "record": {
            "record_id": record.record_id,
            "structure": record.structure.as_dict(),
            "properties": record.properties,
            "node_smiles": record.node_smiles,
            "linker_smiles": record.linker_smiles,
        },
        "config": {
            "bond_buffer": config.bond_buffer,
            "max_node_size": config.max_node_size,
            "split_large_nodes": config.split_large_nodes,
            "forbidden_in_linkers": sorted(config.forbidden_in_linkers),
            "reclassify_smiles": list(config.reclassify_smiles),
            "try_charges_for_metal_free_nodes": config.try_charges_for_metal_free_nodes,
        },
    }


def _task_to_record_and_config(task: dict[str, Any]) -> tuple[MofRecord, SegmentationConfig]:
    record_data = task["record"]
    config_data = task["config"]

    record = MofRecord(
        record_id=record_data["record_id"],
        structure=Structure.from_dict(record_data["structure"]),
        properties=record_data.get("properties", {}),
        node_smiles=record_data.get("node_smiles"),
        linker_smiles=record_data.get("linker_smiles"),
    )

    config = SegmentationConfig(
        bond_buffer=float(config_data.get("bond_buffer", 1.3)),
        max_node_size=int(config_data.get("max_node_size", 80)),
        split_large_nodes=bool(config_data.get("split_large_nodes", False)),
        forbidden_in_linkers=set(config_data.get("forbidden_in_linkers", FORBIDDEN_IN_LINKERS)),
        reclassify_smiles=list(config_data.get("reclassify_smiles", DEFAULT_RECLASSIFY_SMILES)),
        try_charges_for_metal_free_nodes=bool(
            config_data.get("try_charges_for_metal_free_nodes", True)
        ),
    )

    return record, config


def _build_global_graph(structure: Structure, bond_buffer: float):
    return build_global_bond_graph(
        structure,
        bond_buffer=bond_buffer,
    )


def _build_linker_graph(structure, labels, config, global_bond_graph):
    try:
        result = build_linker_bond_graph(
            structure,
            labels,
            config.forbidden_in_linkers,
            bond_buffer=config.bond_buffer,
            global_bond_graph=global_bond_graph,
        )
    except TypeError:
        result = build_linker_bond_graph(
            structure,
            labels,
            config.forbidden_in_linkers,
            bond_buffer=config.bond_buffer,
        )

    if isinstance(result, tuple):
        return result

    return result, labels


def _reclassify_linkers(
    structure,
    linker_components,
    labels,
    config,
    global_bond_graph,
):
    local_linker_key_to_id = {}
    local_fg_label_to_id = {}

    kwargs = dict(
        bond_buffer=config.bond_buffer,
        global_fg_label_to_id=local_fg_label_to_id,
        next_global_fg_id=1,
        partition_overrides=config.linker_partition_overrides,
    )

    try:
        return reclassify_linker_smiles_as_nodes_new(
            structure,
            linker_components,
            labels,
            np.zeros(len(structure), dtype=int),
            local_linker_key_to_id,
            config.reclassify_smiles,
            global_bond_graph=global_bond_graph,
            **kwargs,
        )
    except TypeError:
        return reclassify_linker_smiles_as_nodes_new(
            structure,
            linker_components,
            labels,
            np.zeros(len(structure), dtype=int),
            local_linker_key_to_id,
            config.reclassify_smiles,
            **kwargs,
        )


def _merge_node_clusters(structure, initial_node_clusters, config, global_bond_graph):
    try:
        return merge_spatially_close_node_clusters(
            structure,
            initial_node_clusters,
            bond_buffer=config.bond_buffer,
            split_large_nodes=config.split_large_nodes,
            max_node_size=config.max_node_size,
            global_bond_graph=global_bond_graph,
        )
    except TypeError:
        return merge_spatially_close_node_clusters(
            structure,
            initial_node_clusters,
            bond_buffer=config.bond_buffer,
            split_large_nodes=config.split_large_nodes,
            max_node_size=config.max_node_size,
        )


def _build_node_key(structure, comp, config, global_bond_graph):
    try:
        return build_node_env_smiles(
            structure,
            comp,
            buffer=config.bond_buffer,
            global_bond_graph=global_bond_graph,
            try_charges_for_metal_free=config.try_charges_for_metal_free_nodes,
        )
    except TypeError:
        return build_node_env_smiles(
            structure,
            comp,
            buffer=config.bond_buffer,
        )

def split_fragment_by_adjacency(
    fragment_atoms,
    adjacency,
):
    fragment_atoms = sorted(set(int(i) for i in fragment_atoms))
    fragment_set = set(fragment_atoms)

    visited = set()
    components = []

    for start in fragment_atoms:
        if start in visited:
            continue

        stack = [start]
        comp = []

        while stack:
            u = stack.pop()

            if u in visited:
                continue

            visited.add(u)
            comp.append(u)

            for v in adjacency.get(u, []):
                v = int(v)

                if v in fragment_set and v not in visited:
                    stack.append(v)

        components.append(sorted(comp))

    return components
def segment_mof_record(
    record: MofRecord,
    config: SegmentationConfig,
    node_atom_indices: Optional[Iterable[int]] = None,
) -> dict[str, Any]:
    s = record.structure
    adaptor = AseAtomsAdaptor()

    global_bond_graph = _build_global_graph(s, config.bond_buffer)
    adjacency = _json_safe_adjacency(global_bond_graph)

    labels = ["linker"] * len(s)
    if node_atom_indices is None:
        node_smiles_list = record.node_smiles or []
        node_atom_whitelist = set()

        for smi in node_smiles_list:
            node_atom_whitelist.update(extract_atomic_symbols_from_smiles(smi))

        for i, site in enumerate(s.sites):
            if site.specie.symbol in node_atom_whitelist:
                labels[i] = "node"

        if not any(lab == "node" for lab in labels):
            for i, site in enumerate(s.sites):
                if site.specie.symbol in config.forbidden_in_linkers:
                    labels[i] = "node"
    else:
        node_indices = {int(i) for i in node_atom_indices}
        node_atom_whitelist = set()
        invalid_node_indices = sorted(
            i for i in node_indices if i < 0 or i >= len(s)
        )
        if invalid_node_indices:
            raise ValueError(
                f"{record.record_id}: explicit node indices are out of range: "
                f"{invalid_node_indices[:20]}"
            )
        for i in node_indices:
            labels[i] = "node"

    linker_graph, labels = _build_linker_graph(
        s,
        labels,
        config,
        global_bond_graph,
    )

    raw_linker_components = extract_linker_components(linker_graph)

    linker_components, labels = merge_singletons_to_nodes(
        s,
        labels,
        raw_linker_components,
        node_atom_whitelist,
    )

    (
        labels,
        linker_components,
        _unused_linker_type_id,
        local_linker_key_to_id,
        linker_smi_list,
        linker_fg_labels,
        fg_type_id,
        fg_inst_id,
        source_motif_id,
        linker_bond_instances,
        local_fg_label_to_id,
        _next_fg_id,
    ) = _reclassify_linkers(
        s,
        linker_components,
        labels,
        config,
        global_bond_graph,
    )

    fg_type_id = np.asarray(fg_type_id, dtype=int)
    fg_inst_id = np.asarray(fg_inst_id, dtype=int)
    source_motif_id = np.asarray(source_motif_id, dtype=int)

    if len(fg_type_id) != len(s):
        raise RuntimeError(
            f"{record.record_id}: fg_type_id has wrong length: "
            f"{len(fg_type_id)} vs {len(s)}"
        )

    if len(fg_inst_id) != len(s):
        raise RuntimeError(
            f"{record.record_id}: fg_inst_id has wrong length: "
            f"{len(fg_inst_id)} vs {len(s)}"
        )
    if len(source_motif_id) != len(s):
        raise RuntimeError(
            f"{record.record_id}: source_motif_id has wrong length: "
            f"{len(source_motif_id)} vs {len(s)}"
        )

    assigned_linker_atoms = set()

    for comp in linker_components:
        assigned_linker_atoms.update(int(i) for i in comp)

    missing_linker_atoms = [
        i for i, lab in enumerate(labels)
        if lab == "linker" and i not in assigned_linker_atoms
    ]

    if missing_linker_atoms:
        raise RuntimeError(
            f"{record.record_id}: {len(missing_linker_atoms)} linker atoms are not assigned "
            f"to any linker component. First atoms: {missing_linker_atoms[:20]}"
        )

    node_indices = [
        int(i) for i, lab in enumerate(labels)
        if lab == "node"
    ]
    node_set = set(node_indices)

    node_adj = {
        i: [
            int(j) for j in global_bond_graph.get(i, [])
            if int(j) in node_set
        ]
        for i in node_indices
    }

    initial_node_clusters = _connected_components_from_adj(
        node_indices,
        node_adj,
    )

    merged_node_clusters = _merge_node_clusters(
        s,
        initial_node_clusters,
        config,
        global_bond_graph,
    )

    validated_node_clusters = []

    for cluster_idx, comp in enumerate(merged_node_clusters):
        comp = sorted(set(int(i) for i in comp))
        comp_set = set(comp)

        components = []
        remaining = set(comp)

        while remaining:
            start = min(remaining)
            connected = set()
            stack = [start]

            while stack:
                atom_i = int(stack.pop())

                if atom_i in connected:
                    continue

                connected.add(atom_i)

                for atom_j in global_bond_graph.get(atom_i, []):
                    atom_j = int(atom_j)

                    if (
                        atom_j in comp_set
                        and atom_j not in connected
                    ):
                        stack.append(atom_j)

            components.append(sorted(connected))
            remaining -= connected

        if len(components) > 1:
            print(
                f"{record.record_id}: merged_node_clusters[{cluster_idx}] "
                f"contains {len(components)} disconnected components: "
                f"{components}"
            )

        validated_node_clusters.extend(components)

    merged_node_clusters = validated_node_clusters

    node_keys = []

    for comp in merged_node_clusters:
        node_keys.append(
            _build_node_key(
                s,
                comp,
                config,
                global_bond_graph,
            )
        )

    local_node_key_to_id = _assign_local_ids(node_keys)
    node_type_id = np.zeros(len(s), dtype=int)

    for comp, node_key in zip(merged_node_clusters, node_keys):
        nid = local_node_key_to_id[node_key]

        for i in comp:
            node_type_id[int(i)] = nid

    linker_type_id = np.zeros(len(s), dtype=int)

    for comp, smi in zip(linker_components, linker_smi_list):
        lid = local_linker_key_to_id[smi]

        for i in comp:
            linker_type_id[int(i)] = lid

    fragment_inst_id = np.zeros(len(s), dtype=int)
    inst = 1

    for comp in merged_node_clusters:
        for i in comp:
            fragment_inst_id[int(i)] = inst
        inst += 1

    for comp in linker_components:
        for i in comp:
            fragment_inst_id[int(i)] = inst
        inst += 1

    bad_linker_atoms = [
        i for i, lab in enumerate(labels)
        if lab == "linker" and linker_type_id[i] == 0
    ]

    if bad_linker_atoms:
        raise RuntimeError(
            f"{record.record_id}: {len(bad_linker_atoms)} linker atoms have linker_type_id=0. "
            f"First atoms: {bad_linker_atoms[:20]}"
        )

    bad_node_atoms = [
        i for i, lab in enumerate(labels)
        if lab == "node" and node_type_id[i] == 0
    ]

    if bad_node_atoms:
        raise RuntimeError(
            f"{record.record_id}: {len(bad_node_atoms)} node atoms have node_type_id=0. "
            f"First atoms: {bad_node_atoms[:20]}"
        )

    bad_fragment_atoms = [
        i for i, lab in enumerate(labels)
        if lab in {"linker", "node"} and fragment_inst_id[i] == 0
    ]

    if bad_fragment_atoms:
        raise RuntimeError(
            f"{record.record_id}: {len(bad_fragment_atoms)} atoms have fragment_inst_id=0. "
            f"First atoms: {bad_fragment_atoms[:20]}"
        )

    ase_src = adaptor.get_atoms(s)
    atoms = Atoms(
        symbols=ase_src.get_chemical_symbols(),
        positions=ase_src.get_positions(),
        cell=ase_src.get_cell(),
        pbc=ase_src.get_pbc(),
    )

    fg_coms, fg_atoms = compute_functional_group_coms(
        atoms=atoms,
        fg_inst_id=fg_inst_id,
        adjacency=global_bond_graph,
    )

    fg_inst_ids_sorted = sorted(fg_coms.keys())
    fg_com_positions = [fg_coms[i] for i in fg_inst_ids_sorted]
    fg_com_type_ids = [
        int(fg_type_id[int(fg_atoms[i][0])])
        for i in fg_inst_ids_sorted
    ]
    fg_com_source_motif_ids = [
        int(source_motif_id[int(fg_atoms[i][0])])
        for i in fg_inst_ids_sorted
    ]
    fg_com_inst_ids = fg_inst_ids_sorted
    n_fg_com = len(fg_com_positions)

    role = np.array(
        [1 if lab == "node" else 0 for lab in labels],
        dtype=int,
    )

    com_positions = []
    com_roles = []
    com_node_tids = []
    com_linker_tids = []
    com_fg_tids = []
    com_fids = []

    fragment_inst_id_fixed = np.asarray(
        fragment_inst_id,
        dtype=int,
    ).copy()

    next_fragment_inst_id = (
        int(fragment_inst_id_fixed.max()) + 1
        if len(fragment_inst_id_fixed)
        else 1
    )

    original_fids = sorted(
        int(fid)
        for fid in set(fragment_inst_id_fixed.tolist())
        if int(fid) != 0
    )

    for fid in original_fids:
        idxs = np.where(fragment_inst_id_fixed == fid)[0]

        if len(idxs) == 0:
            continue

        fragment_atoms = [int(i) for i in idxs.tolist()]

        fragment_components = split_fragment_by_adjacency(
            fragment_atoms,
            global_bond_graph,
        )

        if not fragment_components:
            continue

        for component_index, component_atoms in enumerate(fragment_components):
            component_atoms = sorted(set(int(i) for i in component_atoms))

            if not component_atoms:
                continue

            if component_index == 0:
                component_fid = fid
            else:
                component_fid = next_fragment_inst_id
                next_fragment_inst_id += 1

                for atom_idx in component_atoms:
                    fragment_inst_id_fixed[int(atom_idx)] = component_fid

            component_role_values = {
                int(role[int(i)])
                for i in component_atoms
            }

            if len(component_role_values) != 1:
                raise RuntimeError(
                    "A split fragment component contains mixed roles: "
                    f"fid={fid}, component_fid={component_fid}, "
                    f"roles={sorted(component_role_values)}, "
                    f"atoms={component_atoms}"
                )

            component_node_type_values = {
                int(node_type_id[int(i)])
                for i in component_atoms
            }

            component_linker_type_values = {
                int(linker_type_id[int(i)])
                for i in component_atoms
            }

            component_fg_type_values = {
                int(fg_type_id[int(i)])
                for i in component_atoms
            }

            if len(component_node_type_values) != 1:
                raise RuntimeError(
                    "A split fragment component contains mixed node type IDs: "
                    f"fid={fid}, component_fid={component_fid}, "
                    f"node_type_ids={sorted(component_node_type_values)}, "
                    f"atoms={component_atoms}"
                )

            if len(component_linker_type_values) != 1:
                raise RuntimeError(
                    "A split fragment component contains mixed linker type IDs: "
                    f"fid={fid}, component_fid={component_fid}, "
                    f"linker_type_ids={sorted(component_linker_type_values)}, "
                    f"atoms={component_atoms}"
                )

            # For a node/linker fragment COM, fg_type_id should be zero unless
            # the whole fragment is also a single FG-typed atom group. Keep it
            # zero for fragment-level COM atoms to avoid confusing them with FG COMs.
            _ = component_fg_type_values

            com = fragment_com(
                atoms,
                component_atoms,
                adjacency=global_bond_graph,
            )

            first_atom = int(component_atoms[0])

            com_positions.append(com)
            com_roles.append(int(role[first_atom]))
            com_node_tids.append(int(node_type_id[first_atom]))
            com_linker_tids.append(int(linker_type_id[first_atom]))
            com_fg_tids.append(0)
            com_fids.append(int(component_fid))

    n_com = len(com_positions)

    combined_symbols = (
        atoms.get_chemical_symbols()
        + ["X"] * n_com
        + ["X"] * n_fg_com
    )

    atom_pos = np.asarray(
        atoms.get_positions(),
        dtype=float,
    ).reshape(-1, 3)

    frag_com_pos = (
        np.asarray(com_positions, dtype=float).reshape(-1, 3)
        if len(com_positions)
        else np.empty((0, 3), dtype=float)
    )

    fg_com_pos = (
        np.asarray(fg_com_positions, dtype=float).reshape(-1, 3)
        if len(fg_com_positions)
        else np.empty((0, 3), dtype=float)
    )

    combined_positions = np.vstack(
        (
            atom_pos,
            frag_com_pos,
            fg_com_pos,
        )
    )

    combined_atoms = Atoms(
        symbols=combined_symbols,
        positions=combined_positions,
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )

    combined_fragment_inst_id = np.concatenate(
        (
            fragment_inst_id_fixed,
            np.array(com_fids, dtype=int),
            np.zeros(n_fg_com, dtype=int),
        )
    )

    combined_fg_inst_id = np.concatenate(
        (
            fg_inst_id,
            np.zeros(n_com, dtype=int),
            np.array(fg_com_inst_ids, dtype=int),
        )
    )

    combined_role = np.concatenate(
        (
            role,
            np.array(com_roles, dtype=int),
            np.zeros(n_fg_com, dtype=int),
        )
    )

    combined_node_type_id = np.concatenate(
        (
            node_type_id,
            np.array(com_node_tids, dtype=int),
            np.zeros(n_fg_com, dtype=int),
        )
    )

    combined_linker_type_id = np.concatenate(
        (
            linker_type_id,
            np.array(com_linker_tids, dtype=int),
            np.zeros(n_fg_com, dtype=int),
        )
    )

    combined_fg_type_id = np.concatenate(
        (
            fg_type_id,
            np.array(com_fg_tids, dtype=int),
            np.array(fg_com_type_ids, dtype=int),
        )
    )

    combined_source_motif_id = np.concatenate(
        (
            source_motif_id,
            np.full(n_com, -1, dtype=int),
            np.array(fg_com_source_motif_ids, dtype=int),
        )
    )

    combined_atoms.new_array(
        "fragment_inst_id",
        combined_fragment_inst_id,
    )

    combined_atoms.new_array(
        "fg_inst_id",
        combined_fg_inst_id,
    )

    combined_atoms.new_array(
        "role",
        combined_role,
    )

    combined_atoms.new_array(
        "node_type_id",
        combined_node_type_id,
    )

    combined_atoms.new_array(
        "linker_type_id",
        combined_linker_type_id,
    )

    combined_atoms.new_array(
        "fg_type_id",
        combined_fg_type_id,
    )

    combined_atoms.new_array(
        "source_motif_id",
        combined_source_motif_id,
    )

    required_arrays = [
        "fragment_inst_id",
        "fg_inst_id",
        "role",
        "node_type_id",
        "linker_type_id",
        "fg_type_id",
        "source_motif_id",
    ]

    for array_name in required_arrays:
        if array_name not in combined_atoms.arrays:
            raise RuntimeError(
                f"{record.record_id}: combined_atoms is missing required "
                f"array {array_name!r}. Available arrays: "
                f"{sorted(combined_atoms.arrays)}"
            )

        if len(combined_atoms.arrays[array_name]) != len(combined_atoms):
            raise RuntimeError(
                f"{record.record_id}: array {array_name!r} has wrong length: "
                f"{len(combined_atoms.arrays[array_name])} vs "
                f"{len(combined_atoms)} atoms"
            )

    combined_atoms.info["qmof_id"] = record.record_id
    combined_atoms.info["record_id"] = record.record_id

    for key, value in record.properties.items():
        combined_atoms.info[key] = value

    combined_atoms.info["adjacency"] = adjacency
    combined_atoms.info["unsaturated_bond_instances_json"] = json.dumps(
        linker_bond_instances,
        separators=(",", ":"),
        sort_keys=True,
    )

    local_node_id_to_key = {
        int(v): k
        for k, v in local_node_key_to_id.items()
    }

    local_linker_id_to_key = {
        int(v): k
        for k, v in local_linker_key_to_id.items()
    }

    local_fg_id_to_label = {
        int(v): k
        for k, v in local_fg_label_to_id.items()
    }

    fg_instances = {}

    for inst_id in fg_inst_ids_sorted:
        atom_group = fg_atoms.get(inst_id)

        if not atom_group:
            continue

        local_tid = int(fg_type_id[int(atom_group[0])])

        if local_tid == 0:
            continue

        fg_instances[int(inst_id)] = {
            "local_type_id": local_tid,
            "type_label": local_fg_id_to_label.get(
                local_tid,
                "unknown_fragment",
            ),
            "atom_indices": [int(i) for i in atom_group],
            "com": np.asarray(
                fg_coms[inst_id],
                dtype=float,
            ).tolist(),
        }

    return {
        "record_id": record.record_id,
        "atoms": combined_atoms,
        "local_node_id_to_key": local_node_id_to_key,
        "local_linker_id_to_key": local_linker_id_to_key,
        "local_fg_id_to_label": local_fg_id_to_label,
        "fg_database_entry": {
            "atom_fg_type_id": fg_type_id.tolist(),
            "atom_fg_inst_id": fg_inst_id.tolist(),
            "atom_source_motif_id": source_motif_id.tolist(),
            "fg_instances": fg_instances,
            "unsaturated_bond_instances": linker_bond_instances,
        },
    }


def process_one_mof_worker(task):
    record, config = _task_to_record_and_config(task)
    return segment_mof_record(record, config)


def build_global_id_maps(results):
    """
    Build deterministic dataset-wide type maps in the parent process.

    Workers return only local integer IDs and their corresponding chemical
    keys/labels. Global IDs are assigned only after all successful worker
    results have been collected, so worker scheduling cannot affect IDs.
    """
    node_keys = set()
    linker_keys = set()
    fg_labels = set()

    for result in results:
        node_keys.update(
            str(key)
            for key in result["local_node_id_to_key"].values()
        )
        linker_keys.update(
            str(key)
            for key in result["local_linker_id_to_key"].values()
        )
        fg_labels.update(
            str(label)
            for label in result["local_fg_id_to_label"].values()
        )

    global_node_key_to_id = {
        key: global_id
        for global_id, key in enumerate(sorted(node_keys), start=1)
    }
    global_linker_key_to_id = {
        key: global_id
        for global_id, key in enumerate(sorted(linker_keys), start=1)
    }
    global_fg_label_to_id = {
        label: global_id
        for global_id, label in enumerate(sorted(fg_labels), start=1)
    }

    return (
        global_node_key_to_id,
        global_linker_key_to_id,
        global_fg_label_to_id,
    )


def remap_local_ids_to_global(
    result,
    global_node_key_to_id,
    global_linker_key_to_id,
    global_fg_label_to_id,
):
    """
    Remap one worker result using immutable parent-generated global maps.

    This function never creates new global IDs. A missing key therefore
    indicates an inconsistent worker result rather than a synchronization
    event that should be handled locally.
    """
    atoms = result["atoms"]

    local_node_id_to_key = {
        int(local_id): str(key)
        for local_id, key in result["local_node_id_to_key"].items()
    }
    local_linker_id_to_key = {
        int(local_id): str(key)
        for local_id, key in result["local_linker_id_to_key"].items()
    }
    local_fg_id_to_label = {
        int(local_id): str(label)
        for local_id, label in result["local_fg_id_to_label"].items()
    }

    original_node_arr = np.asarray(
        atoms.arrays["node_type_id"], dtype=int
    ).copy()
    original_linker_arr = np.asarray(
        atoms.arrays["linker_type_id"], dtype=int
    ).copy()
    original_fg_arr = np.asarray(
        atoms.arrays["fg_type_id"], dtype=int
    ).copy()

    node_arr = original_node_arr.copy()
    linker_arr = original_linker_arr.copy()
    fg_arr = original_fg_arr.copy()

    for local_id, key in local_node_id_to_key.items():
        if key not in global_node_key_to_id:
            raise KeyError(
                f"Node key from worker is absent from global map: {key}"
            )
        node_arr[original_node_arr == local_id] = int(
            global_node_key_to_id[key]
        )

    for local_id, key in local_linker_id_to_key.items():
        if key not in global_linker_key_to_id:
            raise KeyError(
                f"Linker key from worker is absent from global map: {key}"
            )
        linker_arr[original_linker_arr == local_id] = int(
            global_linker_key_to_id[key]
        )

    for local_id, label in local_fg_id_to_label.items():
        if label not in global_fg_label_to_id:
            raise KeyError(
                f"Functional-group label from worker is absent from global map: {label}"
            )
        fg_arr[original_fg_arr == local_id] = int(
            global_fg_label_to_id[label]
        )

    unmapped_node_ids = sorted(
        set(int(x) for x in np.unique(original_node_arr) if int(x) != 0)
        - set(local_node_id_to_key)
    )
    unmapped_linker_ids = sorted(
        set(int(x) for x in np.unique(original_linker_arr) if int(x) != 0)
        - set(local_linker_id_to_key)
    )
    unmapped_fg_ids = sorted(
        set(int(x) for x in np.unique(original_fg_arr) if int(x) != 0)
        - set(local_fg_id_to_label)
    )

    if unmapped_node_ids or unmapped_linker_ids or unmapped_fg_ids:
        raise RuntimeError(
            "Worker arrays contain local IDs missing from their local maps. "
            f"node={unmapped_node_ids}, linker={unmapped_linker_ids}, "
            f"functional_group={unmapped_fg_ids}"
        )

    atoms.arrays["node_type_id"] = node_arr
    atoms.arrays["linker_type_id"] = linker_arr
    atoms.arrays["fg_type_id"] = fg_arr

    source_fg_entry = result["fg_database_entry"]
    fg_entry = {
        "atom_fg_type_id": list(source_fg_entry["atom_fg_type_id"]),
        "atom_fg_inst_id": list(source_fg_entry["atom_fg_inst_id"]),
        "atom_source_motif_id": list(
            source_fg_entry.get("atom_source_motif_id", [])
        ),
        "fg_instances": {
            str(inst_id): dict(instance)
            for inst_id, instance in source_fg_entry["fg_instances"].items()
        },
        "unsaturated_bond_instances": [
            dict(instance)
            for instance in source_fg_entry.get(
                "unsaturated_bond_instances", []
            )
        ],
    }

    atom_fg_type_id = np.asarray(
        fg_entry["atom_fg_type_id"], dtype=int
    )
    remapped_atom_fg_type_id = atom_fg_type_id.copy()

    for local_id, label in local_fg_id_to_label.items():
        remapped_atom_fg_type_id[atom_fg_type_id == local_id] = int(
            global_fg_label_to_id[label]
        )

    fg_entry["atom_fg_type_id"] = remapped_atom_fg_type_id.tolist()

    for instance in fg_entry["fg_instances"].values():
        local_type_id = int(instance.pop("local_type_id"))
        label = local_fg_id_to_label.get(
            local_type_id,
            str(instance.get("type_label", "unknown_fragment")),
        )

        if label not in global_fg_label_to_id:
            raise KeyError(
                "Functional-group instance label is absent from global map: "
                f"{label}"
            )

        instance["type_id"] = int(global_fg_label_to_id[label])
        instance["type_label"] = label

    return atoms, fg_entry

def preprocess_records(
    records: list[MofRecord],
    config: Optional[SegmentationConfig] = None,
    max_records: Optional[int] = None,
    out_extxyz: Optional[str] = None,
    out_linker_map: Optional[str] = None,
    out_node_map: Optional[str] = None,
    save_dir: Optional[str] = None,
    mof_timeout_s: int = 120,
    n_workers: int = 4,
    batch_write_size: int = 100,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    return_frames: bool = False,
):
    if config is None:
        config = SegmentationConfig()

    if save_dir is None:
        save_dir = "."

    os.makedirs(save_dir, exist_ok=True)

    if end_idx is None:
        end_idx = len(records)

    records = records[start_idx:end_idx]

    if max_records is not None:
        records = records[:max_records]

    if out_extxyz and os.path.exists(out_extxyz):
        os.remove(out_extxyz)

    tasks = [
        _record_to_task(record, config)
        for record in records
    ]

    fg_database = {}

    frames = []
    frame_buffer = []
    processed_count = 0
    failed_count = 0

    # Workers return only local IDs plus key dictionaries. Results are stored
    # by input position so output order is independent of completion order.
    successful_results = {}

    if n_workers <= 1:
        for task_index, task in enumerate(tasks):
            record_id = task["record"]["record_id"]

            try:
                successful_results[task_index] = process_one_mof_worker(task)
            except Exception as e:
                print(
                    f"Skipping MOF {record_id} due to error: "
                    f"{type(e).__name__}: {e}"
                )
                failed_count += 1
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_task = {
                executor.submit(process_one_mof_worker, task): (
                    task_index,
                    task["record"]["record_id"],
                )
                for task_index, task in enumerate(tasks)
            }

            for future in as_completed(future_to_task):
                task_index, record_id = future_to_task[future]

                try:
                    successful_results[task_index] = future.result(
                        timeout=mof_timeout_s + 30
                    )
                except Exception as e:
                    print(
                        f"Skipping MOF {record_id} due to error: "
                        f"{type(e).__name__}: {e}"
                    )
                    failed_count += 1

    ordered_results = [
        successful_results[task_index]
        for task_index in sorted(successful_results)
    ]

    (
        global_node_smi_to_id,
        global_linker_smi_to_id,
        global_fg_label_to_id,
    ) = build_global_id_maps(ordered_results)

    print(
        "Global type maps constructed in parent process: "
        f"{len(global_node_smi_to_id)} node types, "
        f"{len(global_linker_smi_to_id)} linker types, "
        f"{len(global_fg_label_to_id)} functional-group types"
    )

    for result in ordered_results:
        record_id = result["record_id"]

        try:
            combined_atoms, fg_entry = remap_local_ids_to_global(
                result=result,
                global_node_key_to_id=global_node_smi_to_id,
                global_linker_key_to_id=global_linker_smi_to_id,
                global_fg_label_to_id=global_fg_label_to_id,
            )

            fg_database[record_id] = fg_entry

            if return_frames:
                frames.append(combined_atoms)

            if out_extxyz:
                frame_buffer.append(combined_atoms)

                if len(frame_buffer) >= batch_write_size:
                    write(out_extxyz, frame_buffer, append=True)
                    frame_buffer.clear()

            processed_count += 1

            if processed_count % 100 == 0:
                print(
                    f"Checkpoint: {processed_count} succeeded, "
                    f"{failed_count} failed"
                )

        except Exception as e:
            print(
                f"Skipping MOF {record_id} during remapping/writing due to error: "
                f"{type(e).__name__}: {e}"
            )
            failed_count += 1

    if out_extxyz and frame_buffer:
        write(out_extxyz, frame_buffer, append=True)
        frame_buffer.clear()

    print(
        f"Finished all MOFs. Total attempted: {len(records)}, "
        f"succeeded: {processed_count}, failed: {failed_count}"
    )

    node_map_path = os.path.join(save_dir, "node_map.json")
    linker_map_path = os.path.join(save_dir, "linker_map.json")
    fg_database_path = os.path.join(save_dir, "functional_groups_per_mof.json")
    fg_type_map_path = os.path.join(save_dir, "fg_type_map.json")

    with open(node_map_path, "w") as f:
        json.dump(global_node_smi_to_id, f, indent=2)

    with open(linker_map_path, "w") as f:
        json.dump(global_linker_smi_to_id, f, indent=2)

    with open(fg_database_path, "w") as f:
        json.dump(fg_database, f, indent=2)

    with open(fg_type_map_path, "w") as f:
        json.dump(global_fg_label_to_id, f, indent=2)

    processed_linkers = process_linker_map(
        linker_map_path,
        output_json=out_linker_map,
    )
    processed_nodes = convert_node_dict_to_topologies(
        node_map_path,
        output_json_path=out_node_map,
    )

    return frames, processed_linkers, processed_nodes


def preprocess_records_streaming(
    records: Iterable[MofRecord],
    config: Optional[SegmentationConfig] = None,
    max_records: Optional[int] = None,
    out_extxyz: Optional[str] = None,
    out_linker_map: Optional[str] = None,
    out_node_map: Optional[str] = None,
    save_dir: Optional[str] = None,
    mof_timeout_s: int = 120,
    n_workers: int = 4,
    batch_write_size: int = 100,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    return_frames: bool = False,
    max_in_flight: Optional[int] = None,
    spool_dir: Optional[str] = None,
):
    """Preprocess a large record stream with bounded memory use.

    Segmentation is performed in a bounded first pass. Worker results are
    stored in a temporary SQLite spool while only the unique node/linker/FG
    keys remain in memory. A second pass assigns the same deterministic,
    sorted global IDs as :func:`preprocess_records` and writes the final
    dataset in input order.

    This avoids retaining every ``Structure``, ``Future``, and segmented ASE
    frame in memory, which is essential for 100K-record datasets.
    """
    if config is None:
        config = SegmentationConfig()
    if save_dir is None:
        save_dir = "."
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")
    if batch_write_size < 1:
        raise ValueError("batch_write_size must be at least 1")

    os.makedirs(save_dir, exist_ok=True)
    if spool_dir is None:
        spool_dir = save_dir
    os.makedirs(spool_dir, exist_ok=True)

    if max_in_flight is None:
        max_in_flight = max(1, n_workers * 3)
    if max_in_flight < n_workers:
        raise ValueError("max_in_flight must be at least n_workers")

    if out_extxyz and os.path.exists(out_extxyz):
        os.remove(out_extxyz)

    def selected_records():
        selected_count = 0
        for source_index, record in enumerate(records):
            if source_index < start_idx:
                continue
            if end_idx is not None and source_index >= end_idx:
                break
            if max_records is not None and selected_count >= max_records:
                break
            yield selected_count, record
            selected_count += 1

    node_keys: set[str] = set()
    linker_keys: set[str] = set()
    fg_labels: set[str] = set()
    attempted_count = 0
    segmented_count = 0
    failed_count = 0

    def remember_keys(result):
        node_keys.update(
            str(key) for key in result["local_node_id_to_key"].values()
        )
        linker_keys.update(
            str(key) for key in result["local_linker_id_to_key"].values()
        )
        fg_labels.update(
            str(label) for label in result["local_fg_id_to_label"].values()
        )

    with tempfile.TemporaryDirectory(
        prefix="mofseg_spool_",
        dir=spool_dir,
    ) as temporary_directory:
        database_path = os.path.join(temporary_directory, "results.sqlite3")
        connection = sqlite3.connect(database_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            "CREATE TABLE results ("
            "task_index INTEGER PRIMARY KEY, payload BLOB NOT NULL)"
        )

        pending_writes = 0

        def store_result(task_index, result):
            nonlocal pending_writes, segmented_count
            payload = zlib.compress(
                pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL),
                level=1,
            )
            connection.execute(
                "INSERT INTO results(task_index, payload) VALUES (?, ?)",
                (int(task_index), sqlite3.Binary(payload)),
            )
            remember_keys(result)
            segmented_count += 1
            pending_writes += 1
            if pending_writes >= 64:
                connection.commit()
                pending_writes = 0

        record_iterator = iter(selected_records())
        next_progress_report = 100

        if n_workers <= 1:
            for task_index, record in record_iterator:
                attempted_count += 1
                try:
                    result = process_one_mof_worker(
                        _record_to_task(record, config)
                    )
                    store_result(task_index, result)
                except Exception as exc:
                    print(
                        f"Skipping MOF {record.record_id} due to error: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    failed_count += 1

                completed_count = segmented_count + failed_count
                if completed_count >= next_progress_report:
                    print(
                        "Segmentation checkpoint: "
                        f"{segmented_count} succeeded, {failed_count} failed"
                    )
                    next_progress_report = (
                        completed_count // 100 + 1
                    ) * 100
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                pending = {}

                def submit_next():
                    nonlocal attempted_count
                    try:
                        task_index, record = next(record_iterator)
                    except StopIteration:
                        return False
                    future = executor.submit(
                        process_one_mof_worker,
                        _record_to_task(record, config),
                    )
                    pending[future] = (task_index, record.record_id)
                    attempted_count += 1
                    return True

                while len(pending) < max_in_flight and submit_next():
                    pass

                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        task_index, record_id = pending.pop(future)
                        try:
                            store_result(task_index, future.result())
                        except Exception as exc:
                            print(
                                f"Skipping MOF {record_id} due to error: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            failed_count += 1

                    while len(pending) < max_in_flight and submit_next():
                        pass

                    completed = segmented_count + failed_count
                    if completed >= next_progress_report:
                        print(
                            "Segmentation checkpoint: "
                            f"{segmented_count} succeeded, "
                            f"{failed_count} failed"
                        )
                        next_progress_report = (
                            completed // 100 + 1
                        ) * 100

        connection.commit()

        global_node_key_to_id = {
            key: global_id
            for global_id, key in enumerate(sorted(node_keys), start=1)
        }
        global_linker_key_to_id = {
            key: global_id
            for global_id, key in enumerate(sorted(linker_keys), start=1)
        }
        global_fg_label_to_id = {
            label: global_id
            for global_id, label in enumerate(sorted(fg_labels), start=1)
        }

        print(
            "Global type maps constructed from disk spool: "
            f"{len(global_node_key_to_id)} node types, "
            f"{len(global_linker_key_to_id)} linker types, "
            f"{len(global_fg_label_to_id)} functional-group types"
        )

        frames = []
        frame_buffer = []
        written_count = 0
        remap_failed_count = 0
        fg_database_path = os.path.join(
            save_dir,
            "functional_groups_per_mof.json",
        )
        fg_database_partial_path = fg_database_path + ".partial"

        first_fg_entry = True
        with open(fg_database_partial_path, "w") as fg_handle:
            fg_handle.write("{")

            cursor = connection.execute(
                "SELECT task_index, payload FROM results ORDER BY task_index"
            )
            for _, payload in cursor:
                result = pickle.loads(zlib.decompress(payload))
                record_id = result["record_id"]
                try:
                    combined_atoms, fg_entry = remap_local_ids_to_global(
                        result=result,
                        global_node_key_to_id=global_node_key_to_id,
                        global_linker_key_to_id=global_linker_key_to_id,
                        global_fg_label_to_id=global_fg_label_to_id,
                    )

                    if return_frames:
                        frames.append(combined_atoms)
                    if out_extxyz:
                        frame_buffer.append(combined_atoms)
                        if len(frame_buffer) >= batch_write_size:
                            write(out_extxyz, frame_buffer, append=True)
                            frame_buffer.clear()

                    if not first_fg_entry:
                        fg_handle.write(",")
                    json.dump(str(record_id), fg_handle)
                    fg_handle.write(":")
                    json.dump(fg_entry, fg_handle, separators=(",", ":"))
                    first_fg_entry = False
                    written_count += 1
                except Exception as exc:
                    print(
                        f"Skipping MOF {record_id} during remapping/writing "
                        f"due to error: {type(exc).__name__}: {exc}"
                    )
                    remap_failed_count += 1

            if out_extxyz and frame_buffer:
                write(out_extxyz, frame_buffer, append=True)
                frame_buffer.clear()
            fg_handle.write("}\n")

        os.replace(fg_database_partial_path, fg_database_path)
        connection.close()

    final_failed_count = failed_count + remap_failed_count
    print(
        f"Finished all MOFs. Total attempted: {attempted_count}, "
        f"succeeded: {written_count}, failed: {final_failed_count}"
    )

    node_map_path = os.path.join(save_dir, "node_map.json")
    linker_map_path = os.path.join(save_dir, "linker_map.json")
    fg_type_map_path = os.path.join(save_dir, "fg_type_map.json")

    with open(node_map_path, "w") as handle:
        json.dump(global_node_key_to_id, handle, indent=2)
    with open(linker_map_path, "w") as handle:
        json.dump(global_linker_key_to_id, handle, indent=2)
    with open(fg_type_map_path, "w") as handle:
        json.dump(global_fg_label_to_id, handle, indent=2)

    processed_linkers = process_linker_map(
        linker_map_path,
        output_json=out_linker_map,
    )
    processed_nodes = convert_node_dict_to_topologies(
        node_map_path,
        output_json_path=out_node_map,
    )
    if processed_nodes is None and out_node_map:
        with open(out_node_map, "r") as handle:
            processed_nodes = json.load(handle)

    return frames, processed_linkers, processed_nodes


def preprocess_dataset(
    dataset_dir: str,
    max_mofs: Optional[int] = None,
    out_extxyz: Optional[str] = None,
    out_linker_map: Optional[str] = None,
    out_node_map: Optional[str] = None,
    mof_timeout_s: int = 150,
    save_dir: Optional[str] = None,
    n_workers: int = 6,
    batch_write_size: int = 100,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    max_node_size: int = 80,
    bond_buffer: float = 1.3,
    return_frames: bool = False,
):
    if save_dir is None:
        save_dir = dataset_dir

    records = _load_qmof_records(dataset_dir)

    config = SegmentationConfig(
        bond_buffer=bond_buffer,
        max_node_size=max_node_size,
        split_large_nodes=False,
        forbidden_in_linkers=set(FORBIDDEN_IN_LINKERS),
        reclassify_smiles=list(DEFAULT_RECLASSIFY_SMILES),
        try_charges_for_metal_free_nodes=True,
    )

    return preprocess_records(
        records=records,
        config=config,
        max_records=max_mofs,
        out_extxyz=out_extxyz,
        out_linker_map=out_linker_map,
        out_node_map=out_node_map,
        save_dir=save_dir,
        mof_timeout_s=mof_timeout_s,
        n_workers=n_workers,
        batch_write_size=batch_write_size,
        start_idx=start_idx,
        end_idx=end_idx,
        return_frames=return_frames,
    )
