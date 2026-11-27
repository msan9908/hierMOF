import os
import json
import gzip
import warnings
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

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

RECLASSIFY_LIST = [
    "[H]O[H]", "[H]O", "[OH2:2]",
    "[H][O:2][H:1]", "[H][O:1]", "[O:1][H]",
    "O", "OH", "H2O", "OH-", "[OH-]",
#    "C(=[O:1])[O-:2]",
#    "C(#[S+:1])[N-2:2]",
#    "[C-]#[N:1]",
]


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


def process_one_mof_worker(task):
    qmof_id = task["qmof_id"]
    qmof_row = task["qmof_row"]
    structure_dict = task["structure"]
    forbidden_in_linkers = set(task["forbidden_in_linkers"])
    max_node_size = int(task.get("max_node_size", 12))
    bond_buffer = float(task.get("bond_buffer", 1.3))

    s = Structure.from_dict(structure_dict)
    adaptor = AseAtomsAdaptor()

    global_bond_graph = build_global_bond_graph(
        s,
        bond_buffer=bond_buffer,
    )
    adjacency = _json_safe_adjacency(global_bond_graph)

    node_smiles_list = []
    val = qmof_row.get("info.mofid.smiles_nodes")

    if isinstance(val, list):
        node_smiles_list = [x for x in val if x is not None]

    node_atom_whitelist = set()

    for smi in node_smiles_list:
        node_atom_whitelist.update(extract_atomic_symbols_from_smiles(smi))

    labels = ["linker"] * len(s)

    for i, site in enumerate(s.sites):
        if site.specie.symbol in node_atom_whitelist:
            labels[i] = "node"

    if not any(lab == "node" for lab in labels):
        for i, site in enumerate(s.sites):
            if site.specie.symbol in forbidden_in_linkers:
                labels[i] = "node"

    linker_graph_result = build_linker_bond_graph(
        s,
        labels,
        forbidden_in_linkers,
        bond_buffer=bond_buffer,
        global_bond_graph=global_bond_graph,
    )

    if isinstance(linker_graph_result, tuple):
        linker_graph, labels = linker_graph_result
    else:
        linker_graph = linker_graph_result

    raw_linker_components = extract_linker_components(linker_graph)

    linker_components, labels = merge_singletons_to_nodes(
        s,
        labels,
        raw_linker_components,
        node_atom_whitelist,
    )

    local_linker_key_to_id = {}
    local_fg_label_to_id = {}

    (
        labels,
        linker_components,
        linker_type_id,
        local_linker_key_to_id,
        linker_smi_list,
        linker_fg_labels,
        fg_type_id,
        fg_inst_id,
        source_motif_id,
        _linker_bond_instances,
        local_fg_label_to_id,
        _next_fg_id,
    ) = reclassify_linker_smiles_as_nodes_new(
        s,
        linker_components,
        labels,
        np.zeros(len(s), dtype=int),
        local_linker_key_to_id,
        RECLASSIFY_LIST,
        bond_buffer=bond_buffer,
        global_bond_graph=global_bond_graph,
        global_fg_label_to_id=local_fg_label_to_id,
        next_global_fg_id=1,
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
            f"{qmof_id}: {len(missing_linker_atoms)} linker atoms are not assigned "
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

    merged_node_clusters = merge_spatially_close_node_clusters(
        s,
        initial_node_clusters,
        bond_buffer=bond_buffer,
        split_large_nodes=True,
        max_node_size=max_node_size,
        global_bond_graph=global_bond_graph,
    )

    node_keys = []

    for comp in merged_node_clusters:
        node_key = build_node_env_smiles(
            s,
            comp,
            buffer=bond_buffer,
            global_bond_graph=global_bond_graph,
            try_charges_for_metal_free=True,
        )
        node_keys.append(node_key)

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
            f"{qmof_id}: {len(bad_linker_atoms)} linker atoms have linker_type_id=0. "
            f"First atoms: {bad_linker_atoms[:20]}"
        )

    bad_node_atoms = [
        i for i, lab in enumerate(labels)
        if lab == "node" and node_type_id[i] == 0
    ]

    if bad_node_atoms:
        raise RuntimeError(
            f"{qmof_id}: {len(bad_node_atoms)} node atoms have node_type_id=0. "
            f"First atoms: {bad_node_atoms[:20]}"
        )

    bad_fragment_atoms = [
        i for i, lab in enumerate(labels)
        if lab in {"linker", "node"} and fragment_inst_id[i] == 0
    ]

    if bad_fragment_atoms:
        raise RuntimeError(
            f"{qmof_id}: {len(bad_fragment_atoms)} atoms have fragment_inst_id=0. "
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
        atoms,
        fg_inst_id,
    )

    fg_inst_ids_sorted = sorted(fg_coms.keys())
    fg_com_positions = [fg_coms[i] for i in fg_inst_ids_sorted]
    fg_com_type_ids = [fg_type_id[fg_atoms[i][0]] for i in fg_inst_ids_sorted]
    fg_com_source_motif_ids = [
        source_motif_id[fg_atoms[i][0]] for i in fg_inst_ids_sorted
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
    com_fids = []

    for fid in sorted(set(fragment_inst_id)):
        fid = int(fid)

        if fid == 0:
            continue

        idxs = np.where(fragment_inst_id == fid)[0]

        if len(idxs) == 0:
            continue

        com = fragment_com(atoms, idxs.tolist())

        com_positions.append(com)
        com_roles.append(role[idxs[0]])
        com_node_tids.append(node_type_id[idxs[0]])
        com_linker_tids.append(linker_type_id[idxs[0]])
        com_fids.append(fid)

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

    combined_atoms.new_array(
        "fg_type_id",
        np.concatenate(
            (
                fg_type_id,
                np.zeros(n_com, dtype=int),
                np.array(fg_com_type_ids, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "fg_inst_id",
        np.concatenate(
            (
                fg_inst_id,
                np.zeros(n_com, dtype=int),
                np.array(fg_com_inst_ids, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "source_motif_id",
        np.concatenate(
            (
                source_motif_id,
                np.full(n_com, -1, dtype=int),
                np.array(fg_com_source_motif_ids, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "role",
        np.concatenate(
            (
                role,
                np.zeros(n_com, dtype=int),
                np.zeros(n_fg_com, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "node_type_id",
        np.concatenate(
            (
                node_type_id,
                np.array(com_node_tids, dtype=int),
                np.zeros(n_fg_com, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "linker_type_id",
        np.concatenate(
            (
                linker_type_id,
                np.array(com_linker_tids, dtype=int),
                np.zeros(n_fg_com, dtype=int),
            )
        ),
    )

    combined_atoms.new_array(
        "fragment_inst_id",
        np.concatenate(
            (
                fragment_inst_id,
                np.array(com_fids, dtype=int),
                np.zeros(n_fg_com, dtype=int),
            )
        ),
    )

    combined_atoms.info["qmof_id"] = qmof_id
    combined_atoms.info["U"] = qmof_row.get("outputs.pbe.energy_total", 9_999_999)
    combined_atoms.info["bandgap"] = qmof_row.get("outputs.pbe.bandgap", 9_999_999)
    combined_atoms.info["cbm"] = qmof_row.get("outputs.pbe.cbm", 9_999_999)
    combined_atoms.info["vbm"] = qmof_row.get("outputs.pbe.vbm", 9_999_999)
    combined_atoms.info["Density"] = qmof_row.get("info.density", 9_999_999)
    combined_atoms.info["spacegroup"] = qmof_row.get("info.spacegroup", None)
    combined_atoms.info["adjacency"] = adjacency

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

        local_tid = int(fg_type_id[atom_group[0]])

        if local_tid == 0:
            continue

        fg_instances[int(inst_id)] = {
            "local_type_id": local_tid,
            "type_label": local_fg_id_to_label.get(local_tid, "unknown_fragment"),
            "atom_indices": [int(i) for i in atom_group],
            "com": np.asarray(fg_coms[inst_id], dtype=float).tolist(),
        }

    return {
        "qmof_id": qmof_id,
        "atoms": combined_atoms,
        "local_node_id_to_key": local_node_id_to_key,
        "local_linker_id_to_key": local_linker_id_to_key,
        "local_fg_id_to_label": local_fg_id_to_label,
        "fg_database_entry": {
            "atom_fg_type_id": fg_type_id.tolist(),
            "atom_fg_inst_id": fg_inst_id.tolist(),
            "atom_source_motif_id": np.asarray(source_motif_id, dtype=int).tolist(),
            "fg_instances": fg_instances,
        },
    }


def remap_local_ids_to_global(
    result,
    global_node_key_to_id,
    global_linker_key_to_id,
    global_fg_label_to_id,
):
    atoms = result["atoms"]

    local_node_id_to_key = result["local_node_id_to_key"]
    local_linker_id_to_key = result["local_linker_id_to_key"]
    local_fg_id_to_label = result["local_fg_id_to_label"]

    original_node_arr = atoms.arrays["node_type_id"].copy()
    original_linker_arr = atoms.arrays["linker_type_id"].copy()
    original_fg_arr = atoms.arrays["fg_type_id"].copy()

    node_arr = original_node_arr.copy()
    linker_arr = original_linker_arr.copy()
    fg_arr = original_fg_arr.copy()

    for local_id_raw, key in local_node_id_to_key.items():
        local_id = int(local_id_raw)

        if key not in global_node_key_to_id:
            global_node_key_to_id[key] = len(global_node_key_to_id) + 1

        node_arr[original_node_arr == local_id] = global_node_key_to_id[key]

    for local_id_raw, key in local_linker_id_to_key.items():
        local_id = int(local_id_raw)

        if key not in global_linker_key_to_id:
            global_linker_key_to_id[key] = len(global_linker_key_to_id) + 1

        linker_arr[original_linker_arr == local_id] = global_linker_key_to_id[key]

    for local_id_raw, label in local_fg_id_to_label.items():
        local_id = int(local_id_raw)

        if label not in global_fg_label_to_id:
            global_fg_label_to_id[label] = len(global_fg_label_to_id) + 1

        fg_arr[original_fg_arr == local_id] = global_fg_label_to_id[label]

    atoms.arrays["node_type_id"] = node_arr
    atoms.arrays["linker_type_id"] = linker_arr
    atoms.arrays["fg_type_id"] = fg_arr

    fg_entry = result["fg_database_entry"]
    atom_fg_type_id = np.asarray(fg_entry["atom_fg_type_id"], dtype=int)
    remapped_atom_fg_type_id = atom_fg_type_id.copy()

    for local_id_raw, label in local_fg_id_to_label.items():
        local_id = int(local_id_raw)
        global_id = global_fg_label_to_id[label]
        remapped_atom_fg_type_id[atom_fg_type_id == local_id] = global_id

    fg_entry["atom_fg_type_id"] = remapped_atom_fg_type_id.tolist()

    for inst in fg_entry["fg_instances"].values():
        local_tid = int(inst.pop("local_type_id"))
        label = local_fg_id_to_label.get(local_tid, inst.get("type_label", "unknown_fragment"))

        if label not in global_fg_label_to_id:
            global_fg_label_to_id[label] = len(global_fg_label_to_id) + 1

        inst["type_id"] = int(global_fg_label_to_id[label])
        inst["type_label"] = label

    return atoms, fg_entry


def preprocess_dataset(
    dataset_dir: str,
    max_mofs: Optional[int] = None,
    out_extxyz: Optional[str] = None,
    out_linker_map: Optional[str] = None,
    out_node_map: Optional[str] = None,
    mof_timeout_s: int = 60,
    save_dir: Optional[str] = None,
    n_workers: int = 4,
    batch_write_size: int = 100,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    max_node_size: int = 40,
    bond_buffer: float = 1.3,
):
    if save_dir is None:
        save_dir = dataset_dir

    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(dataset_dir, "qmof.json"), "r") as f:
        qmof_df = pd.json_normalize(json.load(f)).set_index("qmof_id")

    with gzip.open(os.path.join(dataset_dir, "qmof_structure_data.json.gz")) as f:
        raw_structs = json.load(f)

    qmof_strucs = {
        e["qmof_id"]: Structure.from_dict(e["structure"])
        for e in raw_structs
    }

    common_ids = sorted(set(qmof_df.index) & set(qmof_strucs.keys()))

    if end_idx is None:
        end_idx = len(common_ids)

    common_ids = common_ids[start_idx:end_idx]

    if max_mofs:
        common_ids = common_ids[:max_mofs]

    if out_extxyz and os.path.exists(out_extxyz):
        os.remove(out_extxyz)

    tasks = []

    for qmof_id in common_ids:
        tasks.append(
            {
                "qmof_id": qmof_id,
                "qmof_row": qmof_df.loc[qmof_id].to_dict(),
                "structure": qmof_strucs[qmof_id].as_dict(),
                "forbidden_in_linkers": sorted(FORBIDDEN_IN_LINKERS),
                "max_node_size": max_node_size,
                "bond_buffer": bond_buffer,
            }
        )

    global_node_smi_to_id = {}
    global_linker_smi_to_id = {}
    global_fg_label_to_id = {}
    fg_database = {}

    frames = []
    frame_buffer = []
    processed_count = 0
    failed_count = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_qmof = {
            executor.submit(process_one_mof_worker, task): task["qmof_id"]
            for task in tasks
        }

        for future in as_completed(future_to_qmof):
            qmof_id = future_to_qmof[future]

            try:
                result = future.result(timeout=mof_timeout_s + 30)

                combined_atoms, fg_entry = remap_local_ids_to_global(
                    result,
                    global_node_smi_to_id,
                    global_linker_smi_to_id,
                    global_fg_label_to_id,
                )

                fg_database[qmof_id] = fg_entry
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
                    f"Skipping MOF {qmof_id} due to error: "
                    f"{type(e).__name__}: {e}"
                )
                failed_count += 1

    if out_extxyz and frame_buffer:
        write(out_extxyz, frame_buffer, append=True)
        frame_buffer.clear()

    print(
        f"Finished all MOFs. Total attempted: {len(common_ids)}, "
        f"succeeded: {processed_count}, failed: {failed_count}"
    )

    node_map_path = os.path.join(save_dir, "node_map.json")
    linker_map_path = os.path.join(save_dir, "linker_map.json")
    fg_database_path = os.path.join(save_dir, "functional_groups_per_mof.json")
    global_fg_label_to_id_path = os.path.join(save_dir, "fg_type_map.json")

    with open(node_map_path, "w") as f:
        json.dump(global_node_smi_to_id, f, indent=2)

    with open(linker_map_path, "w") as f:
        json.dump(global_linker_smi_to_id, f, indent=2)

    with open(fg_database_path, "w") as f:
        json.dump(fg_database, f, indent=2)

    with open(global_fg_label_to_id_path, "w") as f:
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
