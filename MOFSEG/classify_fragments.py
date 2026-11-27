import os
import json
import gzip
import warnings
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from pymatgen.core.structure import Structure
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
from pymatgen.io.ase import AseAtomsAdaptor

from ase import Atoms
from ase.io import write

from rdkit import Chem
from dataclasses import dataclass, asdict
import re
from collections import defaultdict, deque
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

import concurrent.futures
import time
import multiprocessing as mp

from MOFSEG.connectivity import build_connectivity_graph, get_cov_like_radius
from MOFSEG.linker_utils import infer_fragment_chemistry

FORBIDDEN_IN_LINKERS = {
    "He","Li","Ne", "Ar","Kr","Xe","Rn",  # noble gases
    "Na","K","Rb","Cs","Fr",         # alkalis
    "Al","Ga","In","Tl","Nh",                 # group 13
    "Si","Ge","Sn","Pb","Fl",                 # group 14
    "As","Sb","Bi","Mc",                     # group 15
    "Se","Te","Po","Lv",             # group 16
    "Be","Mg","Ca","Sr","Ba","Ra",         # alkaline earths
    "Sc", "Y","La","Ac",                    # group 3
    "Ti","Zr","Hf","Rf",                    # group 4
    "V","Nb","Ta","Db",                     # group 5
    "Cr","Mo","W","Sg",                     # group 6
    "Mn","Tc","Re","Bh",                    # group 7
    "Tc","Ru","Rh","Ir","Mt",               # group 8
    "Pd","Pt","Ds",                         # group 10
    "Au","Rg",                         # group 11
    "Cd","Hg","Cn",                         # group 12
    "Fm","Md","No","Lr",                     # heavy actinides

    # lanthanides
    "La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    # actinides
    "Th","U","Np","Pu",
    "Au","Hg","Cd", 'Ag',  
    # common MOF metals
    "Fe","Co","Ni","Cu","Zn","Zr","Hf","Al","Cr","Mn","V","Ti","Sc","Y",
    "Si", "Bi", 'Sb','Nb','Se','Te','Mo', 'W','Ta','Re','Ru','Os','Ir','Pt','Pd',
}

class LinkerChemistryError(RuntimeError):
    pass
def merge_singletons_to_nodes(
    structure: Structure,
    labels: List[str],
    linker_components: List[List[int]],
    node_atom_whitelist: set[str],
    bond_buffer: float = 1.3,
    forbidden_in_linkers: set[str] = FORBIDDEN_IN_LINKERS
) -> Tuple[List[List[int]], List[str]]:
    """
    Merge single-atom linker components into the nearest neighbor’s group
    using PBC-aware bonding and distances.

    Args:
        structure: pymatgen Structure
        labels: current ["node"/"linker"] labels
        linker_components: list of linker atom index lists
        node_atom_whitelist: set of atom symbols defined as nodes
        bond_buffer: extra bond tolerance
        forbidden_in_linkers: set of atom symbols that are never allowed in linkers
    Returns:
        (new_linker_components, updated_labels)
    """
    # Build atom → linker component index
    comp_of = {}
    for ci, comp in enumerate(linker_components):
        for atom_idx in comp:
            comp_of[atom_idx] = ci

    updated_labels = labels.copy()
    new_comps = [list(c) for c in linker_components]
    to_remove = set()

    # A helper to check if two atoms are bonded via PBC
    def pbc_bonded(i: int, j: int) -> bool:
        ri = get_cov_like_radius(structure[i].specie.symbol)
        rj = get_cov_like_radius(structure[j].specie.symbol)
        return structure.get_distance(i, j) <= (ri + rj ) * bond_buffer

    for ci, comp in enumerate(linker_components):

        # Only consider singletons
        if len(comp) != 1:
            continue

        atom_idx = comp[0]
        sym = structure[atom_idx].specie.symbol

        # 1) If element in node whitelist → reclassify as node
        if sym in node_atom_whitelist:
            updated_labels[atom_idx] = "node"
            to_remove.add(ci)
            continue

        # 2) Identify bonded neighbors via PBC bonds
        bonded_neighbors = []
        for j in range(len(structure)):
            if j == atom_idx:
                continue
            if pbc_bonded(atom_idx, j):
                bonded_neighbors.append(j)

        # 3) If any bonded neighbor is a node → merge into that node
        node_bonds = [j for j in bonded_neighbors if updated_labels[j] == "node"]
        if node_bonds:
            updated_labels[atom_idx] = "node"
            to_remove.add(ci)
            continue

        # 4) If bonded neighbor is part of another linker → merge into that linker component
        merged = False
        for j in bonded_neighbors:
            if updated_labels[j] == "linker":
                neigh_comp_idx = comp_of.get(j, None)
                if neigh_comp_idx is not None and neigh_comp_idx != ci:
                    new_comps[neigh_comp_idx].append(atom_idx)
                    to_remove.add(ci)
                    merged = True
                    break
        if merged:
            continue

        # 5) If no PBC bond neighbors, use nearest PBC distance fallback
        pos_i = structure.cart_coords[atom_idx]
        min_dist = float("inf")
        nearest_idx = None
        for j, pos_j in enumerate(structure.cart_coords):
            if j == atom_idx:
                continue
            d = structure.get_distance(atom_idx, j)
            if d < min_dist:
                min_dist = d
                nearest_idx = j

        # If nearest neighbor is node → reclassify
        if nearest_idx is not None and updated_labels[nearest_idx] == "node":
            updated_labels[atom_idx] = "node"
            to_remove.add(ci)
            continue

        # Else merge into nearest linker component if any
        if nearest_idx is not None:
            neigh_comp_idx = comp_of.get(nearest_idx, None)

            if neigh_comp_idx is not None and neigh_comp_idx != ci:

                # enforce linker eligibility
                if structure[atom_idx].specie.symbol in forbidden_in_linkers:
                    # forbidden → must become node
                    updated_labels[atom_idx] = "node"
                    to_remove.add(ci)
                else:
                    # allowed → merge into linker
                    new_comps[neigh_comp_idx].append(atom_idx)
                    to_remove.add(ci)


    # Remove singleton comps that were merged or relabeled
    final_comps = [
        comp for idx, comp in enumerate(new_comps)
        if idx not in to_remove and comp
    ]

    # Deduplicate components and preserve order
    cleaned: List[List[int]] = []
    seen_atoms = set()
    for comp in final_comps:
        comp_unique = sorted(set(comp))
        if any(a in seen_atoms for a in comp_unique):
            continue
        seen_atoms.update(comp_unique)
        cleaned.append(comp_unique)

    return cleaned, updated_labels

def get_symbol(atom):
    if hasattr(atom, "symbol"):      # ASE
        return atom.symbol
    if hasattr(atom, "specie"):      # Pymatgen
        return atom.specie.symbol
    raise RuntimeError("Unknown atom type")

def reclassify_linker_smiles_as_nodes_new(
    ase_atoms,
    linker_components,
    labels,
    linker_type_id,
    global_linker_smi_to_id,
    fragment_detection_fn,
    bond_buffer=1.3,
    global_bond_graph=None,
    global_fg_label_to_id=None,
    next_global_fg_id=1,
    partition_overrides=None,
):

    n_atoms = len(ase_atoms)

    if global_fg_label_to_id is None:
        global_fg_label_to_id = {}

    updated_labels = list(labels)
    updated_linker_type_id = linker_type_id.copy()
    updated_smi_to_id = dict(global_linker_smi_to_id)

    linker_fg_labels = [""] * n_atoms
    linker_fg_type_id = np.zeros(n_atoms, dtype=int)
    linker_fg_inst_id = np.zeros(n_atoms, dtype=int)
    # Dense, zero-based motif row within each source linker type.  ``-1`` is
    # reserved for atoms that are not represented by a linker motif row.
    linker_source_motif_id = np.full(n_atoms, -1, dtype=int)
    linker_bond_instances = []

    kept_components = []
    kept_smiles = []
    removed_smis = set()

    next_fg_inst_id = 1

    # instance bookkeeping
    fg_instance_atoms = {}    # inst_id -> atom indices
    fg_instance_labels = {}   # inst_id -> base label

    def base_label(name: str) -> str:
        return re.sub(r"_\d+$", "", str(name))

    for comp in linker_components:

        chem = infer_fragment_chemistry(
            ase_atoms,
            comp,
            per_mof_timeout_s=90.0,
            global_bond_graph=global_bond_graph,
            partition_overrides=partition_overrides,
        )

        if not isinstance(chem, dict):
            raise LinkerChemistryError(
                f"infer_fragment_chemistry returned invalid result for component of size {len(comp)}"
            )

        frag_smi = chem.get("raw_smiles") or chem.get("smiles") or chem.get("standardized_smiles")
        fg_groups_global = chem.get("fg_groups_global", {})
        bond_groups_global = chem.get("bond_groups_global", {})
        source_motif_id_by_group_name = chem.get(
            "source_motif_id_by_group_name", {}
        )

        if frag_smi is None:
            raise LinkerChemistryError(
                f"No SMILES returned for linker component of size {len(comp)}"
            )

        # --- reclassification decision ---
        is_reclassified = (
            fragment_detection_fn(frag_smi)
            if callable(fragment_detection_fn)
            else frag_smi in fragment_detection_fn
        )

        if is_reclassified:

            removed_smis.add(frag_smi)

            for gi in comp:
                if 0 <= gi < n_atoms:
                    updated_labels[gi] = "node"
                    updated_linker_type_id[gi] = 0

            continue

        if not fg_groups_global:
            raise LinkerChemistryError(
                f"No functional-group partition was produced for linker {frag_smi}"
            )

        group_names = [str(name) for name in fg_groups_global]
        mapped_group_names = {
            str(name) for name in source_motif_id_by_group_name
        }
        if set(group_names) != mapped_group_names:
            missing = sorted(set(group_names) - mapped_group_names)
            extra = sorted(mapped_group_names - set(group_names))
            raise LinkerChemistryError(
                "Functional-group/source-motif mapping is incomplete. "
                f"Missing groups: {missing[:20]}, extra groups: {extra[:20]}"
            )

        source_motif_ids = [
            int(source_motif_id_by_group_name[name])
            for name in group_names
        ]
        if sorted(source_motif_ids) != list(range(len(group_names))):
            raise LinkerChemistryError(
                "Source motif IDs must be a unique dense row range "
                f"0..{len(group_names) - 1}; got {sorted(source_motif_ids)}"
            )

        # --- keep linker ---
        kept_components.append(comp)
        kept_smiles.append(frag_smi)

        if frag_smi not in updated_smi_to_id:
            current_ids = list(updated_smi_to_id.values())
            next_id = max(current_ids) + 1 if current_ids else 1
            updated_smi_to_id[frag_smi] = next_id

        lid = updated_smi_to_id[frag_smi]

        for gi in comp:
            if 0 <= gi < n_atoms:
                updated_linker_type_id[gi] = lid

        for bond_name, bond_atoms in bond_groups_global.items():
            bond_atoms = sorted(set(int(i) for i in bond_atoms))
            if len(bond_atoms) != 2:
                raise LinkerChemistryError(
                    f"Bond group {bond_name!r} must contain two structure "
                    f"atoms; got {bond_atoms}"
                )
            if any(atom_idx not in comp for atom_idx in bond_atoms):
                raise LinkerChemistryError(
                    f"Bond group {bond_name!r} contains atoms outside its "
                    f"linker component: {bond_atoms}"
                )
            linker_bond_instances.append({
                "bond_instance_id": len(linker_bond_instances) + 1,
                "instance_label": str(bond_name),
                "type_label": base_label(str(bond_name)),
                "atom_indices": bond_atoms,
                "linker_smiles": str(frag_smi),
            })

        assigned_any = False

        # --- functional group assignment ---
        for instance_label, global_atoms in fg_groups_global.items():
            instance_label = str(instance_label)
            if instance_label not in source_motif_id_by_group_name:
                raise LinkerChemistryError(
                    f"Missing source motif row for group {instance_label!r}"
                )
            source_motif_id = int(
                source_motif_id_by_group_name[instance_label]
            )

            if not global_atoms:
                raise LinkerChemistryError(
                    f"Motif group {instance_label!r} has no structure atoms"
                )

            label = base_label(instance_label)
            global_atoms = sorted(set(global_atoms))

            inst_id = next_fg_inst_id
            next_fg_inst_id += 1

            valid_atoms = []

            for gi in global_atoms:

                if gi < 0 or gi >= n_atoms:
                    raise LinkerChemistryError(
                        f"Motif group {instance_label!r} contains out-of-range "
                        f"structure atom {gi}; structure has {n_atoms} atoms"
                    )

                if ase_atoms[gi].specie.symbol == "H":
                    continue

                linker_fg_labels[gi] = label
                linker_fg_inst_id[gi] = inst_id
                linker_source_motif_id[gi] = int(source_motif_id)

                valid_atoms.append(gi)

            if valid_atoms:

                assigned_any = True
                fg_instance_atoms[inst_id] = valid_atoms
                fg_instance_labels[inst_id] = label

        # A nonempty linker partition must yield at least one heavy-atom FG.
        # Never invent an ``unknown_fragment`` row: it cannot be tied to an
        # encoder latent deterministically.
        if not assigned_any and fg_groups_global:
            raise LinkerChemistryError(
                "Functional-group partition contains no assignable heavy "
                f"atoms for linker {frag_smi}"
            )

    # --- assign FG TYPE IDs ---
    for inst_id, atom_group in fg_instance_atoms.items():

        label = fg_instance_labels[inst_id]

        if label not in global_fg_label_to_id:
            global_fg_label_to_id[label] = next_global_fg_id
            next_global_fg_id += 1

        fg_tid = global_fg_label_to_id[label]

        for gi in atom_group:

            if gi < 0 or gi >= n_atoms:
                continue

            if ase_atoms[gi].specie.symbol == "H":
                continue

            linker_fg_type_id[gi] = fg_tid

    # --- cleanup removed linker SMILES ---
    for smi in removed_smis:
        updated_smi_to_id.pop(smi, None)

    return (
        updated_labels,
        kept_components,
        updated_linker_type_id,
        updated_smi_to_id,
        kept_smiles,
        np.array(linker_fg_labels, dtype=object),
        linker_fg_type_id,
        linker_fg_inst_id,
        linker_source_motif_id,
        linker_bond_instances,
        global_fg_label_to_id,
        next_global_fg_id,
    )
