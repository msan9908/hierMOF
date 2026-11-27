import os
import json
import gzip
import warnings
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from pymatgen.core.structure import Structure
from pymatgen.core.periodic_table import Element
from pymatgen.analysis.local_env import CrystalNN, MinimumDistanceNN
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

import concurrent.futures
import time
import multiprocessing as mp

from MOFSEG.connectivity import get_cov_like_radius
from rdkit.Chem import rdDetermineBonds


#PREVIOUS method up to v5: 
def build_node_env_topology_smiles(
    structure: Structure,
    env_indices: list[int],
    buffer: float = 1.3,
    global_bond_graph: Optional[dict[int, list[int]]] = None,
) -> str:
    """
    Deterministic topology-only node-environment key.

    For metal nodes this is preferable to RDKit bond-order inference.
    """

    env_indices = sorted(int(i) for i in env_indices)
    env_set = set(env_indices)

    rw = Chem.RWMol()
    pmg_to_rd = {}

    for local_idx, struct_idx in enumerate(env_indices):
        sym = structure[struct_idx].specie.symbol

        atom = Chem.Atom(sym)
        atom.SetNoImplicit(True)
        atom.SetAtomMapNum(int(local_idx))

        pmg_to_rd[struct_idx] = rw.AddAtom(atom)

    if global_bond_graph is not None:
        edges = []

        for i in env_indices:
            for j in global_bond_graph.get(i, []):
                j = int(j)

                if j in env_set and i < j:
                    edges.append((i, j))

        edges = sorted(set(edges))

        for i, j in edges:
            rw.AddBond(
                pmg_to_rd[i],
                pmg_to_rd[j],
                Chem.BondType.SINGLE,
            )

    else:
        for ii, i in enumerate(env_indices):
            ri = get_cov_like_radius(structure[i].specie.symbol)

            for j in env_indices[ii + 1:]:
                rj = get_cov_like_radius(structure[j].specie.symbol)
                d = structure.get_distance(i, j)

                if d <= (ri + rj) * buffer:
                    rw.AddBond(
                        pmg_to_rd[i],
                        pmg_to_rd[j],
                        Chem.BondType.SINGLE,
                    )

    mol = rw.GetMol()

    return Chem.MolToSmiles(
        mol,
        canonical=False,
        isomericSmiles=True,
    )


def build_node_env_charge_tested_smiles(
    structure: Structure,
    env_indices: list[int],
    candidate_charges: list[int],
) -> str:
    """
    Charge-tested SMILES for metal-free node environments.
    """

    env_indices = sorted(int(i) for i in env_indices)

    rw = Chem.RWMol()

    for local_idx, struct_idx in enumerate(env_indices):
        sym = structure[struct_idx].specie.symbol

        atom = Chem.Atom(sym)
        atom.SetNoImplicit(True)
        atom.SetAtomMapNum(int(local_idx))

        rw.AddAtom(atom)

    mol_base = rw.GetMol()
    conf = Chem.Conformer(int(len(env_indices)))

    for local_idx, struct_idx in enumerate(env_indices):
        pos = structure[struct_idx].coords

        conf.SetAtomPosition(
            int(local_idx),
            tuple(float(x) for x in pos),
        )

        atom = mol_base.GetAtomWithIdx(int(local_idx))
        atom.SetDoubleProp("x", float(pos[0]))
        atom.SetDoubleProp("y", float(pos[1]))
        atom.SetDoubleProp("z", float(pos[2]))

    mol_base.AddConformer(conf, assignId=True)
    molblock = Chem.MolToMolBlock(mol_base)

    last_error = None

    for charge in candidate_charges:
        try:
            mol = Chem.MolFromMolBlock(
                molblock,
                sanitize=False,
                removeHs=False,
            )

            rdDetermineBonds.DetermineBonds(
                mol,
                charge=int(charge),
                allowChargedFragments=True,
            )

            Chem.SanitizeMol(mol)

            return Chem.MolToSmiles(
                mol,
                canonical=False,
                isomericSmiles=True,
            )

        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(
        "Could not infer charge-consistent metal-free node-environment SMILES. "
        f"Environment size: {len(env_indices)}. Last error: {last_error}"
    )

def get_node_env_indices(
    structure: Structure,
    node_cluster: list[int],
    buffer: float = 1.3,
    global_bond_graph: Optional[dict[int, list[int]]] = None,
) -> list[int]:
    node_cluster = [int(i) for i in node_cluster]
    env = set(node_cluster)

    if global_bond_graph is not None:
        for i in node_cluster:
            env.update(int(j) for j in global_bond_graph.get(i, []))

        return sorted(env)

    for i in node_cluster:
        ri = get_cov_like_radius(structure[i].specie.symbol)

        for j in range(len(structure)):
            j = int(j)

            if j in env:
                continue

            rj = get_cov_like_radius(structure[j].specie.symbol)
            d = structure.get_distance(i, j)

            if d <= (ri + rj) * buffer:
                env.add(j)

    return sorted(env)

def is_metal_like(sym: str) -> bool:
    try:
        return Element(sym).is_metal
    except Exception:
        return sym not in {
            "H", "B", "C", "N", "O", "F",
            "P", "S", "Cl", "Br", "I",
        }

def build_node_env_smiles(
    structure: Structure,
    node_cluster: list[int],
    buffer: float = 1.3,
    global_bond_graph: Optional[dict[int, list[int]]] = None,
    candidate_charges: Optional[list[int]] = None,
    try_charges_for_metal_free: bool = True,
) -> str:
    """
    Build a node key using exactly the atoms assigned to the node cluster.

    The real atoms represented by the returned SMILES must correspond exactly
    to `node_cluster`. Neighbouring linker atoms are not added to the node
    representation.

    Metal-containing nodes use a topology-only single-bond representation,
    because RDKit bond-order inference is generally unreliable for
    coordination compounds.

    Metal-free nodes may optionally use charge-tested RDKit bond inference.
    """

    if not node_cluster:
        raise ValueError("node_cluster is empty")

    node_indices = sorted(
        set(int(i) for i in node_cluster)
    )

    n_sites = len(structure)

    invalid_indices = [
        i
        for i in node_indices
        if i < 0 or i >= n_sites
    ]

    if invalid_indices:
        raise IndexError(
            "node_cluster contains invalid structure indices: "
            f"{invalid_indices}"
        )

    if candidate_charges is None:
        candidate_charges = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            -1,
            -2,
            -3,
            -4,
            -5,
            -6,
        ]

    contains_metal = any(
        is_metal_like(
            structure[i].specie.symbol
        )
        for i in node_indices
    )

    if contains_metal or not try_charges_for_metal_free:
        node_smiles = build_node_env_topology_smiles(
            structure=structure,
            env_indices=node_indices,
            buffer=buffer,
            global_bond_graph=global_bond_graph,
        )
    else:
        node_smiles = build_node_env_charge_tested_smiles(
            structure=structure,
            env_indices=node_indices,
            candidate_charges=candidate_charges,
        )

    if not node_smiles:
        raise RuntimeError(
            "Node SMILES construction returned an empty result for "
            f"node cluster {node_indices}"
        )

    node_mol = Chem.MolFromSmiles(
        node_smiles,
        sanitize=False,
    )

    if node_mol is None:
        raise RuntimeError(
            "Could not parse generated node SMILES: "
            f"{node_smiles}"
        )

    expected_symbols = sorted(
        structure[i].specie.symbol
        for i in node_indices
    )

    generated_symbols = sorted(
        atom.GetSymbol()
        for atom in node_mol.GetAtoms()
        if atom.GetAtomicNum() != 0
    )

    if generated_symbols != expected_symbols:
        raise RuntimeError(
            "Generated node SMILES does not represent exactly the atoms "
            "assigned to the node cluster. "
            f"node_cluster={node_indices}, "
            f"expected_symbols={expected_symbols}, "
            f"generated_symbols={generated_symbols}, "
            f"smiles={node_smiles}"
        )

    if node_mol.GetNumAtoms() != len(node_indices):
        dummy_count = sum(
            atom.GetAtomicNum() == 0
            for atom in node_mol.GetAtoms()
        )

        if dummy_count == 0:
            raise RuntimeError(
                "Generated node SMILES has an unexpected atom count. "
                f"node_cluster_size={len(node_indices)}, "
                f"SMILES_atom_count={node_mol.GetNumAtoms()}, "
                f"smiles={node_smiles}"
            )

    return node_smiles
def extract_atomic_symbols_from_smiles(smi: str) -> set[str]:
    """
    Return the set of atomic symbols in a SMILES string.
    Example: "Br[Cu][Cu]Br" → {"Br", "Cu"}.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return set()
    return {atom.GetSymbol() for atom in mol.GetAtoms()}




#  Build simple topology graph from tokens 

def build_topology(tokens: list[str]) -> tuple[list[dict], list[dict]]:
    """
    Build atoms and bonds from SMILES tokens.
    Graph is built by:
      - connecting consecutive atoms
      - handling parentheses for branches
      - handling ring closures via numbers
    No valence rules are applied.
    """
    atoms = []
    bonds = []
    ring_map = {}
    stack = []
    prev_idx = None
    idx = -1
    i = 0

    while i < len(tokens):
        token = tokens[i]

        # Atom: bracketed
        if token.startswith("[") and token.endswith("]"):
            idx += 1
            sym = token.strip("[]")
            atoms.append({"idx": idx, "symbol": sym})

            # connect to previous atom in main chain
            if prev_idx is not None:
                bonds.append({"u": prev_idx, "v": idx})

            prev_idx = idx

            # check next token for ring closures
            # simple digit or %NN
            if i + 1 < len(tokens) and (tokens[i+1].isdigit() or tokens[i+1].startswith("%")):
                ring_key = tokens[i+1]
                if ring_key in ring_map:
                    # connect to stored atom for this ring number
                    bonds.append({"u": ring_map[ring_key], "v": idx})
                    del ring_map[ring_key]
                else:
                    ring_map[ring_key] = idx
                i += 1  # consume ring token

        elif token == "(":
            # push branch origin
            stack.append(prev_idx)

        elif token == ")":
            # pop to branch origin
            if stack:
                prev_idx = stack.pop()

        else:
            # If token is disconnected (unlikely outside bracket/ring/paren), ignore
            pass

        i += 1

    return atoms, bonds


#  Coordination environment  

def build_coordination(atoms: list[dict], bonds: list[dict]) -> dict:
    """
    For each metal atom (symbol starting with uppercase and non-organic),
    count neighbors and list their symbols.
    """
    # build adjacency
    adj = defaultdict(list)
    for b in bonds:
        adj[b["u"]].append(b["v"])
        adj[b["v"]].append(b["u"])

    coord = defaultdict(list)
    for atom in atoms:
        symbol = atom["symbol"]
        idx = atom["idx"]
        # consider a metal if not common organic (C, H, N, O, F, Cl, Br, I, P, S),
        # but accept all symbols here and group by symbol
        neighbors = adj[idx]
        lig_symbols = [atoms[n]["symbol"] for n in neighbors]
        coord[symbol].append({
            "atom_idx": idx,
            "coordination_number": len(neighbors),
            "ligands": lig_symbols
        })

    return coord

# Tokenization (handles bracket groups, digits, parentheses, extended rings) 
def tokenize_smiles(smi: str) -> list[str]:
    """
    Tokenize a SMILES string into:
      - bracket tokens like [Zn], [OH], [Cu]
      - ring numbers (simple digits or %NN)
      - parentheses
    """
    # Include % followed by digits, then bracket tokens, then single digit, then parentheses
    pattern = r"(%\d+|\[.*?\]|[0-9]|\(|\))"
    tokens = re.findall(pattern, smi)
    return [t for t in tokens if t.strip()]

def convert_node_dict_to_topologies(node_dict_path: str, output_json_path: str):
    """
    Reads a JSON that maps SMILES→node_id,
    and writes a JSON list of node topology objects.
    """
    with open(node_dict_path, "r") as f:
        node_map = json.load(f)

    node_topologies = []

    for smiles, node_id in node_map.items():
        tokens = tokenize_smiles(smiles)
        atoms, bonds = build_topology(tokens)

        # build coordination environment
        coordination = build_coordination(atoms, bonds)

        node_topologies.append({
            "node_id": node_id,
            "smiles": smiles,
            "atoms": atoms,
            "bonds": bonds,
            "coordination": coordination
        })

    # sort by node_id for consistency
    node_topologies.sort(key=lambda x: x["node_id"])

    with open(output_json_path, "w") as f:
        json.dump(node_topologies, f, indent=2)

    print(f"✔ Converted {len(node_topologies)} nodes → {output_json_path}")

