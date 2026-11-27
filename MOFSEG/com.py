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

from MOFSEG.connectivity import get_cov_like_radius

def _unwrapped_fragment_positions(
    atoms,
    frag_indices,
    adjacency,
):
    """
    Unwrap a previously constructed fragment using the exact graph that was
    used to construct that fragment.

    `adjacency` must use global structure/ASE atom indices. ASE is used only
    to calculate triclinic-safe minimum-image displacement vectors; it is not
    used to infer connectivity.
    """
    frag_indices = [int(i) for i in frag_indices]

    if not frag_indices:
        return np.empty((0, 3), dtype=float)

    if adjacency is None:
        raise ValueError(
            "adjacency is required. Fragment connectivity must not be "
            "reconstructed from ASE distances."
        )

    if len(set(frag_indices)) != len(frag_indices):
        raise ValueError(
            f"Fragment contains duplicate indices: {frag_indices}"
        )

    if len(frag_indices) == 1:
        return np.asarray(
            atoms.positions[frag_indices[0]],
            dtype=float,
        )[None, :]

    frag_set = set(frag_indices)

    fragment_adjacency = {
        atom_idx: set()
        for atom_idx in frag_indices
    }

    for atom_i in frag_indices:
        for atom_j in adjacency.get(atom_i, []):
            atom_j = int(atom_j)

            if atom_j not in frag_set:
                continue

            if atom_j == atom_i:
                continue

            fragment_adjacency[atom_i].add(atom_j)
            fragment_adjacency[atom_j].add(atom_i)

    unwrapped_by_global_idx = {
        frag_indices[0]: np.asarray(
            atoms.positions[frag_indices[0]],
            dtype=float,
        )
    }

    queue = deque([frag_indices[0]])

    while queue:
        atom_i = queue.popleft()

        for atom_j in sorted(fragment_adjacency[atom_i]):
            if atom_j in unwrapped_by_global_idx:
                continue

            displacement = np.asarray(
                atoms.get_distance(
                    atom_i,
                    atom_j,
                    mic=True,
                    vector=True,
                ),
                dtype=float,
            )

            unwrapped_by_global_idx[atom_j] = (
                unwrapped_by_global_idx[atom_i]
                + displacement
            )

            queue.append(atom_j)

    missing = [
        atom_idx
        for atom_idx in frag_indices
        if atom_idx not in unwrapped_by_global_idx
    ]

    if missing:
        internal_edges = sorted(
            {
                tuple(sorted((atom_i, atom_j)))
                for atom_i in frag_indices
                for atom_j in fragment_adjacency[atom_i]
                if atom_i != atom_j
            }
        )

        raise RuntimeError(
            "The stored fragment atom set is disconnected in the graph "
            "passed to COM calculation. This means the graph used here is "
            "not the graph that originally constructed the fragment, or "
            "the fragment IDs combined multiple instances. "
            f"fragment={frag_indices}, missing={missing}, "
            f"internal_edges={internal_edges}"
        )

    return np.asarray(
        [
            unwrapped_by_global_idx[atom_idx]
            for atom_idx in frag_indices
        ],
        dtype=float,
    )
def fragment_com(
    atoms: Atoms,
    indices,
    adjacency,
) -> np.ndarray:
    """
    Compute a triclinic-safe mass-weighted COM using the existing fragment
    graph. No connectivity is reconstructed from geometric cutoffs.
    """
    indices = [int(i) for i in indices]

    positions = _unwrapped_fragment_positions(
        atoms=atoms,
        frag_indices=indices,
        adjacency=adjacency,
    )

    masses = np.asarray(
        atoms.get_masses()[indices],
        dtype=float,
    )

    total_mass = float(np.sum(masses))

    if total_mass <= 0.0:
        raise RuntimeError(
            f"Non-positive total mass for fragment {indices}"
        )

    com_unwrapped = np.sum(
        positions * masses[:, None],
        axis=0,
    ) / total_mass

    cell = np.asarray(
        atoms.cell.array,
        dtype=float,
    )
    pbc = np.asarray(
        atoms.pbc,
        dtype=bool,
    )

    frac_com = np.linalg.solve(
        cell.T,
        com_unwrapped,
    )

    frac_com[pbc] -= np.floor(frac_com[pbc])

    return np.asarray(
        frac_com @ cell,
        dtype=float,
    )
    
def compute_functional_group_coms(
    atoms: Atoms,
    fg_inst_id: np.ndarray,
    adjacency: dict[int, list[int]],
):
    """
    Compute triclinic-safe, PBC-aware COMs for functional-group instances.

    Each functional group is unwrapped through the supplied molecular
    adjacency graph before its mass-weighted COM is calculated.

    Returns:
        fg_coms:
            Dictionary mapping functional-group instance ID to wrapped
            Cartesian COM coordinates.

        fg_atoms:
            Dictionary mapping functional-group instance ID to the
            corresponding atom indices.
    """
    fg_inst_id = np.asarray(fg_inst_id, dtype=int)

    if fg_inst_id.shape != (len(atoms),):
        raise ValueError(
            "fg_inst_id must have one entry per atom: "
            f"expected {len(atoms)}, got {fg_inst_id.shape}"
        )

    fg_atoms = {}

    for atom_idx, inst_id in enumerate(fg_inst_id):
        inst_id = int(inst_id)

        if inst_id == 0:
            continue

        fg_atoms.setdefault(inst_id, []).append(
            int(atom_idx)
        )

    fg_coms = {}

    for inst_id, atom_indices in sorted(fg_atoms.items()):
        if not atom_indices:
            continue

        com = fragment_com(
            atoms=atoms,
            indices=atom_indices,
            adjacency=adjacency,
        )

        fg_coms[int(inst_id)] = np.asarray(
            com,
            dtype=float,
        )

    return fg_coms, fg_atoms