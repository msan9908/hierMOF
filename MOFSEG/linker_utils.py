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
from collections import defaultdict, deque, Counter

from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from scipy.spatial import cKDTree

import concurrent.futures
import time
import multiprocessing as mp

from MOFSEG.chemistry import canonical_smiles
from MOFSEG.connectivity import _unwrapped_fragment_positions, build_connectivity_graph, get_cov_like_radius
from rdkit.Chem import FunctionalGroups
from rdkit.Chem import rdFMCS

from scipy.optimize import linear_sum_assignment


class LinkerChemistryError(RuntimeError):
    pass


class LinkerStandardizationError(RuntimeError):
    pass


@dataclass
class MoleculePartition:
    id: int
    original_smiles: str
    standardized_smiles: str
    num_atoms: int
    atom_groups: List[str]
    groups: Dict[str, List[int]]
    # Bond-centred motifs are allowed to overlap in their atom endpoints.
    # They are metadata, not part of the one-owner-per-atom motif partition
    # consumed by HierAE.  Keeping them separate is what allows every bond in
    # a cumulene such as C=C=C to be represented without assigning the middle
    # carbon to two atom motifs.
    bond_groups: Dict[str, List[int]]
    anchor_atoms: Dict[str, List[int]]
    total_charge: int
    hydrogen_counts: List[int]



def enforce_single_nearest_heavy_bond_for_terminal_atoms(
    mol: Chem.Mol,
    terminal_symbols=None,
    max_distance_by_symbol=None,
) -> Chem.Mol:
    """
    Rebuild the bond of every explicit H or halogen from unwrapped coordinates.

    Rules:
      - Every H, F, Cl, Br, or I receives exactly one bond.
      - H is bonded to its nearest nonterminal atom.
      - Halogens preferentially bind to the nearest carbon.
      - If no carbon is within the cutoff, the nearest nonterminal atom is used.
      - Multiple terminal atoms may share the same parent atom. For example,
        both Br atoms in CBr2 may correctly select the same carbon.
      - Heavy-heavy connectivity and atom ordering are not modified.
    """
    if mol is None:
        raise RuntimeError(
            "Cannot correct terminal-atom bonds on a None molecule"
        )

    if mol.GetNumConformers() == 0:
        raise RuntimeError(
            "Cannot correct terminal-atom bonds without coordinates"
        )

    if terminal_symbols is None:
        terminal_symbols = {"H", "F", "Cl", "Br", "I"}
    else:
        terminal_symbols = set(terminal_symbols)

    if max_distance_by_symbol is None:
        max_distance_by_symbol = {
            "H": 1.35,
            "F": 1.8,
            "Cl": 2.2,
            "Br": 2.4,
            "I": 2.60,
        }

    missing_cutoffs = terminal_symbols - set(max_distance_by_symbol)

    if missing_cutoffs:
        raise ValueError(
            "Missing terminal-bond cutoffs for: "
            f"{sorted(missing_cutoffs)}"
        )

    conformer = mol.GetConformer()
    n_atoms = int(mol.GetNumAtoms())

    symbols_before = [
        atom.GetSymbol()
        for atom in mol.GetAtoms()
    ]

    mapnums_before = [
        int(atom.GetAtomMapNum())
        for atom in mol.GetAtoms()
    ]

    isotopes_before = [
        int(atom.GetIsotope())
        for atom in mol.GetAtoms()
    ]

    def distance(atom_i: int, atom_j: int) -> float:
        position_i = conformer.GetAtomPosition(int(atom_i))
        position_j = conformer.GetAtomPosition(int(atom_j))

        displacement = np.asarray(
            [
                float(position_j.x - position_i.x),
                float(position_j.y - position_i.y),
                float(position_j.z - position_i.z),
            ],
            dtype=float,
        )

        return float(np.linalg.norm(displacement))

    terminal_indices = [
        int(atom.GetIdx())
        for atom in mol.GetAtoms()
        if atom.GetSymbol() in terminal_symbols
    ]

    parent_indices = [
        int(atom.GetIdx())
        for atom in mol.GetAtoms()
        if atom.GetSymbol() not in terminal_symbols
    ]

    if terminal_indices and not parent_indices:
        raise RuntimeError(
            "Terminal atoms are present but no nonterminal parent atoms exist"
        )

    selected_parents = {}

    for terminal_idx in terminal_indices:
        terminal_atom = mol.GetAtomWithIdx(terminal_idx)
        terminal_symbol = terminal_atom.GetSymbol()
        cutoff = float(max_distance_by_symbol[terminal_symbol])

        current_heavy_neighbors = {
            int(neighbor.GetIdx())
            for neighbor in terminal_atom.GetNeighbors()
            if neighbor.GetSymbol() not in terminal_symbols
        }

        candidates = []

        for parent_idx in parent_indices:
            parent_atom = mol.GetAtomWithIdx(parent_idx)
            parent_symbol = parent_atom.GetSymbol()
            parent_distance = distance(
                terminal_idx,
                parent_idx,
            )

            if parent_distance > cutoff:
                continue

            if terminal_symbol == "H":
                element_priority = 0
            else:
                # Organic halogens should preferentially bind to carbon.
                element_priority = 0 if parent_symbol == "C" else 1

            # Use an existing plausible neighbor only as a tie breaker.
            existing_priority = (
                0 if parent_idx in current_heavy_neighbors else 1
            )

            candidates.append(
                (
                    element_priority,
                    parent_distance,
                    existing_priority,
                    parent_idx,
                )
            )

        if not candidates:
            nearest = sorted(
                (
                    distance(terminal_idx, parent_idx),
                    parent_idx,
                    mol.GetAtomWithIdx(parent_idx).GetSymbol(),
                )
                for parent_idx in parent_indices
            )[:5]

            raise RuntimeError(
                f"Terminal atom {terminal_idx} ({terminal_symbol}) has no "
                f"parent within {cutoff:.2f} Å. "
                f"Nearest candidates: {nearest}"
            )

        selected = min(
            candidates,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3],
            ),
        )

        selected_parents[terminal_idx] = {
            "parent_idx": int(selected[3]),
            "distance": float(selected[1]),
        }

    rw = Chem.RWMol(mol)

    for terminal_idx in terminal_indices:
        current_neighbors = [
            int(neighbor.GetIdx())
            for neighbor in mol.GetAtomWithIdx(
                terminal_idx
            ).GetNeighbors()
        ]

        for neighbor_idx in current_neighbors:
            if (
                rw.GetBondBetweenAtoms(
                    terminal_idx,
                    neighbor_idx,
                )
                is not None
            ):
                rw.RemoveBond(
                    terminal_idx,
                    neighbor_idx,
                )

        parent_idx = selected_parents[terminal_idx]["parent_idx"]

        rw.AddBond(
            int(terminal_idx),
            int(parent_idx),
            Chem.BondType.SINGLE,
        )

    corrected = rw.GetMol()
    corrected.UpdatePropertyCache(strict=False)

    if corrected.GetNumAtoms() != n_atoms:
        raise RuntimeError(
            "Terminal-bond correction changed the atom count: "
            f"before={n_atoms}, after={corrected.GetNumAtoms()}"
        )

    symbols_after = [
        atom.GetSymbol()
        for atom in corrected.GetAtoms()
    ]

    mapnums_after = [
        int(atom.GetAtomMapNum())
        for atom in corrected.GetAtoms()
    ]

    isotopes_after = [
        int(atom.GetIsotope())
        for atom in corrected.GetAtoms()
    ]

    if symbols_after != symbols_before:
        raise RuntimeError(
            "Terminal-bond correction changed atom symbols"
        )

    if mapnums_after != mapnums_before:
        raise RuntimeError(
            "Terminal-bond correction changed atom-map numbers"
        )

    if isotopes_after != isotopes_before:
        raise RuntimeError(
            "Terminal-bond correction changed identity isotopes"
        )

    for terminal_idx in terminal_indices:
        atom = corrected.GetAtomWithIdx(terminal_idx)
        neighbors = list(atom.GetNeighbors())

        if len(neighbors) != 1:
            raise RuntimeError(
                f"Terminal atom {terminal_idx} ({atom.GetSymbol()}) has "
                f"{len(neighbors)} bonds after correction; expected 1"
            )

        parent = neighbors[0]

        if parent.GetSymbol() in terminal_symbols:
            raise RuntimeError(
                f"Terminal atom {terminal_idx} ({atom.GetSymbol()}) was "
                f"assigned to terminal atom {parent.GetIdx()} "
                f"({parent.GetSymbol()})"
            )

        expected_parent = selected_parents[terminal_idx]["parent_idx"]

        if int(parent.GetIdx()) != expected_parent:
            raise RuntimeError(
                f"Terminal atom {terminal_idx} ({atom.GetSymbol()}) was "
                f"expected to bind atom {expected_parent}, but is bonded "
                f"to atom {parent.GetIdx()}"
            )

    return corrected
def _infer_bonds_worker(
    queue,
    molblock,
    candidate_charges,
    protected_edges=None,
    max_pruned_bonds=3,
):
    """
    Infer linker connectivity and bond orders.

    If bond-order inference fails because an atom is over-valent, prune one
    suspicious heavy-heavy bond and retry. Terminal bonds to H/F/Cl/Br/I are
    never pruned.

    `protected_edges` contains RDKit-local atom-index pairs that came from the
    trusted graph and should not normally be removed.
    """
    import re
    import traceback

    terminal_symbols = {"H", "F", "Cl", "Br", "I"}

    if protected_edges is None:
        protected_edges = set()
    else:
        protected_edges = {
            tuple(sorted((int(i), int(j))))
            for i, j in protected_edges
        }

    def bond_distance(mol, i, j):
        conf = mol.GetConformer()
        pi = conf.GetAtomPosition(int(i))
        pj = conf.GetAtomPosition(int(j))

        return float(
            np.linalg.norm(
                np.asarray(
                    [
                        float(pj.x - pi.x),
                        float(pj.y - pi.y),
                        float(pj.z - pi.z),
                    ],
                    dtype=float,
                )
            )
        )

    def find_preexisting_overvalent_atom(mol):
        max_degree = {
            "C": 4,
            "N": 4,
            "O": 2,
            "F": 1,
            "Cl": 1,
            "Br": 1,
            "I": 1,
            "H": 1,
        }

        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            limit = max_degree.get(symbol)

            if limit is None:
                continue

            if atom.GetDegree() > limit:
                return int(atom.GetIdx())

        return None

    def extract_problem_atom(error_message):
        patterns = [
            r"Valence of atom\s+(\d+)",
            r"Explicit valence for atom\s+#?\s*(\d+)",
            r"atom\s+(\d+).*valence",
        ]

        for pattern in patterns:
            match = re.search(
                pattern,
                str(error_message),
                flags=re.IGNORECASE,
            )

            if match:
                return int(match.group(1))

        return None

    def choose_prunable_bond(
        mol: Chem.Mol,
        atom_idx: int,
        protected_edges,
    ):
        atom_idx = int(atom_idx)

        if not 0 <= atom_idx < mol.GetNumAtoms():
            return None

        terminal_symbols = {"H", "F", "Cl", "Br", "I"}

        protected_edges = {
            tuple(sorted((int(i), int(j))))
            for i, j in protected_edges
        }

        def component_count(test_mol):
            return len(
                Chem.GetMolFrags(
                    test_mol,
                    asMols=False,
                    sanitizeFrags=False,
                )
            )

        def normalized_distance(test_mol, i, j):
            ai = test_mol.GetAtomWithIdx(int(i))
            aj = test_mol.GetAtomWithIdx(int(j))

            ri = get_cov_like_radius(ai.GetSymbol())
            rj = get_cov_like_radius(aj.GetSymbol())

            return bond_distance(test_mol, i, j) / max(ri + rj, 1e-6)

        original_components = component_count(mol)
        atom = mol.GetAtomWithIdx(atom_idx)

        if atom.GetSymbol() in terminal_symbols:
            return None

        candidates = []

        for bond in atom.GetBonds():
            other_idx = int(bond.GetOtherAtomIdx(atom_idx))
            other = mol.GetAtomWithIdx(other_idx)

            if other.GetSymbol() in terminal_symbols:
                continue

            edge = tuple(sorted((atom_idx, other_idx)))

            # Do not isolate either endpoint.
            if atom.GetDegree() <= 1:
                continue

            if other.GetDegree() <= 1:
                continue

            rw_test = Chem.RWMol(mol)
            rw_test.RemoveBond(int(edge[0]), int(edge[1]))
            test_mol = rw_test.GetMol()

            # Critical: pruning must not split the linker.
            if component_count(test_mol) != original_components:
                continue

            protected_penalty = 1 if edge in protected_edges else 0

            # Prefer removing the most stretched bond. Protected edges are allowed
            # only after all unprotected candidates.
            candidates.append(
                (
                    protected_penalty,
                    -normalized_distance(mol, edge[0], edge[1]),
                    -bond_distance(mol, edge[0], edge[1]),
                    edge,
                )
            )

        if not candidates:
            return None

        candidates.sort()
        return candidates[0][3]
    try:
        base_mol = Chem.MolFromMolBlock(
            molblock,
            sanitize=False,
            removeHs=False,
        )

        if base_mol is None:
            queue.put(
                (
                    "fail",
                    "Could not reconstruct molecule from MolBlock",
                )
            )
            return

        rdDetermineBonds.DetermineConnectivity(
            base_mol,
            useHueckel=False,
        )

        base_mol = (
            enforce_single_nearest_heavy_bond_for_terminal_atoms(
                base_mol
            )
        )

        removed_edges = []
        last_error = None

        for prune_attempt in range(int(max_pruned_bonds) + 1):
            pre_bad_atom = find_preexisting_overvalent_atom(base_mol)

            if pre_bad_atom is not None:
                edge_to_remove = choose_prunable_bond(
                    base_mol,
                    pre_bad_atom,
                    protected_edges,
                )

                if edge_to_remove is None:
                    last_error = (
                        f"Atom {pre_bad_atom} is already overconnected before "
                        "bond-order inference, but no safe bond can be pruned"
                    )
                    break

                i, j = edge_to_remove

                old_mol = base_mol
                old_maps = [
                    int(old_mol.GetAtomWithIdx(int(i)).GetAtomMapNum()),
                    int(old_mol.GetAtomWithIdx(int(j)).GetAtomMapNum()),
                ]
                old_symbols = [
                    old_mol.GetAtomWithIdx(int(i)).GetSymbol(),
                    old_mol.GetAtomWithIdx(int(j)).GetSymbol(),
                ]
                old_distance = bond_distance(old_mol, int(i), int(j))

                rw = Chem.RWMol(base_mol)
                rw.RemoveBond(int(i), int(j))
                base_mol = rw.GetMol()
                base_mol.UpdatePropertyCache(strict=False)

                removed_edges.append(
                    {
                        "atoms": [int(i), int(j)],
                        "reason": "preexisting_overdegree",
                        "maps": old_maps,
                        "symbols": old_symbols,
                        "distance": float(old_distance),
                        "protected": (
                            tuple(sorted((int(i), int(j))))
                            in protected_edges
                        ),
                    }
                )

                continue

            problem_atoms = []

            for charge in candidate_charges:
                trial = Chem.Mol(base_mol)

                try:
                    rdDetermineBonds.DetermineBondOrders(
                        trial,
                        charge=int(charge),
                        allowChargedFragments=True,
                    )

                    Chem.SanitizeMol(trial)

                    fragments = Chem.GetMolFrags(
                        trial,
                        asMols=False,
                        sanitizeFrags=False,
                    )

                    if len(fragments) != 1:
                        raise RuntimeError(
                            "Bond-order inference produced a disconnected linker: "
                            f"{[list(fragment) for fragment in fragments]}"
                        )

                    Chem.AssignAtomChiralTagsFromStructure(trial)
                    Chem.AssignStereochemistry(
                        trial,
                        cleanIt=True,
                        force=True,
                    )

                    smiles = Chem.MolToSmiles(
                        trial,
                        canonical=False,
                        isomericSmiles=True,
                    )

                    mapnums = [
                        int(atom.GetAtomMapNum())
                        for atom in trial.GetAtoms()
                    ]

                    queue.put(
                        (
                            "ok",
                            {
                                "smiles": smiles,
                                "mapnums": mapnums,
                                "mol": trial,
                                "charge": int(charge),
                                "removed_edges": removed_edges,
                            },
                        )
                    )
                    return

                except Exception as exc:
                    last_error = str(exc)

                    problem_atom = extract_problem_atom(last_error)

                    if problem_atom is not None:
                        problem_atoms.append(problem_atom)

            if prune_attempt >= max_pruned_bonds:
                break

            if not problem_atoms:
                break

            problem_atom = Counter(problem_atoms).most_common(1)[0][0]

            edge_to_remove = choose_prunable_bond(
                base_mol,
                problem_atom,
                protected_edges,
            )

            if edge_to_remove is None:
                last_error = (
                    f"{last_error}; no safe bond can be pruned around "
                    f"atom {problem_atom}"
                )
                break

            i, j = edge_to_remove

            old_mol = base_mol
            old_maps = [
                int(old_mol.GetAtomWithIdx(int(i)).GetAtomMapNum()),
                int(old_mol.GetAtomWithIdx(int(j)).GetAtomMapNum()),
            ]
            old_symbols = [
                old_mol.GetAtomWithIdx(int(i)).GetSymbol(),
                old_mol.GetAtomWithIdx(int(j)).GetSymbol(),
            ]
            old_distance = bond_distance(old_mol, int(i), int(j))

            rw = Chem.RWMol(base_mol)
            rw.RemoveBond(int(i), int(j))
            base_mol = rw.GetMol()
            base_mol.UpdatePropertyCache(strict=False)

            removed_edges.append(
                {
                    "atoms": [int(i), int(j)],
                    "reason": "rdkit_valence_error",
                    "maps": old_maps,
                    "symbols": old_symbols,
                    "distance": float(old_distance),
                    "protected": (
                        tuple(sorted((int(i), int(j))))
                        in protected_edges
                    ),
                }
            )

            rw.RemoveBond(
                int(i),
                int(j),
            )

            base_mol = rw.GetMol()
            base_mol.UpdatePropertyCache(
                strict=False
            )
        
        if last_error is None:
            last_error = (
                "Reached pruning limit while repairing preexisting overdegree; "
                "bond-order inference was not reached on a valid graph"
            )

        queue.put(
            (
                "fail",
                (
                    f"{last_error}; "
                    f"pruned_bonds={removed_edges}"
                ),
            )
        )

    except BaseException as exc:
        queue.put(
            (
                "fail",
                (
                    f"{type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc()}"
                ),
            )
        )

def ring_topology_signature(
    mol: Chem.Mol,
    atom_indices,
    include_formal_charge: bool = True,
) -> str:
    """
    Return a rotation- and direction-invariant elemental topology signature
    for one simple ring.

    The signature distinguishes different heteroatom arrangements while
    treating cyclic rotations and reverse traversals as equivalent.

    Examples:
        C-C-N-N-C == C-N-N-C-C
        C-C-N-N-C != C-N-C-N-C

    Aromaticity is not encoded here because it is already included in the
    outer ring label, for example `aromatic_5_C3N2_*`.
    """
    if mol is None:
        raise ValueError("mol is None")

    ring_set = {
        int(i)
        for i in atom_indices
    }

    if not ring_set:
        raise ValueError(
            "Cannot create a topology signature for an empty ring"
        )

    ring_adjacency = {
        atom_idx: []
        for atom_idx in ring_set
    }

    for atom_idx in ring_set:
        atom = mol.GetAtomWithIdx(atom_idx)

        for bond in atom.GetBonds():
            neighbor_idx = int(
                bond.GetOtherAtomIdx(atom_idx)
            )

            if neighbor_idx in ring_set:
                ring_adjacency[atom_idx].append(
                    neighbor_idx
                )

    invalid_degrees = {
        atom_idx: len(neighbors)
        for atom_idx, neighbors in ring_adjacency.items()
        if len(neighbors) != 2
    }

    if invalid_degrees:
        raise RuntimeError(
            "Cannot construct a simple cyclic ring signature. "
            "Each atom must have exactly two neighbours inside the ring. "
            f"Invalid ring degrees: {invalid_degrees}; "
            f"ring atoms: {sorted(ring_set)}"
        )

    start_idx = min(ring_set)
    start_neighbors = sorted(
        ring_adjacency[start_idx]
    )

    def traverse(first_neighbor):
        order = [start_idx]
        previous_idx = start_idx
        current_idx = int(first_neighbor)

        while current_idx != start_idx:
            if current_idx in order:
                raise RuntimeError(
                    "Ring traversal encountered an atom twice before "
                    "returning to the starting atom"
                )

            order.append(current_idx)

            next_candidates = [
                neighbor_idx
                for neighbor_idx in ring_adjacency[current_idx]
                if neighbor_idx != previous_idx
            ]

            if len(next_candidates) != 1:
                raise RuntimeError(
                    "Ambiguous ring traversal at atom "
                    f"{current_idx}: {next_candidates}"
                )

            previous_idx, current_idx = (
                current_idx,
                int(next_candidates[0]),
            )

        if len(order) != len(ring_set):
            raise RuntimeError(
                "Ring traversal did not include every ring atom. "
                f"Expected {len(ring_set)}, found {len(order)}"
            )

        return order

    forward_order = traverse(start_neighbors[0])
    reverse_order = traverse(start_neighbors[1])

    def encode(order):
        tokens = []

        for atom_idx in order:
            atom = mol.GetAtomWithIdx(
                int(atom_idx)
            )

            token = atom.GetSymbol()
            formal_charge = int(
                atom.GetFormalCharge()
            )

            if include_formal_charge and formal_charge:
                token += f"q{formal_charge:+d}"

            tokens.append(token)

        return "-".join(tokens)

    encodings = []

    for base_order in (
        forward_order,
        reverse_order,
    ):
        for shift in range(len(base_order)):
            rotated_order = (
                base_order[shift:]
                + base_order[:shift]
            )

            encodings.append(
                encode(rotated_order)
            )

    return min(encodings)

def build_chemically_inferred_smiles_and_mol(
    structure,
    comp,
    per_mof_timeout_s: float = 90.0,
    global_bond_graph=None,
    bond_buffer: float = 1.3,
    candidate_charges=None,
):
    """
    Infer linker connectivity and bond orders using one explicit-H method.

    The complete component, including explicit hydrogen atoms, is unwrapped
    with the component-local form of ``global_bond_graph``. No bonds are added
    to the base RDKit molecule; ``_infer_bonds_worker`` infers connectivity and
    bond orders from the unwrapped 3D coordinates.

    Returns
    -------
    smiles : str
        Final mapped SMILES.
    mol : Chem.Mol
        Inferred RDKit molecule containing every atom from ``comp``.
    mapnums : list[int]
        One-based atom-map identities. ``mapnum - 1`` is the local index in
        ``comp``.

    Notes
    -----
    ``bond_buffer`` is retained only for compatibility with existing callers.
    Unwrapping behavior is controlled by ``_unwrapped_fragment_positions``.
    """

    if candidate_charges is None:
        candidate_charge_sets = [
            [0, -1, 1, -2, 2],
            [0, -1, 1, -2, 2, -3, 3, -4, 4],
        ]
    else:
        candidate_charge_sets = [
            [int(charge) for charge in candidate_charges]
        ]

    comp = [int(i) for i in comp]

    if not comp:
        raise RuntimeError(
            "Cannot infer linker chemistry for an empty component"
        )

    ase_atoms = Atoms(
        symbols=[
            structure[i].specie.symbol
            for i in comp
        ],
        positions=[
            structure[i].coords
            for i in comp
        ],
        cell=structure.lattice.matrix,
        pbc=[True, True, True],
    )

    local_bond_graph = None

    if global_bond_graph is not None:
        global_to_local = {
            int(global_idx): int(local_idx)
            for local_idx, global_idx in enumerate(comp)
        }

        protected_edges = set()

        comp_set = set(int(i) for i in comp)

        for global_i in comp:
            global_i = int(global_i)

            for global_j in global_bond_graph.get(
                global_i,
                [],
            ):
                global_j = int(global_j)

                if global_j not in comp_set:
                    continue

                local_i = global_to_local[global_i]
                local_j = global_to_local[global_j]

                protected_edges.add(
                    tuple(sorted((local_i, local_j)))
                )

        local_bond_graph = {
            local_idx: []
            for local_idx in range(len(comp))
        }

        for struct_i, local_i in global_to_local.items():
            for struct_j in global_bond_graph.get(struct_i, []):
                struct_j = int(struct_j)

                if struct_j not in global_to_local:
                    continue

                local_j = global_to_local[struct_j]

                if local_j == local_i:
                    continue

                local_bond_graph[local_i].append(local_j)
                local_bond_graph[local_j].append(local_i)

        for local_idx, neighbors in local_bond_graph.items():
            local_bond_graph[local_idx] = sorted(set(neighbors))

    coords_unwrapped_full = _unwrapped_fragment_positions(
        ase_atoms,
        list(range(len(comp))),
        adjacency=local_bond_graph,
    )

    coords_unwrapped_full = np.asarray(
        coords_unwrapped_full,
        dtype=float,
    )

    expected_shape = (len(comp), 3)

    if coords_unwrapped_full.shape != expected_shape:
        raise RuntimeError(
            "Unexpected unwrapped-coordinate shape: "
            f"received {coords_unwrapped_full.shape}, "
            f"expected {expected_shape}"
        )

    if not np.all(np.isfinite(coords_unwrapped_full)):
        raise RuntimeError(
            "Unwrapped linker coordinates contain non-finite values"
        )

    def build_base_mol():
        """
        Build a bondless explicit-H RDKit molecule with stable atom identity.

        Both atom-map numbers and temporary isotope numbers are one-based:

            identity = local index in comp + 1
        """

        rw = Chem.RWMol()

        for local_idx, struct_idx in enumerate(comp):
            symbol = structure[struct_idx].specie.symbol
            identity = int(local_idx) + 1

            atom = Chem.Atom(symbol)
            atom.SetAtomMapNum(identity)
            atom.SetIsotope(identity)
            atom.SetNoImplicit(True)

            added_idx = int(rw.AddAtom(atom))

            if added_idx != local_idx:
                raise RuntimeError(
                    "RDKit changed atom insertion order while constructing "
                    f"the base molecule: inserted={added_idx}, "
                    f"expected={local_idx}"
                )

        mol_base = rw.GetMol()

        if mol_base.GetNumAtoms() != len(comp):
            raise RuntimeError(
                "Base RDKit molecule does not contain every component atom: "
                f"RDKit atoms={mol_base.GetNumAtoms()}, "
                f"component atoms={len(comp)}"
            )

        conf = Chem.Conformer(int(mol_base.GetNumAtoms()))

        for rd_idx, pos in enumerate(coords_unwrapped_full):
            conf.SetAtomPosition(
                int(rd_idx),
                tuple(float(x) for x in pos),
            )

            atom = mol_base.GetAtomWithIdx(int(rd_idx))
            identity = int(rd_idx) + 1

            atom.SetDoubleProp("x", float(pos[0]))
            atom.SetDoubleProp("y", float(pos[1]))
            atom.SetDoubleProp("z", float(pos[2]))

            if int(atom.GetAtomMapNum()) != identity:
                raise RuntimeError(
                    f"Atom-map identity changed for base atom {rd_idx}"
                )

            if int(atom.GetIsotope()) != identity:
                raise RuntimeError(
                    f"Isotope identity changed for base atom {rd_idx}"
                )

        mol_base.AddConformer(conf, assignId=True)
        return mol_base

    def run_worker(mol_base):
        """
        Run bond-order inference in an isolated subprocess.

        Each candidate charge set is tried independently. The worker may prune up
        to three suspicious heavy-heavy bonds when excessive valence is detected.

        Returns the successful worker payload dictionary:
            {
                "smiles": str,
                "mapnums": list[int],
                "mol": Chem.Mol,
                "charge": int,
                "removed_edges": list[dict],
            }
        """
        if mol_base is None:
            raise ValueError(
                "Cannot run bond inference on a None molecule"
            )

        molblock = Chem.MolToMolBlock(
            mol_base,
            includeStereo=True,
        )

        last_error = None
        all_errors = []

        for charge_set_index, charges in enumerate(
            candidate_charge_sets
        ):
            charges = [
                int(charge)
                for charge in charges
            ]

            queue = mp.Queue()
            process = mp.Process(
                target=_infer_bonds_worker,
                args=(
                    queue,
                    molblock,
                    charges,
                    protected_edges,
                    3,
                ),
            )

            try:
                process.start()
                process.join(per_mof_timeout_s)

                if process.is_alive():
                    process.terminate()
                    process.join()

                    error = (
                        "Bond inference timed out for candidate charge set "
                        f"{charge_set_index}: {charges}"
                    )
                    all_errors.append(error)
                    last_error = error
                    continue

                exit_code = process.exitcode

                try:
                    status, payload = queue.get(
                        timeout=2.0,
                    )
                except Exception as exc:
                    error = (
                        "Bond inference subprocess exited without returning "
                        "a result. "
                        f"Exit code: {exit_code}; "
                        f"candidate charges: {charges}; "
                        f"queue error: {type(exc).__name__}: {exc}"
                    )
                    all_errors.append(error)
                    last_error = error
                    continue

                if status == "ok":
                    if not isinstance(payload, dict):
                        raise RuntimeError(
                            "Bond inference worker returned an unexpected "
                            f"success payload type: {type(payload).__name__}"
                        )

                    required_keys = {
                        "smiles",
                        "mapnums",
                        "mol",
                        "charge",
                        "removed_edges",
                    }

                    missing_keys = required_keys - set(payload)

                    if missing_keys:
                        raise RuntimeError(
                            "Bond inference worker success payload is missing "
                            f"keys: {sorted(missing_keys)}"
                        )

                    inferred_mol = payload["mol"]

                    if inferred_mol is None:
                        raise RuntimeError(
                            "Bond inference worker returned mol=None"
                        )

                    if (
                        len(payload["mapnums"])
                        != inferred_mol.GetNumAtoms()
                    ):
                        raise RuntimeError(
                            "Bond inference worker returned an inconsistent "
                            "atom-map list: "
                            f"num_atoms={inferred_mol.GetNumAtoms()}, "
                            f"num_mapnums={len(payload['mapnums'])}"
                        )

                    return payload

                if status == "fail":
                    error = (
                        f"candidate charges {charges}: {payload}"
                    )
                    all_errors.append(error)
                    last_error = error
                    continue

                error = (
                    "Bond inference worker returned an unknown status "
                    f"{status!r} for candidate charges {charges}"
                )
                all_errors.append(error)
                last_error = error

            finally:
                if process.is_alive():
                    process.terminate()
                    process.join()

                process.close()

                queue.close()
                queue.join_thread()

        if all_errors:
            error_summary = "\n".join(
                f"  - {error}"
                for error in all_errors
            )

            raise RuntimeError(
                "Bond inference failed for all candidate charge sets:\n"
                f"{error_summary}"
            )

        raise RuntimeError(
            last_error
            or "Bond inference failed without an error message"
        )
    def attach_coords_and_finalize(mol, mapnums):
        """
        Restore original component order and attach unwrapped coordinates.
        """

        if mol is None:
            raise RuntimeError(
                "Cannot finalize a None RDKit molecule"
            )

        n_atoms = int(mol.GetNumAtoms())

        if n_atoms != len(comp):
            raise RuntimeError(
                "Explicit-H molecule atom count does not match the original "
                f"component: RDKit atoms={n_atoms}, "
                f"component atoms={len(comp)}"
            )

        expected_order = list(range(1, len(comp) + 1))
        expected_identities = set(expected_order)

        isotope_identities = [
            int(atom.GetIsotope())
            for atom in mol.GetAtoms()
        ]

        if len(set(isotope_identities)) != n_atoms:
            duplicates = sorted(
                identity
                for identity in set(isotope_identities)
                if isotope_identities.count(identity) > 1
            )
            raise RuntimeError(
                "Duplicate temporary isotope identities detected: "
                f"{duplicates[:20]}"
            )

        actual_identities = set(isotope_identities)

        if actual_identities != expected_identities:
            missing = sorted(
                expected_identities - actual_identities
            )
            unexpected = sorted(
                actual_identities - expected_identities
            )
            raise RuntimeError(
                "Temporary isotope identities do not cover the original "
                f"component. Missing: {missing[:20]}, "
                f"unexpected: {unexpected[:20]}"
            )

        for atom in mol.GetAtoms():
            identity = int(atom.GetIsotope())

            if identity <= 0:
                raise RuntimeError(
                    f"Atom {atom.GetIdx()} has no preserved identity isotope"
                )

            atom.SetAtomMapNum(identity)

        order = sorted(
            range(n_atoms),
            key=lambda rd_idx: int(
                mol.GetAtomWithIdx(int(rd_idx)).GetIsotope()
            ),
        )

        mol = Chem.RenumberAtoms(
            mol,
            [int(i) for i in order],
        )

        ordered_identities = [
            int(atom.GetIsotope())
            for atom in mol.GetAtoms()
        ]

        if ordered_identities != expected_order:
            raise RuntimeError(
                "RDKit molecule could not be restored to original component "
                f"order. Obtained identities: {ordered_identities[:20]}"
            )

        conf = Chem.Conformer(n_atoms)

        for rd_idx, atom in enumerate(mol.GetAtoms()):
            identity = int(atom.GetIsotope())
            local_idx = identity - 1

            if not 0 <= local_idx < len(coords_unwrapped_full):
                raise RuntimeError(
                    f"Invalid identity {identity} on RDKit atom {rd_idx}; "
                    f"component size is {len(coords_unwrapped_full)}"
                )

            pos = coords_unwrapped_full[local_idx]

            conf.SetAtomPosition(
                int(rd_idx),
                tuple(float(x) for x in pos),
            )

            atom.SetDoubleProp("x", float(pos[0]))
            atom.SetDoubleProp("y", float(pos[1]))
            atom.SetDoubleProp("z", float(pos[2]))
            atom.SetAtomMapNum(identity)
            atom.SetIsotope(0)

        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=True)

        final_mapnums = [
            int(atom.GetAtomMapNum())
            for atom in mol.GetAtoms()
        ]

        if final_mapnums != expected_order:
            raise RuntimeError(
                "Atom-map numbers do not match original component order after "
                f"finalization. Obtained: {final_mapnums[:20]}"
            )

        smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
            allHsExplicit=True,
        )

        return smiles, mol, final_mapnums

    try:
        mol_base = build_base_mol()
        payload = run_worker(mol_base)

        smiles = payload["smiles"]
        mapnums = payload["mapnums"]
        mol = payload["mol"]
        successful_charge = payload["charge"]
        removed_edges = payload["removed_edges"]

        return attach_coords_and_finalize(mol, mapnums,)

    except Exception as exc:
        raise RuntimeError(
            "Could not infer linker chemistry using the explicit-H method. "
            f"Error: {exc}"
        ) from exc
  

def merge_explicit_hydrogens_into_parent_groups(
    mol,
    rdkit_to_structure,
    fg_groups_global,
):
    """
    Move each removable explicit H atom into the partition group of its
    directly bonded heavy atom.

    The RDKit molecule contains explicit H atoms and inferred H-heavy bonds.
    Non-removable explicit H atoms already present in the processed-linker
    partition keep their own motif rows.  No spatial reconstruction,
    canonical-SMILES matching, or global connectivity graph is used.
    """

    groups = {
        str(name): sorted(set(int(i) for i in atoms))
        for name, atoms in fg_groups_global.items()
    }

    structure_to_group = {}

    for group_name, structure_atoms in groups.items():
        for structure_idx in structure_atoms:
            if structure_idx in structure_to_group:
                raise LinkerChemistryError(
                    f"Structure atom {structure_idx} occurs in multiple "
                    "partition groups before H reassignment"
                )

            structure_to_group[structure_idx] = group_name

    hydrogen_assignments = []

    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "H":
            continue

        h_rd_idx = int(atom.GetIdx())
        h_structure_idx = rdkit_to_structure[h_rd_idx]

        # A non-removable explicit H can legitimately survive RDKit's default
        # SMILES parse and therefore have its own row in processed_linker_map.
        # It is already represented in the partition and must not be moved to
        # another row.  Only H atoms absent from the encoder graph are merged
        # into the motif of their heavy-atom parent.
        if h_structure_idx in structure_to_group:
            continue

        heavy_neighbors = [
            neighbor
            for neighbor in atom.GetNeighbors()
            if neighbor.GetSymbol() != "H"
        ]

        if len(heavy_neighbors) != 1:
            raise LinkerChemistryError(
                f"Explicit H atom {h_structure_idx} has "
                f"{len(heavy_neighbors)} heavy-atom neighbours; expected 1"
            )

        parent_rd_idx = int(heavy_neighbors[0].GetIdx())

        if parent_rd_idx not in rdkit_to_structure:
            raise LinkerChemistryError(
                f"Parent of H atom {h_structure_idx} has no structure mapping"
            )

        parent_structure_idx = rdkit_to_structure[parent_rd_idx]

        if parent_structure_idx not in structure_to_group:
            raise LinkerChemistryError(
                f"Heavy-atom parent {parent_structure_idx} of H atom "
                f"{h_structure_idx} has no partition group"
            )

        parent_group = structure_to_group[parent_structure_idx]

        hydrogen_assignments.append(
            (
                h_structure_idx,
                parent_group,
            )
        )

    # Remove H atoms from groups created by the generic partition fallback.
    hydrogen_structure_indices = {
        h_idx
        for h_idx, _ in hydrogen_assignments
    }

    cleaned_groups = {}

    for group_name, structure_atoms in groups.items():
        retained = [
            i for i in structure_atoms
            if i not in hydrogen_structure_indices
        ]

        if retained:
            cleaned_groups[group_name] = retained

    for h_structure_idx, parent_group in hydrogen_assignments:
        if parent_group not in cleaned_groups:
            raise LinkerChemistryError(
                f"Parent group {parent_group} disappeared while assigning "
                f"H atom {h_structure_idx}"
            )

        cleaned_groups[parent_group].append(
            h_structure_idx
        )

    for group_name in cleaned_groups:
        cleaned_groups[group_name] = sorted(
            set(cleaned_groups[group_name])
        )

    return cleaned_groups


def canonical_molecule_identity(smiles: str) -> str:
    """Return a map-free canonical isomeric SMILES for strict graph matching."""
    try:
        return canonical_smiles(str(smiles or ""))
    except ValueError as exc:
        raise LinkerChemistryError(
            f"Cannot canonicalize invalid SMILES for partition matching: {smiles!r}"
        ) from exc


def _apply_partition_override(part, source_mol, override):
    """Project an explicitly selected motif partition onto an isomorphic graph.

    This is intentionally opt-in. If the mapping is ambiguous under graph
    symmetry, or the supplied groups are not a complete atom partition, fail
    rather than guessing how source atoms should be labeled.
    """
    target_smiles = str(override.get("standardized_smiles", ""))
    target_mol = Chem.MolFromSmiles(target_smiles, sanitize=True)
    if target_mol is None:
        raise LinkerChemistryError(
            "Partition override has an invalid standardized_smiles"
        )
    for atom in target_mol.GetAtoms():
        atom.SetAtomMapNum(0)

    if source_mol.GetNumAtoms() != target_mol.GetNumAtoms():
        raise LinkerChemistryError(
            "Partition override changes atom count: "
            f"source={source_mol.GetNumAtoms()}, target={target_mol.GetNumAtoms()}"
        )

    matches = target_mol.GetSubstructMatches(
        source_mol,
        uniquify=False,
        useChirality=True,
        maxMatches=4097,
    )
    if not matches:
        raise LinkerChemistryError(
            "Partition override has no full stereochemistry-aware graph mapping"
        )
    if len(matches) > 4096:
        raise LinkerChemistryError(
            "Partition override graph mapping is symmetry-ambiguous beyond "
            "the exhaustive search limit"
        )

    target_groups = override.get("groups")
    if not isinstance(target_groups, dict) or not target_groups:
        raise LinkerChemistryError(
            "Partition override must contain a nonempty groups mapping"
        )
    n_atoms = int(source_mol.GetNumAtoms())
    signatures = {}
    for match in matches:
        mapped_groups = {}
        for name, target_indices in target_groups.items():
            source_indices = []
            for target_index in target_indices:
                target_index = int(target_index)
                if not 0 <= target_index < len(match):
                    raise LinkerChemistryError(
                        f"Partition override group {name!r} contains out-of-range "
                        f"target atom {target_index}"
                    )
                source_indices.append(int(match.index(target_index)))
            mapped_groups[str(name)] = sorted(set(source_indices))

        membership = [0] * n_atoms
        for atoms in mapped_groups.values():
            for atom_index in atoms:
                membership[atom_index] += 1
        if any(count != 1 for count in membership):
            raise LinkerChemistryError(
                "Partition override does not assign every source atom exactly "
                "once"
            )

        signature = tuple(
            (name, tuple(atoms)) for name, atoms in mapped_groups.items()
        )
        signatures.setdefault(signature, mapped_groups)

    if len(signatures) != 1:
        raise LinkerChemistryError(
            "Partition override maps to multiple atom assignments under graph "
            "symmetry; refusing to choose an arbitrary correspondence"
        )
    mapped_groups = next(iter(signatures.values()))

    mapped_bond_groups = {}
    for name, target_indices in override.get("bond_groups", {}).items():
        mapped_candidates = set()
        for match in matches:
            mapped = tuple(sorted(int(match.index(int(i))) for i in target_indices))
            mapped_candidates.add(mapped)
        if len(mapped_candidates) != 1:
            raise LinkerChemistryError(
                f"Partition override bond group {name!r} is symmetry-ambiguous"
            )
        mapped = list(next(iter(mapped_candidates)))
        if len(mapped) != 2:
            raise LinkerChemistryError(
                f"Partition override bond group {name!r} must contain two atoms"
            )
        mapped_bond_groups[str(name)] = mapped

    mapped_anchors = {}
    for name, target_indices in override.get("anchor_atoms", {}).items():
        mapped_candidates = set()
        for match in matches:
            mapped_candidates.add(
                tuple(sorted(int(match.index(int(i))) for i in target_indices))
            )
        if len(mapped_candidates) != 1:
            raise LinkerChemistryError(
                f"Partition override anchor group {name!r} is symmetry-ambiguous"
            )
        mapped_anchors[str(name)] = list(next(iter(mapped_candidates)))

    atom_groups = ["UNASSIGNED"] * n_atoms
    for name, atoms in mapped_groups.items():
        label = re.sub(r"_\d+$", "", str(name))
        for atom_index in atoms:
            atom_groups[atom_index] = label

    part.groups = mapped_groups
    part.bond_groups = mapped_bond_groups
    part.anchor_atoms = mapped_anchors
    part.atom_groups = atom_groups
    return part

def infer_fragment_chemistry(
    structure,
    comp,
    per_mof_timeout_s: float = 90.0,
    global_bond_graph=None,
    partition_overrides=None,
):
    """
    Infer linker chemistry using an explicit-H structure correspondence and
    the exact graph-partition path used by ``process_linker_map``.

    Every structure atom in `comp`, including hydrogen, is represented as an
    explicit RDKit atom. Atom correspondence is preserved using 1-based atom
    map numbers:

        RDKit atom map number - 1
        -> local index in comp
        -> original structure atom index

    Removable explicit H atoms are retained only in the structure-
    correspondence graph.  Non-removable explicit H atoms remain in the
    encoder graph exactly as they do during default RDKit parsing. Motif rows
    are always defined on that standardized processed-linker graph. Canonical
    SMILES are never used as an atom correspondence, and a missing mapping is
    a hard error.
    """

    comp = [int(i) for i in comp]

    if not comp:
        raise LinkerChemistryError(
            "Cannot infer chemistry for an empty linker component"
        )

    try:
        smiles, mol, mapnums = build_chemically_inferred_smiles_and_mol(
            structure=structure,
            comp=comp,
            per_mof_timeout_s=per_mof_timeout_s,
            global_bond_graph=global_bond_graph,
            bond_buffer=1.3,
            candidate_charges=[ 0, -1, -2,  -3,  -4, -5, -6,-7,-8 , 1, 2,3,4 ]

        )
    except Exception as exc:
        raise LinkerChemistryError(
            "Bond/chemistry inference failed for linker component "
            f"of size {len(comp)}: {exc}"
        ) from exc

    if mol is None:
        raise LinkerChemistryError(
            "Explicit-H bond inference returned no RDKit molecule"
        )

    if mol.GetNumAtoms() != len(comp):
        raise LinkerChemistryError(
            "Explicit-H molecule does not contain every linker atom: "
            f"RDKit atoms={mol.GetNumAtoms()}, component atoms={len(comp)}"
        )

    rdkit_mapnums = [
        int(atom.GetAtomMapNum())
        for atom in mol.GetAtoms()
    ]

    if [int(value) for value in mapnums] != rdkit_mapnums:
        raise LinkerChemistryError(
            "Bond inference returned atom-map metadata inconsistent with "
            "the explicit-H RDKit molecule"
        )

    expected_mapnums = set(range(1, len(comp) + 1))

    if set(rdkit_mapnums) != expected_mapnums:
        missing_maps = sorted(
            expected_mapnums - set(rdkit_mapnums)
        )
        unexpected_maps = sorted(
            set(rdkit_mapnums) - expected_mapnums
        )

        raise LinkerChemistryError(
            "Explicit-H atom maps do not cover the original component. "
            f"Missing maps: {missing_maps[:20]}, "
            f"unexpected maps: {unexpected_maps[:20]}"
        )

    if len(rdkit_mapnums) != len(set(rdkit_mapnums)):
        raise LinkerChemistryError(
            "Duplicate atom-map numbers detected in explicit-H molecule"
        )

    rdkit_to_structure = {}
    explicit_index_by_map_number = {}

    for atom in mol.GetAtoms():
        rd_idx = int(atom.GetIdx())
        map_num = int(atom.GetAtomMapNum())
        local_idx = map_num - 1

        if not 0 <= local_idx < len(comp):
            raise LinkerChemistryError(
                f"Invalid atom-map number {map_num} on RDKit atom {rd_idx}"
            )

        rdkit_to_structure[rd_idx] = int(comp[local_idx])
        explicit_index_by_map_number[map_num] = rd_idx

    # Reproduce the exact graph-construction step used by process_linker_map:
    # serialize the explicit-H inferred molecule, then parse it with RDKit's
    # default H-removal behaviour.  Most explicit H atoms disappear, while
    # chemically non-removable H atoms remain.  This distinction is essential
    # because retained H atoms have real rows in processed_linker_map.
    try:
        encoder_input_mol = Chem.MolFromSmiles(
            smiles,
            sanitize=True,
        )
    except Exception as exc:
        raise LinkerChemistryError(
            f"Could not construct the processed-linker input graph: {exc}"
        ) from exc

    if encoder_input_mol is None or encoder_input_mol.GetNumAtoms() == 0:
        raise LinkerChemistryError(
            "Explicit-H linker produced an empty processed-linker input graph"
        )

    encoder_input_mapnums = [
        int(atom.GetAtomMapNum())
        for atom in encoder_input_mol.GetAtoms()
    ]

    if (
        0 in encoder_input_mapnums
        or len(encoder_input_mapnums) != len(set(encoder_input_mapnums))
        or not set(encoder_input_mapnums).issubset(set(rdkit_mapnums))
    ):
        raise LinkerChemistryError(
            "Default processed-linker parsing did not preserve a unique "
            "map-number correspondence to the explicit-H molecule"
        )

    try:
        std_mol, std_smiles, encoder_input_to_std = standardize_mol_with_mapping(
            encoder_input_mol
        )

        if (
            std_mol is None
            or std_smiles is None
            or encoder_input_to_std is None
        ):
            raise LinkerStandardizationError(
                "Standardization returned an incomplete result"
            )

    except Exception as exc:
        raise LinkerChemistryError(
            f"Processed-linker graph standardization failed for {smiles}: {exc}"
        ) from exc

    expected_encoder_input_indices = set(range(encoder_input_mol.GetNumAtoms()))
    if set(map(int, encoder_input_to_std)) != expected_encoder_input_indices:
        missing = sorted(
            expected_encoder_input_indices
            - set(map(int, encoder_input_to_std))
        )
        raise LinkerChemistryError(
            "Processed-linker standardization lost atom correspondence. "
            f"Missing input graph indices: {missing[:20]}"
        )

    graph_to_encoder_input = {
        int(graph_index): int(input_index)
        for input_index, graph_index in encoder_input_to_std.items()
    }
    expected_graph_indices = set(range(std_mol.GetNumAtoms()))
    if set(graph_to_encoder_input) != expected_graph_indices:
        missing = sorted(
            expected_graph_indices - set(graph_to_encoder_input)
        )
        raise LinkerChemistryError(
            "Processed-linker standardization produced an incomplete inverse "
            f"correspondence. Missing graph indices: {missing[:20]}"
        )

    # Retain the historical return-field name, but make its semantics strict:
    # retained explicit RDKit atom index -> standardized encoder-graph index.
    orig_to_std = {}
    encoder_input_index_by_map_number = {
        int(atom.GetAtomMapNum()): int(atom.GetIdx())
        for atom in encoder_input_mol.GetAtoms()
    }
    for map_num, explicit_index in explicit_index_by_map_number.items():
        if map_num not in encoder_input_index_by_map_number:
            continue
        input_index = encoder_input_index_by_map_number[map_num]
        if input_index not in encoder_input_to_std:
            raise LinkerChemistryError(
                f"Encoder input atom {input_index} has no standardized graph index"
            )
        orig_to_std[int(explicit_index)] = int(
            encoder_input_to_std[input_index]
        )

    try:
        part = partition_molecule_into_groups(
            mol=std_mol,
            original_smiles=smiles,
            standardized_smiles=std_smiles,
            mol_id=-1,
        )
    except Exception as exc:
        raise LinkerChemistryError(
            "Functional-group partitioning failed for processed-linker graph "
            f"{smiles}: {exc}"
        ) from exc

    if part is None:
        raise LinkerChemistryError(
            f"Functional-group partitioning returned None for linker {smiles}"
        )

    if partition_overrides:
        identity = canonical_molecule_identity(std_smiles)
        override = partition_overrides.get(identity)
        if override is not None:
            part = _apply_partition_override(part, std_mol, override)

    fg_groups_global = {}

    for group_name, graph_atoms in part.groups.items():
        structure_atoms = []

        for graph_idx in graph_atoms:
            graph_idx = int(graph_idx)
            if graph_idx not in graph_to_encoder_input:
                raise LinkerChemistryError(
                    f"Partition atom {graph_idx} has no encoder-input mapping"
                )
            input_idx = int(graph_to_encoder_input[graph_idx])
            map_num = int(
                encoder_input_mol.GetAtomWithIdx(input_idx).GetAtomMapNum()
            )
            if map_num not in explicit_index_by_map_number:
                raise LinkerChemistryError(
                    f"Partition group {group_name} contains unmapped "
                    f"encoder-input atom with map number {map_num}"
                )
            explicit_idx = int(explicit_index_by_map_number[map_num])
            structure_atoms.append(rdkit_to_structure[explicit_idx])

        structure_atoms = sorted(set(structure_atoms))

        if structure_atoms:
            fg_groups_global[str(group_name)] = structure_atoms

    bond_groups_global = {}
    for group_name, graph_atoms in part.bond_groups.items():
        structure_atoms = []
        for graph_idx in graph_atoms:
            graph_idx = int(graph_idx)
            if graph_idx not in graph_to_encoder_input:
                raise LinkerChemistryError(
                    f"Bond group atom {graph_idx} has no encoder-input mapping"
                )
            input_idx = int(graph_to_encoder_input[graph_idx])
            map_num = int(
                encoder_input_mol.GetAtomWithIdx(input_idx).GetAtomMapNum()
            )
            if map_num not in explicit_index_by_map_number:
                raise LinkerChemistryError(
                    f"Bond group {group_name} contains an unmapped atom"
                )
            explicit_idx = int(explicit_index_by_map_number[map_num])
            structure_atoms.append(rdkit_to_structure[explicit_idx])

        structure_atoms = sorted(set(int(i) for i in structure_atoms))
        if len(structure_atoms) != 2:
            raise LinkerChemistryError(
                f"Bond group {group_name} must map to exactly two structure "
                f"atoms; got {structure_atoms}"
            )
        bond_groups_global[str(group_name)] = structure_atoms

    fg_groups_global = merge_explicit_hydrogens_into_parent_groups(
        mol=mol,
        rdkit_to_structure=rdkit_to_structure,
        fg_groups_global=fg_groups_global,
    )

    atom_membership_count = {
        int(i): 0
        for i in comp
    }

    for atoms in fg_groups_global.values():
        for structure_idx in atoms:
            structure_idx = int(structure_idx)

            if structure_idx not in atom_membership_count:
                raise LinkerChemistryError(
                    "Partition contains an atom outside the linker "
                    f"component: {structure_idx}"
                )

            atom_membership_count[structure_idx] += 1

    missing_atoms = sorted(
        i for i, count in atom_membership_count.items()
        if count == 0
    )

    duplicated_atoms = sorted(
        i for i, count in atom_membership_count.items()
        if count > 1
    )

    if missing_atoms or duplicated_atoms:
        missing_symbols = [
            structure[i].specie.symbol
            for i in missing_atoms
        ]

        duplicated_symbols = [
            structure[i].specie.symbol
            for i in duplicated_atoms
        ]

        raise LinkerChemistryError(
            "Linker partition must contain every atom exactly once. "
            f"Missing atoms: {missing_atoms[:20]}, "
            f"missing symbols: {missing_symbols[:20]}, "
            f"duplicated atoms: {duplicated_atoms[:20]}, "
            f"duplicated symbols: {duplicated_symbols[:20]}"
        )

    explicit_h_count = sum(
        atom.GetSymbol() == "H"
        for atom in mol.GetAtoms()
    )

    structure_h_count = sum(
        structure[i].specie.symbol == "H"
        for i in comp
    )

    if explicit_h_count != structure_h_count:
        raise LinkerChemistryError(
            "Hydrogen count changed during explicit-H inference: "
            f"structure H={structure_h_count}, "
            f"RDKit H={explicit_h_count}"
        )

    return {
        "smiles": smiles,
        "raw_smiles": smiles,
        "standardized_smiles": std_smiles,
        "standardization_failed": False,
        "mol": mol,
        "std_mol": std_mol,
        "orig_to_std": orig_to_std,
        "fg_groups_global": fg_groups_global,
        "bond_groups_global": bond_groups_global,
        "source_motif_id_by_group_name": {
            str(group_name): int(motif_id)
            for motif_id, group_name in enumerate(part.groups)
        },
        "inference_mode": "explicit_h_correspondence_processed_graph_partition",
        "explicit_hydrogen_count": explicit_h_count,
    }

def partition_molecule_into_groups(
    mol: Chem.Mol,
    original_smiles: str,
    standardized_smiles: str,
    mol_id: int,
    merge_charge_variant_motifs: bool = False,
):
    if mol is None:
        return None

    n = mol.GetNumAtoms()

    labels = ["UNASSIGNED"] * n
    assigned = set()
    instance_id_by_atom = [-1] * n
    motif_instances = []

    total_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())


    hydrogen_counts = [
            int(a.GetTotalNumHs())
            for a in mol.GetAtoms()
        ]

    def composition_label(atom_indices):
        symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in atom_indices]
        counts = Counter(symbols)
        return "".join(f"{el}{counts[el]}" for el in sorted(counts))

    def connected_components(atom_indices):
        atom_set = set(atom_indices)
        visited_local = set()
        comps = []

        for start in sorted(atom_set):
            if start in visited_local:
                continue

            stack = [start]
            comp = []

            while stack:
                u = stack.pop()

                if u in visited_local:
                    continue

                visited_local.add(u)
                comp.append(u)

                atom_u = mol.GetAtomWithIdx(u)

                for bond in atom_u.GetBonds():
                    v = bond.GetOtherAtomIdx(u)

                    if v in atom_set and v not in visited_local:
                        stack.append(v)

            comps.append(sorted(comp))

        return comps

    def single_ring_label(atom_indices, aromatic):
        comp_str = composition_label(atom_indices)
        ring_size = len(atom_indices)

        topology = ring_topology_signature(
            mol=mol,
            atom_indices=atom_indices,
            include_formal_charge=not merge_charge_variant_motifs,
        )

        if aromatic:
            return (
                f"aromatic_{ring_size}_"
                f"{comp_str}_{topology}"
            )

        return (
            f"aliphatic_ring_{ring_size}_"
            f"{comp_str}_{topology}"
        )

    def claim_instance(atom_indices, label):
        """Claim one non-overlapping atom-motif instance.

        Instance identity is intentionally distinct from the motif type label.
        Two adjacent carboxylates, ring segments, or carbonyls therefore remain
        separate instances even when they share the same type label.
        """
        atoms = sorted(set(int(idx) for idx in atom_indices))
        if not atoms:
            raise LinkerChemistryError(
                f"Cannot create empty motif instance {label!r}"
            )
        invalid = [idx for idx in atoms if not 0 <= idx < n]
        if invalid:
            raise LinkerChemistryError(
                f"Motif {label!r} contains invalid atom indices {invalid}"
            )
        overlap = [idx for idx in atoms if idx in assigned]
        if overlap:
            return False

        instance_id = len(motif_instances)
        motif_instances.append({
            "label": str(label),
            "atoms": atoms,
        })
        for idx in atoms:
            labels[idx] = str(label)
            assigned.add(idx)
            instance_id_by_atom[idx] = instance_id
        return True

    def assign_ring_label(atom_indices, label):
        if not claim_instance(atom_indices, label):
            overlap = sorted(set(int(i) for i in atom_indices) & assigned)
            raise LinkerChemistryError(
                f"Ring motif {label!r} overlaps atoms {overlap}"
            )



    # Ring detection and ring-system decomposition
    ring_info = mol.GetRingInfo()
    all_rings = [
        sorted(set(int(i) for i in ring))
        for ring in ring_info.AtomRings()
    ]
    ring_sets = [set(ring) for ring in all_rings]
    ring_aromatic = [
        all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        for ring in all_rings
    ]

    # Rings belong to the same system when they share at least one atom.
    ring_adjacency = {
        ring_idx: set()
        for ring_idx in range(len(all_rings))
    }

    for i in range(len(all_rings)):
        for j in range(i + 1, len(all_rings)):
            if ring_sets[i] & ring_sets[j]:
                ring_adjacency[i].add(j)
                ring_adjacency[j].add(i)

    ring_systems = []
    visited_rings = set()

    for start_ring in range(len(all_rings)):
        if start_ring in visited_rings:
            continue

        stack = [start_ring]
        system_ring_indices = []

        while stack:
            ring_idx = stack.pop()

            if ring_idx in visited_rings:
                continue

            visited_rings.add(ring_idx)
            system_ring_indices.append(ring_idx)

            for neighbor_ring in ring_adjacency[ring_idx]:
                if neighbor_ring not in visited_rings:
                    stack.append(neighbor_ring)

        ring_systems.append(sorted(system_ring_indices))

    ring_atoms = set()
    atom_to_ring_system = {}

    for ring_system_id, system_ring_indices in enumerate(ring_systems):
        system_rings = [
            all_rings[ring_idx]
            for ring_idx in system_ring_indices
        ]
        system_aromaticity = [
            ring_aromatic[ring_idx]
            for ring_idx in system_ring_indices
        ]
        system_atoms = sorted({
            atom_idx
            for ring in system_rings
            for atom_idx in ring
        })

        ring_atoms.update(system_atoms)

        for atom_idx in system_atoms:
            atom_to_ring_system[atom_idx] = ring_system_id

        # One isolated ring is one complete motif.
        if len(system_rings) == 1:
            ring = system_rings[0]
            label = single_ring_label(
                ring,
                system_aromaticity[0],
            )
            assign_ring_label(ring, label)
            continue

        ring_edges = set()
        ring_membership_count = Counter()

        for ring in system_rings:
            ring_len = len(ring)

            for atom_idx in ring:
                ring_membership_count[atom_idx] += 1

            for pos, atom_i in enumerate(ring):
                atom_j = ring[(pos + 1) % ring_len]
                ring_edges.add(tuple(sorted((atom_i, atom_j))))

        def ring_edge_components(atom_indices):
            atom_set = set(int(i) for i in atom_indices)
            components = []
            visited_component = set()

            for start_atom in sorted(atom_set):
                if start_atom in visited_component:
                    continue

                stack = [start_atom]
                component = []

                while stack:
                    atom_i = stack.pop()

                    if atom_i in visited_component:
                        continue

                    visited_component.add(atom_i)
                    component.append(atom_i)

                    for atom_j in atom_set:
                        if atom_j in visited_component:
                            continue

                        edge = tuple(sorted((atom_i, atom_j)))

                        if edge in ring_edges:
                            stack.append(atom_j)

                components.append(sorted(component))

            return components

        def bounded_ring_path_segments(atom_indices, max_atoms=6):
            """Split only oversized fused-system paths into small pieces.

            Complete isolated rings are handled before this helper is defined
            and remain intact.  Here, a long remainder between fusion
            interfaces is a path.  It is divided into balanced connected
            pieces so no one-atom tail is created merely by fixed-width
            chunking.  Canonical atom ranks select the direction; an index
            tie-break is used only for graph-symmetric endpoints.
            """
            atoms = sorted(set(int(i) for i in atom_indices))
            if len(atoms) <= max_atoms:
                return [atoms]

            local_adjacency = {idx: [] for idx in atoms}
            for left in atoms:
                for right in atoms:
                    if left >= right:
                        continue
                    if tuple(sorted((left, right))) in ring_edges:
                        local_adjacency[left].append(right)
                        local_adjacency[right].append(left)

            endpoints = sorted(
                idx for idx, neighbors in local_adjacency.items()
                if len(neighbors) == 1
            )
            edge_count = sum(map(len, local_adjacency.values())) // 2
            is_simple_path = (
                len(endpoints) == 2
                and edge_count == len(atoms) - 1
                and all(len(neighbors) <= 2 for neighbors in local_adjacency.values())
            )

            if not is_simple_path:
                # Branched/cyclic residuals have no unambiguous non-overlapping
                # path cut.  Singleton motifs are deterministic and preserve
                # the entire connectivity in the motif graph.
                return [[idx] for idx in atoms]

            canonical_ranks = list(
                Chem.CanonicalRankAtoms(
                    mol,
                    breakTies=False,
                    includeChirality=True,
                )
            )
            start = min(
                endpoints,
                key=lambda idx: (
                    int(canonical_ranks[idx]),
                    mol.GetAtomWithIdx(idx).GetAtomicNum(),
                    idx,
                ),
            )

            order = []
            previous = None
            current = start
            while current is not None:
                order.append(current)
                next_atoms = [
                    idx for idx in local_adjacency[current]
                    if idx != previous
                ]
                previous, current = (
                    current,
                    next_atoms[0] if next_atoms else None,
                )

            if len(order) != len(atoms):
                raise LinkerChemistryError(
                    "Failed to traverse an oversized fused-ring path: "
                    f"atoms={atoms}, order={order}"
                )

            num_chunks = (len(order) + max_atoms - 1) // max_atoms
            base_size, extra = divmod(len(order), num_chunks)
            chunks = []
            offset = 0
            for chunk_index in range(num_chunks):
                chunk_size = base_size + (1 if chunk_index < extra else 0)
                chunks.append(order[offset:offset + chunk_size])
                offset += chunk_size
            return chunks

        aromatic_ring_indices = [
            local_idx
            for local_idx, aromatic in enumerate(system_aromaticity)
            if aromatic
        ]

        # In a mixed system with exactly one aromatic ring, keep that complete
        # aromatic ring intact. Shared atoms remain part of the aromatic ring;
        # only the additional nonaromatic atoms become aliphatic segments.
        if len(aromatic_ring_indices) == 1:
            aromatic_ring = system_rings[aromatic_ring_indices[0]]
            aromatic_ring_set = set(aromatic_ring)

            aromatic_label = single_ring_label(
                aromatic_ring,
                aromatic=True,
            )
            assign_ring_label(
                aromatic_ring,
                aromatic_label,
            )

            remaining_atoms = sorted(
                set(system_atoms) - aromatic_ring_set
            )

            remaining_by_membership = defaultdict(list)
            for atom_idx in remaining_atoms:
                membership_signature = tuple(
                    local_ring_idx
                    for local_ring_idx, ring in enumerate(system_rings)
                    if atom_idx in ring
                    and local_ring_idx != aromatic_ring_indices[0]
                )
                remaining_by_membership[membership_signature].append(atom_idx)

            for membership_signature in sorted(remaining_by_membership):
                signature_atoms = remaining_by_membership[
                    membership_signature
                ]
                for raw_segment in ring_edge_components(signature_atoms):
                    for segment in bounded_ring_path_segments(raw_segment):
                        comp_str = composition_label(segment)
                        label = (
                            f"aliphatic_segment_{len(segment)}_{comp_str}"
                        )
                        assign_ring_label(segment, label)

            continue

        # Fully aliphatic fused systems and systems with multiple overlapping
        # aromatic rings cannot retain every constituent ring as a disjoint
        # atom group. Split them into shared junctions and ring-edge segments.
        junction_atoms = sorted(
            atom_idx
            for atom_idx in system_atoms
            if ring_membership_count[atom_idx] > 1
        )
        segment_atoms = sorted(
            atom_idx
            for atom_idx in system_atoms
            if ring_membership_count[atom_idx] == 1
        )

        # Do not merge every adjacent shared-ring atom into one potentially
        # enormous junction.  A fusion interface is defined by the exact set
        # of rings sharing its atoms.  Adjacent interfaces with different ring
        # memberships remain separate motif instances.
        junction_atoms_by_membership = defaultdict(list)
        for atom_idx in junction_atoms:
            membership_signature = tuple(
                local_ring_idx
                for local_ring_idx, ring in enumerate(system_rings)
                if atom_idx in ring
            )
            junction_atoms_by_membership[membership_signature].append(atom_idx)

        for membership_signature in sorted(junction_atoms_by_membership):
            signature_atoms = junction_atoms_by_membership[
                membership_signature
            ]
            for raw_junction in ring_edge_components(signature_atoms):
                for junction_component in bounded_ring_path_segments(
                    raw_junction
                ):
                    comp_str = composition_label(junction_component)
                    label = (
                        f"fused_junction_{len(junction_component)}_{comp_str}"
                    )
                    assign_ring_label(junction_component, label)

        # Apply the same interface rule to non-junction ring segments.  Atoms
        # that belong exclusively to different rings must not collapse into a
        # single large segment merely because those ring paths touch.
        segment_atoms_by_membership = defaultdict(list)
        for atom_idx in segment_atoms:
            membership_signature = tuple(
                local_ring_idx
                for local_ring_idx, ring in enumerate(system_rings)
                if atom_idx in ring
            )
            segment_atoms_by_membership[membership_signature].append(atom_idx)

        for membership_signature in sorted(segment_atoms_by_membership):
            signature_atoms = segment_atoms_by_membership[
                membership_signature
            ]
            for raw_segment in ring_edge_components(signature_atoms):
                for segment in bounded_ring_path_segments(raw_segment):
                    touching_aromaticity = [
                        system_aromaticity[local_ring_idx]
                        for local_ring_idx in membership_signature
                    ]
                    comp_str = composition_label(segment)

                    if touching_aromaticity and all(touching_aromaticity):
                        label = f"aromatic_segment_{len(segment)}_{comp_str}"
                    elif touching_aromaticity and not any(touching_aromaticity):
                        label = f"aliphatic_segment_{len(segment)}_{comp_str}"
                    else:
                        label = f"mixed_ring_segment_{len(segment)}_{comp_str}"

                    assign_ring_label(segment, label)

    # Functional-group candidate detection
    groups = []
    group_labels = []
    functional_priority = {
        "nitro": 120,
        "nitrate": 120,
        "nitrile": 118,
        "imine": 116,
        "carboxylate": 115,
        "carboxylic_acid": 115,
        "ester_like": 115,
        "sulfonate": 114,
        "sulfonic_acid": 114,
        "sulfate": 114,
        "phosphonate": 114,
        "phosphonic_acid": 114,
        "phosphate": 114,
        "amide": 112,
        "sulfone": 108,
        "sulfoxide": 108,
        "phosphine_oxide": 108,
        "ketone": 105,
        "aldehyde": 105,
        "carbonyl": 105,
        "primary_amine": 72,
        "secondary_amine": 72,
        "tertiary_amine": 72,
        "ammonium": 72,
        "alcohol": 70,
        "ether": 70,
        "thiol": 70,
        "thioether": 70,
        "alkene": 55,
        "alkyne": 55,
        "cumulene_carbon": 50,
        "polyyne_carbon": 50,
        "unsaturated_chain_carbon": 50,
    }

    # Every C=C and C#C bond is retained as an individual, possibly
    # overlapping bond-centred motif.  Atom-centred encoder motifs remain a
    # strict partition and are assigned below.
    raw_bond_groups = []
    multiple_cc_adjacency = defaultdict(set)
    for bond in sorted(
        mol.GetBonds(),
        key=lambda value: tuple(sorted((
            int(value.GetBeginAtomIdx()),
            int(value.GetEndAtomIdx()),
        ))),
    ):
        left = int(bond.GetBeginAtomIdx())
        right = int(bond.GetEndAtomIdx())
        if (
            mol.GetAtomWithIdx(left).GetSymbol() != "C"
            or mol.GetAtomWithIdx(right).GetSymbol() != "C"
        ):
            continue
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            raw_bond_groups.append(("alkene_bond", [left, right]))
        elif bond.GetBondType() == Chem.BondType.TRIPLE:
            raw_bond_groups.append(("alkyne_bond", [left, right]))
        else:
            continue
        multiple_cc_adjacency[left].add(right)
        multiple_cc_adjacency[right].add(left)

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        sym = atom.GetSymbol()
        nbrs = atom.GetNeighbors()

        # Nitro
        if sym == "N":
            oxy = [n for n in nbrs if n.GetSymbol() == "O"]

            if len(oxy) == 2:
                groups.append([idx] + [o.GetIdx() for o in oxy])
                has_carbon_neighbor = any(
                    neighbor.GetSymbol() == "C" for neighbor in nbrs
                )
                group_labels.append(
                    "nitro" if has_carbon_neighbor else "nitrate"
                )

        # Carbonyl family
        if sym == "C":
            oxy_double = []
            oxy_single = []
            nitrogens = []

            for bond in atom.GetBonds():
                other = bond.GetOtherAtom(atom)

                if other.GetSymbol() == "O":
                    if bond.GetBondType() == Chem.BondType.DOUBLE:
                        oxy_double.append(other)
                    else:
                        oxy_single.append(other)

                if (
                    other.GetSymbol() == "N"
                    and bond.GetBondType() == Chem.BondType.SINGLE
                ):
                    nitrogens.append(other)

            if len(oxy_double) >= 1 and len(oxy_single) >= 1:
                o_idxs = [oxy_double[0].GetIdx(), oxy_single[0].GetIdx()]

                if oxy_single[0].GetFormalCharge() == -1:
                    name = "carboxylate"
                elif oxy_single[0].GetTotalNumHs() == 1:
                    name = "carboxylic_acid"
                else:
                    name = "ester_like"

                groups.append([idx] + o_idxs)
                group_labels.append(name)

            if oxy_double and nitrogens:
                group = [idx, oxy_double[0].GetIdx(), nitrogens[0].GetIdx()]
                groups.append(group)
                group_labels.append("amide")

            if oxy_double and len(nitrogens) == 0 and len(oxy_single) == 0:
                groups.append([idx, oxy_double[0].GetIdx()])
                carbon_single_neighbors = [
                    bond.GetOtherAtom(atom)
                    for bond in atom.GetBonds()
                    if bond.GetOtherAtom(atom).GetSymbol() == "C"
                    and bond.GetBondType() == Chem.BondType.SINGLE
                ]
                if int(atom.GetTotalNumHs()) > 0:
                    carbonyl_label = "aldehyde"
                elif len(carbon_single_neighbors) == 2:
                    carbonyl_label = "ketone"
                else:
                    carbonyl_label = "carbonyl"
                group_labels.append(carbonyl_label)

        # Nitrile / imine
        if sym == "C":
            for bond in atom.GetBonds():
                other = bond.GetOtherAtom(atom)

                if other.GetSymbol() == "N":
                    if bond.GetBondType() == Chem.BondType.TRIPLE:
                        groups.append([idx, other.GetIdx()])
                        group_labels.append("nitrile")

                    elif bond.GetBondType() == Chem.BondType.DOUBLE:
                        groups.append([idx, other.GetIdx()])
                        group_labels.append("imine")

        # Alcohol / ether
        if sym == "O":
            carbons = [
                n for n in nbrs
                if n.GetSymbol() == "C"
                and mol.GetBondBetweenAtoms(idx, n.GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
            ]

            if len(carbons) == 1:
                if atom.GetTotalNumHs() == 1:
                    # The carbon is chemical context, not motif ownership.
                    # This preserves an aromatic ring in phenol while keeping
                    # its oxygen as a separate alcohol motif.
                    groups.append([idx])
                    group_labels.append("alcohol")

            elif len(carbons) == 2 and atom.GetTotalNumHs() == 0:
                groups.append([idx])
                group_labels.append("ether")

        # Amines
        if sym == "N":
            carbon_neighbors = [
                n for n in nbrs
                if n.GetSymbol() == "C"
                and mol.GetBondBetweenAtoms(idx, n.GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
            ]
            has_multiple_bond = any(
                bond.GetBondType() in {
                    Chem.BondType.DOUBLE,
                    Chem.BondType.TRIPLE,
                }
                for bond in atom.GetBonds()
            )
            attached_to_carbonyl = any(
                any(
                    carbon_bond.GetBondType() == Chem.BondType.DOUBLE
                    and carbon_bond.GetOtherAtom(carbon).GetSymbol() == "O"
                    for carbon_bond in carbon.GetBonds()
                )
                for carbon in carbon_neighbors
            )
            n_hydrogens = int(atom.GetTotalNumHs())

            if (
                atom.GetFormalCharge() == 0
                and not has_multiple_bond
                and not attached_to_carbonyl
            ):
                if len(carbon_neighbors) == 1 and n_hydrogens == 2:
                    groups.append([idx])
                    group_labels.append("primary_amine")
                elif len(carbon_neighbors) == 2 and n_hydrogens == 1:
                    groups.append([idx])
                    group_labels.append("secondary_amine")
                elif len(carbon_neighbors) == 3 and n_hydrogens == 0:
                    groups.append([idx])
                    group_labels.append("tertiary_amine")
            elif atom.GetFormalCharge() > 0 and not has_multiple_bond:
                groups.append([idx])
                group_labels.append("ammonium")

        # Thiol / thioether
        if sym == "S":
            carbons = [
                n for n in nbrs
                if n.GetSymbol() == "C"
                and mol.GetBondBetweenAtoms(idx, n.GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
            ]
            oxygen_neighbors = [
                n for n in nbrs if n.GetSymbol() == "O"
            ]

            if (
                not oxygen_neighbors
                and len(carbons) == 1
                and atom.GetTotalNumHs() == 1
            ):
                groups.append([idx])
                group_labels.append("thiol")

            elif (
                not oxygen_neighbors
                and len(carbons) == 2
                and atom.GetTotalNumHs() == 0
            ):
                groups.append([idx])
                group_labels.append("thioether")

        # Halogens
        if sym in ["F", "Cl", "Br", "I"]:
            if nbrs:
                groups.append([idx])
                group_labels.append(sym)

        # Phosphorus oxidation groups
        if sym == "P":
            oxy_double = []
            oxy_single = []
            carbons = []

            for bond in atom.GetBonds():
                other = bond.GetOtherAtom(atom)

                if other.GetSymbol() == "O":
                    if bond.GetBondType() == Chem.BondType.DOUBLE:
                        oxy_double.append(other)
                    else:
                        oxy_single.append(other)

                if other.GetSymbol() == "C":
                    carbons.append(other)

            all_oxygen = sorted(
                oxy_double + oxy_single,
                key=lambda value: int(value.GetIdx()),
            )

            if oxy_single:
                if not carbons:
                    name = "phosphate"
                elif any(o.GetFormalCharge() == -1 for o in oxy_single):
                    name = "phosphonate"
                elif any(int(o.GetTotalNumHs()) == 1 for o in oxy_single):
                    name = "phosphonic_acid"
                else:
                    name = "phosphorus_oxo"

                groups.append(
                    [idx] + [o.GetIdx() for o in all_oxygen]
                )
                group_labels.append(name)

            elif oxy_double and carbons:
                groups.append(
                    [idx] + [o.GetIdx() for o in oxy_double]
                )
                group_labels.append("phosphine_oxide")

        # Sulfur oxidation groups
        if sym == "S":
            oxy_double = []
            oxy_single = []
            carbons = []

            for bond in atom.GetBonds():
                other = bond.GetOtherAtom(atom)

                if other.GetSymbol() == "O":
                    if bond.GetBondType() == Chem.BondType.DOUBLE:
                        oxy_double.append(other)
                    else:
                        oxy_single.append(other)

                if other.GetSymbol() == "C":
                    carbons.append(other)

            all_oxygen = sorted(
                oxy_double + oxy_single,
                key=lambda value: int(value.GetIdx()),
            )

            if len(all_oxygen) >= 3:
                if not carbons:
                    name = "sulfate"
                elif any(o.GetFormalCharge() == -1 for o in oxy_single):
                    name = "sulfonate"
                elif any(int(o.GetTotalNumHs()) == 1 for o in oxy_single):
                    name = "sulfonic_acid"
                else:
                    name = "sulfur_oxo"
                groups.append(
                    [idx] + [o.GetIdx() for o in all_oxygen]
                )
                group_labels.append(name)

            elif len(oxy_double) >= 2:
                groups.append(
                    [idx] + [o.GetIdx() for o in oxy_double[:2]]
                )
                group_labels.append("sulfone")

            elif len(oxy_double) == 1:
                groups.append([idx, oxy_double[0].GetIdx()])
                group_labels.append("sulfoxide")

    # Convert each connected C=C/C#C system into atom-partition candidates.
    # A single isolated bond remains a two-atom alkene/alkyne motif.  A chain
    # with overlapping bonds uses one-atom motifs while every bond remains
    # explicit in bond_groups below.
    visited_multiple_atoms = set()
    for start in sorted(multiple_cc_adjacency):
        if start in visited_multiple_atoms:
            continue
        stack = [start]
        component = []
        component_edges = set()
        while stack:
            current = stack.pop()
            if current in visited_multiple_atoms:
                continue
            visited_multiple_atoms.add(current)
            component.append(current)
            for neighbor in multiple_cc_adjacency[current]:
                component_edges.add(tuple(sorted((current, neighbor))))
                if neighbor not in visited_multiple_atoms:
                    stack.append(neighbor)

        component = sorted(component)
        component_edges = sorted(component_edges)
        edge_types = {
            mol.GetBondBetweenAtoms(i, j).GetBondType()
            for i, j in component_edges
        }
        if len(component) == 2 and len(component_edges) == 1:
            label = (
                "alkene"
                if edge_types == {Chem.BondType.DOUBLE}
                else "alkyne"
            )
            groups.append(component)
            group_labels.append(label)
        else:
            if edge_types == {Chem.BondType.DOUBLE}:
                label = "cumulene_carbon"
            elif edge_types == {Chem.BondType.TRIPLE}:
                label = "polyyne_carbon"
            else:
                label = "unsaturated_chain_carbon"
            for atom_idx in component:
                groups.append([atom_idx])
                group_labels.append(label)

    # Assign detected functional groups by explicit chemical priority.  The
    # stable atom tuple tie-break makes assignment independent of SMILES atom
    # traversal order.
    candidates = sorted(
        zip(groups, group_labels),
        key=lambda value: (
            -functional_priority.get(value[1], 60),
            tuple(sorted(set(int(i) for i in value[0]))),
            value[1],
        ),
    )
    seen_candidates = set()
    for group_atoms, group_name in candidates:
        group_atoms = sorted(set(int(i) for i in group_atoms))
        candidate_key = (group_name, tuple(group_atoms))
        if candidate_key in seen_candidates:
            continue
        seen_candidates.add(candidate_key)
        claim_instance(group_atoms, group_name)

    # Split plain saturated aliphatic carbons into single-atom alkyl motifs
    for atom in mol.GetAtoms():
        i = atom.GetIdx()

        if labels[i] != "UNASSIGNED":
            continue
        if atom.GetSymbol() != "C":
            continue
        if atom.GetIsAromatic():
            continue
        if atom.IsInRing():
            continue

        claim_instance([i], "alkyl")

    # Fallback for all other still-unassigned atoms
    for i in range(n):
        if labels[i] != "UNASSIGNED":
            continue

        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol()

        if atom.GetIsAromatic():
            fallback_label = f"aromatic_{sym}"
        else:
            fallback_label = sym

        claim_instance([i], fallback_label)

    # Connectivity graph
    adj = {i: [] for i in range(n)}

    for bond in mol.GetBonds():
        i = int(bond.GetBeginAtomIdx())
        j = int(bond.GetEndAtomIdx())

        adj[i].append(j)
        adj[j].append(i)

    # Group connected atoms with identical labels. Ring atoms are additionally
    # constrained to remain inside their original ring system. Alkene and
    # alkyne instances are connected only through their defining multiple bond.
    visited = set()
    grouped = {}

    for i in range(n):
        if i in visited:
            continue

        label = labels[i]
        stack = [i]
        comp_atoms = []

        while stack:
            u = stack.pop()

            if u in visited:
                continue

            visited.add(u)
            comp_atoms.append(u)

            for v in adj[u]:
                if v in visited:
                    continue

                if labels[v] != label:
                    continue

                # Motif type equality does not imply motif-instance equality.
                # This prevents adjacent carboxylates, carbonyls, ring
                # interfaces, or singleton functional cores from merging.
                if instance_id_by_atom[v] != instance_id_by_atom[u]:
                    continue

                bond = mol.GetBondBetweenAtoms(int(u), int(v))

                if bond is None:
                    continue

                if (
                    label == "alkene"
                    and bond.GetBondType() != Chem.BondType.DOUBLE
                ):
                    continue

                if (
                    label == "alkyne"
                    and bond.GetBondType() != Chem.BondType.TRIPLE
                ):
                    continue

                ring_system_u = atom_to_ring_system.get(u)
                ring_system_v = atom_to_ring_system.get(v)

                if (
                    ring_system_u is not None
                    or ring_system_v is not None
                ):
                    if ring_system_u != ring_system_v:
                        continue

                stack.append(v)

        grouped.setdefault(label, []).append(sorted(comp_atoms))

    final_groups = {}

    for label, comps in grouped.items():
        comps = sorted(
            comps,
            key=lambda atoms: (
                atoms[0],
                len(atoms),
            ),
        )

        if len(comps) == 1:
            final_groups[label] = comps[0]
        else:
            for instance_idx, comp_atoms in enumerate(comps, start=1):
                final_groups[f"{label}_{instance_idx}"] = comp_atoms

    bond_groups = {}
    bond_label_counts = Counter(label for label, _ in raw_bond_groups)
    bond_label_seen = Counter()
    for label, atom_pair in raw_bond_groups:
        bond_label_seen[label] += 1
        if bond_label_counts[label] == 1:
            group_name = label
        else:
            group_name = f"{label}_{bond_label_seen[label]}"
        bond_groups[group_name] = sorted(set(int(i) for i in atom_pair))

    atom_membership = Counter(
        int(atom_idx)
        for atom_indices in final_groups.values()
        for atom_idx in atom_indices
    )
    missing_atoms = [idx for idx in range(n) if atom_membership[idx] == 0]
    duplicate_atoms = [idx for idx in range(n) if atom_membership[idx] != 1]
    if missing_atoms or duplicate_atoms:
        raise LinkerChemistryError(
            "Atom motif partition must contain each atom exactly once. "
            f"Missing={missing_atoms[:20]}, nonunique={duplicate_atoms[:20]}"
        )

    # Anchor atoms
    anchor_atoms = {k: [] for k in final_groups}

    atom_to_group = {}

    for name, atoms in final_groups.items():
        for a in atoms:
            atom_to_group[a] = name

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        gi = atom_to_group.get(i)
        gj = atom_to_group.get(j)

        if gi != gj:
            if gi:
                anchor_atoms[gi].append(i)
            if gj:
                anchor_atoms[gj].append(j)

    for k in anchor_atoms:
        anchor_atoms[k] = sorted(set(anchor_atoms[k]))

    return MoleculePartition(
        id=mol_id,
        original_smiles=original_smiles,
        standardized_smiles=standardized_smiles,
        num_atoms=n,
        atom_groups=labels,
        groups=final_groups,
        bond_groups=bond_groups,
        anchor_atoms=anchor_atoms,
        hydrogen_counts=hydrogen_counts,
        total_charge=total_charge,
    )

def process_linker_map(
    input_json: str,
    output_json: str,
    merge_charge_variant_motifs: bool = False,
):
    with open(input_json) as f:
        linker_map = json.load(f)

    results = []
    skipped = 0

    for raw_smiles, mol_id in linker_map.items():
        try:
            # Default RDKit parsing removes explicit H atoms from the graph
            # but preserves them as attached-H information on heavy atoms.
            mol = Chem.MolFromSmiles(
                raw_smiles,
                sanitize=True,
            )

            if mol is None:
                print(
                    f"Skipping linker id={mol_id}: "
                    f"could not parse SMILES {raw_smiles}"
                )
                skipped += 1
                continue

            mol.UpdatePropertyCache(strict=False)

            (
                std_mol,
                std_smiles,
                orig_to_std,
            ) = standardize_mol_with_mapping(mol)

            if (
                std_mol is None
                or std_smiles is None
                or orig_to_std is None
            ):
                print(
                    f"Skipping linker id={mol_id}: "
                    "standardization failed"
                )
                skipped += 1
                continue

            std_mol.UpdatePropertyCache(strict=False)

            part = partition_molecule_into_groups(
                mol=std_mol,
                original_smiles=raw_smiles,
                standardized_smiles=std_smiles,
                mol_id=int(mol_id),
                merge_charge_variant_motifs=merge_charge_variant_motifs,
            )

            if part is not None:
                record = asdict(part)
                graph_to_original = {
                    int(graph_index): int(original_index)
                    for original_index, graph_index in orig_to_std.items()
                }
                source_maps = []
                for graph_index in range(std_mol.GetNumAtoms()):
                    original_index = graph_to_original.get(graph_index)
                    source_maps.append(
                        int(mol.GetAtomWithIdx(original_index).GetAtomMapNum())
                        if original_index is not None
                        else 0
                    )
                record["source_atom_map_number_by_atom_index"] = source_maps
                record["graph_atom_order"] = "parsed_standardized_smiles"
                record["processed_linker_schema_version"] = 3
                record["partition_scheme_id"] = (
                    "functional_core_instances_and_bond_groups_v3"
                )
                record["motif_label_policy"] = (
                    "charge_agnostic_ring_topology_v1"
                    if merge_charge_variant_motifs
                    else "charge_sensitive_ring_topology_v1"
                )
                results.append(record)

        except Exception as exc:
            print(
                f"Skipping linker id={mol_id}: "
                f"{type(exc).__name__}: {exc}; "
                f"SMILES={raw_smiles}"
            )
            skipped += 1

    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Processed molecules: {len(results)}")
    print(f"Skipped: {skipped}")
    print(f"Saved → {output_json}")

    return results

def standardize_mol_with_mapping(
    mol: Chem.Mol,
) -> Tuple[
    Optional[Chem.Mol],
    Optional[str],
    Optional[Dict[int, int]],
]:
    if mol is None:
        return None, None, None

    try:
        mol = Chem.Mol(mol)

        n_before = mol.GetNumAtoms()

        original_mapnums = [
            int(atom.GetAtomMapNum())
            for atom in mol.GetAtoms()
        ]

        for atom in mol.GetAtoms():
            atom.SetIsotope(int(atom.GetIdx()) + 1)

        # Do not select the largest fragment.
        # All disconnected components must remain present.

        reionizer = rdMolStandardize.Reionizer()
        mol = reionizer.reionize(mol)

        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(
            mol,
            cleanIt=True,
            force=True,
        )

        n_after = mol.GetNumAtoms()

        if n_after != n_before:
            raise LinkerStandardizationError(
                "Standardization changed the number of atoms: "
                f"before={n_before}, after={n_after}"
            )

        isotope_to_std = {}

        for atom in mol.GetAtoms():
            identity = int(atom.GetIsotope())

            if identity <= 0:
                raise LinkerStandardizationError(
                    f"Atom {atom.GetIdx()} lost its identity isotope"
                )

            original_idx = identity - 1
            isotope_to_std[original_idx] = int(atom.GetIdx())

            if 0 <= original_idx < len(original_mapnums):
                atom.SetAtomMapNum(
                    original_mapnums[original_idx]
                )

            atom.SetIsotope(0)

        if set(isotope_to_std) != set(range(n_before)):
            raise LinkerStandardizationError(
                "Standardization did not preserve all atom identities"
            )

        # Atom indices stored in ``groups`` must refer to the molecule obtained
        # by reparsing ``standardized_smiles``.  RDKit's canonical SMILES writer
        # is free to change atom order, so returning ``mol`` here while storing
        # a canonical SMILES silently puts the two representations in different
        # index spaces.  Use temporary atom maps only while recovering the
        # correspondence, then return a completely map-free graph/SMILES pair.
        tagged = Chem.Mol(mol)
        for atom in tagged.GetAtoms():
            # An atom-map on a removable explicit H changes RDKit's H-removal
            # behaviour.  Tag heavy atoms only; H correspondence is recovered
            # from the writer order when the round-trip preserves every atom.
            atom.SetAtomMapNum(
                int(atom.GetIdx()) + 1 if atom.GetAtomicNum() != 1 else 0
            )

        tagged_smiles = Chem.MolToSmiles(
            tagged,
            canonical=True,
            isomericSmiles=True,
        )
        tagged_order = [
            int(value)
            for value in re.findall(
                r"\d+",
                tagged.GetProp("_smilesAtomOutputOrder"),
            )
        ]
        graph_mol = Chem.MolFromSmiles(tagged_smiles)
        if graph_mol is None:
            raise LinkerStandardizationError(
                "Could not reparse the standardized tagged SMILES"
            )

        std_to_graph = {}
        if graph_mol.GetNumAtoms() == len(tagged_order):
            # This also recovers retained explicit-H atoms.
            std_to_graph.update(
                {
                    int(old_index): int(graph_index)
                    for graph_index, old_index in enumerate(tagged_order)
                }
            )
        else:
            # Some removable explicit H atoms disappear during SMILES parsing.
            # Heavy-atom temporary maps remain an exact correspondence.
            for graph_atom in graph_mol.GetAtoms():
                identity = int(graph_atom.GetAtomMapNum())
                if identity > 0:
                    std_to_graph[identity - 1] = int(graph_atom.GetIdx())

        for atom in graph_mol.GetAtoms():
            atom.SetAtomMapNum(0)

        std_smiles = Chem.MolToSmiles(
            graph_mol,
            canonical=True,
            isomericSmiles=True,
        )
        graph_order = [
            int(value)
            for value in re.findall(
                r"\d+",
                graph_mol.GetProp("_smilesAtomOutputOrder"),
            )
        ]
        reparsed_mol = Chem.MolFromSmiles(std_smiles)
        if reparsed_mol is None:
            raise LinkerStandardizationError(
                "Could not reparse the map-free standardized SMILES"
            )
        if reparsed_mol.GetNumAtoms() != len(graph_order):
            raise LinkerStandardizationError(
                "Map-free standardized SMILES is not atom-count stable: "
                f"writer={len(graph_order)}, parser={reparsed_mol.GetNumAtoms()}"
            )

        graph_to_reparsed = {
            int(old_index): int(new_index)
            for new_index, old_index in enumerate(graph_order)
        }
        orig_to_reparsed = {
            int(original_index): int(graph_to_reparsed[graph_index])
            for original_index, std_index in isotope_to_std.items()
            if std_index in std_to_graph
            for graph_index in [std_to_graph[std_index]]
            if graph_index in graph_to_reparsed
        }

        return reparsed_mol, std_smiles, orig_to_reparsed

    except Exception as exc:
        raise LinkerStandardizationError(
            f"Mapped standardization failed: {exc}"
        ) from exc
