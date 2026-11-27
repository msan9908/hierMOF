import os
import json
import gzip
import warnings
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from pymatgen.core.structure import Structure
from pymatgen.core.periodic_table import Element
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

from ase import Atoms
import re
from collections import defaultdict, deque

import concurrent.futures
import time
import multiprocessing as mp


def get_cov_like_radius(sym: str) -> float:
    """
    Return a covalent-like radius for element symbol using
    pymatgen’s CovalentRadius.radius dictionary with fallback.
    """
    
    return float(CovalentRadius.radius.get(sym, 0.7))

def prune_terminal_atom_bonds(
    structure,
    graph,
    terminal_symbols=None,
):
    """
    Enforce simple valence caps for terminal atoms.

    This is especially important for generated hMOF structures, where
    distance-based bonding can overconnect H/F/Cl/Br/I and cause RDKit
    valence failures.
    """

    if terminal_symbols is None:
        terminal_symbols = {"H", "F", "Cl", "Br", "I"}

    graph = {
        int(i): sorted(set(int(j) for j in neighs))
        for i, neighs in graph.items()
    }

    def remove_edge(i, j):
        if j in graph.get(i, []):
            graph[i].remove(j)

        if i in graph.get(j, []):
            graph[j].remove(i)

    for i in list(graph.keys()):
        sym_i = structure[i].specie.symbol

        if sym_i not in terminal_symbols:
            continue

        neighs = list(graph.get(i, []))

        if len(neighs) <= 1:
            continue

        heavy_neighs = [
            j for j in neighs
            if structure[j].specie.symbol != "H"
        ]

        candidates = heavy_neighs if heavy_neighs else neighs

        keep = min(
            candidates,
            key=lambda j: (structure.get_distance(i, j), j),
        )

        for j in neighs:
            if j != keep:
                remove_edge(i, j)

    for i in graph:
        graph[i] = sorted(set(graph[i]))

    return graph

def _prune_linker_edges_by_degree(
    structure,
    edges,
    max_degree_by_symbol=None,
):
    """
    Prune chemically implausible linker-internal edges before RDKit inference.

    This is stricter for hMOF generated structures, especially for
    carboxylate/oxide O atoms that are easily overconnected by distance rules.
    """

    if max_degree_by_symbol is None:
        max_degree_by_symbol = {
            "B": 4,
            "C": 4,
            "N": 3,
            "O": 2,
            "F": 1,
            "P": 5,
            "S": 6,
            "Cl": 1,
            "Br": 1,
            "I": 1,
            "H": 1,
        }

    edges = [
        tuple(sorted((int(i), int(j))))
        for i, j in edges
        if int(i) != int(j)
    ]

    keep_edges = set(edges)

    def sym(i):
        return structure[int(i)].specie.symbol

    def dist(i, j):
        return structure.get_distance(int(i), int(j))

    # Remove chemically implausible O-O and H-H bonds.
    for i, j in list(keep_edges):
        si = sym(i)
        sj = sym(j)

        if si == "O" and sj == "O":
            keep_edges.remove((i, j))

        elif si == "H" and sj == "H":
            keep_edges.remove((i, j))

    def build_adj():
        adjacency = {}

        for i, j in keep_edges:
            adjacency.setdefault(i, set()).add(j)
            adjacency.setdefault(j, set()).add(i)

        return adjacency

    # Oxygen-specific pruning.
    adjacency = build_adj()

    for i in sorted(adjacency):
        if sym(i) != "O":
            continue

        neighs = sorted(adjacency.get(i, []))

        if len(neighs) <= 1:
            continue

        preferred = [
            j for j in neighs
            if sym(j) in {"C", "S", "P", "N"}
        ]

        candidates = preferred if preferred else neighs

        keep = min(
            candidates,
            key=lambda j: (dist(i, j), j),
        )

        for j in neighs:
            if j == keep:
                continue

            edge = tuple(sorted((i, j)))

            if edge in keep_edges:
                keep_edges.remove(edge)

    # General degree pruning.
    changed = True

    while changed:
        changed = False
        adjacency = build_adj()

        for i in sorted(adjacency):
            si = sym(i)
            max_degree = max_degree_by_symbol.get(si)

            if max_degree is None:
                continue

            neighs = sorted(adjacency.get(i, []))

            if len(neighs) <= max_degree:
                continue

            ranked = sorted(
                neighs,
                key=lambda j: (dist(i, j), j),
            )

            keep = set(ranked[:max_degree])

            for j in neighs:
                if j in keep:
                    continue

                edge = tuple(sorted((i, j)))

                if edge in keep_edges:
                    keep_edges.remove(edge)
                    changed = True

    return sorted(keep_edges)



    
def build_linker_bond_graph(
    structure,
    labels,
    forbidden_in_linkers,
    bond_buffer: float = 1.3,
    global_bond_graph=None,
):
    labels = list(labels)

    for i, lab in enumerate(labels):
        if (
            lab == "linker"
            and structure[i].specie.symbol in forbidden_in_linkers
        ):
            labels[i] = "node"

    linker_indices = [
        i for i, lab in enumerate(labels)
        if lab == "linker"
    ]

    linker_set = set(linker_indices)

    if global_bond_graph is not None:
        edges = []

        for i in linker_indices:
            i = int(i)

            for j in global_bond_graph.get(i, []):
                j = int(j)

                if j not in linker_set:
                    continue

                if i < j:
                    edges.append((i, j))

        pruned_edges = _prune_linker_edges_by_degree(
            structure=structure,
            edges=edges,
        )

        graph = {
            int(i): []
            for i in linker_indices
        }

        for i, j in pruned_edges:
            i = int(i)
            j = int(j)

            graph[i].append(j)
            graph[j].append(i)

        for i in graph:
            graph[i] = sorted(set(graph[i]))

        return graph, labels

    graph = {
        i: []
        for i in linker_indices
    }

    for ii, i in enumerate(linker_indices):
        ri = get_cov_like_radius(
            structure[i].specie.symbol
        )

        for j in linker_indices[ii + 1:]:
            rj = get_cov_like_radius(
                structure[j].specie.symbol
            )
            d = structure.get_distance(i, j)

            if d <= (ri + rj) * bond_buffer:
                graph[i].append(j)
                graph[j].append(i)

    return graph, labels


def extract_linker_components(
    graph: Dict[int, List[int]]
) -> List[List[int]]:
    """
    Connected components of a linker graph.
    """
    visited = set()
    components: List[List[int]] = []

    for start in graph:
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
            for neigh in graph[u]:
                if neigh not in visited:
                    stack.append(neigh)
        components.append(sorted(comp))
    return components



def build_connectivity_graph(atoms, atom_indices, bond_buffer=1.3):
    """
    Build adjacency list using the same geometry-based
    connectivity as fragment_center_of_mass_unfolded.
    """
    adj = {i: [] for i in atom_indices}

    for ii, i in enumerate(atom_indices):
        ri = get_cov_like_radius(atoms[i].symbol)
        for j in atom_indices[ii+1:]:
            rj = get_cov_like_radius(atoms[j].symbol)
            d = atoms.get_distance(i, j, mic=True)
            if d <= (ri + rj ) * bond_buffer:
                adj[i].append(j)
                adj[j].append(i)

    return adj


def _unwrapped_fragment_positions(
    atoms,
    frag_indices,
    adjacency=None,
    bond_buffer=1.3,
):
    """
    Return consistently unwrapped Cartesian coordinates for selected atoms.

    The supplied adjacency uses global ASE atom indices.

    Each connected component of the selected induced subgraph is first
    unwrapped independently through its molecular bonds. If the selected atoms
    form multiple components, each later component is translated by a lattice
    vector so that its closest atom pair lies in the minimum-image arrangement
    relative to an already placed component.

    This supports fragment definitions whose atoms belong to one logical
    instance but are not directly connected after restricting the complete
    structure graph to the selected atoms.
    """
    frag_indices = [
        int(i)
        for i in frag_indices
    ]

    if not frag_indices:
        return np.empty((0, 3), dtype=float)

    if len(set(frag_indices)) != len(frag_indices):
        raise ValueError(
            "frag_indices contains duplicate atom indices"
        )

    n_atoms = len(atoms)

    invalid = [
        i
        for i in frag_indices
        if i < 0 or i >= n_atoms
    ]

    if invalid:
        raise IndexError(
            f"Invalid fragment atom indices: {invalid}"
        )

    if len(frag_indices) == 1:
        return np.asarray(
            atoms.positions[frag_indices[0]],
            dtype=float,
        )[None, :]

    global_to_local = {
        global_idx: local_idx
        for local_idx, global_idx in enumerate(frag_indices)
    }

    local_adjacency = {
        local_idx: set()
        for local_idx in range(len(frag_indices))
    }

    if adjacency is None:
        for local_i, global_i in enumerate(frag_indices):
            radius_i = float(
                get_cov_like_radius(atoms[global_i].symbol)
            )

            for global_j in frag_indices[local_i + 1:]:
                radius_j = float(
                    get_cov_like_radius(atoms[global_j].symbol)
                )

                distance = float(
                    atoms.get_distance(
                        global_i,
                        global_j,
                        mic=True,
                    )
                )

                cutoff = (
                    radius_i + radius_j
                ) * float(bond_buffer)

                if distance <= cutoff:
                    local_j = global_to_local[global_j]
                    local_adjacency[local_i].add(local_j)
                    local_adjacency[local_j].add(local_i)

    else:
        frag_set = set(frag_indices)

        for global_i in frag_indices:
            local_i = global_to_local[global_i]

            for global_j in adjacency.get(global_i, []):
                global_j = int(global_j)

                if global_j not in frag_set:
                    continue

                if global_j == global_i:
                    continue

                local_j = global_to_local[global_j]

                local_adjacency[local_i].add(local_j)
                local_adjacency[local_j].add(local_i)

    # Identify connected components in the selected induced subgraph.
    components = []
    seen = set()

    for start in range(len(frag_indices)):
        if start in seen:
            continue

        stack = [start]
        component = []

        while stack:
            local_i = stack.pop()

            if local_i in seen:
                continue

            seen.add(local_i)
            component.append(local_i)

            for local_j in local_adjacency[local_i]:
                if local_j not in seen:
                    stack.append(local_j)

        components.append(sorted(component))

    unwrapped = np.zeros(
        (len(frag_indices), 3),
        dtype=float,
    )

    # Unwrap each component independently.
    for component in components:
        component_set = set(component)
        root_local = component[0]
        root_global = frag_indices[root_local]

        unwrapped[root_local] = np.asarray(
            atoms.positions[root_global],
            dtype=float,
        )

        visited_component = {root_local}
        queue = deque([root_local])

        while queue:
            local_i = queue.popleft()
            global_i = frag_indices[local_i]

            for local_j in local_adjacency[local_i]:
                if local_j not in component_set:
                    continue

                if local_j in visited_component:
                    continue

                global_j = frag_indices[local_j]

                displacement = np.asarray(
                    atoms.get_distance(
                        global_i,
                        global_j,
                        mic=True,
                        vector=True,
                    ),
                    dtype=float,
                )

                unwrapped[local_j] = (
                    unwrapped[local_i]
                    + displacement
                )

                visited_component.add(local_j)
                queue.append(local_j)

        if visited_component != component_set:
            raise RuntimeError(
                "Internal error while unwrapping fragment component. "
                f"Expected local atoms {sorted(component_set)}, "
                f"reached {sorted(visited_component)}"
            )

    # Keep the first component fixed. Translate every later component into
    # the nearest periodic image relative to atoms that are already placed.
    placed_local = set(components[0])

    for component in components[1:]:
        best = None

        for local_i in sorted(placed_local):
            global_i = frag_indices[local_i]

            for local_j in component:
                global_j = frag_indices[local_j]

                mic_displacement = np.asarray(
                    atoms.get_distance(
                        global_i,
                        global_j,
                        mic=True,
                        vector=True,
                    ),
                    dtype=float,
                )

                desired_position_j = (
                    unwrapped[local_i]
                    + mic_displacement
                )

                translation = (
                    desired_position_j
                    - unwrapped[local_j]
                )

                distance = float(
                    np.linalg.norm(mic_displacement)
                )

                candidate = (
                    distance,
                    int(local_i),
                    int(local_j),
                    translation,
                )

                if best is None or candidate[:3] < best[:3]:
                    best = candidate

        if best is None:
            raise RuntimeError(
                "Could not align disconnected fragment components"
            )

        translation = np.asarray(
            best[3],
            dtype=float,
        )

        for local_j in component:
            unwrapped[local_j] += translation

        placed_local.update(component)

    return unwrapped
    
def build_global_bond_graph(
    structure,
    bond_buffer: float = 1.3,
    extra_margin: float = 0.05,
    max_h_bond_distance: float = 1.2,
    max_halogen_bond_distance=None,
):
    """
    Build a PBC-aware global bond graph.

    H and halogens are handled separately from ordinary distance-based edges.
    Each such terminal atom is assigned to at most one nearest nonterminal
    parent. This assignment is performed before linker connected components
    are extracted, so terminal atoms cannot be merged into an unrelated linker
    merely because they became isolated in the initial graph.
    """
    if max_halogen_bond_distance is None:
        max_halogen_bond_distance = {
            "F": 1.7,
            "Cl": 2.1,
            "Br": 2.2,
            "I": 2.60,
        }

    terminal_halogens = set(max_halogen_bond_distance)
    n_atoms = len(structure)

    symbols = [
        structure[i].specie.symbol
        for i in range(n_atoms)
    ]

    radii = np.asarray(
        [get_cov_like_radius(symbol) for symbol in symbols],
        dtype=float,
    )

    search_radius = float(
        max(
            2.0 * radii.max() * bond_buffer + extra_margin,
            max_h_bond_distance,
            max(max_halogen_bond_distance.values()),
        )
    )

    graph = {
        i: []
        for i in range(n_atoms)
    }

    center_indices, neighbor_indices, images, distances = (
        structure.get_neighbor_list(
            r=search_radius,
            numerical_tol=1e-8,
            exclude_self=True,
        )
    )

    hydrogen_candidates = {
        i: []
        for i, symbol in enumerate(symbols)
        if symbol == "H"
    }

    halogen_candidates = {
        i: []
        for i, symbol in enumerate(symbols)
        if symbol in terminal_halogens
    }

    seen = set()

    for i, j, distance in zip(center_indices, neighbor_indices, distances,):
        i = int(i)
        j = int(j)
        distance = float(distance)

        if i == j:
            continue

        a, b = sorted((i, j))

        if (a, b) in seen:
            continue

        seen.add((a, b))

        symbol_a = symbols[a]
        symbol_b = symbols[b]

        if symbol_a == "H" or symbol_b == "H":
            hydrogen_idx = a if symbol_a == "H" else b
            parent_idx = b if symbol_a == "H" else a

            if symbols[parent_idx] == "H":
                continue

            if symbols[parent_idx] in terminal_halogens:
                continue

            if distance <= max_h_bond_distance:
                hydrogen_candidates[hydrogen_idx].append(
                    (distance, parent_idx)
                )

            continue

        if symbol_a in terminal_halogens or symbol_b in terminal_halogens:
            halogen_idx = a if symbol_a in terminal_halogens else b
            parent_idx = b if symbol_a in terminal_halogens else a
            halogen_symbol = symbols[halogen_idx]
            parent_symbol = symbols[parent_idx]

            if parent_symbol == "H" or parent_symbol in terminal_halogens:
                continue

            cutoff = float(max_halogen_bond_distance[halogen_symbol])

            if distance <= cutoff:
                halogen_candidates[halogen_idx].append(
                    (distance, parent_idx)
                )

            continue

        pair_buffer = bond_buffer

        if symbol_a == "O" or symbol_b == "O":
            other_symbol = symbol_b if symbol_a == "O" else symbol_a

            if other_symbol not in {"C", "N", "S", "P"}:
                pair_buffer = min(pair_buffer, 1.25)

        cutoff = (radii[a] + radii[b]) * pair_buffer

        if distance <= cutoff:
            graph[a].append(b)
            graph[b].append(a)

    for hydrogen_idx, candidates in hydrogen_candidates.items():
        if not candidates:
            continue

        _, parent_idx = min(
            candidates,
            key=lambda item: (item[0], item[1]),
        )

        graph[hydrogen_idx].append(parent_idx)
        graph[parent_idx].append(hydrogen_idx)

    for halogen_idx, candidates in halogen_candidates.items():
        if not candidates:
            continue

        _, parent_idx = min(
            candidates,
            key=lambda item: (item[0], item[1]),
        )

        graph[halogen_idx].append(parent_idx)
        graph[parent_idx].append(halogen_idx)

    for atom_idx in graph:
        graph[atom_idx] = sorted(set(graph[atom_idx]))

    return graph

def force_hydrogen_single_bonds(
    structure,
    graph,
    max_h_bond_distance: float = 1.2,
):
    graph = {
        int(i): sorted(set(int(j) for j in neighs))
        for i, neighs in graph.items()
    }

    def remove_edge(i, j):
        if j in graph.get(i, []):
            graph[i].remove(j)

        if i in graph.get(j, []):
            graph[j].remove(i)

    def add_edge(i, j):
        if j not in graph[i]:
            graph[i].append(j)

        if i not in graph[j]:
            graph[j].append(i)

    for h in range(len(structure)):
        if structure[h].specie.symbol != "H":
            continue

        old_neighbors = list(graph.get(h, []))

        candidates = [
            j for j in old_neighbors
            if structure[j].specie.symbol != "H"
        ]

        for j in old_neighbors:
            remove_edge(h, j)

        if not candidates:
            continue

        valid = []

        for j in candidates:
            d = structure.get_distance(h, j)

            if d <= max_h_bond_distance:
                valid.append((d, j))

        if not valid:
            continue

        _, best = min(valid, key=lambda x: (x[0], x[1]))
        add_edge(h, best)

    for i in graph:
        graph[i] = sorted(set(graph[i]))

    return graph

def merge_spatially_close_node_clusters(
    structure: Structure,
    node_clusters: List[List[int]],
    bond_buffer: float = 1.3,
    split_large_nodes: bool = True,
    max_node_size: int = 40,
    metal_symbols: Optional[set[str]] = None,
    global_bond_graph  = None,
) -> List[List[int]]:
    """
    Merge node clusters only through covalent-like PBC bonds.

    If a merged node is large, split it into metal-centered local node motifs.
    This avoids treating genuine inorganic chains/layers as one huge node.
    """

    if not node_clusters:
        return []

    clusters = [sorted(set(c)) for c in node_clusters if c]

    if not clusters:
        return []

    parent = list(range(len(clusters)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)

        if ra != rb:
            parent[rb] = ra

    def is_bonded(i: int, j: int) -> bool:
        ri = get_cov_like_radius(structure[i].specie.symbol)
        rj = get_cov_like_radius(structure[j].specie.symbol)
        d = structure.get_distance(i, j)
        return d <= (ri + rj) * bond_buffer

    def clusters_are_bonded(c1: List[int], c2: List[int]) -> bool:
        for i in c1:
            for j in c2:
                for j in global_bond_graph.get(i, []):
                    return True

        return False

    for a in range(len(clusters)):
        for b in range(a + 1, len(clusters)):
            if clusters_are_bonded(clusters[a], clusters[b]):
                union(a, b)

    merged_by_root = defaultdict(list)

    for idx, comp in enumerate(clusters):
        root = find(idx)
        merged_by_root[root].extend(comp)

    merged_clusters = [
        sorted(set(comp))
        for comp in merged_by_root.values()
        if comp
    ]

    if not split_large_nodes:
        return merged_clusters

    if metal_symbols is None:
        metal_symbols = set()

    def is_metal_like(sym: str) -> bool:
        if sym in metal_symbols:
            return True

        try:
            return Element(sym).is_metal
        except Exception:
            return False

    def split_large_node_by_metal_centers(comp: List[int]) -> List[List[int]]:
        centers = [
            i for i in comp
            if is_metal_like(structure[i].specie.symbol)
        ]

        if len(centers) <= 1:
            return [sorted(comp)]

        motifs = {c: {c} for c in centers}
        assigned = set(centers)

        non_centers = [i for i in comp if i not in centers]

        for i in non_centers:
            bonded_centers = [
                c for c in centers
                if c in global_bond_graph.get(i, [])
            ]

            if bonded_centers:
                best_center = min(
                    bonded_centers,
                    key=lambda c: structure.get_distance(i, c)
                )

                motifs[best_center].add(i)
                assigned.add(i)

        leftovers = [i for i in comp if i not in assigned]

        for i in leftovers:
            bonded_assigned = [
                j for j in assigned
                if j in global_bond_graph.get(i, [])
            ]

            if not bonded_assigned:
                best_center = min(
                    centers,
                    key=lambda c: structure.get_distance(i, c)
                )
            else:
                nearest_assigned = min(
                    bonded_assigned,
                    key=lambda j: structure.get_distance(i, j)
                )

                best_center = min(
                    centers,
                    key=lambda c: structure.get_distance(nearest_assigned, c)
                )

            motifs[best_center].add(i)
            assigned.add(i)

        split_clusters = [
            sorted(motif)
            for motif in motifs.values()
            if motif
        ]

        return split_clusters

    final_clusters = []

    for comp in merged_clusters:
        if len(comp) <= max_node_size:
            final_clusters.append(comp)
        else:
            final_clusters.extend(split_large_node_by_metal_centers(comp))

    return final_clusters