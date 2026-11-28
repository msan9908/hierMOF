from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
from collections import defaultdict, deque
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdchem

from Encoder.HierAE import BatchPadding, validate_batch_padding

BOND_TYPE_TO_ID = {
    rdchem.BondType.SINGLE: 1,
    rdchem.BondType.DOUBLE: 2,
    rdchem.BondType.TRIPLE: 3,
    rdchem.BondType.AROMATIC: 4,
}


# Data container

@dataclass
class MolData:
    atom_x: np.ndarray
    atom_s: np.ndarray
    atom_r: np.ndarray
    atom_e: np.ndarray
    num_atoms: int
    total_charge: float

    atom_to_motif: List[int]

    motif_type: List[int]
    motif_s: List[int]
    motif_r: List[int]
    motif_e: np.ndarray
    num_motifs: int

    root_id: int

    last_ids: List[int]
    next_types: List[int]
    T: int

    part_atom_node_mask: List[np.ndarray]
    part_atom_edge_mask: List[np.ndarray]
    part_motif_mask: List[np.ndarray]
    part_motif_edge_mask: List[np.ndarray]

    new_atom_x: List[np.ndarray]
    new_atom_s: List[np.ndarray]
    new_atom_r: List[np.ndarray]
    new_atom_e: List[np.ndarray]
    new_atom_node_mask: List[np.ndarray]
    new_atom_edge_mask: List[np.ndarray]

    new_anchor_indices: List[List[int]]
    part_anchor_indices: List[List[int]]
    part_anchor_use_count: List[np.ndarray]

    new_anchor_role: List[List[int]]
    part_anchor_role: List[List[int]]
    part_anchor_motif_type: List[List[int]]

    attach_i: List[int]
    attach_j: List[int]

    anchor_valence_mask: List[np.ndarray]

    motif_instances: Dict[int, Dict[str, Any]]

    # Optional molecular descriptors used by legacy conditioned linkers.
    logp: float = 0.0
    qed: float = 0.0
    sas: float = 0.0


def _find_inter_motif_bond_atoms(
    mol: Chem.Mol,
    child_atoms_set: set,
    parent_atoms_set: set,
) -> Tuple[int, int]:
    """
    Return (parent_atom, child_atom) for the bond connecting child motif to parent motif.
    Deterministic: choose the lexicographically smallest valid pair.
    """
    pairs = []

    for b in mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()

        if i in child_atoms_set and j in parent_atoms_set:
            pairs.append((j, i))  # (parent, child)
        elif j in child_atoms_set and i in parent_atoms_set:
            pairs.append((i, j))

    if not pairs:
        raise RuntimeError("No inter-motif bond found between child and parent motifs")

    return min(pairs)


def build_anchor_decode_tensors(
    mol: Chem.Mol,
    anchors: Dict[int, List[int]],                 # motif_id -> [global atom ids]
    motif_instances: Dict[int, Dict[str, Any]],    # motif_id -> {"atoms":[...], ...}
    motif_order: List[int],                        # BFS order (root first)
    parent_map: Dict[int, int],                    # motif_id -> parent motif_id (root -> -1)
    max_new_anchors: int,
    max_part_anchors: int,
) -> Dict[str, Any]:
    """
    Build step-aligned anchor tensors for motif decoding using dataset-provided anchors.

    Produces step-aligned lists (for steps adding motifs; excludes root-only step):
      - new_anchor_indices: List[List[int]]
      - part_anchor_indices: List[List[int]]
      - attach_i: List[int]  index into new_anchor_indices[step]
      - attach_j: List[int]  index into part_anchor_indices[step]
      - anchor_valence_mask: List[np.ndarray] shape (A,B) per step

    Notes:
      - No anchor inference is performed here.
      - No RDKit-based valence filtering is performed here.
      - anchor_valence_mask is all ones and only serves as a shape-compatible placeholder.
    """
    if len(motif_order) == 0:
        raise ValueError("motif_order is empty")

    motif_atom_sets = {
        m: set(info["atoms"])
        for m, info in motif_instances.items()
    }

    new_anchor_indices: List[List[int]] = []
    part_anchor_indices: List[List[int]] = []
    attach_i: List[int] = []
    attach_j: List[int] = []
    anchor_valence_mask: List[np.ndarray] = []

    active = [motif_order[0]]  # root active

    for k in range(1, len(motif_order)):
        child = motif_order[k]
        parent = parent_map[child]

        if parent < 0:
            raise RuntimeError("Non-root motif has no parent in parent_map")

        # Dataset-provided anchors for the new motif
        child_anchors = sorted(set(int(a) for a in anchors.get(child, [])))

        # Dataset-provided anchors for the currently active partial graph
        partial_anchors: List[int] = []
        for m in active:
            partial_anchors.extend(int(a) for a in anchors.get(m, []))
        partial_anchors = sorted(set(partial_anchors))

        # True inter-motif bond gives the supervised attachment pair
        parent_atom, child_atom = _find_inter_motif_bond_atoms(
            mol,
            motif_atom_sets[child],
            motif_atom_sets[parent],
        )

        # Make sure the supervised attachment atoms are present in anchor lists
        if child_atom not in child_anchors:
            child_anchors.append(child_atom)
            child_anchors = sorted(set(child_anchors))

        if parent_atom not in partial_anchors:
            partial_anchors.append(parent_atom)
            partial_anchors = sorted(set(partial_anchors))

        # Cap sizes while preserving the true supervised atoms
        if len(child_anchors) > max_new_anchors:
            trimmed = child_anchors[:max_new_anchors]
            if child_atom not in trimmed:
                trimmed[-1] = child_atom
                trimmed = sorted(set(trimmed))
            child_anchors = trimmed

        if len(partial_anchors) > max_part_anchors:
            trimmed = partial_anchors[:max_part_anchors]
            if parent_atom not in trimmed:
                trimmed[-1] = parent_atom
                trimmed = sorted(set(trimmed))
            partial_anchors = trimmed

        if child_atom not in child_anchors:
            raise RuntimeError("True child attachment atom was dropped during anchor capping")
        if parent_atom not in partial_anchors:
            raise RuntimeError("True parent attachment atom was dropped during anchor capping")

        i_true = child_anchors.index(child_atom)
        j_true = partial_anchors.index(parent_atom)

        new_anchor_indices.append(child_anchors)
        part_anchor_indices.append(partial_anchors)
        attach_i.append(i_true)
        attach_j.append(j_true)

        # Placeholder mask: all provided anchor pairs are allowed
        anchor_valence_mask.append(
            np.ones((len(child_anchors), len(partial_anchors)), dtype=np.float32)
        )

        active.append(child)

    return {
        "new_anchor_indices": new_anchor_indices,
        "part_anchor_indices": part_anchor_indices,
        "attach_i": attach_i,
        "attach_j": attach_j,
        "anchor_valence_mask": anchor_valence_mask,
    }

def normalize_group(name):
    m = re.match(r"(.*)_\d+$", name)
    return m.group(1) if m else name


def build_motif_vocab_json(dataset):
    vocab = {"<PAD>": 0}

    for entry in dataset:
        for group_name in entry["groups"].keys():
            group_name = normalize_group(group_name)

            if group_name not in vocab:
                vocab[group_name] = len(vocab)

    return vocab


def has_motif_edge(entry: Dict[str, Any]) -> bool:
    """
    True if at least one bond connects atoms belonging to different groups.
    """
    mol = Chem.MolFromSmiles(entry["standardized_smiles"])
    if mol is None:
        return False

    atom_to_group = [-1] * entry["num_atoms"]

    group_id = 0
    for _, atoms in entry["groups"].items():
        for a in atoms:
            if 0 <= a < len(atom_to_group):
                atom_to_group[a] = group_id
        group_id += 1

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if atom_to_group[i] != atom_to_group[j]:
            return True

    return False


class MolBuilder:

    def __init__(self, motif_vocab: Dict[str, int]):
        self.motif_vocab = motif_vocab

    def smiles_to_mol(self, smiles: str) -> Chem.Mol:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        return mol

    def groups_to_motifs(
        self,
        entry: Dict[str, Any]
    ) -> Tuple[Dict[int, Dict[str, Any]], List[int]]:
        """
        Build motif_instances and atom_to_motif directly from entry['groups'].
        """
        motif_instances: Dict[int, Dict[str, Any]] = {}
        atom_to_motif = [-1] * entry["num_atoms"]

        motif_id = 0
        for group_name, atoms in entry["groups"].items():
            norm_group_name = normalize_group(group_name)

            motif_instances[motif_id] = {
                "type": norm_group_name,
                "atoms": list(atoms),
                "match": tuple(atoms),
            }

            for a in atoms:
                atom_to_motif[a] = motif_id

            motif_id += 1

        return motif_instances, atom_to_motif

    def groups_to_anchors(
        self,
        entry: Dict[str, Any],
        motif_instances: Dict[int, Dict[str, Any]]
    ) -> Dict[int, List[int]]:
        """
        Map entry['anchor_atoms'] from group-name keys to motif_id keys.
        One-to-one mapping using original group names.
        """
        anchors: Dict[int, List[int]] = {}

        name_to_id = {}

        for motif_id, info in motif_instances.items():
            atoms = tuple(info["atoms"])

            for group_name, group_atoms in entry["groups"].items():
                if tuple(group_atoms) == atoms:
                    name_to_id[group_name] = motif_id
                    break

        for group_name, atoms in entry["anchor_atoms"].items():
            if group_name not in name_to_id:
                continue

            motif_id = name_to_id[group_name]
            anchors[motif_id] = sorted(set(atoms))

        for motif_id in motif_instances:
            anchors.setdefault(motif_id, [])

        return anchors

    def build_motif_graph(
        self,
        mol: Chem.Mol,
        atom_to_motif: List[int]
    ) -> List[Tuple[int, int]]:
        """
        Directed motif graph edges.
        """
        edges = set()

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            mi = atom_to_motif[i]
            mj = atom_to_motif[j]

            if mi != mj:
                edges.add((mi, mj))
                edges.add((mj, mi))

        return sorted(edges)

    def choose_root(
        self,
        motif_instances: Dict[int, Dict[str, Any]]
    ) -> int:
        """
        Root = largest motif by number of atoms.
        """
        return max(
            motif_instances.keys(),
            key=lambda m: len(motif_instances[m]["atoms"])
        )

    def bfs_order(
        self,
        edges: List[Tuple[int, int]],
        root: int
    ) -> Tuple[List[int], Dict[int, int]]:
        adj = defaultdict(list)
        for s, r in edges:
            adj[s].append(r)

        order = []
        parent = {root: -1}

        q = deque([root])

        while q:
            u = q.popleft()
            order.append(u)

            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    q.append(v)

        return order, parent

    def build_atom_graph(
        self,
        mol: Chem.Mol,
        hydrogen_counts: List[int] | None = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if hydrogen_counts is None:
            raise ValueError("hydrogen_counts must be provided")

        atoms = mol.GetAtoms()
        bonds = mol.GetBonds()

        atom_x = []
        for i, a in enumerate(atoms):
            h_count = hydrogen_counts[i]
            atom_x.append([
                float(a.GetAtomicNum()),
                float(h_count),
            ])

        atom_x = np.asarray(atom_x, dtype=np.float32)

        s, r, e = [], [], []
        for b in bonds:
            i = b.GetBeginAtomIdx()
            j = b.GetEndAtomIdx()
            bond_type_id = BOND_TYPE_TO_ID.get(b.GetBondType(), 0)
            bond_feat = [bond_type_id]

            s.append(i)
            r.append(j)
            e.append(bond_feat)

            s.append(j)
            r.append(i)
            e.append(bond_feat)

        s = np.asarray(s, dtype=np.int32)
        r = np.asarray(r, dtype=np.int32)

        e = np.asarray(e, dtype=np.int32)
        if e.ndim == 1:
            e = e.reshape(-1, 1)

        return atom_x, s, r, e

    def extract_atom_submol(
        self,
        mol: Chem.Mol,
        atom_ids: List[int]
    ) -> Chem.Mol:
        """
        Build atom-induced subgraph for a motif instance.
        Safe for arbitrary connected groups.
        """
        atom_ids = sorted(atom_ids)

        rw = Chem.RWMol()
        atom_map = {}

        for new_idx, old_idx in enumerate(atom_ids):
            old_atom = mol.GetAtomWithIdx(old_idx)
            new_atom = Chem.Atom(old_atom.GetAtomicNum())
            rw.AddAtom(new_atom)
            atom_map[old_idx] = new_idx

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            if i in atom_map and j in atom_map:
                rw.AddBond(
                    atom_map[i],
                    atom_map[j],
                    bond.GetBondType()
                )

        submol = rw.GetMol()
        return submol

    def build(
        self,
        entry: Dict[str, Any]
    ) -> MolData:
        """
        Main entrypoint: build MolData directly from a processed JSON entry.
        """
        smiles = entry["standardized_smiles"]
        mol = self.smiles_to_mol(smiles)

        if "total_charge" not in entry:
            raise ValueError("Dataset must provide total_charge")

        total_charge = float(entry["total_charge"])
        logp = float(entry.get("logp", 0.0))
        qed = float(entry.get("qed", 0.0))
        sas = float(entry.get("sas", 0.0))

        motif_instances, atom_to_motif = self.groups_to_motifs(entry)
        anchors = self.groups_to_anchors(entry, motif_instances)

        motif_edges = self.build_motif_graph(mol, atom_to_motif)
        root = self.choose_root(motif_instances)
        motif_order, parent_map = self.bfs_order(motif_edges, root)

        anchor_tensors = build_anchor_decode_tensors(
            mol,
            anchors,
            motif_instances,
            motif_order,
            parent_map,
            max_new_anchors=16,
            max_part_anchors=32,
        )

        # Count how many previous inter-motif attachments used each
        # partial-graph anchor atom (global atom indexing).
        part_anchor_use_count: List[np.ndarray] = []
        used_anchor_counts: Dict[int, int] = defaultdict(int)

        for step, partial_anchor_list in enumerate(anchor_tensors["part_anchor_indices"]):
            counts = np.asarray(
                [float(used_anchor_counts[int(a)]) for a in partial_anchor_list],
                dtype=np.float32,
            )
            part_anchor_use_count.append(counts)

            true_j = anchor_tensors["attach_j"][step]
            true_parent_atom = int(partial_anchor_list[true_j])
            used_anchor_counts[true_parent_atom] += 1

        atom_x, atom_s, atom_r, atom_e = self.build_atom_graph(
            mol,
            hydrogen_counts=entry.get("hydrogen_counts")
        )

        motif_s = [s for s, _ in motif_edges]
        motif_r = [r for _, r in motif_edges]
        motif_e = np.ones((len(motif_s), 1), dtype=np.float32)

        motif_type = []
        for motif_id in sorted(motif_instances.keys()):
            group_name = motif_instances[motif_id]["type"]
            group_name = normalize_group(group_name)
            motif_type.append(
                self.motif_vocab.get(group_name, 0)
            )

        last_ids = []
        next_types = []

        for i in range(len(motif_order) - 1):
            last_ids.append(motif_order[i])
            next_motif = motif_order[i + 1]

            next_group_name = motif_instances[next_motif]["type"]
            next_group_name = normalize_group(next_group_name)

            next_types.append(
                self.motif_vocab.get(next_group_name, 0)
            )
        T = len(last_ids)

        # Duplicate-class metadata
        new_anchor_role: List[List[int]] = []
        part_anchor_role: List[List[int]] = []
        part_anchor_motif_type: List[List[int]] = []

        motif_id_to_anchor_rank: Dict[int, Dict[int, int]] = {}
        motif_id_to_type_id: Dict[int, int] = {}

        for motif_id, info in motif_instances.items():
            motif_anchor_list = sorted(set(int(a) for a in anchors.get(motif_id, [])))
            motif_id_to_anchor_rank[motif_id] = {
                atom_id: rank for rank, atom_id in enumerate(motif_anchor_list)
            }

            norm_name = normalize_group(info["type"])
            motif_id_to_type_id[motif_id] = self.motif_vocab.get(norm_name, 0)

        for step_new_global in anchor_tensors["new_anchor_indices"]:
            new_anchor_role.append(list(range(len(step_new_global))))

        for partial_anchor_list in anchor_tensors["part_anchor_indices"]:
            roles = []
            types = []
            for atom_id in partial_anchor_list:
                motif_id = atom_to_motif[int(atom_id)]
                role = motif_id_to_anchor_rank[motif_id].get(int(atom_id), -1)
                roles.append(role)
                types.append(motif_id_to_type_id[motif_id])

            part_anchor_role.append(roles)
            part_anchor_motif_type.append(types)

        num_atoms = len(atom_x)
        num_motifs = len(motif_instances)
        num_atom_edges = len(atom_s)
        num_motif_edges = len(motif_s)

        part_atom_node_mask = []
        part_atom_edge_mask = []
        part_motif_mask = []
        part_motif_edge_mask = []

        for t in range(T):
            active_motifs = set(motif_order[:t + 1])

            motif_mask = np.zeros(num_motifs, dtype=np.float32)
            for m in active_motifs:
                motif_mask[m] = 1.0
            part_motif_mask.append(motif_mask)

            motif_edge_mask = np.zeros(num_motif_edges, dtype=np.float32)
            for e_idx in range(num_motif_edges):
                ms = motif_s[e_idx]
                mr = motif_r[e_idx]
                if motif_mask[ms] and motif_mask[mr]:
                    motif_edge_mask[e_idx] = 1.0
            part_motif_edge_mask.append(motif_edge_mask)

            atom_mask = np.zeros(num_atoms, dtype=np.float32)
            for a in range(num_atoms):
                m = atom_to_motif[a]
                if m in active_motifs:
                    atom_mask[a] = 1.0
            part_atom_node_mask.append(atom_mask)

            atom_edge_mask = np.zeros(num_atom_edges, dtype=np.float32)
            for e_idx in range(num_atom_edges):
                sa = atom_s[e_idx]
                ra = atom_r[e_idx]
                if atom_mask[sa] and atom_mask[ra]:
                    atom_edge_mask[e_idx] = 1.0
            part_atom_edge_mask.append(atom_edge_mask)

        new_atom_x = []
        new_atom_s = []
        new_atom_r = []
        new_atom_e = []
        new_atom_node_mask = []
        new_atom_edge_mask = []
        local_new_anchor_indices = []

        for step in range(T):
            motif_id = motif_order[step + 1]
            motif_atoms = sorted(motif_instances[motif_id]["atoms"])
            motif_atom_set = set(motif_atoms)
            global_to_local = {g: i for i, g in enumerate(motif_atoms)}

            step_new_global = anchor_tensors["new_anchor_indices"][step]
            step_new_global = [g for g in step_new_global if g in motif_atom_set]
            step_new_local = [global_to_local[g] for g in step_new_global]

            if len(step_new_local) == 0:
                raise RuntimeError(
                    f"No child anchors for molecule {entry.get('id')} step {step}"
                )

            local_new_anchor_indices.append(step_new_local)

            submol = self.extract_atom_submol(mol, motif_atoms)
            local_h = [entry["hydrogen_counts"][a] for a in motif_atoms]

            ax, s, r, e = self.build_atom_graph(
                submol,
                hydrogen_counts=local_h
            )

            new_atom_x.append(ax)
            new_atom_s.append(s)
            new_atom_r.append(r)
            new_atom_e.append(e)
            new_atom_node_mask.append(np.ones(len(ax), dtype=np.float32))
            new_atom_edge_mask.append(np.ones(len(s), dtype=np.float32))

        return MolData(
            atom_x=atom_x,
            atom_s=atom_s,
            atom_r=atom_r,
            atom_e=atom_e,
            num_atoms=len(atom_x),
            total_charge=total_charge,

            atom_to_motif=atom_to_motif,

            motif_type=motif_type,
            motif_s=motif_s,
            motif_r=motif_r,
            motif_e=motif_e,
            num_motifs=len(motif_instances),

            root_id=root,

            last_ids=last_ids,
            next_types=next_types,
            T=T,

            part_atom_node_mask=part_atom_node_mask,
            part_atom_edge_mask=part_atom_edge_mask,
            part_motif_mask=part_motif_mask,
            part_motif_edge_mask=part_motif_edge_mask,

            new_atom_x=new_atom_x,
            new_atom_s=new_atom_s,
            new_atom_r=new_atom_r,
            new_atom_e=new_atom_e,
            new_atom_node_mask=new_atom_node_mask,
            new_atom_edge_mask=new_atom_edge_mask,

            new_anchor_indices=local_new_anchor_indices,
            part_anchor_indices=anchor_tensors["part_anchor_indices"],
            part_anchor_use_count=part_anchor_use_count,

            new_anchor_role=new_anchor_role,
            part_anchor_role=part_anchor_role,
            part_anchor_motif_type=part_anchor_motif_type,

            attach_i=anchor_tensors["attach_i"],
            attach_j=anchor_tensors["attach_j"],

            anchor_valence_mask=anchor_tensors["anchor_valence_mask"],

            motif_instances=motif_instances,

            logp=logp,
            qed=qed,
            sas=sas,
        )


class SmilesDataset:

    CACHE_SCHEMA_VERSION = 1

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        mol_builder: MolBuilder,
        cache_path: str | os.PathLike | None = None,
        cache_metadata: Dict[str, Any] | None = None,
        debug_visualizations: int = 0,
    ):
        self.builder = mol_builder
        self.data: List[MolData]

        cache_file = Path(cache_path) if cache_path is not None else None
        metadata_file = (
            cache_file.with_suffix(cache_file.suffix + ".meta.json")
            if cache_file is not None
            else None
        )
        expected_metadata = {
            "cache_schema_version": self.CACHE_SCHEMA_VERSION,
            "motif_vocab": dict(self.builder.motif_vocab),
            "entry_count": len(entries),
            **(cache_metadata or {}),
        }

        cache_matches = False
        if cache_file is not None and cache_file.exists() and metadata_file.exists():
            with metadata_file.open() as handle:
                stored_metadata = json.load(handle)
            cache_matches = stored_metadata == expected_metadata

        if cache_matches:
            print(f"Loading validated MolData cache from {cache_file} ...")
            try:
                with cache_file.open("rb") as handle:
                    self.data = pickle.load(handle)
            except Exception as exc:
                raise RuntimeError(
                    f"Validated MolData cache is unreadable: {cache_file}"
                ) from exc
            if len(self.data) != len(entries):
                raise RuntimeError(
                    f"Validated MolData cache contains {len(self.data)} records; "
                    f"expected {len(entries)}"
                )
        else:
            print("Precomputing validated MolData objects...")
            self.data = []

            for i, entry in enumerate(entries):
                try:
                    mol = self.builder.build(entry)
                except Exception as exc:
                    record_id = entry.get("id", entry.get("linker_type_id", i))
                    raise RuntimeError(
                        f"Failed to build encoder record {record_id!r} at index {i}; "
                        "strict preprocessing does not skip invalid records"
                    ) from exc

                if i < debug_visualizations:
                    from Encoder.visualize_entry import visualize_entry
                    png = visualize_entry(entry)
                    output = Path("partition_visualizations") / f"debug_mol_{i}.png"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(png)

                self.data.append(mol)

            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                temporary_cache = cache_file.with_suffix(cache_file.suffix + ".tmp")
                temporary_metadata = metadata_file.with_suffix(
                    metadata_file.suffix + ".tmp"
                )
                with temporary_cache.open("wb") as handle:
                    pickle.dump(self.data, handle, protocol=pickle.HIGHEST_PROTOCOL)
                with temporary_metadata.open("w") as handle:
                    json.dump(expected_metadata, handle, indent=2, sort_keys=True)
                    handle.write("\n")
                os.replace(temporary_cache, cache_file)
                os.replace(temporary_metadata, metadata_file)
                print(f"Saved validated MolData cache to {cache_file}")

        if not self.data:
            raise ValueError("Encoder dataset is empty after strict preprocessing")

        self.padding = BatchPadding.from_molecules(self.data)
        for mol in self.data:
            validate_batch_padding(mol, self.padding)

        print("Encoder batch padding:", self.padding.to_dict())
        print(f"Final dataset size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]
