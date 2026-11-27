from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any, Union
from collections import defaultdict, deque

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdchem

from Encoder.AtomAE.AE import build_batch


BOND_TYPE_TO_ID = {
    rdchem.BondType.SINGLE: 1,
    rdchem.BondType.DOUBLE: 2,
    rdchem.BondType.TRIPLE: 3,
    rdchem.BondType.AROMATIC: 4,
}


@dataclass
class AtomMolData:
    atom_x: np.ndarray
    atom_s: np.ndarray
    atom_r: np.ndarray
    atom_e: np.ndarray
    num_atoms: int
    total_charge: float

    T: int
    last_atom_id: List[int]
    y_next_atom_type: List[int]
    y_attach_idx: List[int]
    y_bond_type: List[int]

    part_atom_node_mask: List[np.ndarray]
    part_atom_edge_mask: List[np.ndarray]
    part_atom_use_count: List[np.ndarray]
    new_atom_id: List[int]
    closure_target_mask: List[np.ndarray]
    closure_bond_type: List[np.ndarray]


class AtomMolBuilder:

    def _extract_smiles(self, item: Union[str, Dict[str, Any]]) -> str:
        if isinstance(item, str):
            return item

        if not isinstance(item, dict):
            raise TypeError(f"Expected str or dict, got {type(item)}")

        for key in ("smiles", "standardized_smiles", "original_smiles"):
            if key in item and item[key]:
                return item[key]

        raise ValueError("Could not find a SMILES field in input item")

    def smiles_to_mol(self, smiles: str) -> Chem.Mol:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return mol

    def get_hydrogen_counts(self, mol: Chem.Mol) -> List[int]:
        """
        For heavy-atom molecules parsed without explicit H atoms,
        RDKit total H count is what you want as an atom feature.
        """
        return [int(atom.GetTotalNumHs()) for atom in mol.GetAtoms()]

    def get_total_charge(self, mol: Chem.Mol) -> float:
        return float(sum(int(atom.GetFormalCharge()) for atom in mol.GetAtoms()))

    def build_atom_graph(
        self,
        mol: Chem.Mol,
        hydrogen_counts: List[int],
    ):
        atoms = mol.GetAtoms()
        bonds = mol.GetBonds()

        atom_x = []
        for i, atom in enumerate(atoms):
            atom_x.append([
                float(atom.GetAtomicNum()),
                float(hydrogen_counts[i]),
            ])
        atom_x = np.asarray(atom_x, dtype=np.float32)

        s, r, e = [], [], []
        for bond in bonds:
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            bond_type_id = BOND_TYPE_TO_ID.get(bond.GetBondType(), 0)

            s.append(i)
            r.append(j)
            e.append([bond_type_id])

            s.append(j)
            r.append(i)
            e.append([bond_type_id])

        s = np.asarray(s, dtype=np.int32)
        r = np.asarray(r, dtype=np.int32)
        e = np.asarray(e, dtype=np.int32)
        if e.ndim == 1:
            e = e.reshape(-1, 1)

        return atom_x, s, r, e

    def bfs_order(self, mol: Chem.Mol, root: int | None = None):
        """
        Build a connected decode order so every non-root atom has
        an already-active parent atom.
        """
        n = mol.GetNumAtoms()
        if n == 0:
            return [], {}

        if root is None:
            ranks = list(Chem.CanonicalRankAtoms(mol))
            root = min(range(n), key=lambda i: (ranks[i], i))

        adj = [[] for _ in range(n)]
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            adj[i].append(j)
            adj[j].append(i)

        for nbrs in adj:
            nbrs.sort()

        q = deque([root])
        parent = {root: -1}
        order = []

        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    q.append(v)

        if len(order) != n:
            raise RuntimeError("Molecule graph is disconnected")

        return order, parent

    def find_bond_type(self, mol: Chem.Mol, a: int, b: int) -> int:
        bond = mol.GetBondBetweenAtoms(int(a), int(b))
        if bond is None:
            raise RuntimeError(f"No bond between atoms {a} and {b}")
        return BOND_TYPE_TO_ID.get(bond.GetBondType(), 0)

    def build(self, item: Union[str, Dict[str, Any]]) -> AtomMolData:
        smiles = self._extract_smiles(item)
        mol = self.smiles_to_mol(smiles)

        hydrogen_counts = self.get_hydrogen_counts(mol)
        total_charge = self.get_total_charge(mol)

        atom_x, atom_s, atom_r, atom_e = self.build_atom_graph(
            mol,
            hydrogen_counts=hydrogen_counts,
        )

        num_atoms = len(atom_x)
        if num_atoms < 2:
            raise ValueError("Need at least 2 atoms for atom-wise decode")

        order, parent = self.bfs_order(mol)

        last_atom_id = []
        y_next_atom_type = []
        y_attach_idx = []
        y_bond_type = []

        part_atom_node_mask = []
        part_atom_edge_mask = []
        part_atom_use_count = []
        new_atom_id = []
        closure_target_mask = []
        closure_bond_type = []

        active_atoms = {order[0]}
        used_counts = defaultdict(int)

        for t in range(len(order) - 1):
            new_atom = order[t + 1]
            attach_atom = parent[new_atom]

            if attach_atom < 0:
                raise RuntimeError(f"Non-root atom {new_atom} has no parent")

            bond_type = self.find_bond_type(mol, new_atom, attach_atom)

            closure_mask = np.zeros(num_atoms, dtype=np.float32)
            closure_type = np.zeros(num_atoms, dtype=np.int32)

            for bond in mol.GetAtomWithIdx(new_atom).GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                other = j if i == new_atom else i

                if other in active_atoms and other != attach_atom:
                    closure_mask[other] = 1.0
                    closure_type[other] = BOND_TYPE_TO_ID.get(bond.GetBondType(), 0)

            # context atom = previous atom in BFS order
            prev_atom = order[t]
            new_atom_id.append(int(new_atom))


            last_atom_id.append(prev_atom)
            y_next_atom_type.append(int(atom_x[new_atom, 0]))
            y_attach_idx.append(int(attach_atom))
            y_bond_type.append(int(bond_type))

            node_mask = np.zeros(num_atoms, dtype=np.float32)
            for a in active_atoms:
                node_mask[a] = 1.0
            part_atom_node_mask.append(node_mask)

            edge_mask = np.zeros(len(atom_s), dtype=np.float32)
            for ei in range(len(atom_s)):
                sa = atom_s[ei]
                ra = atom_r[ei]
                if sa in active_atoms and ra in active_atoms:
                    edge_mask[ei] = 1.0
            part_atom_edge_mask.append(edge_mask)

            use_count = np.zeros(num_atoms, dtype=np.float32)
            for a, c in used_counts.items():
                use_count[a] = float(c)
            part_atom_use_count.append(use_count)

            used_counts[attach_atom] += 1
            active_atoms.add(new_atom)
            new_atom_id.append(int(new_atom))
            closure_target_mask.append(closure_mask)
            closure_bond_type.append(closure_type)

        return AtomMolData(
            atom_x=atom_x,
            atom_s=atom_s,
            atom_r=atom_r,
            atom_e=atom_e,
            num_atoms=num_atoms,
            total_charge=total_charge,

            T=len(last_atom_id),
            last_atom_id=last_atom_id,
            y_next_atom_type=y_next_atom_type,
            y_attach_idx=y_attach_idx,
            y_bond_type=y_bond_type,

            part_atom_node_mask=part_atom_node_mask,
            part_atom_edge_mask=part_atom_edge_mask,
            part_atom_use_count=part_atom_use_count,
            new_atom_id=new_atom_id,
            closure_target_mask=closure_target_mask,
            closure_bond_type=closure_bond_type,
        )


class AtomSmilesDataset:
    """
    Accepts a list of:
      - SMILES strings
      - dicts with one of:
          'smiles', 'standardized_smiles', 'original_smiles'
    """

    def __init__(self, items: List[Union[str, Dict[str, Any]]], builder: AtomMolBuilder):
        self.data = []
        self.builder = builder

        print("Precomputing AtomMolData objects...")

        for i, item in enumerate(items):
            try:
                mol = self.builder.build(item)
                batch = build_batch(mol)
                self.data.append(batch)
            except Exception as e:
                print(f"Skipping molecule {i}: {e}")

        print(f"Final dataset size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]