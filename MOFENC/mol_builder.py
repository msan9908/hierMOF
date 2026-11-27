from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
from collections import defaultdict, deque
import os
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, QED, rdchem

from MOFENC.HierAE import build_batch

BOND_TYPE_TO_ID = {
    rdchem.BondType.SINGLE: 1,
    rdchem.BondType.DOUBLE: 2,
    rdchem.BondType.TRIPLE: 3,
    rdchem.BondType.AROMATIC: 4,
}

# Bond stereo -> small categorical id (column 4 of the extra bond features).
BOND_STEREO_TO_ID = {
    rdchem.BondStereo.STEREONONE: 0,
    rdchem.BondStereo.STEREOANY: 1,
    rdchem.BondStereo.STEREOZ: 2,
    rdchem.BondStereo.STEREOE: 3,
    rdchem.BondStereo.STEREOCIS: 4,
    rdchem.BondStereo.STEREOTRANS: 5,
}


# ---------------------------------------------------------------------------
# A1 (features-only ablation): cheap RDKit-derivable per-atom / per-bond
# feature extractors. Neither changes graph topology; they only widen the
# EXISTING atom_extra (atom_x) and atom_e (bond) feature channels. See
# PLAN.md "A1 features only".
# ---------------------------------------------------------------------------

# Width of compute_rdkit_atom_features() output, BEFORE the validity flag
# MolBuilder._build_atom_extra appends. Must match MolBuilder(atom_feat_dim=...)
# when this cache is used.
RDKIT_ATOM_FEAT_DIM = 10

# Number of extra per-bond channels appended after bond_type_id when
# MolBuilder(bond_extra_feats=True); atom_e then has width 1 + N_BOND_EXTRA_FEATS.
N_BOND_EXTRA_FEATS = 5

# Number of predicted SIMG* per-bond orbital features cached per heavy-bond
# (see Leo/build_simg_cache.py::_extract_bond_feats): 4 hybridization-character
# columns + occupancy. When MolBuilder(simg_bond_feat_cache=...) is set, atom_e
# gains N_SIMG_BOND_FEATS + 1 columns (the features + a validity flag), appended
# AFTER any bond_extra_feats columns. Must match Leo/build_simg_cache.py and
# Leo/simg_bond_features.py (SIMG_BOND_EXTRA_DIM = N_SIMG_BOND_FEATS + 1).
N_SIMG_BOND_FEATS = 5

_HYBRIDIZATION_ONEHOT = {
    rdchem.HybridizationType.SP: 0,
    rdchem.HybridizationType.SP2: 1,
    rdchem.HybridizationType.SP3: 2,
}


def compute_rdkit_atom_features(mol: Chem.Mol) -> np.ndarray:
    """Cheap per-heavy-atom RDKit descriptors, row-aligned with `mol.GetAtoms()`
    (the same heavy-atom order `build_atom_graph` uses for atom_x).

    Returns (n_heavy, RDKIT_ATOM_FEAT_DIM) float32, all entries finite:
      0: Gasteiger partial charge (NaN/inf -> 0, clipped to [-2, 2])
      1: degree (heavy-atom, clipped [0, 6] / 6)
      2: total valence (explicit + implicit H, clipped [0, 8] / 8)
      3: formal charge (clipped [-2, 2])
      4: aromatic flag (0/1)
      5: in-ring flag (0/1)
      6-8: hybridization one-hot [sp, sp2, sp3] (all 0 for sp3d/sp3d2/other/none)
      9: total H count (clipped [0, 4] / 4)

    Caller owns error handling: ComputeGasteigerCharges can fail to converge on
    some structures, so this never raises -- non-finite charges become 0.
    """
    from rdkit.Chem import AllChem

    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    n = mol.GetNumAtoms()
    feats = np.zeros((n, RDKIT_ATOM_FEAT_DIM), dtype=np.float32)

    for i, a in enumerate(mol.GetAtoms()):
        try:
            charge = float(a.GetDoubleProp("_GasteigerCharge"))
        except (KeyError, ValueError):
            charge = 0.0
        if not np.isfinite(charge):
            charge = 0.0
        charge = float(np.clip(charge, -2.0, 2.0))

        degree = float(np.clip(a.GetDegree(), 0, 6)) / 6.0
        valence = float(np.clip(a.GetTotalValence(), 0, 8)) / 8.0
        formal_charge = float(np.clip(a.GetFormalCharge(), -2, 2))
        aromatic = 1.0 if a.GetIsAromatic() else 0.0
        in_ring = 1.0 if a.IsInRing() else 0.0

        hyb_onehot = [0.0, 0.0, 0.0]
        hyb_idx = _HYBRIDIZATION_ONEHOT.get(a.GetHybridization())
        if hyb_idx is not None:
            hyb_onehot[hyb_idx] = 1.0

        num_h = float(np.clip(a.GetTotalNumHs(), 0, 4)) / 4.0

        feats[i] = [
            charge, degree, valence, formal_charge, aromatic, in_ring,
            hyb_onehot[0], hyb_onehot[1], hyb_onehot[2], num_h,
        ]

    return feats


def build_rdkit_atom_feat_cache(entries, smiles_key: str = "standardized_smiles") -> Dict[str, np.ndarray]:
    """Build {standardized_smiles: (n_heavy, RDKIT_ATOM_FEAT_DIM)} for every
    entry, for use as MolBuilder(atom_feat_cache=..., atom_feat_dim=RDKIT_ATOM_FEAT_DIM).

    Pure RDKit, no subprocess/torch needed (unlike Leo/simg_features.py's SIMG*
    cache) -- cheap enough to build inline. Molecules that fail to parse are
    skipped (MolBuilder._build_atom_extra already zero-fills unknown SMILES).
    """
    cache: Dict[str, np.ndarray] = {}
    for entry in entries:
        smiles = entry[smiles_key]
        if smiles in cache:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        cache[smiles] = compute_rdkit_atom_features(mol)
    return cache


def _bond_extra_features(b: rdchem.Bond) -> List[int]:
    """Cheap RDKit-derivable per-bond channels appended after bond_type_id
    (column 0). All integer-valued so atom_e can stay a single int32 array.

      0: conjugated flag (0/1)
      1: in-ring flag (0/1)
      2: ring-size bucket (0 = not in a ring, else the smallest ring size the
         bond belongs to, capped at 8 for "8 or larger")
      3: stereo id (BOND_STEREO_TO_ID)
      4: is-rotatable flag (single, acyclic bond with both endpoints having
         degree > 1 -- the standard RDKit-style rotatable-bond definition)

    Requires `b`'s parent Mol to have valid ring info (i.e. sanitized).
    """
    conjugated = int(b.GetIsConjugated())
    in_ring = int(b.IsInRing())

    ring_size = 0
    if in_ring:
        for sz in (3, 4, 5, 6, 7):
            if b.IsInRingSize(sz):
                ring_size = sz
                break
        else:
            ring_size = 8

    stereo_id = BOND_STEREO_TO_ID.get(b.GetStereo(), 0)

    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
    rotatable = int(
        b.GetBondType() == rdchem.BondType.SINGLE
        and not in_ring
        and a1.GetDegree() > 1
        and a2.GetDegree() > 1
    )

    return [conjugated, in_ring, ring_size, stereo_id, rotatable]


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
    # For a motif multigraph edge, index of the corresponding directed atom
    # edge in atom_s/atom_r/atom_e. Empty/zero-filled in the legacy simple graph.
    motif_atom_edge_idx: List[int]
    motif_multigraph: bool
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
    attach_bond_type: List[int]

    anchor_valence_mask: List[np.ndarray]

    motif_instances: Dict[int, Dict[str, Any]]

    # Optional per-molecule property targets. Default to 0.0 when the dataset
    # does not provide them, so SMILES-only datasets are unaffected. logp is the
    # primary target (latent colouring, logP head); qed/sas feed the extra
    # property heads and the multi-feature contrastive similarity.
    logp: float = 0.0
    qed: float = 0.0
    sas: float = 0.0

    # Optional Morgan/ECFP fingerprint bit-vector (n_bits,) float32 0/1. Only
    # populated when MolBuilder(with_fingerprint=True) -- used by the
    # fingerprint ("graph similarity") contrastive experiment to define positive
    # pairs from structural similarity. None for every other experiment.
    fingerprint: Any = None

    # Optional extra per-atom features (n_heavy_atoms, K), aligned 1:1 with the
    # rows of atom_x (RDKit MolFromSmiles heavy-atom order). None -> the model
    # sees only [atomic_num, hydrogen] as before. Populated from an atom-feature
    # cache (e.g. predicted SIMG electronic descriptors).
    atom_extra: Any = None

    # BFS-ordered motif IDs added at each decoder step. Used by the optional
    # compact-preprocessing path to reconstruct incoming-motif graphs from the
    # full atom graph instead of storing a duplicate graph per motif.
    new_motif_ids: List[int] | None = None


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
    attach_bond_type: List[int] = []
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
        attachment_bond = mol.GetBondBetweenAtoms(parent_atom, child_atom)
        if attachment_bond is None:
            raise RuntimeError("Supervised attachment atoms are not bonded")
        bond_type_id = BOND_TYPE_TO_ID.get(attachment_bond.GetBondType(), 0)
        if bond_type_id == 0:
            raise RuntimeError(
                f"Unsupported inter-motif bond type: {attachment_bond.GetBondType()}"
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
        attach_bond_type.append(bond_type_id)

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
        "attach_bond_type": attach_bond_type,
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

    # Number of cached feature columns expected per atom (must match the
    # featurizer that produced the cache). A validity flag column is appended on
    # top, so the model sees N_ATOM_FEAT_CACHE + 1 extra channels.
    N_ATOM_FEAT_CACHE = 4

    # Morgan/ECFP fingerprint settings used when with_fingerprint=True.
    FP_RADIUS = 2
    FP_BITS = 1024

    def __init__(self, motif_vocab: Dict[str, int], atom_feat_cache=None,
                 with_fingerprint=False, atom_feat_dim=None, bond_extra_feats=False,
                 simg_bond_feat_cache=None, motif_multigraph=False):
        self.motif_vocab = motif_vocab
        # Optional dict {standardized_smiles: np.ndarray (n_heavy, K)} of extra
        # per-atom features. None -> no extra features (original behaviour).
        self.atom_feat_cache = atom_feat_cache
        # Optional dict {standardized_smiles: {(i, j): np.ndarray (N_SIMG_BOND_FEATS,)}}
        # of predicted SIMG* bond-orbital features, keyed by heavy-atom index
        # pair. None -> no SIMG bond features (original behaviour). When set,
        # build_atom_graph appends N_SIMG_BOND_FEATS + 1 columns (features +
        # validity flag) to atom_e AFTER any bond_extra_feats columns, and atom_e
        # becomes float32 (the features are continuous). Independent of
        # bond_extra_feats: useful alone (real orbital chemistry on the atom MPN
        # edges) or with HierAE(bond_nodes=True) (a bond NODE that sees real
        # predicted orbital character instead of RDKit heuristics).
        self.simg_bond_feat_cache = simg_bond_feat_cache
        # Number of columns K to read from atom_feat_cache entries (before the
        # validity flag _build_atom_extra appends). None -> N_ATOM_FEAT_CACHE
        # (the original SIMG*-cache width), so existing callers are unaffected.
        # A1 (RDKit atom features, see compute_rdkit_atom_features) passes
        # RDKIT_ATOM_FEAT_DIM here since that cache is wider than 4 columns.
        self.atom_feat_dim = atom_feat_dim
        # When True, atom_e carries N_BOND_EXTRA_FEATS extra RDKit-derivable
        # per-bond channels after bond_type_id (see _bond_extra_features), i.e.
        # atom_e widens from (E, 1) to (E, 1 + N_BOND_EXTRA_FEATS). False (the
        # default) reproduces the original (E, 1) atom_e exactly -- A1's bond arm.
        self.bond_extra_feats = bond_extra_feats
        # Preserve every directed atom bond that crosses a motif boundary as a
        # separate motif edge. Its atom-edge index lets HierAE lift the learned
        # atom-bond representation into motif message passing without pooling
        # chemically distinct parallel bonds together.
        self.motif_multigraph = motif_multigraph
        # When True, attach a Morgan fingerprint bit-vector per molecule (used
        # for structural-similarity contrastive learning). Off by default so the
        # other experiments pay no cost. The generator is built lazily and reused
        # across molecules (cheaper than the per-call legacy API, and avoids its
        # per-molecule deprecation warning).
        self.with_fingerprint = with_fingerprint
        self._fp_gen = None

    def _build_fingerprint(self, mol: Chem.Mol) -> np.ndarray:
        """Return a (FP_BITS,) float32 0/1 Morgan/ECFP fingerprint for `mol`."""
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit import DataStructs
        if self._fp_gen is None:
            self._fp_gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=self.FP_RADIUS, fpSize=self.FP_BITS)
        bitvect = self._fp_gen.GetFingerprint(mol)
        arr = np.zeros((self.FP_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bitvect, arr)
        return arr

    def _build_atom_extra(self, smiles: str, n_heavy: int) -> np.ndarray:
        """Return (n_heavy, K + 1) extra-feature array, K = self.atom_feat_dim
        (or N_ATOM_FEAT_CACHE if not overridden).

        Last column is a validity flag (1 if cached features were found and the
        atom count matched, else 0). Missing / out-of-domain molecules get all
        zeros, so the model can tell "no cached features" from a genuine value.
        """
        K = self.atom_feat_dim if self.atom_feat_dim is not None else self.N_ATOM_FEAT_CACHE
        out = np.zeros((n_heavy, K + 1), dtype=np.float32)
        feats = self.atom_feat_cache.get(smiles) if self.atom_feat_cache else None
        if feats is not None and feats.shape[0] == n_heavy and feats.shape[1] >= K:
            out[:, :K] = feats[:n_heavy, :K]
            out[:, K] = 1.0
        return out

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

    @staticmethod
    def build_motif_multigraph(atom_s, atom_r, atom_to_motif):
        """Return one directed motif edge per directed inter-motif atom bond.

        Parallel bonds are intentionally retained. The third return value maps
        each motif edge back to the matching directed atom edge, whose learned
        representation carries bond type/RDKit/SIMG orbital information.
        """
        motif_s, motif_r, atom_edge_idx = [], [], []
        for edge_idx, (source_atom, receiver_atom) in enumerate(zip(atom_s, atom_r)):
            source_motif = atom_to_motif[int(source_atom)]
            receiver_motif = atom_to_motif[int(receiver_atom)]
            if source_motif == receiver_motif:
                continue
            motif_s.append(source_motif)
            motif_r.append(receiver_motif)
            atom_edge_idx.append(edge_idx)
        return motif_s, motif_r, atom_edge_idx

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
        hydrogen_counts: List[int] | None = None,
        simg_bond_lookup: Dict[Tuple[int, int], np.ndarray] | None = None,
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

        use_simg = self.simg_bond_feat_cache is not None

        s, r, e = [], [], []
        for b in bonds:
            i = b.GetBeginAtomIdx()
            j = b.GetEndAtomIdx()
            bond_type_id = BOND_TYPE_TO_ID.get(b.GetBondType(), 0)
            bond_feat = [bond_type_id]
            # A1 bond arm: widen atom_e with cheap RDKit-derivable bond channels.
            # Column 0 stays bond_type_id either way, so bond_extra_feats=False
            # (the default) reproduces the original (E, 1) atom_e exactly.
            if self.bond_extra_feats:
                bond_feat = bond_feat + _bond_extra_features(b)

            # SIMG bond arm: append predicted orbital features + a validity flag
            # AFTER any RDKit bond columns. Looked up by heavy-atom index pair
            # (only for the full molecule; submol re-encoding passes no lookup,
            # so those edges carry zeros + validity 0, mirroring atom_extra).
            if use_simg:
                vec = None
                if simg_bond_lookup is not None:
                    vec = simg_bond_lookup.get((min(i, j), max(i, j)))
                if vec is not None:
                    bond_feat = bond_feat + [float(x) for x in vec] + [1.0]
                else:
                    bond_feat = bond_feat + [0.0] * (N_SIMG_BOND_FEATS + 1)

            s.append(i)
            r.append(j)
            e.append(bond_feat)

            s.append(j)
            r.append(i)
            e.append(bond_feat)

        s = np.asarray(s, dtype=np.int32)
        r = np.asarray(r, dtype=np.int32)

        # Bond-feature width is fixed by the enabled feature arms, not by whether
        # this particular (sub)graph happens to have any bonds -- an edgeless
        # molecule (e.g. a single-atom motif) must still produce the right width
        # so it stacks with the rest of the dataset.
        f_b = (1
               + (N_BOND_EXTRA_FEATS if self.bond_extra_feats else 0)
               + (N_SIMG_BOND_FEATS + 1 if use_simg else 0))
        # atom_e is int32 in the original / RDKit-only model, but the SIMG
        # orbital features are continuous, so widen to float32 when they are on.
        dtype = np.float32 if use_simg else np.int32
        e = np.asarray(e, dtype=dtype).reshape(-1, f_b)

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
                new_bond_idx = rw.AddBond(
                    atom_map[i],
                    atom_map[j],
                    bond.GetBondType()
                ) - 1
                if self.bond_extra_feats:
                    # AddBond only copies bond order; stereo must be copied
                    # explicitly so _bond_extra_features sees the real value.
                    rw.GetBondWithIdx(new_bond_idx).SetStereo(bond.GetStereo())

        submol = rw.GetMol()
        if self.bond_extra_feats:
            # Ring membership / conjugation are computed properties that need
            # sanitized ring info; a bare RWMol has none. catchErrors=True means
            # a fragment with "invalid" standalone valence (e.g. a ring broken at
            # a motif boundary) still gets best-effort ring/conjugation flags
            # instead of raising -- worst case some flags stay at their False
            # default, which is a safe degradation for a cheap feature layer.
            try:
                Chem.SanitizeMol(submol, catchErrors=True)
            except Exception:
                pass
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

        # These properties supervise auxiliary/contrastive heads only. They are
        # never passed to the decoder. Derive missing values deterministically
        # instead of silently substituting zeros, which would corrupt the
        # latent-utility objective on MOF linker datasets.
        logp = float(entry["logp"]) if entry.get("logp") is not None else float(
            Crippen.MolLogP(mol)
        )
        qed = float(entry["qed"]) if entry.get("qed") is not None else float(
            QED.qed(mol)
        )
        if entry.get("sas") is not None:
            sas = float(entry["sas"])
        else:
            from rdkit.Contrib.SA_Score import sascorer
            sas = float(sascorer.calculateScore(mol))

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

        # Per-molecule SIMG bond lookup {(i, j): features}; None when the cache
        # has no entry for this SMILES (build_atom_graph then zero-fills + sets
        # the validity flag to 0, exactly like _build_atom_extra for atoms).
        simg_bond_lookup = (
            self.simg_bond_feat_cache.get(smiles)
            if self.simg_bond_feat_cache is not None else None
        )

        atom_x, atom_s, atom_r, atom_e = self.build_atom_graph(
            mol,
            hydrogen_counts=entry.get("hydrogen_counts"),
            simg_bond_lookup=simg_bond_lookup,
        )

        if self.motif_multigraph:
            motif_s, motif_r, motif_atom_edge_idx = self.build_motif_multigraph(
                atom_s, atom_r, atom_to_motif)
            # The model constructs learned boundary-edge attributes from the
            # referenced atom edge and its endpoint embeddings. This placeholder
            # stays zero and is never consumed in the multigraph path.
            motif_e = np.zeros((len(motif_s), 1), dtype=np.float32)
        else:
            motif_s = [s for s, _ in motif_edges]
            motif_r = [r for _, r in motif_edges]
            motif_atom_edge_idx = [0] * len(motif_s)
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
            motif_atom_edge_idx=motif_atom_edge_idx,
            motif_multigraph=self.motif_multigraph,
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
            attach_bond_type=anchor_tensors["attach_bond_type"],

            anchor_valence_mask=anchor_tensors["anchor_valence_mask"],

            motif_instances=motif_instances,

            new_motif_ids=[motif_order[step + 1] for step in range(T)],

            logp=logp,
            qed=qed,
            sas=sas,

            fingerprint=(self._build_fingerprint(mol) if self.with_fingerprint else None),

            atom_extra=(
                self._build_atom_extra(smiles, len(atom_x))
                if self.atom_feat_cache is not None else None
            ),
        )


class SmilesDataset:

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        mol_builder: MolBuilder,
        *,
        retain_source_entries: bool = True,
        precompute_padded: bool = True,
        compact_intermediates: bool = False,
    ):
        self.data = []
        # Retain original JSON records only for workflows that need to audit
        # source metadata after graph construction (for example stable splits
        # or pretraining-membership exports). Large-corpus training can release
        # each parsed record as soon as its graph batch has been built.
        self.source_entries = [] if retain_source_entries else None
        self.precompute_padded = bool(precompute_padded)
        self.compact_intermediates = bool(compact_intermediates)
        self.builder = mol_builder
        self.build_stats = {
            "input_entries": len(entries),
            "built_entries": 0,
            "skipped_entries": 0,
        }

        print("Precomputing MolData objects...")

        for i, entry in enumerate(entries):
            try:
                mol = self.builder.build(entry)
                item = build_batch(mol) if self.precompute_padded else mol
            except Exception as e:
                self.build_stats["skipped_entries"] += 1
                print(f"Skipping molecule {i}: {e}")
            else:
                self.data.append(item)
                if self.source_entries is not None:
                    self.source_entries.append(entry)
                self.build_stats["built_entries"] += 1
                if self.compact_intermediates:
                    # These arrays are deterministic functions of the graph
                    # and traversal order. Recreate them in build_batch rather
                    # than retaining one full-graph mask per decode step for
                    # every molecule in a large corpus.
                    mol.part_atom_node_mask = []
                    mol.part_atom_edge_mask = []
                    mol.part_motif_mask = []
                    mol.part_motif_edge_mask = []
                    # These are all-ones masks and are equally cheap to
                    # regenerate from each incoming motif's graph dimensions.
                    mol.new_atom_node_mask = []
                    mol.new_atom_edge_mask = []
                    mol.new_atom_x = []
                    mol.new_atom_s = []
                    mol.new_atom_r = []
                    mol.new_atom_e = []
                    # Only the optional visualization diagnostic consumes the
                    # expanded motif metadata after graph construction.
                    mol.motif_instances = {}
            finally:
                # The input JSON is a fully materialized list. When source
                # records are not needed later, replacing each slot after
                # conversion releases its large nested dict/lists progressively
                # instead of holding the entire JSON alongside all MolData.
                if not retain_source_entries and isinstance(entries, list):
                    entries[i] = None

        print(f"Final dataset size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        return item if self.precompute_padded else build_batch(item)
