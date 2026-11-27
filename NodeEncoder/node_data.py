import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import numpy as np


@dataclass
class NodeRecord:
    node_id: int
    smiles: str
    atoms: List[Dict[str, Any]]
    bonds: List[Dict[str, int]]
    coordination: Dict[str, Any]


@dataclass
class GraphRecord:
    node_features: np.ndarray
    adj: np.ndarray
    coord_target: np.ndarray
    num_nodes: int
    node_id: int


def normalize_atom_label(label):
    """Remove per-record atom instance suffixes such as ``Cu:2``."""
    value = str(label).strip()
    normalized = re.sub(r":\d+$", "", value)
    if not normalized:
        raise ValueError(f"Invalid empty atom label after normalizing {label!r}")
    return normalized


def normalize_coordination(coordination):
    """Normalize coordination keys while retaining all coordination entries."""
    if coordination is None:
        return {}
    if not isinstance(coordination, Mapping):
        raise TypeError(
            "coordination must be a mapping from atom labels to entries; "
            f"got {type(coordination).__name__}"
        )

    normalized = {}
    for atom_label, entries in coordination.items():
        element = normalize_atom_label(atom_label)
        if entries is None:
            entries = []
        if not isinstance(entries, list):
            raise TypeError(
                f"coordination entries for {atom_label!r} must be a list"
            )
        normalized.setdefault(element, []).extend(entries)
    return normalized


def load_node_records(json_path):
    with open(json_path) as f:
        data = json.load(f)

    records = []

    for d in data:
        atoms = [
            {**atom, "symbol": normalize_atom_label(atom["symbol"])}
            for atom in d.get("atoms", [])
        ]
        records.append(
            NodeRecord(
                node_id=d.get("node_id", -1),
                smiles=d.get("smiles", ""),
                atoms=atoms,
                bonds=d.get("bonds", []),
                coordination=normalize_coordination(d.get("coordination", {})),
            )
        )

    return records


def build_atom_vocab(records):
    syms = sorted({a["symbol"] for r in records for a in r.atoms})

    # reserve 0 for padding
    return {s: i + 1 for i, s in enumerate(syms)}


def build_coord_vocab(records, max_cn=12):
    keys = set()

    for r in records:
        for elem, vals in r.coordination.items():
            for entry in vals:
                cn = min(int(entry["coordination_number"]), max_cn)
                keys.add(f"{elem}_CN{cn}")

    return {k: i for i, k in enumerate(sorted(keys))}


def record_to_graph(rec, atom_vocab, coord_vocab, max_cn=12):
    n = len(rec.atoms)
    c = len(coord_vocab)

    idx_map = {a["idx"]: i for i, a in enumerate(rec.atoms)}

    # integer atom ids, 0 reserved for padding
    x = np.zeros((n,), dtype=np.int32)

    for i, a in enumerate(rec.atoms):
        x[i] = atom_vocab[a["symbol"]]

    adj = np.zeros((n, n), dtype=np.float32)

    for b in rec.bonds:
        u = idx_map[b["u"]]
        v = idx_map[b["v"]]

        adj[u, v] = 1.0
        adj[v, u] = 1.0

    coord_target = np.zeros((c,), dtype=np.float32)

    for elem, vals in rec.coordination.items():
        for entry in vals:
            cn = min(int(entry["coordination_number"]), max_cn)
            key = f"{elem}_CN{cn}"

            if key in coord_vocab:
                coord_target[coord_vocab[key]] = 1.0

    return GraphRecord(x, adj, coord_target, n, rec.node_id)


class NodeTopologyDataset:
    def __init__(
        self,
        json_path,
        atom_vocab: Optional[Mapping[str, int]] = None,
        coord_vocab: Optional[Mapping[str, int]] = None,
    ):
        records = load_node_records(json_path)

        self.atom_vocab = (
            {str(key): int(value) for key, value in atom_vocab.items()}
            if atom_vocab is not None
            else build_atom_vocab(records)
        )
        self.coord_vocab = (
            {str(key): int(value) for key, value in coord_vocab.items()}
            if coord_vocab is not None
            else build_coord_vocab(records)
        )

        self.graphs = [
            record_to_graph(r, self.atom_vocab, self.coord_vocab)
            for r in records
        ]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        g = self.graphs[idx]

        return {
            "node_x": g.node_features,   # shape [n], int atom ids
            "adj": g.adj,
            "coord_target": g.coord_target,
            "num_nodes": g.num_nodes,
            "node_id": g.node_id,
        }


def build_batch(samples, max_nodes):
    batch = {
        "node_x": [],
        "adj": [],
        "node_mask": [],
        "coord_target": [],
    }

    for s in samples:
        n = s["num_nodes"]
        pad = max_nodes - n
        if pad < 0:
            raise ValueError(
                f"Node graph has {n} nodes but model max_nodes={max_nodes}; "
                "refusing to truncate the node encoder input"
            )

        node_x = np.pad(
            np.asarray(s["node_x"], dtype=np.int32),
            ((0, pad),),
            constant_values=0,
        )

        adj = np.pad(
            np.asarray(s["adj"], dtype=np.float32),
            ((0, pad), (0, pad))
        )

        mask = np.concatenate([
            np.ones(n, dtype=np.float32),
            np.zeros(pad, dtype=np.float32),
        ])

        batch["node_x"].append(node_x)
        batch["adj"].append(adj)
        batch["node_mask"].append(mask)
        batch["coord_target"].append(
            np.asarray(s["coord_target"], dtype=np.float32)
        )

    return {
        key: np.ascontiguousarray(np.stack(values, axis=0))
        for key, values in batch.items()
    }
