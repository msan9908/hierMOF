#!/usr/bin/env python3
"""Prepare combined hMOF, QMOF, WS24 and optional ZINC linkers for MOFENC.

Preserve source motif crosswalks, then train the current MOFENC model.
Use --prepare-only to write the dataset and catalogs without training.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem, RDLogger

from MOFSEG.linker_utils import partition_molecule_into_groups


RDLogger.DisableLog("rdApp.*")


REQUIRED_FIELDS = {
    "standardized_smiles",
    "num_atoms",
    "groups",
    "anchor_atoms",
    "hydrogen_counts",
    "total_charge",
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m MOFENC.prepare_corpus", description=__doc__)
    parser.add_argument(
        "--hmof-data",
        type=Path,
        default=Path("Data_hMOF/processed_linker_map.json"),
    )
    parser.add_argument(
        "--qmof-data",
        type=Path,
        default=Path("../Data_qmof/processed_linker_map.json"),
    )
    parser.add_argument(
        "--ws24-data",
        type=Path,
        default=Path("Data_WS24/processed_linker_map.json"),
    )
    parser.add_argument(
        "--zinc-data",
        type=Path,
        help=(
            "Optional processed ZINC250k JSON. When supplied, ZINC molecules "
            "are trained jointly with hMOF, QMOF, and WS24; this is not "
            "checkpoint pretraining."
        ),
    )
    parser.add_argument(
        "--merged-data",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-motif-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-per-dataset",
        type=int,
        help="Optional deterministic random cap applied independently per dataset",
    )
    duplicate_policy = parser.add_mutually_exclusive_group()
    duplicate_policy.add_argument(
        "--deduplicate",
        dest="deduplicate",
        action="store_true",
        default=True,
        help=(
            "Train once per canonical map-free molecule (default). This also "
            "prevents identical linkers leaking across data splits."
        ),
    )
    duplicate_policy.add_argument(
        "--keep-duplicates",
        dest="deduplicate",
        action="store_false",
        help="Retain repeated molecules as frequency weighting",
    )
    partition_policy = parser.add_mutually_exclusive_group()
    partition_policy.add_argument(
        "--reuse-existing-partitions",
        action="store_true",
        default=True,
        help=(
            "Preserve source motif partitions exactly (default). Canonical "
            "duplicates must have an exact atom/motif crosswalk or preparation "
            "fails."
        ),
    )
    partition_policy.add_argument(
        "--repartition-conflicts",
        action="store_true",
        help=(
            "Explicitly repartition only canonical molecules whose source "
            "partition signatures conflict. Never use this for datasets that "
            "must retain their MOFMOD motif-row assignments."
        ),
    )
    partition_policy.add_argument(
        "--repartition-all",
        action="store_true",
        help=(
            "Explicitly repartition every canonical molecule. Never use this "
            "for datasets that must retain their MOFMOD motif-row assignments."
        ),
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create the combined JSON and manifest without starting training",
    )
    parser.add_argument(
        "--gpu",
        help="CUDA_VISIBLE_DEVICES value, for example 0; omit to use the environment",
    )
    parser.add_argument("--gamma-type", type=float, default=100.0)
    parser.add_argument("--gamma-pair", type=float, default=100.0)
    parser.add_argument("--gamma-charge", type=float, default=10.0)
    return parser.parse_args(argv)


def load_records(path: Path, source: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{source} linker dataset not found: {path}")
    print(f"Loading {source} records from {path} ...", flush=True)
    with path.open() as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"{path} must contain a list of JSON objects")
    bad = [
        index
        for index, record in enumerate(records)
        if not REQUIRED_FIELDS.issubset(record)
    ]
    if bad:
        raise ValueError(
            f"{path} has {len(bad)} records missing required HierAE fields; "
            f"first bad index: {bad[0]}"
        )
    print(f"Loaded {len(records):,} {source} records", flush=True)
    return records


def cap_records(
    records: Sequence[dict],
    maximum: int | None,
    seed: int,
) -> list[tuple[int, dict]]:
    if maximum is None or len(records) <= maximum:
        return list(enumerate(records))
    indices = np.sort(
        np.random.default_rng(seed).choice(
            len(records),
            size=maximum,
            replace=False,
        )
    )
    return [(int(index), records[int(index)]) for index in indices]


def normalize_group(name: str) -> str:
    return re.sub(r"_\d+$", "", str(name))


def canonical_molecule_identity(record: dict) -> str | None:
    """Return canonical isomeric SMILES independent of atom-map IDs/order."""
    smiles = record.get("standardized_smiles") or record.get("original_smiles")
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def map_free_canonical_graph(smiles: str) -> tuple[Chem.Mol, str]:
    """Return the exact processed graph with atom-map numbers removed.

    ``standardized_smiles`` is already the serialization whose parsed atom
    indices define ``groups``, ``anchor_atoms`` and ``hydrogen_counts``.  It
    must therefore not be canonicalized again before repartitioning.  For a
    small class of charge-separated structures, a second RDKit write/parse
    cycle folds a chemically explicit H vertex into its heavy-atom hydrogen
    count.  That changes the graph size and makes an exact source crosswalk
    impossible even though the input record itself is internally consistent.

    Canonical SMILES is still computed separately by
    :func:`canonical_molecule_identity` for deduplication.  This helper is only
    responsible for preserving the graph on which the stored atom-indexed
    metadata was defined.
    """
    graph_smiles = str(smiles or "")
    mol = Chem.MolFromSmiles(graph_smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    had_atom_maps = any(atom.GetAtomMapNum() for atom in mol.GetAtoms())
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)

    if had_atom_maps:
        # Processed schema-v2 inputs are map-free.  Keep compatibility with
        # older inputs by writing once in atom order, then validate strictly.
        graph_smiles = Chem.MolToSmiles(
            mol,
            canonical=False,
            isomericSmiles=True,
        )
        graph = Chem.MolFromSmiles(graph_smiles)
        if graph is None:
            raise ValueError("Could not reparse map-free standardized SMILES")
        if graph.GetNumAtoms() != mol.GetNumAtoms():
            raise ValueError(
                "Removing atom maps changed the processed graph atom count: "
                f"source={mol.GetNumAtoms()}, map_free={graph.GetNumAtoms()}"
            )
        mol = graph

    if any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
        raise ValueError("Map-free canonical graph validation failed")
    if int(mol.GetNumAtoms()) == 0:
        raise ValueError("Map-free standardized graph is empty")
    return mol, graph_smiles


def repartition_standardized_record(record: dict, mol_id: int) -> dict | None:
    """Repartition without a second standardization that can alter resonance.

    Source processed maps are already standardized.  Running Reionizer again
    can choose a different, isomorphic charge/bond representation and destroy
    the direct atom graph needed for a reversible source crosswalk.
    """
    smiles = record.get("standardized_smiles")
    try:
        mol, graph_smiles = map_free_canonical_graph(str(smiles or ""))
    except ValueError:
        return None
    partition = partition_molecule_into_groups(
        mol=mol,
        original_smiles=record.get("original_smiles", smiles),
        standardized_smiles=graph_smiles,
        mol_id=mol_id,
    )
    return asdict(partition) if partition is not None else None


def partition_signature(record: dict) -> tuple[tuple[str, int], ...]:
    """Audit signature for motif-type multiplicities in one partition."""
    counts = Counter(
        normalize_group(group_name) for group_name in record.get("groups", {})
    )
    return tuple(sorted(counts.items()))


def has_inter_motif_bond(record: dict) -> bool:
    if len(record.get("groups", {})) <= 1:
        return True
    mol = Chem.MolFromSmiles(str(record.get("standardized_smiles", "")))
    if mol is None:
        return False
    atom_to_group = [-1] * int(record["num_atoms"])
    for group_id, atoms in enumerate(record["groups"].values()):
        for atom_index in atoms:
            atom_to_group[int(atom_index)] = group_id
    return any(
        atom_to_group[bond.GetBeginAtomIdx()]
        != atom_to_group[bond.GetEndAtomIdx()]
        for bond in mol.GetBonds()
    )


def model_compatible_records(
    records: Sequence[dict],
    min_motif_count: int,
) -> tuple[list[dict], set[str]]:
    """Identify graph-eligible records for the downstream linker catalog."""
    graph_eligible = [record for record in records if has_inter_motif_bond(record)]
    counts = Counter(
        normalize_group(group_name)
        for record in graph_eligible
        for group_name in record.get("groups", {})
    )
    rare = {
        motif_name
        for motif_name, count in counts.items()
        if count < min_motif_count
    }
    compatible = [
        record
        for record in graph_eligible
        if not any(
            normalize_group(group_name) in rare
            for group_name in record.get("groups", {})
        )
    ]
    return compatible, rare


def write_json(path: Path, payload: Any, compact: bool = False) -> None:
    """Atomically write one JSON value, compacting large training artifacts.

    Writing directly to ``path`` can leave a truncated or concatenated-looking
    artifact if a job is killed, or if two jobs target the same output.  A
    process-private temporary file in the destination directory ensures that
    readers see either the previous complete artifact or the new complete one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            if compact:
                json.dump(payload, handle, separators=(",", ":"))
            else:
                json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def molecule_without_atom_maps(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def atom_map_numbers_by_index(smiles: str) -> list[int]:
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    return [int(atom.GetAtomMapNum()) for atom in mol.GetAtoms()]


def atom_index_bijection(
    source_smiles: str,
    target_smiles: str,
    source_groups: dict[str, Sequence[int]] | None = None,
    target_groups: dict[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Map source atom indices to target indices by a full graph isomorphism.

    Atom-map numbers are intentionally ignored: the three segmentation runs
    used different map-number conventions.  The returned mapping is still
    lossless at the atom-index level. Symmetry-equivalent mappings are marked
    as ambiguous; when partitions are available, the mapping with the best
    motif-set agreement is selected and deterministically tie-broken.
    """
    source = molecule_without_atom_maps(source_smiles)
    target = molecule_without_atom_maps(target_smiles)
    if source.GetNumAtoms() != target.GetNumAtoms():
        raise ValueError(
            "Canonical duplicate changed atom count: "
            f"source={source.GetNumAtoms()}, target={target.GetNumAtoms()}"
        )

    max_matches = (
        4096
        if source_groups is not None and target_groups is not None
        else 2
    )
    matches = target.GetSubstructMatches(
        source,
        uniquify=False,
        useChirality=True,
        maxMatches=max_matches,
    )
    used_chirality = True
    if not matches:
        matches = target.GetSubstructMatches(
            source,
            uniquify=False,
            useChirality=False,
            maxMatches=max_matches,
        )
        used_chirality = False
    if not matches or len(matches[0]) != source.GetNumAtoms():
        raise ValueError("No full atom bijection exists between canonical duplicates")

    selected_match = matches[0]
    if source_groups is not None and target_groups is not None and len(matches) > 1:
        source_atom_count = source.GetNumAtoms()
        target_atom_count = target.GetNumAtoms()
        source_group_records = [
            (
                normalize_group(name),
                {
                    int(index)
                    for index in atoms
                    if 0 <= int(index) < source_atom_count
                },
                {
                    int(index)
                    for index in atoms
                    if not 0 <= int(index) < source_atom_count
                },
            )
            for name, atoms in source_groups.items()
        ]
        target_group_records = [
            (
                normalize_group(name),
                {
                    int(index)
                    for index in atoms
                    if 0 <= int(index) < target_atom_count
                },
                {
                    int(index)
                    for index in atoms
                    if not 0 <= int(index) < target_atom_count
                },
            )
            for name, atoms in target_groups.items()
        ]
        source_atom_labels = {}
        target_atom_labels = {}
        for label, atoms, _ in source_group_records:
            for atom_index in atoms:
                source_atom_labels[atom_index] = label
        for label, atoms, _ in target_group_records:
            for atom_index in atoms:
                target_atom_labels[atom_index] = label

        def partition_alignment_score(match: Sequence[int]) -> tuple[int, int, int]:
            same_label_atoms = sum(
                source_atom_labels.get(source_index)
                == target_atom_labels.get(int(target_index))
                for source_index, target_index in enumerate(match)
            )
            exact_groups = 0
            concentrated_overlap = 0
            for source_label, source_atoms, source_invalid in source_group_records:
                mapped = {int(match[index]) for index in source_atoms}
                overlaps = [
                    len(mapped & target_atoms)
                    for target_label, target_atoms, _ in target_group_records
                    if target_label == source_label
                ]
                if overlaps:
                    concentrated_overlap += max(overlaps) ** 2
                if any(
                    not source_invalid
                    and not target_invalid
                    and source_label == target_label
                    and mapped == target_atoms
                    for target_label, target_atoms, target_invalid in target_group_records
                ):
                    exact_groups += 1
            return exact_groups, same_label_atoms, concentrated_overlap

        selected_match = min(
            matches,
            key=lambda match: (
                tuple(-value for value in partition_alignment_score(match)),
                tuple(int(index) for index in match),
            ),
        )

    source_to_target = [int(index) for index in selected_match]
    if len(set(source_to_target)) != len(source_to_target):
        raise ValueError("Atom mapping is not bijective")
    target_to_source = [-1] * len(source_to_target)
    for source_index, target_index in enumerate(source_to_target):
        target_to_source[target_index] = source_index
    if any(index < 0 for index in target_to_source):
        raise ValueError("Inverse atom mapping is incomplete")

    return {
        "source_atom_index_to_combined_atom_index": source_to_target,
        "combined_atom_index_to_source_atom_index": target_to_source,
        "symmetry_ambiguous": len(matches) > 1,
        "isomorphism_search_truncated": len(matches) == max_matches,
        "candidate_isomorphisms_considered": len(matches),
        "chirality_used_for_match": used_chirality,
    }


def add_explicit_motif_metadata(
    record: dict,
    fg_type_map: dict[str, int],
) -> None:
    """Attach stable local motif IDs and atom-to-motif arrays to one linker."""
    num_atoms = int(record["num_atoms"])
    motif_instance_ids = {
        group_name: motif_id
        for motif_id, group_name in enumerate(record["groups"])
    }
    atom_to_motif = [-1] * num_atoms
    motif_instances = {}
    for group_name, atoms_value in record["groups"].items():
        motif_id = int(motif_instance_ids[group_name])
        atoms = sorted({int(index) for index in atoms_value})
        motif_type = normalize_group(group_name)
        for atom_index in atoms:
            if not 0 <= atom_index < num_atoms:
                raise ValueError(
                    f"Group {group_name!r} has out-of-range atom {atom_index}"
                )
            if atom_to_motif[atom_index] >= 0:
                raise ValueError(
                    f"Atom {atom_index} belongs to more than one motif"
                )
            atom_to_motif[atom_index] = motif_id
        motif_instances[str(motif_id)] = {
            "motif_id": motif_id,
            "group_name": group_name,
            "motif_type": motif_type,
            "motif_type_id": int(fg_type_map[motif_type]),
            "atom_indices": atoms,
            "anchor_atom_indices": sorted(
                {int(index) for index in record.get("anchor_atoms", {}).get(group_name, [])}
            ),
        }
    missing = [index for index, motif_id in enumerate(atom_to_motif) if motif_id < 0]
    if missing:
        raise ValueError(f"Atoms missing motif assignment: {missing[:20]}")
    record["motif_instance_ids"] = motif_instance_ids
    record["motif_instances"] = motif_instances
    record["atom_to_motif_id"] = atom_to_motif
    record["motif_row_id_by_atom_index"] = list(atom_to_motif)
    record["atom_map_number_by_atom_index"] = atom_map_numbers_by_index(
        record["standardized_smiles"]
    )

    combined_mol = molecule_without_atom_maps(record["standardized_smiles"])
    record["canonical_atom_id_by_atom_index"] = [
        int(rank)
        for rank in Chem.CanonicalRankAtoms(
            combined_mol,
            breakTies=True,
            includeChirality=True,
        )
    ]


def partition_index_validation(record: dict) -> dict[str, Any]:
    """Audit whether processed motif indices match the parsed atom graph."""
    mol = molecule_without_atom_maps(record["standardized_smiles"])
    parsed_num_atoms = int(mol.GetNumAtoms())
    declared_num_atoms = int(record.get("num_atoms", parsed_num_atoms))
    owners: list[list[int]] = [[] for _ in range(parsed_num_atoms)]
    invalid_by_group: dict[str, list[int]] = {}
    for motif_id, (group_name, atom_values) in enumerate(
        record.get("groups", {}).items()
    ):
        invalid = []
        for raw_index in atom_values:
            atom_index = int(raw_index)
            if 0 <= atom_index < parsed_num_atoms:
                owners[atom_index].append(motif_id)
            else:
                invalid.append(atom_index)
        if invalid:
            invalid_by_group[str(group_name)] = sorted(set(invalid))
    unassigned = [index for index, motif_ids in enumerate(owners) if not motif_ids]
    multiply_assigned = {
        str(index): motif_ids
        for index, motif_ids in enumerate(owners)
        if len(motif_ids) > 1
    }
    valid = (
        declared_num_atoms == parsed_num_atoms
        and not invalid_by_group
        and not unassigned
        and not multiply_assigned
    )
    return {
        "valid": valid,
        "declared_num_atoms": declared_num_atoms,
        "parsed_num_atoms": parsed_num_atoms,
        "invalid_atom_indices_by_group": invalid_by_group,
        "unassigned_parsed_atom_indices": unassigned,
        "multiply_assigned_parsed_atom_indices": multiply_assigned,
    }


def motif_instance_crosswalk(source: dict, combined: dict) -> dict[str, Any]:
    """Build source-group to combined-motif mappings through atom identity."""
    if (
        source["standardized_smiles"] == combined["standardized_smiles"]
        and source["groups"] == combined["groups"]
        and int(source["num_atoms"]) == int(combined["num_atoms"])
    ):
        num_atoms = int(source["num_atoms"])
        source_motifs = []
        source_atom_to_motif = [-1] * num_atoms
        source_to_combined_motif = {}
        for motif_id, (group_name, atom_values) in enumerate(
            source["groups"].items()
        ):
            atoms = sorted({int(index) for index in atom_values})
            for atom_index in atoms:
                source_atom_to_motif[atom_index] = motif_id
            source_to_combined_motif[str(motif_id)] = motif_id
            source_motifs.append(
                {
                    "source_motif_id": motif_id,
                    "source_group_name": group_name,
                    "source_motif_type": normalize_group(group_name),
                    "source_atom_indices": atoms,
                    "valid_source_atom_indices": atoms,
                    "invalid_source_atom_indices": [],
                    "combined_atom_indices": atoms,
                    "combined_motif_overlaps": [
                        {
                            "combined_motif_id": motif_id,
                            "overlap_atom_count": len(atoms),
                            "combined_atom_indices": atoms,
                        }
                    ],
                    "exact_combined_motif_id": motif_id,
                }
            )
        return {
            "source_atom_index_to_combined_atom_index": list(range(num_atoms)),
            "combined_atom_index_to_source_atom_index": list(range(num_atoms)),
            "source_atom_to_source_motif_id": source_atom_to_motif,
            "source_motifs": source_motifs,
            "source_motif_id_to_combined_motif_id": source_to_combined_motif,
            "combined_motif_to_source_motif_ids": {
                str(motif_id): [motif_id]
                for motif_id in range(len(source_motifs))
            },
            "num_atoms": num_atoms,
            "num_motifs": len(source["groups"]),
            "symmetry_ambiguous": False,
            "isomorphism_search_truncated": False,
            "candidate_isomorphisms_considered": 1,
            "chirality_used_for_match": True,
            "mapping_method": "identical_processed_record_atom_order",
            "source_partition_validation": partition_index_validation(source),
            "combined_partition_validation": partition_index_validation(combined),
            "partition_is_exact": True,
        }
    source_validation = partition_index_validation(source)
    combined_validation = partition_index_validation(combined)
    atom_mapping = atom_index_bijection(
        source["standardized_smiles"],
        combined["standardized_smiles"],
        source_groups=source["groups"],
        target_groups=combined["groups"],
    )
    atom_mapping["mapping_method"] = "full_graph_isomorphism"
    source_to_combined = atom_mapping[
        "source_atom_index_to_combined_atom_index"
    ]
    combined_groups = {
        int(motif_id): set(int(index) for index in info["atom_indices"])
        for motif_id, info in combined["motif_instances"].items()
    }
    combined_motif_types = {
        int(motif_id): str(info["motif_type"])
        for motif_id, info in combined["motif_instances"].items()
    }
    source_motifs = []
    combined_to_source: dict[int, list[int]] = defaultdict(list)
    parsed_source_atom_count = len(source_to_combined)
    source_atom_to_motif = [-1] * parsed_source_atom_count
    multiply_assigned_atoms: dict[str, list[int]] = defaultdict(list)

    for source_motif_id, (group_name, atom_values) in enumerate(
        source["groups"].items()
    ):
        source_atoms = sorted({int(index) for index in atom_values})
        valid_source_atoms = [
            index for index in source_atoms if 0 <= index < parsed_source_atom_count
        ]
        invalid_source_atoms = [
            index for index in source_atoms if not 0 <= index < parsed_source_atom_count
        ]
        mapped_atoms = sorted(
            source_to_combined[index] for index in valid_source_atoms
        )
        mapped_set = set(mapped_atoms)
        overlaps = []
        for combined_motif_id, combined_atoms in combined_groups.items():
            overlap = sorted(mapped_set & combined_atoms)
            if overlap:
                overlaps.append(
                    {
                        "combined_motif_id": combined_motif_id,
                        "overlap_atom_count": len(overlap),
                        "combined_atom_indices": overlap,
                    }
                )
                combined_to_source[combined_motif_id].append(source_motif_id)
        for atom_index in valid_source_atoms:
            if source_atom_to_motif[atom_index] >= 0:
                multiply_assigned_atoms[str(atom_index)].extend(
                    [source_atom_to_motif[atom_index], source_motif_id]
                )
            else:
                source_atom_to_motif[atom_index] = source_motif_id
        exact = [
            item["combined_motif_id"]
            for item in overlaps
            if not invalid_source_atoms
            and mapped_set == combined_groups[item["combined_motif_id"]]
            and normalize_group(group_name)
            == combined_motif_types[item["combined_motif_id"]]
        ]
        source_motifs.append(
            {
                "source_motif_id": source_motif_id,
                "source_group_name": group_name,
                "source_motif_type": normalize_group(group_name),
                "source_atom_indices": source_atoms,
                "valid_source_atom_indices": valid_source_atoms,
                "invalid_source_atom_indices": invalid_source_atoms,
                "combined_atom_indices": mapped_atoms,
                "combined_motif_overlaps": overlaps,
                "exact_combined_motif_id": exact[0] if len(exact) == 1 else None,
            }
        )

    unassigned_source_atoms = [
        index
        for index, motif_id in enumerate(source_atom_to_motif)
        if motif_id < 0
    ]
    if multiply_assigned_atoms:
        source_validation["multiply_assigned_parsed_atom_indices"] = {
            atom_index: sorted(set(motif_ids))
            for atom_index, motif_ids in multiply_assigned_atoms.items()
        }
    if unassigned_source_atoms:
        source_validation["unassigned_parsed_atom_indices"] = (
            unassigned_source_atoms
        )
    source_validation["valid"] = bool(
        source_validation["declared_num_atoms"]
        == source_validation["parsed_num_atoms"]
        and not source_validation["invalid_atom_indices_by_group"]
        and not source_validation["unassigned_parsed_atom_indices"]
        and not source_validation["multiply_assigned_parsed_atom_indices"]
    )
    atom_mapping["source_atom_to_source_motif_id"] = source_atom_to_motif
    atom_mapping["source_atom_map_number_by_atom_index"] = (
        atom_map_numbers_by_index(source["standardized_smiles"])
    )
    atom_mapping["combined_atom_map_number_by_atom_index"] = (
        atom_map_numbers_by_index(combined["standardized_smiles"])
    )
    atom_mapping["source_motifs"] = source_motifs
    atom_mapping["combined_motif_to_source_motif_ids"] = {
        str(motif_id): sorted(source_ids)
        for motif_id, source_ids in sorted(combined_to_source.items())
    }
    atom_mapping["source_motif_id_to_combined_motif_id"] = {
        str(motif["source_motif_id"]): int(motif["exact_combined_motif_id"])
        for motif in source_motifs
        if motif["exact_combined_motif_id"] is not None
    }
    atom_mapping["source_partition_validation"] = source_validation
    atom_mapping["combined_partition_validation"] = combined_validation
    atom_mapping["partition_is_exact"] = (
        source_validation["valid"]
        and combined_validation["valid"]
        and all(
            motif["exact_combined_motif_id"] is not None
            for motif in source_motifs
        )
        and all(
            len(set(source_ids)) == 1
            for source_ids in combined_to_source.values()
        )
    )
    return atom_mapping


def load_fg_type_map(dataset_path: Path) -> dict[str, int]:
    path = dataset_path.parent / "fg_type_map.json"
    if not path.exists():
        return {}
    with path.open() as handle:
        data = json.load(handle)
    return {
        str(name): int(identifier)
        for name, identifier in data.items()
    }


def motif_id_audit(
    paths: dict[str, Path],
) -> tuple[dict[str, dict[str, int]], dict[str, dict]]:
    maps = {source: load_fg_type_map(path) for source, path in paths.items()}
    comparisons = {}
    source_fields = tuple(paths)
    for left_index, left in enumerate(source_fields):
        for right in source_fields[left_index + 1 :]:
            shared = sorted(set(maps[left]) & set(maps[right]))
            comparisons[f"{left}__{right}"] = {
                "shared_motif_names": len(shared),
                "shared_names_with_different_local_ids": sum(
                    maps[left][name] != maps[right][name] for name in shared
                ),
                "examples": [
                    {
                        "motif": name,
                        f"{left}_local_id": maps[left][name],
                        f"{right}_local_id": maps[right][name],
                    }
                    for name in shared[:25]
                    if maps[left][name] != maps[right][name]
                ],
            }
    return maps, comparisons


def merge_datasets(args: argparse.Namespace) -> tuple[list[dict], dict, dict]:
    paths = {
        "hmof": args.hmof_data,
        "qmof": args.qmof_data,
        "ws24": args.ws24_data,
    }
    if args.zinc_data is not None:
        paths["zinc"] = args.zinc_data
    source_fields = tuple(paths)
    occurrences_by_identity: dict[str, list[dict]] = defaultdict(list)
    selected_counts = {}
    input_counts = {}
    smiles_by_source: dict[str, set[str]] = {}
    canonicalization_failures = []

    for source_index, source in enumerate(source_fields):
        raw = load_records(paths[source], source)
        selected = cap_records(
            raw,
            args.max_per_dataset,
            args.seed + 1009 * source_index,
        )
        input_counts[source] = len(raw)
        selected_counts[source] = len(selected)
        smiles_by_source[source] = set()
        for source_record_index, record in selected:
            identity = canonical_molecule_identity(record)
            if identity is None:
                canonicalization_failures.append(
                    {
                        "source_dataset": source,
                        "source_record_index": source_record_index,
                        "source_record_id": record.get("id", source_record_index),
                    }
                )
                continue
            smiles_by_source[source].add(identity)
            occurrences_by_identity[identity].append(
                {
                    "source_dataset": source,
                    "source_record_index": source_record_index,
                    "source_record_id": record.get("id", source_record_index),
                    "record": record,
                    "partition_signature": partition_signature(record),
                }
            )

    records_before_zinc_partition_filter = sum(
        map(len, occurrences_by_identity.values())
    )
    conflict_identities = [
        identity
        for identity, occurrences in occurrences_by_identity.items()
        if len({item["partition_signature"] for item in occurrences}) > 1
    ]
    conflict_identity_set = set(conflict_identities)
    conflict_examples = []
    for identity in conflict_identities[:25]:
        occurrences = occurrences_by_identity[identity]
        signatures = Counter(item["partition_signature"] for item in occurrences)
        conflict_examples.append(
            {
                "canonical_smiles": identity,
                "occurrences": len(occurrences),
                "sources": sorted(
                    {item["source_dataset"] for item in occurrences}
                ),
                "partition_signatures": [
                    {"signature": signature, "count": count}
                    for signature, count in signatures.most_common()
                ],
            }
        )

    repartition_cache: dict[str, dict] = {}
    repartition_failures = []

    def common_partition(identity: str, representative: dict) -> dict | None:
        if args.reuse_existing_partitions:
            return dict(representative)
        if not args.repartition_all and identity not in conflict_identity_set:
            return dict(representative)
        if identity not in repartition_cache:
            try:
                partition = repartition_standardized_record(
                    representative,
                    mol_id=len(repartition_cache) + 1,
                )
            except Exception as exc:
                partition = None
                repartition_failures.append(
                    {
                        "canonical_smiles": identity,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            if partition is None and not any(
                item["canonical_smiles"] == identity
                for item in repartition_failures
            ):
                repartition_failures.append(
                    {
                        "canonical_smiles": identity,
                        "error": "partitioner returned None",
                    }
                )
            repartition_cache[identity] = partition
        partition = repartition_cache[identity]
        return dict(partition) if partition is not None else None

    merged: list[dict] = []
    combined_by_identity: dict[str, dict] = {}
    next_combined_linker_type_id = 1
    for identity in sorted(occurrences_by_identity):
        occurrences = occurrences_by_identity[identity]
        representative = occurrences[0]["record"]
        source_counts = Counter(
            item["source_dataset"] for item in occurrences
        )
        source_names = [
            source for source in source_fields if source_counts[source]
        ]
        first_occurrence_by_source = {
            source: next(
                item
                for item in occurrences
                if item["source_dataset"] == source
            )
            for source in source_names
        }
        if args.deduplicate:
            candidate_occurrences = [occurrences[0]]
        else:
            candidate_occurrences = occurrences

        common_record = None
        identity_combined_id = None
        for occurrence in candidate_occurrences:
            if args.reuse_existing_partitions and not args.deduplicate:
                record = dict(occurrence["record"])
            else:
                record = common_partition(identity, representative)
            if record is None:
                continue
            if common_record is None:
                common_record = record
                combined_by_identity[identity] = common_record
                identity_combined_id = next_combined_linker_type_id
                next_combined_linker_type_id += 1
            combined_linker_type_id = int(identity_combined_id)
            record["canonical_smiles"] = identity
            record["id"] = combined_linker_type_id
            record["combined_linker_type_id"] = combined_linker_type_id
            record["source_dataset"] = occurrence["source_dataset"]
            record["source_record_id"] = occurrence["source_record_id"]
            record["source_record_index"] = occurrence["source_record_index"]
            record["source_datasets"] = source_names
            record["source_dataset_counts"] = {
                source: int(source_counts[source]) for source in source_names
            }
            record["source_record_ids"] = {
                source: first_occurrence_by_source[source]["source_record_id"]
                for source in source_names
            }
            record["source_record_indices"] = {
                source: int(
                    first_occurrence_by_source[source]["source_record_index"]
                )
                for source in source_names
            }
            record["source_occurrence_count"] = len(occurrences)
            merged.append(record)

    # ``id`` is a linker *type* ID used directly by MOFMOD.  It is shared by
    # deliberately retained duplicate training rows; ``training_record_id``
    # is the unique row identity.
    for training_record_id, record in enumerate(merged, start=1):
        record["training_record_id"] = training_record_id
        record["combined_id"] = int(record["combined_linker_type_id"])

    motif_labels = sorted(
        {
            normalize_group(group_name)
            for record in merged
            for group_name in record.get("groups", {})
        }
    )
    global_fg_type_map = {
        label: identifier
        for identifier, label in enumerate(motif_labels, start=1)
    }
    for record in merged:
        add_explicit_motif_metadata(record, global_fg_type_map)
    # Point at the fully annotated record used to generate each type latent.
    annotated_by_identity = {}
    for record in merged:
        annotated_by_identity.setdefault(record["canonical_smiles"], record)
    combined_by_identity = annotated_by_identity

    source_id_crosswalk: dict[str, dict[str, int]] = {
        source: {} for source in source_fields
    }
    occurrence_crosswalk = []
    crosswalk_failures = []
    exact_partition_count = 0
    nonexact_crosswalks = []
    invalid_source_partition_count = 0
    symmetry_ambiguous_count = 0
    excluded_zinc_records = []
    excluded_zinc_occurrence_keys = set()
    for identity in sorted(combined_by_identity):
        combined = combined_by_identity[identity]
        combined_id = int(combined["combined_linker_type_id"])
        for occurrence in occurrences_by_identity[identity]:
            source = occurrence["source_dataset"]
            source_id = str(occurrence["source_record_id"])
            try:
                mapping = motif_instance_crosswalk(
                    occurrence["record"],
                    combined,
                )
            except Exception as exc:
                if source == "zinc":
                    excluded_zinc_records.append(
                        {
                            "source_dataset": source,
                            "source_linker_type_id": occurrence[
                                "source_record_id"
                            ],
                            "source_record_index": int(
                                occurrence["source_record_index"]
                            ),
                            "combined_linker_type_id": combined_id,
                            "canonical_smiles": identity,
                            "reason": "atom/motif crosswalk generation failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    excluded_zinc_occurrence_keys.add(
                        (source, int(occurrence["source_record_index"]))
                    )
                    continue
                crosswalk_failures.append(
                    {
                        "source_dataset": source,
                        "source_linker_type_id": occurrence["source_record_id"],
                        "combined_linker_type_id": combined_id,
                        "canonical_smiles": identity,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if not mapping["partition_is_exact"]:
                if source == "zinc":
                    excluded_zinc_records.append(
                        {
                            "source_dataset": source,
                            "source_linker_type_id": occurrence[
                                "source_record_id"
                            ],
                            "source_record_index": int(
                                occurrence["source_record_index"]
                            ),
                            "combined_linker_type_id": combined_id,
                            "canonical_smiles": identity,
                            "reason": (
                                "source Zinc motif partition is not an exact "
                                "match to the canonical representative"
                            ),
                            "source_partition_validation": mapping[
                                "source_partition_validation"
                            ],
                            "combined_partition_validation": mapping[
                                "combined_partition_validation"
                            ],
                            "source_motifs": mapping["source_motifs"],
                        }
                    )
                    excluded_zinc_occurrence_keys.add(
                        (source, int(occurrence["source_record_index"]))
                    )
                    continue
                nonexact_crosswalks.append(
                    {
                        "source_dataset": source,
                        "source_linker_type_id": occurrence["source_record_id"],
                        "combined_linker_type_id": combined_id,
                        "canonical_smiles": identity,
                        "source_partition_validation": mapping[
                            "source_partition_validation"
                        ],
                        "combined_partition_validation": mapping[
                            "combined_partition_validation"
                        ],
                    }
                )
                continue

            existing = source_id_crosswalk[source].get(source_id)
            if existing is not None and existing != combined_id:
                raise ValueError(
                    f"{source} source linker ID {source_id} maps to both "
                    f"combined IDs {existing} and {combined_id}"
                )
            source_id_crosswalk[source][source_id] = combined_id
            exact_partition_count += 1
            invalid_source_partition_count += int(
                not mapping.get(
                    "source_partition_validation",
                    {"valid": True},
                )["valid"]
            )
            symmetry_ambiguous_count += int(mapping["symmetry_ambiguous"])
            occurrence_crosswalk.append(
                {
                    "source_dataset": source,
                    "source_record_index": int(occurrence["source_record_index"]),
                    "source_linker_type_id": occurrence["source_record_id"],
                    "combined_linker_type_id": combined_id,
                    "canonical_smiles": identity,
                    **mapping,
                }
            )

    if crosswalk_failures:
        example = crosswalk_failures[0]
        raise RuntimeError(
            "Atom/motif crosswalk generation failed for "
            f"{len(crosswalk_failures)} source linker records. First: {example}"
        )
    if nonexact_crosswalks:
        example = nonexact_crosswalks[0]
        raise RuntimeError(
            "Exact source-motif -> combined-motif mapping is required for "
            "MOFMOD, but failed for "
            f"{len(nonexact_crosswalks)} source linker records. First: {example}. "
            "The source datasets must be regenerated with the same partitioning "
            "scheme; no repartitioning or overlap fallback is allowed."
        )

    if excluded_zinc_records:
        print(
            "Warning: excluding "
            f"{len(excluded_zinc_records)} Zinc linker occurrence(s) from "
            "combined training because their exact atom/motif crosswalk does "
            "not match the canonical representative. Matching MOF-source "
            "records are retained; excluded Zinc IDs and details will be "
            "recorded in the manifest and registry.",
            flush=True,
        )
        for identity, occurrences in list(occurrences_by_identity.items()):
            kept_occurrences = [
                occurrence
                for occurrence in occurrences
                if (
                    occurrence["source_dataset"],
                    int(occurrence["source_record_index"]),
                )
                not in excluded_zinc_occurrence_keys
            ]
            if not kept_occurrences:
                raise RuntimeError(
                    "Zinc partition filtering removed every occurrence for "
                    f"canonical linker {identity}; refusing to emit an empty type."
                )
            occurrences_by_identity[identity] = kept_occurrences

        merged = [
            record
            for record in merged
            if (
                record["source_dataset"],
                int(record["source_record_index"]),
            )
            not in excluded_zinc_occurrence_keys
        ]
        for record in merged:
            occurrences = occurrences_by_identity[record["canonical_smiles"]]
            source_counts = Counter(
                occurrence["source_dataset"] for occurrence in occurrences
            )
            source_names = [
                source for source in source_fields if source_counts[source]
            ]
            first_occurrence_by_source = {
                source: next(
                    occurrence
                    for occurrence in occurrences
                    if occurrence["source_dataset"] == source
                )
                for source in source_names
            }
            record["source_datasets"] = source_names
            record["source_dataset_counts"] = {
                source: int(source_counts[source]) for source in source_names
            }
            record["source_record_ids"] = {
                source: first_occurrence_by_source[source]["source_record_id"]
                for source in source_names
            }
            record["source_record_indices"] = {
                source: int(
                    first_occurrence_by_source[source]["source_record_index"]
                )
                for source in source_names
            }
            record["source_occurrence_count"] = len(occurrences)

        for training_record_id, record in enumerate(merged, start=1):
            record["training_record_id"] = training_record_id
            record["combined_id"] = int(record["combined_linker_type_id"])

        motif_labels = sorted(
            {
                normalize_group(group_name)
                for record in merged
                for group_name in record.get("groups", {})
            }
        )
        global_fg_type_map = {
            label: identifier
            for identifier, label in enumerate(motif_labels, start=1)
        }
        for record in merged:
            add_explicit_motif_metadata(record, global_fg_type_map)
        combined_by_identity = {}
        for record in merged:
            combined_by_identity.setdefault(record["canonical_smiles"], record)

    # Counts and overlap summaries describe occurrences that remain eligible
    # for training after Zinc partition-conflict filtering.
    before_deduplication = sum(map(len, occurrences_by_identity.values()))
    removed_by_source: Counter[str] = Counter()
    smiles_by_source = {source: set() for source in source_fields}
    for identity, occurrences in occurrences_by_identity.items():
        for occurrence in occurrences:
            smiles_by_source[occurrence["source_dataset"]].add(identity)
        if args.deduplicate:
            for duplicate in occurrences[1:]:
                removed_by_source[duplicate["source_dataset"]] += 1

    registry = {
        "schema_version": 2,
        "source_datasets": list(source_fields),
        "linker_identity": (
            "RDKit canonical isomeric SMILES after removing atom-map numbers"
        ),
        "linker_type_id_semantics": (
            "global combined linker type ID; identical canonical molecules share it"
        ),
        "motif_type_id_semantics": (
            "global ID of normalized motif label; local motif IDs index latent rows"
        ),
        "motif_row_id_semantics": (
            "zero-based local row in encode_full()['h_f'] for one combined linker type"
        ),
        "fg_type_map": global_fg_type_map,
        "source_linker_type_id_to_combined": source_id_crosswalk,
        "source_occurrences": occurrence_crosswalk,
        "counts": {
            "combined_linker_types": len(combined_by_identity),
            "global_motif_types": len(global_fg_type_map),
            "source_occurrences": len(occurrence_crosswalk),
            "exact_partition_crosswalks": exact_partition_count,
            "nonexact_partition_crosswalks": (
                len(occurrence_crosswalk) - exact_partition_count
            ),
            "invalid_source_partition_crosswalks": (
                invalid_source_partition_count
            ),
            "symmetry_ambiguous_atom_isomorphisms": symmetry_ambiguous_count,
            "excluded_zinc_partition_conflict_occurrences": len(
                excluded_zinc_records
            ),
        },
        "excluded_zinc_source_occurrences": excluded_zinc_records,
    }

    overlap = {}
    for left_index, left in enumerate(source_fields):
        for right in source_fields[left_index + 1 :]:
            overlap[f"{left}__{right}"] = len(
                smiles_by_source[left] & smiles_by_source[right]
            )

    _, local_id_comparisons = motif_id_audit(paths)
    manifest = {
        "sources": {
            source: {
                "path": str(paths[source].resolve()),
                "input_records": input_counts[source],
                "selected_records": selected_counts[source],
                "included_records_after_partition_filter": sum(
                    1
                    for occurrences in occurrences_by_identity.values()
                    for occurrence in occurrences
                    if occurrence["source_dataset"] == source
                ),
                "excluded_zinc_partition_conflict_records": (
                    len(excluded_zinc_records) if source == "zinc" else 0
                ),
                "unique_canonical_map_free_smiles": len(smiles_by_source[source]),
            }
            for source in source_fields
        },
        "max_per_dataset": args.max_per_dataset,
        "seed": args.seed,
        "deduplicated": bool(args.deduplicate),
        "deduplication_identity": (
            "RDKit canonical isomeric SMILES after removing atom-map numbers"
        ),
        "repartition_policy": (
            "none"
            if args.reuse_existing_partitions
            else "all" if args.repartition_all else "conflicts_only"
        ),
        "motif_identity_rule": (
            "normalized motif name; source-local fg_type_map numeric IDs are ignored"
        ),
        "source_local_motif_id_audit": local_id_comparisons,
        "canonicalization_failures": canonicalization_failures,
        "records_before_deduplication": before_deduplication,
        "records_before_zinc_partition_filter": (
            records_before_zinc_partition_filter
        ),
        "zinc_partition_conflict_records_excluded": len(
            excluded_zinc_records
        ),
        "excluded_zinc_source_occurrences": excluded_zinc_records,
        "records_after_deduplication": len(merged),
        "deduplicates_removed_by_source": dict(removed_by_source),
        "pairwise_canonical_smiles_overlap": overlap,
        "canonical_molecules_with_conflicting_original_partitions": len(
            conflict_identities
        ),
        "original_partition_conflict_examples": conflict_examples,
        "repartition_failures": repartition_failures,
        "mofmod_registry_counts": registry["counts"],
    }
    return merged, manifest, registry


def write_merged_dataset(
    records: Sequence[dict],
    manifest: dict,
    registry: dict,
    path: Path,
    min_motif_count: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    compact_large_outputs = len(records) >= 100_000
    write_json(path, list(records), compact=compact_large_outputs)
    motif_vocab = {"<PAD>": 0}
    for record in records:
        for group_name in record.get("groups", {}):
            motif_name = normalize_group(group_name)
            if motif_name not in motif_vocab:
                motif_vocab[motif_name] = len(motif_vocab)
    vocab_path = path.with_name(path.stem + "_motif_vocab_pre_filter.json")
    with vocab_path.open("w") as handle:
        json.dump(motif_vocab, handle, indent=2)
        handle.write("\n")
    by_source_dir = path.with_name(path.stem + "_by_source")
    by_source_dir.mkdir(parents=True, exist_ok=True)
    harmonized_source_outputs = {}
    for source in registry["source_datasets"]:
        source_records = []
        seen_identities = set()
        for record in records:
            if source not in record.get("source_datasets", []):
                continue
            identity = record.get("canonical_smiles")
            if identity in seen_identities:
                continue
            seen_identities.add(identity)
            source_record = dict(record)
            source_record["source_dataset"] = source
            source_record["source_membership_dataset"] = source
            source_record["source_record_id"] = source_record.get(
                "source_record_ids", {}
            ).get(source)
            source_record["source_record_index"] = source_record.get(
                "source_record_indices", {}
            ).get(source)
            source_records.append(source_record)
        source_path = by_source_dir / f"{source}.json"
        write_json(
            source_path,
            source_records,
            compact=len(source_records) >= 100_000,
        )
        harmonized_source_outputs[source] = {
            "path": str(source_path.resolve()),
            "unique_canonical_molecules": len(source_records),
        }
    manifest["combined_motif_vocab_pre_filter"] = {
        "path": str(vocab_path.resolve()),
        "size_including_padding": len(motif_vocab),
        "identity": "normalized motif name",
    }
    manifest["harmonized_datasets_by_source"] = harmonized_source_outputs

    mofmod_dir = path.with_name(path.stem + "_mofmod")
    mofmod_dir.mkdir(parents=True, exist_ok=True)
    compatible_records, rare_motifs = model_compatible_records(
        records,
        min_motif_count=min_motif_count,
    )
    compatible_ids = sorted(
        {int(record["combined_linker_type_id"]) for record in compatible_records}
    )
    compatible_type_records = []
    seen_compatible_ids = set()
    for record in compatible_records:
        linker_type_id = int(record["combined_linker_type_id"])
        if linker_type_id in seen_compatible_ids:
            continue
        seen_compatible_ids.add(linker_type_id)
        compatible_type_records.append(record)
    compatible_path = mofmod_dir / "processed_linker_map.json"
    fg_type_map_path = mofmod_dir / "fg_type_map.json"
    linker_map_path = mofmod_dir / "linker_map.json"
    source_id_path = mofmod_dir / "source_linker_id_crosswalk.json"
    registry_path = mofmod_dir / "atom_motif_crosswalk.json"
    write_json(
        compatible_path,
        compatible_type_records,
        compact=len(compatible_type_records) >= 100_000,
    )
    registry["model_compatible_combined_linker_type_ids"] = compatible_ids
    registry["training_filter"] = {
        "min_motif_count": int(min_motif_count),
        "rare_motif_types": sorted(rare_motifs),
        "compatible_training_rows": len(compatible_records),
        "compatible_linker_types": len(compatible_ids),
    }
    with fg_type_map_path.open("w") as handle:
        json.dump(registry["fg_type_map"], handle, indent=2)
        handle.write("\n")
    linker_map = {
        record["canonical_smiles"]: int(record["combined_linker_type_id"])
        for record in compatible_type_records
    }
    write_json(
        linker_map_path,
        linker_map,
        compact=len(linker_map) >= 100_000,
    )
    source_id_count = sum(
        len(mapping)
        for mapping in registry["source_linker_type_id_to_combined"].values()
    )
    write_json(
        source_id_path,
        registry["source_linker_type_id_to_combined"],
        compact=source_id_count >= 100_000,
    )
    write_json(
        registry_path,
        registry,
        compact=len(registry["source_occurrences"]) >= 100_000,
    )
    manifest["mofmod_artifacts"] = {
        "processed_linker_map": str(compatible_path.resolve()),
        "linker_map": str(linker_map_path.resolve()),
        "fg_type_map": str(fg_type_map_path.resolve()),
        "source_linker_id_crosswalk": str(source_id_path.resolve()),
        "atom_motif_crosswalk": str(registry_path.resolve()),
    }
    manifest_path = path.with_name(path.stem + "_manifest.json")
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(f"Combined records: {len(records)}")
    print(f"Wrote {path}")
    print(f"Wrote {vocab_path}")
    print(f"Wrote harmonized source datasets under {by_source_dir}")
    print(f"Wrote MOFMOD ID/atom registry under {mofmod_dir}")
    print(f"Wrote {manifest_path}")
    return manifest_path


def train(args: argparse.Namespace, manifest_path: Path) -> int:
    command = [
        sys.executable, "-m", "MOFENC.train",
        "--data", str(args.merged_data.resolve()),
        "--save-dir", str(args.save_dir.resolve()),
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--seed", str(args.seed),
        "--min-motif-count", str(args.min_motif_count),
        "--gamma-type", str(args.gamma_type),
        "--gamma-pair", str(args.gamma_pair),
        "--gamma-charge", str(args.gamma_charge),
        "--disable-early-stopping",
    ]
    if args.gpu is not None:
        command.extend(["--gpu", args.gpu])

    with manifest_path.open() as handle:
        manifest = json.load(handle)
    manifest["training"] = {
        "architecture_family": "latent_utility_v1",
        "entry_point": "MOFENC.train",
        "initialization": "random",
        "save_dir": str(args.save_dir.resolve()),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "min_motif_count": args.min_motif_count,
        "loss_weights": {
            "gamma_type": args.gamma_type,
            "gamma_pair": args.gamma_pair,
            "gamma_charge": args.gamma_charge,
        },
        "early_stopping": False,
        "command": command,
    }
    args.save_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.save_dir / "combined_training_manifest.json", manifest)
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    return subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=env).returncode


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.repartition_all or args.repartition_conflicts:
        # Repartitioning is opt-in. The default preserves the exact source
        # motif rows required by MOFMOD.
        args.reuse_existing_partitions = False
    source_tag = (
        "hmof_qmof_ws24_zinc"
        if args.zinc_data is not None
        else "hmof_qmof_ws24"
    )
    if args.merged_data is None:
        args.merged_data = Path(
            f"outputs/combined_cg_training/{source_tag}_processed_linkers.json"
        )
    if args.save_dir is None:
        args.save_dir = Path(f"models/MOFENC_{source_tag}")
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be positive")
    if args.min_motif_count < 1:
        raise ValueError("--min-motif-count must be positive")
    if args.max_per_dataset is not None and args.max_per_dataset < 1:
        raise ValueError("--max-per-dataset must be positive")
    if args.reuse_existing_partitions and not args.deduplicate:
        raise ValueError(
            "--keep-duplicates and --reuse-existing-partitions cannot be used "
            "together: one linker type could then have multiple incompatible "
            "motif-latent row assignments."
        )
    if not args.prepare_only and args.save_dir.exists() and (
        not args.save_dir.is_dir() or any(args.save_dir.iterdir())
    ):
        raise FileExistsError(
            f"Training output already exists: {args.save_dir}. Use a fresh directory, "
            "or resume an existing MOFENC run with train_mofenc.py --resume."
        )
    records, manifest, registry = merge_datasets(args)
    if len(records) < max(10, args.batch_size * 2):
        raise ValueError("Combined dataset is too small for train/validation/test splits")
    manifest_path = write_merged_dataset(
        records,
        manifest,
        registry,
        args.merged_data,
        min_motif_count=args.min_motif_count,
    )
    if args.prepare_only:
        print("Preparation complete (--prepare-only); training was not started")
        return 0
    # Training reloads the merged artifact.  Do not retain the much larger
    # Python merge/crosswalk object graphs while MolData and XLA are allocated.
    del records, manifest, registry
    gc.collect()
    return train(args, manifest_path)


if __name__ == "__main__":
    raise SystemExit(main())
