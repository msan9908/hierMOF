import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from ase import Atoms
from ase.io import read
from pymatgen.core.structure import Structure

from MOFSEG.pipeline import (
    MofRecord,
    SegmentationConfig,
    preprocess_records,
)


def _find_ws24_paths(dataset_dir: str):
    root = Path(dataset_dir)

    if (root / "CIFs").is_dir():
        ws24_dir = root
        cif_dir = root / "CIFs"
    elif (root / "data_sets" / "WS24s" / "CIFs").is_dir():
        ws24_dir = root / "data_sets" / "WS24s"
        cif_dir = ws24_dir / "CIFs"
    elif (root / "WS24s" / "CIFs").is_dir():
        ws24_dir = root / "WS24s"
        cif_dir = ws24_dir / "CIFs"
    else:
        raise FileNotFoundError(
            f"Could not find WS24s/CIFs under {dataset_dir}"
        )

    candidate_label_paths = [
        ws24_dir / "labels.csv",
        ws24_dir.parent / "labels.csv",
        root / "labels.csv",
        root / "data_sets" / "WS24s" / "labels.csv",
    ]

    labels_path = None

    for path in candidate_label_paths:
        if path.exists():
            labels_path = path
            break

    return ws24_dir, cif_dir, labels_path


def _normalize_id(value):
    if value is None:
        return ""

    value = str(value).strip()

    if value.lower().endswith(".cif"):
        value = value[:-4]

    return value.lower()


def _load_ws24_labels(labels_path: Optional[Path]):
    if labels_path is None:
        return {}, []

    labels_df = pd.read_csv(labels_path)

    preferred_id_columns = [
        "refcode",
        "REFCODE",
        "Refcode",
        "mof",
        "MOF",
        "name",
        "Name",
        "filename",
        "Filename",
        "file",
        "File",
        "cif",
        "CIF",
    ]

    id_col = None

    for col in preferred_id_columns:
        if col in labels_df.columns:
            id_col = col
            break

    if id_col is None:
        id_col = labels_df.columns[0]

    label_lookup = {}

    for _, row in labels_df.iterrows():
        key = _normalize_id(row.get(id_col))
        if not key:
            continue

        props = {}

        for col in labels_df.columns:
            if col == id_col:
                continue

            value = row.get(col)

            if pd.isna(value):
                continue

            if hasattr(value, "item"):
                value = value.item()

            props[col] = value

        label_lookup[key] = props

    return label_lookup, list(labels_df.columns)


def load_ws24_records(dataset_dir: str) -> List[MofRecord]:
    _, cif_dir, labels_path = _find_ws24_paths(dataset_dir)
    label_lookup, _ = _load_ws24_labels(labels_path)

    cif_paths = sorted(
        list(cif_dir.glob("*.cif"))
        + list(cif_dir.glob("*.CIF"))
    )

    if not cif_paths:
        raise FileNotFoundError(
            f"No CIF files found in {cif_dir}"
        )

    records = []

    for cif_path in cif_paths:
        record_id = cif_path.stem
        label_key = _normalize_id(record_id)

        try:
            structure = Structure.from_file(str(cif_path))
        except Exception as e:
            print(f"Skipping {record_id}: could not read CIF: {e}")
            continue

        properties = {
            "source_dataset": "WS24s",
            "cif_file": cif_path.name,
        }

        properties.update(label_lookup.get(label_key, {}))

        records.append(
            MofRecord(
                record_id=record_id,
                structure=structure,
                properties=properties,
                node_smiles=None,
                linker_smiles=None,
            )
        )

    return records


def label_ws24_dataset(
    dataset_dir: str,
    max_mofs: Optional[int] = None,
    out_extxyz: str = "ws24_labeled_graph_fg.extxyz",
    save_dir: str = "Data_WS24",
    n_workers: int = 4,
    max_node_size: int = 12,
    bond_buffer: float = 1.3,
) -> Tuple[List[Atoms], Dict, Dict]:

    os.makedirs(save_dir, exist_ok=True)

    out_extxyz_path = os.path.join(save_dir, out_extxyz)
    processed_linker_map_path = os.path.join(save_dir, "processed_linker_map.json")
    processed_node_map_path = os.path.join(save_dir, "processed_node_topologies.json")

    if (
        os.path.exists(out_extxyz_path)
        and os.path.exists(processed_linker_map_path)
        and os.path.exists(processed_node_map_path)
    ):
        print("Loading preprocessed WS24 dataset...")

        frames = read(out_extxyz_path, index=":")

        with open(processed_linker_map_path, "r") as f:
            processed_linkers = json.load(f)

        with open(processed_node_map_path, "r") as f:
            processed_nodes = json.load(f)

        return frames, processed_linkers, processed_nodes

    print("Loading WS24 CIFs...")
    records = load_ws24_records(dataset_dir)

    print(f"Loaded {len(records)} WS24 structures")

    config = SegmentationConfig(
        bond_buffer=bond_buffer,
        max_node_size=max_node_size,
        split_large_nodes=True,
        try_charges_for_metal_free_nodes=True,
    )

    _, processed_linkers, processed_nodes = preprocess_records(
        records=records,
        config=config,
        max_records=max_mofs,
        out_extxyz=out_extxyz_path,
        out_linker_map=processed_linker_map_path,
        out_node_map=processed_node_map_path,
        save_dir=save_dir,
        n_workers=n_workers,
        return_frames=False,
    )

    frames = read(out_extxyz_path, index=":")

    return frames, processed_linkers, processed_nodes


if __name__ == "__main__":

    dataset_dir = "./WS24s"

    frames, processed_linkers, processed_nodes = label_ws24_dataset(
        dataset_dir=dataset_dir,
        max_mofs=None,
        out_extxyz="ws24_labeled_graph_fg.extxyz",
        save_dir="Data_WS24_new3",
        n_workers=10,
        max_node_size=50,
        bond_buffer=1.3,
    )