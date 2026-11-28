import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
from ase import Atoms
from ase.io import read
from pymatgen.core.structure import Structure

from MOFSEG.pipeline import (
    MofRecord,
    SegmentationConfig,
    preprocess_records,
)


def _safe_qmof_value(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _normalize_qmof_id(value: Any) -> str:
    value = str(value).strip()

    if value.lower().endswith(".cif"):
        value = value[:-4]

    if value.lower().endswith(".xyz"):
        value = value[:-4]

    return value


def _qmof_id_variants(qid: str) -> List[str]:
    qid = _normalize_qmof_id(qid)

    variants = [qid]

    if qid.startswith("qmof-"):
        variants.append(qid.replace("qmof-", "", 1))
    else:
        variants.append(f"qmof-{qid}")

    return list(dict.fromkeys(variants))


def _find_qmof_paths(dataset_dir: str, use_relaxed: bool = True):
    root = Path(dataset_dir)

    if not root.exists():
        raise FileNotFoundError(
            f"QMOF dataset directory does not exist: {dataset_dir}"
        )

    structure_dir_name = (
        "relaxed_structures"
        if use_relaxed
        else "unrelaxed_structures"
    )

    structure_dir = root / structure_dir_name

    if not structure_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find {structure_dir_name} under {dataset_dir}"
        )

    qmof_csv_path = root / "qmof.csv"

    if not qmof_csv_path.exists():
        qmof_csv_path = None

    return root, structure_dir, qmof_csv_path


def _load_qmof_properties(qmof_csv_path: Optional[Path]) -> Dict[str, dict]:
    if qmof_csv_path is None:
        return {}

    qmof_df = pd.read_csv(qmof_csv_path)

    preferred_id_columns = [
        "qmof_id",
        "name",
        "id",
        "mofid",
        "filename",
        "file",
        "cif",
    ]

    id_col = None

    for col in preferred_id_columns:
        if col in qmof_df.columns:
            id_col = col
            break

    if id_col is None:
        id_col = qmof_df.columns[0]

    property_lookup = {}

    for _, row in qmof_df.iterrows():
        raw_id = row.get(id_col)
        qid = _normalize_qmof_id(raw_id)

        if not qid:
            continue

        props = {
            "source_dataset": "QMOF",
        }

        for col in qmof_df.columns:
            value = _safe_qmof_value(row.get(col))

            if value is None:
                continue

            props[str(col)] = value

        for variant in _qmof_id_variants(qid):
            property_lookup[variant] = props

    return property_lookup


def load_qmof_records(
    dataset_dir: str,
    use_relaxed: bool = True,
) -> List[MofRecord]:
    _, structure_dir, qmof_csv_path = _find_qmof_paths(
        dataset_dir,
        use_relaxed=use_relaxed,
    )

    property_lookup = _load_qmof_properties(qmof_csv_path)

    cif_paths = sorted(
        list(structure_dir.glob("*.cif"))
        + list(structure_dir.glob("*.CIF"))
    )

    if not cif_paths:
        cif_paths = sorted(
            list(structure_dir.rglob("*.cif"))
            + list(structure_dir.rglob("*.CIF"))
        )

    if not cif_paths:
        raise FileNotFoundError(
            f"No CIF files found in {structure_dir}"
        )

    records = []

    for cif_path in cif_paths:
        record_id = _normalize_qmof_id(cif_path.stem)

        try:
            structure = Structure.from_file(str(cif_path))
        except Exception as e:
            print(f"Skipping {record_id}: could not read CIF: {e}")
            continue

        properties = {
            "source_dataset": "QMOF",
            "cif_file": cif_path.name,
            "qmof_id": record_id,
        }

        for variant in _qmof_id_variants(record_id):
            if variant in property_lookup:
                properties.update(property_lookup[variant])
                break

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


def label_qmof_dataset(
    dataset_dir: str,
    max_mofs: Optional[int] = None,
    out_extxyz: str = "qmof_labeled_graph_fg.extxyz",
    save_dir: str = "Data_QMOF_v14",
    n_workers: int = 6,
    max_node_size: int = 12,
    bond_buffer: float = 1.3,
    use_relaxed: bool = True,
) -> Tuple[List[Atoms], Dict, Dict]:

    os.makedirs(save_dir, exist_ok=True)

    out_extxyz_path = os.path.join(save_dir, out_extxyz)
    processed_linker_map_path = os.path.join(
        save_dir,
        "processed_linker_map.json",
    )
    processed_node_map_path = os.path.join(
        save_dir,
        "processed_node_topologies.json",
    )

    if (
        os.path.exists(out_extxyz_path)
        and os.path.exists(processed_linker_map_path)
        and os.path.exists(processed_node_map_path)
    ):
        print("Loading preprocessed QMOF dataset...")

        frames = read(out_extxyz_path, index=":")

        with open(processed_linker_map_path, "r") as f:
            processed_linkers = json.load(f)

        with open(processed_node_map_path, "r") as f:
            processed_nodes = json.load(f)

        return frames, processed_linkers, processed_nodes

    print("Loading QMOF CIFs...")

    records = load_qmof_records(
        dataset_dir=dataset_dir,
        use_relaxed=use_relaxed,
    )

    if max_mofs is not None:
        records = records[:max_mofs]

    print(f"Loaded {len(records)} QMOF structures")

    config = SegmentationConfig(
        bond_buffer=bond_buffer,
        max_node_size=max_node_size,
        split_large_nodes=True,
        try_charges_for_metal_free_nodes=True,
    )

    _, processed_linkers, processed_nodes = preprocess_records(
        records=records,
        config=config,
        max_records=None,
        out_extxyz=out_extxyz_path,
        out_linker_map=processed_linker_map_path,
        out_node_map=processed_node_map_path,
        save_dir=save_dir,
        n_workers=n_workers,
        return_frames=False,
    )

    frames = read(out_extxyz_path, index=":")

    return frames, processed_linkers, processed_nodes


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Segment QMOF CIFs into node, linker and motif catalogs.",
    )
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="QMOF root containing relaxed_structures/ and optional qmof.csv")
    parser.add_argument("--save-dir", type=Path, default=Path("Data_QMOF"))
    parser.add_argument("--n-workers", type=_positive_int, default=6)
    parser.add_argument("--max-mofs", type=_positive_int, default=None)
    parser.add_argument("--out-extxyz", default="qmof_labeled_graph_fg.extxyz")
    parser.add_argument("--max-node-size", type=_positive_int, default=12)
    parser.add_argument("--bond-buffer", type=float, default=1.3)
    parser.add_argument("--unrelaxed", action="store_true",
                        help="Read unrelaxed_structures/ instead of relaxed_structures/")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    label_qmof_dataset(
        dataset_dir=str(args.dataset_dir),
        max_mofs=args.max_mofs,
        out_extxyz=args.out_extxyz,
        save_dir=str(args.save_dir),
        n_workers=args.n_workers,
        max_node_size=args.max_node_size,
        bond_buffer=args.bond_buffer,
        use_relaxed=not args.unrelaxed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
