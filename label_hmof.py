import json
import os
import argparse
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from ase import Atoms
from ase.io import read
from pymatgen.core.structure import Structure

from MOFSEG.pipeline import (
    MofRecord,
    SegmentationConfig,
    preprocess_records_streaming,
)


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _read_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _structure_from_hmof_entry(entry: dict, json_path: Path) -> Structure:
    if "cif" in entry and entry["cif"]:
        # Parsing the embedded CIF directly avoids two filesystem operations
        # and one temporary file per MOF. That overhead dominates at 100K
        # records on networked filesystems.
        return Structure.from_str(str(entry["cif"]), fmt="cif")

    cif_candidates = [
        json_path.with_suffix(".cif"),
        json_path.parent / "cifs" / f"{json_path.stem}.cif",
        json_path.parent / "CIFs" / f"{json_path.stem}.cif",
        json_path.parent / "cif" / f"{json_path.stem}.cif",
    ]

    for cif_path in cif_candidates:
        if cif_path.exists():
            return Structure.from_file(str(cif_path))

    raise FileNotFoundError(
        f"No embedded CIF or matching CIF file found for {json_path}"
    )


def _adsorbate_names(isotherm: dict) -> str:
    adsorbates = isotherm.get("adsorbates", [])

    names = []

    for ads in adsorbates:
        name = ads.get("formula") or ads.get("name")
        if name:
            names.append(str(name))

    return "+".join(names)


def _flatten_isotherm_points(
    entry: dict,
    target_adsorbates: Optional[set[str]] = None,
    target_temperatures: Optional[set[float]] = None,
    target_pressures: Optional[set[float]] = None,
) -> tuple[dict, list[dict]]:
    """
    Return:
        properties: compact scalar targets for Atoms.info
        rows: full adsorption rows for separate JSON/CSV export
    """

    properties = {}
    rows = []

    isotherms = entry.get("isotherms") or []

    for iso in isotherms:
        adsorbate_key = _adsorbate_names(iso)

        if not adsorbate_key:
            continue

        adsorbate_key_clean = (
            adsorbate_key
            .replace("CarbonDioxide", "CO2")
            .replace("Methane", "CH4")
            .replace("Hydrogen", "H2")
            .replace("Nitrogen", "N2")
            .replace(" ", "")
            .replace("+", "_")
        )

        temperature = _safe_float(iso.get("temperature"))
        adsorption_units = iso.get("adsorptionUnits")
        pressure_units = iso.get("pressureUnits")
        isotherm_id = iso.get("id")

        formulas = set()

        for ads in iso.get("adsorbates", []):
            if ads.get("formula"):
                formulas.add(str(ads["formula"]))
            if ads.get("name"):
                formulas.add(str(ads["name"]))

        if target_adsorbates is not None and not (formulas & target_adsorbates):
            continue

        if (
            target_temperatures is not None
            and temperature not in target_temperatures
        ):
            continue

        for point in iso.get("isotherm_data", []):
            pressure = _safe_float(point.get("pressure"))
            total_adsorption = _safe_float(point.get("total_adsorption"))

            if pressure is None or total_adsorption is None:
                continue

            if target_pressures is not None and pressure not in target_pressures:
                continue

            row = {
                "mof_id": entry.get("name") or entry.get("id"),
                "database": entry.get("database", "hMOF"),
                "isotherm_id": isotherm_id,
                "adsorbate": adsorbate_key,
                "temperature": temperature,
                "pressure": pressure,
                "total_adsorption": total_adsorption,
                "pressureUnits": pressure_units,
                "adsorptionUnits": adsorption_units,
                "molecule_forcefield": iso.get("molecule_forcefield"),
                "adsorbent_forcefield": iso.get("adsorbent_forcefield"),
                "doi": iso.get("DOI"),
                "category": iso.get("category"),
            }

            rows.append(row)

            prop_key = (
                f"ads_{adsorbate_key_clean}_"
                f"T{temperature:g}_"
                f"P{pressure:g}"
            )

            properties[prop_key] = total_adsorption
            properties[f"{prop_key}_units"] = adsorption_units
            properties[f"{prop_key}_pressure_units"] = pressure_units

    return properties, rows


def _iter_json_paths(dataset_dir: str) -> Iterator[Path]:
    """Yield JSON files deterministically without storing every path."""
    root = Path(dataset_dir)
    if root.is_file() and root.suffix.lower() == ".json":
        yield root
        return
    if not root.is_dir():
        raise FileNotFoundError(f"hMOF dataset path does not exist: {dataset_dir}")

    for directory, directory_names, filenames in os.walk(root):
        directory_names.sort()
        for filename in sorted(filenames):
            if filename.lower().endswith(".json"):
                yield Path(directory) / filename


def iter_hmof_records(
    dataset_dir: str,
    target_adsorbates: Optional[List[str]] = None,
    target_temperatures: Optional[List[float]] = None,
    target_pressures: Optional[List[float]] = None,
) -> Iterator[tuple[MofRecord, List[dict]]]:
    """Yield one parsed hMOF record and its adsorption rows at a time."""

    target_adsorbates_set = (
        set(target_adsorbates)
        if target_adsorbates is not None
        else None
    )

    target_temperatures_set = (
        set(float(x) for x in target_temperatures)
        if target_temperatures is not None
        else None
    )

    target_pressures_set = (
        set(float(x) for x in target_pressures)
        if target_pressures is not None
        else None
    )

    found_json = False
    for json_path in _iter_json_paths(dataset_dir):
        found_json = True
        try:
            entry = _read_json(json_path)
        except Exception as e:
            print(f"Skipping {json_path.name}: could not read JSON: {e}")
            continue

        try:
            structure = _structure_from_hmof_entry(entry, json_path)
        except Exception as e:
            print(f"Skipping {json_path.name}: could not read structure: {e}")
            continue

        record_id = (
            str(entry.get("name"))
            if entry.get("name") is not None
            else json_path.stem
        )

        adsorption_props, adsorption_rows = _flatten_isotherm_points(
            entry,
            target_adsorbates=target_adsorbates_set,
            target_temperatures=target_temperatures_set,
            target_pressures=target_pressures_set,
        )

        properties = {
            "source_dataset": entry.get("database", "hMOF"),
            "hmof_id": entry.get("id"),
            "name": entry.get("name", record_id),
            "mofid": entry.get("mofid"),
            "mofkey": entry.get("mofkey"),
            "hashkey": entry.get("hashkey"),
            "lcd": entry.get("lcd"),
            "pld": entry.get("pld"),
            "void_fraction": entry.get("void_fraction"),
            "surface_area_m2g": entry.get("surface_area_m2g"),
            "surface_area_m2cm3": entry.get("surface_area_m2cm3"),
        }

        properties.update(adsorption_props)

        yield (
            MofRecord(
                record_id=record_id,
                structure=structure,
                properties=properties,
                node_smiles=None,
                linker_smiles=None,
            ),
            adsorption_rows,
        )

    if not found_json:
        raise FileNotFoundError(f"No hMOF JSON files found under {dataset_dir}")


def load_hmof_records(
    dataset_dir: str,
    target_adsorbates: Optional[List[str]] = None,
    target_temperatures: Optional[List[float]] = None,
    target_pressures: Optional[List[float]] = None,
) -> tuple[List[MofRecord], List[dict]]:
    """Compatibility wrapper that materializes the streaming loader."""
    records = []
    all_adsorption_rows = []
    for record, adsorption_rows in iter_hmof_records(
        dataset_dir=dataset_dir,
        target_adsorbates=target_adsorbates,
        target_temperatures=target_temperatures,
        target_pressures=target_pressures,
    ):
        records.append(record)
        all_adsorption_rows.extend(adsorption_rows)

    return records, all_adsorption_rows


class _JsonArrayWriter:
    """Incrementally write one valid JSON array with atomic finalization."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.partial_path = self.path.with_name(self.path.name + ".partial")
        self.handle = None
        self.first = True

    def __enter__(self):
        self.handle = open(self.partial_path, "w")
        self.handle.write("[")
        return self

    def write_rows(self, rows: List[dict]) -> None:
        for row in rows:
            if not self.first:
                self.handle.write(",")
            json.dump(row, self.handle, separators=(",", ":"))
            self.first = False

    def __exit__(self, exc_type, exc_value, traceback):
        if self.handle is not None:
            if exc_type is None:
                self.handle.write("]\n")
            self.handle.close()
        if exc_type is None:
            os.replace(self.partial_path, self.path)
        else:
            try:
                os.remove(self.partial_path)
            except OSError:
                pass
        return False


def label_hmof_dataset(
    dataset_dir: str,
    max_mofs: Optional[int] = None,
    out_extxyz: str = "hmof_labeled_graph_fg.extxyz",
    save_dir: str = "Data_hMOF",
    n_workers: int = 6,
    max_node_size: int = 50,
    bond_buffer: float = 1.3,
    target_adsorbates: Optional[List[str]] = None,
    target_temperatures: Optional[List[float]] = None,
    target_pressures: Optional[List[float]] = None,
    batch_write_size: int = 100,
    max_in_flight: Optional[int] = None,
    spool_dir: Optional[str] = None,
    load_frames: bool = False,
    merge_charge_variant_motifs: bool = False,
) -> Tuple[List[Atoms], List[dict], List[dict]]:

    os.makedirs(save_dir, exist_ok=True)

    out_extxyz_path = os.path.join(save_dir, out_extxyz)
    processed_linker_map_path = os.path.join(save_dir, "processed_linker_map.json")
    processed_node_map_path = os.path.join(save_dir, "processed_node_topologies.json")
    adsorption_rows_path = os.path.join(save_dir, "adsorption_isotherm_points.json")

    if (
        os.path.exists(out_extxyz_path)
        and os.path.exists(processed_linker_map_path)
        and os.path.exists(processed_node_map_path)
        and os.path.exists(adsorption_rows_path)
    ):
        if merge_charge_variant_motifs:
            raise FileExistsError(
                "--merge-charge-variant-motifs cannot be applied to existing "
                f"segmentation artifacts in {save_dir!r}. Use a new --save-dir "
                "so extxyz motif IDs, fg_type_map.json, and "
                "processed_linker_map.json are regenerated together."
            )
        print("Loading preprocessed hMOF dataset...")

        frames = read(out_extxyz_path, index=":") if load_frames else []

        with open(processed_linker_map_path, "r") as f:
            processed_linkers = json.load(f)

        with open(processed_node_map_path, "r") as f:
            processed_nodes = json.load(f)

        return frames, processed_linkers, processed_nodes

    print("Loading hMOF JSON/CIF entries...")

    config = SegmentationConfig(
        bond_buffer=bond_buffer,
        max_node_size=max_node_size,
        split_large_nodes=False,
        try_charges_for_metal_free_nodes=True,
        merge_charge_variant_motifs=merge_charge_variant_motifs,
    )

    loaded_count = 0
    with _JsonArrayWriter(adsorption_rows_path) as adsorption_writer:

        def record_stream():
            nonlocal loaded_count
            for record, adsorption_rows in iter_hmof_records(
                dataset_dir=dataset_dir,
                target_adsorbates=target_adsorbates,
                target_temperatures=target_temperatures,
                target_pressures=target_pressures,
            ):
                if max_mofs is not None and loaded_count >= max_mofs:
                    break
                adsorption_writer.write_rows(adsorption_rows)
                loaded_count += 1
                if loaded_count % 100 == 0:
                    print(f"Loaded {loaded_count} hMOF structures")
                yield record

        frames, processed_linkers, processed_nodes = (
            preprocess_records_streaming(
                records=record_stream(),
                config=config,
                max_records=None,
                out_extxyz=out_extxyz_path,
                out_linker_map=processed_linker_map_path,
                out_node_map=processed_node_map_path,
                save_dir=save_dir,
                n_workers=n_workers,
                batch_write_size=batch_write_size,
                return_frames=load_frames,
                max_in_flight=max_in_flight,
                spool_dir=spool_dir,
            )
        )

    print(f"Loaded {loaded_count} hMOF structures")

    return frames, processed_linkers, processed_nodes


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Label a large hMOF dataset with bounded memory use.",
    )
    parser.add_argument("--dataset-dir", default="./hMOF-10")
    parser.add_argument("--save-dir", default="Data_hMOF_maxnode")
    parser.add_argument(
        "--out-extxyz",
        default="hmof_labeled_graph_fg.extxyz",
    )
    parser.add_argument("--max-mofs", type=int)
    parser.add_argument("--n-workers", type=int, default=10)
    parser.add_argument("--max-in-flight", type=int)
    parser.add_argument("--batch-write-size", type=int, default=100)
    parser.add_argument("--spool-dir")
    parser.add_argument("--max-node-size", type=int, default=50)
    parser.add_argument("--bond-buffer", type=float, default=1.3)
    parser.add_argument(
        "--target-adsorbates",
        nargs="*",
        default=["CO2", "CH4", "N2", "H2"],
    )
    parser.add_argument(
        "--target-temperatures",
        nargs="*",
        type=float,
        default=[298.0],
    )
    parser.add_argument(
        "--target-pressures",
        nargs="*",
        type=float,
    )
    parser.add_argument(
        "--load-frames",
        action="store_true",
        help="Load all output frames into RAM before returning (off by default).",
    )
    parser.add_argument(
        "--merge-charge-variant-motifs",
        action="store_true",
        help=(
            "Use charge-agnostic canonical ring labels so formal-charge "
            "variants share one motif type. Atom partitions and mappings are "
            "unchanged. Requires a new --save-dir."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    label_hmof_dataset(
        dataset_dir=args.dataset_dir,
        max_mofs=args.max_mofs,
        out_extxyz=args.out_extxyz,
        save_dir=args.save_dir,
        n_workers=args.n_workers,
        max_node_size=args.max_node_size,
        bond_buffer=args.bond_buffer,
        target_adsorbates=args.target_adsorbates,
        target_temperatures=args.target_temperatures,
        target_pressures=args.target_pressures,
        batch_write_size=args.batch_write_size,
        max_in_flight=args.max_in_flight,
        spool_dir=args.spool_dir,
        load_frames=args.load_frames,
        merge_charge_variant_motifs=args.merge_charge_variant_motifs,
    )
