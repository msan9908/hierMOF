from __future__ import annotations

import json
import os
from dataclasses import asdict
import pdb
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem

from MOFSEG.linker_utils import (
    partition_molecule_into_groups,
    standardize_mol_with_mapping,
)


def load_smiles_list(path: str) -> List[str]:
    """
    Load a JSON file containing either:
      1. a plain list of SMILES strings, e.g. ["CCO", "c1ccccc1"], or
      2. a dictionary whose keys are SMILES strings.
    """
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        smiles = data
    elif isinstance(data, dict):
        smiles = list(data.keys())
    else:
        raise ValueError(
            f"Expected {path} to contain a list[str] or dict, got {type(data)}"
        )

    smiles = [s for s in smiles if isinstance(s, str) and s.strip()]
    return smiles


def smiles_to_partition_entry(smiles: str, mol_id: int) -> Optional[Dict[str, Any]]:
    """
    Convert one raw SMILES string into the processed entry format expected by
    Encoder.mol_builder.MolBuilder / Encoder.training.initialize_training.

    Returned dict contains at least:
      - original_smiles
      - standardized_smiles
      - num_atoms
      - groups
      - anchor_atoms
      - hydrogen_counts
      - total_charge
    """
    # pdb.set_trace()  # Debugging: trace any unexpected errors in this function.
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    std_mol, std_smiles, _ = standardize_mol_with_mapping(mol)
    if std_mol is None or std_smiles is None:
        return None

    part = partition_molecule_into_groups(
        mol=std_mol,
        original_smiles=smiles,
        standardized_smiles=std_smiles,
        mol_id=mol_id,
    )

    if part is None:
        return None

    entry = asdict(part)

    # Defensive checks: MolBuilder assumes these fields exist.
    required = [
        "standardized_smiles",
        "num_atoms",
        "groups",
        "anchor_atoms",
        "hydrogen_counts",
        "total_charge",
    ]
    if any(k not in entry for k in required):
        return None

    if len(entry["groups"]) == 0:
        return None

    return entry


def preprocess_smiles_json(
    input_json: str = "Data/smiles_list.json",
    output_json: str = "Data/processed_smiles_groups.json",
    failed_json: Optional[str] = None,
    overwrite: bool = True,
) -> str:
    """
    Read raw SMILES from input_json, partition them into motif/group entries,
    and write the processed JSON consumed by the existing HierAE training code.

    This is the only preprocessing function the train script needs to call.
    """
    if os.path.exists(output_json) and not overwrite:
        print(f"Using existing processed file: {output_json}")
        return output_json

    smiles_list = load_smiles_list(input_json)

    processed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    for i, smiles in enumerate(smiles_list):
        try:
            entry = smiles_to_partition_entry(smiles, mol_id=i)
        except Exception as exc:
            entry = None
            failed.append({
                "index": i,
                "smiles": smiles,
                "reason": repr(exc),
            })
            continue

        if entry is None:
            failed.append({
                "index": i,
                "smiles": smiles,
                "reason": "invalid_or_partition_failed",
            })
            continue

        processed.append(entry)

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)

    with open(output_json, "w") as f:
        json.dump(processed, f, indent=2)

    if failed_json is None:
        failed_json = output_json.replace(".json", "_failed.json")

    with open(failed_json, "w") as f:
        json.dump(failed, f, indent=2)

    print(f"Input SMILES     : {len(smiles_list)}")
    print(f"Processed entries: {len(processed)}")
    print(f"Failed entries   : {len(failed)}")
    print(f"Saved processed  : {output_json}")
    print(f"Saved failures   : {failed_json}")

    if not processed:
        raise RuntimeError(
            "No SMILES were successfully processed. Check the failed JSON file."
        )

    return output_json

