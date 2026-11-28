from pathlib import Path
import subprocess
import sys

import pytest

import label_qmof


def test_readme_command_forwards_to_existing_segmentation_function(monkeypatch):
    calls = []
    monkeypatch.setattr(label_qmof, "label_qmof_dataset", lambda **kw: calls.append(kw))
    assert label_qmof.main([
        "--dataset-dir", "/example/qmof_database", "--save-dir", "Data_QMOF",
        "--n-workers", "1",
    ]) == 0
    assert calls == [dict(
        dataset_dir="/example/qmof_database", save_dir="Data_QMOF", n_workers=1,
        max_mofs=None, out_extxyz="qmof_labeled_graph_fg.extxyz",
        max_node_size=12, bond_buffer=1.3, use_relaxed=True,
    )]


def test_unrelaxed_option_and_optional_subset():
    args = label_qmof.parse_args([
        "--dataset-dir", "input", "--unrelaxed", "--max-mofs", "2",
    ])
    assert args.dataset_dir == Path("input")
    assert args.unrelaxed and args.max_mofs == 2


@pytest.mark.parametrize("option", ["--n-workers", "--max-mofs", "--max-node-size"])
def test_invalid_counts_are_rejected_before_segmentation(option):
    with pytest.raises(SystemExit) as error:
        label_qmof.parse_args(["--dataset-dir", "input", option, "0"])
    assert error.value.code == 2


def test_script_segments_a_small_cif_without_local_data_dependencies(tmp_path):
    import json

    from ase import Atoms
    from ase.build import molecule
    from ase.io import read, write

    source = tmp_path / "input"
    (source / "relaxed_structures").mkdir(parents=True)
    atoms = molecule("C6H6")
    atoms.translate([8., 8., 8.])
    atoms += Atoms("Zn", positions=[[2., 2., 2.]])
    atoms.set_cell([16., 16., 16.])
    atoms.set_pbc(True)
    write(source / "relaxed_structures" / "qmof-smoke.cif", atoms)
    (source / "qmof.csv").write_text("qmof_id,outputs.pbe.bandgap\nqmof-smoke,1.5\n")
    output = tmp_path / "segmented"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([
        sys.executable, str(root / "label_qmof.py"), "--dataset-dir", str(source),
        "--save-dir", str(output), "--n-workers", "1",
    ], cwd=root, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    frame = read(output / "qmof_labeled_graph_fg.extxyz")
    assert frame.info["outputs.pbe.bandgap"] == 1.5
    assert len(json.loads((output / "processed_linker_map.json").read_text())) == 1
    assert len(json.loads((output / "processed_node_topologies.json").read_text())) == 1
