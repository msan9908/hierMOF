from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from MOFENC import prepare_corpus as combined
from MOFENC.train import parse_args as parse_mofenc_args


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deprecated_combined_entrypoint_forwards_without_changing_behavior():
    with pytest.warns(FutureWarning, match="deprecated"):
        legacy = import_module("train_combined_cg_encoder")
    assert legacy is combined


def test_preparation_does_not_import_training_or_optional_test_packages():
    code = """
import sys
class RejectTrainingImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'jax', 'flax', 'pytest', 'Encoder', 'mofmod_experiments'}:
            raise AssertionError(f'Unexpected preparation dependency: {fullname}')
sys.meta_path.insert(0, RejectTrainingImports())
from MOFENC.prepare_corpus import parse_args
assert parse_args(['--prepare-only']).prepare_only
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def combined_inputs(tmp_path):
    from rdkit import Chem

    args = []
    for index, source in enumerate(("hmof", "qmof", "ws24")):
        records = []
        for length in range(2 + index * 4, 6 + index * 4):
            smiles = "C" * length + "O"
            records.append({
                "id": length,
                "original_smiles": smiles,
                "standardized_smiles": smiles,
                "num_atoms": length + 1,
                "groups": {"alkyl": list(range(length)), "alcohol": [length]},
                "anchor_atoms": {"alkyl": [length - 1], "alcohol": [length]},
                "hydrogen_counts": [
                    atom.GetTotalNumHs() for atom in Chem.MolFromSmiles(smiles).GetAtoms()
                ],
                "total_charge": 0,
            })
        path = tmp_path / f"{source}.json"
        path.write_text(json.dumps(records))
        args.extend([f"--{source}-data", str(path)])
    return args + [
        "--merged-data", str(tmp_path / "merged.json"),
        "--save-dir", str(tmp_path / "model"),
        "--batch-size", "2",
        "--min-motif-count", "1",
    ]


def test_combined_prepare_only_keeps_source_crosswalks(tmp_path, combined_inputs, monkeypatch):
    def unexpected_training(*args, **kwargs):
        pytest.fail("Prepare-only must not launch MOFENC")

    monkeypatch.setattr(combined, "train", unexpected_training)
    assert combined.main([*combined_inputs, "--prepare-only"]) == 0
    assert len(json.loads((tmp_path / "merged.json").read_text())) == 12
    manifest = json.loads((tmp_path / "merged_manifest.json").read_text())
    assert set(manifest["sources"]) == {"hmof", "qmof", "ws24"}
    assert Path(manifest["mofmod_artifacts"]["atom_motif_crosswalk"]).is_file()
    assert not (tmp_path / "model").exists()


def test_combined_dispatches_to_current_mofenc(tmp_path, combined_inputs, monkeypatch):
    def run(command, *, cwd, env):
        assert command[:3] == [sys.executable, "-m", "MOFENC.train"]
        monkeypatch.setattr(sys, "argv", ["MOFENC.train", *command[3:]])
        args = parse_mofenc_args()
        assert args.data == tmp_path / "merged.json"
        assert args.save_dir == tmp_path / "model"
        assert args.batch_size == 2
        assert args.epochs == 3
        assert args.min_motif_count == 1
        assert args.gpu == "2"
        assert args.disable_early_stopping
        assert cwd == REPO_ROOT
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(combined.subprocess, "run", run)
    assert combined.main([*combined_inputs, "--epochs", "3", "--gpu", "2"]) == 7
    saved = json.loads((tmp_path / "model" / "combined_training_manifest.json").read_text())
    assert saved["training"]["architecture_family"] == "latent_utility_v1"
    assert not saved["training"]["early_stopping"]
    assert set(saved["sources"]) == {"hmof", "qmof", "ws24"}
    with pytest.raises(FileExistsError, match="Use a fresh directory"):
        combined.main(combined_inputs)


def test_mofenc_reconstruction_metrics_use_batched_bond_head(combined_inputs, monkeypatch):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from MOFENC.mol_builder import MolBuilder

    hierarchy = import_module("MOFENC.HierAE")
    entries = json.loads(Path(combined_inputs[1]).read_text())[:2]
    vocab = {"<PAD>": 0, "alcohol": 1, "alkyl": 2}
    builder = MolBuilder(vocab)
    molecules = [builder.build(entry) for entry in entries]
    monkeypatch.setattr(hierarchy, "MAX_STEPS", max(molecule.T for molecule in molecules))
    samples = [hierarchy.build_batch(molecule) for molecule in molecules]
    batch = {key: jnp.asarray(np.stack([sample[key] for sample in samples]))
             for key in samples[0]}
    model = hierarchy.HierAE(
        motif_vocab=len(vocab), atom_dim=8, motif_dim=8, latent_dim=8,
        atom_embed_dim=8, motif_embed_dim=8, atom_layers=1, motif_layers=1,
    )
    params = model.init(jax.random.PRNGKey(0), batch, method=model.loss)
    metrics = jax.jit(lambda p, b: model.apply(p, b, method=model.decode_metrics))(
        params, batch,
    )
    np.testing.assert_array_equal(metrics["pair_targets"], [1, 1])
    assert metrics["pair_step_correct"].shape == (2, 1)
    assert np.all(np.isfinite(metrics["mol_exact"]))


def test_node_training_without_plotting(tmp_path):
    topology = {
        "atoms": [{"idx": 0, "symbol": "Zn:0"}, {"idx": 1, "symbol": "O:1"}],
        "bonds": [{"u": 0, "v": 1}],
        "coordination": {
            "Zn:0": [{"coordination_number": 2}],
            "O:1": [{"coordination_number": 1}],
        },
    }
    data = tmp_path / "nodes.json"
    data.write_text(json.dumps([dict(topology, node_id=i) for i in range(10)]))
    save_dir = tmp_path / "model"
    code = """
import sys

class RejectOptionalImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'Encoder', 'plotting', 'matplotlib', 'umap'}:
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, RejectOptionalImports())
from node_encoder_train import main
raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, "--dataset", str(data), "--save-dir", str(save_dir),
         "--batch-size", "1", "--epochs", "1"],
        cwd=REPO_ROOT,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert {
        "best_model.msgpack", "last.ckpt", "config.json", "atom_vocab.json", "coord_vocab.json"
    } <= {path.name for path in save_dir.iterdir()}
    assert not list(save_dir.rglob("*.png"))
