# hierMOF

Code for **Chemical Substructure Representations for Hierarchical Learning in Metal-Organic Frameworks**.

Figure 1 summarizes the workflow: **hierMOF-seg -> hierMOF-enc -> hierMOF**, followed by **hierMOF-int** for interpretation. Run the examples below from the repository root and replace the example data paths as needed. These are minimal training examples, not exact reproductions of the paper's configurations or scores.

The package and script names retain their historical spelling for compatibility:

| Manuscript name | Code location |
| --- | --- |
| hierMOF-seg | `MOFSEG/` |
| hierMOF-enc | `MOFENC/` and `NodeEncoder/` |
| hierMOF property models | `MOFMOD/` |
| hierMOF-int | `MOFINT/` |

## Setup

```bash
conda env create -f environment.yml
conda activate gnn-env
python -m pip install ase pymatgen pandas scikit-learn umap-learn
```

The published environment targets NVIDIA GPUs with CUDA 12. Input datasets and pretrained checkpoints are not included.

## 1. hierMOF-seg: Segmentation (Fig. 1a)

![hierMOF-seg: nodes, linkers, and motifs](assets/fig1a_mofseg.png)

Label QMOF structures and extract nodes, linkers, and motifs:

```bash
python -c "from label_qmof import label_qmof_dataset; label_qmof_dataset('/path/to/qmof_database', save_dir='Data_QMOF', n_workers=1)"
```

Input: `relaxed_structures/*.cif` and, for supervised property prediction, `qmof.csv` containing the target labels. The CSV is optional only for segmentation without property labels. Output: labeled `.extxyz`, `processed_linker_map.json`, `processed_node_topologies.json`, and functional-group metadata. See `label_hmof.py` and `label_ws24_dataset.py` for other datasets.

## 2. hierMOF-enc: Fragment encoders (Fig. 1b)

![hierMOF-enc: node and linker encoders](assets/fig1b_mofenc.png)

Train the separate node and hierarchical linker/motif autoencoders:

```bash
python node_encoder_train.py --dataset Data_QMOF/processed_node_topologies.json \
  --save-dir models/NodeAE_QMOF --gpu 0

python train_mofenc.py --data Data_QMOF/processed_linker_map.json \
  --save-dir models/HierAE_QMOF --gpu 0 --disable-early-stopping
```

Use fresh output directories. The node-encoder launcher saves checkpoints and vocabularies without generating plots. The linker-encoder command completes its declared epoch budget and selects the best checkpoint using validation data.

To combine QMOF, hMOF, WS24 and optional ZINC linker datasets, use
`python -m MOFENC.prepare_corpus`. It deduplicates molecules while preserving
their atom and motif crosswalks. Add `--prepare-only` to write the combined
dataset without training. Otherwise, it launches the current linker-encoder trainer.
`train_combined_cg_encoder.py` is deprecated. Use the package command above for
new workflows. The old entry point only forwards to the same implementation.

```bash
python -m MOFENC.prepare_corpus \
  --qmof-data Data_QMOF/processed_linker_map.json \
  --hmof-data Data_hMOF/processed_linker_map.json \
  --ws24-data Data_WS24/processed_linker_map.json \
  --merged-data combined/linkers.json --prepare-only
```

Add `--zinc-data /path/to/processed_zinc.json` to include a prepared ZINC
catalog. All input catalogs must be provided by the user.

## 3. hierMOF: Property prediction (Fig. 1c)

![hierMOF: hierarchical property prediction](assets/fig1c_mofmod.png)

Example: train hierMOF-CGCNN for QMOF band-gap prediction using the fragment encoders trained above:

```bash
python mofmod_train.py --data-dir Data_QMOF --target-key outputs.pbe.bandgap \
  --model hier_cgcnn_full_3body --token-mode node_motif_linker \
  --node-latent-lib True --linker-latent-lib True \
  --node-model-dir models/NodeAE_QMOF \
  --linker-model-dir models/HierAE_QMOF \
  --motif-row-field source_motif_id \
  --normalization batch --normalize-target \
  --save-dir models/MOFMOD_QMOF --gpu 0
```

Both latent-library flags are required to use pretrained representations. Supplying encoder directories alone does not enable them. New hierMOF runs use corrected masked BatchNorm with saved running statistics.

The example uses a source-native segmented dataset and its matching catalogs. Combined or remapped datasets must use their matching catalogs and `--motif-row-field motif_row_id`. Do not mix motif-row assignments from different preparations.

Use `--model hier_alignn` for hierMOF-ALIGNN. Atom-only controls are available as `--model atom_cgcnn` and `--model atom_alignn`, omitting both latent-library flags. The paper also evaluates hMOF gas adsorption and WS24 water stability. Classification requires `--task-type classification` and the appropriate class labels.

The atom-only controls configure their models in `MOFMOD/atom_training.py`
and use the shared MOFMOD trainer. They learn element embeddings and do not
use fragment features. Classification uses a softmax head.

## 4. hierMOF-int: Interpret predictions

Compute conditional integrated gradients for node, linker, and motif contributions, then generate attribution plots:

```bash
python mofint_run.py --model-dir models/MOFMOD_QMOF --data-dir Data_QMOF \
  --node-model-dir models/NodeAE_QMOF \
  --linker-model-dir models/HierAE_QMOF \
  --save-dir interpretations/qmof --methods conditional_ig --gpu 0

python mofint_visualize.py --input-dir interpretations/qmof \
  --kinds linker,node,motif
```

Use the same dataset and encoder checkpoints as training, and retain the saved model configuration, feature-normalization files and `split_manifest.json`. hierMOF-int restores the original training and evaluation membership through `MOFMOD/benchmark.py`. This small split-validation helper must remain in the repository even when experiment launchers are omitted.

Conditional IG measures the prediction change relative to a reference representation while holding the remaining inputs fixed. These are predictive attributions, not causal effects of a chemical substitution.

The Figure 1 images are paper schematics, not outputs generated by these commands.

## Optional Development Checks

`tests/` contains developer checks and is not imported by training or inference.
Users training new models do not need to run the tests or install pytest.
To run the optional checks, install pytest and run `python -m pytest` from the
repository root. These checks use small CPU fixtures, not publication splits
or cross-validation studies.
