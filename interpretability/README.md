# InterpGenie Interpretability Package

This folder stages the public-facing interpretability work for a future `InterpGenie` repository while leaving the original Genie workspace untouched.

The package includes:

- curated analysis scripts in `scripts/`
- a sanitized Colab notebook for dense extraction in `notebooks/`
- reproducibility artifacts and trained probes in `artifacts/`
- a tiny 9-protein smoke-test bundle in `sample/`
- lightweight packaging and asset notes in `docs/`

Large tensors and other heavyweight assets are intentionally kept out of this staged package. Replace the placeholder links in `docs/external_assets.md` and the repo-level `README.md` before final submission.

The full locally generated dataset from development is intentionally not part of this staged public package. The only committed data payload is the small reproducibility bundle under `sample/`.

## Folder map

```text
interpretability/
  README.md
  scripts/
  notebooks/
  artifacts/
  sample/
  docs/
```

## Quick start: bundled smoke run

The bundled sample pack is meant to be runnable without downloading the full tensor archive. It uses 9 proteins total:

- 3 train
- 3 val
- 3 test
- one `all-alpha`, one `alpha-beta`, and one `all-beta` protein in each split

Run the sample smoke evaluation from the repo root:

```bash
python interpretability/scripts/interp_per_protein_full_eval.py \
  --split-file interpretability/sample/splits_sample.csv \
  --label-dir interpretability/sample/data/labels \
  --original-repr-root interpretability/sample/representations \
  --dense-repr-glob 'interpretability/sample/no_dense/*/representations' \
  --contact-probe-roots interpretability/sample/probes/contact \
  --ss-probe-roots interpretability/sample/probes/ss \
  --device cpu \
  --outdir interpretability/sample/run_outputs
```

The committed reference outputs for that smoke run live in `interpretability/sample/expected_outputs/`.

## System requirements and environment notes

This project is Python-only. There is no compilation step beyond installing the package and its dependencies.

Tested environments during development:

- local macOS on Apple Silicon, using Python `3.13` and PyTorch `2.11` on CPU/MPS
- Google Colab with Python `3.12` and a CUDA GPU for dense extraction and dense probe retraining
- a Linux cluster conda environment named `genie2` for earlier extraction and probe runs

Recorded cluster environment snapshot:

- Python `3.10.20`
- PyTorch `2.5.1+cu124`
- PyTorch Lightning `2.6.1`
- NumPy `2.2.6`
- pandas `2.3.3`
- SciPy `1.15.3`
- scikit-learn `1.7.2`
- matplotlib `3.10.8`
- biotite `1.2.0`
- Biopython `1.87`
- requests `2.33.1`
- tqdm `4.67.3`
- wandb `0.25.1`
- tensorboard `2.20.0`

The cluster login node reported `cuda_available: False` while still exposing a CUDA-enabled PyTorch build (`12.4`). That is expected on many clusters: login nodes often do not provide a visible GPU, while scheduled compute jobs do.

Recommended base install from the future public repo root:

```bash
pip install -e .
pip install pandas scipy scikit-learn matplotlib requests biotite biopython tqdm pytorch-lightning wandb tensorboard
```

Core libraries used across the interpretability scripts:

- `torch`
- `numpy`
- `pandas`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `requests`
- `biotite`
- `biopython`
- `pytorch-lightning`
- `tqdm`
- `wandb`
- `tensorboard`

Optional extras:

- `mkdssp` or another working DSSP installation is needed only for `scripts/interp_train_ss8_probes.py`; it was not present in the recorded cluster environment above
- a CUDA-capable GPU is strongly recommended for dense extraction; most analysis and probe-inference scripts can run on CPU or Apple `mps`

For the course report and the public repo, it is more useful to document the package-level environment like this than to include a private absolute cluster conda path.

## Full reproduction

Most of the full analyses need external assets:

- the full representation archive
- the dense 975..825 timestep additions
- labels and split metadata
- the pretrained checkpoint for Colab extraction workflows

See `docs/external_assets.md` for the expected folder layout and placeholder public Drive links.

Typical local workflows:

- dense extraction in Colab: `notebooks/dense_sampling_extraction.ipynb`
- dense metric merge and figure generation: `scripts/interp_merge_dense_metrics.py`
- per-protein t-half analysis: `scripts/interp_per_protein_full_eval.py`
- pair-local SS pilot: `scripts/interp_train_ss_pair_local_probes.py`

The scripts in `interpretability/scripts/` are mirrored from the research workspace. For the public bundle, prefer running them with explicit CLI paths as shown in this README and `sample/README.md`, rather than relying on every built-in default.

All staged analysis scripts use `argparse`. To inspect the full parameter list for any script, run:

```bash
python interpretability/scripts/<script_name>.py --help
```

## Regenerating the local dataset

If you want to recreate the local dataset assets instead of using the bundled sample or the external Drive archives, the staging package includes the two helper scripts used during development:

- `scripts/download_data.py`
- `scripts/prepare_labels.py`

Typical workflow from the repo root:

```bash
python interpretability/scripts/download_data.py --target 500 --resume
python interpretability/scripts/prepare_labels.py --resume
```

Those commands write generated files under the root `data/` tree:

- `data/pdb/`
- `data/ca/`
- `data/manifest.csv`
- `data/labels/`

Those generated paths are intentionally gitignored for the future public repo.

## Artifact guide

The most presentation-relevant outputs are:

- `artifacts/dense_merged/`: merged 17-timestep contact and SS curves
- `artifacts/per_protein_full_complete/`: complete per-protein t-half analysis
- `artifacts/probes_ss_pair/`: pair-track local-SS pilot and comparison figure
- `artifacts/dense_merged/figures/`: compact figure exports used in the final story

There is a fuller directory-by-directory summary in `artifacts/README.md`.

## Packaging notes

- This staging folder is designed to be copied into a future public repo.
- The repo-level `README.md` is now the public-facing hybrid README for `InterpGenie`.
- The remaining placeholder values to replace before final submission are the external asset links documented in `docs/external_assets.md`.
