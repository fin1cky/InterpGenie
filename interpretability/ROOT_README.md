# InterpGenie

Interpretability analyses for Genie 2 protein diffusion representations across denoising timesteps.

This repository packages a minimal Genie 2 core together with a curated interpretability workflow for studying when structural information becomes linearly decodable during denoising.

## Attribution

This project builds directly on **Genie 2**, the protein backbone diffusion model released by the AQLab / Genie 2 authors.

- Original Genie 2 paper/preprint: [Genie 2: Designing and Scaffolding Proteins at the Scale of the Structural Universe](https://arxiv.org/abs/2405.15489)
- Original upstream repository: [aqlaboratory/genie2](https://github.com/aqlaboratory/genie2)

The `genie/` code in this repo is derived from that upstream project. The `interpretability/` folder contains the additional scripts, analyses, notebook workflows, sample data, and artifacts produced for the interpretability study.

## What is here

- `genie/`: upstream Genie 2 model code
- `results/base/configuration`: minimal model configuration used by the analysis scripts
- `interpretability/`: the public interpretability package, including scripts, a Colab notebook, artifacts, and a bundled sample pack

## Where to start

If you are here for the interpretability work, go straight to:

- `interpretability/README.md`

That README explains:

- the bundled 9-protein smoke test
- how to run the main analysis scripts
- where the final figures and probe outputs live
- which large assets must be downloaded separately

## Relationship between Genie 2 and this repo

This is not intended to replace the original Genie 2 release. Instead, it is a focused companion repo for interpretability experiments built on top of Genie 2.

At a high level:

- `genie/` provides the underlying model code needed by the extraction and analysis workflows
- `interpretability/` provides the interpretability-specific code and reproducibility bundle

If you only want the original model for training or sampling, the upstream Genie 2 repository is the better reference point. If you want to reproduce the interpretability analyses from the course project, start here.

## Installation

```bash
git clone <https://github.com/fin1cky/InterpGenie>
cd InterpGenie
pip install -e .
```

For the bundled smoke test, the committed sample pack is enough.

For full reproduction, download the external assets described in:

- `interpretability/docs/external_assets.md`

## External assets

Replace these placeholders before publishing:

- full representation archive: `https://drive.google.com/file/d/18RSiYG_ArG0tspL6kKy5GH3-ykj7Kio7/view?usp=sharing`
- dense 975..825 representations: `https://drive.google.com/drive/folders/17xDzx-TVg0US_mAz3_QNnggd6QH5jwjX?usp=sharing`


## Notes

- Large representation tensors are intentionally not stored in the repo.
- The Colab extraction workflow is documented in `interpretability/notebooks/dense_sampling_extraction.ipynb`.
- Final analysis outputs, trained probes, and figures are included under `interpretability/artifacts/`.
- Replace the placeholder external-asset links before publishing or submitting the final public repo.
