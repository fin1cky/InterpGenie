# Public Repo Checklist

This staging folder is meant to be copied into a future `InterpGenie` repository.

## Minimal root contents for the future public repo

Copy these from the current Genie workspace:

- `genie/`
- `setup.py`
- `LICENSE`
- `results/base/configuration`
- optionally `Dockerfile` if you want to keep container instructions

Then add:

- `README.md` copied from `interpretability/ROOT_README.md`
- the entire `interpretability/` folder

## Intentionally exclude from the future public repo

- `genie2_interp_representations/`
- `genie2_interp_representations.tar.gz`
- root-level `data/` beyond what is already bundled under `interpretability/sample/`
- root-level `outputs/`
- root-level `handoff_outputs/`
- root-level `colab_probe_outputs/`
- cluster logs, caches, presentations, reports, and scratch notebooks

## Pre-push checks

- replace placeholder public Drive links
- confirm there are no notebook outputs with personal paths
- confirm no file exceeds 100 MB
- rerun the sample smoke test from `interpretability/sample/README.md`
