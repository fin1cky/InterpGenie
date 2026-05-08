# Sample Pack

This sample pack is the small reproducibility bundle that ships with the staged public release.

## What is included

- `splits_sample.csv`
  - 9 deterministic proteins total
  - one `all-alpha`, one `alpha-beta`, and one `all-beta` protein in each split
- `data/labels/`
  - labels for all 9 proteins
- `data/pdb/`
  - matching PDB files for all 9 proteins
- `representations/`
  - only `single_final` and `pair_post_transform`
  - only timesteps `1000` and `800`
- `probes/contact/`
  - `probe_pair_post_transform_t1000.pt`
  - `probe_pair_post_transform_t800.pt`
- `probes/ss/`
  - `probe_single_final_t1000.pt`
  - `probe_single_final_t800.pt`
- `expected_outputs/`
  - committed reference output for the smoke run below

## Smoke run

Run from the repo root:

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

The command only evaluates the `test` proteins in `splits_sample.csv`, because that is how `interp_per_protein_full_eval.py` is designed.

## Expected outputs

The committed reference outputs are:

- `expected_outputs/per_protein_contact_auprc_full.csv`
- `expected_outputs/per_protein_ss_macrof1_full.csv`
- `expected_outputs/per_protein_thalf.csv`
- `expected_outputs/summary.txt`
- `expected_outputs/thalf_diff_histogram.png`
- `expected_outputs/run_metadata.json`

For this tiny two-timestep sample, the t-half values are intentionally simple and mostly useful as a packaging smoke test rather than as a scientific result.

## Why the sample still contains per-protein `.pt` files

The raw `.pt` files under `representations/` are the only bundled representation tensors in the staged public package. They are kept on purpose so the smoke run above is actually runnable from the repo alone.

If you want an even leaner public repo later, the main tradeoff is simple:

- keep `representations/` and the smoke run stays reproducible out of the box
- drop `representations/` and the repo becomes smaller, but the sample run turns into documentation only
