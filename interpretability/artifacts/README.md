# Artifact Inventory

This folder contains the compact outputs needed to reproduce the interpretability claims without shipping the full 15–17 GB tensor archives.

## Directory summary

- `contact_dense/`
  - dense-timestep contact probe checkpoints and timestep-level metrics from Colab (`t=975..825`)
- `probes_ss_dense/`
  - dense-timestep SS probe checkpoints from Colab (`t=975..825`)
- `contact_missing_checkpoints/`
  - regenerated `pair_post_transform` contact checkpoints plus timestep-level metrics for `t=400,200,100,50,25,10,1`
- `dense_merged/`
  - merged dense + original metrics, summary JSON/Markdown, and compact figure exports for the core contact/SS narrative
- `per_protein_contacts/`
  - legacy contact probe checkpoints used to bridge the original and dense contact runs
- `per_protein_full_complete/`
  - full per-protein 17-timestep t-half analysis used for the strongest per-protein result
- `probes_ss/`
  - original single-track SS probe checkpoints and metrics
- `probes_ss8/`
  - DSSP-8 secondary-structure probe pilot outputs
- `probes_ss_pair/`
  - pair-local SS probe pilot, comparison CSV, headline summary, and overlay figure
## Most important outputs

If you only need the main presentation artifacts, start with:

- `dense_merged/merged_contact_metrics.csv`
- `dense_merged/merged_ss_metrics.csv`
- `dense_merged/early_window_local_vs_global.png`
- `dense_merged/figures/contact_crystallization_curve.png`
- `dense_merged/figures/ss_crystallization_curve.png`
- `per_protein_full_complete/summary.txt`
- `per_protein_full_complete/thalf_diff_histogram.png`
- `probes_ss_pair/pair_vs_single_ss.png`
- `probes_ss_pair/headline.txt`

## Scope note

These files are intentionally small and analysis-focused. They do not replace the full external representation tensors needed for end-to-end reruns of every extraction and probe-training workflow.
