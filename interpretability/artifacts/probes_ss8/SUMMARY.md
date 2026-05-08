# DSSP8 Probe Summary

- Pipeline status: **partial**
- 3-class pooled drop (t=400 -> t=10): `0.122678`
- 8-class pooled drop (t=400 -> t=10): `0.163598`
- Drop ratio (8-class / 3-class): `1.333554`
- Pearson correlation of per-protein drops: `0.106735`
- Verdict: the 8-class drop is **larger** relative to the 3-class drop.

## Anomalies

- Skipped proteins during DSSP label generation: `11`
- OOM fallback events: `0`
- Skipped IDs logged to `handoff_outputs/probes_ss8/skipped_proteins.txt`
- Test timesteps with best_epoch at training cap: `9`
