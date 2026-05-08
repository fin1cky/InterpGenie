# External Assets

Large assets are intentionally kept out of the staged public package.

Replace the placeholders below before publishing the final `InterpGenie` repo.

## Public links to publish

- Full representation archive: `https://drive.google.com/file/d/18RSiYG_ArG0tspL6kKy5GH3-ykj7Kio7/view?usp=sharing`
- Dense 975..825 representations: `https://drive.google.com/drive/folders/17xDzx-TVg0US_mAz3_QNnggd6QH5jwjX?usp=sharing`

## Expected local layout for full local analyses

One workable layout is:

```text
external_assets/
  genie2_interp_representations/
    outputs/
      interp/
        representations/
        splits.csv
    data/
      labels/
  dense_interp/
    <drive-subfolder-1>/
      representations/
    <drive-subfolder-2>/
      representations/
    ...
```

The local analysis scripts can then be pointed at:

- base representations: `external_assets/genie2_interp_representations/outputs/interp/representations`
- dense additions: `external_assets/dense_interp/*/representations`
- labels: `external_assets/genie2_interp_representations/data/labels`
- split metadata: `external_assets/genie2_interp_representations/outputs/interp/splits.csv`

## What is bundled in git vs generated locally

Bundled in the repo:

- the 9-protein smoke-test pack under `interpretability/sample/`
- small analysis artifacts under `interpretability/artifacts/`

Generated locally or downloaded externally:

- full `data/pdb/`
- full `data/labels/`
- full representation archives
- dense interpolation representation additions
- any large scratch outputs from reruns

## Extra assets needed only for the Colab extraction notebook

`interpretability/notebooks/dense_sampling_extraction.ipynb` also expects:

- a small repo bundle containing the analysis scripts and minimal Genie code
- the pretrained Genie checkpoint (`epoch.40.ckpt`)
- `data/pdb/`
- `probe_pair_post_transform_t800.pt` for smoke validation

Those can be published as a separate Drive folder if you want the Colab workflow to be reproducible without manual assembly.
