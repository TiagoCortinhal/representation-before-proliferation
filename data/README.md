# Data Layout

Set `ACQAUDIT_DATA` to the directory holding cohorts and extracted embeddings (defaults to `./data`):

- `FETAL_PLANES`: `FETAL_PLANES_ZENODO`
- `HC18` and `UCL`: `MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026`
- `AFRICAN`: `AFRICAN_PLANES`

Released whole-image embeddings (`*.final.npy` per model and cohort) can be passed directly via `--bundle-dir` to `scripts/paper18/place_new_model.py` without raw images.
