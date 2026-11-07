# Data and Embedding Caches

This directory holds the extracted embedding caches, masks, derived frame lists, and spatial representations used for the fetal ultrasound representation audit.

Binary cache files are tracked via checksums in [MANIFEST.json](MANIFEST.json) and resolved at runtime via the `ACQAUDIT_DATA` and `ACQAUDIT_CACHE` environment variables.

---

## Directory Organization

```
data/
├── MANIFEST.json               # Central checksums, shapes, and layout manifest (tracked in git)
│
├── [Cohort Embedding Caches]
│   ├── FETAL_PLANES/           # FETAL PLANES cohort embeddings (no-text and none conditions)
│   ├── AFRICAN_PLANES/         # African 5-country cohort embeddings (no-text condition)
│   ├── HC18/                   # HC18 fetal head biometry cohort embeddings (none condition)
│   ├── UCL/                    # UCL cohort embeddings (no-text condition)
│   ├── fp_emb_notext           # Canonical FETAL PLANES no-text cache (16 models + frames.npz)
│   ├── afr_emb_notext          # Canonical African no-text cache (16 models + frames.npz)
│   ├── ucl_emb_notext_v2       # Canonical UCL no-text cache (16 models + ucl_frames.npz)
│   ├── hc18_emb/               # Canonical HC18 cache (26 models + hc18_frames.npz)
│   ├── fp_emb/                 # Raw/unmasked FETAL PLANES cache (baseline comparison)
│   └── fp_emb_notext_znorm/    # Z-score normalized FETAL PLANES embeddings
│
├── [Dense Feature Maps (Spatial Probes)]
│   ├── dense_full/             # 260 GB token-level spatial feature maps (FETAL PLANES)
│   └── dense_hc18/             # 22 GB token-level spatial feature maps (HC18)
│
├── [Masks & Geometry Controls]
│   ├── masks/                  # Sector cones, burnt-in text masks, and Block-M row sets
│   ├── out_controls/           # Geometry mixing grids (A' donors, B crops, cone grids)
│   └── rev8_masks/             # PaddleOCR detection coordinates and per-cohort polygon masks
│
├── [Derived Index & Category Geometry]
│   ├── derived/                # Cross-validated centroid distances (cv_distances.json) & frame lists
│   └── canonical -> derived    # Standard path alias for canonical category distances
│
├── [Cohort Labels & Manifests]
│   ├── labels/                 # Aligned label arrays (fp_labels.npz, afr_labels.npz, etc.)
│   └── frame_lists/            # Cohort splits and 20 patient-disjoint matched-brain draws
│
├── [Baselines, Comparisons & Sweeps]
│   ├── baselines_r105_part2/   # Random initialization weights and baseline representations
│   ├── embeddings/comparison/  # Comparison populations (ladder_3way, rand_HC18, rand_UCL, rand_AFRICAN_PLANES)
│   ├── sweeps/finetune_cells/  # Cross-scanner adaptation and fine-tuning cell JSONs (87+ cells)
│   ├── embeddings/finetune/    # Adapted multi-cohort embeddings (90 model-machine-arm cells)
│   ├── checkpoints/finetuned/  # Saved PyTorch fine-tuning checkpoints (ckpt_*.pt, 87 models)
│   └── results/                # Archived analysis JSONs (125 paper results)
```

---

## Baselines, Comparison Populations and Results

- `data/embeddings/comparison/`:
  - `ladder_3way/`: Latent-dimension and parameter ladder representations (`E_AE2.npy` ... `E_AE256.npy`, `autoencoder_ladder.json`).
  - `rand_HC18/`, `rand_UCL/`, `rand_AFRICAN_PLANES/`: Untrained randomly-initialized twin representations for external cohorts.
- `results/` & `data/results/`: 125 result JSONs across all convergence, geometry, restriction, and capability experiments.
- External HPC scratch archive: `/Volumes/2TB/backup01/hpc_scratch_archive/` (intermediate debug logs and proofs, kept outside git repository).
- `jobs_reference/paper_bundle_code/`: HPC paper bundle batch runners (`jobs/`) and analysis driver scripts (`scripts/`).

---

## Adaptation and Fine-Tuning Assets

- `data/sweeps/finetune_cells/`: Contains JSON logs per fine-tuning cell (`cell_<encoder>_<machine>_<arm>.json`). Each records dataset splits (carved whole patients), probe evaluations, and accuracy before/after adaptation across held-out scanners.
- `data/embeddings/finetune/`: Four-cohort re-embedded features (`E_FETAL_PLANES.npy`, `E_HC18.npy`, `E_UCL.npy`, `E_AFRICAN.npy`) for each adapted cell.
- `data/checkpoints/finetuned/` (aliased at `checkpoints/finetuned/` and `pretrained_models/finetuned/`): Saved PyTorch model checkpoints (`ckpt_<encoder>_<machine>_<arm>.pt`), untracked in Git.
- `jobs_reference/finetune/`: Execution scripts, Slurm batch submitters, and verification utilities (`run_finetune_cell.py`, `ft_main.sbatch`, `ft_sam.sbatch`, `ft_worker.sh`, `collect_cells.py`).

---

## P1 SD-DIFT External Cohort Swap (7 Nov 2026)

The per-batch single-draw SD-DIFT baseline on external cohorts was superseded by the N=16 per-row-keyed ensemble:
- `data/embeddings/pooled/hc18_emb/E_SD-DIFT.npy` (`b10867c7cec0187c...`)
- `data/embeddings/pooled/ucl_emb_notext_v2/E_SD-DIFT.npy` (`7dbe1ad50085a030...`)
- `data/embeddings/pooled/afr_emb_notext/E_SD-DIFT.npy` (`ba58ce609487a225...`)

Previous single-draw arrays are preserved under `superseded/` subdirectories.

---

## Pinned Checksums and Provenance

Every cache loaded by `representation_analysis` is verified against the pinned SHA-256 and MD5 hashes in `MANIFEST.json`. If a cache directory is modified or corrupted, the runtime raises an explicit `ValueError` identifying the mismatch before any computation begins.
