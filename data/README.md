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
└── [Baselines & Sweeps]
    ├── baselines_r105_part2/   # Random initialization weights and baseline representations
    └── finetune_cells/         # Cross-scanner adaptation and fine-tuning log sweeps
```

---

## Pinned Checksums and Provenance

Every cache loaded by `representation_analysis` is verified against the pinned SHA-256 and MD5 hashes in `MANIFEST.json`. If a cache directory is modified or corrupted, the runtime raises an explicit `ValueError` identifying the mismatch before any computation begins.
