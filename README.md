# Representation Before Proliferation: Do Foundation Models of Fetal Ultrasound Converge on Anatomy or Acquisition?

Official implementation and audit suite for evaluating representation convergence across sixteen frozen vision foundation models evaluated on fetal ultrasound cohorts.

---

## 1. Overview

This repository provides the core analysis package, `acquisition-audit` (`src/representation_analysis`), designed to evaluate whether frozen vision representations converge on anatomical structure or on acquisition artifacts (scanner model, operator identity, site, and acoustic zoom).

The package evaluates 16 vision encoders:
- **General Vision**: DINOv2 (ViT-S/B/L), CLIP (ViT-B/32, ViT-B/16, ViT-L/14), MAE (ViT-B/16), ImageNet-1k ViT-B/16, ResNet-50.
- **Medical / Ultrasound Specialized**: SAM, MedSAM, UltraSAM, USFM, FetalCLIP, SD-DIFT.

Experiments are divided across five registered modules under `representation_analysis.experiments`:
- **`agreement/`**: Representational similarity analysis (linear CKA, mutual $k$-NN, RSA over centroids), stitching matrices, and lineage controls.
- **`concepts/`**: Linear concept erasure (LEACE) separating anatomical plane from acquisition identifiers, and category geometry.
- **`frames/`**: Frame-level confounding controls, including detector masks, text masks, acoustic cone masking, skull-window isolation, Block-M, and spatial power spectra.
- **`maps/`**: Token-level spatial probe analyses, within-frame pairwise point distances, and radial coordinate decodability relative to the fetal skull.
- **`transfer/`**: External transfer across clinical cohorts (FETAL PLANES, HC18, UCL, African), zoom-shift calibration, and fine-tuning adaptation.

---

## 2. Architecture & Design Principles

The package is organized around eight core abstractions in data-flow order:

$$\text{Config} \longrightarrow \text{FrameSource} \longrightarrow \text{EncoderZoo} \longrightarrow \text{EmbeddingCache} \longrightarrow \text{ReleaseSpace} \longrightarrow \text{Similarity} \longrightarrow \text{ProbeSuite} \longrightarrow \text{Resampler}$$

- **Class-based Registry**: Datasets, encoders, and analyses are registered declaratively (`@analyses.register()`, `@cohorts.register()`, `@encoders.register()`).
- **Enforced Preconditions**: Every registered analysis declares strict data and cohort requirements checked before extraction or loading begins.
- **Unified Analysis Envelope**: Standardized result schema (`representation_analysis.result.v1`) recording provenance, run metadata, parameters, and payload.
- **Zero-weight Import**: Importing `representation_analysis` is lightweight; models and heavy tensor libraries are loaded lazily.

---

## 3. Installation

Requires Python `>= 3.10`.

```bash
# Clone the repository
git clone <repo-url>
cd representation-before-proliferation-refactor

# Install the analysis package in editable mode
pip install -e .

# Or install with optional encoder dependencies (PyTorch, Diffusers, Timm, OpenCLIP)
pip install -e ".[encoders]"
```

---

## 4. Configuration & Environment Variables

The package resolves data and embedding paths using environment variables:

| Variable | Description |
|---|---|
| `ACQAUDIT_DATA` | Path to data directory containing `MANIFEST.json`, embedding arrays, and masks |
| `ACQAUDIT_CACHE` | Directory for caching derived embeddings and intermediate arrays |
| `ACQAUDIT_FRAMES` | Base path containing ultrasound image frames and metadata |
| `REFACTOR_RESULTS` | Directory containing paper bundle experiment results (for verification) |

Example configuration:
```bash
export ACQAUDIT_DATA="/path/to/data"
export ACQAUDIT_CACHE="/path/to/data"
export ACQAUDIT_FRAMES="/path/to/data"
export PYTHONPATH="src"
```

---

## 5. Usage

### Command-Line Interface (`ra`)

The repository installs the `ra` CLI tool:

```bash
# List all registered analyses
ra list

# Run a specific registered analysis
ra run decodability --cohort fetal_planes --encoders dinov2_vits14 clip_b16_laion

# View analysis-specific parameters
ra cka --help
```

### Python API

```python
from representation_analysis import Config, FrameSource, EncoderZoo
from representation_analysis.experiments.agreement.cka import CKAAnalysis

# Initialize configuration and cohort data
config = Config()
source = FrameSource(cohort="fetal_planes")

# Execute an analysis
analysis = CKAAnalysis()
result = analysis.execute(
    labels=source.labels,
    features=source.load_features(),
    encoders=["dinov2_vits14", "fetalclip"]
)

# Output standardized result
print(result.as_dict())
```

---

## 6. License

This project is licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0). See [LICENSE](LICENSE) for details.
