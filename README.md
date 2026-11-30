# Do Foundation Models Converge to the Same Representation of Fetal Ultrasound?

[![Paper](https://img.shields.io/badge/Paper-in%20preparation-orange.svg)](#citation)
[![Data](https://img.shields.io/badge/Data-Google%20Drive-4285F4.svg?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/10rlYivDffy8hC6PjB4Dyc47ncRaFjWps?usp=sharing)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://github.com/TiagoCortinhal/representation-before-proliferation/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

Code and reference records for reproducing the 18-model fetal ultrasound representation study across `FETAL_PLANES`, `HC18`, `UCL`, and `AFRICAN`, and placing or evaluating additional models and similarity metrics.

## Setup

```bash
pip install -e .
```

Extracting raw embeddings from model weights additionally requires:

```bash
pip install -e ".[encoders]"
```

## Reproducing Paper Results

```bash
# Summary tables (Tables 3-5) from results/reference/
python scripts/reproduce_tables.py

# Cross-cohort MDS, DISTATIS consensus, and Shepard figures (Figures 2 and 4)
python scripts/plot_manifolds.py

# Section summaries
python scripts/summarize_agreement.py --summarize-only
python scripts/summarize_probes_and_segmentation.py --summarize-only
python scripts/summarize_error_agreement.py --summarize-only
```

## Placing a New Model

Given image embeddings `(N, D)` aligned to one of the four cohort bundles (`FETAL_PLANES`, `HC18`, `UCL`, or `AFRICAN`):

```bash
python scripts/place_model.py \
    --bundle-dir /path/to/embeddings_bundle \
    --cohort FETAL_PLANES \
    --model-name CandidateModel \
    --embeddings /path/to/candidate.npy
```

## Extending Models and Metrics

New models and similarity metrics can be registered in Python without modifying core modules:

```python
import numpy as np
from representation_analysis.paper import (
    MetricRegistry,
    ModelRegistry,
    ModelSpec,
    SimilarityMetric,
    default_metric_registry,
    default_model_registry,
)

models: ModelRegistry = default_model_registry()
models.register(
    ModelSpec(
        name="CandidateModel",
        architecture="ViT-B/16",
        objective="self-distillation",
        domain="ultrasound",
        width=768,
    )
)

class CosineCKAMetric(SimilarityMetric):
    name = "cosine_cka"

    def compute(self, x: np.ndarray, y: np.ndarray, **context) -> float:
        xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        yn = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
        return float(default_metric_registry().get("procrustes").compute(xn, yn))

metrics: MetricRegistry = default_metric_registry()
metrics.register(CosineCKAMetric())
```

## Layout

- `src/representation_analysis/paper/`: Extensible specifications, similarity metrics, model placement, and table loaders.
- `src/representation_analysis/measures/`: Similarity metrics (`Deconfounded CKA`, `Procrustes`, `Mutual k-NN`, `CKNNA`), PCA spaces, probes, and resampling.
- `src/representation_analysis/cohorts/`, `encoders/`, `inputs/`: Dataset loaders, encoder definitions, and embedding cache utilities.
- `src/representation_analysis/biometrics/geometry/`: Multidimensional scaling and cross-cohort manifold plots.
- `scripts/`: CLI entry points for paper summaries, manifold figures, and new-model placement.

## License

CC-BY-4.0
