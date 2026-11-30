# Do Foundation Models Converge to the Same Representation of Fetal Ultrasound?

Code and summary records for reproducing the 18-model fetal ultrasound representation study across `FETAL_PLANES`, `HC18`, `UCL`, and `AFRICAN`, and placing or evaluating additional models and similarity metrics.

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
# Summary tables (Tables 3-5) from results/paper18/
python scripts/paper18/reproduce_paper_values.py

# Cross-cohort MDS, DISTATIS consensus, and Shepard figures (Figures 2 and 4)
python scripts/plot_trained18_manifolds.py

# Section summaries
python scripts/paper18/01_agreement_and_controls.py --summarize-only
python scripts/paper18/02_probes_and_segmentation.py --summarize-only
python scripts/paper18/03_error_agreement.py --summarize-only
```

## Placing a New Model

Given image embeddings `(N, D)` aligned to one of the four cohort bundles (`FETAL_PLANES`, `HC18`, `UCL`, or `AFRICAN`):

```bash
python scripts/paper18/place_new_model.py \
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
