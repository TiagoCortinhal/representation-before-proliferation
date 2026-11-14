# Representation Analysis Figures Suite

Publication figure visualizers for representation analysis across models and cohorts.

## Overview

The figures package consumes canonical result JSONs from `results/` and
renders publication-ready figures with consistent typography, CVD-safe palettes,
and LaTeX mathematical labels.

Figure generation is fully automated via `diagnostic_suite.py` or through the
modular visualizer classes:

- **`diagnostic_suite.py`**: CLI and orchestrator generating all 20 paper figures.
- **`model_geometry.py`**: MDS embeddings, cluster hulls, and Scree curves.
- **`model_topology.py`**: Minimum spanning trees and Shepard diagnostic diagrams.
- **`model_annotation.py`**: Layouts, two-column legends, and Kruskal stress statistics.
- **`agreement_calibration.py`**: CKA concordances, calibration curves, and partner shift.
- **`shared_representations.py`**: Ladder comparisons, parameter rungs, and spectrum gates.

## Usage

Generate all 20 diagnostic and paper figures:

```bash
python -m representation_analysis.figures.diagnostic_suite \
    --results-dir results \
    --out-dir artifacts/figures
```
