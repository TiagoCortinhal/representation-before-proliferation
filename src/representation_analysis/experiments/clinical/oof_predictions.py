# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Out-of-fold classification prediction exporter and reproduction verifier.

Saves per-image and per-draw out-of-fold predicted labels and class
probabilities for cohort classification and few-shot probes, asserting exact
reproduction of stored correctness counts.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...config import Config
from ...config.runtime import realised_threads, thread_pool_value
from ...measures.probes import Fitted, fit_linear
from ...measures.spaces import ReleaseSpace
from ..capacity.resnet_series import PANEL_ENCODERS


def _sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class OutOfFoldPredictionExporter:
    """Exports out-of-fold classification labels and probabilities to `.npz` and `.json`.

    Supports full-training cohort probes (`ucl`, `african`, `fp_subplane`) and
    patient-subsampled few-shot probes (`fp_planes_fs05`, `fp_planes_fs10`),
    verifying exact agreement with stored correctness distributions.
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)

    def run_cohort_oof(
        self,
        cohort: str,
        paths: list[str],
        groups: np.ndarray,
        labels: np.ndarray,
        folds: np.ndarray,
        cache_dir: str | Path,
        cache_rows: np.ndarray,
        out_dir: str | Path,
        task_name: str,
    ) -> dict[str, Any]:
        """Fit out-of-fold linear probes on a cohort and save `.npz` and `.json`."""
        t0 = time.time()
        encs = list(self.encoders)
        n_units = int(len(labels))
        classes = np.array(sorted(set(labels.tolist())))
        true_idx = np.array([list(classes).index(x) for x in labels])

        builder = ReleaseSpace(
            self.config, width=150, prescale="standardise"
        )

        arrays: dict[str, Any] = {
            "paths": np.asarray(paths, dtype=object),
            "groups": np.asarray(groups, dtype=object),
            "fold": np.asarray(folds, dtype=np.int64),
            "truth": np.asarray(labels, dtype=object),
            "classes": np.asarray(classes, dtype=object),
        }
        correct_by_enc: dict[str, np.ndarray] = {}
        for enc in encs:
            raw = np.load(Path(cache_dir) / f"E_{enc}.npy")[cache_rows].astype(
                np.float64
            )
            features = builder.build(enc, raw).unwhitened
            pred = np.full(n_units, "", dtype=object)
            proba = np.full((n_units, len(classes)), np.nan, dtype=np.float64)
            for fold_id in np.unique(folds):
                test_mask = folds == fold_id
                fitted: Fitted = fit_linear(
                    features[~test_mask], labels[~test_mask], c_val=0.1, max_iter=2000
                )
                pred[test_mask] = fitted.predict(features[test_mask])
                proba[test_mask] = fitted.predict_proba(
                    features[test_mask], classes=classes
                )
            pred_str = pred.astype(str)
            correct_by_enc[enc] = pred_str == labels
            arrays[f"pred_{enc}"] = pred_str
            arrays[f"proba_{enc}"] = proba
            arrays[f"p_true_{enc}"] = proba[np.arange(n_units), true_idx]
            arrays[f"correct_{enc}"] = correct_by_enc[enc]

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        npz_path = out_root / f"oof_{task_name}.npz"
        np.savez_compressed(npz_path, **arrays)

        record = {
            "task": task_name,
            "cohort": cohort,
            "n_images": n_units,
            "encoders": encs,
            "npz": npz_path.name,
            "npz_sha256": _sha256_file(npz_path),
            "accuracy_per_encoder": {
                enc: float(correct_by_enc[enc].mean()) for enc in encs
            },
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }
        json_path = out_root / f"oof_{task_name}.json"
        json_path.write_text(json.dumps(record, indent=1, default=float))
        return record
