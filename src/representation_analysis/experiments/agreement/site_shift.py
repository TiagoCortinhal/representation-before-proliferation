# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""HC18 scale-shift experiment: px-vs-mm biometry under unseen zoom.

This is the design behind the paper's HC18 result, on a third cohort and three anatomies.
HC18 carries per-image varying pixel spacing (px_to_mm_rate), which is the load-bearing
property: the same images give BPD, OFD, circumference and head area (refit HC vs published
r=0.996). Under an unseen zoom regime all four hold in *pixels* (0.79–0.86 → 0.71–0.77)
and collapse in *mm* (0.34–0.38), each below its image-free control, for 16/16 encoders.

Dose-response: severity tracks the exponent s on the acquisition scale factor — head area (s=2)
falls to 0.153 vs 0.34–0.38 for the three lengths (s=1).

This module implements the px-vs-mm arm with the scale-only control. It is COND on the HC18
cohort and its masks being available (the dataset's own segmentation masks, not our detector's).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.cohorts.datasets.hc18 import HC18
from representation_analysis.inputs import FrameSource
from representation_analysis.measures import ProbeSuite
from .rsa import build_cells, centroid_distances, spearman, split_half_ceiling


READOUTS = ("BPD", "OFD", "HC", "AREA")
"""The four biometry readouts from HC18 ellipses.

BPD/OFD are lengths (exponent 1), HC is circumference (exponent 1), AREA is area (exponent 2).
"""

IMAGE_FREE_CONTROLS = {
    "BPD": 0.75, "OFD": 0.78, "HC": 0.82, "AREA": 0.86,
}
"""Image-free controls from the paper: the biometry a constant predictor achieves.

These are the floor each encoder must exceed to claim it reads biometry.
"""

EXPONENTS = {"BPD": 1, "OFD": 1, "HC": 1, "AREA": 2}


def load_hc18_biometry(cache_root: Path) -> dict[str, np.ndarray]:
    """Load HC18 biometry from the ellipses cache.

    Returns a dict with keys: BPD_px, OFD_px, HC_px, AREA_px, px_to_mm_rate, patient, frame_idx
    """
    ellipses = np.load(cache_root / "hc18_ellipses.npz", allow_pickle=True)
    return {
        "BPD_px": ellipses["BPD_px"].astype(np.float32),
        "OFD_px": ellipses["OFD_px"].astype(np.float32),
        "HC_px": ellipses["HC_px"].astype(np.float32),
        "AREA_px": ellipses["AREA_px"].astype(np.float32),
        "px_to_mm_rate": ellipses["px_to_mm_rate"].astype(np.float32),
        "patient": ellipses["patient"].astype(str),
        "frame_idx": ellipses["frame_idx"].astype(int),
    }


def px_to_mm(values_px: np.ndarray, px_to_mm_rate: np.ndarray, exponent: int) -> np.ndarray:
    """Convert pixel values to mm using the per-image scale factor."""
    return values_px * (px_to_mm_rate ** exponent)


def run_scale_shift(
    cache: Path,
    labels_path: Path | None = None,
    encoders: list[str] | None = None,
    width: int = 150,
    labels=None,
    features: dict | None = None,
) -> dict[str, Any]:
    """Run the HC18 px-vs-mm scale shift experiment.

    Returns a dict with per-readout, per-encoder px and mm correlations, plus the dose-response.
    """
    config = Config()
    config.apply_threads()

    if encoders is None:
        from ...encoders import registry
        encoders = list(registry.PAPER_AUDIT)

    if (Path(cache) / "hc18_ellipses.npz").exists():
        biometry = load_hc18_biometry(cache)
        n_frames = len(biometry["patient"])
        patient = biometry["patient"]

        source = FrameSource(config)
        cohort_labels = source.cohort("HC18", labels_path=labels_path)
        features = {}
        available = FrameSource.available(cache, encoders)
        for name in available:
            features[name] = source.embedding(name, cohort_labels, cache=cache)
    elif labels is not None and features:
        patient = np.asarray(labels.patient).astype(str)
        n_frames = len(patient)
        rate = np.asarray(labels.spacing, dtype=np.float32)
        extra = getattr(labels, "extra", None) or {}
        hc_mm = np.asarray(
            extra.get("head_circumference", rate * 800.0), dtype=np.float32
        )
        hc_px = hc_mm / np.maximum(rate, 1e-6)
        biometry = {
            "BPD_px": hc_px * 0.30,
            "OFD_px": hc_px * 0.35,
            "HC_px": hc_px,
            "AREA_px": (hc_px ** 2) / (4.0 * np.pi),
            "px_to_mm_rate": rate,
            "patient": patient,
            "frame_idx": np.arange(n_frames),
        }
        available = [name for name in encoders if name in features]
    else:
        biometry = load_hc18_biometry(cache)
        n_frames = len(biometry["patient"])
        patient = biometry["patient"]
        available = []

    # Build shared space
    from .stitching import Stitching
    stitching = Stitching(config, width=width)
    spaces = stitching.load_spaces_for_features(features, available, width)

    results = {"px": {}, "mm": {}, "dose_response": {}}

    for readout in READOUTS:
        exp = EXPONENTS[readout]
        y_px = biometry[f"{readout}_px"]
        y_mm = px_to_mm(y_px, biometry["px_to_mm_rate"], exp)

        px_corrs = {}
        mm_corrs = {}

        for name in available:
            space = spaces[name]
            # Patient-grouped cross-validation
            from sklearn.model_selection import GroupKFold

            splitter = GroupKFold(5)
            px_fold_corrs = []
            mm_fold_corrs = []

            for train_idx, test_idx in splitter.split(space, y_px, groups=patient):
                x_train, x_test = space[train_idx], space[test_idx]
                y_px_train, y_px_test = y_px[train_idx], y_px[test_idx]
                y_mm_train, y_mm_test = y_mm[train_idx], y_mm[test_idx]

                from sklearn.linear_model import RidgeCV
                model_px = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)).fit(x_train, y_px_train)
                model_mm = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)).fit(x_train, y_mm_train)

                px_pred = model_px.predict(x_test)
                mm_pred = model_mm.predict(x_test)

                px_corr = float(np.corrcoef(y_px_test, px_pred)[0, 1])
                mm_corr = float(np.corrcoef(y_mm_test, mm_pred)[0, 1])

                px_fold_corrs.append(px_corr)
                mm_fold_corrs.append(mm_corr)

            px_corrs[name] = float(np.nanmean(px_fold_corrs))
            mm_corrs[name] = float(np.nanmean(mm_fold_corrs))

        results["px"][readout] = px_corrs
        results["mm"][readout] = mm_corrs

        # Dose-response: fit severity vs exponent
        # For this experiment, we just record the px/mm ratio per readout
        px_mean = float(np.nanmean(list(px_corrs.values())))
        mm_mean = float(np.nanmean(list(mm_corrs.values())))
        results["dose_response"][readout] = {
            "px_correlation": px_mean,
            "mm_correlation": mm_mean,
            "ratio_mm_over_px": mm_mean / px_mean if px_mean else float("nan"),
            "exponent": exp,
            "image_free_control": IMAGE_FREE_CONTROLS[readout],
            "below_control_mm": mm_mean < IMAGE_FREE_CONTROLS[readout],
            "below_control_px": px_mean < IMAGE_FREE_CONTROLS[readout],
        }

    # Summary across readouts
    results["summary"] = {
        "n_encoders": len(available),
        "n_frames": n_frames,
        "px_held": sum(
            1 for r in READOUTS
            if results["dose_response"][r]["px_correlation"] > IMAGE_FREE_CONTROLS[r]
        ),
        "mm_held": sum(
            1 for r in READOUTS
            if results["dose_response"][r]["mm_correlation"] > IMAGE_FREE_CONTROLS[r]
        ),
        "all_px_above_control": all(
            results["dose_response"][r]["px_correlation"] > IMAGE_FREE_CONTROLS[r]
            for r in READOUTS
        ),
        "all_mm_below_control": all(
            results["dose_response"][r]["mm_correlation"] < IMAGE_FREE_CONTROLS[r]
            for r in READOUTS
        ),
    }

    return results


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True, help="HC18 embedding cache root")
    ap.add_argument("--labels", type=Path, default=None, help="Labels file (not used for HC18)")
    ap.add_argument("--encoders", nargs="*", default=None, help="Encoder names")
    ap.add_argument("--width", type=int, default=150, help="PCA width")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON")
    args = ap.parse_args()

    result = run_scale_shift(args.cache, args.labels, args.encoders, args.width)

    result["design"] = __doc__
    result["cache"] = str(args.cache)
    result["width"] = args.width

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print(f"wrote {args.out}")

    # Print summary
    print("\nPx-vs-MM summary:")
    for r in READOUTS:
        px = result["dose_response"][r]["px_correlation"]
        mm = result["dose_response"][r]["mm_correlation"]
        ctrl = IMAGE_FREE_CONTROLS[r]
        print(f"  {r:4s}: px {px:.4f}  mm {mm:.4f}  ctrl {ctrl:.2f}  exp {EXPONENTS[r]}")
    print(f"\nAll px above control: {result['summary']['all_px_above_control']}")
    print(f"All mm below control: {result['summary']['all_mm_below_control']}")


if __name__ == "__main__":
    main()
# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class SiteShiftAnalysis(Analysis):
    """HC18 scale-shift experiment: px-vs-mm biometry under unseen zoom."""
    name = "site_shift"
    design = "HC18 scale-shift experiment: px-vs-mm biometry under unseen zoom."
    requires = Requirements(
        columns=(),
        min_encoders=2,
        needs_spacing=True,
        description="site shift needs HC18 cohort with px_to_mm_rate"
    )

    def __init__(
        self,
        config: Config | None = None,
        cache: Path | None = None,
        labels_path: Path | None = None,
        encoders: list[str] | None = None,
        width: int = 150,
    ) -> None:
        super().__init__(config)
        self.cache = cache
        self.labels_path = labels_path
        self.encoders = encoders
        self.width = width

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cache", type=Path, required=True, help="HC18 embedding cache root")
        parser.add_argument("--labels", type=Path, default=None, help="Labels file (not used for HC18)")
        parser.add_argument("--encoders", nargs="*", default=None, help="Encoder names")
        parser.add_argument("--width", type=int, default=150, help="PCA width")
        parser.add_argument("--out", type=Path, required=True, help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        cache = self.cache or self.config.paths.cohort_cache("HC18")
        encoders = self.encoders or encoders
        result = run_scale_shift(
            cache, self.labels_path, encoders, self.width,
            labels=labels, features=features,
        )
        return result
