# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""The geometry controls ensuring no frame silhouette identifies the scanner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np

from ...config import Config
from .control_geometry import (
    B_SQUARE,
    B_SQUARE_OVER,
    B_SQUARE_QUANTILE,
    CUE_MARGIN,
    EXTRACTION_FILL_STRIDE,
    EXTRACTED_CONDITIONS,
    KEEP_MASKS,
    MASK_GRID,
    MEASURED_KEEP_MASK_ACCURACY,
    MixedAreas,
    PROBE_SIDE,
    WINDOW_GRID,
    Window,
    largest_rectangle,
    largest_square,
    on_grid,
    soft_on_grid,
)
from .control_extraction import ControlsExtractionMixin
from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements

__all__ = [
    "B_SQUARE",
    "B_SQUARE_OVER",
    "B_SQUARE_QUANTILE",
    "CUE_MARGIN",
    "Controls",
    "ControlsAnalysis",
    "EXTRACTED_CONDITIONS",
    "EXTRACTION_FILL_STRIDE",
    "KEEP_MASKS",
    "MASK_GRID",
    "MEASURED_KEEP_MASK_ACCURACY",
    "MixedAreas",
    "PROBE_SIDE",
    "WINDOW_GRID",
    "Window",
    "largest_rectangle",
    "largest_square",
    "on_grid",
    "soft_on_grid",
]


class Controls(ControlsExtractionMixin):
    """(A') silhouette mixing, verification probe, and (B) crops."""

    def __init__(
        self,
        config: Config | None = None,
        controls_root: Path | str | None = None,
        grid: int = MASK_GRID,
    ):
        self.config = config or Config()
        self.probes = self.config.probes
        if controls_root is not None:
            self.root = Path(controls_root)
        elif (self.config.paths.data / "masks" / "controls").exists():
            self.root = self.config.paths.data / "masks" / "controls"
        else:
            self.root = self.config.paths.data / "out_controls"
        self.grid = int(grid)
        self._cones = None
        self._texts = None
        self._donors = None
        self._b_square = None
        self._crops = None
        self._crop_rows = None

    # ---- frozen inputs ----

    def grids(self) -> tuple:
        """Cached cone and text masks on the common grid, memory-mapped."""
        if self._cones is None:
            self._cones = np.load(self.root / "cone_grid.npy", mmap_mode="r")
            self._texts = np.load(self.root / "text_grid.npy", mmap_mode="r")
            if self._cones.shape[1] != self.grid:
                raise ValueError(
                    f"cached masks grid {self._cones.shape[1]} != expected {self.grid}"
                )
        return self._cones, self._texts

    def donors(self) -> np.ndarray:
        """Frozen donor assignment per frame (-1 where unused)."""
        if self._donors is None:
            self._donors = np.load(self.root / "a_prime_donors.npy")
        return self._donors

    # ---- (A') silhouette mixing ----

    def a_prime_keep(self, row: int) -> np.ndarray:
        """Mask shown under (A'): intersected cone minus all text masks."""
        cones, texts = self.grids()
        cone = np.array(cones[row])
        text = np.array(texts[row])
        for donor in self.donors()[row]:
            if donor < 0:
                continue
            cone &= cones[donor]
            text |= texts[donor]
        return cone & ~text

    def a_prime_areas(self, rows: np.ndarray | None = None) -> MixedAreas:
        """Kept area per frame under (A') and without control."""
        cones, texts = self.grids()
        rows = np.arange(len(self.donors())) if rows is None else np.asarray(rows)
        controlled = np.zeros(len(rows))
        uncontrolled = np.zeros(len(rows))
        for position, row in enumerate(rows):
            r = int(row)
            controlled[position] = float(self.a_prime_keep(r).mean())
            uncontrolled[position] = float(
                (np.asarray(cones[r]) & ~np.asarray(texts[r])).mean()
            )
        return MixedAreas(controlled=controlled, uncontrolled=uncontrolled)

    def a_prime_frame(
        self,
        array: np.ndarray,
        row: int,
        fill: float,
    ) -> np.ndarray:
        """Frame under (A'): kept region preserved, fill constant elsewhere."""
        from PIL import Image

        arr = np.asarray(array, dtype=np.float32).copy()
        height, width = arr.shape[0], arr.shape[1]
        keep = self.a_prime_keep(row)
        resized = Image.fromarray((keep.astype(np.uint8) * 255)).resize(
            (width, height), Image.NEAREST
        )
        lifted = np.asarray(resized, dtype=np.uint8) > 127
        arr[~lifted] = fill
        return arr

    # ---- verification probe ----

    def keep_mask_features(
        self,
        rows: np.ndarray,
        side: int = PROBE_SIDE,
    ) -> dict:
        """Downsampled and flattened keep masks per frame."""
        cones, texts = self.grids()
        rows = np.asarray(rows)
        out = {
            k: np.zeros((len(rows), side * side), dtype=np.float32)
            for k in KEEP_MASKS
        }
        for position, row in enumerate(rows):
            r = int(row)
            cone, text = np.asarray(cones[r]), np.asarray(texts[r])
            out["cone"][position] = soft_on_grid(cone, side).ravel()
            out["text"][position] = soft_on_grid(text, side).ravel()
            out["a_prime"][position] = soft_on_grid(self.a_prime_keep(r), side).ravel()
            out["union"][position] = soft_on_grid(cone & ~text, side).ravel()
        return out

    def _scanner_from_mask(
        self,
        block: np.ndarray,
        scanner: np.ndarray,
        patient: np.ndarray,
    ) -> dict:
        """Scanner balanced accuracy from mask feature matrix via patient folds."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        patient = np.asarray(patient)
        scanner = np.asarray(scanner)
        predicted = np.empty(len(scanner), dtype=object)

        for held in self.probes.fold_assignment(np.unique(patient)):
            test = np.isin(patient, held)
            if test.all() or not test.any():
                continue
            scaler = StandardScaler().fit(block[~test])
            model = LogisticRegression(
                C=self.probes.logistic_c,
                max_iter=self.probes.max_iter,
                random_state=self.probes.seed,
            )
            model.fit(scaler.transform(block[~test]), scanner[~test])
            predicted[test] = model.predict(scaler.transform(block[test]))

        scored = predicted != None  # noqa: E711
        truth = scanner[scored]
        guess = predicted[scored].astype(str)
        classes = sorted(set(truth.tolist()))
        accuracy = float(
            np.mean([np.mean(guess[truth == name] == name) for name in classes])
        )
        return {"scanner_balanced_accuracy": accuracy, "n_scored": int(scored.sum())}

    def keep_mask_probe(
        self,
        rows: np.ndarray,
        scanner: np.ndarray,
        patient: np.ndarray,
        side: int = PROBE_SIDE,
    ) -> dict:
        """Evaluate if scanner can be decoded from keep masks alone."""
        rows = np.asarray(rows)
        scanner = np.asarray(scanner)
        patient = np.asarray(patient)
        if len(scanner) != len(rows) or len(patient) != len(rows):
            raise ValueError(
                f"scanner ({len(scanner)}) and patient ({len(patient)}) "
                f"must match rows ({len(rows)})"
            )

        features = self.keep_mask_features(rows, side)
        kept_share = np.array(
            [float(self.a_prime_keep(int(r)).mean()) for r in rows]
        )
        present = sorted(set(scanner.tolist()))
        chance = float(self.probes.chance(self.probes.scanner_classes))

        report = {
            "side": int(side),
            "n_frames": int(len(rows)),
            "chance": chance,
            "n_scanners_present": len(present),
            "kept_share_by_scanner": {
                name: {
                    "n": int((scanner == name).sum()),
                    "mean": float(kept_share[scanner == name].mean()),
                    "sd": float(kept_share[scanner == name].std()),
                    "min": float(kept_share[scanner == name].min()),
                    "max": float(kept_share[scanner == name].max()),
                }
                for name in present
            },
            "masks": {},
        }
        for kind in KEEP_MASKS:
            got = self._scanner_from_mask(features[kind], scanner, patient)
            got["above_chance"] = got["scanner_balanced_accuracy"] - chance
            report["masks"][kind] = got

        read = report["masks"]["a_prime"]["scanner_balanced_accuracy"]
        report["leaves_a_cue"] = bool(read > chance + CUE_MARGIN)
        return report

    # ---- (B) crops ----

    def sweep(
        self,
        q: float = B_SQUARE_QUANTILE,
        over: str = B_SQUARE_OVER,
    ) -> np.ndarray:
        """Cached eligibility mask at one tolerance on the window grid."""
        if over not in ("frames", "scanners"):
            raise ValueError(f"over must be 'frames' or 'scanners', not {over!r}")
        filename = f"keep_over_{over}_q{round(q * 1000):03d}.npy"
        return np.load(self.root / filename)

    def window(
        self,
        q: float = B_SQUARE_QUANTILE,
        over: str = B_SQUARE_OVER,
        shape: str = "square",
    ) -> Window:
        """Largest inscribed box in the sweep at tolerance q."""
        eligible = self.sweep(q, over)
        grid = int(eligible.shape[0])
        if shape == "square":
            side, (top, left) = largest_square(eligible)
            return Window(
                grid=grid,
                top=int(top),
                bottom=int(top + side),
                left=int(left),
                right=int(left + side),
            )
        if shape == "rectangle":
            top, bottom, left, right, _ = largest_rectangle(eligible)
            return Window(
                grid=grid,
                top=int(top),
                bottom=int(bottom),
                left=int(left),
                right=int(right),
            )
        raise ValueError(f"shape must be 'square' or 'rectangle', not {shape!r}")

    def b_square(self) -> Window:
        """Derive the (B) crop window and verify against canonical record."""
        if self._b_square is None:
            found = self.window(B_SQUARE_QUANTILE, B_SQUARE_OVER, "square")
            if found != B_SQUARE:
                raise ValueError(
                    f"cached q={B_SQUARE_QUANTILE:.3f} sweep gives {found.describe()}; "
                    f"canonical (B) crop is {B_SQUARE.describe()}"
                )
            self._b_square = found
        return self._b_square

    def b_square_crop(self, array: np.ndarray) -> np.ndarray:
        """Cut frame to the (B) window in native pixels."""
        window = self.b_square()
        arr = np.asarray(array)
        top, bottom, left, right = window.pixels(arr.shape[0], arr.shape[1])
        return arr[top:bottom, left:right]

    def b_reference(self, image):
        """Whole frame resized to match the B-square crop dimensions."""
        from PIL import Image

        side = self.b_square().size[0]
        return image.resize((side, side), Image.BICUBIC)

    # ---- head-only control crops ----

    def attach_windows(self, crops: dict, rows) -> None:
        """Supply per-frame crops and cohort rows for the head-only control."""
        expected = set(crops.get("head_window", {})) | set(
            crops.get("outside_window", {})
        )
        missing = [int(r) for r in rows if int(r) not in expected]
        if missing:
            raise KeyError(
                f"missing windows for {len(missing)} rows; first: {missing[:5]}"
            )
        self._crops = crops
        self._crop_rows = [int(r) for r in rows]

    def window_crop(self, position: int, condition: str, image):
        """Crop frame to placed window or raise if not placed."""
        if self._crops is None or self._crop_rows is None:
            raise RuntimeError(f"condition {condition!r} requires attach_windows()")
        row = self._crop_rows[position]
        crop = self._crops[condition][row]
        if not crop.placed:
            raise ValueError(f"row {row} has no {condition}: {crop.reason}")
        return image.crop(crop.on(image.height, image.width))


# ---- registered analysis ----

@analyses.register()
class ControlsAnalysis(Analysis):
    """Geometry controls: text mask, cone, sector_flat, A', b_square, b_ref."""

    name = "controls"
    design = "Geometry controls: text mask, cone, sector_flat, A', b_square, b_ref."
    requires = Requirements(
        columns=("machine", "operator"),
        min_encoders=1,
        description="controls need machine/operator for scanner decodability tests",
    )

    def __init__(self, config: Config | None = None) -> None:
        super().__init__(config)
        self.controls = Controls(config)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--cohort",
            default="FETAL_PLANES",
            help="Cohort to analyse (default: FETAL_PLANES)",
        )
        parser.add_argument(
            "--cache",
            type=Path,
            help="Cache directory (default: cohort's text-filled cache)",
        )
        parser.add_argument(
            "--labels",
            type=Path,
            help="Labels file path (default: cohort's default)",
        )
        parser.add_argument(
            "--encoders",
            nargs="*",
            help="Encoder names (default: paper audit set)",
        )
        parser.add_argument(
            "--out",
            type=Path,
            required=True,
            help="Output JSON path",
        )

    def run(self, labels, features: dict, encoders: list) -> dict:
        from ...inputs import CONDITIONS

        b_sq = (
            self.controls.b_square().describe()
            if (self.controls.root / "keep_over_frames_q050.npy").exists()
            else B_SQUARE.describe()
        )
        return {
            "conditions": list(CONDITIONS),
            "b_square": b_sq,
            "native_geometry": {},
        }
