# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patch-level agreement conditioned on probe correctness."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...biometrics.clinical.correctness import CorrectnessConditioningAnalyzer
from ...config import Config
from ...inputs.selection import frame_lists
from ..capacity.resnet_series import PANEL_ENCODERS
from .agreement import MEASURES, PatchAgreementAnalyzer


class PatchCorrectnessAnalyzer:
    """Evaluates patch-level agreement split on probe correctness classes.

    Projects each image's consensus probe correctness label (`all_correct`
    across all 16 linear probes vs `some_wrong`) onto its covered 7x7 patches
    by image path, then compares representational agreement at matched patch
    counts using patient-disjoint draws and encoder-bootstrap intervals.
    """

    def __init__(
        self,
        config: Config | None = None,
        patch_analyzer: PatchAgreementAnalyzer | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.patch_analyzer = patch_analyzer or PatchAgreementAnalyzer(
            self.config, encoders=encoders
        )
        self.correctness_analyzer = CorrectnessConditioningAnalyzer(self.config)
        self.encoders = encoders

    def load_correctness_image_labels(
        self, frame_list_path: str | Path, oof_arrays_dir: str | Path
    ) -> tuple[dict[str, tuple[bool, Any]], int, int, int]:
        """Map image paths to (all_correct_bool, patient_id) from OOF labels."""
        _, paths, _, patient, plane = frame_lists.read(str(frame_list_path))
        patient_arr = np.asarray(patient)
        truth = np.array([str(int(c)) for c in np.asarray(plane)])
        n_total = len(truth)
        correct = np.ones(n_total, dtype=bool)
        arrays_root = Path(oof_arrays_dir)
        for name in self.encoders:
            pred = np.load(arrays_root / f"oof_labels_{name}.npy").astype(str)
            correct &= pred == truth
        by_path: dict[str, tuple[bool, Any]] = {}
        for idx, path in enumerate(paths):
            by_path[str(path)] = (bool(correct[idx]), patient_arr[idx])
        return (
            by_path,
            int(n_total),
            int(correct.sum()),
            int((~correct).sum()),
        )

    def evaluate(
        self,
        image_paths: list[str],
        dense_root: str | Path,
        frame_list_path: str | Path,
        oof_arrays_dir: str | Path,
        out_path: str | Path,
        n_patches: int = 20000,
        components: int = 150,
        k: int = 81,
        draws: int = 20,
        seed: int = 0,
        encoder_replicates: int = 2000,
        normalise: str = "l2",
        max_images: int = 0,
    ) -> dict[str, Any]:
        """Run patch-level correctness split analysis and save JSON record."""
        t0 = time.time()
        universe = self.patch_analyzer.build_patch_universe(
            image_paths=image_paths,
            cohort="FETAL_PLANES",
            dense_root=dense_root,
            n_patches=n_patches,
            components=components,
            seed=seed,
        )
        paths = universe["paths"]
        sel = universe["sel"]
        feats150 = universe["feats150"]
        take = universe["take"]
        n_avail = universe["n_avail"]

        if max_images and max_images < len(paths):
            keep_mask = sel[:, 0] < max_images
            sel = sel[keep_mask]
            feats150 = {enc: feats150[enc][keep_mask] for enc in self.encoders}
            take = int(len(sel))

        by_path, n_rows, n_ac, n_sw = self.load_correctness_image_labels(
            frame_list_path, oof_arrays_dir
        )
        img_paths = [str(p) for p in paths]
        missing = [p for p in img_paths if p not in by_path]
        if missing:
            raise KeyError(
                f"Label join: {len(missing)} of {len(img_paths)} images lack label"
            )

        img_correct = np.array([by_path[p][0] for p in img_paths], dtype=bool)
        img_patient = np.array([by_path[p][1] for p in img_paths])

        patch_img = sel[:, 0]
        patch_correct = img_correct[patch_img]
        patch_patient = img_patient[patch_img]

        all_correct_rows = np.flatnonzero(patch_correct)
        some_wrong_rows = np.flatnonzero(~patch_correct)
        if len(all_correct_rows) == 0 or len(some_wrong_rows) == 0:
            raise ValueError("One correctness class is empty at patch level.")

        sets = {"all_correct": all_correct_rows, "some_wrong": some_wrong_rows}
        smaller_name = min(sets, key=lambda s: len(sets[s]))
        larger_name = max(sets, key=lambda s: len(sets[s]))
        s_rows, l_rows = sets[smaller_name], sets[larger_name]
        target = int(len(s_rows))

        k_eff = int(k)
        k_note = "requested"
        if k_eff >= target:
            k_eff = max(2, target // 4)
            k_note = f"clamped: requested {k} >= matched_n {target}"
        chance = k_eff / float(target)

        smaller_pairs = self.correctness_analyzer.all_pairs_dict(
            feats150, list(self.encoders), s_rows, k_eff, normalise
        )
        rng = np.random.default_rng(seed)
        larger_draw_pairs = []
        for _ in range(draws):
            drow = self.correctness_analyzer.patient_disjoint_draw(
                patch_patient, l_rows, target, rng
            )
            larger_draw_pairs.append(
                self.correctness_analyzer.all_pairs_dict(
                    feats150, list(self.encoders), drow, k_eff, normalise
                )
            )

        larger_pairs = {
            m: {
                key: float(np.nanmean([d[m][key] for d in larger_draw_pairs]))
                for key in smaller_pairs[m]
            }
            for m in MEASURES
        }

        arm_pairs = {smaller_name: smaller_pairs, larger_name: larger_pairs}
        per_measure: dict[str, Any] = {}
        for m in MEASURES:
            ac = arm_pairs["all_correct"][m]
            sw = arm_pairs["some_wrong"][m]
            ac_mean = float(np.nanmean(list(ac.values())))
            sw_mean = float(np.nanmean(list(sw.values())))
            diff_pairs = {key: ac[key] - sw[key] for key in ac}
            per_measure[m] = {
                "all_correct_mean": ac_mean,
                "all_correct_ci95_encoder_bootstrap": (
                    self.correctness_analyzer.encoder_bootstrap(
                        ac, list(self.encoders), seed, encoder_replicates
                    )
                ),
                "some_wrong_mean": sw_mean,
                "some_wrong_ci95_encoder_bootstrap": (
                    self.correctness_analyzer.encoder_bootstrap(
                        sw, list(self.encoders), seed, encoder_replicates
                    )
                ),
                "difference_all_correct_minus_some_wrong": ac_mean - sw_mean,
                "difference_ci95_encoder_bootstrap": (
                    self.correctness_analyzer.encoder_bootstrap(
                        diff_pairs,
                        list(self.encoders),
                        seed,
                        encoder_replicates,
                    )
                ),
            }

        record: dict[str, Any] = {
            "analysis": (
                "patch_agreement_by_correctness (FP patches split on "
                "all-correct vs some-wrong)"
            ),
            "cohort": "FETAL_PLANES",
            "unit": "patch",
            "grid": self.patch_analyzer.grid_size,
            "n_images": len(paths),
            "n_patches_used": take,
            "n_common_patches_available": n_avail,
            "n_all_correct_patches": int(len(all_correct_rows)),
            "n_some_wrong_patches": int(len(some_wrong_rows)),
            "smaller_set": smaller_name,
            "larger_set": larger_name,
            "matched_n_patches": target,
            "k": k_eff,
            "k_note": k_note,
            "chance_mutual_knn": chance,
            "draws": draws,
            "encoder_order": list(self.encoders),
            "n_encoders": len(self.encoders),
            "correctness_image_labels": {
                "frame_list": str(frame_list_path),
                "arrays": str(oof_arrays_dir),
                "n_rows": n_rows,
                "n_all_correct_images": n_ac,
                "n_some_wrong_images": n_sw,
            },
            "per_measure": per_measure,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "seconds": round(time.time() - t0, 1),
            "capped": bool(max_images),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(record, indent=1))
        return record
