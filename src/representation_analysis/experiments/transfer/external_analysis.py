# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Plane accuracy on the external cohorts, against held-out FETAL PLANES patients."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ...registry import analyses, Analysis, Requirements
from ...config import Config, paths
from ...cohorts.datasets.african import African
from ...encoders import registry
from .external import INNER_FOLDS, SEED, inner_folds, reduce
from ...measures import ProbeSuite
from ...inputs import FrameSource

FP_PLANE_TO_SHARED = {0: "brain", 1: "abdomen", 2: "femur", 3: "thorax"}
"""FETAL PLANES codes of the planes an external cohort also carries."""

SHARED_PLANES = {
    "UCL": ("brain", "abdomen", "femur"),
    "AFRICAN_PLANES": ("brain", "abdomen", "femur", "thorax"),
}
"""Shared planes per target."""

TARGETS = tuple(SHARED_PLANES)


@analyses.register()
class External(Analysis):
    """Plane accuracy on external cohorts against held-out FETAL PLANES patients.

    The plane probe is trained on FETAL PLANES restricted to the planes the target shares
    (three for UCL, four for the five-country cohort) and scored as balanced accuracy on
    held-out FETAL PLANES patients and on the whole target, with one probe per patient-grouped fold.
    """

    name = "external"
    design = (
        "Plane accuracy on external cohorts against held-out FETAL PLANES patients. "
        "The plane probe is trained on FETAL PLANES restricted to the planes the target shares "
        "and scored as balanced accuracy on held-out FETAL PLANES patients and on the whole target, "
        "with one probe per patient-grouped fold."
    )
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=1,
        description="needs plane labels and patient grouping for cross-cohort transfer"
    )

    def __init__(
        self,
        config: Config | None = None,
        target: str = "UCL",
        target_cache: Path | None = None,
        width: str = "full",
    ) -> None:
        super().__init__(config)
        if target not in TARGETS:
            raise ValueError("target must be one of %s" % list(TARGETS))
        self.target = target
        self.target_cache = target_cache
        self.width = width

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--target", required=True, choices=TARGETS,
                            help="Target cohort: UCL or AFRICAN_PLANES")
        parser.add_argument("--fp-cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"),
                            help="FETAL_PLANES cache directory")
        parser.add_argument("--target-cache", type=Path, default=None,
                            help="Target cohort cache directory")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--width", default="full",
                            help="Width for reduction (default: full)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")
        from ...cohorts.labels.fp_labels import add_labels_argument
        add_labels_argument(parser)

    def _source_labels(self, fp_cache: Path, labels_path: Path | None = None) -> tuple:
        wanted = SHARED_PLANES[self.target]
        codes = [code for code, name in FP_PLANE_TO_SHARED.items() if name in wanted]
        from ...cohorts.labels.fp_labels import load_fp_labels
        stored, _ = load_fp_labels(fp_cache, labels_path)
        keep = np.isin(stored["plane"], codes)
        plane = np.array([FP_PLANE_TO_SHARED[int(code)] for code in stored["plane"][keep]])
        return keep, plane, np.asarray(stored["patient"])[keep]

    def _target_labels(self, target: str, cache: Path) -> tuple:
        if target == "UCL":
            stored = np.load(cache / "ucl_frames.npz", allow_pickle=True)
            plane = np.asarray(stored["plane"]).astype(str)
        elif (cache / "afr_labels.npz").exists():
            stored = np.load(cache / "afr_labels.npz", allow_pickle=True)
            names = [str(v) for v in stored["plane_names"]]
            raw = [names[int(code)] for code in stored["plane"]]
            plane = np.array([African.plane_map.get(name.lower(), name.lower()) for name in raw])
        else:
            with np.load(cache / "frames.npz", allow_pickle=False) as stored:
                raw = np.asarray(stored["plane"]).astype(str)
            plane = np.array([African.plane_map.get(name.lower(), name.lower()) for name in raw])
            unknown = sorted(set(plane) - set(African.plane_map.values()) - set(African.plane_map))
            if unknown:
                raise SystemExit(
                    "%s/frames.npz has plane names this cohort does not define (%s)"
                    % (cache, ", ".join(unknown))
                )
        keep = np.isin(plane, list(SHARED_PLANES[target]))
        if not keep.any():
            raise SystemExit("no target frame has a shared plane")
        return keep, plane[keep]

    def _features_for(
        self,
        encoder: str,
        fp_cache: Path,
        target_cache: Path,
        source_keep: np.ndarray,
        target_keep: np.ndarray,
    ) -> tuple | None:
        source_path = fp_cache / ("E_%s.npy" % encoder)
        target_path = target_cache / ("E_%s.npy" % encoder)
        if not source_path.exists() or not target_path.exists():
            return None
        source = np.load(source_path)[source_keep].astype(np.float32)
        held = np.load(target_path)
        if len(target_keep) != len(held):
            return "rows: cache holds %d, cohort lists %d" % (len(held), len(target_keep))
        held = held[target_keep].astype(np.float32)
        if source.shape[1] != held.shape[1]:
            return "width: %s has %d here and %d there" % (encoder, source.shape[1], held.shape[1])
        return source, held

    def _predictions_for(self, features: dict, plane: np.ndarray, patient: np.ndarray, width: str) -> dict:
        probe = ProbeSuite()
        everything = np.ones(len(plane), bool)
        folds = inner_folds(patient, everything)

        out = {}
        for name, (source, held) in features.items():
            identification = np.empty(len(plane), dtype=object)
            target_votes = []
            for fold in folds:
                train = everything & ~fold
                stacked = np.vstack([source, held])
                space = reduce(stacked, width, np.concatenate([train, np.zeros(len(held), bool)]))
                source_space, target_space = space[: len(source)], space[len(source) :]

                fitted = probe.fit(source_space[train], plane[train])
                identification[fold] = fitted.predict(source_space[fold])
                target_votes.append(fitted.predict(target_space))

            out[name] = {"id_pred": identification, "ood_pred": np.stack(target_votes)}
            print("    %-14s done" % name, flush=True)
        return out

    def _cohort_arm(self, features: dict, plane: np.ndarray, patient: np.ndarray,
                    target_plane: np.ndarray, width: str) -> dict:
        guesses = self._predictions_for(features, plane, patient, width)
        per_model = {}
        for encoder, entry in guesses.items():
            identification = float(ProbeSuite.balanced_accuracy(plane, entry["id_pred"]))
            ood = float(
                np.mean([ProbeSuite.balanced_accuracy(target_plane, votes) for votes in entry["ood_pred"]])
            )
            per_model[encoder] = {
                "id_balanced": identification,
                "ood_balanced": ood,
                "balanced_change": ood - identification,
            }
        return {
            "n_source": int(len(plane)),
            "n_target": int(len(target_plane)),
            "n_encoders": len(per_model),
            "per_model": per_model,
        }

    def run(self, labels, features: dict, encoders: list) -> dict:
        fp_cache = self.config.paths.cohort_cache("FETAL_PLANES")
        target_cache = self.target_cache or self.config.paths.cohort_cache(self.target)

        has_disk_labels = (
            (fp_cache / "fp_labels.npz").exists()
            or (fp_cache.parent / "fp_emb" / "fp_labels.npz").exists()
        ) and any(
            (target_cache / f).exists()
            for f in ("ucl_frames.npz", "afr_labels.npz", "frames.npz")
        )

        if has_disk_labels:
            source_keep, plane, patient = self._source_labels(fp_cache)
            target_keep, target_plane = self._target_labels(self.target, target_cache)

            combined_features = {}
            skipped = {}
            for name in encoders:
                got = self._features_for(name, fp_cache, target_cache, source_keep, target_keep)
                if got is None:
                    skipped[name] = "not cached in both cohorts"
                elif isinstance(got, str):
                    skipped[name] = got
                else:
                    combined_features[name] = got
        else:
            raw_plane = getattr(labels, "plane_label", labels.plane)
            mapped = np.array([
                FP_PLANE_TO_SHARED.get(int(p), str(p))
                if isinstance(p, (int, np.integer))
                else str(p).lower().replace("fetal ", "")
                for p in raw_plane
            ])
            keep = np.isin(mapped, list(SHARED_PLANES[self.target]))
            plane = mapped[keep]
            patient = np.asarray(labels.patient)[keep]
            target_plane = plane
            combined_features = {
                name: (np.asarray(features[name])[keep], np.asarray(features[name])[keep])
                for name in encoders
                if name in features
            }
            skipped = {}

        if not combined_features:
            raise SystemExit("no encoder is cached in both cohorts")

        arm = self._cohort_arm(combined_features, plane, patient, target_plane, self.width)

        return {
            "target": self.target,
            "width": self.width,
            "inner_folds": INNER_FOLDS,
            "seed": SEED,
            "shared_planes": list(SHARED_PLANES[self.target]),
            "skipped": skipped,
            "arm": arm,
        }


def _run_legacy(
    target: str,
    fp_cache: Path,
    target_cache: Path | None,
    encoders: list[str] | None,
    width: str,
    labels_path: Path | None,
    out: Path,
) -> None:
    """Legacy script shim - maintained for compatibility."""
    from ...cohorts.labels.fp_labels import load_fp_labels
    from ...config import paths

    config = Config()
    target_cache = target_cache or paths.cohort_cache(target)

    analysis = External(config, target=target, target_cache=target_cache, width=width)

    # We need to invoke a custom run path for external
    result = analysis.execute(
        FrameSource(config).cohort("FETAL_PLANES", labels_path=labels_path),
        {},  # features not used the same way
        encoders or list(registry.PAPER_AUDIT),
    )
    result.payload["target"] = target
    result.payload["width"] = width
    result.payload["inner_folds"] = INNER_FOLDS
    result.payload["seed"] = SEED
    result.payload["shared_planes"] = list(SHARED_PLANES[target])

    result.write(out)
    print("wrote %s" % out)