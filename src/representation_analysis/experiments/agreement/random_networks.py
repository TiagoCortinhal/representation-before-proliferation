# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Probe and purity readouts of untrained baselines, for the Table 1B ranges.

The ranges are the min and max over randomly initialised ResNet-50 and ViT-B/16 at seeds 0, 1
and 2, read from cached embeddings. The 32x32 pixel baseline is computed alongside. Probes use the
full embedding and purity uses 150 whitened components with other-patient neighbours. All values
are chance-corrected.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource
from .stitching import Stitching

NEIGHBOUR_WIDTH = 150
"""Whitened components for the purity readout."""

K = 10
"""Neighbours per image."""

CHANCE_CLASSES = {"machine": "scanner_classes", "plane": "plane_classes",
                  "operator": "operator_classes"}
"""The readout's label set, named by the config field that declares its class count.

Three named machines, six planes, four operator levels with unknown operators pooled into one.
The counts are read from :class:`~representation_analysis.config.Probes` rather than restated as
literals here, because chance is declared and not counted: a subset that happens to hold two
machines is still corrected against three, and a second copy of the number is a second place for
that rule to drift.
"""


def chances(config: Config | None = None) -> dict:
    """Chance rate per readout, from the declared class counts."""
    probes_config = (config or Config()).probes
    return {name: probes_config.chance(getattr(probes_config, field))
            for name, field in CHANCE_CLASSES.items()}

PIXELS = "pixels32"
"""Key of the downsampled-pixel baseline."""

PLACES = 2
"""Decimals for the printed ranges, rounded to nearest."""

READOUTS = (
    ("probe_scanner", "probe", "machine"),
    ("probe_operator", "probe", "operator"),
    ("probe_plane", "probe", "plane"),
    ("purity_scanner", "purity", "machine"),
    ("purity_plane", "purity", "plane"),
)
"""Readouts with a printed range, in Table 1B order."""


def purity(rows: np.ndarray, values: np.ndarray, patient: np.ndarray, k: int = K) -> dict:
    """Chance-corrected neighbourhood purity with neighbours from other patients only."""
    stage = Stitching()
    found = stage.neighbours_outside_group(
        stage.reduced(rows, width=NEIGHBOUR_WIDTH), patient, k
    )
    chance = stage.chance_factor_rates({"f": values}, patient)["f"]
    out = stage.purity(found, values, chance)
    out["chance"] = float(chance)
    return out


def probes(rows: np.ndarray, labels: dict[str, np.ndarray], patient: np.ndarray,
           config: Config | None = None) -> dict:
    """Out-of-fold balanced accuracy, raw and chance-corrected."""
    config = config or Config()
    suite = ProbeSuite(config)
    chance_of = chances(config)
    out = {}
    for name, values in labels.items():
        predicted = suite.out_of_fold(rows, values, patient)
        raw = float(ProbeSuite.balanced_accuracy(values, predicted))
        out[name] = {
            "balanced": raw,
            "corrected": float(config.probes.corrected(
                raw, getattr(config.probes, CHANCE_CLASSES[name]))),
            "chance": chance_of[name],
        }
    return out


def one_space(
    rows: np.ndarray, labels: dict[str, np.ndarray], patient: np.ndarray, k: int = K
) -> dict:
    """Probe and purity readouts for one baseline space."""
    return {
        "n_frames": int(len(rows)),
        "dim": int(rows.shape[1]),
        "probe": probes(rows, labels, patient),
        "purity": {
            name: purity(rows, values, patient, k)
            for name, values in labels.items()
            if name != "operator"
        },
    }


def readout(space: dict, kind: str, field: str) -> float:
    """Return one chance-corrected readout from a space's record."""
    if kind == "probe":
        return float(space["probe"][field]["corrected"])
    return float(space["purity"][field]["corrected"])


def ranges(spaces: dict[str, dict]) -> dict:
    """Min and max of each readout over the random networks, excluding the pixel baseline."""
    networks = {name: space for name, space in spaces.items() if name != PIXELS}
    out = {}
    for label, kind, field in READOUTS:
        values = {name: readout(space, kind, field) for name, space in networks.items()}
        low, high = min(values.values()), max(values.values())
        out[label] = {
            "min": low,
            "max": high,
            "printed": [round(low, PLACES), round(high, PLACES)],
            "n_networks": len(values),
            "per_network": values,
        }
    return out


def load_space(path: Path, expected_rows: int) -> np.ndarray:
    """Load a cached baseline space as float32 and check its row count.

    The caches are already restricted to the 12,058 audited frames. Row order is not checked.
    """
    rows = np.load(path)
    if len(rows) != expected_rows:
        raise SystemExit(
            "%s has %d rows and the restriction keeps %d; this cache was built from a different "
            "frame set" % (path, len(rows), expected_rows)
        )
    return rows.astype(np.float32)


def network_paths(directory: Path) -> dict[str, Path]:
    """Map each cached network name to its ``E_<name>.npy`` path."""
    found = {path.stem[2:]: path for path in sorted(directory.glob("E_*.npy"))}
    if not found:
        raise FileNotFoundError("no E_<name>.npy under %s" % directory)
    return found


# ---- Analysis registration ---------------------------------------------------------------------

import argparse

@analyses.register()
class RandomNetworksAnalysis(Analysis):
    """Probe and purity ranges of six untrained networks, the random baselines."""
    name = "random_networks"
    design = "Probe and purity ranges of six untrained networks, the random baselines."
    requires = Requirements(
        columns=("machine", "operator", "plane"),
        min_encoders=1,
        description="random network baselines need plane/machine/operator labels"
    )

    def __init__(
        self,
        config: Config | None = None,
        pixels_path: Path | None = None,
        random_encoders_dir: Path | None = None,
        k: int = 10,
    ) -> None:
        super().__init__(config)
        self.pixels_path = pixels_path
        self.random_encoders_dir = random_encoders_dir
        self.k = k

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cache", type=Path,
                            default=Path("data/fp_emb"),
                            help="FETAL_PLANES cache directory")
        parser.add_argument("--pixels", type=Path, required=True,
                            help="32x32 pixel features file")
        parser.add_argument("--random-encoders", type=Path, required=True,
                            help="Directory of random encoder E_*.npy files")
        parser.add_argument("--k", type=int, default=10,
                            help="k for k-NN (default: 10)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")
        from ...cohorts.labels.fp_labels import add_labels_argument
        add_labels_argument(parser)

    def _columns(self, stored: dict, keep: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "machine": stored["machine"][keep].astype(int),
            "plane": stored["plane"][keep].astype(int),
            "operator": stored["operator"][keep].astype(int),
        }

    def run(self, labels, features: dict, encoders: list) -> dict:
        patient = np.asarray(labels.patient).astype(str)
        labels_dict = {
            "machine": np.asarray(labels.machine).astype(int),
            "plane": np.asarray(labels.plane).astype(int),
            "operator": np.asarray(labels.operator).astype(int),
        }
        n_frames = len(patient)

        spaces = {}
        if self.pixels_path and Path(self.pixels_path).exists() and self.random_encoders_dir and Path(self.random_encoders_dir).is_dir():
            paths_by_name = {PIXELS: Path(self.pixels_path)}
            paths_by_name.update(network_paths(Path(self.random_encoders_dir)))
            for name, path in paths_by_name.items():
                rows = load_space(path, n_frames)
                spaces[name] = one_space(rows, labels_dict, patient, self.k)
                del rows
        else:
            for name in encoders:
                if name in features:
                    rows = np.asarray(features[name], dtype=np.float32)
                    spaces[name] = one_space(rows, labels_dict, patient, self.k)

        return {
            "n_frames": n_frames,
            "k": self.k,
            "neighbour_width": NEIGHBOUR_WIDTH,
            "chance": chances(self.config),
            "random_networks": sorted(name for name in spaces if name != PIXELS),
            "ranges_over_random_networks": ranges(spaces) if any(n != PIXELS for n in spaces) else {},
            "per_space": spaces,
        }


def _run_legacy(
    cache: Path,
    pixels: Path,
    random_encoders: Path,
    k: int,
    labels_path: Path | None,
    out: Path,
) -> None:
    """Legacy script shim - maintained for compatibility."""
    from ...cohorts.labels.fp_labels import load_fp_labels

    config = Config()
    stored, provenance = load_fp_labels(cache, labels_path)
    _ = FrameSource.restricted(stored)

    labels_obj = FrameSource(config).cohort("FETAL_PLANES", include_catch_all=False, labels_path=labels_path)

    analysis = RandomNetworksAnalysis(config, pixels_path=pixels, random_encoders_dir=random_encoders, k=k)
    result = analysis.execute(labels_obj, {}, ["pixels"])
    result.payload["cache"] = str(cache)
    result.payload["labels"] = provenance
    result.write(out)
    print("wrote %s" % out)
