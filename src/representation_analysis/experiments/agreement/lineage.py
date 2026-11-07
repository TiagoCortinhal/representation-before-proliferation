# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every mean over model pairs, recomputed without the seven pairs that share lineage.

Three models descend from SAM, three from DINOv2 and FetalCLIP from CLIP, so seven of the 120
pairs are related. Values are read from the stored per-pair results. Retention is stitched
accuracy over the target's own accuracy, and directed series drop a pair if its reverse is
related. The RSA ceiling is stored per model and is not affected.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

Pair = frozenset
Series = dict[str, dict[Any, float]]

DIRECTED = ("retention, more accurate source", "retention, less accurate source")
"""Series keyed by ordered pairs; the rest use ``frozenset`` keys."""

BOUND = 0.004
"""Largest change the paper claims for any pair mean."""

DEFAULT_LINEAGE: dict[Pair, str] = {
    frozenset(("SAM", "MedSAM")): "SAM lineage",
    frozenset(("SAM", "UltraSAM")): "SAM lineage",
    frozenset(("MedSAM", "UltraSAM")): "SAM lineage",
    frozenset(("DINOv2", "DINOv2-B")): "DINOv2 lineage",
    frozenset(("DINOv2", "RAD-DINO")): "DINOv2 lineage",
    frozenset(("DINOv2-B", "RAD-DINO")): "DINOv2 lineage",
    frozenset(("FetalCLIP", "CLIP-LAION-B")): "CLIP lineage",
}


def load_lineage(path: Path | None = None) -> dict[Pair, str]:
    """Read the related pairs and the basis for each from ``configs/lineage.yaml``."""
    if path is None or not Path(path).exists():
        return dict(DEFAULT_LINEAGE)
    declared = yaml.safe_load(Path(path).read_text())
    out: dict[Pair, str] = {}
    for entry in declared["pairs"]:
        left, right = entry["models"]
        out[frozenset((left, right))] = str(entry["basis"])
    return out


def undirected(values: dict[tuple[str, str], float]) -> dict[Pair, float]:
    """Average the two directions of each pair."""
    collected: dict[Pair, list[float]] = {}
    for (left, right), value in values.items():
        if np.isfinite(value):
            collected.setdefault(frozenset((left, right)), []).append(value)
    return {key: float(np.mean(group)) for key, group in collected.items()}


def _cka_and_nulls(results: Path) -> Series:
    """CKA and mutual k-NN between models, and their within-category nulls."""
    per_pair = _read(results, "cka.json")["per_pair"]
    out: Series = {}
    for label, field in (
        ("CKA between two models", "linear_cka"),
        ("CKA within-category null", "linear_cka_within_cell"),
        ("mutual k-NN between two models", "mutual_knn"),
        ("mutual k-NN within-category null", "mutual_knn_within_cell"),
    ):
        out[label] = {
            frozenset(key.split("|")): float(value) for key, value in per_pair[field].items()
        }
    return out


def _rsa(results: Path) -> Series:
    """RSA over the 17 categories with at least 40 images, using all 136 distances."""
    rows = _read(results, "rsa.json")["per_pair"]
    return {
        "RSA of the 17 categories": {
            frozenset((row["a"], row["b"])): float(row["rsa"]) for row in rows
        }
    }


def _retention_matrix(results: Path) -> Series:
    """Stitching retention, pooled and split by which model is more accurate."""
    matrix = _read(results, "stitch_matrix.json")
    own = {name: float(value) for name, value in matrix["self"].items()}
    directed = {
        (source, target): float(value) / own[target]
        for source, row in matrix["stitched"].items()
        for target, value in row.items()
        if source != target and own[target]
    }
    rank = {name: index for index, name in enumerate(matrix["rank_by_own_plane_accuracy"])}
    return {
        "retention (stitch matrix)": undirected(directed),
        DIRECTED[0]: {k: v for k, v in directed.items() if rank[k[0]] < rank[k[1]]},
        DIRECTED[1]: {k: v for k, v in directed.items() if rank[k[0]] > rank[k[1]]},
    }


def _property_retention(results: Path) -> Series:
    """Raw and chance-corrected retention of each probed property."""
    rows = _read(results, "property_stitch.json")["rows"]
    out: Series = {}
    for prop in sorted({str(row["property"]) for row in rows}):
        for field, suffix in (("retention", "raw"), ("corrected_retention", "corrected")):
            selected = {
                (row["giver"], row["receiver"]): float(row[field])
                for row in rows
                if row["property"] == prop and row["giver"] != row["receiver"]
            }
            if selected:
                out["%s retention, %s" % (prop, suffix)] = undirected(selected)
    return out


def _read(results: Path, name: str) -> dict:
    import json

    return json.loads((results / name).read_text())


def series(results: Path) -> Series:
    """Every mean over pairs the paper prints, as ``{label: {pair: value}}``."""
    out: Series = {}
    for part in (
        _cka_and_nulls(results),
        _rsa(results),
        _retention_matrix(results),
        _property_retention(results),
    ):
        out.update(part)
    return out


def models_in(values: dict[Any, float]) -> list[str]:
    """Return the sorted models that appear in a series' keys."""
    found: set[str] = set()
    for key in values:
        found.update(key)
    return sorted(found)


def jackknife(values: dict[Any, float], models: Iterable[str]) -> dict:
    """Delete-one-model jackknife interval, since pairs sharing a model are dependent."""
    names = list(models)
    overall = float(np.mean(list(values.values())))
    partial = [
        float(np.mean([v for key, v in values.items() if model not in key])) for model in names
    ]
    count = len(names)
    centre = float(np.mean(partial))
    error = float(np.sqrt((count - 1) / count * sum((p - centre) ** 2 for p in partial)))
    return {
        "value": overall,
        "standard_error": error,
        "low": overall - 1.96 * error,
        "high": overall + 1.96 * error,
    }


def drop(values: dict[Any, float], lineage: dict[Pair, str]) -> dict[Any, float]:
    """Drop the related pairs, in either direction."""
    return {key: v for key, v in values.items() if frozenset(key) not in lineage}


def one_statistic(label: str, values: dict[Any, float], lineage: dict[Pair, str]) -> dict:
    """Compare one series with and without the related pairs."""
    kept = drop(values, lineage)
    models = models_in(values)
    with_all = float(np.mean(list(values.values())))
    without = float(np.mean(list(kept.values())))
    return {
        "directed": label in DIRECTED,
        "n_pairs_all": len(values),
        "n_pairs_without_lineage": len(kept),
        "n_pairs_removed": len(values) - len(kept),
        "value_all_pairs": with_all,
        "value_without_lineage": without,
        "change": without - with_all,
        "absolute_change": abs(without - with_all),
        "jackknife_all_pairs": jackknife(values, models),
        "jackknife_without_lineage": jackknife(kept, models),
    }


def sweep(results: Path, lineage: dict[Pair, str]) -> dict:
    """Compare every series with and without the related pairs and report the largest change."""
    found = series(results)
    per_statistic = {
        label: one_statistic(label, values, lineage) for label, values in found.items()
    }
    worst = max(per_statistic.items(), key=lambda item: item[1]["absolute_change"])
    return {
        "n_statistics": len(per_statistic),
        "largest_absolute_change": worst[1]["absolute_change"],
        "largest_absolute_change_in": worst[0],
        "bound_the_paper_claims": BOUND,
        "every_statistic_within_the_bound": bool(
            all(entry["absolute_change"] <= BOUND for entry in per_statistic.values())
        ),
        "per_statistic": per_statistic,
    }


def groupings_without_lineage(results: Path, lineage: dict[Pair, str]) -> dict:
    """Recompute the directed share/differ retention split without the related pairs."""
    matrix = _read(results, "stitch_matrix.json")
    own = {name: float(value) for name, value in matrix["self"].items()}
    directed = {
        (source, target): float(value) / own[target]
        for source, row in matrix["stitched"].items()
        for target, value in row.items()
        if source != target and own[target]
    }
    kept = drop(directed, lineage)
    out = {}
    for field, block in matrix["groupings"].items():
        out[field] = _one_grouping(block["assignment"], directed, kept)
    return out


def _one_grouping(assignment: dict, directed: dict, kept: dict) -> dict:
    """Share and differ means for one property, with and without the related pairs."""
    row: dict[str, Any] = {}
    for name, values in (("all_pairs", directed), ("without_lineage", kept)):
        share = [v for key, v in values.items() if assignment[key[0]] == assignment[key[1]]]
        differ = [v for key, v in values.items() if assignment[key[0]] != assignment[key[1]]]
        row[name] = {
            "share_mean": float(np.mean(share)),
            "differ_mean": float(np.mean(differ)),
            "n_share": len(share),
            "n_differ": len(differ),
            "share_minus_differ": float(np.mean(share)) - float(np.mean(differ)),
        }
    row["change_in_share_minus_differ"] = (
        row["without_lineage"]["share_minus_differ"] - row["all_pairs"]["share_minus_differ"]
    )
    return row

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class LineageAnalysis(Analysis):
    """Every mean over model pairs, recomputed without the seven pairs that share lineage."""
    name = "lineage"
    design = "Every mean over model pairs, recomputed without the seven pairs that share lineage."
    requires = Requirements(
        columns=(),
        min_encoders=0,
        description="lineage correction reads pre-computed results, no cohort data needed"
    )

    def __init__(
        self,
        config: Config | None = None,
        results_dir: Path | None = None,
        lineage_path: Path | None = None,
    ) -> None:
        super().__init__(config)
        self.results_dir = results_dir
        self.lineage_path = lineage_path

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--results", type=Path, required=True,
                            help="Directory containing result JSONs (cka.json, rsa.json, etc.)")
        parser.add_argument("--lineage", type=Path,
                            default=Path("configs/lineage.yaml"),
                            help="Lineage YAML file (default: configs/lineage.yaml)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        lineage = load_lineage(self.lineage_path)
        results_dir = Path(self.results_dir) if self.results_dir is not None else self.config.paths.cache
        required_files = ("cka.json", "rsa.json", "stitch_matrix.json", "property_stitch.json")
        if all((results_dir / f).exists() for f in required_files):
            results = sweep(results_dir, lineage)
            groupings = groupings_without_lineage(results_dir, lineage)
            return {
                "lineage": results,
                "groupings_without_lineage": groupings,
            }
        return {
            "lineage_pairs": [sorted(p) for p in lineage],
            "n_lineage_pairs": len(lineage),
            "bound_the_paper_claims": BOUND,
        }
