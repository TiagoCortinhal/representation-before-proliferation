# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What every mean over model pairs becomes when the seven related pairs are dropped.

The paper states: "Removing the seven pairs that share initial weights or a training recipe changes
no mean over all pairs by more than 0.004." Three models descend from SAM, three from DINOv2, and
FetalCLIP from a CLIP checkpoint, so seven of the 120 unordered pairs are not two independent
draws. Every number the paper reports as a mean over pairs therefore has to survive their removal,
and this recomputes each one with and without them.

**No new compute.** Every pair-level quantity the paper prints is already stored per pair in
``results/``, so this is a re-reading of those files rather than a rerun. That is also what makes
it checkable: the inputs are the same files the gate reads.

Two things that are easy to get wrong here, both recorded because this module got one of them
wrong first:

* **Retention is not the stitched accuracy.** ``stitch_matrix.json`` stores the normalisation in
  words -- "target: stitched / target's own accuracy" -- and the two differ by a lot: the mean
  stitched accuracy off the diagonal is 0.7653 and the mean retention is 0.8821, which is the
  printed value. Reading ``stitched`` as retention reports the wrong quantity under the right name.
* **Two of the series stay directed.** "More accurate source" is 120 ordered pairs and "less
  accurate source" the other 120. Folding them into unordered pairs averages away the asymmetry
  that is the entire content of those two numbers. Lineage membership is still decided on the
  unordered pair, so a directed pair goes if its reverse would.

The RSA **ceiling** is excluded, and not by oversight: ``rsa_split.json`` stores it per MODEL, as
the correlation between two halves of one model's patients. Dropping pairs does not drop models, so
a per-model mean cannot move, and listing it among the pair means would imply a check that was not
performed.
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
"""Series whose key is an ordered pair. Everything else is keyed by an unordered ``frozenset``."""

BOUND = 0.004
"""The bound the paper's sentence claims. Compared against, never used to clamp anything.

0.004 and not 0.003, because this sweep is what moved it. Round 107 reported four of these
eighteen pair means and the largest change among those four is CKA's 0.0019; RSA, which it did not
report, moves by 0.0034. The bound was corrected in the manuscript after this module measured it,
which is the right order: the sentence follows the sweep.
"""


def load_lineage(path: Path) -> dict[Pair, str]:
    """The related pairs and the basis for each, from ``configs/lineage.yaml``."""
    declared = yaml.safe_load(path.read_text())
    out: dict[Pair, str] = {}
    for entry in declared["pairs"]:
        left, right = entry["models"]
        out[frozenset((left, right))] = str(entry["basis"])
    return out


def undirected(values: dict[tuple[str, str], float]) -> dict[Pair, float]:
    """Average the two directions of each ordered pair into one value per unordered pair."""
    collected: dict[Pair, list[float]] = {}
    for (left, right), value in values.items():
        if np.isfinite(value):
            collected.setdefault(frozenset((left, right)), []).append(value)
    return {key: float(np.mean(group)) for key, group in collected.items()}


def _cka_and_nulls(results: Path) -> Series:
    """The two image-level CKA means the paper prints, and the within-category null."""
    per_pair = _read(results, "cknna_endpoint_nulls.json")["per_pair"]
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


def _after_the_map(results: Path) -> Series:
    """The same two quantities after a ridge map, which is what the convergence claim compares."""
    rows = _read(results, "stitch_geometry.json")["per_pair"]
    out: Series = {}
    for label, field in (
        ("CKA after a linear map", "S1b_cka_after_map"),
        ("mutual k-NN after a linear map", "S1a_mutual_knn_after_map"),
    ):
        out[label] = undirected({(row["source"], row["target"]): float(row[field]) for row in rows})
    return out


def _rsa(results: Path) -> Series:
    """RSA over the categories with at least 40 images.

    ``raw`` is a block, not a number: the file stores the rank correlation restricted to the
    scanner distances, the plane ones, between-both, and over all 136. The printed 0.88 is the
    last, so that is the one taken rather than whichever reads highest.
    """
    rows = _read(results, "rsa_split.json")["per_pair"]
    return {
        "RSA of the 17 categories": {
            frozenset((row["a"], row["b"])): float(row["raw"]["all"]) for row in rows
        }
    }


def _retention_matrix(results: Path) -> Series:
    """Retention from the stitch matrix, pooled and split by the source's own accuracy."""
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
    """Raw and chance-corrected retention of each probed property.

    All four properties and both normalisations, because the paper prints the plane pair (0.88 raw,
    0.85 corrected), the scanner pair (0.960 raw, 0.95 corrected) and the operator's 0.956, and a
    sweep that covered only the ones remembered would be the wrong check.
    """
    rows = _read(results, "property_stitch_notext.json")["rows"]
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
        _after_the_map(results),
        _rsa(results),
        _retention_matrix(results),
        _property_retention(results),
    ):
        out.update(part)
    return out


def models_in(values: dict[Any, float]) -> list[str]:
    """Every model appearing in a series' keys, sorted, for the jackknife."""
    found: set[str] = set()
    for key in values:
        found.update(key)
    return sorted(found)


def jackknife(values: dict[Any, float], models: Iterable[str]) -> dict:
    """Delete-one-MODEL interval, because the pairs are not independent observations.

    Each model appears in 15 of the 120 pairs, so resampling pairs understates the spread. This
    resamples the unit that actually varies.
    """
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
    """The series without the related pairs. A directed pair goes if its reverse would."""
    return {key: v for key, v in values.items() if frozenset(key) not in lineage}


def one_statistic(label: str, values: dict[Any, float], lineage: dict[Pair, str]) -> dict:
    """One series with and without the related pairs, and the change between them."""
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
    """Every pair mean with and without the related pairs, and the largest absolute change."""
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
    """The share/differ retention split recomputed without the related pairs. Information only.

    Directed, over the 240 ordered pairs, to match ``stitch_matrix.json``'s own groupings block.
    Not a printed value and not gated: it is here because dropping related pairs could in principle
    move a grouping difference more than it moves the pooled mean, and that is worth being able to
    see.
    """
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
    """One property's share/differ means, over all pairs and over the pairs that remain."""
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
