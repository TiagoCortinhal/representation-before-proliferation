# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every encoder pair against the untrained networks of its OWN two architectures.

The Q1 claim is that trained encoders agree with each other more than untrained networks do. What
that is worth depends entirely on which untrained networks. Three floors have been used so far
and they disagree about the sign:

    cross-architecture      partial RSA share 0.196, so the encoders are +0.548 above it
    same-architecture       partial RSA share 0.945, so the encoders are -0.200 BELOW it
    per-pair matched        what this module computes

The first two are both wrong for the same reason: they are one floor for all 120 pairs. A pair of
two ViT-B/16 encoders and a pair of a ResNet50 with a ViT-B/16 do not have the same floor, because
two untrained networks of the same architecture share a random geometry that two untrained
networks of different architectures do not. The floor has to be chosen per pair.

**Architecture identity is by specification, not by library.** Two encoders are the same
architecture when their block type, depth, width, patch size, attention pattern and input
resolution agree. ``DINOv2-B`` is built by timm and ``RAD-DINO`` by HuggingFace, and that
difference is irrelevant to what their untrained geometry looks like; what matters is that both
are ViT-B/14. Input resolution is part of the specification because it sets the token count, and
a ViT-B/14 at 518 pixels has 1,369 patches where one at 224 has 256.

**What the two readings would mean.** Cross-architecture pairs above their floor means training
pulls DIFFERENT architectures together, which is the convergence claim. Same-architecture pairs
below their floor means training pulls IDENTICAL architectures apart from the shared random
geometry they started with, which is close to the opposite. Both can be true at once, and the
split is the point of the analysis.
**Historical Note (5 Nov 2026 Freeze)**: Untrained networks were formally retired on
5 November 2026; no twin/untrained entries appear in the final paper artifacts. The canonical
comparators are the permutation nulls and the pixel baseline (E21). This module is retained for
historical sensitivity and provenance auditing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from ...config import Config
from ...measures import Resampler
from ...measures import Similarity

TWINS_RETIRED: bool = True
"""Decision of 5 Nov 2026: untrained network baselines are dropped from primary paper claims."""

#: Architecture by specification: ``family/width/patch/resolution`` plus the attention pattern
#: where it is not the default. Written out rather than parsed from the identifier, because the
#: identifier says which checkpoint was loaded and not what was built.
ARCHITECTURE = {
    "BiomedCLIP": "vit-B/16@224",
    "CLIP-LAION-B": "vit-B/16@224",
    "MAE-B": "vit-B/16@224",
    "Sup-ViT-B": "vit-B/16@224",
    "DINOv2-B": "vit-B/14@224",
    "RAD-DINO": "vit-B/14@518",
    "DINOv2": "vit-S/14@224",
    "FetalCLIP": "vit-L/14@224",
    "USFM": "beit-B/16@224",
    "SAM": "vit-B/16@1024-windowed",
    "MedSAM": "vit-B/16@1024-windowed",
    "UltraSAM": "vit-B/16@1024-windowed",
    "ConvNeXt-B": "convnext-B@224",
    "ResNet50": "resnet-50@224",
    "MOFO": "cswin@224",
    "SD-DIFT": "unet-sd-turbo@512",
}

#: The same table with resolution dropped, which merges DINOv2-B with RAD-DINO.
#:
#: The work order names those two as one architecture and also lists input resolution among the
#: identity criteria, and on this cohort the two cannot both hold: DINOv2-B runs at 224 and
#: RAD-DINO at 518. Both groupings are therefore computed and reported, because which one is
#: right is a judgement about whether a 256-token and a 1,369-token ViT-B/14 share an untrained
#: geometry, and that is not a question this module should answer silently.
ARCHITECTURE_IGNORING_RESOLUTION = {
    name: spec.split("@")[0] + ("-windowed" if "windowed" in spec else "")
    for name, spec in ARCHITECTURE.items()
}

#: Untrained networks already extracted on the full cohort, and the architecture each one is.
AVAILABLE_UNTRAINED = {
    # the audited timm pair, three seeds each, built October
    "random_resnet50_s0": "resnet-50@224",
    "random_resnet50_s1": "resnet-50@224",
    "random_resnet50_s2": "resnet-50@224",
    "random_vitb16_s0": "vit-B/16@224",
    "random_vitb16_s1": "vit-B/16@224",
    "random_vitb16_s2": "vit-B/16@224",
    # the minimal build of ten, 27-28 October, one per uncovered architecture group and two
    # seeds for the SAM family because it holds three encoders
    "random_SAM_s0": "vit-B/16@1024-windowed",
    "random_SAM_s1": "vit-B/16@1024-windowed",
    "random_DINOv2_s0": "vit-S/14@224",
    "random_DINOv2-B_s0": "vit-B/14@224",
    "random_RAD-DINO_s0": "vit-B/14@518",
    "random_ConvNeXt-B_s0": "convnext-B@224",
    "random_FetalCLIP_s0": "vit-L/14@224",
    "random_USFM_s0": "beit-B/16@224",
    "random_MOFO_s0": "cswin@224",
    "random_SD-DIFT_s0": "unet-sd-turbo@512",
}


@dataclass(frozen=True)
class PairFloor:
    """One encoder pair, the untrained pair that matches it, and why if it has none."""

    left: str
    right: str
    left_architecture: str
    right_architecture: str
    same_architecture: bool
    floor_left: str | None = None
    floor_right: str | None = None
    missing: str = ""

    @property
    def matched(self) -> bool:
        return self.floor_left is not None and self.floor_right is not None

    def as_dict(self) -> dict:
        return {"pair": "%s|%s" % (self.left, self.right),
                "left_architecture": self.left_architecture,
                "right_architecture": self.right_architecture,
                "same_architecture": self.same_architecture,
                "floor": None if not self.matched else "%s|%s" % (self.floor_left,
                                                                  self.floor_right),
                "missing": self.missing}


class MatchedFloor:
    """Assigns each encoder pair its own untrained floor and measures the difference."""

    def __init__(self, config: Config | None = None, ignore_resolution: bool = False):
        self.config = config or Config()
        self.table = (ARCHITECTURE_IGNORING_RESOLUTION if ignore_resolution else ARCHITECTURE)
        self.ignore_resolution = ignore_resolution
        self.similarity = Similarity(self.config)
        self.resampler = Resampler(groups=self.config.probes.jackknife_groups,
                                   seed=self.config.probes.seed)

    # ---- architecture bookkeeping ---------------------------------------------------------------

    def groups(self) -> dict:
        out: dict = {}
        for name, spec in sorted(self.table.items()):
            out.setdefault(spec, []).append(name)
        return out

    def untrained_by_architecture(self) -> dict:
        """Which extracted untrained networks exist per architecture, under this grouping."""
        out: dict = {}
        for name, spec in AVAILABLE_UNTRAINED.items():
            key = (spec.split("@")[0] if self.ignore_resolution else spec)
            out.setdefault(key, []).append(name)
        return {k: sorted(v) for k, v in out.items()}

    def assign(self) -> list:
        """One :class:`PairFloor` for each of the 120 encoder pairs.

        A same-architecture encoder pair needs TWO untrained networks of that architecture with
        different seeds. Using one network against itself would give a floor of exactly 1.0 and
        would make every same-architecture encoder pair look catastrophically below floor.
        """
        available = self.untrained_by_architecture()
        rows = []
        for left, right in combinations(sorted(self.table), 2):
            first, second = self.table[left], self.table[right]
            same = first == second
            pool_first = available.get(first, [])
            pool_second = available.get(second, [])
            if same:
                if len(pool_first) >= 2:
                    rows.append(PairFloor(left, right, first, second, True,
                                          pool_first[0], pool_first[1]))
                else:
                    rows.append(PairFloor(left, right, first, second, True, missing=
                                          "needs two untrained %s; %d extracted"
                                          % (first, len(pool_first))))
                continue
            if pool_first and pool_second:
                rows.append(PairFloor(left, right, first, second, False,
                                      pool_first[0], pool_second[0]))
            else:
                absent = [a for a, p in ((first, pool_first), (second, pool_second)) if not p]
                rows.append(PairFloor(left, right, first, second, False, missing=
                                      "no untrained network for " + " and ".join(absent)))
        return rows

    # ---- the measurement ------------------------------------------------------------------------

    def rdm(self, matrix: np.ndarray, cells: np.ndarray, categories: list) -> np.ndarray:
        centroids = Similarity.category_centroids(matrix, cells, categories)
        return Similarity.rdm_upper(centroids)

    def measure(self, spaces: dict, cells: np.ndarray, categories: list, patient: np.ndarray,
                pixel: np.ndarray | None = None, rows: np.ndarray | None = None,
                pairs: tuple[int, int] | None = None, skip: set | tuple = (),
                on_record=None) -> dict:
        """RSA, partial RSA and debiased CKA for every pair that has a matched floor.

        Partial RSA removes the PIXEL RDM from both sides before correlating, which is what makes
        it a statement about structure the images do not already carry. Without the pixel vector
        it cannot be computed, and the key is omitted rather than filled with the raw value.

        ``rows`` restricts every block, including the UNTRAINED ones, to a subset of frames. That
        is what makes a patient jackknife honest here: the floor is not a constant to be held
        fixed while the encoders are resampled, it is an agreement between two untrained networks
        measured on the same frames, and it moves when those frames change. Holding it fixed
        would attribute all of the replicate-to-replicate variation to the encoders and report an
        interval narrower than the quantity deserves.

        ``pairs`` measures only the half-open index range ``(lo, hi)`` of :meth:`assign`'s order,
        ``skip`` drops individual indices from it, and ``on_record`` is called as
        ``on_record(index, record)`` the moment a record exists. Together they are what lets one
        pass be split across array tasks and resumed after a kill.

        **A sharded record is identical to the same record from a full pass, and this is why.**
        Everything a pair's numbers depend on is computed before the loop and depends on nothing
        the loop does: the whitened blocks arrive already built, ``rows`` subsets them, and the
        RDMs are one per space. A pair reads two blocks and two RDMs and writes nothing back.
        What is NOT shard-safe is :meth:`summarise`, which is a mean over pairs and needs all of
        them; a shard therefore returns records and no summary, and the assembler
        (``run_matched_floor.py --assemble``) refuses to write a result at all while any index is
        missing or written twice, rather than quietly averaging the pairs that happen to exist.
        """
        if rows is not None:
            rows = np.asarray(rows)
            spaces = {name: block[rows] for name, block in spaces.items()}
            cells = np.asarray(cells)[rows]
            pixel = None if pixel is None else pixel[rows]
            # A category the deletion emptied cannot contribute a centroid. Filter by the CODE
            # each category carries, not by its position in the list: `cells` holds codes, and
            # comparing them against list positions emptied `categories` entirely for replicate
            # 0, so category_centroids had nothing to stack and raised
            # "need at least one array to stack". The two coincide only when every code happens
            # to equal its index, which is exactly the case that hides the bug.
            present = set(np.unique(cells).tolist())
            categories = [c for c in categories if c in present]

        rdms = {name: self.rdm(block, cells, categories) for name, block in spaces.items()}
        pixel_rdm = None if pixel is None else self.rdm(pixel, cells, categories)

        def agreement(left: str, right: str) -> dict:
            first, second = rdms[left], rdms[right]
            out = {"raw": self.similarity.pearson(first, second),
                   "cka": self.similarity.debiased_cka(spaces[left], spaces[right])}
            if pixel_rdm is not None:
                out["partial"] = self.similarity.pearson(
                    Similarity.residualise(first, pixel_rdm),
                    Similarity.residualise(second, pixel_rdm))
            return out

        assigned = self.assign()
        low, high = (0, len(assigned)) if pairs is None else pairs
        skip = set(skip)
        results = []
        for index, row in enumerate(assigned):
            if not low <= index < high or index in skip:
                continue
            if not row.matched:
                record = {**row.as_dict(), "status": "no matched floor yet"}
            elif row.left not in spaces or row.right not in spaces:
                record = {**row.as_dict(), "status": "encoder cache absent"}
            elif row.floor_left not in spaces or row.floor_right not in spaces:
                record = {**row.as_dict(), "status": "untrained cache absent"}
            else:
                encoders = agreement(row.left, row.right)
                floor = agreement(row.floor_left, row.floor_right)
                record = {**row.as_dict(), "status": "measured",
                          "encoders": encoders, "floor": floor,
                          "difference": {k: encoders[k] - floor[k] for k in encoders}}
            # The index is passed to the caller and deliberately NOT written into the record: a
            # record has to stay byte-identical to the one a monolithic pass produced, or the
            # identity gate against job 5526803_0 would be comparing two different schemas and
            # would have to be weakened to ignore the difference.
            if on_record is not None:
                on_record(index, record)
            results.append(record)
        return {"ignore_resolution": self.ignore_resolution,
                "architecture_groups": self.groups(),
                "untrained_available": self.untrained_by_architecture(),
                "n_rows": int(len(cells)),
                "pairs": results}

    # ---- summarising over pairs, which share encoders and floors -------------------------------

    MEASURES = ("raw", "partial", "cka")

    @staticmethod
    def _values(pairs: list, kind: str, same: bool) -> list:
        return [r for r in pairs if r.get("status") == "measured"
                and r["same_architecture"] is same and kind in r.get("difference", {})]

    @classmethod
    def distinct_floors(cls, rows: list, kind: str) -> int:
        """How many DIFFERENT floor values enter a mean.

        The number that stops an interval being over-read. Ten pairs drawn from two architecture
        groups carry two floor values between them, so a tight interval over those ten says the
        pairs agree with each other, not that ten independent floors were measured.
        """
        return len({round(float(r["floor"][kind]), 12) for r in rows})

    @staticmethod
    def members(row: dict) -> tuple:
        """The two encoder names of a pair record.

        ``as_dict`` writes the pair as one ``"left|right"`` string and the record's ``encoders``
        key holds the AGREEMENT values, not the names, so reading ``row["encoders"]`` here would
        silently pick up three floats. Split the pair instead.
        """
        if "left" in row and "right" in row:
            return row["left"], row["right"]
        left, _, right = str(row["pair"]).partition("|")
        return left, right

    @classmethod
    def encoder_jackknife(cls, pairs: list, kind: str, same: bool):
        """Leave one ENCODER out, drop every pair it belongs to, recompute the mean.

        Pairs are not independent observations: with sixteen encoders each one appears in fifteen
        pairs, so deleting a pair leaves the encoders that formed it still present in the mean.
        Deleting an encoder removes its whole contribution, which is the resampling unit the
        dependence actually lives at. Quote the wider of this and the patient interval.
        """
        from ...measures import Resampler

        rows = cls._values(pairs, kind, same)
        if len(rows) < 2:
            return None, []
        values = np.array([r["difference"][kind] for r in rows], dtype=float)
        encoders = sorted({name for r in rows for name in cls.members(r)})
        replicates, dropped = [], []
        for encoder in encoders:
            keep = [i for i, r in enumerate(rows) if encoder not in cls.members(r)]
            if len(keep) < 2:
                dropped.append(encoder)
                continue
            replicates.append(float(values[keep].mean()))
        if len(replicates) < 2:
            return None, dropped
        return Resampler.jackknife(float(values.mean()), replicates), dropped

    @classmethod
    def summarise(cls, pairs: list, patient_replicates: dict | None = None) -> dict:
        """Every arm, with both intervals, the wider one named, and the per-group breakdown.

        Same-architecture results are reported PER GROUP as well as pooled, because a pooled
        same-architecture mean over one group's pairs is one floor restated six times. Cross
        -architecture results are a mean over pairs with the count of distinct floors beside it,
        for the same reason.
        """
        from ...measures import Resampler

        out: dict = {}
        for kind in cls.MEASURES:
            for same in (False, True):
                rows = cls._values(pairs, kind, same)
                if not rows:
                    continue
                key = "%s|%s" % (kind, "same" if same else "cross")
                values = np.array([r["difference"][kind] for r in rows], dtype=float)
                point = float(values.mean())

                over_pairs = Resampler.jackknife(
                    point, [float(np.mean(np.delete(values, i))) for i in range(len(values))])
                over_encoders, dropped = cls.encoder_jackknife(pairs, kind, same)
                over_patients = None
                if patient_replicates:
                    series = []
                    for replicate in patient_replicates.values():
                        got = cls._values(replicate, kind, same)
                        if got:
                            series.append(float(np.mean([r["difference"][kind] for r in got])))
                    if len(series) >= 2:
                        over_patients = Resampler.jackknife(point, series)

                widths = {name: interval.width for name, interval in
                          (("pairs", over_pairs), ("encoders", over_encoders),
                           ("patients", over_patients))
                          if interval is not None and interval.ci95 is not None}
                widest = max(widths, key=widths.get) if widths else None

                out[key] = {
                    "n_pairs": len(rows),
                    "n_distinct_floors": cls.distinct_floors(rows, kind),
                    "point": point,
                    "over_pairs": over_pairs.as_dict() if over_pairs else None,
                    "over_encoders": over_encoders.as_dict() if over_encoders else None,
                    "over_patients": over_patients.as_dict() if over_patients else None,
                    "encoders_dropped_from_jackknife": dropped,
                    "quote": widest,
                    "quoted_interval": ({"pairs": over_pairs, "encoders": over_encoders,
                                         "patients": over_patients}[widest].as_dict()
                                        if widest else None),
                    "pairs": sorted(r["pair"] for r in rows),
                }
                if same:
                    groups: dict = {}
                    for row in rows:
                        groups.setdefault(row["left_architecture"], []).append(row)
                    out[key]["per_group"] = {
                        name: {"n_pairs": len(members),
                               "n_distinct_floors": cls.distinct_floors(members, kind),
                               "floor": float(members[0]["floor"][kind]),
                               "mean_difference": float(np.mean(
                                   [m["difference"][kind] for m in members])),
                               "pairs": sorted(m["pair"] for m in members)}
                        for name, members in sorted(groups.items())}
        return out

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.measures import Similarity, Resampler
import numpy as np

@analyses.register()
class MatchedFloorAnalysis(Analysis):
    """Every encoder pair against the untrained networks of its OWN two architectures."""
    name = "matched_floor"
    design = "Every encoder pair against the untrained networks of its OWN two architectures."
    requires = Requirements(
        columns=("plane", "machine", "patient"),
        min_encoders=2,
        description="matched floor needs plane/machine/patient for RSA/partial RSA/CKA"
    )

    def __init__(
        self,
        config: Config | None = None,
        ignore_resolution: bool = False,
        pairs: tuple[int, int] | None = None,
        skip: list[int] | None = None,
        patient_replicates: dict | None = None,
        on_record=None,
    ) -> None:
        super().__init__(config)
        self.matched_floor = MatchedFloor(config, ignore_resolution)
        self.pairs = pairs
        self.skip = set(skip) if skip else set()
        self.patient_replicates = patient_replicates
        self.on_record = on_record

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--ignore-resolution", action="store_true",
                            help="Group architectures ignoring input resolution")
        parser.add_argument("--pairs", type=str, default=None,
                            help="Pair index range as 'lo,hi' (for sharding)")
        parser.add_argument("--skip", type=str, default=None,
                            help="Comma-separated indices to skip")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        from .stitching import Stitching

        stitching = Stitching(self.config, width=150)
        spaces = stitching.load_spaces_for_features(features, encoders, 150)

        patient = np.asarray(labels.patient).astype(str)
        cells = np.asarray(labels.cells)
        categories = (
            list(labels.categories)
            if len(getattr(labels, "categories", ())) >= 2
            else sorted(set(cells.tolist()))
        )

        # Run matched floor measurement
        pairs_range = None
        if getattr(self, "pairs", None):
            if isinstance(self.pairs, str):
                lo, hi = map(int, self.pairs.split(","))
                pairs_range = (lo, hi)
            else:
                pairs_range = tuple(self.pairs)

        raw_skip = getattr(self, "skip", None)
        if isinstance(raw_skip, str):
            skip_set = {int(x) for x in raw_skip.split(",") if x.strip()}
        elif raw_skip:
            skip_set = {int(x) for x in raw_skip}
        else:
            skip_set = set()

        result = self.matched_floor.measure(
            spaces, cells, categories, patient,
            pairs=pairs_range,
            skip=skip_set,
            on_record=self.on_record,
        )

        # Summarize
        summary = self.matched_floor.summarise(
            result["pairs"], patient_replicates=self.patient_replicates
        )

        return {
            "ignore_resolution": result["ignore_resolution"],
            "architecture_groups": result["architecture_groups"],
            "untrained_available": result["untrained_available"],
            "n_rows": result["n_rows"],
            "pairs": result["pairs"],
            "summary": summary,
        }
