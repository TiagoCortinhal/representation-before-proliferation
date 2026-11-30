#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""HC18: one centre, one anatomy, and a released pixel size that varies per image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..base import Cohort, Frames, datasets

ANATOMY = "Head"
"""The only anatomy HC18 annotates, mapped into the shared vocabulary as ``brain``."""

CENTRE = "Radboud UMC"
"""The single clinical site. Named so that a pooled cross-cohort analysis can group."""

VENDOR = "GE Voluson"
"""Vendor for every frame."""

LANDMARKS = (
    "ofd_1_x",
    "ofd_1_y",
    "ofd_2_x",
    "ofd_2_y",
    "bpd_1_x",
    "bpd_1_y",
    "bpd_2_x",
    "bpd_2_y",
)
"""The ellipse's two axis endpoint pairs, passed through untouched."""

CENTRE_COLUMNS = ("center_w", "center_h")
"""The image centre, NOT a bounding box."""

UNUSED_COLUMNS = ("scale", "Algo")
"""Columns deliberately not read."""


@datasets.register()
class HC18(Cohort):
    name = "HC18"
    directory = "MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026"
    """The same release as UCL."""

    cache = "hc18_emb"
    """The extracted cache, 999 rows per encoder, in sorted-filename order."""

    condition = "none"
    """No burnt-in annotation to fill, so there is one cache and no _notext twin."""

    conditions = ("none", "no-text")
    """The two this cohort can be read under, and no more."""

    segmentation_suffix = "_Annotation.png"
    """HC18's expert head-circumference masks, as the challenge released them."""

    plane_map = {ANATOMY.lower(): "brain"}

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.annotations = self.root / "annotations" / "HC18"
        self.images = self.root / "images" / "HC18"

    def segmentation_paths(
        self, segmentation_root: Path | str, frames: Frames | None = None
    ) -> list:
        """Where each frame's released segmentation mask is, under segmentation_root."""
        root = Path(segmentation_root)
        frames = frames if frames is not None else self.load()
        names = [self.segmentation_name(Path(path).name) for path in frames.paths]
        paths = [root / name for name in names]

        missing = [path.name for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "%d of %d HC18 segmentation masks are absent under %s (e.g. %s). "
                "These ship only in the original challenge download, beside the images "
                "in training_set/; the multicentre release carries the fitted "
                "landmarks instead."
                % (len(missing), len(paths), root, ", ".join(missing[:3]))
            )
        return paths

    def _table(self) -> pd.DataFrame:
        """The annotation table, sorted by image name to match cache row order."""
        path = self.annotations / ("%s.csv" % ANATOMY)
        if not path.exists():
            raise FileNotFoundError(
                "no HC18 annotation CSV at %s. HC18 ships inside the multicentre "
                "landmark release, under annotations/HC18/, so a tree that has UCL "
                "but not this file is an incomplete copy of one archive rather than "
                "a missing download." % path
            )
        table = pd.read_csv(path)
        table["path"] = [self.images / ANATOMY / name for name in table["image_name"]]
        return table.sort_values("image_name").reset_index(drop=True)

    @staticmethod
    def _subjects(table: pd.DataFrame) -> np.ndarray:
        """Subject IDs from the filename prefix, since SubjectID is empty in every row."""
        return table["image_name"].str.extract(r"^(\d+)")[0].to_numpy()

    def load(self) -> Frames:
        table = self._table()
        extra = {
            name: table[name].to_numpy()
            for name in LANDMARKS
            if name in table.columns
        }
        extra.update(
            {
                name: table[name].to_numpy(dtype=float)
                for name in CENTRE_COLUMNS
                if name in table.columns
            }
        )
        extra["split"] = table.get(
            "Split", pd.Series([""] * len(table))
        ).to_numpy()
        extra["image_name"] = table["image_name"].to_numpy()
        return Frames(
            paths=list(table["path"]),
            patient=self._subjects(table),
            plane=self._map_planes(table[[]].assign(a=ANATOMY.lower())["a"]),
            machine=np.array([VENDOR] * len(table)),
            centre=np.array([CENTRE] * len(table)),
            spacing=table["px_to_mm_rate"].to_numpy(dtype=float),
            extra=extra,
        )
