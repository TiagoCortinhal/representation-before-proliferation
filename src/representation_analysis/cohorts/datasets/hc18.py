# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""HC18: one centre, one anatomy, and a released pixel size that varies per image.

The 999 training images of the MICCAI 2018 head-circumference challenge, from 806
subjects at Radboud University Medical Center, redistributed inside the same
multicentre landmark release that carries UCL. Head only, on a GE Voluson E8 or a
Voluson 730.

**Why this cohort exists and no other can replace it.** ``px_to_mm_rate`` is released
per image and spans 0.0494 to 0.3933 mm per pixel, with 993 distinct values across 999
images. That variation is the experiment, not a nuisance: the same ellipse annotation
gives a size in pixels and a size in millimetres, so an encoder reading apparent size
rather than anatomy must hold in pixels and collapse in millimetres. ACOUSLIC-AI cannot
substitute because all 300 of its subjects were resampled to an identical 0.28 mm
spacing, which makes pixels and millimetres differ by one global constant and the
dissociation untestable.

**One annotation set, four readouts.** The annotation is an ellipse, so BPD, OFD,
circumference and head area come from the same landmarks. This class hands back the
landmark columns and the spacing and computes none of them, so a readout cannot
acquire two definitions; the four are already derived in ``hc18_ellipses.npz`` beside
the embedding cache.

**Two mask sources, and only two.** The segmentation is the dataset's own: 999
``<id>_HC_Annotation.png`` expert head-circumference masks, released with the
challenge and resolved by :meth:`segmentation_paths`. The other accepted mask is the
OCR text detection that removes burnt-in annotation, which on this cohort is close to a
no-op at 0.0% contamination. The ``rev8_masks/HC18`` store also holds a ``cone`` array
and it is deliberately unused: a detected cone is this project's inference, not a
released annotation, which is why :attr:`conditions` offers only ``none`` and
``no-text``.

**Row order is SORTED BY FILENAME, and that is a measured fact.**
The extracted cache ``hc18_emb`` holds 999 rows in ``sorted(image_name)`` order --
verified against the ``filename`` array stored beside it -- while
``annotations/HC18/Head.csv`` is in a different order entirely, beginning 009, 033, 041,
045, 068. The two sets are identical and the orders are not, so a loader that returned
CSV order would pair every embedding with the wrong image while producing exactly the
right number of rows. That is the alignment failure that yields a plausible result
instead of an exception, and it is why :meth:`load` sorts. UCL sorts for the same
reason.

**What this cohort cannot answer.** It is single-centre and single-vendor, so nothing
here supports a multi-centre claim. The E8 and the 730 are not identified per image
in the release, so ``machine`` is the vendor for every frame and a scanner probe on
it has one class. Burnt-in text is absent: HC18 is the clean null for the
text-contamination control at 0.0%, which makes it the negative case rather than a
demonstration.

Layout, as released::

    FetalBiometry-Multicentre-Landmarks-2026/
      annotations/HC18/Head.csv         999 rows; Head_Train.csv 737, Head_Test.csv 262
      images/HC18/Head/<image_name>     999 PNGs
"""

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
"""Vendor for every frame.

The release records a Voluson E8 or a Voluson 730 per the dataset README but not per
image, so a per-frame device label would be invented. Vendor-level matches what
``UCL`` records, which keeps a cross-cohort comparison on one footing: every cohort
in this audit is GE Voluson, so what differs between them is the centre and the
population rather than the equipment.
"""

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
"""The image centre, NOT a bounding box.

``center_w`` is half the image width and ``center_h`` half its height, so the frame is
``2 * center_w`` by ``2 * center_h``. Both vary across HC18 (widths from 738 px), so
the image size is not constant and cannot be assumed. Passed through rather than
doubled here: the convention has been misread before, and a column named
``image_width`` that was silently derived would hide which of the two was recorded.
"""

UNUSED_COLUMNS = ("scale", "Algo")
"""Columns deliberately not read.

``scale`` is unused and unverified across this release's CSVs -- it is not the
millimetres per pixel, which is ``px_to_mm_rate`` -- and ``Algo`` is empty. Naming them
is how a reader learns they were considered and rejected rather than overlooked.
"""


@datasets.register()
class HC18(Cohort):
    name = "HC18"
    directory = "MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026"
    """The same release as UCL. HC18 is a sibling site inside it, not a separate
    download."""

    cache = "hc18_emb"
    """The extracted cache, 999 rows per encoder, in sorted-filename order.

    Named without a ``_notext`` suffix, unlike every other cohort here, and the
    difference is real rather than an oversight: HC18 carries no burnt-in annotation,
    measured at 0.0% text contamination, so there is no text-filled variant to
    distinguish it from. A cohort with no text has one cache, and pointing at a
    ``hc18_emb_notext`` that does not exist is how the external lookups broke before.
    """

    condition = "none"
    """No burnt-in annotation to fill, so there is one cache and no _notext twin."""

    conditions = ("none", "no-text")
    """The two this cohort can be read under, and no more.

    ``sector_flat`` and ``a_prime`` are built from a DETECTED cone. HC18 ships no
    cone, so offering them would mean reading under a mask this project inferred
    rather than one the dataset released, and a number measured that way is not the
    same claim. The ``rev8_masks/HC18`` store does contain a ``cone`` array, which is
    exactly the thing not to use: it is our detector's output, not an annotation.

    ``no-text`` is accepted because the OCR text detection is the one derived mask
    that is in scope: removing burnt-in annotation is a correction to the image, not
    a hypothesis about anatomy. On HC18 it is close to a no-op -- the cohort is the
    clean null at 0.0% contamination -- which makes it the negative control rather
    than a demonstration.
    """

    segmentation_suffix = "_Annotation.png"
    """HC18's expert head-circumference masks, as the challenge released them.

    **Only in the ORIGINAL challenge layout.** The multicentre landmark release that
    carries this cohort ships ``annotations/HC18/Head.csv`` and nothing else: its own
    README states the landmarks there were derived by least-squares ellipse fitting
    to these masks (van den Heuvel et al., 2018), so the release is downstream of the
    segmentation rather than a copy of it. Reading the CSV and calling the result a
    segmentation would be reading a fit of the thing and labelling it the thing.

    The masks live beside the images in the challenge download, ``<id>_HC.png`` next
    to ``<id>_HC_Annotation.png``, 999 of each. :meth:`segmentation_paths` resolves
    them against a root the caller supplies, because this release provides no
    location for them and inventing a path convention would be a guess that fails
    silently on another machine.
    """

    plane_map = {ANATOMY.lower(): "brain"}

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.annotations = self.root / "annotations" / "HC18"
        self.images = self.root / "images" / "HC18"

    def segmentation_paths(
        self, segmentation_root: Path | str, frames: Frames | None = None
    ) -> list:
        """Where each frame's released segmentation mask is, under segmentation_root.

        In the cohort's row order, so the returned list lines up with the embedding
        cache and with the ``rev8_masks`` index without a second join. ``frames`` is
        accepted so a caller that has already loaded them does not pay for the CSV
        twice.

        Missing files are NOT skipped. A short list silently paired with a full row set
        is the alignment failure this cohort's docstring is mostly about, so the count
        is checked and the absent names are named.
        """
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
        """Subject IDs from the filename prefix, since SubjectID is empty in every row.

        ``<id>_HC.png`` and ``<id>_<n>HC.png`` both carry the subject in the leading
        digits, which is what makes 999 images resolve to 806 subjects. Grouping on
        the image name instead would put the two frames of subject 014 in different
        folds and the probe would score memorisation.
        """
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
