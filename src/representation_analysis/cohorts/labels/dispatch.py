# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Where each cohort's labels come from, per cohort rather than per caller.

``FrameSource.cohort(name)`` took a cohort name and then resolved its labels to
``<cache root>/fp_emb/fp_labels.npz`` for every value of ``name``. It also required
the keys ``mach_names``, ``op_names`` and ``train``, which only FETAL PLANES has. So
``FrameSource.cohort("UCL")`` returned FETAL PLANES labels carrying the string
``"UCL"``, with no exception and no warning: the wrong cohort, correctly shaped.

It never fired. All 44 call sites in this tree pass ``"FETAL_PLANES"``, so no stored
result is mislabelled and nothing needs rechecking. It was a trap laid for the next
dataset, which is exactly what this refactor is for.

**Two label sources, because the two cases are genuinely different.**

:class:`FetalPlanesLabels` reads the released ``fp_labels.npz``. Its body is the
previous implementation unchanged, down to the order the arrays are restricted in,
because every published number was computed through it.
``checks/check_cohort_labels.py`` asserts it against a transcribed copy of the old code.

:class:`FramesLabels` derives labels from any cohort's own ``load()``. This is the
generic path a new dataset gets for free, and it is honest about what it cannot
provide: there is no train split and no catch-all machine outside FETAL PLANES, so those
come back ``None`` and :meth:`CohortLabels.require` names them if an analysis asks.

**``keep`` means the same thing in both.** It is a mask in the EMBEDDING CACHE's row
order, and it is the only array that is; everything else on :class:`CohortLabels` is
already restricted by it. For the generic path the cache was written in ``load()``
order, so ``keep`` is all-true unless a cohort has its own reason to drop rows.
Getting this wrong is the one failure here that yields a plausible number instead of
an exception.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ...config import CATCH_ALL, Config
from ...inputs.sources.frames import CohortLabels
from ...registry import label_sources
from ..base import datasets


def _cells_and_categories(primary, plane_codes, primary_names, plane_names, min_cell):
    """The ``<group>|<plane>`` cell labels, counts, and ones above min_cell.

    Shared because the cell string is the key a per-cell result is filed under, and
    two implementations of it would file the same cell under two names.
    """
    if primary is None:
        cells = np.array([str(plane_names[p]) for p in plane_codes])
    else:
        cells = np.array(
            [
                "%s|%s" % (primary_names[m], plane_names[p])
                for m, p in zip(primary, plane_codes)
            ]
        )
    counts = {c: int((cells == c).sum()) for c in np.unique(cells)}
    return cells, counts, sorted(c for c, n in counts.items() if n >= min_cell)


class LabelSource(ABC):
    """How one cohort's labels are produced, aligned to its embedding cache."""

    cohort: str = ""
    """The cohort name this source serves, and its registry key."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()

    @abstractmethod
    def load(
        self,
        include_catch_all: bool = False,
        min_cell: int = 40,
        labels_path: Path | None = None,
    ) -> CohortLabels:
        """This cohort's labels, restricted, with keep in cache row order."""


@label_sources.register()
class FetalPlanesLabels(LabelSource):
    """FETAL PLANES, from the released ``fp_labels.npz``.

    The body is the previous ``FrameSource.cohort`` unchanged. The restriction is
    applied to ``machine`` first and then to every other column with the same mask,
    in that order, because that is the order the published numbers were computed in
    and the cell strings are built from the already-restricted codes.
    """

    cohort = "FETAL_PLANES"

    def default_labels_path(self) -> Path:
        """``fp_emb/fp_labels.npz`` under the cache root.

        The RAW cache's label file, borrowed by the masked caches: the text-filled
        caches carry the same frames in the same order and no label file of their own.
        """
        from ...config import paths as _paths

        root = self.config.paths.cache
        for candidate in [
            root
            / "embeddings"
            / "pooled"
            / _paths.RAW_FETAL_PLANES_CACHE
            / "fp_labels.npz",
            root / "metadata" / "labels" / "fp_labels.npz",
            root / _paths.RAW_FETAL_PLANES_CACHE / "fp_labels.npz",
        ]:
            if candidate.exists():
                return candidate
        return (
            root
            / "embeddings"
            / "pooled"
            / _paths.RAW_FETAL_PLANES_CACHE
            / "fp_labels.npz"
        )

    def load(
        self,
        include_catch_all: bool = False,
        min_cell: int = 40,
        labels_path: Path | None = None,
    ) -> CohortLabels:
        path = (
            Path(labels_path)
            if labels_path is not None
            else self.default_labels_path()
        )
        stored = np.load(path, allow_pickle=True)

        machine_names = [str(s) for s in stored["mach_names"]]
        plane_names = [str(s) for s in stored["plane_names"]]
        machine = stored["machine"].astype(int)
        keep = (
            np.ones(len(machine), dtype=bool)
            if include_catch_all
            else machine != machine_names.index(CATCH_ALL)
        )

        machine = machine[keep]
        plane = stored["plane"][keep]
        cells, counts, categories = _cells_and_categories(
            machine, plane, machine_names, plane_names, min_cell
        )
        return CohortLabels(
            name=self.cohort,
            keep=keep,
            machine=machine,
            plane=plane,
            operator=stored["operator"][keep],
            patient=stored["patient"][keep],
            train=stored["train"][keep],
            machine_names=machine_names,
            plane_names=plane_names,
            operator_names=[str(x) for x in stored["op_names"]],
            cells=cells,
            categories=categories,
            category_counts=counts,
            include_catch_all=bool(include_catch_all),
            min_cell=int(min_cell),
        )


class FramesLabels(LabelSource):
    """Any cohort, derived from its own ``Cohort.load()``.

    Not registered: it is the fallback for a cohort that declares no source of its own,
    so it serves every cohort rather than one. A dataset whose labels need anything
    special registers a subclass under its own name and this is never reached for it.

    **What it cannot supply, and says so by returning None.** There is no train split
    outside FETAL PLANES, and no catch-all machine either, so ``include_catch_all`` is
    accepted and has no effect here -- recorded on the result rather than silently
    ignored, because a caller passing it is asking for a restriction this cohort has
    no notion of.

    The grouping column is ``machine`` when the cohort records a device and ``centre``
    when it records a site instead; the five-country set has countries and no device,
    and a cell keyed on a missing column would be one string for the whole cohort.
    """

    def __init__(self, cohort_name: str, config: Config | None = None) -> None:
        super().__init__(config)
        self.cohort = cohort_name

    def load(
        self,
        include_catch_all: bool = False,
        min_cell: int = 40,
        labels_path: Path | None = None,
    ) -> CohortLabels:
        if labels_path is not None:
            raise ValueError(
                "%s has no label FILE; its labels come from %s.load(). A labels_path "
                "here would be read as a second source of truth for the same cohort, "
                "which is the defect this class exists to remove."
                % (self.cohort, datasets.get(self.cohort).__qualname__)
            )

        dataset = datasets.get(self.cohort)(
            self.config.paths.cohort_root(self.cohort)
        )
        frames = dataset.load()

        plane_names = sorted({str(p) for p in frames.plane})
        plane_index = {name: i for i, name in enumerate(plane_names)}
        plane = np.array([plane_index[str(p)] for p in frames.plane], dtype=int)

        grouping = frames.machine if frames.machine is not None else frames.centre
        group_names, group = None, None
        if grouping is not None:
            group_names = sorted({str(g) for g in grouping})
            index = {name: i for i, name in enumerate(group_names)}
            group = np.array([index[str(g)] for g in grouping], dtype=int)

        operator_names, operator = None, None
        if frames.operator is not None:
            operator_names = sorted({str(o) for o in frames.operator})
            index = {name: i for i, name in enumerate(operator_names)}
            operator = np.array([index[str(o)] for o in frames.operator], dtype=int)

        cells, counts, categories = _cells_and_categories(
            group, plane, group_names, plane_names, min_cell
        )
        return CohortLabels(
            name=self.cohort,
            keep=np.ones(len(frames), dtype=bool),
            machine=group,
            plane=plane,
            operator=operator,
            patient=np.asarray(frames.patient),
            train=None,
            machine_names=group_names,
            plane_names=plane_names,
            operator_names=operator_names,
            cells=cells,
            categories=categories,
            category_counts=counts,
            include_catch_all=bool(include_catch_all),
            min_cell=int(min_cell),
            spacing=frames.spacing,
            centre=frames.centre,
            subplane=frames.subplane,
            extra=frames.extra,
        )


def source_for(cohort: str, config: Config | None = None) -> LabelSource:
    """The registered label source for ``cohort``, or generic frames-derived one.

    The fallback is deliberate rather than an error: a new dataset should work the
    moment its ``Cohort`` subclass exists, without also having to write a label source.
    A cohort whose labels need special handling registers one and shadows this.
    """
    if cohort in label_sources:
        return label_sources.get(cohort)(config)
    return FramesLabels(cohort, config)
