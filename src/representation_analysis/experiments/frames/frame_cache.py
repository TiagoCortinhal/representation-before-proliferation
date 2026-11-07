# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The no-text frames, masked once and read thereafter.

Every arm of the head-only control starts from the same image: the native frame with the burnt-in
annotation removed. ``none`` embeds it whole, ``head_window`` and ``outside_window`` crop it. That
preparation was being redone for every encoder and every condition, and it is not cheap. Measured
on this host, 60 frames at a time:

    PNG decode alone        9.5 ms per frame
    decode + no-text      108.3 ms per frame

So the decode is 9% of it and the masking is 91%, which is why the fixed cost per run was about
four and a half minutes regardless of whether the encoder's GPU work was thirty seconds or
thirteen. Parallel decode workers would have attacked the 9%.

Cached as raw ``uint8`` per frame. Not as PNG, which would put the decode back; not as one array,
because the native sizes differ by scanner and within Voluson E6. About 1.9 MB a frame, so roughly
5 GB for the 2,563-row set.

**Keyed by the frame's stored path, never by position.** The row set a cache was built with and the
row set a run asks for need not be the same -- ``none`` runs on 2,677 rows and the window arms on
2,563 -- so a positional cache would hand the wrong image to every row after the first difference,
silently, with every array still the right shape. The key is the basename of the stored path, which
is unique across this cohort and asserted so by ``Paths.local_frames`` before any of this runs.

The manifest records an md5 per file. It is checked on read when ``verify`` is set, and always for
the sample the builder writes, because a cache that is silently truncated or half-written is the
one failure this whole arrangement could introduce that the extraction itself would not notice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST = "MANIFEST.json"
CONDITION = "no-text"
"""The only condition cached here. ``none`` in the extraction driver IS the no-text frame; the two
window conditions crop that same image, so one cache serves all three arms."""


def _md5(path: Path) -> str:
    state = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            state.update(block)
    return state.hexdigest()


def build(directory, paths, local_paths, source, store, index_of, every: int = 250) -> dict:
    """Write one ``.npy`` per frame and a manifest, returning the manifest.

    ``source`` is a ``FrameSource`` already set to the no-text condition; the masking is its own,
    not a reimplementation here, so the cached image is by construction the image the extraction
    would have produced.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for position, (stored, local) in enumerate(zip(paths, local_paths)):
        name = Path(stored).name
        destination = directory / ("%s.npy" % name)
        if not destination.exists():
            array = source.frame(str(local), store, index_of, key=str(stored))
            np.save(destination, np.asarray(array, dtype=np.uint8))
        entries[name] = {"file": destination.name, "md5": _md5(destination),
                         "bytes": destination.stat().st_size}
        if position % every == 0:
            print("  cached %d/%d" % (position, len(paths)), flush=True)
    manifest = {"condition": CONDITION, "n_frames": len(entries),
                "keyed_by": "basename of the stored frame path",
                "note": ("the no-text frame at native size, uint8. none embeds it whole; "
                         "head_window and outside_window crop it."),
                "entries": entries}
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


def load_manifest(directory) -> dict:
    path = Path(directory) / MANIFEST
    if not path.exists():
        raise FileNotFoundError("%s has no %s; the cache was never finished" % (directory,
                                                                               MANIFEST))
    return json.loads(path.read_text())


class CachedFrames:
    """Reader that refuses a cache which does not cover the rows it is asked for.

    Constructed with the stored paths of the run, so the covering check happens once at startup
    rather than as a surprise on whichever frame is missing. A run whose rows are not all present
    is a run that would otherwise have fallen back to masking some frames and reading others,
    which is two code paths producing one cache.
    """

    def __init__(self, directory, paths, verify: bool = False):
        self.directory = Path(directory)
        self.manifest = load_manifest(self.directory)
        entries = self.manifest["entries"]
        wanted = [Path(p).name for p in paths]
        missing = [name for name in wanted if name not in entries]
        if missing:
            raise KeyError(
                "the frame cache covers %d frames and is missing %d of the %d this run needs, "
                "first %s. It was built for a different row set."
                % (len(entries), len(missing), len(wanted), missing[:3]))
        self.entries = entries
        if verify:
            bad = [name for name in wanted
                   if _md5(self.directory / entries[name]["file"]) != entries[name]["md5"]]
            if bad:
                raise ValueError("%d cached frames do not match their md5, first %s"
                                 % (len(bad), bad[:3]))

    def __len__(self) -> int:
        return len(self.entries)

    def frame(self, stored_path) -> np.ndarray:
        """The masked frame for this stored path, as float32, matching ``FrameSource.frame``.

        Returned as float32 rather than uint8 because that is what the uncached path returns and
        what the conditions downstream expect; storing uint8 and converting on read is what keeps
        the cache at 5 GB instead of 20.
        """
        entry = self.entries[Path(stored_path).name]
        return np.load(self.directory / entry["file"]).astype(np.float32)

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class FrameCacheAnalysis(Analysis):
    """The no-text frames, masked once and read thereafter."""
    name = "frame_cache"
    design = "The no-text frames, masked once and read thereafter. Single cache serves all three arms."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="frame cache needs plane/patient/machine for sub-plane and scanner analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
    ) -> None:
        super().__init__(config)
        self.cohort = cohort

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "condition": "no-text",
            "note": "Frame cache - no-text frames cached as uint8, keyed by stored path basename",
        }
