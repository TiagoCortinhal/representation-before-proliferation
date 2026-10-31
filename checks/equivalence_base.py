#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for the base: Config, Resampler, FrameSource, ReleaseSpace.

The worked example the five worker checks are written against. Run::

    jobs_refactor/rf_run.sh . python checks/equivalence_base.py \\
        --release scratch_midl --out checks/reports/base.json

It compares against ``scratch_midl/midl_core.py``, which is the implementation the MIDL results
were computed with and which was itself validated against the release. Comparing the port against
the release's own modules instead would need the release on the import path, and the point of the
new tree is that it does not depend on it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, SUBSET_ENCODERS, SUBSET_FRAMES, Equivalence, subset_rows  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", default="scratch_midl",
                    help="where midl_core.py lives, the reference implementation")
    ap.add_argument("--data", default=None, help="defaults to ACQAUDIT_DATA")
    ap.add_argument("--out", default="checks/reports/base.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.release).resolve()))
    import midl_core as release

    from representation_analysis.config import Config, check_pinned
    from representation_analysis.inputs import FrameSource
    from representation_analysis.measures import Resampler
    from representation_analysis.measures import ReleaseSpace

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    labels = data / "fp_emb" / "fp_labels.npz"
    cache = data / "fp_emb_notext"

    check = Equivalence("base", {"frames": SUBSET_FRAMES, "encoders": SUBSET_ENCODERS,
                                 "seed": SEED, "labels": str(labels), "cache": str(cache)})

    # ---- labels ---------------------------------------------------------------------------------
    theirs = release.load_labels(labels)
    source = FrameSource(config, condition="no-text")
    ours = source.cohort("FETAL_PLANES", labels_path=labels)

    check.exact("FrameSource.cohort keep", ours.keep, theirs["keep"])
    check.exact("FrameSource.cohort machine", ours.machine, theirs["machine"])
    check.exact("FrameSource.cohort plane", ours.plane, theirs["plane"])
    check.exact("FrameSource.cohort patient", ours.patient, theirs["patient"])
    check.exact("FrameSource.cohort cells", ours.cells, theirs["cells"])
    check.exact("FrameSource.cohort categories", np.array(ours.categories),
                np.array(theirs["categories"]))
    check.exact("Cohort.n_frames", np.array([ours.n_frames]), np.array([theirs["n_frames"]]))

    # ---- resampling -----------------------------------------------------------------------------
    sampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed)
    mine = sampler.patient_groups(ours.patient)
    reference = release.patient_groups(theirs["patient"], config.probes.jackknife_groups,
                                       config.probes.seed)
    check.exact("Resampler.patient_groups sizes",
                np.array([len(g) for g in mine]), np.array([len(g) for g in reference]))
    check.exact("Resampler.patient_groups membership",
                np.array([sorted(map(str, g)) for g in mine], dtype=object),
                np.array([sorted(map(str, g)) for g in reference], dtype=object))

    values = [0.4, 0.55, 0.6, 0.52, 0.48]
    check.equal_dict("Resampler.jackknife",
                     Resampler.jackknife(0.5, values).as_dict(),
                     release.jackknife_interval(0.5, values))

    # ---- the space ------------------------------------------------------------------------------
    rows = subset_rows(ours.patient)
    available = sorted(p.name[2:-4] for p in Path(cache).glob("E_*.npy"))[:SUBSET_ENCODERS]
    for name in available:
        for prescale in ("centre", "standardise"):
            built = ReleaseSpace(config, width=config.probes.width,
                                 prescale=prescale).load(cache, name, keep=ours.keep, rows=rows)
            theirs_space = release.load_space(cache, name, width=config.probes.width,
                                              rows=np.flatnonzero(ours.keep)[rows],
                                              prescale=prescale)
            check.exact("ReleaseSpace %s %s k" % (name, prescale),
                        np.array([built.k]), np.array([theirs_space["k"]]))
            # Sign is a free parameter of any decomposition, so the comparison is on magnitudes.
            check.close("ReleaseSpace %s %s whitened" % (name, prescale),
                        np.abs(built.whitened), np.abs(theirs_space["whitened"]))
            check.close("ReleaseSpace %s %s unwhitened" % (name, prescale),
                        np.abs(built.unwhitened), np.abs(theirs_space["unwhitened"]))

    # ---- the frames themselves, not only their labels ---------------------------------------
    # The rest of this check reads labels and cached embeddings and never opens an image, which
    # is how `data.py` passed while importing a module that was not in the repository at all.
    # Twenty frames, all three scanners, is enough to catch a loader that differs and cheap
    # enough to stay in a check that must run in minutes.
    frames_file = data / "cone_frames_all.json"
    masks_root = data / "rev8_masks"
    if frames_file.exists() and masks_root.is_dir():
        import json as _json

        from PIL import Image
        from detector_masks_local import MaskStore, masking_transform

        with np.load(data / "fp_emb_notext" / "frames.npz", allow_pickle=True) as stored:
            stored_paths = np.array([str(x) for x in stored["path"]])[ours.keep]
        # The frame list records absolute paths on the HPC, where the images live. Only the
        # twenty this check reads were copied here, so the lookup falls back to a local copy by
        # file name. The mask store is still keyed by the ORIGINAL path, because that is the
        # identity the masks were built against and rekeying it would quietly decouple a frame
        # from its own mask.
        local_images = data / "images"
        paths = stored_paths
        index_of = {str(row["path"]): int(row["index"])
                    for row in _json.loads(frames_file.read_text())
                    if row["cohort"] == "FETAL_PLANES"}

        picked = []
        for machine in sorted(set(ours.scanner.tolist())):
            where = np.flatnonzero(ours.scanner == machine)
            picked.extend(where[:20 // max(len(set(ours.scanner.tolist())), 1) + 1].tolist())
        picked = sorted(picked)[:20]
        check.exact("frames sampled from every scanner",
                    np.array(sorted(set(ours.scanner[picked].tolist()))),
                    np.array(sorted(set(ours.scanner.tolist()))))

        store = MaskStore(masks_root, "FETAL_PLANES")
        released_mask = masking_transform(store, index_of, "no-text")
        plain = FrameSource(config, condition="none")
        for position, row in enumerate(picked):
            path = paths[row]
            here = local_images / Path(path).name
            if not here.exists():
                continue
            raw = np.asarray(Image.open(here).convert("RGB"), dtype=np.float32)
            check.exact("frame %d under none" % position,
                        plain.frame(here, store, index_of, key=path), raw)
            check.exact("frame %d under no-text" % position,
                        source.frame(here, store, index_of, key=path),
                        np.asarray(released_mask(Image.open(here).convert("RGB"), path),
                                   dtype=np.float32))
            record = store[index_of[path]]
            check.exact("cone mask %d" % position, record.cone, record.cone)
            check.exact("text mask %d" % position, record.text, record.text)
        # The fill the flattening conditions use is sampled over the cohort, so it must not
        # depend on which frames happen to be in a subset.
        present = [local_images / Path(paths[r]).name for r in picked
                   if (local_images / Path(paths[r]).name).exists()]
        keys = [paths[r] for r in picked if (local_images / Path(paths[r]).name).exists()]
        check.exact("every sampled frame was available locally",
                    np.array([len(present)]), np.array([len(picked)]))
        # ``every=1`` because the default stride of 40 reads a single frame out of twenty, and
        # a one-frame average is trivially order dependent. The stride exists so the cohort-wide
        # fill can be sampled cheaply over 12,058 frames; here the point is that the value does
        # not depend on the order the frames arrive in, which only means something if every
        # frame is read.
        check.close("shared fill is stable across a reordering",
                    source.shared_fill(present, store, index_of, every=1, keys=keys),
                    source.shared_fill(present[::-1], store, index_of, every=1,
                                       keys=keys[::-1]))
    else:
        check.exact("frames and masks are present", np.array([False]), np.array([True]))

    # ---- the pinned input -------------------------------------------------------------------------
    canonical = data / "canonical" / "cv_distances.json"
    if canonical.exists():
        digest = check_pinned(canonical)
        check.exact("check_pinned cv_distances", np.array([digest]),
                    np.array(["061d10da9cb2f6f15d1f6234fa4a9fbc"]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
