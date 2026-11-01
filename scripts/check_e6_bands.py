#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Two vertical dark bands appear on the Voluson E6 sampling panel. Are they in the input? CPU.

Seen on the R2 review panel for `Patient00216_Plane3_1_of_5`: sharp vertical dark bands left and
right of the head, running the full height, on the sampling half and not on the overlay half.
Both halves are drawn from the SAME array, so a band present in one and not the other cannot be
in the frame — which makes "it is a drawing artefact" the leading hypothesis and not the only
one, since the two halves are drawn by different code paths.

Four candidates, and this separates them by looking at each stage rather than by arguing:

1. **the raw frame** — the bands are in the image as acquired;
2. **the no-text frame** — `masking_transform` filled something, so they are what the ENCODERS
   see and the finding matters for every result, not just the figure;
3. **the masks** — the cone or text mask has band-shaped regions, which would also mean the
   fill produced them;
4. **the drawing** — neither of the above, so it is `stamp` or the panel assembly, and the
   figure is wrong while the science is not.

The distinction that matters is 2 against 4. If the bands are in the no-text frame they are in
every cache built from it; if they are in the drawing they are in one PNG.

Column profiles rather than eyeballing: a band is a run of columns whose mean brightness drops
sharply against its neighbours, so the profile and its derivative locate it exactly and say how
wide it is. The no-text frame is also written out ALONE, at full size, so the question can be
settled by looking as well as by measuring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames.detector_masks import masking_transform


def profile(frame: np.ndarray) -> np.ndarray:
    """Mean brightness per column, over the whole height."""
    grey = np.asarray(frame, dtype=np.float64)
    if grey.ndim == 3:
        grey = grey.mean(axis=2)
    return grey.mean(axis=0)


def bands_in(values: np.ndarray, drop: float = 0.25, min_width: int = 3) -> list:
    """Runs of columns sitting far below the local median, as (start, stop, depth)."""
    median = float(np.median(values))
    if median <= 0:
        return []
    low = values < median * (1.0 - drop)
    out, start = [], None
    for index, flag in enumerate(low):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_width:
                out.append({"start": int(start), "stop": int(index),
                            "width": int(index - start),
                            "depth_below_median": float(1.0 - values[start:index].mean()
                                                        / median)})
            start = None
    if start is not None and len(low) - start >= min_width:
        out.append({"start": int(start), "stop": int(len(low)), "width": int(len(low) - start),
                    "depth_below_median": float(1.0 - values[start:].mean() / median)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", default="Patient00216_Plane3_1_of_5",
                    help="the frame the bands were seen on")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--scan-scanner", default="Voluson E6",
                    help="count how many of this scanner's frames show the same signature")
    ap.add_argument("--commit", default="")
    ap.add_argument("--images", required=True, help="directory for the diagnostic PNGs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])
    names = np.array([Path(p).stem for p in every])

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")

    where = np.flatnonzero(names == args.frame)
    if not where.size:
        raise SystemExit("%s is not in the cohort" % args.frame)
    row = int(where[0])
    path = str(every[row])

    images = Path(args.images)
    images.mkdir(parents=True, exist_ok=True)

    raw = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    notext = np.asarray(masked(Image.open(path).convert("RGB"), path), dtype=np.uint8)
    Image.fromarray(raw).save(images / ("%s_raw.png" % args.frame))
    Image.fromarray(notext).save(images / ("%s_notext.png" % args.frame))
    Image.fromarray(np.abs(notext.astype(np.int16)
                           - raw.astype(np.int16)).astype(np.uint8)).save(
        images / ("%s_difference.png" % args.frame))

    key = index_of.get(str(path))
    frame_masks = store[key] if key is not None else None
    cone = np.asarray(frame_masks.cone) if frame_masks is not None else None
    text = np.asarray(frame_masks.text) if frame_masks is not None else None
    if cone is not None:
        Image.fromarray((cone.astype(np.uint8) * 255)).save(
            images / ("%s_cone.png" % args.frame))
        Image.fromarray((text.astype(np.uint8) * 255)).save(
            images / ("%s_text.png" % args.frame))

    raw_profile, notext_profile = profile(raw), profile(notext)
    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "frame": args.frame, "row": row, "path": path,
        "size": [int(raw.shape[1]), int(raw.shape[0])],
        "raw": {"bands": bands_in(raw_profile),
                "profile_min": float(raw_profile.min()),
                "profile_median": float(np.median(raw_profile))},
        "no_text": {"bands": bands_in(notext_profile),
                    "profile_min": float(notext_profile.min()),
                    "profile_median": float(np.median(notext_profile))},
        "identical_to_raw": bool(np.array_equal(raw, notext)),
        "n_pixels_changed_by_masking": int((np.abs(notext.astype(np.int16)
                                                   - raw.astype(np.int16)).sum(axis=2) > 0).sum()),
        "masks": ({"text_share": float(text.mean()), "cone_share": float(cone.mean()),
                   # A band in the MASKS would show as a column run where the cone is absent or
                   # the text is present; both are per-column shares, not brightness.
                   "cone_bands": bands_in(cone.mean(axis=0) * 255.0),
                   "text_column_max_share": float(text.mean(axis=0).max())}
                  if cone is not None else "masks not found for this frame"),
        "images": sorted(str(p) for p in images.glob("%s_*.png" % args.frame)),
    }

    # The verdict, stated rather than left to a reader of two lists.
    in_raw = bool(report["raw"]["bands"])
    in_notext = bool(report["no_text"]["bands"])
    if in_notext and not in_raw:
        verdict = ("INTRODUCED BY MASKING: the bands are in the no-text frame and not in the raw "
                   "frame, so the encoders see them and every cache built from this condition "
                   "carries them")
    elif in_notext and in_raw:
        verdict = ("IN THE ACQUIRED IMAGE: present in the raw frame already, so they are a "
                   "property of the data and the encoders see them")
    elif not in_notext:
        verdict = ("NOT IN THE INPUT: no band-shaped column run in either the raw or the no-text "
                   "frame, so the bands are in the DRAWING. The figure is wrong and no cache is")
    report["verdict"] = verdict
    print(verdict, flush=True)
    print("raw bands:    %s" % report["raw"]["bands"], flush=True)
    print("no-text bands:%s" % report["no_text"]["bands"], flush=True)

    # How common is the signature across this scanner's frames?
    rows = np.load(args.rows)
    wanted = [int(r) for r in rows if scanner_all[r] == args.scan_scanner]
    affected, scanned = [], 0
    for candidate in wanted:
        scanned += 1
        got = masked(Image.open(str(every[candidate])).convert("RGB"), str(every[candidate]))
        found = bands_in(profile(np.asarray(got, dtype=np.uint8)))
        if found:
            affected.append({"frame": str(names[candidate]), "bands": found})
    report["scan"] = {"scanner": args.scan_scanner, "n_frames_scanned": scanned,
                      "n_with_bands": len(affected),
                      "share": (len(affected) / scanned) if scanned else None,
                      "examples": affected[:10]}
    print("%s: %d of %d frames show the signature (%.1f%%)"
          % (args.scan_scanner, len(affected), scanned,
             100.0 * len(affected) / max(scanned, 1)), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
