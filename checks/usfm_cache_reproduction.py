#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""USFM's released weights load here, and the embeddings they produce are the shipped ones.

``_load_usfm`` tolerates one checkpoint tensor that the model has no ``state_dict`` slot for,
``rel_pos_bias.relative_position_index``. timm registered that buffer as persistent in older
versions and as non-persistent since, so a checkpoint saved under the paper's environment carries
a tensor the current skeleton does not ask for, and the loader's "any unused tensor raises" guard
refused the released weights outright on timm 1.0.30.

Tolerating a tensor is exactly the move that guard exists to prevent, so the tolerance is not
taken on the argument that an index "is probably derived". It is checked, here, from two
directions:

* **the buffer is a function of the grid.** The index is regenerated from the patch grid by
  integer arithmetic that mentions neither timm nor the checkpoint, and compared against the
  checkpoint's copy. Control grids one patch either side are regenerated too and must NOT match,
  so the comparison can fail;
* **the embeddings are unchanged.** The frames available on this host are embedded through the
  ordinary loader and compared against ``fp_emb/E_USFM.npy`` at the same cache coordinates. This
  is the claim that matters: if tolerating the buffer dropped real state, the embeddings move.

The shipped cache is ``float16``, so the second comparison is stated on the grid the cache lives
on. Every entry must be either bit-identical to the stored value or one representable ``float16``
step from it; two steps is a disagreement, not a rounding artefact. The cosine distance is
reported alongside because it is the quantity the analyses are sensitive to.

This check reads a cache and a frame directory, so it is host-dependent. A host with neither
records that as uncovered rather than passing: a reproduction check that compared nothing must
not report PASS.

Ported from the `wip/usfm-derived-2026-10-27` branch in the repro_block_m worktree, alongside
USFM_DERIVED. It is the check that answers the question that version of the loader raised and
this one inherits: does changing how the checkpoint's derived tensors are handled change a
single embedding? Tolerating a key by name and recomputing it both end with the same tensors in
the model IF the checkpoint agrees with the geometry, so the answer should be that nothing
moves, and "should" is not a measurement.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa: E402

CACHE_FILE = "E_USFM.npy"
RAW_CACHE = "fp_emb"
"""The unmasked arm. Chosen over the text-filled registry cache because reproducing it needs the
frames and the transform alone, with no mask store and no OCR detector in the path."""

FRAME_LISTING = "fp_emb_notext/frames.npz"
"""The cohort's frame order, which is the coordinate system of every cache beside it."""

GRID = (14, 14)
"""224 / 16. The patch grid ``beit_base_patch16_224`` has, and the only grid whose index table
should match this checkpoint."""

CONTROL_GRIDS = ((13, 13), (15, 15), (16, 16))
"""Grids the index must NOT reproduce, so the derivation check is falsifiable."""

DERIVED_KEY = "rel_pos_bias.relative_position_index"


def grid_index(height: int, width: int):
    """BEiT's relative position index for an ``height x width`` grid plus a cls token.

    Written out rather than imported from timm: the claim under test is that this tensor is a
    function of the grid, and calling the library that produced the model to confirm what the
    model holds would assume the thing being checked.
    """
    import torch

    coords = torch.stack(
        torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    ).flatten(1)
    relative = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
    relative[:, :, 0] += height - 1
    relative[:, :, 1] += width - 1
    relative[:, :, 0] *= 2 * width - 1
    distances = (2 * height - 1) * (2 * width - 1)
    index = torch.nn.functional.pad(relative.sum(-1), [1, 0, 1, 0])
    index[0, 0:] = distances      # cls attending to each token
    index[0:, 0] = distances + 1  # each token attending to cls
    index[0, 0] = distances + 2   # cls attending to itself
    return index.contiguous()


def checkpoint_tensors():
    """The USFM checkpoint under the loader's own renaming, so keys match the model's."""
    import torch

    from representation_analysis.encoders import loading

    path = os.environ["USFM_WEIGHTS"]
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {
        loading._rename(key, loading.USFM_RENAME): value
        for key, value in loading._tensors_in(raw).items()
    }


def local_rows(data: Path, images: Path):
    """``(names, rows, unmatched)``: local frames, their cache coordinates, and any misses.

    Matched by basename, which is unique across the listing and is asserted to be so. The cache
    is in the listing's order, so a row index here indexes the cache.

    ``unmatched`` is returned rather than filtered away. A local frame the listing does not name
    means the image copy and the cache are not the same cohort, which is the failure that would
    otherwise show up as this check quietly comparing fewer rows.
    """
    with np.load(data / FRAME_LISTING, allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])
    if len({Path(p).name for p in paths}) != len(paths):
        raise ValueError("frame basenames are not unique, so they cannot address cache rows")
    row_of = {Path(path).name: index for index, path in enumerate(paths)}
    local = sorted(p.name for p in images.glob("*.png"))
    names = [name for name in local if name in row_of]
    unmatched = [name for name in local if name not in row_of]
    return names, np.array([row_of[name] for name in names], dtype=int), unmatched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.environ.get("ACQAUDIT_DATA", "data"),
                    help="the archive root holding fp_emb/ and the frame listing")
    ap.add_argument("--images", default=None,
                    help="directory of cohort frames; defaults to <data>/images")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="checks/reports/usfm_cache_reproduction.json")
    args = ap.parse_args()

    import timm
    import torch
    from PIL import Image

    from representation_analysis.encoders import loading, registry

    data = Path(args.data)
    images = Path(args.images) if args.images else data / "images"
    cache_path = data / RAW_CACHE / CACHE_FILE

    check = Equivalence(
        "usfm_cache_reproduction",
        {"timm": timm.__version__, "torch": torch.__version__,
         "grid": list(GRID), "device": args.device, "cache": str(cache_path),
         "derived_key": DERIVED_KEY, "tolerated": list(loading.USFM_TOLERATED),
         "derived": list(loading.USFM_DERIVED)},
    )

    # ---- the buffer is a function of the grid ---------------------------------------------------
    tensors = checkpoint_tensors()
    theirs = tensors[DERIVED_KEY]
    mine = grid_index(*GRID)
    check.exact("the checkpoint's relative position index is the %dx%d grid's" % GRID,
                mine.to(theirs.dtype).numpy(), theirs.numpy())
    for control in CONTROL_GRIDS:
        other = grid_index(*control)
        same = (other.shape == theirs.shape
                and bool(torch.equal(other.to(theirs.dtype), theirs)))
        check.exact("a %dx%d grid does not reproduce it" % control,
                    np.array([same]), np.array([False]))
    # Derived, therefore carrying nothing a gradient ever reached.
    check.exact("the index is integral, so it is not a weight",
                np.array([theirs.dtype.is_floating_point]), np.array([False]))
    model = timm.create_model(loading.USFM_SKELETON, pretrained=False, num_classes=0,
                              **loading.USFM_OPTIONS)
    check.exact("the index is not a parameter of the model",
                np.array([DERIVED_KEY in dict(model.named_parameters())]), np.array([False]))
    check.exact("the model derives the same index for itself",
                dict(model.named_buffers())[DERIVED_KEY].to(theirs.dtype).numpy(), theirs.numpy())

    # ---- the embeddings are the shipped ones ----------------------------------------------------
    if images.is_dir():
        names, rows, unmatched = local_rows(data, images)
    else:
        names, rows, unmatched = [], np.array([], dtype=int), []
    if not len(names) or not cache_path.exists():
        # Recorded as a failure, not skipped: this file exists to compare embeddings, and a run
        # that compared none has not confirmed anything.
        check.exact("frames and the shipped cache are both present",
                    np.array(["%d frames, cache %s"
                              % (len(names), "present" if cache_path.exists() else "absent")]),
                    np.array(["frames and cache present"]))
        check.subset.update({"n_frames": len(names), "reproduced": False})
        check.exit(args.out)
        return

    check.exact("every local frame is named by the cohort listing",
                np.array(unmatched, dtype=object), np.array([], dtype=object))

    loaded = loading.load(registry.get("USFM"), args.device)
    got = np.asarray(loaded.embed([Image.open(images / n).convert("RGB") for n in names]),
                     dtype=np.float64)
    stored = np.asarray(np.load(cache_path, mmap_mode="r")[rows], dtype=np.float16)
    want = stored.astype(np.float64)

    check.exact("the counterpart's width is the registry's",
                np.array([got.shape[1]]), np.array([registry.get("USFM").dim]))

    # Distance in float16 steps: the integer gap between the two values' bit patterns, which is
    # the only scale-free way to ask "is this a rounding difference" on a float16 cache.
    steps = np.abs(got.astype(np.float16).view(np.int16).astype(np.int64)
                   - stored.view(np.int16).astype(np.int64))
    check.exact("every cached entry is within one float16 step",
                np.array([int(steps.max())]), np.array([1]))

    unit = lambda a: a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    cosine = 1.0 - np.einsum("ij,ij->i", unit(got), unit(want))
    check.close("cosine distance to the shipped rows is zero",
                np.array([float(cosine.max())]), np.array([0.0]), tolerance=1e-5)

    check.subset.update({
        "n_frames": len(names),
        "cache_rows": sorted(int(r) for r in rows),
        "width": int(got.shape[1]),
        "max_float16_steps": int(steps.max()),
        "bit_identical_fraction": float((steps == 0).mean()),
        "n_entries": int(steps.size),
        "max_absolute_difference": float(np.abs(got - want).max()),
        "max_cosine_distance": float(cosine.max()),
        "median_cosine_distance": float(np.median(cosine)),
        "reproduced": True,
    })
    check.exit(args.out)


if __name__ == "__main__":
    main()
