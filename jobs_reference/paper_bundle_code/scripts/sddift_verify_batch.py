#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the N = 16 ensemble actually remove the BATCH-COMPOSITION dependence? Never verified.

**The 0.0302 figure answers a different question.** It came from comparing two INDEPENDENT ensembles
of size 16 -- disjoint draw indices on the same frames. That measures the arbitrariness of WHICH
sixteen draws you happen to average: the residual sampling noise of the ensemble. It says nothing
about the defect being fixed, which is that re-extracting THE SAME frames under a different batch
composition returned different features. Those are orthogonal axes and the second was never tested
at N = 16.

**PREDICTION, recorded before the run.** It should come out far BELOW 0.0302, not near it. Under
per-row keying each draw's noise is a function of (row, draw), so changing the batch composition
leaves every draw's noise identical and perturbs only the floating-point reduction order inside the
UNet. Stage 2 of the remedy measured exactly that at N = 1: reversed order was BITWISE identical,
half batch 4.93e-05 and double batch 1.61e-04 max pair cosine. Averaging sixteen such draws cannot
make it worse, so the expected scale here is 1e-4, not 1e-2. If it instead lands near 0.0302 that
would mean the ensemble is NOT reproducing its own draws across batch layouts, which would be a new
defect rather than the known residual.

**The failure threshold is the number being fixed.** The old `per_batch` mode drifted 0.0932 max pair
cosine against the stored cache, and ~0.0955 is that scale. Anything approaching it means per-row
keying is not in force along this axis and the thirteen-hour run is pointless.

Reported per condition: max and 95th percentile of the absolute change in the PAIR-COSINE matrix
against the per-row control, because a pair cosine is what every downstream similarity is built from
and an element-wise drift that cancels in the inner product does not matter.

The reversed-order condition feeds frames in reverse but keys each on its OWN row id and un-reverses
before comparing -- otherwise the test would measure the permutation rather than the keying.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

DRAW_STRIDE = 1_000_003
OLD_MODE_SCALE = 0.0955
INDEPENDENT_ENSEMBLE_SPREAD = 0.03023


def pair_cosines(rows: np.ndarray) -> np.ndarray:
    values = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    unit = values / np.clip(norms, 1e-30, None)
    matrix = unit @ unit.T
    return matrix[np.triu_indices(len(values), 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import loading, registry
    from representation_analysis.experiments.detector_masks import masking_transform

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames_store:
        every = np.array([str(p) for p in frames_store["path"]])
    paths = every[keep][:args.frames]
    ids = list(range(len(paths)))
    print("%d frames, N = %d draws, control batch %d" % (len(paths), args.draws, args.batch),
          flush=True)

    store = source.masks(Path(args.masks))
    index_of = source.frame_index(args.listing)
    masked = masking_transform(store, index_of, "no-text")
    images = [masked(Image.open(path).convert("RGB"), path) for path in paths]

    spec = registry.get("SD-DIFT")
    loaded = loading.load(spec, args.device)
    extractor = loaded.embed
    if not hasattr(extractor, "set_row_ids"):
        raise SystemExit("REFUSING: no set_row_ids, so per-row keying is unavailable")

    def ensemble(order: list, batch: int) -> np.ndarray:
        """N-draw ensemble of POOLED rows, returned in canonical row order."""
        total = None
        for draw in range(args.draws):
            collected = {}
            for start in range(0, len(order), batch):
                chunk = order[start:start + batch]
                extractor.set_row_ids([row + draw * DRAW_STRIDE for row in chunk])
                with torch.no_grad():
                    maps = extractor.dense([images[row] for row in chunk])
                if isinstance(maps, torch.Tensor):
                    maps = maps.float().cpu().numpy()
                maps = np.asarray(maps, dtype=np.float64)
                # Pooled row is the spatial mean, which is how dift.py defines the embedding.
                pooled = maps.reshape(len(chunk), -1, maps.shape[-1]).mean(axis=1) \
                    if maps.ndim == 4 else maps
                for offset, row in enumerate(chunk):
                    collected[row] = pooled[offset]
                del maps, pooled
            extractor.set_row_ids(None)
            # Canonical order restored here, so a permuted condition is never compared against a
            # permuted reference -- that would measure the permutation, not the keying.
            drawn = np.stack([collected[row] for row in ids])
            total = drawn if total is None else total + drawn
            del collected, drawn
            gc.collect()
        return total / float(args.draws)

    conditions = {
        "control_per_row": (ids, args.batch),
        "reversed_order": (list(reversed(ids)), args.batch),
        "half_batch": (ids, max(1, args.batch // 2)),
        "double_batch": (ids, args.batch * 2),
    }

    record = {"design": __doc__, "n_frames": len(paths), "n_draws": args.draws,
              "control_batch": args.batch, "old_mode_scale": OLD_MODE_SCALE,
              "independent_ensemble_spread": INDEPENDENT_ENSEMBLE_SPREAD,
              "prediction": "far below 0.0302, on the order of 1e-4: per-row keying leaves every "
                            "draw's noise identical across batch layouts, so only the UNet's "
                            "floating-point reduction order changes",
              "conditions": {}}

    reference, reference_pairs = None, None
    print("\n%-18s %6s %14s %14s %14s %14s"
          % ("condition", "batch", "max |d cos|", "p95 |d cos|", "max |d elem|", "bitwise"))
    for name, (order, batch) in conditions.items():
        rows = ensemble(order, batch)
        pairs = pair_cosines(rows)
        if reference is None:
            reference, reference_pairs = rows, pairs
            record["conditions"][name] = {"batch": batch, "is_reference": True,
                                          "n_pairs": int(pairs.size)}
            print("%-18s %6d %14s %14s %14s %14s"
                  % (name, batch, "reference", "reference", "reference", "-"))
            continue
        delta_pairs = np.abs(pairs - reference_pairs)
        delta_elements = np.abs(rows - reference)
        block = {"batch": batch,
                 "max_abs_pair_cosine": float(delta_pairs.max()),
                 "p95_abs_pair_cosine": float(np.percentile(delta_pairs, 95)),
                 "mean_abs_pair_cosine": float(delta_pairs.mean()),
                 "max_abs_element": float(delta_elements.max()),
                 "bitwise_identical": bool(np.array_equal(rows, reference)),
                 "ratio_to_old_mode": float(delta_pairs.max() / OLD_MODE_SCALE),
                 "ratio_to_independent_ensemble_spread":
                     float(delta_pairs.max() / INDEPENDENT_ENSEMBLE_SPREAD)}
        record["conditions"][name] = block
        print("%-18s %6d %14.3e %14.3e %14.3e %14s"
              % (name, batch, block["max_abs_pair_cosine"], block["p95_abs_pair_cosine"],
                 block["max_abs_element"], block["bitwise_identical"]), flush=True)
        del rows, pairs, delta_pairs, delta_elements
        gc.collect()

    worst_name, worst = None, -1.0
    for name, block in record["conditions"].items():
        if block.get("is_reference"):
            continue
        if block["max_abs_pair_cosine"] > worst:
            worst_name, worst = name, block["max_abs_pair_cosine"]
    record["worst_condition"] = worst_name
    record["worst_max_abs_pair_cosine"] = worst
    record["passes"] = bool(worst < INDEPENDENT_ENSEMBLE_SPREAD)
    record["approaches_old_mode"] = bool(worst > 0.5 * OLD_MODE_SCALE)

    record["verdict"] = (
        "worst batch-composition drift at N = %d is %.3e max pair cosine (%s), which is %.4fx the "
        "old per_batch scale of %.4f and %.4fx the independent-ensemble spread of %.5f. %s"
        % (args.draws, worst, worst_name, worst / OLD_MODE_SCALE, OLD_MODE_SCALE,
           worst / INDEPENDENT_ENSEMBLE_SPREAD, INDEPENDENT_ENSEMBLE_SPREAD,
           "The fix WORKS along the axis being fixed: changing batch composition no longer moves "
           "the features at the scale that motivated this. The remaining 0.0302 is a different "
           "and irreducible quantity -- which sixteen draws were averaged -- and must be reported "
           "as such rather than as a reproducibility failure."
           if record["passes"] and not record["approaches_old_mode"] else
           "FAILURE: the drift approaches the old per_batch scale, so per-row keying is not in "
           "force along this axis and the main extraction is pointless. STOP IT."))
    print("\n  VERDICT: %s" % record["verdict"])
    print("  PASSES: %s" % record["passes"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("SDDIFT_VERIFY_DONE" if record["passes"] else "SDDIFT_VERIFY_FAILED")
    raise SystemExit(0 if record["passes"] else 1)


if __name__ == "__main__":
    main()
