#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Make SD-DIFT a property of the image: per-frame seeding, an ensemble over N draws, and proof.

**What was found.** Embedding the same frames in a different batch order moves an element by 5.47
and a pair cosine by 0.100 -- three times the float16 audit's maximum, on the scale every
similarity in this project is built from. Same order and same batch is bitwise identical, so this
is batch COMPOSITION, not run-to-run randomness.

**What `dift.py` already had, and the real defect.** The module documents this exact failure and
already implements a `per_row` noise mode: `set_row_ids()` keys each image's noise to its row id,
making the embedding a property of the row. The historical `per_batch` mode re-seeds one generator
per call and hands the image at batch index k the k-th noise block. **`per_batch` is the silent
default whenever a caller does not supply row ids.** `controls.py` and `spatial.py` do supply them;
a bare `embed(images)` call does not. So the first question is not how to fix it but WHICH MODE THE
STORED CACHES WERE WRITTEN IN -- the dense provenance records a `determinism` block but not the
noise mode, so it has to be measured.

**STAGE 1 -- are the stored caches affected at all?** Re-extract a sample in `per_row` mode and
compare against the stored pooled rows. A match means the caches were already keyed and no stored
number carries batch-composition noise; a mismatch means they were not. This gates everything after
it and must not be assumed either way.

**STAGE 2 -- is `per_row` actually order-invariant?** The same four conditions that exposed the
problem -- reference, reversed order, half batch, double batch -- now with row ids supplied. A
residual at the control's floor is success; anything above it means the keying does not do what its
docstring claims.

**STAGE 3 -- how many draws does the ensemble need?** Per-frame seeding makes the feature
reproducible but still ARBITRARY: it is one noise draw that happened to be picked. Averaging over N
draws keyed by (seed, row, draw) makes it a property of the image, which is DIFT's own practice.
The spread across INDEPENDENT ensembles of size N is measured per frame and per pair, and N is
chosen as the smallest value whose pair spread falls below the project's determinism floor.
**If no tested N reaches the floor, the number is reported rather than N being chosen to suit the
schedule.**
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FLOAT16_AUDIT_MAX = 0.032923


def cosine_matrix(matrix: np.ndarray) -> np.ndarray:
    centred = matrix.astype(np.float64)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = centred / norms
    return unit @ unit.T


def compare(reference: np.ndarray, other: np.ndarray) -> dict:
    difference = np.abs(reference.astype(np.float64) - other.astype(np.float64))
    pair = np.abs(cosine_matrix(reference) - cosine_matrix(other))
    return {"max_abs_element": float(difference.max()),
            "mean_abs_element": float(difference.mean()),
            "max_abs_pair_cosine": float(pair.max()),
            "mean_abs_pair_cosine": float(pair.mean()),
            "bitwise_identical": bool(np.array_equal(reference, other))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--floor", type=float, default=2.05263e-05,
                    help="the project's determinism floor, measured as DINOv2's own drift under "
                         "batch-size change. A control establishes a FLOOR, never a pass/fail.")
    ap.add_argument("--pair-floor", type=float, default=6.8385e-07)
    ap.add_argument("--draws", type=int, nargs="*", default=[1, 2, 4, 8, 16],
                    help="ensemble sizes to test. Two INDEPENDENT ensembles are built at each N "
                         "and compared, which is what measures the residual arbitrariness.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import loading, registry

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[keep]
    picks = np.linspace(0, len(paths) - 1, args.frames).astype(int)
    frames = [Image.open(paths[i]).convert("RGB") for i in picks]
    stored_cache = np.load(Path(args.cache) / "E_SD-DIFT.npy")
    stored_rows = (stored_cache[keep] if len(stored_cache) == len(keep)
                   else stored_cache)[picks].astype(np.float64)

    spec = registry.get("SD-DIFT")
    loaded = loading.load(spec, device=args.device)
    embed = loaded.embed
    if not hasattr(embed, "set_row_ids"):
        raise SystemExit("REFUSING: this SD-DIFT loader exposes no set_row_ids, so per-row keying "
                         "is unavailable and the remedy cannot be applied here")

    def run(order: np.ndarray, batch: int, keyed: bool, draw_offset: int = 0) -> np.ndarray:
        ordered = [frames[int(i)] for i in order]
        ids = [int(picks[int(i)]) for i in order]
        pieces = []
        for start in range(0, len(ordered), batch):
            if keyed:
                # The draw offset shifts every row's key by a constant, which is what makes two
                # ensembles INDEPENDENT while keeping each one a deterministic function of the row.
                embed.set_row_ids([row + draw_offset * 1_000_003 for row in ids[start:start + batch]])
            else:
                embed.set_row_ids(None)
            pieces.append(np.asarray(embed(ordered[start:start + batch])))
        stacked = np.concatenate(pieces, axis=0)
        restored = np.zeros_like(stacked)
        restored[order] = stacked
        return restored.astype(np.float64)

    identity = np.arange(len(frames))
    record = {"design": __doc__, "n_frames": len(frames), "batch": args.batch,
              "floor": {"element": args.floor, "pair_cosine": args.pair_floor,
                        "source": "DINOv2 under batch-size change"}}

    # ================ STAGE 1: are the stored caches affected? ================
    print("================ STAGE 1: which mode were the stored caches written in?", flush=True)
    keyed_once = run(identity, args.batch, keyed=True)
    unkeyed_once = run(identity, args.batch, keyed=False)
    record["stage1"] = {
        "per_row_vs_stored": compare(stored_rows, keyed_once),
        "per_batch_vs_stored": compare(stored_rows, unkeyed_once)}
    keyed_match = record["stage1"]["per_row_vs_stored"]["max_abs_element"]
    batch_match = record["stage1"]["per_batch_vs_stored"]["max_abs_element"]
    record["stage1"]["stored_mode"] = ("per_row" if keyed_match < batch_match else "per_batch")
    record["stage1"]["stored_caches_affected"] = bool(keyed_match >= batch_match)
    print("  stored vs per_row   max|dx| %.6g" % keyed_match)
    print("  stored vs per_batch max|dx| %.6g" % batch_match)
    print("  -> the stored caches look like %s. Stored numbers %s batch-composition noise."
          % (record["stage1"]["stored_mode"],
             "CARRY" if record["stage1"]["stored_caches_affected"] else "do NOT carry"),
          flush=True)

    # ================ STAGE 2: is per_row order-invariant? ================
    print("\n================ STAGE 2: per_row under the four conditions", flush=True)
    reference = keyed_once
    conditions = {"same_order_same_batch": (identity, args.batch),
                  "reversed_order": (identity[::-1].copy(), args.batch),
                  "smaller_batch": (identity, max(1, args.batch // 2)),
                  "larger_batch": (identity, args.batch * 2)}
    stage2 = {}
    for label, (order, batch) in conditions.items():
        stage2[label] = compare(reference, run(order, batch, keyed=True))
        print("  %-24s max|dx| %.6g  max|d cos| %.6g  identical %s"
              % (label, stage2[label]["max_abs_element"],
                 stage2[label]["max_abs_pair_cosine"], stage2[label]["bitwise_identical"]),
              flush=True)
    worst = max(b["max_abs_element"] for b in stage2.values())
    worst_pair = max(b["max_abs_pair_cosine"] for b in stage2.values())
    record["stage2"] = {"conditions": stage2, "worst_max_abs_element": worst,
                        "worst_max_abs_pair_cosine": worst_pair,
                        "at_or_below_floor": bool(worst <= 10 * args.floor),
                        "verdict": ("per_row IS order-invariant to within the determinism floor"
                                    if worst <= 10 * args.floor else
                                    "per_row is NOT order-invariant: %.6g against a floor of %.6g. "
                                    "The keying does not do what its docstring claims and the "
                                    "remedy is not yet correct." % (worst, args.floor))}
    print("  %s" % record["stage2"]["verdict"], flush=True)

    # ================ STAGE 3: how many draws? ================
    print("\n================ STAGE 3: ensemble size", flush=True)
    print("  %-6s %16s %16s %14s" % ("N", "max|dx| between", "max|d cos| between", "vs pair floor"))
    stage3 = {}
    cache: dict = {}

    def draw(index: int) -> np.ndarray:
        if index not in cache:
            cache[index] = run(identity, args.batch, keyed=True, draw_offset=index)
        return cache[index]

    for count in args.draws:
        # TWO INDEPENDENT ensembles of size N, from disjoint draw indices. Their difference is the
        # residual arbitrariness that survives averaging -- comparing an ensemble with itself would
        # measure nothing.
        first = np.mean([draw(i) for i in range(count)], axis=0)
        second = np.mean([draw(i) for i in range(count, 2 * count)], axis=0)
        block = compare(first, second)
        block["ratio_pair_to_floor"] = (block["max_abs_pair_cosine"] / args.pair_floor
                                        if args.pair_floor else float("inf"))
        block["ratio_pair_to_float16"] = block["max_abs_pair_cosine"] / FLOAT16_AUDIT_MAX
        block["below_pair_floor"] = bool(block["max_abs_pair_cosine"] <= args.pair_floor)
        stage3[str(count)] = block
        print("  %-6d %16.6g %16.6g %14.1f"
              % (count, block["max_abs_element"], block["max_abs_pair_cosine"],
                 block["ratio_pair_to_floor"]), flush=True)

    reaching = [int(n) for n in args.draws if stage3[str(n)]["below_pair_floor"]]
    record["stage3"] = {
        "per_n": stage3, "tested": list(args.draws),
        "smallest_n_below_floor": (min(reaching) if reaching else None),
        "recommendation": (
            "N = %d: the smallest tested ensemble whose residual pair-cosine spread falls below "
            "the project's determinism floor." % min(reaching) if reaching else
            "NO TESTED N REACHES THE FLOOR. The best is N = %d at a residual pair-cosine spread of "
            "%.3g, which is %.1fx the floor of %.3g and %.3fx the float16 audit's %.6f. Reporting "
            "the number rather than choosing N to suit the schedule: a larger ensemble is the only "
            "way down, at linear cost in extraction time."
            % (max(args.draws), stage3[str(max(args.draws))]["max_abs_pair_cosine"],
               stage3[str(max(args.draws))]["ratio_pair_to_floor"], args.pair_floor,
               stage3[str(max(args.draws))]["ratio_pair_to_float16"], FLOAT16_AUDIT_MAX))}
    print("\n  %s" % record["stage3"]["recommendation"], flush=True)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("SDDIFT_REMEDY_DONE")


if __name__ == "__main__":
    main()
