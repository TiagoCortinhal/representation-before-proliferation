#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Task 1 floored table: trained, its untrained twin, pixels, and trained minus twin.

Both probe settings, never mixed. MAIN is PCA 150 whitened fitted inside each fold (Tiago's
28 October ruling); ABLATION is the full embedding width, the setting the published ISBI scanner
numbers used. A floor is only ever differenced against a result at the SAME setting, which is why
the file names carry the setting and this script refuses to pair across them.

ROW-SET CAVEAT, printed with the table rather than left in a commit message: the untrained arms
were all extracted on the 2,563-row shared set, including `none`, whereas the TRAINED `none` arm
is stored over the 2,677-row mask-bearing set. So the `none` difference is NOT row-matched -- the
twin was never extracted on the other 114 rows -- while the two window arms are exactly matched.

Stamp: the ``--json`` output carries ``checks/stamp.py``'s ``stamp(require_clean=True)``; the
printed table does not and deliberately still runs on a dirty tree. See ``_write``.

Usage:
  task1_floored_table.py [--dir DIR] [--target scanner|subplane] [--setting main|ablation|both]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
from stamp import stamp  # noqa: E402

ARMS = ["none", "head_window", "outside_window"]
ENC = ["ResNet50", "Sup-ViT-B", "ConvNeXt-B", "MAE-B", "DINOv2", "DINOv2-B", "CLIP-LAION-B",
       "BiomedCLIP", "RAD-DINO", "SAM", "MedSAM", "UltraSAM", "SD-DIFT", "FetalCLIP", "USFM",
       "MOFO"]
SEEDS = {"ResNet50": 0, "Sup-ViT-B": 1, "ConvNeXt-B": 0, "MAE-B": 0, "DINOv2": 0, "DINOv2-B": 0,
         "CLIP-LAION-B": 0, "BiomedCLIP": 0, "RAD-DINO": 0, "SAM": 0, "MedSAM": 1, "UltraSAM": 2,
         "SD-DIFT": 0, "FetalCLIP": 0, "USFM": 0, "MOFO": 0}
# (trained pattern, pixels file, untrained pattern) per setting. The `none` arm has its own
# entries because the trained `none` cache is stored over 2,677 rows while every untrained arm was
# extracted over the 2,563 shared rows. Tiago's ruling of 28 October: the matched 2,563-row rerun
# is what the floored table uses, so trained, twin and pixels are matched in ALL THREE arms. The
# 2,677-row results are kept and are reachable with --none-rows 2677, labelled, never silently
# mixed into a difference.
LAYOUT = {
    "main": ("pca150_%s.json", "pca150_pixels.json", "untrained_pca150_%s.json"),
    "ablation": ("probes_%s.json", "probes_pixels.json", "untrained_fullwidth_%s.json"),
}
NONE_2563 = {
    "main": ("pca150_none_2563.json", "pca150_pixels_none_2563.json"),
    "ablation": ("probes_none_2563.json", "probes_pixels_none_2563.json"),
}
# Scanner head_window first: it is the paper's result. Then the other two scanner arms, and the
# sub-plane rows are a sanity check rather than a claim.
ARM_ORDER = ["head_window", "none", "outside_window"]


def arm_cells(directory, pattern, arm):
    p = os.path.join(directory, pattern % arm)
    if not os.path.exists(p):
        return None
    return json.load(open(p))["cells"].get(arm, {})


def point(cell, target):
    got = (cell or {}).get(target)
    return None if not got else got["balanced_accuracy"]["point"]


def interval(cell, target):
    got = (cell or {}).get(target)
    if not got:
        return None
    se = got["balanced_accuracy"]["standard_error"]
    return None if se is None else 1.96 * se


def corrected(cell, target):
    got = (cell or {}).get(target)
    return None if not got else got["chance_corrected"]["point"]


def _write(differences: dict, path: str) -> None:
    """Write the differences, taking the stamp at the moment they are written.

    ``require_clean=True`` because this JSON is handed over: a trained-minus-twin difference
    sitting beside a commit whose tracked files were modified names code that did not produce it.

    Only this path is stamped, and only this path can refuse. The table printed to stdout above is
    left runnable on a dirty tree on purpose -- ``checks/stamp.py`` makes the point that a check
    refusing to run on a dirty tree cannot be used to investigate one, and this table is the first
    thing you would read while investigating. So the diagnostic always runs and the artefact is
    the thing that must be clean.

    ``stamp`` is assigned last, so the existing ``{setting: {target: {arm: ...}}}`` key order is
    unchanged and a stamped file diffs against an unstamped one without the ordering showing up as
    a difference. It sits at the top level beside the setting keys, which is the same placement
    ``run_task1_probes.py`` uses.
    """
    differences["stamp"] = stamp(require_clean=True)
    with open(path, "w") as fh:
        json.dump(differences, fh, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="directory aggregating the Task 1 probe outputs this run needs; no single canonical location exists yet (see VERIFICATION.md)")
    ap.add_argument("--target", default="both", choices=["scanner", "subplane", "both"])
    ap.add_argument("--setting", default="both", choices=["main", "ablation", "both"])
    ap.add_argument("--none-rows", default="2563", choices=["2563", "2677"],
                   help="which trained `none` run to use. 2563 is the matched rerun and the "
                        "default; 2677 is the original mask-bearing set, kept and labelled, "
                        "whose difference against the twin is NOT row-matched")
    ap.add_argument("--json", default=None, help="also write the differences as JSON")
    a = ap.parse_args()

    targets = ["scanner", "subplane"] if a.target == "both" else [a.target]
    settings = ["main", "ablation"] if a.setting == "both" else [a.setting]
    missing, out, noise = [], {}, []
    rownote = {
        "none": ("row-matched, 2,563 both sides (trained `none` rerun on the shared rows)"
                 if a.none_rows == "2563"
                 else "NOT row-matched: trained 2,677 rows, twin 2,563 (2,563 of 2,677)"),
        "head_window": "row-matched, 2,563 both sides",
        "outside_window": "row-matched, 2,563 both sides",
    }

    for setting in settings:
        trained_pat, pixels_file, untrained_pat = LAYOUT[setting]
        tr = {arm: arm_cells(a.dir, trained_pat, arm) for arm in ARMS}
        un = {arm: arm_cells(a.dir, untrained_pat, arm) for arm in ARMS}
        px = os.path.join(a.dir, pixels_file)
        pixels = json.load(open(px))["cells"] if os.path.exists(px) else {}
        if a.none_rows == "2563":
            none_file, none_pix = NONE_2563[setting]
            got = arm_cells(a.dir, none_file.replace("none", "%s"), "none")
            if got is None:
                missing.append("%s trained none on the 2,563 shared rows (%s)"
                               % (setting, none_file))
            tr["none"] = got
            ppx = os.path.join(a.dir, none_pix)
            if os.path.exists(ppx):
                cells_px = json.load(open(ppx))["cells"].get("none", {})
                if "pixels" in cells_px:
                    pixels.setdefault("none", {})["pixels"] = cells_px["pixels"]
            else:
                missing.append("%s pixels none on the 2,563 shared rows (%s)" % (setting,
                                                                                none_pix))
        for arm in ARMS:
            if tr[arm] is None:
                missing.append("%s trained %s" % (setting, arm))
            if un[arm] is None:
                missing.append("%s untrained %s" % (setting, arm))

        for target in targets:
            print("=" * 112)
            print("%s | %s | balanced accuracy, chance 1/3, interval = 1.96 x 20-group patient "
                  "jackknife SE" % (setting.upper(), target.upper()))
            print("  %s" % ("PCA 150 whitened fitted in-fold" if setting == "main"
                            else "full embedding width, no PCA"))
            print()
            for arm in ARM_ORDER:
                if tr[arm] is None or un[arm] is None:
                    print("-- %-15s UNAVAILABLE (%s)"
                          % (arm, "no trained file" if tr[arm] is None else "no untrained file"))
                    print()
                    continue
                pix = None
                if arm in pixels and "pixels" in pixels[arm]:
                    pix = point(pixels[arm]["pixels"], target)
                head = "-- %-15s %s" % (arm, rownote[arm])
                if target == "scanner" and arm == "head_window":
                    head += "   <= THE PAPER'S RESULT"
                if target == "subplane" and arm == "head_window":
                    head += ("   sanity check only: pixels match most encoders on this arm, so "
                             "it is near-tautological")
                print(head)
                print("   %-14s %-22s %-10s %-10s %-10s" % (
                    "encoder", "trained", "twin", "trained-twin", "pixels"))
                deltas = []
                for e in ENC:
                    t = point(tr[arm].get(e), target)
                    ci = interval(tr[arm].get(e), target)
                    cc = corrected(tr[arm].get(e), target)
                    twin_name = "%s-random_s%d" % (e, SEEDS[e])
                    u = point(un[arm].get(twin_name), target)
                    if t is None:
                        print("   %-14s %-22s" % (e, "trained MISSING"))
                        continue
                    if u is None:
                        print("   %-14s %.4f +- %.4f  cc %+.3f   %-10s %-10s"
                              % (e, t, ci or 0.0, cc, "MISSING", "" if pix is None
                                 else "%.4f" % pix))
                        continue
                    d = t - u
                    deltas.append(d)
                    flag = ""
                    if e == "SD-DIFT":
                        noise.append(arm)
                        flag = "  <= includes batch noise, see note"
                    print("   %-14s %.4f +- %.4f  cc %+.3f   %.4f     %+.4f     %s%s"
                          % (e, t, ci or 0.0, cc, u, d,
                             "" if pix is None else "%.4f" % pix, flag))
                if deltas:
                    mean = sum(deltas) / len(deltas)
                    print("   %-14s mean trained-twin over %d encoders  %+.4f   "
                          "(min %+.4f, max %+.4f)"
                          % ("", len(deltas), mean, min(deltas), max(deltas)))
                    out.setdefault(setting, {}).setdefault(target, {})[arm] = {
                        "mean_trained_minus_twin": mean,
                        "min": min(deltas), "max": max(deltas), "n": len(deltas),
                        "row_matched": arm != "none"}
                print()

    if noise:
        print("=" * 112)
        print("NOTE ON SD-DIFT, every arm marked above")
        print("  The SD-DIFT trained-minus-twin difference INCLUDES BATCH NOISE and is not")
        print("  comparable with the other fifteen until both sides use per-row seeding.")
        print("  dift.py drew one noise stream per CALL, re-seeded with the same constant, so the")
        print("  image at batch index k always got the k-th (4, 64, 64) block: an SD-DIFT row was")
        print("  a function of the image AND its index within its extraction batch. Measured at")
        print("  24 rows in two batch orders: 19 of 24 rows differ, max abs 8.816, worst cosine")
        print("  0.831, which is 29.7% of the embedding scale. The 5 rows that kept their index")
        print("  are byte-identical, which is what proves batch position is the whole mechanism.")
        print("  The stored TRAINED cache is per_batch and is deliberately not regenerated: it is")
        print("  the artefact of record. The twin is being re-extracted with per-row seeding, so")
        print("  this row is provisional until both sides read noise_keying.mode == per_row from")
        print("  their provenance. Treat the other fifteen rows as floored and this one as not.")
        print()
    if missing:
        print("MISSING INPUTS, so the table above is partial:")
        for m in sorted(set(missing)):
            print("  " + m)
    if a.json:
        _write(out, a.json)
        print("json -> %s" % a.json)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
