# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""sideb_compare.py -- one 200-row side-B array against the stored cache, matched by ROW ID.

Why by row id and not by position: `none` is stored over the 2,677 mask-bearing rows and the two
windows over the 2,563 rows that carry both windows, so row 9_412 sits at a different offset in
each. Position-matching would silently compare different frames and, because both arrays are the
right shape and finite, would look like a clean disagreement rather than a bug in the test.

Reported per cell:
  verdict      BYTE_IDENTICAL | FLOAT_EQUAL | DIFFERS | ERROR
  max_abs      largest absolute difference over the 200 x dim block
  min_cos      worst per-row cosine
  n_rows_diff  rows that are not bit-identical
BYTE_IDENTICAL means the 200 x dim float32 blocks hash the same. FLOAT_EQUAL means every value is
equal as a float but the arrays are not byte-equal (-0.0 against 0.0 is the only way this
happens here) -- kept separate so that an exact claim is never rounded up from a near one.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROWFILE = {
    "none": "block_m_rows_mask_bearing.npy",
    "head_window": "block_m_rows_both_windows.npy",
    "outside_window": "block_m_rows_both_windows.npy",
}


def md5_bytes(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def one(space, cond, sideb_dir, cache_root, masks_dir, subset_rows):
    out = {"space": space, "condition": cond}
    b_path = os.path.join(sideb_dir, "E_%s__%s.npy" % (space, cond))
    s_path = os.path.join(cache_root, "fetal_planes_brain", cond, "E_%s.npy" % space)
    prov_path = s_path[:-4] + ".provenance.json"
    out["sideb"] = b_path
    out["stored"] = s_path
    if not os.path.exists(b_path):
        out["verdict"] = "ERROR"
        out["note"] = "no side-B array"
        return out
    if not os.path.exists(s_path):
        out["verdict"] = "ERROR"
        out["note"] = "no stored cache"
        return out

    rows_all = np.load(os.path.join(masks_dir, ROWFILE[cond]))
    missing = np.setdiff1d(subset_rows, rows_all)
    if missing.size:
        out["verdict"] = "ERROR"
        out["note"] = "%d subset row id(s) absent from %s" % (missing.size, ROWFILE[cond])
        return out
    order = np.argsort(rows_all)
    pos = order[np.searchsorted(rows_all, subset_rows, sorter=order)]
    if not np.array_equal(rows_all[pos], subset_rows):
        out["verdict"] = "ERROR"
        out["note"] = "row-id lookup did not round-trip"
        return out

    B = np.load(b_path)
    S = np.load(s_path)
    out["sideb_shape"] = list(B.shape)
    out["stored_shape"] = list(S.shape)
    out["stored_rows_file"] = ROWFILE[cond]
    if S.shape[0] != rows_all.shape[0]:
        out["verdict"] = "ERROR"
        out["note"] = "stored cache has %d rows, %s has %d" % (
            S.shape[0], ROWFILE[cond], rows_all.shape[0])
        return out
    if B.shape[0] != subset_rows.shape[0]:
        out["verdict"] = "ERROR"
        out["note"] = "side B has %d rows, expected %d" % (B.shape[0], subset_rows.shape[0])
        return out
    if B.shape[1] != S.shape[1]:
        out["verdict"] = "ERROR"
        out["note"] = "width %d against stored %d" % (B.shape[1], S.shape[1])
        return out
    if B.dtype != S.dtype:
        out["note"] = "dtype %s against stored %s" % (B.dtype, S.dtype)

    Ssub = S[pos]
    out["sideb_md5"] = md5_bytes(B)
    out["stored_sub_md5"] = md5_bytes(Ssub)
    try:
        prov = json.load(open(prov_path))
        out["stored_commit"] = str(prov.get("commit", "?"))[:12]
    except Exception:
        out["stored_commit"] = "?"

    if out["sideb_md5"] == out["stored_sub_md5"]:
        out["verdict"] = "BYTE_IDENTICAL"
        out["max_abs"] = 0.0
        out["min_cos"] = 1.0
        out["n_rows_diff"] = 0
        return out

    A = B.astype(np.float64)
    C = Ssub.astype(np.float64)
    d = np.abs(A - C)
    out["max_abs"] = float(d.max())
    rowdiff = (B != Ssub)
    out["n_rows_diff"] = int(rowdiff.any(axis=1).sum())
    na = np.linalg.norm(A, axis=1)
    nc = np.linalg.norm(C, axis=1)
    denom = na * nc
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(denom > 0, (A * C).sum(axis=1) / denom, 1.0)
    out["min_cos"] = float(np.nanmin(cos))
    scale = float(np.abs(C).max()) or 1.0
    out["max_abs_rel"] = out["max_abs"] / scale
    out["verdict"] = "FLOAT_EQUAL" if out["max_abs"] == 0.0 else "DIFFERS"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sideb-dir", required=True, help="directory of per-encoder sideb arrays")
    ap.add_argument("--cache-root", default="data")
    ap.add_argument("--subset", required=True, help="row-index .npy of the comparison subset")
    ap.add_argument("--spaces", default="")
    ap.add_argument("--conditions", default="none,head_window,outside_window")
    ap.add_argument("--json", default="sideb_report.json")
    a = ap.parse_args()

    subset = np.asarray(np.load(a.subset), dtype=np.int64)
    masks_dir = os.path.join(a.cache_root, "masks")
    spaces = [s for s in a.spaces.split(",") if s]
    if not spaces:
        spaces = sorted(
            f[2:-4] for f in os.listdir(a.sideb_dir)
            if f.startswith("E_") and f.endswith("__none.npy"))
        spaces = sorted({f.split("__")[0][2:] for f in os.listdir(a.sideb_dir)
                         if f.startswith("E_") and f.endswith(".npy")})
    conds = [c for c in a.conditions.split(",") if c]

    print("subset   %s  n=%d  md5=%s" % (
        a.subset, subset.size, hashlib.md5(open(a.subset, "rb").read()).hexdigest()))
    print("cache    %s" % a.cache_root)
    print("%-14s %-15s %-15s %-9s %12s %12s %7s" % (
        "encoder", "condition", "verdict", "stored@", "max_abs", "min_cos", "rows!="))
    cells = []
    tally = {}
    for sp in spaces:
        for cond in conds:
            r = one(sp, cond, a.sideb_dir, a.cache_root, masks_dir, subset)
            cells.append(r)
            tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
            print("%-14s %-15s %-15s %-9s %12s %12s %7s   %s" % (
                sp, cond, r["verdict"], r.get("stored_commit", "-"),
                ("%.3e" % r["max_abs"]) if "max_abs" in r else "-",
                ("%.9f" % r["min_cos"]) if "min_cos" in r else "-",
                r.get("n_rows_diff", "-"), r.get("note", "")))
    print()
    print("tally   " + "  ".join("%s=%d" % kv for kv in sorted(tally.items())))
    json.dump({"subset": a.subset, "n_subset": int(subset.size),
               "cache_root": a.cache_root, "cells": cells, "tally": tally},
              open(a.json, "w"), indent=2)
    print("json -> %s" % a.json)
    return 0 if not (set(tally) - {"BYTE_IDENTICAL", "FLOAT_EQUAL"}) else 1


if __name__ == "__main__":
    sys.exit(main())
