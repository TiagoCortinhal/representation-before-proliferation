#!/usr/bin/env python3
"""Per-ring usable sample points and distinct tokens, for the three r5b_onframe_rings frames.

Read only, from the pass-1 caches in ``out/task2_r3/results/within_frame``. Nothing is extracted
and nothing is written into the result tree.

``run_within_frame_pass1.py`` saves ``usable`` per frame and per point, and ``tokens_distinct``
per FRAME, but not ``flat_cell`` -- the token index each point read. The per-ring distinct count is
recovered from ``<stem>.points.npy`` instead: that file holds ``tokens[flat_cell]``, so two sample
points that read the same grid cell carry byte-identical feature rows and ``np.unique`` over rows
counts distinct tokens exactly. The recovery is GATED: unique rows over all of a frame's usable
points must equal the saved ``tokens_distinct`` for that frame. A mismatch would mean two genuinely
different tokens share a feature row, and the per-ring numbers would be an undercount.

Ring assignment comes from ``samples16.npz``'s ``bin`` and is model-independent; usability is
model-dependent, because ``outside`` is the dense map's own visible extent.
"""
import json
import os
import socket
import sys

import numpy as np

H = os.path.expanduser("~")
R3 = H + "/jobs_refactor/out/task2_r3"
CACHE = R3 + "/results/within_frame"
FRAMES = {"Aloka": 1158, "Voluson E6": 1252, "Voluson S10": 1354}
NAMES = {1158: "Patient00168_Plane3_1_of_3", 1252: "Patient00216_Plane3_1_of_5",
         1354: "Patient00305_Plane3_1_of_5"}

edges = np.arange(0.0, 2.5 + 1e-9, 0.25)
LABELS = ["[%.2f, %.2f)" % (edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
LABELS = LABELS + ["beyond_2.50", "outside_cone"]


def label_of(bin_value: int) -> str:
    if bin_value == -1:
        return "outside_cone"
    if bin_value == -2:
        return "beyond_2.50"
    return LABELS[bin_value]


samples = np.load(R3 + "/results/samples16.npz", allow_pickle=True)
point_row, point_bin = samples["row"], samples["bin"]

stems = sorted(f[:-len(".meta.npz")] for f in os.listdir(CACHE) if f.endswith(".meta.npz"))
print("host %s | %d encoders | %d sample points total" % (socket.gethostname(), len(stems),
                                                          point_row.size), flush=True)

out = {"frames": {}, "gate": {"checked": 0, "mismatches": []}, "encoders": stems,
       "host": socket.gethostname()}

for scanner, row in FRAMES.items():
    where = np.flatnonzero(point_row == row)
    bins_here = point_bin[where]
    present = [lab for lab in LABELS if lab in {label_of(int(b)) for b in bins_here}]
    per_point_label = np.array([label_of(int(b)) for b in bins_here])
    block = {"row": int(row), "name": NAMES[row], "n_points": int(where.size),
             "rings_present": present,
             "points_per_ring": {lab: int((per_point_label == lab).sum()) for lab in present},
             "per_encoder": {}}

    for stem in stems:
        meta = np.load("%s/%s.meta.npz" % (CACHE, stem))
        frame_rows = meta["row"]
        position = int(np.flatnonzero(frame_rows == row)[0])
        usable = np.asarray(meta["usable"][position], dtype=bool)
        saved_distinct = int(meta["tokens_distinct"][position])

        points = np.load("%s/%s.points.npy" % (CACHE, stem), mmap_mode="r")
        features = np.asarray(points[position])

        # gate: whole-frame recovery must equal the saved record
        if usable.any():
            recovered = int(np.unique(features[usable], axis=0).shape[0])
        else:
            recovered = 0
        out["gate"]["checked"] += 1
        if recovered != saved_distinct:
            out["gate"]["mismatches"].append(
                {"model": stem, "row": int(row), "recovered": recovered,
                 "saved_tokens_distinct": saved_distinct})

        cells = {}
        for lab in present:
            mask = (per_point_label == lab)
            use = mask & usable
            if use.any():
                distinct = int(np.unique(features[use], axis=0).shape[0])
            else:
                distinct = 0
            cells[lab] = {"usable_points": int(use.sum()),
                          "points": int(mask.sum()),
                          "distinct_tokens": distinct}
        block["per_encoder"][stem] = {
            "frame_usable_points": int(usable.sum()),
            "frame_tokens_distinct": saved_distinct,
            "width": int(meta["width"]),
            "rings": cells}
    out["frames"][scanner] = block
    print("  %s row %d done" % (scanner, row), flush=True)

g = out["gate"]
print("\nGATE: %d model-frame recoveries checked, %d mismatches" % (g["checked"], len(g["mismatches"])))
for m in g["mismatches"][:10]:
    print("   MISMATCH", m)

for scanner, block in out["frames"].items():
    print("\n==== %s  row %d  %s  (%d points) ====" % (scanner, block["row"], block["name"],
                                                       block["n_points"]))
    present = block["rings_present"]
    print("%-26s %5s  %s" % ("", "frame", "  ".join("%13s" % lab for lab in present)))
    print("%-26s %5s  %s" % ("encoder", "u/dis",
                             "  ".join("%13s" % ("n=%d" % block["points_per_ring"][lab])
                                       for lab in present)))
    for stem in out["encoders"]:
        e = block["per_encoder"][stem]
        cells = "  ".join("%13s" % ("%d/%d" % (e["rings"][lab]["usable_points"],
                                               e["rings"][lab]["distinct_tokens"]))
                          for lab in present)
        print("%-26s %5s  %s" % (stem, "%d/%d" % (e["frame_usable_points"],
                                                  e["frame_tokens_distinct"]), cells))

dest = sys.argv[1]
with open(dest, "w") as handle:
    json.dump(out, handle, indent=1)
print("\nwrote %s" % dest)
