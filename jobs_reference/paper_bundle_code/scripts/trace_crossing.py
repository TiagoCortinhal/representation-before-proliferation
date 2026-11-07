#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Why does width_sweep say 42 and gcca_spectrum say 38, on the same cache and convention?

Neither script is edited. Both basis constructions are REIMPLEMENTED here exactly as each one
writes them, run against each other on the same inputs, and then forced to share one step at a
time until the difference is localised.

The four candidate causes, in the order they are tested:

1. **The frame set.** `gcca_spectrum` loads `E_*.npy[keep]` -- all 12,058 analysis rows.
   `width_sweep` loads `E_*.npy[keep][rows]` with `rows` defaulting to the first 4,878. If that is
   the cause, neither number is wrong; they answer the question on different cohorts.
2. **The reduction.** `gcca_spectrum` uses sklearn `StandardScaler` then `PCA(whiten=False)`;
   `width_sweep` uses the project's `ReleaseSpace.build`, which centres, divides by the population
   standard deviation, takes an SVD and cuts the rank at `s > s[0] * 1e-8`. Those agree in
   intention and can differ in degenerate directions.
3. **The basis rank cut.** `gcca_spectrum` keeps EVERY column of the left factor;
   `width_sweep` keeps only columns whose singular value clears `s[0] * 1e-8`. A view with
   near-degenerate directions contributes a different number of columns under the two.
4. **The crossing rule.** Both use `argmax(sharedness < 0.5)` on `eigvalsh(stacked.T @ stacked) /
   16`, so the comparison operator and the absence of interpolation should be identical -- but it
   is checked rather than assumed.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.space import ReleaseSpace

config = Config()
config.apply_threads()
builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)


def fingerprint(rows):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
                          .tobytes()).hexdigest()[:16]


def basis_gcca(block):
    """gcca_spectrum's construction: StandardScaler -> PCA(whiten=False) -> full left factor."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaled = StandardScaler().fit_transform(block)
    reduced = PCA(min(VIEW_WIDTH, scaled.shape[0], scaled.shape[1]),
                  whiten=False, random_state=0).fit_transform(scaled)
    left, _, _ = np.linalg.svd(reduced - reduced.mean(0, keepdims=True), full_matrices=False)
    return np.ascontiguousarray(left)


def basis_sweep(block, name):
    """width_sweep's construction: ReleaseSpace.build -> SVD -> rank cut at s[0] * 1e-8."""
    view = builder.build(name, block).unwhitened
    centred = view - view.mean(0, keepdims=True)
    left, singular, _ = np.linalg.svd(centred, full_matrices=False)
    return np.ascontiguousarray(left[:, singular > singular[0] * 1e-8])


def crossing_from(bases):
    stacked = np.concatenate(bases, axis=1)
    eigen = np.clip(np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0.0, None)
    sharedness = eigen / float(len(bases))
    index = int(np.argmax(sharedness < 0.5)) if (sharedness < 0.5).any() else len(sharedness)
    return index, sharedness, [b.shape[1] for b in bases]


record = {"design": __doc__, "arms": {}}
row_sets = {"12058_all": np.arange(int(keep.sum())),
            "4878_first": np.arange(int(keep.sum()))[:4878]}

print("STEP 1 -- frame sets")
for tag, rows in row_sets.items():
    print("  %-12s n=%5d  fingerprint %s" % (tag, len(rows), fingerprint(rows)))
record["step1_frame_sets"] = {t: {"n": int(len(r)), "fingerprint": fingerprint(r)}
                              for t, r in row_sets.items()}

print("\nSTEPS 2-4 -- both constructions on BOTH frame sets")
print("%-12s %-10s %9s %14s %s"
      % ("frame set", "basis", "crossing", "total columns", "sharedness at crossing"))
for tag, rows in row_sets.items():
    blocks = {}
    for name in PANEL:
        blocks[name] = np.load(D / 'fp_emb_notext' / ("E_%s.npy" % name))[keep][rows] \
            .astype(np.float64)
    for label, builder_fn in (("gcca", lambda b, n: basis_gcca(b)),
                              ("sweep", basis_sweep)):
        bases = [builder_fn(blocks[name], name) for name in PANEL]
        index, sharedness, widths = crossing_from(bases)
        record["arms"]["%s|%s" % (tag, label)] = {
            "crossing": index, "basis_columns": widths,
            "total_columns": int(sum(widths)),
            "sharedness_around": [float(sharedness[i])
                                  for i in range(max(0, index - 2), min(len(sharedness),
                                                                        index + 2))]}
        print("%-12s %-10s %9d %14d %s"
              % (tag, label, index, sum(widths),
                 np.round(record["arms"]["%s|%s" % (tag, label)]["sharedness_around"], 4)))
        del bases
        gc.collect()
    del blocks
    gc.collect()

# ---- which step causes it? ----
same_rows_diff_basis = (record["arms"]["12058_all|gcca"]["crossing"]
                        != record["arms"]["12058_all|sweep"]["crossing"])
same_basis_diff_rows = (record["arms"]["12058_all|gcca"]["crossing"]
                        != record["arms"]["4878_first|gcca"]["crossing"])
record["step_causing_difference"] = (
    "FRAME SET" if same_basis_diff_rows and not same_rows_diff_basis else
    "BASIS CONSTRUCTION" if same_rows_diff_basis and not same_basis_diff_rows else
    "BOTH" if same_rows_diff_basis and same_basis_diff_rows else
    "NEITHER -- the two reimplementations agree, so the difference is elsewhere")
print("\n  same rows, different basis -> differs: %s" % same_rows_diff_basis)
print("  same basis, different rows -> differs: %s" % same_basis_diff_rows)
print("  CAUSE: %s" % record["step_causing_difference"])
record["canonical"] = {
    "note": "F2 and every panel-only analysis use 12,058 native. The crossing to quote is the "
            "12,058 value under whichever basis construction is adopted.",
    "12058_gcca": record["arms"]["12058_all|gcca"]["crossing"],
    "12058_sweep": record["arms"]["12058_all|sweep"]["crossing"]}
print("\n  at 12,058 native: gcca construction gives %d, sweep construction gives %d"
      % (record["canonical"]["12058_gcca"], record["canonical"]["12058_sweep"]))

record["provenance"] = config.provenance()
(S / 'trace_crossing.json').write_text(json.dumps(record, indent=1, default=str))
print("\nwrote trace_crossing.json")
print("TRACE_CROSSING_DONE")
