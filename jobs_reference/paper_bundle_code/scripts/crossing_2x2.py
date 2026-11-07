#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The majority crossing under BOTH conventions and BOTH cohorts: four cells, two factors.

My previous trace concluded "the cause is the frame set" and that was premature. It compared two
BASIS CONSTRUCTIONS across two cohorts under NATIVE pooling only, found the constructions
equivalent, and attributed the whole 38-vs-42 gap to cohort. But the 45 that the pooling ruling was
argued from is the MEAN-POOLED value on 4,878 -- a cell that trace never contained. With only
three of four cells, cohort and pooling cannot be separated.

So: {native, mean-pooled} x {12,058, 4,878}, one table, each factor's effect readable along its own
axis.

The basis construction is held fixed at the project's `ReleaseSpace.build` throughout, which the
trace established is equivalent to the sklearn path on identical rows -- same crossing, same 2400
columns, agreement to the fourth decimal. So any difference here is pooling or cohort and nothing
else.

**If pooling turns out not to move the width, that is said plainly.** The convention ruling still
stands on the mutual k-NN and CKNNA discrepancies, but the width example comes out of it and the
convention-dependence result is one instance smaller than claimed.

The four-cell table is itself the argument for "no subspace of definite dimension": a criterion
landing in four different places under two preprocessing choices is a stronger statement than a
sentence asserting instability.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
R = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif')
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.space import ReleaseSpace
from dense_mask_probe import pool_feature_grid

config = Config()
config.apply_threads()
builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)


def view_for(name, rows, convention):
    if convention == "native":
        block = np.load(D / 'fp_emb_notext' / ("E_%s.npy" % name))[keep][rows].astype(np.float64)
    else:
        dense = np.load(R / 'dense_full' / ("%s_final.npy" % name), mmap_mode="r")
        chunk = np.asarray(dense[rows], dtype=np.float32)
        del dense
        block = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
        del chunk
    view = builder.build(name, block).unwhitened
    del block
    return view


def crossing_for(rows, convention):
    bases = []
    for name in PANEL:
        view = view_for(name, rows, convention)
        centred = view - view.mean(0, keepdims=True)
        left, singular, _ = np.linalg.svd(centred, full_matrices=False)
        bases.append(np.ascontiguousarray(left[:, singular > singular[0] * 1e-8]))
        del view, centred, left
        gc.collect()
    stacked = np.concatenate(bases, axis=1)
    columns = sum(b.shape[1] for b in bases)
    del bases
    eigen = np.clip(np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0.0, None)
    del stacked
    gc.collect()
    sharedness = eigen / float(len(PANEL))
    index = int(np.argmax(sharedness < 0.5)) if (sharedness < 0.5).any() else len(sharedness)
    return index, sharedness, columns


everything = np.arange(int(keep.sum()))
cohorts = {"12058": everything, "4878": everything[:4878]}
record = {"design": __doc__, "cells": {}}

print("%-10s %-12s %9s %9s %s" % ("cohort", "pooling", "crossing", "columns", "sharedness around"))
for cohort_tag, rows in cohorts.items():
    for convention in ("native", "mean"):
        index, sharedness, columns = crossing_for(rows, convention)
        around = [float(sharedness[i]) for i in range(max(0, index - 2),
                                                      min(len(sharedness), index + 2))]
        record["cells"]["%s|%s" % (cohort_tag, convention)] = {
            "crossing": index, "n_frames": int(len(rows)), "total_columns": int(columns),
            "sharedness_around": around,
            "direction_1_sharedness": float(sharedness[0])}
        print("%-10s %-12s %9d %9d %s"
              % (cohort_tag, convention, index, columns, np.round(around, 4)), flush=True)
        gc.collect()

cells = record["cells"]
pooling_effect_12058 = cells["12058|mean"]["crossing"] - cells["12058|native"]["crossing"]
pooling_effect_4878 = cells["4878|mean"]["crossing"] - cells["4878|native"]["crossing"]
cohort_effect_native = cells["4878|native"]["crossing"] - cells["12058|native"]["crossing"]
cohort_effect_mean = cells["4878|mean"]["crossing"] - cells["12058|mean"]["crossing"]
record["effects"] = {
    "pooling_at_12058": int(pooling_effect_12058),
    "pooling_at_4878": int(pooling_effect_4878),
    "cohort_under_native": int(cohort_effect_native),
    "cohort_under_mean": int(cohort_effect_mean),
    "pooling_moves_the_width": bool(pooling_effect_12058 or pooling_effect_4878),
    "cohort_moves_the_width": bool(cohort_effect_native or cohort_effect_mean)}
print("\n  pooling effect: %+d at 12,058, %+d at 4,878"
      % (pooling_effect_12058, pooling_effect_4878))
print("  cohort effect:  %+d under native, %+d under mean-pooled"
      % (cohort_effect_native, cohort_effect_mean))

record["canonical_crossing"] = cells["12058|native"]["crossing"]
record["verdict"] = (
    "canonical crossing (12,058, native) = %d. Pooling moves it by %+d at 12,058 and %+d at "
    "4,878; cohort moves it by %+d under native and %+d under mean-pooled. %s"
    % (record["canonical_crossing"], pooling_effect_12058, pooling_effect_4878,
       cohort_effect_native, cohort_effect_mean,
       "BOTH factors move the width, so the convention-dependence result keeps the width example "
       "and gains a cohort example beside it."
       if record["effects"]["pooling_moves_the_width"]
       and record["effects"]["cohort_moves_the_width"] else
       "POOLING DOES NOT MOVE THE WIDTH. The convention ruling still stands on the mutual k-NN "
       "and CKNNA discrepancies, but the width example comes OUT of it and the "
       "convention-dependence result is one instance smaller than claimed."
       if not record["effects"]["pooling_moves_the_width"] else
       "Cohort does not move the width; pooling alone does."))
print("\n  VERDICT: %s" % record["verdict"])

record["provenance"] = config.provenance()
(S / 'crossing_2x2.json').write_text(json.dumps(record, indent=1, default=str))
print("\nwrote crossing_2x2.json")
print("CROSSING_2X2_DONE")
