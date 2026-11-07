#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Why 0.124138 and 0.2069 differ, and whether claim 1's magnitude framing survives either.

Removing the most similar pairs cannot raise a mean by 67%, so the two were never the same
quantity on different subsets. The suspicion was POOLING, and the file evidence supports it:
`normalisation_audit` and `rsa_native` build from the `E_*.npy` caches -- each model's OWN pooling,
CLS for the ViT families -- while the calibration built from the mean over the dense grid. Both
conventions are computed here on identical rows, identical k and identical neighbour code, with and
without the lineage pairs, so the explanation is measured rather than inferred from docstrings.

**The second question is the one that matters for the paper.** The published anchors -- a
cross-model mean of 0.091 and a same-recipe band of 0.245 to 0.603 -- do not record their own
pooling convention, and it is unlikely to be recoverable. So rather than blocking on their methods,
the claim is tested for ROBUSTNESS: if our value sits above 0.091 and below 0.245 under BOTH
conventions, then "above published cross-model medical values, below same-recipe" is true whichever
convention theirs is, and claim 1's magnitude framing is safe without resolving their methods at
all. If it holds under only one, the framing is convention-dependent and must be rewritten.

**This run persists its results.** The previous version printed and saved nothing, and was launched
under an `srun` whose client then died -- so 1h38m of compute produced no retrievable output. That
is the "persist before formatting" lesson from the mask-probe crash, repeated in a different shape:
there, formatting destroyed results already computed; here, results were computed and never
written. Both are the same rule.
"""

import gc
import itertools
import json
import pathlib

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.encoders import registry
from representation_analysis.space import ReleaseSpace
from dense_mask_probe import pool_feature_grid

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
R = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif')
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
LINEAGE = {("SAM", "MedSAM"), ("SAM", "UltraSAM"), ("MedSAM", "UltraSAM"),
           ("DINOv2", "DINOv2-B")}
K_FIXED = 49
NEIGHBOUR_FRACTION = 49 / 12058.0   # 0.406%, the published convention
PUBLISHED_CROSS = 0.091
PUBLISHED_RECIPE = (0.245, 0.603)

config = Config()
config.apply_threads()
builder = ReleaseSpace(config, width=150, prescale="standardise")
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)


def knn_mean(views, n, pairs, k):
    """Mean mutual k-NN over `pairs`, at neighbourhood size `k`."""
    masks = {}
    for name in PANEL:
        centred = views[name] - views[name].mean(0, keepdims=True)
        gram = centred @ centred.T
        np.fill_diagonal(gram, -np.inf)
        nearest = np.argpartition(-gram, kth=k, axis=1)[:, :k]
        del gram
        mask = np.zeros((n, n), dtype=bool)
        mask[np.repeat(np.arange(n), k), nearest.ravel()] = True
        masks[name] = mask
        gc.collect()
    values = [float(np.count_nonzero(masks[a] & masks[b])) / (n * k) for a, b in pairs]
    del masks
    gc.collect()
    return float(np.mean(values)), len(values)


architecture = {n: str(getattr(registry.get(n), "architecture", n)) for n in PANEL}
cross = [(a, b) for a, b in itertools.combinations(PANEL, 2)
         if architecture.get(a) != architecture.get(b)]
all_pairs = list(itertools.combinations(PANEL, 2))
no_lineage = [(a, b) for a, b in all_pairs
              if (a, b) not in LINEAGE and (b, a) not in LINEAGE]
print("pairs: all %d, cross-architecture %d, lineage-excluded %d"
      % (len(all_pairs), len(cross), len(no_lineage)), flush=True)

record = {"design": __doc__, "k_fixed": K_FIXED, "neighbour_fraction": NEIGHBOUR_FRACTION,
          "published_cross_model": PUBLISHED_CROSS,
          "published_same_recipe_band": list(PUBLISHED_RECIPE),
          "published_convention": "UNRECORDED in the source, so every comparison below is "
                                  "approximate whichever of ours is quoted. Reporting both is the "
                                  "honest response rather than picking one.",
          "by_frameset": {}}

for n_rows, tag in ((4878, "4878_holdout"), (int(keep.sum()), "12058_analysis")):
    rows = np.arange(int(keep.sum()))[:n_rows]
    print("\n================ frame set: %s (n=%d)" % (tag, len(rows)), flush=True)
    for convention in ("native", "mean"):
        views = {}
        for name in PANEL:
            if convention == "native":
                block = np.load(D / 'fp_emb_notext' / ("E_%s.npy" % name))[keep][rows]
                views[name] = builder.build(name, block.astype(np.float64)).unwhitened
                del block
            else:
                block = np.load(R / 'dense_full' / ("%s_final.npy" % name), mmap_mode="r")
                chunk = np.asarray(block[rows], dtype=np.float32)
                del block
                pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
                del chunk
                views[name] = builder.build(name, pooled).unwhitened
                del pooled
            gc.collect()
        # THIRD AXIS: k. A FIXED k=49 is 0.406% of 12,058 but 1.005% of 4,878, so the chance
        # floor k/(n-1) differs by 2.5x between cohorts and the cohort axis silently carries a
        # neighbourhood-fraction change. Both are run: fixed k for continuity with the existing
        # numbers, and FRACTION-MATCHED k so the two cohorts sit at the same floor. Only the
        # fraction-matched cells are comparable with the published values, whose convention is
        # k = 0.4% of n.
        for k_label, k in (("fixed_k49", K_FIXED),
                           ("fraction_matched",
                            max(1, int(round(NEIGHBOUR_FRACTION * len(rows)))))):
            chance = k / float(len(rows) - 1)
            for pairs, label in ((cross, "cross-arch"), (all_pairs, "all"),
                                 (no_lineage, "lineage-excl")):
                value, count = knn_mean(views, len(rows), pairs, k)
                record["by_frameset"].setdefault(tag, {}).setdefault(
                    convention, {}).setdefault(k_label, {})[label] = {
                    "mutual_knn": value, "n_pairs": count, "k": int(k),
                    "chance": float(chance),
                    "enrichment_over_chance": float(value / chance) if chance else None,
                    "above_published_cross": bool(value > PUBLISHED_CROSS),
                    "below_same_recipe_band": bool(value < PUBLISHED_RECIPE[0]),
                    "comparable_with_published": bool(k_label == "fraction_matched")}
                print("  %-6s %-16s %-14s k=%-3d chance %.5f  raw %.6f  enrichment %5.1fx"
                      % (convention.upper(), k_label, label, k, chance, value,
                         value / chance if chance else float("nan")), flush=True)
        del views
        gc.collect()

# ---- is the magnitude framing convention-robust? VERIFIED, not asserted ----
checks = []
for tag, block in record["by_frameset"].items():
    for convention, by_k in block.items():
        for k_label, arms in by_k.items():
            entry = arms.get("cross-arch")
            if entry:
                checks.append(("%s|%s" % (tag, k_label), convention, entry["mutual_knn"],
                               entry["above_published_cross"]
                               and entry["below_same_recipe_band"]))
record["convention_robust"] = bool(checks) and all(ok for _, _, _, ok in checks)
print("\n  claim: ABOVE published cross-model %.3f AND BELOW same-recipe %.3f"
      % (PUBLISHED_CROSS, PUBLISHED_RECIPE[0]))
for tag, convention, value, ok in checks:
    print("    %-16s %-7s %.6f  %s"
          % (tag, convention, value, "HOLDS" if ok else "*** FAILS ***"))
record["verdict"] = (
    "the magnitude framing holds under BOTH conventions and BOTH frame sets, so claim 1 does not "
    "depend on resolving the published work's unrecorded preprocessing."
    if record["convention_robust"] else
    "the framing is CONVENTION-DEPENDENT and must be rewritten. Report immediately.")
print("\n  VERDICT: %s" % record["verdict"])

record["provenance"] = config.provenance()
(S / 'knn_reconcile.json').write_text(json.dumps(record, indent=1, default=str))
print("\nwrote knn_reconcile.json")
print("KNN_RECONCILE_DONE")
