#!/usr/bin/env python3
"""Does the 24-model 64-restart configuration still invert AE2, and which way does the embedding
distort distances?

Both are checks on claims currently in the record. The AE2 inversion was offered as a measured cost
of projection; if the better-converged configuration agrees with the raw ordering, that result is
withdrawn and the cause was the solve. The Shepard distortion direction is asserted in a caption
sentence and is tested here rather than read off the picture.

The raw ordering is RECOMPUTED on the new cache. Quoting the old 0.6893/0.5617 beside a new
embedding would compare two feature generations.
"""
import json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.manifold import MDS
from representation_analysis.config import Config

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")

config = Config()
config.apply_threads()
source = json.loads((S / 'mds_three_populations.json').read_text())
labels_all, meta = source["labels"], source["meta"]
keep = [i for i, l in enumerate(labels_all) if meta[l]["population"] in ("panel", "autoencoder")]
labels = [labels_all[i] for i in keep]
full = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
matrix = full[np.ix_(keep, keep)]
np.fill_diagonal(matrix, 0.0)
matrix = (matrix + matrix.T) / 2.0

coordinates = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=64,
                  max_iter=1200, metric=True, normalized_stress=False).fit_transform(matrix)
rungs = [l for l in labels if meta[l]["population"] == "autoencoder"]
panel_rows = [labels.index(n) for n in PANEL]
centroid = coordinates[panel_rows].mean(axis=0)

embedded = {r: float(np.linalg.norm(coordinates[labels.index(r)] - centroid)) for r in rungs}
raw = {r: float(matrix[labels.index(r), panel_rows].mean()) for r in rungs}
emb_order = sorted(embedded, key=embedded.get, reverse=True)
raw_order = sorted(raw, key=raw.get, reverse=True)

print("%-8s %12s %8s %12s %8s" % ("rung", "embedded d", "rank", "raw mean d", "rank"))
for r in rungs:
    print("%-8s %12.4f %8d %12.4f %8d"
          % (r, embedded[r], emb_order.index(r) + 1, raw[r], raw_order.index(r) + 1))
rho, p = spearmanr([embedded[r] for r in rungs], [raw[r] for r in rungs])
agree = emb_order[0] == raw_order[0] == "AE2"
print("\nembedded farthest: %s   raw farthest: %s   rank correlation %.3f (p %.3f)"
      % (emb_order[0], raw_order[0], rho, p))
print("VERDICT: %s" % ("the map AGREES with the raw ordering on which rung is farthest -- the "
                       "'projection inverted the prediction' result is WITHDRAWN and the "
                       "under-converged 40-model solve was the cause."
                       if agree else
                       "the map still DISAGREES -- the finding stands and is stronger for "
                       "surviving a better fit."))

# ---- Shepard distortion direction, measured ----
upper = np.triu_indices(len(labels), 1)
target = matrix[upper]
fitted = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
scale = float((target * fitted).sum() / (fitted ** 2).sum())
fitted = scale * fitted
residual = fitted - target
order = np.argsort(target)
thirds = np.array_split(order, 3)
print("\nShepard distortion, fitted minus observed, by tercile of observed dissimilarity:")
for name, part in zip(("low", "mid", "high"), thirds):
    print("  %-5s observed %.3f-%.3f   mean residual %+.4f   share above identity %.2f"
          % (name, target[part].min(), target[part].max(),
             float(residual[part].mean()), float((residual[part] > 0).mean())))
slope = float(np.polyfit(target, residual, 1)[0])
print("  slope of residual on observed: %+.4f" % slope)
print("  rank correlation (Shepard rho): %.3f" % float(spearmanr(target, fitted)[0]))
direction = ("inflates small distances and compresses large ones"
             if slope < -0.05 else
             "compresses small distances and inflates large ones" if slope > 0.05 else
             "shows no systematic direction")
print("  MEASURED DIRECTION: the embedding %s" % direction)
(S / 'ae2_and_shepard.json').write_text(json.dumps({
    "embedded_distance": embedded, "raw_mean_dissimilarity": raw,
    "embedded_farthest": emb_order[0], "raw_farthest": raw_order[0],
    "rank_correlation": [float(rho), float(p)], "inversion_withdrawn": bool(agree),
    "shepard": {"rho": float(spearmanr(target, fitted)[0]),
                "residual_slope_on_observed": slope, "direction": direction,
                "terciles": {n: {"mean_residual": float(residual[p2].mean()),
                                 "share_above_identity": float((residual[p2] > 0).mean())}
                             for n, p2 in zip(("low", "mid", "high"), thirds)}},
    "provenance": config.provenance()}, indent=1, default=str))
print("\nwrote ae2_and_shepard.json")
