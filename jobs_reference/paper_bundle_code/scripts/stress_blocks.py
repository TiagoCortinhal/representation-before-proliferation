#!/usr/bin/env python3
"""Where does the stress come from? Decomposed by block, because subsetting it is not coherent.

The figure's stress-1 of 0.2318 is over ALL 276 pairs of the 24 drawn models. The question is
whether the autoencoder rungs should be excluded from it.

**Excluding them from the stress while leaving them in the solve is incoherent**, and in exactly
the way the 24-against-40 mismatch was: the configuration is optimised to fit all 276 pairs, so a
stress computed on the 120 panel-panel pairs describes how well a configuration fitted to one
objective satisfies a different one. It is not the fit of anything that was solved for.

The two coherent options are: solve on 24 and report stress on 24 (what the figure does), or solve
on the 16 panel encoders alone and drop the rungs from the figure entirely.

But the INSTINCT behind the question is worth testing. The rungs are near-collinear and mutually
very similar, so they may be easy to embed and could be flattering the overall stress. That is
answered by DECOMPOSING the stress, not by subsetting it: the share of the squared error each block
contributes, against the share of the pairs and of the squared dissimilarity it accounts for. A
block that is easy shows up as contributing less error than its share of the data.
"""
import json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.manifold import MDS
from representation_analysis.config import Config

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP",
         "RAD-DINO","ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
config = Config(); config.apply_threads()
src = json.loads((S/'mds_three_populations.json').read_text())
meta = src["meta"]
keep = [i for i,l in enumerate(src["labels"]) if meta[l]["population"] in ("panel","autoencoder")]
labels = [src["labels"][i] for i in keep]
M = np.asarray(src["maps"]["procrustes"]["dissimilarity"], float)[np.ix_(keep,keep)]
np.fill_diagonal(M, 0.0); M = (M+M.T)/2

coords = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=64,
             max_iter=1200, metric=True, normalized_stress=False).fit_transform(M)
iu = np.triu_indices(len(labels),1)
d = M[iu]
e = np.linalg.norm(coords[iu[0]]-coords[iu[1]], axis=1)
s = float((d*e).sum()/(e**2).sum())
err = (d - s*e)**2
total_stress = float(np.sqrt(err.sum()/ (d**2).sum()))

is_rung = np.array([meta[l]["population"]=="autoencoder" for l in labels])
a, b = is_rung[iu[0]], is_rung[iu[1]]
blocks = {"panel-panel": (~a)&(~b), "rung-rung": a&b, "cross": a^b}

print("overall stress-1 %.4f over %d pairs\n" % (total_stress, len(d)))
print("%-12s %6s %10s %12s %12s %10s" % ("block","pairs","share pairs","share d^2","share err","rho"))
out = {"overall_stress_1": total_stress, "n_pairs": int(len(d)), "blocks": {}}
for name, m in blocks.items():
    share_pairs = float(m.mean())
    share_d2 = float((d[m]**2).sum()/(d**2).sum())
    share_err = float(err[m].sum()/err.sum())
    rho = float(spearmanr(d[m], e[m])[0])
    out["blocks"][name] = {"n_pairs": int(m.sum()), "share_of_pairs": share_pairs,
                           "share_of_squared_dissimilarity": share_d2,
                           "share_of_squared_error": share_err,
                           "error_relative_to_data_share": share_err/share_d2,
                           "shepard_rho": rho,
                           "mean_dissimilarity": float(d[m].mean())}
    print("%-12s %6d %10.3f %12.3f %12.3f %10.3f"
          % (name, m.sum(), share_pairs, share_d2, share_err, rho))

worst = max(out["blocks"], key=lambda n: out["blocks"][n]["error_relative_to_data_share"])
easiest = min(out["blocks"], key=lambda n: out["blocks"][n]["error_relative_to_data_share"])
out["reading"] = (
    "error share divided by data share: %s. The rungs are %s than their share of the data: "
    "ratio %.2f. %s"
    % ({n: round(out["blocks"][n]["error_relative_to_data_share"],3) for n in out["blocks"]},
       "EASIER to embed" if out["blocks"]["rung-rung"]["error_relative_to_data_share"] < 1
       else "HARDER to embed",
       out["blocks"]["rung-rung"]["error_relative_to_data_share"],
       "So the overall stress is flattered by the rungs and the panel's own fit is worse than "
       "0.2318 suggests." if out["blocks"]["rung-rung"]["error_relative_to_data_share"] < 1
       else "So the rungs are not flattering the stress; if anything they cost it."))
print("\n  %s" % out["reading"])
print("  worst-fitting block %s, best-fitting %s" % (worst, easiest))
out["provenance"] = config.provenance()
(S/'stress_blocks.json').write_text(json.dumps(out, indent=1, default=str))
print("\nwrote stress_blocks.json")
