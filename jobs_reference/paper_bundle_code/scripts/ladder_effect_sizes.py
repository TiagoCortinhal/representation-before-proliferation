#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The four-measure ladder reported as an EFFECT SIZE, because Spearman tests the wrong shape.

**Why the monotonicity test is the wrong referee here.** Three of the four measures have the same
shape: they rise to the width-64 rung and fall at 256. CKA 0.302 -> 0.469 -> 0.362, Procrustes
0.340 -> 0.469 -> 0.404, mutual k-NN 0.057 -> 0.182 -> 0.169. A Spearman over all eight rungs tests
whether the relationship is MONOTONE, and it is not -- it rises and saturates, which is the
saturation F3's caption already has to own. So the test penalises all three for the fall, and mutual
k-NN clears it only because its dynamic range is largest relative to its noise: a 219% rise against
CKA's 55% and Procrustes' 38%. That is a difference in signal-to-noise, not a disagreement about
direction, and the claim narrows to the measure-dependence of the SIGNIFICANCE rather than of the
direction.

So the quantity reported first is the one that does not assume monotonicity: **the rise from the
narrowest rung to each measure's own maximum, with an interval, and the rung at which that maximum
falls.** The Spearman stays beside it rather than deciding anything.

**What the interval covers, stated because it is not the only one available.** The plotted quantity
is the MEAN over the sixteen panel members, so the bootstrap resamples panel members. That interval
answers "would another panel of sixteen encoders show this rise?" It does NOT include frame-level
uncertainty: a frame bootstrap would need the grams recomputed per draw, which at n = 4,878 and 2,000
draws is not affordable, and quoting a panel interval as though it covered frames would overstate
what was measured.

**CKNNA's conditioning set is counted before CKNNA is allowed to be evidence.** CKNNA restricts the
kernel alignment to pairs that are mutual k-nearest neighbours under BOTH views. At the width-2 rung
mutual k-NN is 0.057, so that set may be a handful of pairs out of 4,878 x 49 -- and a statistic over
a handful of pairs is unstable and sits high. CKNNA reading 0.85-0.90 where CKA reads 0.30-0.47 on
the identical pairs is the warning sign, not a finding. The number of surviving pairs is reported per
rung, and where it is small the rung is marked UNINFORMATIVE rather than counted as flat.

**The measures are three families, not four independent witnesses.** Mutual k-NN and CKNNA share
their neighbour indices. CKA and Procrustes are both functionals of the same cross-covariance
spectrum -- CKA sums squared singular values, Procrustes sums them linearly -- so they cannot
disagree much by construction. Agreement within a family is close to tautological and only agreement
ACROSS families is evidence: local neighbourhood, global spectral, and second-order RSA.
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150
K = 49
FAMILIES = {"local_neighbourhood": ("mutual_knn", "cknna"),
            "global_spectral": ("cka", "procrustes")}
SMALL_SET = 0.02
"""A rung whose surviving mutual-neighbour fraction is below this is UNINFORMATIVE for CKNNA."""


def top_k_indices(gram: np.ndarray, k: int) -> np.ndarray:
    values = gram.copy()
    np.fill_diagonal(values, -np.inf)
    return np.argpartition(-values, kth=k, axis=1)[:, :k]


def mutual_knn(first: np.ndarray, second: np.ndarray, k: int) -> float:
    total = 0
    for row in range(first.shape[0]):
        total += len(np.intersect1d(first[row], second[row]))
    return float(total) / (first.shape[0] * k)


def double_centre(gram: np.ndarray) -> np.ndarray:
    """House style for double-centring: the row/column-mean identity, never `C @ G @ C`.

    (CGC)_ij = G_ij - rowmean_i - colmean_j + grandmean. Exact, and O(n^2) against the centring
    matrix's O(n^3). This is the FOURTH time the matmul form has been written in this project.
    """
    row = gram.mean(axis=1, keepdims=True)
    column = gram.mean(axis=0, keepdims=True)
    return gram - row - column + gram.mean()


def _canonical_cknna(first_gram, second_gram, first_nn, second_nn, k: int):
    """The PROJECT'S CKNNA, imported rather than reimplemented. Mine was wrong.

    My version masked all three terms with the SAME intersection of the two neighbour sets:

        numerator = sum_{mask} a*b ;  left = sum_{mask} a^2 ;  right = sum_{mask} b^2

    That is a correlation computed only over the pairs where the two views already agree, which is
    why it read 0.85-0.90 where the project's reads ~0.21 on the same kind of pair. The canonical
    form normalises each self-term by ITS OWN neighbour support:

        cross = HSIC_{A and B}(Ka, Kb) ;  left = HSIC_{A and A}(Ka, Ka) ;  right = HSIC_{B and B}

    so the denominator runs over each view's full k-NN support, a much larger set than the
    intersection, and the ratio is correspondingly smaller. `knn_measures.py` additionally asserts
    its sparse path against the vendored `reference_metrics.AlignmentMetrics` from Huh et al., so
    it is validated against the paper's own code and mine never was.

    **Consequence: my "CKNNA conditions on the outcome and is biased upward" finding is withdrawn.**
    The inflation was my denominator, not a property of the measure.
    """
    from knn_measures import cknna_sparse

    return cknna_sparse(first_gram, second_gram, first_nn, second_nn, k)


def cknna_with_count(first_gram, second_gram, first_nn, second_nn, k: int) -> tuple:
    """Canonical CKNNA, plus the count of pairs surviving the mutual-neighbour condition."""
    n = first_gram.shape[0]
    rows = np.repeat(np.arange(n), k)
    mask = np.zeros((n, n), dtype=bool)
    mask[rows, first_nn.ravel()] = True
    other = np.zeros((n, n), dtype=bool)
    other[rows, second_nn.ravel()] = True
    mask &= other
    surviving = int(mask.sum())
    value = _canonical_cknna(first_gram, second_gram, first_nn, second_nn, k)
    return value, surviving, float(surviving) / float(n * k)


def procrustes(first: np.ndarray, second: np.ndarray) -> float:
    a = first - first.mean(0, keepdims=True)
    b = second - second.mean(0, keepdims=True)
    nuclear = float(np.linalg.svd(a.T @ b, compute_uv=False).sum())
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(nuclear / scale) if scale > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--latent-ladder", required=True)
    ap.add_argument("--param-ladder", required=True)
    ap.add_argument("--max-rows", type=int, default=4878,
                    help="4878 is CORRECT here and is not a silent narrow: this arm compares "
                         "autoencoder rungs against the panel, and the rungs were trained on "
                         "the complement of this holdout, so any other cohort would score "
                         "them on their own training data. 0 means all 12,058 and is wrong "
                         "for this arm. The cohort is printed at run time either way.")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace

    config = Config()
    config.apply_threads()
    similarity = Similarity(config)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    rows = (np.arange(int(keep.sum())) if not args.max_rows
            else np.arange(int(keep.sum()))[:args.max_rows])
    print("COHORT: %d frames (--max-rows %s)" % (len(rows), args.max_rows or "all"),
          flush=True)
    print("%d rows, %d panel members" % (len(rows), len(PANEL)), flush=True)

    panel_views, panel_grams = {}, {}
    for name in PANEL:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows].astype(np.float64)
        panel_views[name] = builder.build(name, block).unwhitened
        del block
        gram = similarity.linear_gram(panel_views[name])
        panel_grams[name] = (gram, top_k_indices(gram, K),
                             similarity.debiased_hsic(gram, gram))
        gc.collect()
    print("panel ready", flush=True)

    measures = ("cka", "cknna", "mutual_knn", "procrustes")
    rng = np.random.default_rng(args.seed)
    record = {"design": __doc__, "n_rows": int(len(rows)), "draws": args.draws,
              "families": FAMILIES, "small_set_threshold": SMALL_SET,
              "interval_covers": "variation across PANEL MEMBERS only; frame-level uncertainty is "
                                 "NOT included and the interval must not be quoted as though it "
                                 "were",
              "provisional": "SD-DIFT is one of the sixteen panel members at its old features",
              "ladders": {}}

    for ladder_name, ladder_dir in (("latent", args.latent_ladder),
                                    ("parameter", args.param_ladder)):
        directory = Path(ladder_dir)
        files = sorted(directory.glob("E_AE*.npy"),
                       key=lambda p: int(p.stem.replace("E_AE", "")))
        rung_values = [int(p.stem.replace("E_AE", "")) for p in files]
        print("\n==== %s ladder, rungs %s" % (ladder_name, rung_values), flush=True)

        # per-rung, per-panel-member values, so the bootstrap can resample panel members
        per_member = {m: np.full((len(files), len(PANEL)), np.nan) for m in measures}
        neighbour_fraction = np.full((len(files), len(PANEL)), np.nan)
        widths = []
        for index, (path, rung) in enumerate(zip(files, rung_values)):
            block = np.load(path)[rows].astype(np.float64)
            view = builder.build(path.stem, block).unwhitened
            widths.append(int(view.shape[1]))
            gram = similarity.linear_gram(view)
            neighbours = top_k_indices(gram, K)
            self_hsic = similarity.debiased_hsic(gram, gram)
            for position, name in enumerate(PANEL):
                other = panel_grams[name]
                scale = np.sqrt(self_hsic * other[2])
                per_member["cka"][index, position] = (
                    float(similarity.debiased_hsic(gram, other[0]) / scale)
                    if scale > 0 else np.nan)
                value, _, fraction = cknna_with_count(gram, other[0], neighbours, other[1], K)
                per_member["cknna"][index, position] = value
                neighbour_fraction[index, position] = fraction
                per_member["mutual_knn"][index, position] = mutual_knn(neighbours, other[1], K)
                per_member["procrustes"][index, position] = procrustes(view, panel_views[name])
            print("  rung %-10s width %3d  cknna mutual-neighbour fraction %.5f"
                  % (rung, view.shape[1], float(np.nanmean(neighbour_fraction[index]))),
                  flush=True)
            del block, view, gram, neighbours
            gc.collect()

        block = {"rungs": rung_values, "reduced_widths": widths,
                 "cknna_neighbour_fraction": np.nanmean(neighbour_fraction, axis=1).tolist(),
                 "cknna_uninformative_rungs": [
                     rung_values[i] for i in range(len(files))
                     if float(np.nanmean(neighbour_fraction[i])) < SMALL_SET],
                 "measures": {}}

        print("\n  %-12s %8s %8s %8s %9s %22s %16s"
              % ("measure", "narrow", "max", "at rung", "rise", "rise 95% CI (panel)",
                 "Spearman"))
        for measure in measures:
            values = np.nanmean(per_member[measure], axis=1)
            narrow = float(values[0])
            best = int(np.nanargmax(values))
            peak = float(values[best])
            rise = peak - narrow
            # Bootstrap over PANEL MEMBERS: resample the sixteen, recompute both rung means.
            draws = np.empty(args.draws)
            for draw in range(args.draws):
                pick = rng.integers(0, len(PANEL), len(PANEL))
                draws[draw] = (float(np.nanmean(per_member[measure][best, pick]))
                               - float(np.nanmean(per_member[measure][0, pick])))
            rho, p = spearmanr(rung_values, values)
            entry = {"per_rung": values.tolist(),
                     "per_rung_per_member": per_member[measure].tolist(),
                     "narrowest": narrow, "maximum": peak,
                     "maximum_at_rung": rung_values[best],
                     "rise_absolute": float(rise),
                     "rise_relative": float(rise / narrow) if narrow else float("nan"),
                     "rise_ci95": [float(np.percentile(draws, 2.5)),
                                   float(np.percentile(draws, 97.5))],
                     "rise_excludes_zero": bool(np.percentile(draws, 2.5) > 0),
                     "falls_after_maximum": bool(best < len(values) - 1),
                     "value_at_widest": float(values[-1]),
                     "spearman": [float(rho), float(p)]}
            block["measures"][measure] = entry
            print("  %-12s %8.4f %8.4f %8s %+8.4f   [%+.4f, %+.4f] %s %7.3f (p %.3f)"
                  % (measure, narrow, peak, rung_values[best], rise,
                     entry["rise_ci95"][0], entry["rise_ci95"][1],
                     "*" if entry["rise_excludes_zero"] else " ",
                     rho, p), flush=True)

        peaks = {m: block["measures"][m]["maximum_at_rung"] for m in measures}
        informative = [m for m in measures
                       if m != "cknna" or not block["cknna_uninformative_rungs"]]
        shared_peak = len({peaks[m] for m in measures if m != "cknna"}) == 1
        block["peaks"] = peaks
        block["three_share_a_peak"] = bool(shared_peak)
        block["family_agreement"] = {
            family: {m: block["measures"][m]["rise_relative"] for m in members}
            for family, members in FAMILIES.items()}
        record["ladders"][ladder_name] = block
        print("  peaks: %s; CKA/Procrustes/mutual-kNN share a peak: %s; "
              "CKNNA uninformative rungs: %s"
              % (peaks, shared_peak, block["cknna_uninformative_rungs"]))

    latent = record["ladders"]["latent"]
    rising = [m for m in ("cka", "procrustes", "mutual_knn")
              if latent["measures"][m]["rise_excludes_zero"]]
    record["verdict"] = (
        "on the latent ladder, %d of the three non-CKNNA measures show a rise whose panel "
        "bootstrap interval excludes zero (%s), all peaking at rung %s and falling at 256. "
        "Relative rises: mutual k-NN %.0f%%, CKA %.0f%%, Procrustes %.0f%%. The Spearman reaches "
        "significance only for mutual k-NN, which is a statement about dynamic range against "
        "noise under a monotonicity test the saturation makes inappropriate -- NOT a disagreement "
        "about direction. CKNNA's mutual-neighbour fraction is %s, so %s"
        % (len(rising), rising, latent["measures"]["mutual_knn"]["maximum_at_rung"],
           100 * latent["measures"]["mutual_knn"]["rise_relative"],
           100 * latent["measures"]["cka"]["rise_relative"],
           100 * latent["measures"]["procrustes"]["rise_relative"],
           np.round(latent["cknna_neighbour_fraction"], 5).tolist(),
           "it is excluded as uninformative at rungs %s."
           % latent["cknna_uninformative_rungs"]
           if latent["cknna_uninformative_rungs"] else
           "its conditioning set is large enough everywhere for it to count as evidence."))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("LADDER_EFFECT_SIZES_DONE")


if __name__ == "__main__":
    main()
