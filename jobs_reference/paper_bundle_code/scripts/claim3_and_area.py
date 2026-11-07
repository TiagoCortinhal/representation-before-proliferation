#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Two items. Is claim 3 measure-dependent? And does the 7x7 grid's uneven cell area drive
agreement?

**ITEM 2, the priority: claim 3 under four measures.** F3(a) carries claim 3 and plots mutual k-NN.
The panel-twin arm has the panel trend at rho = +0.905 on mutual k-NN and flat at +0.333 on CKA, so
the possibility that the rise is a property of a LOCAL measure rather than of the representations has
to be tested on the claim's own data: the native-pooled section 2.1 ladder, not the mean-pooled twin
arm. Each rung's mean agreement with the sixteen panel encoders is computed under CKA, CKNNA, mutual
k-NN and Procrustes, and the Spearman across rungs is reported for the LATENT ladder and the
PARAMETER ladder separately.

If the rise is local-measure only, we say so. That is our own instrument-disagreement finding turned
on our own claim, which is defensible -- but only if we are the ones who find it.

One asymmetry must be stated rather than smoothed: **Procrustes is width-bounded.** Its nuclear norm
sums min(width_A, width_B) singular values, so AE2 against a 150-component panel view is capped by
AE2's two components. Procrustes will therefore rise with rung width partly by construction, and its
Spearman is NOT comparable with the other three on this axis. CKA and CKNNA are scale-invariant
through their normalisation and mutual k-NN depends only on neighbour order, so those three are not
width-bounded in the same way.

**ITEM 1: cell area as a confound in every 7x7 result.** `linspace` edges mapping 16 native positions
onto 7 cells give cells of 2 or 3 positions a side -- 4 against 9 native positions, 2.25x in area. A
cell averaging nine positions is a smoother feature than one averaging four, and smoother features
agree more. That is a property of the common grid, not of the anatomy, and it enters every
per-location number.

The unevenness is itself encoder-dependent, which is the part that makes a single covariate
non-obvious: 14 -> 7 divides exactly and is uniform; 16 -> 7 gives 2 or 3; 64 -> 7 gives 9 or 10;
8 -> 7 gives 1 or 2; 7 -> 7 is the identity. So the covariate reported is the per-cell native-position
count averaged over the sixteen encoders, with the per-encoder maps kept so the heterogeneity is
visible rather than averaged away.

Area is partialled out ALONGSIDE radius and separately from it, because the two are geometrically
correlated -- the edge cells are both far from the centre and, on most grids, the larger ones -- and
assuming radius already absorbs area is the thing to test rather than to assert.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
GRID = 7
VIEW_WIDTH = 150
K = 49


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
    row = gram.mean(axis=1, keepdims=True)
    column = gram.mean(axis=0, keepdims=True)
    return gram - row - column + gram.mean()


def cknna(first_gram, second_gram, first_nn, second_nn, k: int) -> float:
    n = first_gram.shape[0]
    rows = np.repeat(np.arange(n), k)
    mask = np.zeros((n, n), dtype=bool)
    mask[rows, first_nn.ravel()] = True
    other = np.zeros((n, n), dtype=bool)
    other[rows, second_nn.ravel()] = True
    mask &= other
    if not mask.any():
        return float("nan")
    a, b = double_centre(first_gram), double_centre(second_gram)
    scale = np.sqrt(float((a[mask] ** 2).sum()) * float((b[mask] ** 2).sum()))
    return float(float((a[mask] * b[mask]).sum()) / scale) if scale > 0 else float("nan")


def procrustes(first: np.ndarray, second: np.ndarray) -> float:
    a = first - first.mean(0, keepdims=True)
    b = second - second.mean(0, keepdims=True)
    nuclear = float(np.linalg.svd(a.T @ b, compute_uv=False).sum())
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(nuclear / scale) if scale > 0 else float("nan")


def native_counts(dense: Path) -> tuple:
    """Per-cell native-position count for each encoder, from the cache's own grid."""
    per_encoder, grids = {}, {}
    for name in PANEL:
        path = dense / ("%s_final.npy" % name)
        block = np.load(path, mmap_mode="r")
        rows_native, cols_native = int(block.shape[1]), int(block.shape[2])
        del block
        grids[name] = (rows_native, cols_native)
        row_edges = np.linspace(0, rows_native, GRID + 1).astype(int)
        col_edges = np.linspace(0, cols_native, GRID + 1).astype(int)
        counts = np.zeros((GRID, GRID))
        for r in range(GRID):
            for c in range(GRID):
                counts[r, c] = ((row_edges[r + 1] - row_edges[r])
                                * (col_edges[c + 1] - col_edges[c]))
        per_encoder[name] = counts
    return per_encoder, grids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--latent-ladder", required=True)
    ap.add_argument("--param-ladder", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--agreement", required=True)
    ap.add_argument("--max-rows", type=int, default=4878,
                    help="the twin arm's analysis row count, so the two are comparable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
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
    rows = np.arange(int(keep.sum()))[:args.max_rows]
    print("%d rows" % len(rows), flush=True)

    record = {"design": __doc__, "n_rows": int(len(rows)), "k": K,
              "provisional": "SD-DIFT is one of the sixteen panel members at its OLD "
                             "non-deterministic features, so every value here is provisional and "
                             "will be recomputed against the N=16 cache",
              "item2_claim3": {}, "item1_area": {}}

    # ================ ITEM 2: claim 3 under four measures ================
    panel_views = {}
    for name in PANEL:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows].astype(np.float64)
        panel_views[name] = builder.build(name, block).unwhitened
        del block
        gc.collect()
    panel_grams = {}
    for name in PANEL:
        gram = similarity.linear_gram(panel_views[name])
        panel_grams[name] = (gram, top_k_indices(gram, K),
                             similarity.debiased_hsic(gram, gram))
    print("panel reduced and grammed", flush=True)

    measures = ("cka", "cknna", "mutual_knn", "procrustes")
    for ladder_name, ladder_dir in (("latent", args.latent_ladder),
                                    ("parameter", args.param_ladder)):
        directory = Path(ladder_dir)
        files = sorted(directory.glob("E_AE*.npy"),
                       key=lambda p: int(p.stem.replace("E_AE", "")))
        rung_values = [int(p.stem.replace("E_AE", "")) for p in files]
        print("\n== %s ladder: rungs %s" % (ladder_name, rung_values), flush=True)
        agreement = {measure: [] for measure in measures}
        widths = []
        for path, rung in zip(files, rung_values):
            block = np.load(path)[rows].astype(np.float64)
            view = builder.build(path.stem, block).unwhitened
            widths.append(int(view.shape[1]))
            gram = similarity.linear_gram(view)
            neighbours = top_k_indices(gram, K)
            self_hsic = similarity.debiased_hsic(gram, gram)
            per_measure = {measure: [] for measure in measures}
            for name in PANEL:
                other = panel_grams[name]
                scale = np.sqrt(self_hsic * other[2])
                per_measure["cka"].append(
                    float(similarity.debiased_hsic(gram, other[0]) / scale)
                    if scale > 0 else np.nan)
                per_measure["cknna"].append(
                    cknna(gram, other[0], neighbours, other[1], K))
                per_measure["mutual_knn"].append(mutual_knn(neighbours, other[1], K))
                per_measure["procrustes"].append(procrustes(view, panel_views[name]))
            for measure in measures:
                agreement[measure].append(float(np.nanmean(per_measure[measure])))
            print("  rung %-10s width %3d  %s"
                  % (rung, view.shape[1],
                     "  ".join("%s %.4f" % (m, agreement[m][-1]) for m in measures)),
                  flush=True)
            del block, view, gram, neighbours
            gc.collect()

        block = {"rungs": rung_values, "reduced_widths": widths, "agreement": agreement,
                 "spearman": {}, "span": {}}
        for measure in measures:
            values = np.array(agreement[measure])
            rho, p = spearmanr(rung_values, values)
            block["spearman"][measure] = [float(rho), float(p)]
            block["span"][measure] = float(np.nanmax(values) - np.nanmin(values))
        local = [m for m in ("mutual_knn", "cknna") if block["spearman"][m][0] > 0.6]
        globalish = [m for m in ("cka", "procrustes") if block["spearman"][m][0] > 0.6]
        block["rises_on_local"] = local
        block["rises_on_global"] = globalish
        block["measure_dependent"] = bool(local and not globalish)
        record["item2_claim3"][ladder_name] = block
        print("  %s ladder Spearman: %s" % (ladder_name, {
            m: "%.3f (p %.3f)" % tuple(block["spearman"][m]) for m in measures}))

    record["item2_claim3"]["procrustes_caveat"] = (
        "Procrustes sums min(width_A, width_B) singular values, so a narrow rung against a "
        "150-component panel view is capped by the rung. Its trend rises with width partly by "
        "construction and its Spearman is not comparable with the other three on this axis.")
    any_dependent = [name for name, block in record["item2_claim3"].items()
                     if isinstance(block, dict) and block.get("measure_dependent")]
    record["item2_claim3"]["verdict"] = (
        "measure-dependent on: %s. %s"
        % (any_dependent or "neither ladder",
           "Claim 3 rises on the LOCAL measures and not on the global ones, so it must be stated "
           "as a statement about neighbour structure rather than about representational "
           "similarity in general."
           if any_dependent else
           "The rise survives under global and local measures alike, so claim 3 is not an "
           "artefact of the measure F3(a) happens to plot."))
    print("\n  ITEM 2 VERDICT: %s" % record["item2_claim3"]["verdict"])

    del panel_grams
    gc.collect()

    # ================ ITEM 1: cell area as a covariate ================
    per_encoder, grids = native_counts(Path(args.dense))
    mean_counts = np.mean([per_encoder[name] for name in PANEL], axis=0)
    stored = json.loads(Path(args.agreement).read_text())
    occupancy = np.asarray(stored["occupancy"], dtype=float)
    head = occupancy >= 0.5
    centre = (GRID - 1) / 2.0
    rr, cc = np.mgrid[0:GRID, 0:GRID]
    radius = np.sqrt((rr - centre) ** 2 + (cc - centre) ** 2)

    print("\n== ITEM 1: native-position count per cell")
    print("native grids: %s" % {n: grids[n] for n in PANEL})
    print("mean count per cell:\n%s" % np.round(mean_counts, 2))
    print("uniform-grid encoders (no unevenness): %s"
          % [n for n in PANEL if per_encoder[n].min() == per_encoder[n].max()])

    def spatial_null(values: np.ndarray) -> dict:
        def difference(mask):
            a, b = mask, ~mask
            if not a.any() or not b.any():
                return float("nan")
            return float(np.nanmean(values[a]) - np.nanmean(values[b]))
        observed = difference(head)
        draws = []
        for fr, fc in itertools.product((False, True), repeat=2):
            base = head[::-1, :] if fr else head
            base = base[:, ::-1] if fc else base
            for sr in range(GRID):
                for sc in range(GRID):
                    moved = np.roll(np.roll(base, sr, axis=0), sc, axis=1)
                    if np.array_equal(moved, head):
                        continue
                    value = difference(moved)
                    if np.isfinite(value):
                        draws.append(value)
        draws = np.array(draws)
        more = int(np.sum(np.abs(draws) >= abs(observed)))
        return {"observed": observed, "null_mean": float(draws.mean()),
                "p_two_sided": float((more + 1) / (draws.size + 1)),
                "z": float((observed - draws.mean()) / draws.std(ddof=1))}

    area_block = {"native_grids": {n: list(grids[n]) for n in PANEL},
                  "mean_count_per_cell": mean_counts.tolist(),
                  "per_encoder_count": {n: per_encoder[n].tolist() for n in PANEL},
                  "uniform_encoders": [n for n in PANEL
                                       if per_encoder[n].min() == per_encoder[n].max()],
                  "area_ratio_max_over_min": float(mean_counts.max() / mean_counts.min()),
                  "arms": {}}
    print("\n%-13s %-26s %11s %9s %8s" % ("measure", "arm", "difference", "p(spatial)", "z"))
    for measure, key in (("cka", "cka_mean_map"), ("mutual_knn", "knn_mean_map")):
        values = np.asarray(stored["maps"]["mask_bearing"][key], dtype=float)
        arm = {}
        # Does area predict agreement AT ALL, across the 49 cells?
        arm["area_vs_agreement_spearman"] = [
            float(v) for v in spearmanr(mean_counts.ravel(), values.ravel())]
        arm["radius_vs_agreement_spearman"] = [
            float(v) for v in spearmanr(radius.ravel(), values.ravel())]
        arm["area_vs_radius_spearman"] = [
            float(v) for v in spearmanr(mean_counts.ravel(), radius.ravel())]
        arm["raw"] = spatial_null(values)
        for label, design in (("area_only", [mean_counts]),
                              ("radius_only", [radius]),
                              ("area_and_radius", [mean_counts, radius])):
            matrix = np.column_stack([np.ones(GRID * GRID)]
                                     + [d.ravel() for d in design])
            coefficients, *_ = np.linalg.lstsq(matrix, values.ravel(), rcond=None)
            residual = (values.ravel() - matrix @ coefficients).reshape(GRID, GRID)
            arm[label] = spatial_null(residual)
        area_block["arms"][measure] = arm
        print("%-13s %-26s %11.6f %9.4f %8.2f"
              % (measure, "area vs agreement rho",
                 arm["area_vs_agreement_spearman"][0],
                 arm["area_vs_agreement_spearman"][1], float("nan")))
        for label in ("raw", "area_only", "radius_only", "area_and_radius"):
            entry = arm[label]
            print("%-13s %-26s %11.6f %9.4f %8.2f"
                  % (measure, label, entry["observed"], entry["p_two_sided"], entry["z"]))

    predicts = {m: area_block["arms"][m]["area_vs_agreement_spearman"] for m in
                ("cka", "mutual_knn")}
    area_block["area_predicts_agreement"] = {
        m: bool(abs(v[0]) > 0.3 and v[1] < 0.05) for m, v in predicts.items()}
    area_block["verdict"] = (
        "cell area spans %.2fx across the 49 cells (mean over encoders). Area against agreement: "
        "CKA rho %.3f (p %.3f), mutual k-NN rho %.3f (p %.3f). With area and radius both "
        "partialled out, the inside-against-outside difference is CKA %+.6f (p %.4f), mutual k-NN "
        "%+.6f (p %.4f). %s"
        % (area_block["area_ratio_max_over_min"],
           predicts["cka"][0], predicts["cka"][1],
           predicts["mutual_knn"][0], predicts["mutual_knn"][1],
           area_block["arms"]["cka"]["area_and_radius"]["observed"],
           area_block["arms"]["cka"]["area_and_radius"]["p_two_sided"],
           area_block["arms"]["mutual_knn"]["area_and_radius"]["observed"],
           area_block["arms"]["mutual_knn"]["area_and_radius"]["p_two_sided"],
           "Area predicts agreement, so it is a property of the common grid and belongs in "
           "limitations for the mask probe too, where cells of different native area sit under "
           "one shared ceiling."
           if any(area_block["area_predicts_agreement"].values()) else
           "Area does not predict agreement across the 49 cells, so the uneven pooling is a real "
           "design asymmetry that does not express itself in these numbers."))
    record["item1_area"] = area_block
    print("\n  ITEM 1 VERDICT: %s" % area_block["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("CLAIM3_AND_AREA_DONE")


if __name__ == "__main__":
    main()
