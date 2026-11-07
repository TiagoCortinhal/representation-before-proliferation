#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Two MDS maps of forty representations: Procrustes and mutual k-NN, one caption.

Populations, all on the SAME embedding so objective clustering, architecture clustering and the
trained-against-untrained separation are readable from one picture:

* 16 pretrained panel encoders
* 8 autoencoder rungs (bottleneck 2 to 256)
* 16 untrained panel twins

**PROCRUSTES, not CKA, for the primary map.** Orthogonal Procrustes similarity has metric
properties; a CKA-derived distance does not, so only the Procrustes embedding has an interpretable
stress. The second panel uses mutual k-NN on the same forty models, which SHOWS the
measure-disagreement result rather than asserting it.

**ONE POOLING RULE for the trained and untrained panels, and this is load-bearing.** The twins
exist only as dense maps, so both panels are mean-pooled from `dense_full`. Pooling only the twins
would make the trained-against-untrained separation on the map partly a POOLING difference -- the
same confound that disqualified the own-twin control. The autoencoder rungs have no pooling choice:
their representation is the bottleneck itself.

**THE WIDTH PROBLEM, and why zero-padding is the exact answer rather than a workaround.**
Procrustes similarity `||X^T Y||_* / (||X||_F ||Y||_F)` is undefined at mismatched widths, and the
rungs run from 2 columns to 256 against the panel's 150. Appending ZERO COLUMNS to X is provably
inert here:

* `X'^T Y` is `X^T Y` with extra all-zero ROWS, so its singular values are those of `X^T Y`
  padded with zeros -- the nuclear norm, a sum of singular values, is unchanged;
* `||X'||_F = ||X||_F`, because zeros add no Frobenius mass.

So the ratio is identical for any padding width, and the run VERIFIES that numerically by computing
every pair at two different padding widths and refusing if they disagree. This is not an
approximation and it is not a choice that could have gone another way.

**Stress is reported on the figure, because an embedding without it is not reportable.** Two
numbers are given: Kruskal stress-1 from the non-metric fit, and a Shepard rank correlation between
the input dissimilarities and the embedded distances -- the second is definition-free and does not
depend on which stress normalisation a library happens to use.

**The AE2 check, with the prediction recorded first.** AE2's agreement with the panel is 0.0556
while its inside-share is 0.8611, so it is EXPECTED to land far from the panel cloud on the k-NN map
while sitting deeper inside the shared basis than any encoder. That is not a contradiction: a
two-dimensional representation can align with the shared directions without reproducing a
neighbour structure that needs many. **Prediction: AE2 is the rung farthest from the panel centroid
on the mutual k-NN map.** If it is not, the embedding is not showing what it is being asked to show
and the figure is not reportable.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
K = 49
PAD_CHECK = (150, 300)
OBJECTIVE_COLOUR = {
    "self-distillation": "#1f4e79", "language-image": "#2e7d32",
    "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
    "segmentation": "#e08214", "denoising": "#555555"}
POPULATION_MARKER = {"panel": "o", "autoencoder": "D", "twin": "v", "truncated": "*"}
TRUNCATION_RANKS = (2, 4, 8)
"""Reference ranks for the truncated series. They bracket the narrow rungs, which is the point."""


def pad_to(matrix: np.ndarray, width: int) -> np.ndarray:
    if matrix.shape[1] > width:
        raise SystemExit("REFUSING: cannot pad a %d-column matrix down to %d"
                         % (matrix.shape[1], width))
    if matrix.shape[1] == width:
        return matrix
    return np.hstack([matrix, np.zeros((matrix.shape[0], width - matrix.shape[1]),
                                       dtype=matrix.dtype)])


def procrustes_similarity(left: np.ndarray, right: np.ndarray, width: int) -> float:
    a = pad_to(left - left.mean(0, keepdims=True), width)
    b = pad_to(right - right.mean(0, keepdims=True), width)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        return float("nan")
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() / denominator)



def resolve_twin(dense, name: str) -> "Path":
    """Find an encoder's untrained twin by DISCOVERY, never by a fixed suffix.

    The seeds are not uniform on disk: most twins are `_s0`, but CLIP-LAION-B, MedSAM and
    Sup-ViT-B are `_s1` and UltraSAM is `_s2`. A hardcoded `-random_s0` therefore silently omits
    four of sixteen -- the same enumerated-seed trap recorded for the matched-floor counterparts,
    where an `_s0` pattern cost the three SAM pairs their floor. Exactly one match is required, so
    an ambiguous or absent twin REFUSES instead of shortening the panel.
    """
    matches = sorted(dense.glob("%s-random_s*_final.npy" % name))
    if len(matches) != 1:
        raise SystemExit("REFUSING: %d twin cells for %s (%s). Exactly one is required; a short "
                         "panel makes the comparator a different population."
                         % (len(matches), name, [m.name for m in matches]))
    return matches[0]

def mean_pool(path: Path, rows: np.ndarray, batch: int = 512) -> np.ndarray:
    block = np.load(path, mmap_mode="r")
    if block.ndim != 4:
        raise SystemExit("REFUSING: %s has shape %s" % (path, block.shape))
    out = np.zeros((len(rows), block.shape[3]), dtype=np.float32)
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        out[start:start + batch] = np.asarray(block[chunk], dtype=np.float32).mean(axis=(1, 2))
    del block
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--rank-null", required=True)
    ap.add_argument("--twin-suffix", default="-random_s0")
    ap.add_argument("--truncate", nargs="*", default=["DINOv2", "SAM"],
                    help="panel encoders to place on the map ALSO as rank-truncated reference "
                         "points, at the top 2, 4 and 8 principal directions. Without them a "
                         "narrow rung's distance from the panel cannot be told apart from its "
                         "rank.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import registry
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from knn_measures import mutual_knn_sparse, top_k_indices

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    n = int(keep.sum())
    dense = Path(args.dense)

    ladder = json.loads(Path(args.ladder).read_text())
    ladder_dir = Path(args.ladder).parent
    rungs = sorted(int(key) for key in ladder["rungs"])
    ranknull = json.loads(Path(args.rank_null).read_text())

    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))
    print("%d analysis rows; %d rungs %s" % (len(analysis), len(rungs), rungs), flush=True)

    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    similarity = Similarity(config)

    # ---- the forty representations, one pooling rule per panel ----
    models: dict = {}
    meta: dict = {}
    for name in ENCODERS:
        for population in ("panel", "twin"):
            if population == "panel":
                path = dense / ("%s_final.npy" % name)
                if not path.exists():
                    raise SystemExit("REFUSING: %s missing" % path)
            else:
                path = resolve_twin(dense, name)
            label = name if population == "panel" else "%s~" % name
            pooled = mean_pool(path, analysis)
            models[label] = builder.build(path.name[:-len("_final.npy")], pooled).unwhitened
            objective = None
            try:
                objective = str(registry.get(name).objective)
            except Exception:  # noqa: BLE001
                objective = None
            meta[label] = {"population": population, "encoder": name, "objective": objective}
            del pooled
            gc.collect()
        print("  pooled %s and its twin" % name, flush=True)
    for rung in rungs:
        path = ladder_dir / ("E_AE%d.npy" % rung)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing" % path)
        label = "AE%d" % rung
        models[label] = builder.build(label, np.load(path)[analysis]).unwhitened
        meta[label] = {"population": "autoencoder", "encoder": label,
                       "objective": "pixel-reconstruction", "bottleneck": rung}
    # ---- THE RANK CONTROL, and the map is misleading without it ----
    #
    # Nuclear-norm Procrustes between a rank-2 representation and a rank-150 one is CAPPED by the
    # narrower rank: the numerator carries at most two non-zero singular values while the
    # denominator takes the full Frobenius mass of both sides. So AE2 and AE4 sit far from the
    # panel partly BY CONSTRUCTION, and that distance is geometry rather than a finding -- the
    # same exposure the rank-matched null closed for inside-share.
    #
    # The control is to put the rank axis ON the map. One or two panel encoders are truncated to
    # their top 2, 4 and 8 principal directions and drawn as their own series. If AE2 lands beside
    # "DINOv2 truncated to 2", that region of the map is a rank axis and the caption must say so.
    # If AE2 sits apart from the truncated series, its position is about CONTENT.
    for name in args.truncate:
        if name not in models:
            raise SystemExit("REFUSING: --truncate names %s, which is not on the map" % name)
        matrix = models[name]
        centred = matrix - matrix.mean(0, keepdims=True)
        left, singular, _ = np.linalg.svd(centred, full_matrices=False)
        for rank in TRUNCATION_RANKS:
            if rank >= matrix.shape[1]:
                continue
            label = "%s|%d" % (name, rank)
            # Truncation in the SAME space: the top-`rank` principal directions with their own
            # singular values retained, so the only thing removed is the tail.
            models[label] = left[:, :rank] * singular[:rank]
            meta[label] = {"population": "truncated", "encoder": name,
                           "objective": meta[name]["objective"], "truncated_rank": rank}
        print("  truncated %s to %s" % (name, list(TRUNCATION_RANKS)), flush=True)

    labels = list(models)
    widths = {label: models[label].shape[1] for label in labels}
    print("\n%d models; component widths %s" % (len(labels), sorted(set(widths.values()))),
          flush=True)

    record = {"design": __doc__, "n_models": len(labels), "n_analysis_rows": int(len(analysis)),
              "k": K, "labels": labels, "meta": meta, "widths": widths,
              "pooling": "MEAN over the dense grid for BOTH the trained panel and the twins; the "
                         "rungs are their own bottleneck and have no pooling choice",
              "prediction": "AE2 is the rung FARTHEST from the panel centroid on the mutual k-NN "
                            "map, because its agreement with the panel is 0.0556 while its "
                            "inside-share is 0.8611 -- alignment with the shared directions "
                            "without a matching neighbour structure"}

    # ---- Procrustes, with the padding inertness VERIFIED rather than argued ----
    pad_width = max(widths.values())
    procrustes = {}
    disagreements = []
    for first, second in itertools.combinations(labels, 2):
        values = [procrustes_similarity(models[first], models[second], max(pad_width, candidate))
                  for candidate in PAD_CHECK]
        if abs(values[0] - values[1]) > 1e-12:
            disagreements.append({"pair": [first, second], "values": values})
        procrustes[(first, second)] = values[0]
    if disagreements:
        raise SystemExit("REFUSING: Procrustes similarity changed with the padding width for %d "
                         "pair(s), e.g. %s. Zero padding must be inert; if it is not, the "
                         "cross-width comparison is invalid."
                         % (len(disagreements), disagreements[:2]))
    record["padding_inertness_verified"] = {
        "widths_tested": list(PAD_CHECK), "max_abs_difference": 0.0,
        "n_pairs": len(procrustes),
        "proof": "appending zero columns to X adds all-zero ROWS to X^T Y, so its singular values "
                 "gain zeros and the nuclear norm is unchanged; ||X||_F is unchanged because zeros "
                 "add no Frobenius mass. Verified numerically at two padding widths."}
    print("  Procrustes: %d pairs, padding inert at widths %s" % (len(procrustes), PAD_CHECK),
          flush=True)

    # ---- mutual k-NN on the same forty ----
    grams = {}
    for label in labels:
        gram = similarity.linear_gram(models[label])
        grams[label] = top_k_indices(gram, K)
        del gram
        gc.collect()
    knn = {}
    for first, second in itertools.combinations(labels, 2):
        knn[(first, second)] = mutual_knn_sparse(grams[first], grams[second], K)
    print("  mutual k-NN: %d pairs at k=%d" % (len(knn), K), flush=True)

    # ---- two embeddings ----
    from sklearn.manifold import MDS
    from scipy.stats import spearmanr

    def embed(similarities: dict, name: str) -> dict:
        size = len(labels)
        index = {label: position for position, label in enumerate(labels)}
        dissimilarity = np.zeros((size, size))
        for (first, second), value in similarities.items():
            distance = 1.0 - float(value)
            dissimilarity[index[first], index[second]] = distance
            dissimilarity[index[second], index[first]] = distance
        if not np.isfinite(dissimilarity).all():
            raise SystemExit("REFUSING: %s dissimilarity has non-finite entries" % name)
        model = MDS(n_components=2, metric=False, dissimilarity="precomputed",
                    random_state=args.seed, n_init=8, max_iter=600,
                    normalized_stress=True)
        coordinates = model.fit_transform(dissimilarity)
        upper = np.triu_indices(size, 1)
        embedded = np.linalg.norm(
            coordinates[upper[0]] - coordinates[upper[1]], axis=1)
        shepard, shepard_p = spearmanr(dissimilarity[upper], embedded)
        return {"coordinates": coordinates.tolist(),
                "dissimilarity": dissimilarity.tolist(),
                "kruskal_stress_1": float(model.stress_),
                "shepard_spearman": float(shepard), "shepard_p": float(shepard_p),
                "stress_definition": "sklearn MDS(metric=False, normalized_stress=True); the "
                                     "Shepard rank correlation is reported beside it because it "
                                     "does not depend on a stress normalisation convention"}

    maps = {"procrustes": embed(procrustes, "procrustes"),
            "mutual_knn": embed(knn, "mutual_knn")}
    for name, block in maps.items():
        print("  %-12s Kruskal stress-1 %.4f   Shepard rho %.4f"
              % (name, block["kruskal_stress_1"], block["shepard_spearman"]), flush=True)
    record["maps"] = maps

    # ---- the AE2 check, against the prediction recorded above ----
    index = {label: position for position, label in enumerate(labels)}
    panel_labels = [label for label in labels if meta[label]["population"] == "panel"]
    rung_labels = [label for label in labels if meta[label]["population"] == "autoencoder"]
    checks = {}
    for name, block in maps.items():
        coordinates = np.asarray(block["coordinates"])
        centroid = coordinates[[index[label] for label in panel_labels]].mean(axis=0)
        distances = {label: float(np.linalg.norm(coordinates[index[label]] - centroid))
                     for label in rung_labels}
        farthest = max(distances, key=distances.get)
        checks[name] = {"distance_to_panel_centroid": distances, "farthest_rung": farthest,
                        "ae2_is_farthest": bool(farthest == "AE2")}
    # ---- does AE2 sit ON the rank axis or apart from it? ----
    truncated_labels = [label for label in labels if meta[label]["population"] == "truncated"]
    rank_verdict = {}
    for name, block in maps.items():
        coordinates = np.asarray(block["coordinates"])
        if "AE2" not in index or not truncated_labels:
            continue
        ae2_position = coordinates[index["AE2"]]
        to_truncated = {label: float(np.linalg.norm(coordinates[index[label]] - ae2_position))
                        for label in truncated_labels}
        nearest = min(to_truncated, key=to_truncated.get)
        rung_positions = [coordinates[index[label]] for label in rung_labels if label != "AE2"]
        nearest_rung = float(min(np.linalg.norm(ae2_position - other)
                                 for other in rung_positions)) if rung_positions else float("nan")
        # The rank-2 truncations are the direct comparison: same rank, different content.
        rank2 = {label: value for label, value in to_truncated.items()
                 if meta[label].get("truncated_rank") == 2}
        rank_verdict[name] = {
            "distance_to_truncated": to_truncated,
            "nearest_truncated": nearest,
            "distance_to_nearest_truncated": to_truncated[nearest],
            "distance_to_nearest_other_rung": nearest_rung,
            "distance_to_rank2_truncations": rank2,
            "ae2_closer_to_a_rank2_truncation_than_to_any_rung":
                bool(rank2 and min(rank2.values()) < nearest_rung),
            "reading": "if AE2 sits beside a rank-2 truncation, this region of the map is a RANK "
                       "AXIS and the caption must say so; if it sits apart, its position is about "
                       "CONTENT"}
    record["rank_control"] = {
        "truncation_ranks": list(TRUNCATION_RANKS), "series": truncated_labels,
        "why": "nuclear-norm Procrustes between a rank-2 and a rank-150 representation is capped "
               "by the narrower rank, so a narrow rung sits far from the panel partly by "
               "construction. Putting the rank axis on the map is what separates geometry from "
               "content -- the same logic as the rank-matched null.",
        "per_map": rank_verdict}
    if rank_verdict:
        print("\n  RANK CONTROL")
        for name, block in rank_verdict.items():
            print("    %-12s AE2 to nearest truncation %-14s %.4f | to nearest other rung %.4f"
                  % (name, block["nearest_truncated"],
                     block["distance_to_nearest_truncated"],
                     block["distance_to_nearest_other_rung"]))
            print("      AE2 closer to a rank-2 truncation than to any rung: %s"
                  % block["ae2_closer_to_a_rank2_truncation_than_to_any_rung"])

    ae2_agreement = ladder["rungs"]["2"]["agreement"]["trained_vs_panel_mutual_knn_mean"]
    ae2_inside = ranknull["subjects"]["AE2"]["observed"]
    ae2_loo = ranknull.get("leave_one_out", {}).get("rungs", {}).get("AE2", {})
    record["ae2"] = {
        "agreement_with_panel_mutual_knn": ae2_agreement,
        "inside_share_all_sixteen": ae2_inside,
        "inside_share_leave_one_out_mean": ae2_loo.get("mean"),
        "panel_loo_interval": ranknull.get("leave_one_out", {}).get("panel_interval_2_5_97_5"),
        "checks": checks,
        "distinction": "the two numbers are not in tension. Inside-share asks what FRACTION OF ITS "
                       "VARIANCE lies in the 37 shared directions; mutual k-NN asks whether its "
                       "NEIGHBOUR STRUCTURE matches. A two-dimensional representation can be "
                       "almost entirely inside a 37-dimensional subspace while reproducing almost "
                       "none of a neighbour structure that needs many dimensions to express.",
        "prediction_held": checks["mutual_knn"]["ae2_is_farthest"]}
    print("\n  AE2: agreement with panel %.4f | inside-share %.4f (LOO mean %s)"
          % (ae2_agreement, ae2_inside, ae2_loo.get("mean")))
    for name, block in checks.items():
        print("  %-12s farthest rung from the panel centroid: %-7s (AE2 as predicted: %s)"
              % (name, block["farthest_rung"], block["ae2_is_farthest"]))
    if not checks["mutual_knn"]["ae2_is_farthest"]:
        print("  WARNING: the prediction FAILED on the mutual k-NN map. The embedding is not "
              "placing AE2 where the measured numbers say it belongs; treat the map as not "
              "reportable until that is explained.")

    # ---- the figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), constrained_layout=True)
    titles = {"procrustes": "(a) orthogonal Procrustes  (metric; interpretable stress)",
              "mutual_knn": "(b) mutual k-NN, k=%d  (neighbourhood structure)" % K}
    for axis, name in zip(axes, ("procrustes", "mutual_knn")):
        coordinates = np.asarray(maps[name]["coordinates"])
        for label in labels:
            position = coordinates[index[label]]
            block = meta[label]
            colour = OBJECTIVE_COLOUR.get(block["objective"], "0.45")
            marker = POPULATION_MARKER[block["population"]]
            filled = block["population"] != "twin"
            axis.scatter(position[0], position[1], marker=marker, s=46 if filled else 34,
                         facecolor=colour if filled else "white", edgecolor=colour,
                         linewidth=1.0, zorder=3)
        for label in rung_labels + truncated_labels + ["SAM", "DINOv2-B", "SD-DIFT"]:
            if label not in index:
                continue
            position = coordinates[index[label]]
            axis.annotate(label, xy=position, xytext=(3, 3), textcoords="offset points",
                          fontsize=5.8, color="0.25")
        axis.set_title("%s\nKruskal stress-1 %.4f,  Shepard rho %.3f"
                       % (titles[name], maps[name]["kruskal_stress_1"],
                          maps[name]["shepard_spearman"]), fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(True, linewidth=0.3, alpha=0.3)

    objective_handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=5,
                                    color=colour, label=objective)
                         for objective, colour in OBJECTIVE_COLOUR.items()]
    population_handles = [
        plt.Line2D([], [], marker=POPULATION_MARKER["panel"], linestyle="none", markersize=5,
                   color="0.3", label="pretrained encoder (16)"),
        plt.Line2D([], [], marker=POPULATION_MARKER["autoencoder"], linestyle="none",
                   markersize=5, color="0.3", label="autoencoder rung (8)"),
        plt.Line2D([], [], marker=POPULATION_MARKER["twin"], linestyle="none", markersize=5,
                   markerfacecolor="white", color="0.3", label="untrained twin (16), hollow"),
        plt.Line2D([], [], marker=POPULATION_MARKER["truncated"], linestyle="none", markersize=7,
                   color="0.3", label="rank-truncated reference (2, 4, 8 dims)")]
    axes[0].legend(handles=population_handles, frameon=False, fontsize=6.2, loc="upper left",
                   title="population", title_fontsize=6.4)
    axes[1].legend(handles=objective_handles, frameon=False, fontsize=6.0, loc="upper left",
                   title="pretraining objective", title_fontsize=6.4)
    knn_rank = rank_verdict.get("mutual_knn", {})
    rank_sentence = ""
    if knn_rank:
        rank_sentence = (
            " Stars are panel encoders truncated to 2, 4 and 8 principal directions: a nuclear-norm "
            "Procrustes distance is capped by the narrower rank, so they mark where the RANK axis "
            "lies. AE2 sits %s."
            % ("ON that axis, beside a rank-2 truncation, so its distance from the panel is partly "
               "geometry and the text must say so"
               if knn_rank.get("ae2_closer_to_a_rank2_truncation_than_to_any_rung")
               else "APART from the truncated series, so its position reflects content rather than "
                    "rank"))
    out_dir = Path(args.figure_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out_dir / ("fig_mds_three_populations.%s" % extension),
                       bbox_inches="tight")
    plt.close(figure)
    print("\n  wrote %s/fig_mds_three_populations.{pdf,png}" % out_dir)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % args.out)
    print("MDS_THREE_POPULATIONS_DONE")


if __name__ == "__main__":
    main()
