#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The MATCHED specificity control: does AE-vs-panel rise faster than AE-vs-panel-TWINS?

**The question and why the own-twin control cannot answer it.** Each autoencoder's own untrained
twin shares its architecture; the panel does not. So part of any rise the own-twin comparison shows
is a wide autoencoder approaching its own architectural prior -- an advantage the panel comparison
structurally cannot have. The matched comparator is the sixteen UNTRAINED PANEL twins: the panel's
architectural diversity, without its training.

**ROUTE 1, chosen deliberately, with its cost stated.** No pooled FETAL PLANES twin cache exists.
The twins exist only as DENSE maps in `dense_full`, and mean-pooling those is not the pooling the
trained panel used -- for the DINO and ViT families the trained vector is a CLS token, which is not
in the patch grid at all. Pooling only the twins would therefore differ from the trained side in
POOLING as well as in training, and the pooling difference would be attributed to training: the
same class of error as the own-twin control.

So **both sides are mean-pooled from `dense_full`**, one rule throughout. The consequence is
explicit and is the reason this is reported as its own arm: the AE-vs-panel values here are NOT
section 2.1's and must never be spliced into them. The comparator question is about the TREND
across rungs, not the level, so internal consistency is what matters and a sixteen-encoder GPU
re-extraction is not worth buying comparability of absolute values.

**What is reported.** Per rung: AE-vs-panel, AE-vs-panel-twins, and the paired excess with a
bootstrap interval over the sixteen encoders. Then the two TRENDS across rungs, because the
criterion is whether AE-vs-panel rises faster than the matched control -- not whether either rises.
The panel's own internal agreement and the twins' own internal agreement are reported as the two
reference levels.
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
    """Mean over the spatial grid of a dense map, streamed so a 260 GB directory stays feasible.

    AGGREGATION, not interpolation: every output is the average of vectors the encoder actually
    emitted at locations it actually produced. The same rule is applied to the trained and the
    untrained side, which is the whole point of route 1.
    """
    block = np.load(path, mmap_mode="r")
    if block.ndim != 4:
        raise SystemExit("REFUSING: %s has shape %s, expected (frames, rows, cols, dim)"
                         % (path, block.shape))
    out = np.zeros((len(rows), block.shape[3]), dtype=np.float32)
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        out[start:start + batch] = np.asarray(
            block[chunk], dtype=np.float32).mean(axis=(1, 2))
    del block
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--twin-suffix", default="-random_s0")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.matched_floor import MatchedFloor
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
    rungs = sorted(int(k) for k in ladder["rungs"])

    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))
    print("%d rungs %s; %d analysis rows matched" % (len(rungs), rungs, len(analysis)), flush=True)

    # The dense maps are indexed by their own row order, which covers all 12,058 cohort rows.
    dense_rows = np.load(dense / "rows_fp_all.npy", allow_pickle=True)
    if len(dense_rows) != n:
        raise SystemExit("REFUSING: dense maps hold %d rows, cohort has %d"
                         % (len(dense_rows), n))
    wanted = analysis

    similarity = Similarity(config)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    floor = MatchedFloor(config)

    def grams_for(matrix: np.ndarray):
        gram = similarity.linear_gram(matrix)
        return gram, top_k_indices(gram, K), similarity.debiased_hsic(gram, gram)

    def agreement(first, second) -> dict:
        gram_a, knn_a, self_a = first
        gram_b, knn_b, self_b = second
        scale = np.sqrt(self_a * self_b)
        return {"mutual_knn": mutual_knn_sparse(knn_a, knn_b, K),
                "cka": (float(similarity.debiased_hsic(gram_a, gram_b) / scale)
                        if scale > 0 else float("nan"))}

    # ---- both sides mean-pooled by the SAME rule ----
    resolved_twins = {}
    sides = {}
    for side, suffix in (("trained", ""), ("twin", args.twin_suffix)):
        built = {}
        for name in ENCODERS:
            if side == "trained":
                path = dense / ("%s_final.npy" % name)
                if not path.exists():
                    raise SystemExit("REFUSING: %s missing" % path)
            else:
                path = resolve_twin(dense, name)
            resolved_twins[name] = path.name
            pooled = mean_pool(path, wanted)
            built[name] = grams_for(
                builder.build(path.name[:-len("_final.npy")], pooled).unwhitened)
            del pooled
            gc.collect()
        sides[side] = built
        print("  %-8s side mean-pooled and reduced: %d encoders" % (side, len(built)), flush=True)

    pairs = [p for p in itertools.combinations(ENCODERS, 2)
             if floor.table[p[0]] != floor.table[p[1]]]
    record = {"design": __doc__, "n_analysis_rows": int(len(analysis)), "k": K,
              "n_cross_architecture_pairs": len(pairs), "resolved_twins": resolved_twins,
              "pooling": "MEAN over the dense grid, applied identically to the trained and the "
                         "untrained side. Aggregation, not interpolation.",
              "comparability_caveat": "the AE-vs-panel values in this arm are NOT section 2.1's, "
                                      "because 2.1 uses each model's own native pooling (CLS for "
                                      "the ViT families). This arm is internally consistent and "
                                      "answers the TREND question; it must never be spliced into "
                                      "2.1's absolute values.",
              "reference_levels": {}, "rungs": {}}

    for side in ("trained", "twin"):
        values = [agreement(sides[side][a], sides[side][b]) for a, b in pairs]
        record["reference_levels"][side] = {
            "mutual_knn_mean": float(np.mean([v["mutual_knn"] for v in values])),
            "cka_mean": float(np.mean([v["cka"] for v in values]))}
        print("  %-8s internal cross-architecture: mutual k-NN %.6f  CKA %.6f"
              % (side, record["reference_levels"][side]["mutual_knn_mean"],
                 record["reference_levels"][side]["cka_mean"]), flush=True)

    def paired_interval(left: list, right: list, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        stat = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
        picks = rng.integers(0, stat.size, size=(args.draws, stat.size))
        means = stat[picks].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        return {"mean": float(stat.mean()), "ci95": [float(low), float(high)],
                "excludes_zero": bool(low > 0.0 or high < 0.0), "n_pairs": int(stat.size)}

    print("\n  %-8s %12s %12s %14s %24s" % ("rung", "vs panel", "vs twins", "excess", "95% CI"))
    for rung in rungs:
        path = ladder_dir / ("E_AE%d.npy" % rung)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing" % path)
        codes = np.load(path)[analysis]
        rung_gram = grams_for(builder.build("AE%d" % rung, codes).unwhitened)
        entry = {}
        for measure in ("mutual_knn", "cka"):
            trained_values = [agreement(rung_gram, sides["trained"][e])[measure] for e in ENCODERS]
            twin_values = [agreement(rung_gram, sides["twin"][e])[measure] for e in ENCODERS]
            block = paired_interval(trained_values, twin_values, args.seed + 13)
            block["panel_mean"] = float(np.mean(trained_values))
            block["twin_mean"] = float(np.mean(twin_values))
            block["per_encoder_trained"] = trained_values
            block["per_encoder_twin"] = twin_values
            entry[measure] = block
        record["rungs"][str(rung)] = entry
        mk = entry["mutual_knn"]
        print("  %-8d %12.6f %12.6f %14.6f  [%+.6f, %+.6f]%s"
              % (rung, mk["panel_mean"], mk["twin_mean"], mk["mean"],
                 mk["ci95"][0], mk["ci95"][1], "  excl 0" if mk["excludes_zero"] else ""),
              flush=True)
        del codes, rung_gram
        gc.collect()

    # ---- THE CRITERION: does AE-vs-panel rise FASTER than AE-vs-panel-twins? ----
    #
    # Trends, not levels. Both arms may rise; the question is whether the trained panel's rises
    # faster, which is what would make the rise specific to training rather than to the rungs
    # simply becoming more similar to everything as capacity grows.
    ordered = sorted(rungs)
    from scipy.stats import spearmanr
    trends = {}
    for measure in ("mutual_knn", "cka"):
        panel_series = [record["rungs"][str(r)][measure]["panel_mean"] for r in ordered]
        twin_series = [record["rungs"][str(r)][measure]["twin_mean"] for r in ordered]
        excess_series = [record["rungs"][str(r)][measure]["mean"] for r in ordered]
        panel_rho, panel_p = spearmanr(ordered, panel_series)
        twin_rho, twin_p = spearmanr(ordered, twin_series)
        excess_rho, excess_p = spearmanr(ordered, excess_series)
        panel_span = panel_series[-1] - panel_series[0]
        twin_span = twin_series[-1] - twin_series[0]
        trends[measure] = {
            "rungs": ordered, "panel": panel_series, "twins": twin_series,
            "excess": excess_series,
            "panel_spearman": [float(panel_rho), float(panel_p)],
            "twin_spearman": [float(twin_rho), float(twin_p)],
            "excess_spearman": [float(excess_rho), float(excess_p)],
            "panel_span": float(panel_span), "twin_span": float(twin_span),
            "panel_rises_faster": bool(panel_span > twin_span),
            "verdict": ("AE-vs-panel rises FASTER than the matched control (%.6f against %.6f "
                        "across the ladder), so the rise is specific to the trained panel"
                        % (panel_span, twin_span) if panel_span > twin_span else
                        "AE-vs-panel does NOT rise faster than the matched control (%.6f against "
                        "%.6f), so the rise is not specific to training -- the rungs become more "
                        "similar to untrained networks of the same architectural diversity at "
                        "least as fast" % (panel_span, twin_span))}
        print("\n  %s trends across the ladder:" % measure)
        print("    panel  span %+.6f  Spearman %+.4f (p %.4g)"
              % (panel_span, panel_rho, panel_p))
        print("    twins  span %+.6f  Spearman %+.4f (p %.4g)" % (twin_span, twin_rho, twin_p))
        print("    excess span %+.6f  Spearman %+.4f (p %.4g)"
              % (excess_series[-1] - excess_series[0], excess_rho, excess_p))
        print("    %s" % trends[measure]["verdict"])
    record["trends"] = trends

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("POOLED_TWIN_ARM_DONE")


if __name__ == "__main__":
    main()
