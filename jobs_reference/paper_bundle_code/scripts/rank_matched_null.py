#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The rank-matched null for inside-share. Gate on the project's strongest claim.

**THE CLAIM UNDER TEST.** A 1.46M-parameter autoencoder with a TWO-dimensional bottleneck has
inside-share 0.8611 against the panel's leave-one-out interval [0.4649, 0.7733]. Widths 2 and 4 are
the narrowest rungs and therefore the most rank-advantaged, so this is exactly where a rank bound
bites hardest. Nothing about width 2 is quotable until this lands.

**WHY THE EXISTING CONTROL CANNOT SETTLE IT -- a defect, not a weakness.** `autoencoder_ladder.py`
draws its control as `qr(normal(size=(n_rows, 37)))`: a random 37-dimensional subspace of the FULL
4,878-dimensional row space. A random 37-of-4878 subspace captures about 37/4878 = 0.0076 of any
fixed object, and the reported control is 0.0065-0.0075 at every single rung -- the number is the
ambient dimension and nothing else. It is rank-matched in DIMENSION and not matched in SPACE, so it
measures nothing about the rank advantage, and the +0.85 margin built on it is uninformative. The
label "rank-matched random orthonormal basis" in that output is wrong and is corrected here.

**WHERE THE RANK ADVANTAGE ACTUALLY LIVES.** Inside-share decomposes as

    inside(X, B) = sum_i sigma_i^2 * ||B^T u_i||^2 / sum_i sigma_i^2

over the SVD `X = U Sigma V^T`. Two things set it: the rung's own spectrum `Sigma`, and the
alignment of its left singular vectors `u_i` with the shared basis `B`. A 2-dimensional object can
sit ENTIRELY inside a 37-dimensional subspace; a 256-dimensional one cannot have more than a
fraction of itself there. So the null must hold the spectrum fixed and randomise only the
orientation -- which is what "compute that rung's inside-share in them using its own spectrum"
means, and it is done here by drawing the SUBSPACE at random and projecting the rung's real matrix,
which is equivalent by rotational symmetry and avoids resynthesising data.

**THE AMBIENT IS THE WHOLE QUESTION, so all three are reported and the right one is named.**

``full_row_space``   random 37-of-4878. What the existing control does. Expected ~0.0076 and nearly
                     the same at every rung, which is why it hides the advantage. Reported only to
                     demonstrate that it is the ambient dimension talking.
``panel_span``       random 37-of-d where d is the rank of the sixteen concatenated views. Fairer,
                     but d is ~2400 so the expectation is still only 37/d and the rung-to-rung
                     SPREAD stays small.
``nested_150``       **THE PRIMARY NULL.** A 150-dimensional ambient built to CONTAIN the true
                     shared basis -- the 37 real directions plus 113 further directions drawn from
                     the panel span -- and the null subspaces are random 37-of-150 within it. This
                     mirrors the real comparison: a single panel encoder's view is 150 components
                     and the 37 shared directions live inside it. Expectation is 37/150 = 0.2467
                     for every rung, but the VARIANCE across draws depends on the rung's effective
                     rank: tight for a 150-wide encoder, wide for a 2-dimensional autoencoder.
                     **That spread IS the rank advantage, and it is the only one of the three in
                     which a narrow rung can reach a high null value by luck.**

So the test is not "is 0.8611 above 0.2467" -- it is whether 0.8611 is above the UPPER TAIL of what
a 2-dimensional object reaches against a random 37-of-150, which is a far higher bar.

**Effective rank is reported per rung** as the participation ratio `(sum sigma^2)^2 / sum sigma^4`.
A rung whose variance is concentrated in two directions is rank-advantaged whatever its nominal
width, so nominal width is not the quantity that governs the bound and the measured one is given.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_RANK = 37
AMBIENT = 150


def inside_share(centred: np.ndarray, basis: np.ndarray, total: float) -> float:
    """Share of a centred representation's variance lying in the span of orthonormal `basis`."""
    if total <= 0:
        return float("nan")
    return float(np.sum((basis.T @ centred) ** 2) / total)


def effective_rank(centred: np.ndarray) -> dict:
    """Participation ratio of the variance spectrum, plus the nominal width.

    `(sum s^2)^2 / sum s^4` is the number of directions that actually carry the variance. It is the
    quantity the rank bound depends on; nominal width is only an upper bound on it.
    """
    singular = np.linalg.svd(centred, compute_uv=False)
    squared = singular ** 2
    denominator = float(np.sum(squared ** 2))
    return {"nominal_width": int(centred.shape[1]),
            "participation_ratio": float(np.sum(squared) ** 2 / denominator)
            if denominator > 0 else float("nan"),
            "top1_variance_share": float(squared[0] / np.sum(squared)) if squared.size else
            float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ladder", required=True, help="ladder JSON; its rungs name the E_AE*.npy")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    n = int(keep.sum())

    ladder = json.loads(Path(args.ladder).read_text())
    ladder_dir = Path(args.ladder).parent
    rungs = sorted(int(k) for k in ladder["rungs"])
    print("ladder %s: %d rungs %s" % (args.ladder, len(rungs), rungs), flush=True)

    # The SAME analysis rows the ladder used. Rebuilt from the same seed and the same rule rather
    # than trusted, and asserted against the count the ladder recorded.
    rng_split = np.random.default_rng(ladder.get("seed", 0) if isinstance(
        ladder.get("seed", 0), int) else 0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))
    print("analysis rows rebuilt and matched: %d" % len(analysis), flush=True)

    from representation_analysis.space import ReleaseSpace
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")

    # ---- the true shared basis, exactly as the ladder builds it ----
    panel_views = {}
    for name in ENCODERS:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))
        rows = block[keep] if len(block) == len(keep) else block
        panel_views[name] = builder.build(name, rows[analysis]).unwhitened
        del block, rows
        gc.collect()
    concatenated = np.concatenate([panel_views[name] for name in ENCODERS], axis=1)
    centred_block = concatenated - concatenated.mean(0, keepdims=True)
    left, singular, _ = np.linalg.svd(centred_block, full_matrices=False)
    shared_basis = np.ascontiguousarray(left[:, :SHARED_RANK])
    panel_rank = int((singular > 1e-10 * singular.max()).sum())
    panel_span = np.ascontiguousarray(left[:, :panel_rank])
    del concatenated, centred_block
    gc.collect()
    print("panel span rank %d; shared basis %d directions" % (panel_rank, SHARED_RANK), flush=True)

    # ---- the nested 150-dimensional ambient, built to CONTAIN the true shared basis ----
    #
    # Without that containment the comparison is unfair in the OTHER direction: the null subspaces
    # would be drawn from a space the real basis does not live in, so the real basis would win for
    # a reason that has nothing to do with the representation.
    if panel_rank < AMBIENT:
        raise SystemExit("REFUSING: panel span rank %d is below the %d-dimensional ambient"
                         % (panel_rank, AMBIENT))
    nested_ambient = np.ascontiguousarray(panel_span[:, :AMBIENT])
    overlap = float(np.sum((nested_ambient.T @ shared_basis) ** 2) / SHARED_RANK)
    if overlap < 0.999:
        raise SystemExit("REFUSING: the nested ambient contains only %.4f of the shared basis; "
                         "the null would be drawn from a space the real basis does not occupy"
                         % overlap)
    print("nested 150-dim ambient contains the shared basis: overlap %.6f" % overlap, flush=True)

    ambients = {"full_row_space": None, "panel_span": panel_span, "nested_150": nested_ambient}
    record = {"design": __doc__, "n_analysis_rows": int(len(analysis)),
              "shared_rank": SHARED_RANK, "panel_span_rank": panel_rank,
              "nested_ambient_dim": AMBIENT, "draws": args.draws,
              "nested_contains_shared_basis": overlap,
              "primary_null": "nested_150",
              "existing_control_defect":
                  "autoencoder_ladder.py draws qr(normal(size=(4878, 37))), a random 37-dimensional "
                  "subspace of the FULL row space. It captures ~37/4878 = 0.0076 of any object and "
                  "reads 0.0065-0.0075 at EVERY rung: the number is the ambient dimension, not a "
                  "rank-matched control. Margins built on it are uninformative and its label "
                  "'rank-matched random orthonormal basis' is wrong.",
              "subjects": {}}

    # ---- the subjects: eight rungs, their untrained twins, and the panel at its own rank ----
    subjects = {}
    for rung in rungs:
        path = ladder_dir / ("E_AE%d.npy" % rung)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing" % path)
        codes = np.load(path)[analysis]
        subjects["AE%d" % rung] = builder.build("AE%d" % rung, codes).unwhitened
        del codes
    for name in ENCODERS:
        subjects["panel:%s" % name] = panel_views[name]

    print("\n%d subjects: %d ladder rungs + %d panel encoders"
          % (len(subjects), len(rungs), len(ENCODERS)), flush=True)

    # ---- the draws are SHARED across subjects, and the work happens in ambient coordinates ----
    #
    # Two identities make this cheap enough to run at full draw count instead of a token one.
    # First, a null subspace does not depend on the subject, so the same draws serve all 26 and the
    # cost falls by 26x. Second, for `basis = ambient @ Q` with Q orthonormal in ambient
    # coordinates,
    #
    #     ||basis^T X||^2 = ||Q^T (ambient^T X)||^2
    #
    # so projecting each subject into the ambient ONCE and reusing that reduces a draw from a
    # 4878 x 2400 x 37 product to 37 x 2400 x width. Drawing the coefficients in the ambient's own
    # coordinates and orthonormalising THERE is also what makes the draw uniform over subspaces of
    # the ambient; orthonormalising in row-space and projecting afterwards would not be.
    rng = np.random.default_rng(args.seed)
    draws = {}
    for ambient_name, ambient in ambients.items():
        dimension = len(analysis) if ambient is None else ambient.shape[1]
        # `full_row_space` is a DEMONSTRATION that the existing control reports its own ambient
        # dimension, not a gate, and 2,000 of its 4,878 x 37 bases would be 2.9 GB held resident
        # for no gain. The two gating ambients keep the full count.
        count = min(args.draws, 200) if ambient_name == "full_row_space" else args.draws
        draws[ambient_name] = [np.linalg.qr(rng.normal(size=(dimension, SHARED_RANK)))[0]
                               for _ in range(count)]
        print("  %-16s %d draws of a random %d-of-%d subspace%s"
              % (ambient_name, count, SHARED_RANK, dimension,
                 "  (demonstration only)" if count != args.draws else ""), flush=True)

    for label, matrix in subjects.items():
        centred = matrix - matrix.mean(0, keepdims=True)
        total = float(np.sum(centred ** 2))
        observed = inside_share(centred, shared_basis, total)
        entry = {"observed": observed, "spectrum": effective_rank(centred), "nulls": {}}
        for ambient_name, ambient in ambients.items():
            projected = centred if ambient is None else ambient.T @ centred
            values = np.array([float(np.sum((q.T @ projected) ** 2) / total)
                               for q in draws[ambient_name]])
            exceed = int(np.sum(values >= observed))
            entry["nulls"][ambient_name] = {
                "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "p99": float(np.percentile(values, 99)),
                "max": float(values.max()),
                "margin_vs_mean": observed - float(values.mean()),
                "margin_vs_p95": observed - float(np.percentile(values, 95)),
                "draws_at_or_above_observed": exceed,
                # +1/+1 so a p-value is never reported as exactly zero from a finite draw count.
                "p_value": float((exceed + 1) / (len(values) + 1)),
                "draws": int(len(values)),
                "beats_p95": bool(observed > float(np.percentile(values, 95)))}
            del projected
        record["subjects"][label] = entry
        null = entry["nulls"]["nested_150"]
        print("  %-18s observed %.4f | nested_150 null mean %.4f p95 %.4f max %.4f | "
              "margin vs p95 %+.4f  p %.4f  eff.rank %.1f"
              % (label, observed, null["mean"], null["p95"], null["max"],
                 null["margin_vs_p95"], null["p_value"],
                 entry["spectrum"]["participation_ratio"]), flush=True)
        del centred
        gc.collect()

    # ---- the verdict, written per rung because the gate is per rung ----
    print("\n================ GATE on the narrow rungs, primary null = nested_150")
    print("  %-10s %10s %10s %10s %10s %8s %10s"
          % ("rung", "observed", "null mean", "null p95", "null max", "p", "verdict"))
    gate = {}
    for rung in rungs:
        label = "AE%d" % rung
        entry = record["subjects"][label]
        null = entry["nulls"]["nested_150"]
        quotable = bool(entry["observed"] > null["p95"] and null["p_value"] < 0.05)
        gate[label] = {"observed": entry["observed"], "null_p95": null["p95"],
                       "p_value": null["p_value"], "quotable": quotable,
                       "participation_ratio": entry["spectrum"]["participation_ratio"]}
        print("  %-10s %10.4f %10.4f %10.4f %10.4f %8.4f %10s"
              % (label, entry["observed"], null["mean"], null["p95"], null["max"],
                 null["p_value"], "QUOTABLE" if quotable else "NOT quotable"))
    record["gate"] = gate

    # ---- THE LAST ASYMMETRY: put the rungs on the panel's own leave-one-out footing ----
    #
    # A panel encoder's inside-share is measured against a basis built from the OTHER FIFTEEN --
    # it cannot contribute to the subspace it is scored in. An autoencoder rung is measured against
    # a basis built from all sixteen, so the rung's basis is strictly richer. The comparison is
    # therefore not quite like for like, and the difference runs in the direction that FLATTERS the
    # rungs: more encoders means a basis more likely to span an arbitrary object.
    #
    # The fix needs no new data. Each rung is scored against each of the sixteen leave-one-out
    # bases, which yields a distribution of sixteen values per rung directly comparable to the
    # panel's own sixteen leave-one-out values. The all-sixteen number is kept beside it so the
    # size of the asymmetry is visible rather than argued.
    print("\n================ leave-one-out bases: the rungs on the panel's own footing")
    loo_bases = {}
    for held in ENCODERS:
        block = np.concatenate([panel_views[name] for name in ENCODERS if name != held], axis=1)
        centred_loo = block - block.mean(0, keepdims=True)
        left_loo, _, _ = np.linalg.svd(centred_loo, full_matrices=False)
        loo_bases[held] = np.ascontiguousarray(left_loo[:, :SHARED_RANK])
        del block, centred_loo, left_loo
        gc.collect()

    loo = {}
    for rung in rungs:
        label = "AE%d" % rung
        centred = subjects[label] - subjects[label].mean(0, keepdims=True)
        total = float(np.sum(centred ** 2))
        values = {held: inside_share(centred, loo_bases[held], total) for held in ENCODERS}
        series = np.array(list(values.values()))
        loo[label] = {
            "per_held_out": values,
            "mean": float(series.mean()), "sd": float(series.std(ddof=1)),
            "range": [float(series.min()), float(series.max())],
            "all_sixteen": record["subjects"][label]["observed"],
            "asymmetry": record["subjects"][label]["observed"] - float(series.mean())}
        print("  %-8s LOO mean %.4f  sd %.4f  range [%.4f, %.4f] | all-16 %.4f | asymmetry %+.4f"
              % (label, loo[label]["mean"], loo[label]["sd"], loo[label]["range"][0],
                 loo[label]["range"][1], loo[label]["all_sixteen"], loo[label]["asymmetry"]),
              flush=True)
        del centred
        gc.collect()

    # The panel's own leave-one-out values, recomputed here on the same rows and the same rank so
    # the two distributions are produced by one code path rather than quoted across two.
    panel_loo = {}
    for held in ENCODERS:
        centred = panel_views[held] - panel_views[held].mean(0, keepdims=True)
        panel_loo[held] = inside_share(centred, loo_bases[held],
                                       float(np.sum(centred ** 2)))
        del centred
    panel_series = np.array(list(panel_loo.values()))
    low, high = np.percentile(panel_series, [2.5, 97.5])
    record["leave_one_out"] = {
        "rungs": loo, "panel": panel_loo,
        "panel_mean": float(panel_series.mean()),
        "panel_interval_2_5_97_5": [float(low), float(high)],
        "panel_range": [float(panel_series.min()), float(panel_series.max())],
        "footing": "every value here is scored against a basis built from FIFTEEN encoders, so the "
                   "rungs and the panel are on identical footing. The all-sixteen number is "
                   "retained per rung and the difference is reported as `asymmetry`.",
        "framing_constraint": "the claim is made against the panel's leave-one-out MEAN and "
                              "INTERVAL, never against the panel maximum -- one panel encoder "
                              "exceeds AE2 and a max-based claim would be false."}
    print("\n  panel LOO (recomputed here): mean %.4f  range [%.4f, %.4f]  2.5-97.5 [%.4f, %.4f]"
          % (panel_series.mean(), panel_series.min(), panel_series.max(), low, high))
    ae2 = loo.get("AE2")
    if ae2:
        above = int(np.sum(panel_series < ae2["mean"]))
        record["leave_one_out"]["ae2_vs_panel"] = {
            "ae2_loo_mean": ae2["mean"], "ae2_loo_range": ae2["range"],
            "panel_encoders_below_ae2_loo_mean": above, "n_panel": len(panel_series),
            "ae2_above_panel_interval": bool(ae2["mean"] > high),
            "verdict": ("AE2's leave-one-out mean %.4f lies ABOVE the panel's leave-one-out "
                        "2.5-97.5 interval [%.4f, %.4f], on identical footing, with %d of %d panel "
                        "encoders below it" % (ae2["mean"], low, high, above, len(panel_series))
                        if ae2["mean"] > high else
                        "AE2's leave-one-out mean %.4f lies INSIDE the panel's leave-one-out "
                        "interval [%.4f, %.4f]; on identical footing the claim weakens to "
                        "indistinguishable" % (ae2["mean"], low, high))}
        print("  %s" % record["leave_one_out"]["ae2_vs_panel"]["verdict"])

    panel_observed = [record["subjects"]["panel:%s" % e]["observed"] for e in ENCODERS]
    panel_p95 = [record["subjects"]["panel:%s" % e]["nulls"]["nested_150"]["p95"]
                 for e in ENCODERS]
    record["panel_summary"] = {
        "observed_mean": float(np.mean(panel_observed)),
        "observed_range": [float(np.min(panel_observed)), float(np.max(panel_observed))],
        "null_p95_mean": float(np.mean(panel_p95)),
        "all_beat_their_p95": bool(all(o > p for o, p in zip(panel_observed, panel_p95)))}
    print("\n  panel at its own rank: observed mean %.4f range [%.4f, %.4f]; null p95 mean %.4f; "
          "all beat their own p95: %s"
          % (record["panel_summary"]["observed_mean"], record["panel_summary"]["observed_range"][0],
             record["panel_summary"]["observed_range"][1],
             record["panel_summary"]["null_p95_mean"],
             record["panel_summary"]["all_beat_their_p95"]))

    narrow = [r for r in rungs if r <= 4]
    narrow_verdict = {("AE%d" % r): gate["AE%d" % r]["quotable"] for r in narrow}
    record["verdict"] = (
        "the narrow rungs SURVIVE the rank-matched null (%s), so the inside-share claim at width 2 "
        "is not a rank artefact and becomes quotable"
        % narrow_verdict if all(narrow_verdict.values()) else
        "at least one narrow rung FAILS the rank-matched null (%s). Inside-share at that width is "
        "not separable from what a low-rank object reaches against a random 37-of-150 by luck, and "
        "the claim must be withdrawn rather than qualified." % narrow_verdict)
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("RANK_MATCHED_NULL_DONE")


if __name__ == "__main__":
    main()
