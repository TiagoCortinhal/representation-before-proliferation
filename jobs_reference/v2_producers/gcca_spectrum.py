#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The GCCA sharedness spectrum with a permutation null. Derives the shared-subspace dimension.

**The construction.** Each encoder's 150-component view gets an orthonormal column basis `U_i`
(n x 150). The MAXVAR-GCCA operator is the sum of projections

    S = sum_i U_i U_i^T

whose eigenvalues lie in [0, 16]. Dividing by 16 gives a number in [0, 1] that reads directly as
**the fraction of the sixteen encoders sharing that direction**: an eigenvalue of 16 means all
sixteen span it, an eigenvalue of 1 means one does.

**It is computed as a 2,400 x 2,400 problem, not a 12,058 x 12,058 one.** With
`M = [U_1 | ... | U_16]` (n x 2400), `M M^T = S`, so the nonzero eigenvalues of `S` are the squared
singular values of `M`, i.e. the eigenvalues of `M^T M` -- a 2,400 x 2,400 matrix. Forming and
decomposing `S` directly would be O(n^3) at n = 12,058, hours; this is seconds and exact.

**The null permutes the ROW CORRESPONDENCE between views**, which is what destroys sharedness while
preserving each view's own geometry exactly. Every view after the first is independently row-
permuted, so each `U_i` is unchanged as a subspace and only the alignment between views is broken.
The diagonal blocks `U_i^T U_i = I` are invariant under permutation; all the structure is in the
off-diagonal blocks, which is where it should be.

**The derived dimension is the count of directions whose observed sharedness exceeds the null
threshold at that index.** The threshold is the per-index upper quantile of the null spectrum, not a
single global number, because the null spectrum is itself decreasing -- comparing a late observed
eigenvalue against the null's FIRST would be far too lenient.

**What the answer changes.** If the derived dimension is near 50 the inherited constant was lucky
and nothing moves. If it is 12 or 90, the content ranking has been measured at the wrong width and
must be recomputed at the derived one. The width sweep then becomes a robustness check around the
derived width rather than a way of avoiding the choice.

The spectrum is the figure: sharedness against direction index with the null drawn on it. It answers
"do sixteen encoders share a representation, and how much of one" with no normaliser at all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
import frozen

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = frozen.axis("analysis_space", "components")
def spectrum_from_bases(bases: list) -> np.ndarray:
    """Eigenvalues of `sum_i U_i U_i^T`, descending, via the 2400 x 2400 Gram of the concatenation."""
    stacked = np.concatenate(bases, axis=1)
    gram = stacked.T @ stacked
    values = np.linalg.eigvalsh(gram)
    return np.clip(values[::-1], 0.0, None)



def _crossing_margin(values) -> dict:
    """How far the crossing sits from 0.5, and how fast the curve falls there.

    The crossing is a threshold crossing on a nearly flat curve: two routes differing by 3.4e-03
    gave 46 and 47 because the value at the crossing was 6.8e-04 below 0.5. Any quoted crossing
    carries this.
    """
    import numpy as _np

    series = _np.asarray(values, dtype=_np.float64)
    below = series < 0.5
    if not below.any():
        return {"estimable": False,
                "reason": "no index falls below 0.5, so there is no crossing to measure"}
    index = int(_np.argmax(below))
    before = float(series[index - 1]) if index > 0 else None
    after = float(series[index + 1]) if index + 1 < len(series) else None
    slope = None
    if before is not None and after is not None:
        slope = float((before - after) / 2.0)
    elif before is not None:
        slope = float(before - series[index])
    return {"estimable": True, "crossing_index": index,
            "value_at_crossing": float(series[index]),
            "margin_below_half": float(0.5 - series[index]),
            "value_before": before, "value_after": after,
            "local_slope_per_index": slope,
            "indices_within_margin": int(_np.sum(_np.abs(series - 0.5) < abs(0.5 - series[index]))),
            "margin_method": "the distance from 0.5 at the crossing index, with the local slope "
                             "taken as half the difference between the neighbouring indices"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame-list", required=True,
                    help="npz from frame_lists.py: the only route to the frame set")
    ap.add_argument("--cache", default="")
    ap.add_argument("--labels", default="")  # accepted; the frame list carries the labels
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figure-prefix", default=None)
    ap.add_argument("--space-label", default=None,
                    help="read the saved space with this label from space_store instead of "
                         "building one here. The release run always passes it; without it E1 "
                         "keeps its own chain so the preliminary records stay reproducible.")
    ap.add_argument("--space-variant", default="standardise",
                    choices=("covariance", "standardise"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows-from", default=None,
                    help="pinned subsample file, e.g. patient_subsample_20261106.json. The rows "
                         "are READ by digest and never re-derived, so E1's sensitivity check and "
                         "E3's calibration are on the same rows.")
    ap.add_argument("--rows-label", default=None,
                    help="which cohort entry to take from --rows-from")
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    # FRAME LIST is the only route in. The cohort hard-code could not express HC18, which has no
    # builder, and a cohort-specific filter applied to an external cache silently mismatches the
    # rows against the denominators.
    import frame_lists
    spec, _paths, rows, patient, plane = frame_lists.read(args.frame_list)

    subsample_record = None
    if args.rows_from:
        import json as _json
        pinned = _json.loads(Path(args.rows_from).read_text())
        label = args.rows_label or spec["cohort"]
        entry = pinned["cohorts"].get(label)
        if entry is None or not entry.get("subsample"):
            raise SystemExit("E1: %s has no pinned subsample in %s"
                             % (label, args.rows_from))
        take = np.asarray(entry["subsample"], dtype=int)
        import hashlib as _hashlib
        digest = _hashlib.sha256(",".join(str(int(i)) for i in take).encode()).hexdigest()
        if digest != entry["indices_sha256"]:
            raise SystemExit("E1: the pinned subsample does not match its own digest")
        rows = np.asarray(rows, dtype=int)[take]
        patient = np.asarray(patient)[take]
        plane = np.asarray(plane)[take]
        subsample_record = {"source": str(args.rows_from), "label": label,
                            "n_rows": int(len(take)), "indices_sha256": digest,
                            "seed": pinned.get("seed"),
                            "arm_method": entry.get("arm_method")
                            or "SENSITIVITY: one frame per patient, the rows E3 calibrates on",
                            "arm_source": ("the entry's own arm_method"
                                           if entry.get("arm_method") else "E1's default text"),
                            "one_frame_per_patient": entry.get("one_frame_per_patient"),
                            "n_distinct_patient_values":
                                entry.get("n_distinct_patient_values")}
        print("SUBSAMPLE %s: %d rows, digest %s" % (label, len(take), digest[:16]), flush=True)
    cache = Path(args.cache) if args.cache else Path(spec["cache"])
    keep = rows
    n = len(rows)
    # Realised, not the cohort spec's: with --rows-from the spec's patient count, k and chance
    # describe the whole cohort, so a 1,062-row run announced "1670 patients | k 49" while its
    # stamp carried k = 4. The stamp was right; the header was wrong.
    _hood_header = frozen.neighbourhood(n, "mutual_knn")
    _patients_header = (len(set(np.asarray(patient).tolist()))
                        if patient is not None else None)
    print("COHORT %s | %d frames | %s | d/n at 150 = %.4f | k %d | chance %.5f | cache %s"
          % (spec["cohort"], n,
             "%d patients" % _patients_header if _patients_header
             else "NO patient grouping", 150.0 / float(n), int(_hood_header["k"]),
             float(_hood_header["chance"]), cache), flush=True)

    missing = [e for e in ENCODERS if not (cache / ("E_%s.npy" % e)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)

    bases = []
    saved_space = None
    if args.space_label:
        import space_store

        saved_space = space_store.load(args.space_label, args.space_variant)
        if len(saved_space["rows"]) != n:
            raise SystemExit("REFUSING: the saved space holds %d rows and this run has %d"
                             % (len(saved_space["rows"]), n))
        for name in ENCODERS:
            bases.append(np.ascontiguousarray(saved_space["bases"][name]))
        print("read the saved %s space %s: %d rows, bases %s"
              % (args.space_variant, args.space_label, len(saved_space["rows"]),
                 sorted({basis.shape[1] for basis in bases})), flush=True)
    for name in (() if saved_space is not None else ENCODERS):
        block = np.load(cache / ("E_%s.npy" % name))[keep].astype(np.float64)
        scaled = StandardScaler().fit_transform(block)
        reduced = PCA(min(VIEW_WIDTH, scaled.shape[0], scaled.shape[1]),
                      whiten=False, random_state=0).fit_transform(scaled)
        # An ORTHONORMAL basis of the view's column space. The projection operator depends only on
        # the subspace, so the per-encoder scaling of components is irrelevant here -- which is why
        # this spectrum needs no choice between whitened and unwhitened.
        left, _, _ = np.linalg.svd(reduced - reduced.mean(0, keepdims=True),
                                   full_matrices=False)
        bases.append(np.ascontiguousarray(left))
        del block, scaled, reduced, left
    widths = [b.shape[1] for b in bases]
    print("%d encoders, n=%d, basis widths %s, total columns %d"
          % (len(bases), n, sorted(set(widths)), sum(widths)), flush=True)

    observed = spectrum_from_bases(bases)
    sharedness = observed / len(bases)
    print("observed: top 5 sharedness %s" % np.round(sharedness[:5], 4).tolist(), flush=True)

    rng = np.random.default_rng(args.seed)
    null = np.zeros((args.draws, len(observed)))
    for draw in range(args.draws):
        # The FIRST view is left in place and every other is independently row-permuted: only the
        # alignment BETWEEN views is destroyed, each view's own geometry is untouched.
        permuted = [bases[0]] + [basis[rng.permutation(n)] for basis in bases[1:]]
        null[draw] = spectrum_from_bases(permuted)
        if (draw + 1) % 20 == 0:
            print("  null draw %d/%d" % (draw + 1, args.draws), flush=True)
    null_sharedness = null / len(bases)

    threshold = np.quantile(null_sharedness, args.quantile, axis=0)
    above = sharedness > threshold
    # The derived dimension is the length of the LEADING run, not the total count: an isolated
    # later index crossing a decreasing threshold is not part of a shared subspace, and reporting
    # the total would inflate the dimension with scattered crossings.
    leading = int(np.argmin(above)) if not above.all() else int(len(above))
    total_above = int(above.sum())

    record = {"design": __doc__, "n_rows": n, "n_encoders": len(bases),
              "view_width": VIEW_WIDTH, "basis_widths": widths,
              "draws": args.draws, "quantile": args.quantile,
              "sharedness_observed": sharedness.tolist(),
              "sharedness_null_mean": null_sharedness.mean(axis=0).tolist(),
              "sharedness_null_threshold": threshold.tolist(),
              # The MAJORITY CRITERION: the first direction whose sharedness falls below
              # 0.5, i.e. the last direction spanned by at least 8 of the 16 encoders. This is
              # the paper's shared-subspace dimension. It was previously computed only inside
              # the figure branch, as a plot label, and never recorded.
              # Written by the producer from 7 Nov 2026. The five earlier records
              # got this field from a separate patch, so every fresh record --
              # including each whole-patient draw -- lacked it.
              "excess_direction_1": float(sharedness[0]
                                          - null_sharedness.mean(axis=0)[0]),
              "null_mean_exceeds_0.5": bool(
                  float(null_sharedness.mean(axis=0).max()) > 0.5),
              "crossing_margin": _crossing_margin(sharedness),
              "majority_crossing": (int(np.argmax(sharedness < 0.5))
                                    if bool((sharedness < 0.5).any()) else None),
              "majority_crossing_estimable": bool((sharedness < 0.5).any()),
              # A DIFFERENT criterion, named after itself, never reported beside the crossing.
              "above_null_threshold_count": leading,
              # Declared method description: exempt from the allowlist by declaration, and the
              # two criteria are named here so neither number can be read under the other's rule.
              "method": {
                  "majority_crossing_criterion": "first index with sharedness below 0.5, i.e. the "
                                                 "last direction spanned by at least 8 of 16 "
                                                 "encoders",
                  "above_null_threshold_criterion": "length of the leading run of indices whose "
                                                    "sharedness exceeds the permutation-null "
                                                    "threshold",
                  "null": "a free permutation of the rows of 15 of the 16 views at full n, which "
                          "destroys row correspondence between views. Each view's within-view "
                          "structure, including frames clustering by patient, is preserved under "
                          "the null.",
              },
              "n_indices_above_threshold_total": total_above,
              "inherited_constant": 50,
              "normalisation": "eigenvalue / 16 = fraction of the sixteen encoders sharing the "
                               "direction; 1.0 means all sixteen span it",
              "single_50_arm_status": "DROPPED as not comparable: a 50-dim random subspace drawn "
                                      "from a 50-dim view is the whole view under a rotation, so "
                                      "its control is degenerate."}

    print("\n================ sharedness spectrum against the permutation null")
    print("  %-8s %14s %14s %14s %8s" % ("index", "observed", "null mean", "null q%.2f" % args.quantile, "above?"))
    for index in list(range(12)) + [19, 29, 49, 74, 99, 149, 199]:
        if index >= len(sharedness):
            continue
        print("  %-8d %14.6f %14.6f %14.6f %8s"
              % (index + 1, sharedness[index], null_sharedness[:, index].mean(),
                 threshold[index], "yes" if above[index] else "no"))

    print("\n  DERIVED SHARED-SUBSPACE DIMENSION (leading run above the null): %d" % leading)
    print("  indices above the threshold anywhere in the spectrum:            %d" % total_above)
    print("  the inherited constant was:                                      50")
    print("\n  sharedness at the inherited width: index 50 = %.6f (null q = %.6f)"
          % (sharedness[49], threshold[49]))

    if args.figure_prefix:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 8, "figure.dpi": 150,
                             "axes.spines.top": False, "axes.spines.right": False})
        figure, axis = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
        index = np.arange(1, len(sharedness) + 1)
        axis.fill_between(index, null_sharedness.min(axis=0), threshold,
                          color="0.6", alpha=0.35, linewidth=0,
                          label="permutation null (min to q%.2f)" % args.quantile)
        axis.plot(index, null_sharedness.mean(axis=0), color="0.35", linewidth=0.9,
                  linestyle="--", label="null mean")
        axis.plot(index, sharedness, color="#1f4e79", linewidth=1.8, label="observed")
        # THE REPORTING WIDTH IS THE MAJORITY CROSSING, so it is the prominent mark. 37 is the
        # first index whose sharedness falls below 0.5, i.e. the last direction spanned by at least
        # EIGHT of sixteen encoders -- a stated criterion, unlike the inherited 50, whose docstring
        # pointed at an arm named after the width. The normalisation audit reproduced 37 exactly on
        # per-image intensity-normalised features, so it is not an intensity artefact.
        majority = record["majority_crossing"] if False else int(np.argmax(sharedness < 0.5)) if (sharedness < 0.5).any() \
            else int(len(sharedness))
        axis.axvline(majority, color="#1f4e79", linewidth=1.6,
                     label="majority crossing = %d  (sharedness < 0.5, i.e. < 8 of 16)" % majority)
        # The null-derived dimension is kept but DEMOTED: the permutation null is overpowered at
        # this sample size, so it certifies far more directions than a majority of encoders span,
        # and drawing it as the headline would overstate the shared subspace.
        axis.axvline(leading, color="#c0504d", linewidth=1.0, linestyle="--",
                     label="null-derived dimension = %d (overpowered null)" % leading)
        axis.axvline(50, color="0.2", linewidth=0.8, linestyle=":",
                     label="inherited constant = 50 (no recorded criterion)")
        axis.set_xlabel("shared direction index")
        axis.set_ylabel("sharedness (eigenvalue / 16)")
        axis.set_xlim(1, min(300, len(sharedness)))
        axis.set_ylim(0, 1.02)
        axis.grid(True, linewidth=0.3, alpha=0.4)
        axis.legend(frameon=False, fontsize=6.5)
        axis.set_title("How much of a representation do sixteen encoders share?", fontsize=9)
        for extension in ("pdf", "png"):
            figure.savefig("%s_spectrum.%s" % (args.figure_prefix, extension),
                           bbox_inches="tight")
        plt.close(figure)
        record["figure"] = "%s_spectrum.pdf" % args.figure_prefix
        print("\nwrote %s_spectrum.pdf and .png" % args.figure_prefix)

    record["space_fit_rows"] = frozen.space_fit(rows, "the analysis rows")
    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hood = frozen.neighbourhood(n, "mutual_knn")
    realised_threads = []
    try:
        from threadpoolctl import threadpool_info
        realised_threads = [{"user_api": entry.get("user_api"),
                             "prefix": entry.get("prefix"),
                             "num_threads": entry.get("num_threads")}
                            for entry in threadpool_info()]
    except Exception as exc:
        realised_threads = [{"unavailable": type(exc).__name__}]
    configured = int(getattr(getattr(config, "probes", None), "threads", 0) or 0) or None

    record["realised"] = {
        "cohort_from_frame_list": spec["cohort"],
        "rows_loaded": int(n),
        "cache": str(cache),
        "frame_list": str(args.frame_list),
        "k": hood["k"], "k_category": hood["category"], "chance": hood["chance"],
        "components_per_view": int(VIEW_WIDTH),
        "threads_configured": configured,
        "threads_realised": realised_threads,
        "thread_mismatch": bool(configured is not None and any(
            isinstance(entry.get("num_threads"), int) and entry["num_threads"] != configured
            for entry in realised_threads)),
        "subsample": subsample_record,
        "arm": "sensitivity" if subsample_record else "primary",
    }
    frozen.stamp(record, spec["cohort"], int(n),
                 pooling=frozen.axis("pooling", "canonical"),
                 width=int(VIEW_WIDTH), k=hood["k"], chance=hood["chance"],
                 encoder_order=list(ENCODERS),
                 extra={"arm": record["realised"]["arm"],
                        "subsample_sha256": (subsample_record or {}).get("indices_sha256")})
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out)
    print("GCCA_SPECTRUM_DONE")


if __name__ == "__main__":
    main()
