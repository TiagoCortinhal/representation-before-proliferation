#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Cross-family against within-family agreement, on all four measures. Mostly a read, not a run.

The architectural objection is that sixteen encoders agree because eleven of them are the same
architecture. The answer is the contrast between pairs that share no architecture family and pairs
that do -- and it has to be answered on the measure the headline uses, not on one of the four.

The registry's coarse reading is the right instrument here precisely because it is coarse: ViT, CNN
and UNet, which puts 13 of 16 in one family and leaves 41 cross-family pairs against 79
within-family. That reading is wrong as a definition of "cross-architecture" -- which is why the
paper reports the 117 independently initialised pairs instead -- but it is exactly what an
architectural control needs, because it asks whether agreement survives when no architecture is
shared at all.

**All four measures come from E2.** `e2_agreement.json` holds the post-swap 16x16 matrix for
debiased CKA, Procrustes, mutual k-NN and CKNNA, on the same 12,058 rows in the same space, each
with its own recorded encoder order; n and k are read from it too. Nothing is recomputed here, so
no value can differ between E2 and this item. The earlier sources were dropped on 7 November:
`cka_spaces.json` stores no encoder order, so a 16x16 read from it cannot be indexed safely;
`f2_heatmap.json` predates E2; and `knn_measures.json` is the 31 October pre-swap artefact whose
SD-DIFT column is stale.

Each measure gets both means, the contrast, the pair counts and an encoder bootstrap on each side,
so "cross-family agrees at least as much" is a statement with an interval rather than a point.
"""

import argparse
import gc
import itertools
import json
import pathlib

import numpy as np

import frozen

import pair_sets
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.encoders import registry
from representation_analysis.space import ReleaseSpace

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
PANEL = pair_sets.PANEL
WIDTH = frozen.axis("analysis_space", "components")
ap = argparse.ArgumentParser()
ap.add_argument("--encoder-replicates", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--contrast-replicates", type=int, default=2000,
                help="draws for the encoder bootstrap on the contrast. The two per-side intervals "
                     "come from independent bootstraps and cannot be subtracted; this one "
                     "resamples the encoder labels ONCE per draw and takes both means inside that "
                     "resample.")
ap.add_argument("--e2", default=str(S / 'e2_agreement.json'),
                help="the E2 record to read the four matrices from; a cohort or frame set has its own")
ap.add_argument("--pairs", choices=("117", "120"), default="117",
                help="117 drops the measured lineage stratum and is the paper's convention; 120 "
                     "keeps it and is reported as a labelled sensitivity. All three lineage pairs "
                     "are within-family; which way they move the contrast is measure-dependent "
                     "and is read from the two records' within-family means, not assumed.")
ap.add_argument("--out", default=str(S / 'arch_contrast.json'))
args = ap.parse_args()
frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                   width_criterion="write_check_placeholder")

config = Config()
config.apply_threads()
coarse = {n: str(getattr(registry.get(n), "architecture", n)) for n in PANEL}
import pair_sets

ALL = [tuple(sorted(p)) for p in itertools.combinations(PANEL, 2)]
LINEAGE = [tuple(sorted(p)) for p in pair_sets.lineage()]
if args.pairs == "117":
    EXCLUDED = LINEAGE
    ALL = [p for p in ALL if p not in set(LINEAGE)]
    if len(ALL) != 117:
        raise SystemExit("REFUSING: dropping the lineage stratum left %d pairs, not 117"
                         % len(ALL))
else:
    EXCLUDED = []
CROSS = [p for p in ALL if coarse[p[0]] != coarse[p[1]]]
WITHIN = [p for p in ALL if coarse[p[0]] == coarse[p[1]]]
LINEAGE_CROSS = [p for p in LINEAGE if coarse[p[0]] != coarse[p[1]]]
import collections as _collections

# the reference family is the modal one, derived rather than named: hardcoding "ViT" would go
# silently wrong if the registry's label for any encoder changed.
MODAL_FAMILY = _collections.Counter(coarse.values()).most_common(1)[0][0]
NON_VIT = sorted(name for name, fam in coarse.items() if fam != MODAL_FAMILY)
CROSS_IS_NON_VIT_TOUCHING = all(p[0] in NON_VIT or p[1] in NON_VIT for p in CROSS)
families = {}
for name, fam in coarse.items():
    families.setdefault(fam, []).append(name)

print("ARCHITECTURAL CONTROL, registry's coarse families", flush=True)
for fam, members in sorted(families.items(), key=lambda kv: -len(kv[1])):
    print("  %-6s %2d encoders: %s" % (fam, len(members), sorted(members)))
print("  %d cross-family pairs, %d within-family, %d total"
      % (len(CROSS), len(WITHIN), len(ALL)), flush=True)
if len(CROSS) + len(WITHIN) != len(ALL):
    raise SystemExit("REFUSING: the two sets do not partition the 120 pairs")

position = {name: index for index, name in enumerate(PANEL)}


def stored(path, *trail):
    node = json.loads(pathlib.Path(path).read_text())
    for key in trail:
        node = node[key]
    matrix = np.asarray(node, dtype=np.float64)
    if matrix.shape != (16, 16):
        raise SystemExit("REFUSING: %s/%s is %s, not 16x16" % (path, trail, matrix.shape))
    return matrix


def order_of(path, *trail):
    """The order the matrix at `trail` is indexed by, read from the SAME node as the matrix.

    The earlier signature took a key and ignored it, searching only the file's top level; a matrix
    stored beside its own order one level down was therefore unreadable, and a wrong order is
    silent rather than loud.
    """
    node = json.loads(pathlib.Path(path).read_text())
    for key in trail:
        node = node[key]
    for candidate in ("panel_order", "encoder_order", "labels_in_seriation_order"):
        if candidate in node:
            return list(node[candidate])
    raise SystemExit("REFUSING: %s/%s records no encoder order, so its matrix cannot be indexed "
                     "safely" % (path, "/".join(str(key) for key in trail)))


def reindex(matrix, order):
    """Map a stored matrix onto PANEL order. A matrix indexed by the wrong order is silent."""
    if list(order) == list(PANEL):
        return matrix
    missing = set(PANEL) - set(order)
    if missing:
        raise SystemExit("REFUSING: stored order lacks %s" % sorted(missing))
    index = [order.index(name) for name in PANEL]
    return matrix[np.ix_(index, index)]


def mean_over(matrix, pairs):
    return float(np.nanmean([matrix[position[a], position[b]] for a, b in pairs]))


def encoder_ci(matrix, pairs, seed):
    members = set(pairs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(args.encoder_replicates):
        picked = rng.integers(0, len(PANEL), len(PANEL))
        got = []
        for x in range(len(picked)):
            for y in range(x + 1, len(picked)):
                i, j = int(picked[x]), int(picked[y])
                if i == j:
                    continue
                key = tuple(sorted((PANEL[i], PANEL[j])))
                if key in members:
                    got.append(matrix[position[key[0]], position[key[1]]])
        draws.append(float(np.nanmean(got)) if got else float("nan"))
    finite = np.asarray([v for v in draws if np.isfinite(v)], dtype=float)
    return ([float(np.nanpercentile(finite, 2.5)), float(np.nanpercentile(finite, 97.5))]
            if finite.size else [float("nan"), float("nan")])


def contrast_ci(matrix, cross_pairs, within_pairs, seed, draws):
    """Encoder bootstrap on cross-mean minus within-mean, both sides from ONE resample per draw."""
    cross_members, within_members = set(cross_pairs), set(within_pairs)
    rng = np.random.default_rng(seed)
    values, cross_counts, within_counts, unusable = [], [], [], 0
    for _ in range(draws):
        picked = rng.integers(0, len(PANEL), len(PANEL))
        got_cross, got_within = [], []
        for x in range(len(picked)):
            for y in range(x + 1, len(picked)):
                i, j = int(picked[x]), int(picked[y])
                if i == j:
                    continue                      # self-pairs carry no information
                key = tuple(sorted((PANEL[i], PANEL[j])))
                cell = matrix[position[key[0]], position[key[1]]]
                if key in cross_members:
                    got_cross.append(cell)
                elif key in within_members:
                    got_within.append(cell)
        if not got_cross or not got_within:
            unusable += 1
            continue
        cross_value, within_value = float(np.nanmean(got_cross)), float(np.nanmean(got_within))
        if not (np.isfinite(cross_value) and np.isfinite(within_value)):
            unusable += 1
            continue
        values.append(cross_value - within_value)
        cross_counts.append(len(got_cross))
        within_counts.append(len(got_within))
    if len(values) < 2:
        return {"draws": int(draws), "replicates_usable": len(values), "interval": None,
                "spans_zero": None,
                "unit_method": "16 encoder labels resampled with replacement; too few usable "
                               "replicates to form an interval"}
    values = np.asarray(values, dtype=float)
    low, high = float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
    return {"draws": int(draws), "replicates_usable": int(len(values)),
            "replicates_unusable": int(unusable),
            "interval": [low, high], "spans_zero": bool(low <= 0.0 <= high),
            "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "share_of_draws_above_zero": float(np.mean(values > 0)),
            "cross_pairs_retained_mean": float(np.mean(cross_counts)),
            "within_pairs_retained_mean": float(np.mean(within_counts)),
            "seed": int(seed),
            "unit_method": "the 16 ENCODER labels are resampled with replacement, self-pairs "
                           "dropped, and both means are taken inside the same resample, so the "
                           "difference keeps the correlation between the two sides"}


MATRICES = {}
E2 = pathlib.Path(args.e2)
"""E2 is the frozen producer of the agreement panel. Its four matrices are on the same 12,058 rows
in the same space, each with its own recorded encoder order, which cka_spaces.json has none of."""
_e2 = json.loads(E2.read_text())
n = int(_e2["n_rows"])
K = int(_e2["k"])
print("reading all four measures from %s: n = %d, k = %d, chance %.5f"
      % (E2.name, n, K, K / float(n - 1)), flush=True)
for key in ("debiased_cka", "procrustes", "mutual_knn", "cknna"):
    MATRICES[key] = (reindex(stored(E2, "measures", key, "matrix_16x16"),
                             order_of(E2, "measures", key)),
                     "read from e2_agreement.json, measures/%s, post-swap" % key)

record = {"design": __doc__, "n_frames": n, "k": K, "chance": K / float(n - 1),
          "pooling": "native", "space": "standardise -> 150 -> unwhitened",
          "families": {k: sorted(v) for k, v in families.items()},
          "n_cross_family": len(CROSS), "n_within_family": len(WITHIN),
          "pair_set": args.pairs,
          "n_pairs": len(ALL),
          "pair_set_method": ("117: the measured lineage stratum is dropped, which is the pair set "
                              "the rest of the paper uses" if args.pairs == "117"
                              else "120: every pair, including the lineage stratum; SENSITIVITY"),
          "lineage_excluded": ["%s|%s" % (a, b) for a, b in EXCLUDED],
          "lineage_pairs": ["%s|%s" % (a, b) for a, b in LINEAGE],
          "lineage_all_within_family": bool(not LINEAGE_CROSS),
          "lineage_direction_method": "all three lineage pairs are vision transformers, so they "
                                      "fall in the WITHIN-family set, but which way they move the "
                                      "contrast is MEASURE-DEPENDENT: on a measure where they sit "
                                      "below the within-family mean, dropping them raises that "
                                      "mean and the contrast shrinks; where they sit above it, "
                                      "dropping them lowers the mean and the contrast grows. One "
                                      "pair set alone cannot show which; compare this record's "
                                      "within_family mean with the other pair set's",
          "family_sizes": {fam: len(members) for fam, members in sorted(families.items())},
          "modal_family": MODAL_FAMILY,
          "non_modal_family_encoders": NON_VIT,
          "cross_set_is_exactly_non_modal_touching": bool(CROSS_IS_NON_VIT_TOUCHING),
          "cross_set_method": "with %d of 16 encoders outside the %s family, every "
                              "cross-family pair contains at least one of %s; the contrast is "
                              "those pairs against pairs within a family, not architecture in "
                              "isolation" % (len(NON_VIT), MODAL_FAMILY,
                                            ", ".join(NON_VIT)),
          "measures": {}}
print("\nPAIR SET %s | %d pairs | %d cross-family, %d within-family | n %d | k %d | chance %.5f"
      % (args.pairs, len(ALL), len(CROSS), len(WITHIN), n, K, K / float(n - 1)), flush=True)
print("families %s | cross set touches %s: %s"
      % ({fam: len(m) for fam, m in sorted(families.items())}, NON_VIT,
         CROSS_IS_NON_VIT_TOUCHING), flush=True)
print("\n%-16s %11s %11s %10s %22s %-12s %22s %22s"
      % ("measure", "cross-%d" % len(CROSS), "within-%d" % len(WITHIN), "contrast",
         "contrast CI", "verdict", "cross CI", "within CI"))
for name, (matrix, origin) in MATRICES.items():
    cross_mean = mean_over(matrix, CROSS)
    within_mean = mean_over(matrix, WITHIN)
    cross_ci = encoder_ci(matrix, CROSS, args.seed + 1)
    within_ci = encoder_ci(matrix, WITHIN, args.seed + 2)
    contrast = contrast_ci(matrix, CROSS, WITHIN, args.seed + 3, args.contrast_replicates)
    record["measures"][name] = {
        "source": origin, "n": n, "k": K, "chance": K / float(n - 1),
        "cross_family": {"n_pairs": len(CROSS), "mean": cross_mean,
                         "encoder_ci95": cross_ci},
        "within_family": {"n_pairs": len(WITHIN), "mean": within_mean,
                          "encoder_ci95": within_ci},
        "contrast_cross_minus_within": cross_mean - within_mean,
        "contrast_encoder_bootstrap": contrast,
        "contrast_encoder_ci95": contrast["interval"],
        "contrast_spans_zero": contrast["spans_zero"],
        "per_side_intervals_method": "the cross and within intervals above come from two "
                                     "INDEPENDENT bootstraps and must not be subtracted or read "
                                     "against each other; the contrast interval is the one on the "
                                     "difference",
        "cross_at_least_within": bool(cross_mean >= within_mean)}
    print("%-16s %11.6f %11.6f %+10.6f %22s %-12s %22s %22s"
          % (name, cross_mean, within_mean, cross_mean - within_mean,
             ("[%+.4f, %+.4f]" % tuple(contrast["interval"]) if contrast["interval"]
              else "none"),
             ("SPANS ZERO" if contrast["spans_zero"] else "excludes zero"),
             "[%.4f, %.4f]" % tuple(cross_ci), "[%.4f, %.4f]" % tuple(within_ci)))

answered = all(v["cross_at_least_within"] for v in record["measures"].values())
record["architectural_objection_answered"] = answered
record["contrast_excludes_zero_measures"] = sorted(
    name for name, value in record["measures"].items()
    if value["contrast_spans_zero"] is False)
record["contrast_spans_zero_measures"] = sorted(
    name for name, value in record["measures"].items()
    if value["contrast_spans_zero"] is True)
record["rule"] = ("a measure separates the two families only if its contrast interval "
                           "excludes zero; cross_at_least_within is a point comparison and is not "
                           "that test")
record["provenance"] = config.provenance()
_hood = frozen.neighbourhood(n, "mutual_knn")
frozen.stamp(record, "FETAL_PLANES", n,
             width=int(frozen.axis("analysis_space", "components")),
             k=int(_hood["k"]), chance=float(_hood["chance"]),
             width_criterion="analysis_space_components",
             encoder_order=list(PANEL),
             extra={"item": "E5",
                    "pair_set": args.pairs, "n_pairs": len(ALL),
                    "n_cross_family": len(CROSS), "n_within_family": len(WITHIN),
                    "contrast_replicates": args.contrast_replicates})
record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=n,
                                     extra={"item": "E5"})
frozen.write_json(args.out, record)
print("\nwrote %s" % args.out)
print("ARCH_CONTRAST_DONE")
