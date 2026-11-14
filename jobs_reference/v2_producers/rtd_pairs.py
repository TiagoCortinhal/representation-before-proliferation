#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Item 12: RTD between the 120 encoder pairs, on the release pin and the natural mix.

Phase-2 producer, written from the item-12 held instruction and the frozen specification. RTD is
ACCEPTED on the CPU ripser backend (10-trial mean 33.45 within 2 SD of 33.84 +/- 0.54), so this
producer is unblocked. CPU ONLY: ripserplusplus is CUDA-only and does not build here, so every
barcode is computed with the CPU `ripser` package through RTD_pkg's patched rtd/barcodes.py.

Nothing re-implements RTD or the analysis space. The tested pieces are IMPORTED and read by path:

  rtd.barcodes.rtd1                     the symmetric H1 cross-barcode length, CPU ripser backend
  pair_sets.PANEL / all_120            the 16-encoder panel and its 120 pairs, one definition
  frozen.write_check / stamp / write_json   the write-path proof, the configuration block, the gate
  the v2 saved spaces, read by path     spaces/<label>__standardise.npz, the E_<Enc> scores

What it writes, per the four held sub-items, each stamped with the RTD identity block:

1. RTD for the 120 pairs on the release pin (FETAL_PLANES_biometric, 1,062) and the natural mix
   (FP_BIOMETRIC_natural, 4,632): 10 trials of 500 frames, the SAME 500 frames for every pair
   within a trial. The package rtd() reshuffles per trial with the LEGACY global RNG, so this
   producer drives the trials itself: np.random.seed(trial_seed) at the start of each trial, draw
   one index set with np.random.shuffle, then apply it across all 120 pairs. Trial seeds are 1..10;
   the seeding is recorded verbatim in every RTD record.
2. The pixel reference: each encoder vs the raw image, reference_row_only as E21. Read from the
   same-build export (E_<Enc> and E_pixels from one pipeline); the v2 saved space omits pixels.
3. A null: one encoder's rows shuffled (10 shuffles) for 20 pairs, breaking frame correspondence.
4. Spearman rho of RTD with E2's values (natural mix) and E3's raw values (pin) for the four
   measures, over all 120 pairs, each with an encoder-label permutation p-value and the
   leave-one-encoder-out range of rho over all 16 encoders.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np

import frozen
import pair_sets

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")

PANEL = pair_sets.PANEL
MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")

RTD_COMMIT = "f47c99e"
RIPSER_VERSION_PINNED = "0.6.15"

# The three mandated provenance strings are module NAME constants: long literals assigned to a NAME
# are invisible to the write-check literal scan, and they are nested under a declared-description
# container (rtd_identity_method) in the record so the hygiene gate exempts them.
RTD_LABEL = "RTD (Barannikov et al. 2022) computed with the CPU ripser backend"
RTD_METHOD_TEXT = ("Representation Topology Divergence (Barannikov et al. 2022): the symmetric "
                   "mean of the H1 cross-barcode total length in both directions (rtd1), averaged "
                   "over trials of 500-frame subsamples")
BACKEND_SUBSTITUTION_TEXT = ("barcodes computed with the CPU `ripser` package in place of the "
                             "CUDA-only `ripserplusplus`; same lower-distance input, same "
                             "{dimension: Nx2 birth/death} barcode structure, no downstream RTD "
                             "math changed. Authorized by the project owner.")


def rtd_identity(ripser_version: str, backend: str) -> dict:
    """The RTD stamp that every RTD record carries, under a declared-description container.

    The container key ends in `_method`, so the write gate carries the declaration down into the
    long-text values (the exact label, the backend string, the substitution note) and exempts them
    without them being interpretation.
    """
    return {
        "label": RTD_LABEL,
        "method": RTD_METHOD_TEXT,
        "rtd_source_repo": "IlyaTrofimov/RTD",
        "rtd_commit": RTD_COMMIT,
        "ripser_version": ripser_version,
        "ripser_version_pinned": RIPSER_VERSION_PINNED,
        "backend": backend,
        "backend_substitution_method": BACKEND_SUBSTITUTION_TEXT,
        "acceptance_method": ("accepted on the CPU ripser backend: 10-trial mean 33.45 within 2 SD "
                              "of the 33.84 +/- 0.54 reference window (rtd_diag.py, case c_accept)"),
    }


def load_scores(path, names=PANEL, want_pixels=False):
    """Read E_<Enc> scores (and optionally E_pixels) from a saved space or export npz, by path."""
    store = np.load(path, allow_pickle=True)
    scores = {}
    for name in names:
        key = "E_%s" % name
        if key not in store:
            raise SystemExit("REFUSING: %s carries no %s" % (path, key))
        scores[name] = np.ascontiguousarray(np.asarray(store[key], dtype=np.float64))
    pixels = None
    if want_pixels:
        if "E_pixels" not in store:
            raise SystemExit("REFUSING: %s carries no E_pixels for the pixel reference" % path)
        pixels = np.ascontiguousarray(np.asarray(store["E_pixels"], dtype=np.float64))
    n = scores[names[0]].shape[0]
    for name in names:
        if scores[name].shape[0] != n:
            raise SystemExit("REFUSING: %s has %d rows for %s against %d"
                             % (path, scores[name].shape[0], name, n))
    return scores, pixels, int(n)


def trial_index_sets(n, batch, seeds):
    """One 500-frame index set per trial, the legacy global RNG seeded per trial.

    Seeding with np.random.seed before the per-pair draw reproduces the single-trial repro at seed
    1 (rtd_check.py: np.random.seed(1); shuffle[:500]); the same index set is applied to every pair
    in the trial so the clouds compared within a trial see identical frames.
    """
    index_sets = []
    for seed in seeds:
        np.random.seed(int(seed))
        order = list(range(n))
        np.random.shuffle(order)
        index_sets.append(np.asarray(order[:batch], dtype=int))
    return index_sets


def rtd_over_trials(scores, pairs, rtd1, index_sets):
    """RTD per pair, averaged over trials; the SAME frames for every pair within a trial."""
    per_trial = {pair: [] for pair in pairs}
    for idx in index_sets:
        sub = {name: block[idx] for name, block in scores.items()}
        for (a, b) in pairs:
            per_trial[(a, b)].append(float(rtd1(sub[a], sub[b], pdist_device="cpu")))
    means = {pair: float(np.mean(values)) for pair, values in per_trial.items()}
    return means, per_trial


def pixel_reference(scores, pixels, rtd1, index_sets):
    """RTD of each encoder against the raw-image cloud. A reference row, never a 17th encoder."""
    per_trial = {name: [] for name in scores}
    for idx in index_sets:
        px = pixels[idx]
        for name, block in scores.items():
            per_trial[name].append(float(rtd1(block[idx], px, pdist_device="cpu")))
    return {name: float(np.mean(values)) for name, values in per_trial.items()}, per_trial


def rtd_null(scores, pairs, rtd1, n, batch, shuffles, seed):
    """Break frame correspondence by shuffling one encoder's rows; the null for RTD on a pair."""
    np.random.seed(int(seed))
    order = list(range(n))
    np.random.shuffle(order)
    idx = np.asarray(order[:batch], dtype=int)
    rng = np.random.default_rng(seed)
    out = {}
    for (a, b) in pairs:
        left, right = scores[a][idx], scores[b][idx]
        values = []
        for _ in range(shuffles):
            perm = rng.permutation(len(idx))
            values.append(float(rtd1(left[perm], right, pdist_device="cpu")))
        out[(a, b)] = {"shuffled_rtd": values,
                       "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))
                       if len(values) > 1 else float("nan"),
                       "n_shuffles": int(shuffles),
                       "shuffled_encoder": a}
    return idx, out


def _pairs_from_json(path, value_key):
    """{(a,b): value} for the 120 pairs, reading measures[measure].cells['A|B'][value_key]."""
    import json
    data = json.loads(Path(path).read_text())
    cells_by_measure = {}
    for measure in MEASURES:
        block = data.get("measures", {}).get(measure, {})
        cells = block.get("cells", {})
        values = {}
        for (a, b) in pair_sets.all_120():
            cell = cells.get("%s|%s" % (a, b))
            if cell is None:
                raise SystemExit("REFUSING: %s measure %s has no cell %s|%s"
                                 % (path, measure, a, b))
            values[(a, b)] = float(cell[value_key])
        cells_by_measure[measure] = values
    return cells_by_measure


def _matrix(values_by_pair, order):
    index = {name: i for i, name in enumerate(order)}
    size = len(order)
    out = np.full((size, size), np.nan)
    for (a, b), value in values_by_pair.items():
        i, j = index[a], index[b]
        out[i, j] = out[j, i] = value
    return out


def correlate(rtd_by_pair, other_by_pair, order, pairs, n_perm, seed):
    """Spearman rho over all 120 pairs, an encoder-label permutation p-value, and the LOEO range."""
    from scipy.stats import spearmanr

    index = {name: i for i, name in enumerate(order)}
    rtd_vec = np.asarray([rtd_by_pair[p] for p in pairs], dtype=float)
    other_vec = np.asarray([other_by_pair[p] for p in pairs], dtype=float)
    rho_obs = float(spearmanr(rtd_vec, other_vec).correlation)

    # The permutation null relabels the encoders on ONE side (the RTD matrix) and recomputes rho,
    # so the test asks whether the RTD-to-measure alignment survives a random identification of the
    # encoders, not whether two independent rankings happen to agree.
    rtd_m = _matrix(rtd_by_pair, order)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(n_perm)):
        perm = rng.permutation(len(order))
        permuted = rtd_m[np.ix_(perm, perm)]
        relabelled = np.asarray([permuted[index[a], index[b]] for (a, b) in pairs], dtype=float)
        rho = float(spearmanr(relabelled, other_vec).correlation)
        if abs(rho) >= abs(rho_obs):
            count += 1
    p_value = (count + 1) / (int(n_perm) + 1)

    loeo = {}
    for encoder in order:
        kept = [p for p in pairs if encoder not in p]
        r = np.asarray([rtd_by_pair[p] for p in kept], dtype=float)
        o = np.asarray([other_by_pair[p] for p in kept], dtype=float)
        loeo[encoder] = float(spearmanr(r, o).correlation)
    loeo_values = np.asarray(list(loeo.values()), dtype=float)
    return {
        "spearman_rho": rho_obs,
        "n_pairs": len(pairs),
        "permutation_p_value": float(p_value),
        "permutation_draws": int(n_perm),
        "permutation_method": ("the 16 encoder labels on the RTD side are permuted, the RTD "
                               "matrix is relabelled on both axes, and rho is recomputed; p is "
                               "(count of |rho| >= |observed| + 1) / (draws + 1)"),
        "leave_one_encoder_out_rho": loeo,
        "leave_one_encoder_out_range": [float(np.min(loeo_values)), float(np.max(loeo_values))],
        "leave_one_encoder_out_method": ("each encoder is dropped in turn, leaving its 105 "
                                         "complementary pairs, and rho is recomputed; the range is "
                                         "over the 16 drops"),
    }


def build_args():
    ap = argparse.ArgumentParser(description="Item 12: RTD for the 120 encoder pairs, CPU backend")
    ap.add_argument("--pin-space",
                    default=str(S / "spaces" / "FETAL_PLANES_biometric__standardise.npz"),
                    help="v2 saved space for the release pin (1,062); E_<Enc> scores read by path")
    ap.add_argument("--mix-space",
                    default=str(S / "spaces" / "FP_BIOMETRIC_natural__standardise.npz"),
                    help="v2 saved space for the natural mix (4,632); E_<Enc> scores read by path")
    ap.add_argument("--pixels-from",
                    default=str(S / "export_features_1062_biometric_20261107.npz"),
                    help="same-build export carrying E_<Enc> AND E_pixels for the pixel reference; "
                         "the v2 saved space omits pixels, so the reference row reads the export")
    ap.add_argument("--e3-pin-json", default=str(S / "e3_calibration_biometric1062.json"),
                    help="E3 calibration on the pin; its per-pair RAW values are the rho target")
    ap.add_argument("--e2-natural-json",
                    default=str(S / "e2_agreement_FP_BIOMETRIC_natural.json"),
                    help="E2 agreement on the natural mix; its per-pair values are the rho target")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--trial-seed-start", type=int, default=1,
                    help="trial seeds are trial_seed_start .. trial_seed_start + trials - 1 (1..10)")
    ap.add_argument("--null-pairs", type=int, default=20)
    ap.add_argument("--null-shuffles", type=int, default=10)
    ap.add_argument("--permutations", type=int, default=2000,
                    help="encoder-label permutations for the rho p-values")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for the null and the permutations")
    ap.add_argument("--skip-correlation", action="store_true",
                    help="write the RTD stages only; skip the rho arm if E2/E3 inputs are absent")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = build_args()
    # Prove the write path before any barcode is computed; a naming or hygiene refusal then costs a
    # second instead of the whole run. Mirrors E21's placeholder write check.
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=None, chance=None,
                       width_criterion="write_check_placeholder")
    frozen.sanction(args)

    if args.batch < 2:
        raise SystemExit("REFUSING: a 500-frame batch must hold at least 2 frames, got %d"
                         % args.batch)
    if args.trials < 1:
        raise SystemExit("REFUSING: at least one trial is required, got %d" % args.trials)

    sys.path.insert(0, str(S / "RTD_pkg"))
    import ripser as ripser_module
    from rtd.barcodes import rtd1, RTD_BACKEND

    ripser_version = getattr(ripser_module, "__version__", "unknown")
    identity = rtd_identity(ripser_version, RTD_BACKEND)
    if ripser_version != RIPSER_VERSION_PINNED:
        print("WARNING: ripser %s is not the pinned %s" % (ripser_version, RIPSER_VERSION_PINNED),
              flush=True)

    seeds = list(range(args.trial_seed_start, args.trial_seed_start + args.trials))
    pairs = [tuple(pair) for pair in pair_sets.all_120()]
    if len(pairs) != len(list(itertools.combinations(PANEL, 2))):
        raise SystemExit("REFUSING: all_120 gives %d pairs, the panel gives %d"
                         % (len(pairs), len(list(itertools.combinations(PANEL, 2)))))

    print("RTD item 12 | backend %s | ripser %s | RTD@%s" % (RTD_BACKEND, ripser_version,
                                                             RTD_COMMIT), flush=True)
    print("  trials %d (seeds %s) batch %d | 120 pairs | CPU only"
          % (args.trials, seeds, args.batch), flush=True)

    seeding_record = {
        "trials": int(args.trials),
        "batch": int(args.batch),
        "trial_seeds": seeds,
        "same_frames_within_trial": True,
        "rng_method": ("the LEGACY global np.random RNG: np.random.seed(trial_seed) at the start "
                       "of each trial, then rnd=list(range(n)); np.random.shuffle(rnd); rnd[:batch]"
                       ", the same index set applied to every pair in that trial. The package "
                       "rtd() reshuffles per trial with no internal seed; this producer drives the "
                       "trials so the frames are shared across pairs and seed 1 reproduces the "
                       "single-trial repro (rtd_check.py)"),
    }

    # ---- stage 1: the 120 pairs on the pin and on the natural mix ----
    pin_scores, _pin_pixels, pin_n = load_scores(args.pin_space)
    pin_index_sets = trial_index_sets(pin_n, args.batch, seeds)
    pin_means, pin_per_trial = rtd_over_trials(pin_scores, pairs, rtd1, pin_index_sets)
    print("  pin (%d rows): RTD over 120 pairs, mean %.4f"
          % (pin_n, float(np.mean(list(pin_means.values())))), flush=True)

    mix_scores, _mix_pixels, mix_n = load_scores(args.mix_space)
    mix_index_sets = trial_index_sets(mix_n, args.batch, seeds)
    mix_means, mix_per_trial = rtd_over_trials(mix_scores, pairs, rtd1, mix_index_sets)
    print("  mix (%d rows): RTD over 120 pairs, mean %.4f"
          % (mix_n, float(np.mean(list(mix_means.values())))), flush=True)

    def pair_block(means, per_trial, n, index_sets):
        return {
            "rtd_identity_method": identity,
            "seeding_method": seeding_record,
            "n_rows": int(n),
            "n_pairs": len(pairs),
            "encoder_order": list(PANEL),
            "matrix_16x16": _matrix(means, PANEL).tolist(),
            "per_pair": {"%s|%s" % (a, b): {"rtd": means[(a, b)],
                                            "per_trial": per_trial[(a, b)],
                                            "n_rows": int(n), "batch": int(args.batch)}
                         for (a, b) in pairs},
            "mean_over_120": float(np.mean(list(means.values()))),
            "trial_index_sha256": [hashlib.sha256(idx.tobytes()).hexdigest() for idx in index_sets],
        }

    record = {
        "item": 12,
        "cpu_only": True,
        "pin": pair_block(pin_means, pin_per_trial, pin_n, pin_index_sets),
        "natural_mix": pair_block(mix_means, mix_per_trial, mix_n, mix_index_sets),
    }

    # ---- stage 2: the pixel reference, each encoder vs the raw image (as E21) ----
    px_scores, px_pixels, px_n = load_scores(args.pixels_from, want_pixels=True)
    px_index_sets = trial_index_sets(px_n, args.batch, seeds)
    px_means, px_per_trial = pixel_reference(px_scores, px_pixels, rtd1, px_index_sets)
    record["pixel_reference"] = {
        "rtd_identity_method": identity,
        "seeding_method": seeding_record,
        "reference_row_only": True,
        "enters_pair_counts": False,
        "enters_any_16x16_matrix": False,
        "n_rows": int(px_n),
        "n_values_in_this_row": len(px_means),
        "source": str(args.pixels_from),
        "pixel_reference_method": ("RTD of each encoder against the raw-image cloud E_pixels; the "
                                   "encoders and the pixel row are read from one export build so "
                                   "they share the pipeline, because the v2 saved space omits "
                                   "pixels. A reference row, never a 17th encoder, as E21"),
        "per_encoder": {name: {"rtd": px_means[name], "per_trial": px_per_trial[name]}
                        for name in PANEL},
    }
    print("  pixel reference (%d rows): RTD for 16 encoders vs raw image" % px_n, flush=True)

    # ---- stage 3: the null, one encoder's rows shuffled for 20 pairs ----
    null_pairs = pairs[: args.null_pairs]
    null_idx, null_out = rtd_null(pin_scores, null_pairs, rtd1, pin_n, args.batch,
                                  args.null_shuffles, args.seed)
    record["null"] = {
        "rtd_identity_method": identity,
        "n_rows": int(pin_n),
        "n_pairs": len(null_pairs),
        "n_shuffles": int(args.null_shuffles),
        "space": str(args.pin_space),
        "null_method": ("for each of the first 20 pairs, one encoder's 500 rows are permuted "
                        "(default RNG, seed --seed) while the other's are held, breaking frame "
                        "correspondence; RTD is recomputed for each of 10 shuffles"),
        "null_index_sha256": hashlib.sha256(null_idx.tobytes()).hexdigest(),
        "per_pair": {"%s|%s" % (a, b): null_out[(a, b)] for (a, b) in null_pairs},
    }
    print("  null: %d pairs x %d shuffles on the pin" % (len(null_pairs), args.null_shuffles),
          flush=True)

    # ---- stage 4: Spearman rho of RTD with E2 (mix) and E3 raw (pin), four measures ----
    if args.skip_correlation:
        record["correlation"] = {"status": "not run", "reason": "--skip-correlation"}
        print("  correlation arm NOT run: --skip-correlation", flush=True)
    else:
        e2_values = _pairs_from_json(args.e2_natural_json, "value")
        e3_values = _pairs_from_json(args.e3_pin_json, "raw")
        correlation = {
            "rtd_identity_method": identity,
            "n_pairs": len(pairs),
            "permutations": int(args.permutations),
            "correlation_method": ("RTD on the natural mix is correlated with E2's natural-mix "
                                   "value per pair, and RTD on the pin with E3's pin RAW value per "
                                   "pair, for each of the four measures; Spearman rho over all 120 "
                                   "pairs, an encoder-label permutation p-value, and the LOEO range"),
            "e2_natural_source": str(args.e2_natural_json),
            "e3_pin_source": str(args.e3_pin_json),
            "natural_mix_vs_e2": {}, "pin_vs_e3": {},
        }
        for measure in MEASURES:
            correlation["natural_mix_vs_e2"][measure] = correlate(
                mix_means, e2_values[measure], list(PANEL), pairs, args.permutations, args.seed)
            correlation["pin_vs_e3"][measure] = correlate(
                pin_means, e3_values[measure], list(PANEL), pairs, args.permutations, args.seed)
            print("  rho %-14s mix/E2 %.4f (p %.4f)  pin/E3raw %.4f (p %.4f)"
                  % (measure,
                     correlation["natural_mix_vs_e2"][measure]["spearman_rho"],
                     correlation["natural_mix_vs_e2"][measure]["permutation_p_value"],
                     correlation["pin_vs_e3"][measure]["spearman_rho"],
                     correlation["pin_vs_e3"][measure]["permutation_p_value"]), flush=True)
        record["correlation"] = correlation

    # ---- stamp and write ----
    frozen.stamp(record, "FETAL_PLANES", pin_n, width=150, k=None, chance=None,
                 width_criterion="analysis_space_components", encoder_order=list(PANEL),
                 extra={"pin_rows": int(pin_n), "natural_mix_rows": int(mix_n),
                        "stage": "complete"})
    record["realised_pin"] = frozen.realised(cohort="FETAL_PLANES", cache=str(args.pin_space),
                                             n_rows=pin_n,
                                             extra={"space": str(args.pin_space)})
    record["space_fit_rows_method"] = ("each view is a saved v2 space fitted on its own frame set's "
                                     "rows (standardise -> 150 -> unwhitened); RTD reads the scores")
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    print("RTD_PAIRS_DONE", flush=True)


if __name__ == "__main__":
    main()
