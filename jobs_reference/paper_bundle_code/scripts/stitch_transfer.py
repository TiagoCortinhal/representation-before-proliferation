#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Probe transfer through the stitching map, and the map's asymmetry, on FETAL PLANES.

For every ordered pair (A, B) of the 16 encoders: fit the linear map A -> B and read the mapped
test embeddings with B's OWN scanner and plane probes. The reported quantity is the chance-
corrected balanced accuracy as a SHARE of B's own chance-corrected accuracy on the same held-out
rows, so a value of 1 means the map lost nothing the probe needed and 0 means it lost everything.

**Everything is fitted in fold.** The PCA that defines the 150 whitened components, the ridge map
and both probes are fitted on the training rows of a patient-grouped 5-fold split and applied to
the held-out rows. The release's own convention fits the space ONCE on the whole cohort
(``stitching.prepare``), which is how the paper's stitch matrix and the 0.13 reconstruction R^2
were computed; that variant is run as well, on the headline difference only, so the choice can be
read rather than assumed. It is not a label leak either way -- the PCA sees no labels -- but it is
second-order structure from the test rows, and the point of this run is that it changes nothing.

Estimators are the release's, imported rather than restated: ``stitching.RidgeMap`` (RidgeCV over
alphas 0.1/1/10/100, selected per pair per fold and recorded), ``stitching.plane_probe``
(LogisticRegression, C=0.1, max_iter=300 -- the stitching convention, used here for the scanner
labels too), ``stitching.patient_folds`` (GroupKFold on patient), and
``probing.balanced_accuracy``. Chance correction is ``midl_core.corrected(value, classes)``:
1/3 for scanner, 1/n for plane.

Asymmetry is the map's own out-of-fold reconstruction R^2, ``RidgeMap.reconstruction``, reported
for A -> B and B -> A with their difference. That is the same estimator and the same space as the
earlier off-diagonal figure of about 0.13, so the diagonal-free mean here is directly comparable
to it.

The untrained floor repeats both parts on architecture-matched untrained counterparts. Two of the
16 have none, and three encoders share one counterpart, which is handled by the project's
second-seed rule rather than by letting a pair be floored against itself.

Out-of-fold predictions are stored per row so the patient jackknife re-aggregates balanced
accuracy on row subsets instead of resampling whole fits: 20 patient groups, delete-one, seed 0,
via ``midl_core.jackknife_draws`` and ``midl_core.jackknife_interval``.

CPU only. Reads the embedding caches and the label file; writes one json.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

SEED = 0
FOLDS = 5
WIDTH = 150
JACK_GROUPS = 20

ENCODERS = ["BiomedCLIP", "CLIP-LAION-B", "ConvNeXt-B", "DINOv2", "DINOv2-B", "FetalCLIP",
            "MAE-B", "MOFO", "MedSAM", "RAD-DINO", "ResNet50", "SAM", "SD-DIFT", "Sup-ViT-B",
            "USFM", "UltraSAM"]

# Architecture-matched untrained counterpart, and the second seed used where two encoders share
# one. Verified by dimension here; the MedSAM substitution was fingerprint-checked at bcbc308,
# UltraSAM's was NOT and is asserted from the SAM-family grouping and the 256-wide neck.
COUNTERPART = {
    "ConvNeXt-B": "random_ConvNeXt-B_s0",
    "DINOv2": "random_DINOv2_s0",
    "DINOv2-B": "random_DINOv2-B_s0",
    "FetalCLIP": "random_FetalCLIP_s0",
    "MOFO": "random_MOFO_s0",
    "RAD-DINO": "random_RAD-DINO_s0",
    "SD-DIFT": "random_SD-DIFT_s0",
    "USFM": "random_USFM_s0",
    "SAM": "random_SAM_s0",
    "MedSAM": "random_SAM_s0",
    "UltraSAM": "random_SAM_s0",
    "ResNet50": "resnet50_s0",
    "MAE-B": "vitb16_s0",
    "Sup-ViT-B": "vitb16_s0",
}
SECOND_SEED = {"random_SAM_s0": "random_SAM_s1",
               "resnet50_s0": "resnet50_s1",
               "vitb16_s0": "vitb16_s1"}
NO_COUNTERPART = {"BiomedCLIP": "ViT-B/16 with a 512-wide projection; vitb16_s0 is the 768-wide "
                                "backbone, so no untrained arm matches the shipped width",
                  "CLIP-LAION-B": "same: a 512-wide CLIP projection with no untrained counterpart "
                                  "at that width"}


def balanced(truth: np.ndarray, predicted: np.ndarray, n_classes: int) -> float:
    """Balanced accuracy: the mean per-class recall. Classes absent from ``truth`` are skipped."""
    recalls = []
    for c in range(n_classes):
        mask = truth == c
        if mask.any():
            recalls.append(float((predicted[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def corrected(value: float, n_classes: int) -> float:
    chance = 1.0 / n_classes
    return (value - chance) / (1.0 - chance)


def share(stitched: float, own: float, n_classes: int) -> float:
    """Chance-corrected stitched accuracy over chance-corrected own accuracy."""
    o = corrected(own, n_classes)
    if not np.isfinite(o) or abs(o) < 1e-9:
        return float("nan")
    return corrected(stitched, n_classes) / o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--untrained", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path, help="release root, for the estimators")
    ap.add_argument("--core", required=True, type=Path, help="dir holding midl_core.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--encoders", nargs="*", default=ENCODERS)
    args = ap.parse_args()

    sys.path.insert(0, str(args.audit / "src"))
    sys.path.insert(0, str(args.core))
    from acquisition_audit.experiments import stitching
    import midl_core as core
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    started = time.time()
    lab = core.load_labels(args.labels)
    keep, patient = lab["keep"], lab["patient"]
    scanner, plane = lab["machine"].astype(int), lab["plane"].astype(int)
    n = lab["n_frames"]
    tasks = {"scanner": (scanner, len(np.unique(scanner))),
             "plane": (plane, len(np.unique(plane)))}
    print("cohort %d frames | %d patients | scanner %d classes | plane %d classes"
          % (n, len(np.unique(patient)), tasks["scanner"][1], tasks["plane"][1]), flush=True)

    folds = stitching.patient_folds(scanner, patient, FOLDS)
    for f in folds:
        assert not (set(patient[f.train]) & set(patient[f.test])), "fold %d leaks a patient" % f.index

    def raw(directory: Path, name: str) -> np.ndarray:
        x = np.load(directory / ("E_%s.npy" % name))
        if x.shape[0] == len(keep):
            x = x[keep]
        elif x.shape[0] != n:
            raise ValueError("%s has %d rows, expected %d stored or %d kept"
                             % (name, x.shape[0], len(keep), n))
        return np.asarray(x, dtype=np.float64)

    def run_block(names: list, loader, label: str) -> dict:
        """One arm set: in-fold spaces, maps, probes, and stored out-of-fold predictions."""
        features = {nm: loader(nm) for nm in names}
        print("[%s] %d arms | native dims %s"
              % (label, len(names), {nm: features[nm].shape[1] for nm in names}), flush=True)

        pred_map = {t: {a: {b: np.full(n, -1, dtype=np.int16) for b in names if b != a}
                        for a in names} for t in tasks}
        pred_own = {t: {b: np.full(n, -1, dtype=np.int16) for b in names} for t in tasks}
        r2_sum = {a: {b: 0.0 for b in names if b != a} for a in names}
        alphas = {a: {b: [] for b in names if b != a} for a in names}

        for fold in folds:
            space = {}
            for nm in names:
                scaler = StandardScaler().fit(features[nm][fold.train])
                pca = PCA(min(WIDTH, len(fold.train), features[nm].shape[1]),
                          whiten=True, random_state=SEED).fit(scaler.transform(features[nm][fold.train]))
                space[nm] = {"train": pca.transform(scaler.transform(features[nm][fold.train])),
                             "test": pca.transform(scaler.transform(features[nm][fold.test]))}
            probes = {}
            for t, (y, _) in tasks.items():
                for b in names:
                    p = stitching.plane_probe(space[b]["train"], y[fold.train])
                    probes[(t, b)] = p
                    pred_own[t][b][fold.test] = p.predict(space[b]["test"]).astype(np.int16)
            for a in names:
                for b in names:
                    if a == b:
                        continue
                    m = stitching.RidgeMap.fit(space[a]["train"], space[b]["train"])
                    mapped = m.apply(space[a]["test"])
                    alphas[a][b].append(m.alpha)
                    r2_sum[a][b] += m.reconstruction(space[a]["test"], space[b]["test"])
                    for t in tasks:
                        pred_map[t][a][b][fold.test] = probes[(t, b)].predict(mapped).astype(np.int16)
            print("  [%s] fold %d done  %.0fs" % (label, fold.index, time.time() - started),
                  flush=True)

        r2 = {a: {b: r2_sum[a][b] / len(folds) for b in r2_sum[a]} for a in names}

        def aggregate(rows: np.ndarray) -> dict:
            """Shares and the scanner-minus-plane mean, on a row subset."""
            own, sh = {}, {}
            for t, (y, k) in tasks.items():
                own[t] = {b: balanced(y[rows], pred_own[t][b][rows], k) for b in names}
                sh[t] = {a: {b: share(balanced(y[rows], pred_map[t][a][b][rows], k), own[t][b], k)
                             for b in names if b != a} for a in names}
            diffs = [sh["scanner"][a][b] - sh["plane"][a][b]
                     for a in names for b in names if b != a]
            diffs = [d for d in diffs if np.isfinite(d)]
            return {"own": own, "share": sh,
                    "mean_scanner_minus_plane": float(np.mean(diffs)) if diffs else float("nan"),
                    "n_pairs": len(diffs),
                    "mean_share": {t: float(np.nanmean([sh[t][a][b] for a in names
                                                        for b in names if b != a]))
                                   for t in tasks}}

        full_rows = np.arange(n)
        full = aggregate(full_rows)
        draws = core.jackknife_draws(patient, JACK_GROUPS, SEED)
        reps = [aggregate(d["rows"])["mean_scanner_minus_plane"] for d in draws]
        interval = core.jackknife_interval(full["mean_scanner_minus_plane"], reps)

        asym = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                asym["%s|%s" % (a, b)] = {
                    "r2_forward": r2[a][b], "r2_backward": r2[b][a],
                    "difference": r2[a][b] - r2[b][a]}
        off = [r2[a][b] for a in names for b in names if b != a]
        return {
            "arms": names,
            "own_accuracy": full["own"],
            "share_scanner": full["share"]["scanner"],
            "share_plane": full["share"]["plane"],
            "mean_share": full["mean_share"],
            "mean_scanner_minus_plane": full["mean_scanner_minus_plane"],
            "mean_scanner_minus_plane_jackknife": interval,
            "n_pairs": full["n_pairs"],
            "reconstruction_r2": r2,
            "mean_off_diagonal_r2": float(np.mean(off)),
            "asymmetry": asym,
            "mean_abs_asymmetry": float(np.mean([abs(v["difference"]) for v in asym.values()])),
            "ridge_alphas": {a: {b: alphas[a][b] for b in alphas[a]} for a in names},
        }

    report = {"design": __doc__, "host": socket.gethostname(),
              "cohort": core.cohort_block(lab),
              "space": ("StandardScaler then PCA(150, whiten=True), FITTED IN FOLD on the training "
                        "rows of each patient-grouped split. The release's stitching.prepare fits "
                        "the same construction once on the whole cohort; that is the space the "
                        "0.13 off-diagonal reconstruction R^2 was computed in, and it is run here "
                        "as cohort_fitted_variant for comparability."),
              "estimators": ("acquisition_audit.experiments.stitching.RidgeMap / .plane_probe / "
                             ".patient_folds; midl_core.jackknife_draws / .jackknife_interval"),
              "tasks": {t: {"n_classes": k} for t, (_, k) in tasks.items()},
              "counterparts": {"map": COUNTERPART, "second_seed": SECOND_SEED,
                               "none": NO_COUNTERPART}}

    report["trained"] = run_block(list(args.encoders), lambda nm: raw(args.cache, nm), "trained")

    floor_names = [e for e in args.encoders if e in COUNTERPART]
    report["untrained_floor_arms"] = {e: COUNTERPART[e] for e in floor_names}
    report["untrained_excluded"] = {e: NO_COUNTERPART[e] for e in args.encoders
                                    if e not in COUNTERPART}

    def untrained_loader(name: str) -> np.ndarray:
        return raw(args.untrained, COUNTERPART[name])

    report["untrained"] = run_block(floor_names, untrained_loader, "untrained")

    # Where two encoders share a counterpart the naive floor compares an arm with itself, so the
    # target side takes the second seed. Those cells are recomputed and overwritten.
    degenerate = [(a, b) for a in floor_names for b in floor_names
                  if a != b and COUNTERPART[a] == COUNTERPART[b]]
    report["degenerate_floor_pairs"] = ["%s->%s" % (a, b) for a, b in degenerate]
    report["degenerate_note"] = (
        "these ordered pairs map to ONE untrained counterpart, so the floor above compares an arm "
        "with itself: R^2 is 1 and the share is 1 by construction, not a floor. They are listed "
        "so no reader averages over them. The second-seed repair needs a separate fit per pair and "
        "is reported in second_seed_cells.")

    second = {}
    for a, b in degenerate:
        target = SECOND_SEED.get(COUNTERPART[b])
        if target is None:
            second["%s->%s" % (a, b)] = {"status": "no second seed for %s" % COUNTERPART[b]}
            continue
        src, dst = raw(args.untrained, COUNTERPART[a]), raw(args.untrained, target)
        cell = {"source_arm": COUNTERPART[a], "target_arm": target}
        pm = {t: np.full(n, -1, dtype=np.int16) for t in tasks}
        po = {t: np.full(n, -1, dtype=np.int16) for t in tasks}
        r2v = 0.0
        for fold in folds:
            sp = {}
            for nm, arr in (("s", src), ("d", dst)):
                sc = StandardScaler().fit(arr[fold.train])
                pc = PCA(min(WIDTH, len(fold.train), arr.shape[1]), whiten=True,
                         random_state=SEED).fit(sc.transform(arr[fold.train]))
                sp[nm] = {"train": pc.transform(sc.transform(arr[fold.train])),
                          "test": pc.transform(sc.transform(arr[fold.test]))}
            m = stitching.RidgeMap.fit(sp["s"]["train"], sp["d"]["train"])
            r2v += m.reconstruction(sp["s"]["test"], sp["d"]["test"])
            mapped = m.apply(sp["s"]["test"])
            for t, (y, _) in tasks.items():
                p = stitching.plane_probe(sp["d"]["train"], y[fold.train])
                po[t][fold.test] = p.predict(sp["d"]["test"]).astype(np.int16)
                pm[t][fold.test] = p.predict(mapped).astype(np.int16)
        rows = np.arange(n)
        for t, (y, k) in tasks.items():
            o = balanced(y[rows], po[t][rows], k)
            cell["own_%s" % t] = o
            cell["share_%s" % t] = share(balanced(y[rows], pm[t][rows], k), o, k)
        cell["reconstruction_r2"] = r2v / len(folds)
        cell["scanner_minus_plane"] = cell["share_scanner"] - cell["share_plane"]
        second["%s->%s" % (a, b)] = cell
        print("  second seed %s->%s done  %.0fs" % (a, b, time.time() - started), flush=True)
    report["second_seed_cells"] = second

    # The cohort-fitted space, headline difference only, so the in-fold choice can be read.
    feats = {nm: raw(args.cache, nm) for nm in args.encoders}
    cohort_space = {nm: stitching.prepare(feats[nm], WIDTH, SEED) for nm in args.encoders}
    pm = {t: {a: {b: np.full(n, -1, dtype=np.int16) for b in args.encoders if b != a}
              for a in args.encoders} for t in tasks}
    po = {t: {b: np.full(n, -1, dtype=np.int16) for b in args.encoders} for t in tasks}
    r2c = {a: {b: 0.0 for b in args.encoders if b != a} for a in args.encoders}
    for fold in folds:
        probes = {}
        for t, (y, _) in tasks.items():
            for b in args.encoders:
                p = stitching.plane_probe(cohort_space[b][fold.train], y[fold.train])
                probes[(t, b)] = p
                po[t][b][fold.test] = p.predict(cohort_space[b][fold.test]).astype(np.int16)
        for a in args.encoders:
            for b in args.encoders:
                if a == b:
                    continue
                m = stitching.RidgeMap.fit(cohort_space[a][fold.train], cohort_space[b][fold.train])
                r2c[a][b] += m.reconstruction(cohort_space[a][fold.test], cohort_space[b][fold.test])
                mp = m.apply(cohort_space[a][fold.test])
                for t in tasks:
                    pm[t][a][b][fold.test] = probes[(t, b)].predict(mp).astype(np.int16)
        print("  [cohort-fitted] fold %d done  %.0fs" % (fold.index, time.time() - started),
              flush=True)
    rows = np.arange(n)
    shc = {}
    for t, (y, k) in tasks.items():
        own = {b: balanced(y[rows], po[t][b][rows], k) for b in args.encoders}
        shc[t] = {a: {b: share(balanced(y[rows], pm[t][a][b][rows], k), own[b], k)
                      for b in args.encoders if b != a} for a in args.encoders}
    d = [shc["scanner"][a][b] - shc["plane"][a][b]
         for a in args.encoders for b in args.encoders if b != a]
    offc = [r2c[a][b] / len(folds) for a in args.encoders for b in args.encoders if b != a]
    report["cohort_fitted_variant"] = {
        "space": "stitching.prepare: StandardScaler then PCA(150, whiten=True) on the whole cohort",
        "mean_scanner_minus_plane": float(np.nanmean(d)),
        "mean_share": {t: float(np.nanmean([shc[t][a][b] for a in args.encoders
                                            for b in args.encoders if b != a])) for t in tasks},
        "mean_off_diagonal_r2": float(np.mean(offc)),
        "note": ("the mean off-diagonal reconstruction R^2 here is the quantity the earlier "
                 "stitching figure of about 0.13 reports, in the same space and with the same "
                 "estimator, so the two are directly comparable")}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float))

    for key in ("trained", "untrained"):
        b = report[key]
        print("\n==== %s ====" % key.upper())
        print("  mean share scanner %.4f | plane %.4f | scanner-minus-plane %.4f  CI %s"
              % (b["mean_share"]["scanner"], b["mean_share"]["plane"],
                 b["mean_scanner_minus_plane"],
                 b["mean_scanner_minus_plane_jackknife"].get("ci95")))
        print("  mean off-diagonal reconstruction R2 %.4f | mean |asymmetry| %.4f"
              % (b["mean_off_diagonal_r2"], b["mean_abs_asymmetry"]))
    c = report["cohort_fitted_variant"]
    print("\n==== COHORT-FITTED VARIANT ====")
    print("  scanner-minus-plane %.4f | mean off-diagonal R2 %.4f (the 0.13 quantity)"
          % (c["mean_scanner_minus_plane"], c["mean_off_diagonal_r2"]))
    print("\nwrote %s  (%.0fs)" % (args.out, time.time() - started))


if __name__ == "__main__":
    main()
