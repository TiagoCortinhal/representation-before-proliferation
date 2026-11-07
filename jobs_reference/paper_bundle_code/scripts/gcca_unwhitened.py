#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""GCCA recomputed UNWHITENED on all sixteen encoders, against a rank-matched random subspace.

Ruling of 31 Oct: nothing from the archived run is quoted until this lands. Three things were wrong
with it and this script fixes each one explicitly rather than by rewriting the module.

**1. The archived basis is DOUBLY whitened.** `run_gcca_leak.py` builds each view as
`PCA(150, whiten=True)` and `shared_subspace.fit` then re-reduces it with `PCA(50, whiten=True)`
before concatenating and taking left singular vectors. That is a stronger transformation than the
CKA whitened arm, not the same one, and the 31 Oct spectrum result says why it matters: whitening
equalises components, and the untrained-agreement curve showed that for these caches almost all
architecture-induced agreement sits in ONE leading direction while trained agreement builds over the
first ten. Equalising components therefore does not merely rescale the answer, it re-weights which
directions the shared basis is built from.

**2. MOFO was silently dropped.** `names = [n for n in args.encoders if (cache / ...).exists()]` is
an existence FILTER with no refusal, so `rev7_gcca_leak.json` recorded 15 encoders against
`PAPER_AUDIT`'s 16 and printed a count rather than failing. Here a missing cache is a `SystemExit`.
That is the same defect class as a patcher treating "anchor not found" as "already done".

**3. The row set was never shown to match the CKA cohort.** The archived run took labels through
`restricted()`, which drops the catch-all machine bucket; every CKA number on this project uses
`FrameSource.cohort()`. This script computes BOTH masks, reports both counts and their overlap, and
runs on the CKA cohort so the result is comparable with the agreement tables. If the two differ, the
difference is printed rather than absorbed.

Three reduction arms, so the damage is ATTRIBUTED instead of asserted -- the archived construction
is reproduced here as an arm, which is the only way to say how much of any change is the whitening
and how much the second reduction:

``archived_double_whitened``  PCA(150, whiten=True) then PCA(50, whiten=True). The published one.
``single_150``                PCA(150, whiten=False). Reduced once, no whitening, at the width
                              every other cross-model measure on this project uses.
``single_50``                 PCA(50, whiten=False). Reduced once, no whitening, at the width the
                              archived concatenation actually fed the SVD, so the concatenated
                              block is 16x50 as before and only the whitening and the double
                              reduction change.

`single_150` and `single_50` bracket the ruling: "reduced once, not twice, no whitening" fixes the
scheme but not the width, and the two widths change how many columns each encoder contributes to the
shared SVD (2,400 against 800). Reporting both is cheaper than choosing wrong.

**Everything is leak-free, and that is not optional here.** The archived file's whole subject is
that a sample-space basis fitted on all rows has already seen the held-out images. So every stage --
standardiser, per-encoder reducer, shared basis, loadings, probe -- is fitted on the training rows of
each patient-grouped fold, and held-out rows reach shared space only through their own encoder's
loadings. No arm of this script fits anything on a test row.

**The reference is the rank-matched random subspace, not an untrained network.** Per the same
ruling, the architecture-matched floor is no longer a normaliser anywhere. A projection to k
dimensions helps a probe for reasons that have nothing to do with what the encoders agree about, so
every shared number is reported beside random orthonormal loadings of identical shape, fitted on
nothing. The quantity of interest is shared-minus-random, and it is reported with the full-view
accuracy so a reader can see what fraction of decodable structure the shared part carries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
"""registry.PAPER_AUDIT, written out so a missing cache is a refusal and not a shorter tuple."""

ARMS = {
    "archived_double_whitened": {"view": 150, "whiten": True, "second": 50, "second_whiten": True},
    "single_150": {"view": 150, "whiten": False, "second": None, "second_whiten": False},
    "single_50": {"view": 50, "whiten": False, "second": None, "second_whiten": False},
}
SHARED_WIDTHS = (10, 25, 50)
FOLDS = 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}
"""GroupedProbe's declared configuration, carried over so the probe is not a second change."""


def usable(requested: int, rows: int, columns: int) -> int:
    return max(1, min(requested, rows, columns))


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    """Orthonormal basis at the MEASURED rank, not the column count.

    A rank-deficient map otherwise strips more directions than it spans, which is a documented
    source of wrong numbers on this project.
    """
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    rank = int((singular > 1e-10 * singular.max()).sum())
    return basis[:, :rank]


def build_views(features: dict, train: np.ndarray, arm: dict) -> dict:
    """One scaler and one or two reducers per encoder, fitted on TRAIN rows only."""
    fitted = {}
    count = int(train.sum())
    for name, matrix in features.items():
        rows = matrix[train].astype(np.float64)
        scaler = StandardScaler().fit(rows)
        scaled = scaler.transform(rows)
        first = PCA(usable(arm["view"], count, scaled.shape[1]),
                    whiten=arm["whiten"], random_state=0).fit(scaled)
        view = first.transform(scaled)
        second = None
        if arm["second"] is not None:
            second = PCA(usable(arm["second"], view.shape[0], view.shape[1]),
                         whiten=arm["second_whiten"], random_state=0).fit(view)
        fitted[name] = (scaler, first, second)
    return fitted


def project(views: dict, name: str, block: np.ndarray) -> np.ndarray:
    """This encoder's reduced view of these rows, exactly as the shared fit saw it."""
    scaler, first, second = views[name]
    out = first.transform(scaler.transform(block.astype(np.float64)))
    return second.transform(out) if second is not None else out


def probe_ready(block: np.ndarray, scaler=None):
    """Standardised, because the shared columns arrive at a scale an L2 probe underfits.

    Returns the scaler so the TEST rows are transformed by the TRAIN fit and never re-fitted.
    """
    if block.shape[1] == 0:
        return block, None
    if scaler is None:
        scaler = StandardScaler().fit(block)
    return scaler.transform(block), scaler


def score(train_x, train_y, test_x, test_y) -> float:
    model = LogisticRegression(**PROBE).fit(train_x, train_y)
    return float(balanced_accuracy_score(test_y, model.predict(test_x)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, help="fp_emb_notext: the CKA cohort's embeddings")
    ap.add_argument("--labels", required=True, help="fp_emb/fp_labels.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--folds", type=int, default=FOLDS,
                    help="SMOKE ONLY below %d. GroupKFold still splits into %d, this caps how many "
                         "are evaluated, so a 1-fold run trains on 4/5 of the patients and is a "
                         "plumbing check -- never a result." % (FOLDS, FOLDS))
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    cache = Path(args.cache)

    missing = [n for n in ENCODERS if not (cache / ("E_%s.npy" % n)).exists()]
    if missing:
        raise SystemExit(
            "REFUSING: no cache for %s under %s. The archived run FILTERED these out silently and "
            "recorded 15 encoders; this script will not repeat that." % (missing, cache))
    print("all %d encoder caches present" % len(ENCODERS), flush=True)

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)

    # The archived row rule, computed so the two can be compared rather than assumed equal.
    stored = np.load(Path(args.labels), allow_pickle=True)
    machines = [str(name) for name in stored["mach_names"]]
    # `CATCH_ALL = "Other"` in the archive, matched EXACTLY. A substring or a fallback to
    # "keep everything" would be the same silent-not-found-means-fine defect this script exists to
    # remove, so an absent bucket is a refusal.
    if "Other" not in machines:
        raise SystemExit("REFUSING: no 'Other' machine bucket in %s, so the archived restricted() "
                         "rule cannot be reconstructed and the row sets cannot be compared"
                         % machines)
    catch_all = [machines.index("Other")]
    archived = stored["machine"].astype(int) != catch_all[0]
    rows_note = {
        "cka_cohort_rows": int(keep.sum()),
        "archived_restricted_rows": int(archived.sum()),
        "identical": bool(keep.shape == archived.shape and np.array_equal(keep, archived)),
        "in_cka_not_archived": int((keep & ~archived).sum()) if keep.shape == archived.shape else None,
        "in_archived_not_cka": int((archived & ~keep).sum()) if keep.shape == archived.shape else None,
        "catch_all_machine_index": catch_all[0] if catch_all else None,
        "machine_names": machines,
    }
    print("rows: CKA cohort %d, archived restricted() %d, identical %s"
          % (rows_note["cka_cohort_rows"], rows_note["archived_restricted_rows"],
             rows_note["identical"]), flush=True)
    if not rows_note["identical"]:
        print("  ROW SETS DIFFER: +%s only in CKA, +%s only in archived"
              % (rows_note["in_cka_not_archived"], rows_note["in_archived_not_cka"]), flush=True)

    features = {n: np.load(cache / ("E_%s.npy" % n))[keep].astype(np.float32) for n in ENCODERS}
    targets = {"plane": stored["plane"][keep].astype(int),
               "machine": stored["machine"][keep].astype(int)}
    patient = stored["patient"][keep]
    chance = {k: 1.0 / len(np.unique(v)) for k, v in targets.items()}
    print("%d frames, %d patients, chance %s"
          % (keep.sum(), len(np.unique(patient)), {k: round(v, 4) for k, v in chance.items()}),
          flush=True)

    folds = list(GroupKFold(FOLDS).split(np.zeros(len(patient)), groups=patient))[:args.folds]
    if args.folds < FOLDS:
        print("SMOKE: %d of %d folds evaluated -- plumbing only, not a result"
              % (args.folds, FOLDS), flush=True)
    record = {"design": __doc__, "encoders": list(ENCODERS), "rows": rows_note,
              "shared_widths": list(SHARED_WIDTHS), "folds": len(folds),
              "folds_is_smoke": bool(args.folds < FOLDS), "probe": PROBE,
              "chance": chance, "reference": "rank-matched random subspace, NOT an untrained twin",
              "arms": {}}

    for arm_name in args.arms:
        arm = ARMS[arm_name]
        print("\n================ %s  view %s whiten %s second %s"
              % (arm_name, arm["view"], arm["whiten"], arm["second"]), flush=True)
        # accuracies[width][target][kind] -> per-fold list
        acc: dict = {w: {t: {k: [] for k in ("shared", "random", "full")}
                         for t in targets} for w in SHARED_WIDTHS}

        for index, (train_idx, test_idx) in enumerate(folds):
            train = np.zeros(len(patient), dtype=bool)
            train[train_idx] = True
            views = build_views(features, train, arm)

            reduced_train = {n: project(views, n, features[n][train]) for n in ENCODERS}
            reduced_test = {n: project(views, n, features[n][~train]) for n in ENCODERS}
            block_train = np.concatenate([reduced_train[n] for n in ENCODERS], axis=1)
            block_test = np.concatenate([reduced_test[n] for n in ENCODERS], axis=1)

            left, _, _ = np.linalg.svd(block_train, full_matrices=False)

            full_train, full_scaler = probe_ready(block_train)
            full_test, _ = probe_ready(block_test, full_scaler)

            for width in SHARED_WIDTHS:
                take = min(width, left.shape[1])
                basis = left[:, :take]
                loadings = {n: np.linalg.lstsq(reduced_train[n], basis, rcond=None)[0]
                            for n in ENCODERS}
                random = {n: orthonormal(np.random.default_rng(1000 + index).normal(
                    size=(reduced_train[n].shape[1], take))) for n in ENCODERS}

                shared_train = np.mean([reduced_train[n] @ loadings[n] for n in ENCODERS], axis=0)
                shared_test = np.mean([reduced_test[n] @ loadings[n] for n in ENCODERS], axis=0)
                rand_train = np.mean([reduced_train[n] @ random[n] for n in ENCODERS], axis=0)
                rand_test = np.mean([reduced_test[n] @ random[n] for n in ENCODERS], axis=0)

                s_tr, s_sc = probe_ready(shared_train)
                s_te, _ = probe_ready(shared_test, s_sc)
                r_tr, r_sc = probe_ready(rand_train)
                r_te, _ = probe_ready(rand_test, r_sc)

                for target, labels in targets.items():
                    y_tr, y_te = labels[train], labels[~train]
                    acc[width][target]["shared"].append(score(s_tr, y_tr, s_te, y_te))
                    acc[width][target]["random"].append(score(r_tr, y_tr, r_te, y_te))
                    acc[width][target]["full"].append(score(full_train, y_tr, full_test, y_te))
            print("  fold %d done (concat %d columns)" % (index + 1, block_train.shape[1]),
                  flush=True)

        entry = {"view_width": arm["view"], "whiten": arm["whiten"], "second": arm["second"],
                 "widths": {}}
        print("  %-8s %-8s %9s %9s %9s %12s" % ("width", "target", "shared", "random", "full",
                                                "shared-rand"))
        for width in SHARED_WIDTHS:
            entry["widths"][str(width)] = {}
            for target in targets:
                means = {k: float(np.mean(v)) for k, v in acc[width][target].items()}
                sds = {k: float(np.std(v, ddof=1)) for k, v in acc[width][target].items()}
                gain = means["shared"] - means["random"]
                denominator = means["full"] - chance[target]
                entry["widths"][str(width)][target] = {
                    "shared_mean": means["shared"], "shared_sd": sds["shared"],
                    "random_mean": means["random"], "random_sd": sds["random"],
                    "full_mean": means["full"], "full_sd": sds["full"],
                    "shared_minus_random": gain,
                    "share_of_full": (float((means["shared"] - chance[target]) / denominator)
                                      if abs(denominator) > 1e-9 else float("nan")),
                    "per_fold": acc[width][target],
                }
                print("  %-8d %-8s %9.4f %9.4f %9.4f %+12.4f"
                      % (width, target, means["shared"], means["random"], means["full"], gain),
                      flush=True)
        record["arms"][arm_name] = entry

    print("\n================ does the shared subspace beat a rank-matched random one?")
    print("  %-26s %-8s %-8s %12s" % ("arm", "width", "target", "shared-random"))
    for arm_name, entry in record["arms"].items():
        for width, by_target in entry["widths"].items():
            for target, values in by_target.items():
                print("  %-26s %-8s %-8s %+12.4f"
                      % (arm_name, width, target, values["shared_minus_random"]))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("GCCA_UNWHITENED_DONE")


if __name__ == "__main__":
    main()
