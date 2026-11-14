#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E26: what the shared subspace contains, on the pin and the natural mix.

Per encoder, three feature spaces are decoded with P3's probe and patient-grouped folds:
  full     the encoder's 150 unwhitened components (identical to P3; the acceptance baseline);
  shared   those features projected onto E1's top-d shared frame directions U (U U^T F), rank d;
  random   the same projection onto 20 random orthonormal d-dim subspaces (the rank-matched null).
U is the top-d eigenvectors of M = sum_i B_i B_i^T (the GCCA operator), d = E1's majority crossing.
Reported per encoder and space: plane balanced accuracy, scanner balanced accuracy, and top-1
same-patient retrieval. Acceptance: the full-space plane accuracy reproduces P3's per encoder.
"""
from __future__ import annotations
import argparse, gc, json
from pathlib import Path
import numpy as np
import frozen, frame_lists
from probe_pass import fold_assignment
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP","RAD-DINO",
         "ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")


def oof_decode(F, labels, fold_of_row, n_folds, penalty=0.1, max_iter=2000, seed=0):
    probe = GroupedProbe(width=None, penalty=penalty, max_iter=max_iter, seed=seed, svd_solver="full")
    pred = np.empty(len(labels), dtype=object)
    for f in range(n_folds):
        held = fold_of_row == f
        fit = probe.fit(F[~held], labels[~held])
        pred[held] = fit.predict(F[held])
    return float(balanced_accuracy(labels.astype(str), pred.astype(str)))


def retrieval_top1(F, patient):
    # cosine nearest neighbour excluding self; fraction whose NN shares the patient
    X = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    sim = X @ X.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argmax(sim, axis=1)
    return float(np.mean(patient[nn] == patient))


def main():
    ap = argparse.ArgumentParser(description="E26 shared content")
    ap.add_argument("--label", default="pin")
    ap.add_argument("--frame-list", default=None, help="when given, patient/plane/keep come from it (matches P3 folds)")
    ap.add_argument("--space", required=True, help="saved space npz with B_<Enc> bases")
    ap.add_argument("--e1", required=True)
    ap.add_argument("--p3", default=None)
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    z = np.load(a.space); order = [str(x) for x in z["encoder_order"]]
    stored = np.load(a.labels, allow_pickle=True)
    if a.frame_list:
        _s, _p2, _rows, _pat, _pl = frame_lists.read(a.frame_list)
        keep = np.asarray(_rows, dtype=int)
        patient = np.asarray(_pat)
        plane = np.array([str(int(c)) for c in np.asarray(_pl)])
    else:
        keep = np.asarray(z["rows"], dtype=int)
        patient = np.asarray(stored["patient"])[keep]
        plane = np.array([str(int(c)) for c in np.asarray(stored["plane"])[keep]])
    scanner = np.asarray(stored["machine"])[keep].astype(int).astype(str)
    n = len(keep)
    folds = fold_assignment(patient, 5, a.seed); fold_of_row = folds.pop("_fold_of_row")
    nf = folds["n_folds"]
    B = {nm: np.asarray(z["B_%s" % nm], dtype=np.float64) for nm in order}
    e1 = json.loads(Path(a.e1).read_text())
    d = int(e1.get("majority_crossing") or e1.get("above_null_threshold_count"))
    M = np.zeros((n, n))
    for nm in order:
        M += B[nm] @ B[nm].T
    vals, vecs = np.linalg.eigh((M + M.T) / 2.0)
    U = vecs[:, ::-1][:, :d]
    rng = np.random.default_rng(a.seed)
    randoms = []
    for _ in range(a.random):
        Q, _r = np.linalg.qr(rng.standard_normal((n, d)))
        randoms.append(Q)

    config = Config(); config.apply_threads()
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    p3 = json.loads(Path(a.p3).read_text()) if a.p3 else None
    anchor_applies = bool(p3 and int(p3.get("n_rows", -1)) == n)

    per_encoder = {}
    anchor_fail = []
    for name in PANEL:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        F = builder.build(name, block).unwhitened
        del block; gc.collect()
        def proj(Q):
            return Q @ (Q.T @ F)
        Fsh = proj(U)
        full_plane = oof_decode(F, plane, fold_of_row, nf, seed=a.seed)
        rec_plane = (float(p3["per_encoder"][name]["balanced_accuracy"]) if anchor_applies else None)
        if anchor_applies and abs(full_plane - rec_plane) > a.tol:
            anchor_fail.append({"encoder": name, "e26_full": full_plane, "p3": rec_plane})
        rand_plane = [oof_decode(proj(Q), plane, fold_of_row, nf, seed=a.seed) for Q in randoms]
        entry = {
            "full": {"plane_acc": full_plane,
                     "scanner_acc": oof_decode(F, scanner, fold_of_row, nf, seed=a.seed),
                     "retrieval_top1": retrieval_top1(F, patient),
                     "p3_plane_acc": rec_plane,
                     "plane_matches_p3": (None if not anchor_applies else abs(full_plane - rec_plane) <= a.tol)},
            "shared": {"plane_acc": oof_decode(Fsh, plane, fold_of_row, nf, seed=a.seed),
                       "scanner_acc": oof_decode(Fsh, scanner, fold_of_row, nf, seed=a.seed),
                       "retrieval_top1": retrieval_top1(Fsh, patient)},
            "random_dmatched": {"plane_acc_mean": float(np.mean(rand_plane)),
                                "plane_acc_p95": float(np.percentile(rand_plane, 95))}}
        per_encoder[name] = entry
        print("  %-13s full plane %.4f (P3 %s %s) shared %.4f random %.4f"
              % (name, full_plane, ("%.4f" % rec_plane if rec_plane is not None else "n/a"), "OK" if entry["full"]["plane_matches_p3"] else "FAIL",
                 entry["shared"]["plane_acc"], entry["random_dmatched"]["plane_acc_mean"]), flush=True)
        del F, Fsh; gc.collect()

    record = {"item": "E26 shared content", "cohort": "FETAL_PLANES", "frame_set_label": a.label, "n_rows": n,
              "shared_dim_d": d, "random_subspaces": a.random,
              "method": "per encoder, plane/scanner balanced accuracy and top-1 same-patient "
                        "retrieval in the full 150 space (=P3), the top-d shared projection, and "
                        "20 rank-matched random projections; patient-grouped folds",
              "anchor_applies": anchor_applies, "anchor_full_reproduces_p3": (not anchor_fail) if anchor_applies else None, "anchor_failures": anchor_fail,
              "per_encoder": per_encoder, "added": "8 Nov 2026"}
    hood = frozen.neighbourhood(n, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n, width=150, k=int(hood["k"]), chance=float(hood["chance"]),
                 width_criterion="e26_shared_content", encoder_order=list(PANEL), extra={"item": "E26"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=n,
                                         extra={"item": "E26"})
    frozen.write_json(a.out, record)
    print("E26_DONE (anchor %s)" % ("PASS" if not anchor_fail else "FAIL %s" % anchor_fail), flush=True)


if __name__ == "__main__":
    main()
