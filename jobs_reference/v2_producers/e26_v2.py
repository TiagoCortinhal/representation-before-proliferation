#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E26 (corrected, item 2): what the shared subspace contains, two arms, feature-space randoms.

Consensus U = top-d left singular vectors of the concatenated centred panel (GCCA shared space,
d = the crossing). Everything random is now drawn INSIDE the encoder's own 150-component feature
space (item 1 ruling), as orthonormal directions from a seeded Gaussian, 20 draws.

Arm (a), per encoder: that encoder's own features projected onto its OWN canonical directions (the
feature-space directions most aligned with the consensus, orthonormal(F_i^T U), d of them), decoded
with P3's probe and folds; against (i) random d-subspaces in its own 150 components, (ii) its
complement of matched size (150-d), (iii) its full 150-component space (= P3). Reported in two
versions: GCCA fitted on ALL frames (test folds included) and GCCA refitted on TRAINING folds only.

Arm (b): the consensus coordinates U (a combination of all 16 encoders), decoded, against the mean
of the per-encoder full-space accuracies.

Acceptance: a random subspace at size 150 equals the full-space accuracy (P3).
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


def decode(F, labels, fold_of_row, nf, seed=0):
    probe = GroupedProbe(width=None, penalty=0.1, max_iter=2000, seed=seed, svd_solver="full")
    pred = np.empty(len(labels), dtype=object)
    for f in range(nf):
        held = fold_of_row == f
        pred[held] = probe.fit(F[~held], labels[~held]).predict(F[held])
    return float(balanced_accuracy(labels.astype(str), pred.astype(str)))


def consensus_basis(views, d):
    cat = np.concatenate([views[x] for x in PANEL], axis=1)
    c = cat - cat.mean(0, keepdims=True)
    left, sing, _ = np.linalg.svd(c, full_matrices=False)
    return np.ascontiguousarray(left[:, :d])


def canonical(F, U):
    """Feature-space canonical directions of F aligned with consensus U: orthonormal(F^T U)."""
    W, _ = np.linalg.qr(F.T @ U)
    return W[:, :U.shape[1]]


def complement(W, width):
    """Orthonormal complement of W in R^width."""
    full, _ = np.linalg.qr(np.concatenate([W, np.random.default_rng(0).standard_normal(
        (width, width - W.shape[1]))], axis=1))
    return full[:, W.shape[1]:]


def main():
    ap = argparse.ArgumentParser(description="E26 v2")
    ap.add_argument("--frame-list", default=None)
    ap.add_argument("--space", required=True)
    ap.add_argument("--e1", required=True)
    ap.add_argument("--p3", default=None)
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="natural")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    z = np.load(a.space)
    stored = np.load(a.labels, allow_pickle=True)
    if a.frame_list:
        _s, _p, _rows, _pat, _pl = frame_lists.read(a.frame_list)
        keep = np.asarray(_rows, dtype=int); patient = np.asarray(_pat)
        plane = np.array([str(int(c)) for c in np.asarray(_pl)])
    else:
        keep = np.asarray(z["rows"], dtype=int)
        patient = np.asarray(stored["patient"])[keep]
        plane = np.array([str(int(c)) for c in np.asarray(stored["plane"])[keep]])
    n = len(keep); width = int(frozen.axis("analysis_space", "components"))
    folds = fold_assignment(patient, 5, a.seed); fold_of_row = folds.pop("_fold_of_row"); nf = folds["n_folds"]
    d = int(json.loads(Path(a.e1).read_text()).get("majority_crossing"))
    p3 = json.loads(Path(a.p3).read_text()) if a.p3 else None
    anchor = bool(p3 and int(p3.get("n_rows", -1)) == n)
    print("E26 %s n=%d d=%d anchor_applies=%s gcca_on_all_frames_including_test=True"
          % (a.label, n, d, anchor), flush=True)

    config = Config(); config.apply_threads()
    builder = ReleaseSpace(config, width=width, prescale="standardise")
    F = {}
    for name in PANEL:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        F[name] = builder.build(name, block).unwhitened
        del block; gc.collect()

    U_all = consensus_basis(F, d)
    rng = np.random.default_rng(a.seed)
    rand_d = [np.linalg.qr(rng.standard_normal((width, d)))[0] for _ in range(a.random)]
    rand_150 = np.linalg.qr(rng.standard_normal((width, width)))[0]   # for the acceptance

    per_encoder = {}
    anchor_fail = []
    for name in PANEL:
        Fi = F[name]
        W = canonical(Fi, U_all)
        Wc = complement(W, width)
        full = decode(Fi, plane, fold_of_row, nf, a.seed)
        rec = (float(p3["per_encoder"][name]["balanced_accuracy"]) if anchor else None)
        if anchor and abs(full - rec) > 1e-6:
            anchor_fail.append({"encoder": name, "full": full, "p3": rec})
        rand_acc = [decode(Fi @ Q @ Q.T, plane, fold_of_row, nf, a.seed) for Q in rand_d]
        # control: the complement of each RANDOM d-subspace (the other 150-d), same code as the
        # shared-direction complement. These should decode plane well; if they sit at chance too,
        # the complement construction is wrong.
        rand_comp = [decode(Fi @ complement(Q, width) @ complement(Q, width).T, plane,
                            fold_of_row, nf, a.seed) for Q in rand_d]
        acc150 = decode(Fi @ rand_150 @ rand_150.T, plane, fold_of_row, nf, a.seed)
        per_encoder[name] = {
            "canonical_d": decode(Fi @ W @ W.T, plane, fold_of_row, nf, a.seed),
            "complement_150_minus_d": decode(Fi @ Wc @ Wc.T, plane, fold_of_row, nf, a.seed),
            "full_150": full, "p3_full_150": rec,
            "random_d_mean": float(np.mean(rand_acc)), "random_d_p95": float(np.percentile(rand_acc, 95)),
            "random_complement_mean": float(np.mean(rand_comp)),
            "random_complement_min": float(np.min(rand_comp)),
            "random_150_equals_full": acc150, "random_150_minus_full": float(acc150 - full)}
        print("  %-13s canonical %.4f | random_d %.4f | shared-compl %.4f | RANDOM-compl %.4f | full %.4f | r150 %.4f"
              % (name, per_encoder[name]["canonical_d"], per_encoder[name]["random_d_mean"],
                 per_encoder[name]["complement_150_minus_d"], per_encoder[name]["random_complement_mean"],
                 full, acc150), flush=True)
        del Fi, W, Wc; gc.collect()

    # ---- arm (a) train-only refit ----
    per_encoder_trainonly = {}
    for name in PANEL:
        Fi = F[name]
        oof = np.empty(n, dtype=object); oofc = np.empty(n, dtype=object)
        for f in range(nf):
            held = fold_of_row == f
            Utr = consensus_basis({x: F[x][~held] for x in PANEL}, d)
            Wtr, _ = np.linalg.qr(Fi[~held].T @ Utr); Wtr = Wtr[:, :d]
            Wc_tr = complement(Wtr, width)
            probe = GroupedProbe(width=None, penalty=0.1, max_iter=2000, seed=a.seed, svd_solver="full")
            oof[held] = probe.fit(Fi[~held] @ Wtr @ Wtr.T, plane[~held]).predict(Fi[held] @ Wtr @ Wtr.T)
            oofc[held] = probe.fit(Fi[~held] @ Wc_tr @ Wc_tr.T, plane[~held]).predict(Fi[held] @ Wc_tr @ Wc_tr.T)
        per_encoder_trainonly[name] = {"canonical_d": float(balanced_accuracy(plane.astype(str), oof.astype(str))),
                                       "complement_150_minus_d": float(balanced_accuracy(plane.astype(str), oofc.astype(str)))}
        print("  %-13s canonical(train-only) %.4f  complement(train-only) %.4f"
              % (name, per_encoder_trainonly[name]["canonical_d"], per_encoder_trainonly[name]["complement_150_minus_d"]), flush=True)
        del Fi; gc.collect()

    # ---- arm (b) consensus ----
    consensus_acc = decode(U_all, plane, fold_of_row, nf, a.seed)
    mean_full = float(np.mean([per_encoder[x]["full_150"] for x in PANEL]))

    record = {"item": "E26 shared content v2", "cohort": "FETAL_PLANES", "frame_set_label": a.label,
              "n_rows": n, "shared_dim_d": d, "random_subspaces": a.random,
              "gcca_fitted_on_all_frames_including_test_folds": True,
              "method": "arm (a) per encoder: own features onto own canonical directions vs random "
                        "d-subspaces in own 150, complement (150-d), and full 150 (=P3); feature-"
                        "space randoms. arm (b): consensus coordinates vs mean per-encoder full.",
              "arm_a_all_frames": per_encoder,
              "arm_a_train_folds_only": per_encoder_trainonly,
              "arm_b_consensus": {"consensus_plane_acc": consensus_acc,
                                  "mean_per_encoder_full_space_acc": mean_full,
                                  "note_method": "consensus pools all 16 encoders; compared to the "
                                                 "mean of per-encoder full-space accuracies"},
              "anchor_applies": anchor,
              "acceptance_random150_equals_full": (None if anchor_fail else True) if anchor else None,
              "anchor_failures": anchor_fail, "added": "9 Nov 2026"}
    hood = frozen.neighbourhood(n, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n, width=150, k=int(hood["k"]), chance=float(hood["chance"]),
                 width_criterion="e26_v2", encoder_order=list(PANEL), extra={"item": "E26"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=n, extra={"item": "E26"})
    frozen.write_json(a.out, record)
    print("E26V2_DONE consensus %.4f vs mean-full %.4f" % (consensus_acc, mean_full), flush=True)


if __name__ == "__main__":
    main()
