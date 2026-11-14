#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E27-pooled [exploratory]: a shared subspace pooled across cohorts, per plane.

Per plane, equal frames are taken from every cohort that has that plane at the smallest cohort's
count for it (brain: FETAL PLANES, UCL, African, HC18; abdomen and femur: FETAL PLANES, UCL,
African). The sample is patient-disjoint within each cohort (African by its merged groups; HC18 has
one identifier). 20 balanced draws. Counts and per-(plane,cohort) index digests are written first.

Per draw two kinds of fit are built, each its own ReleaseSpace (standardise -> 150 unwhitened):
(a) one shared subspace on the whole pooled set; (b) one per plane pooled across cohorts. For each
fit the per-encoder bases, E1's sharedness spectrum (crossing and direction-1 excess), the shared
directions' per-frame 2-D map coordinates (frame id, cohort, plane, scanner), and -- from the shared
directions with folds grouped by patient within each cohort -- plane accuracy (overall and within
each cohort) and cohort accuracy (within each plane), each against 20 random equal-size subspaces
and the full 150-component space. HC18 is excluded from decoding and kept in the fits and maps.

The pooled bases and coordinates are saved per draw to e27_pooled_draw<NN>.npz for export.
"""
from __future__ import annotations
import argparse, gc, hashlib, json
from pathlib import Path
import numpy as np
import frozen, frame_lists
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace
from sklearn.model_selection import GroupKFold

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP","RAD-DINO",
         "ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
PLANES = {"brain": "0", "abdomen": "1", "femur": "2"}
COHORTS = {
    "FP":   {"cache": D / "fp_emb_notext",     "frames": S / "frame_lists" / "FP_BIOMETRIC_natural.npz"},
    "UCL":  {"cache": D / "ucl_emb_notext_v2",  "frames": S / "frame_lists" / "UCL_BIOMETRIC.npz"},
    "AFR":  {"cache": D / "afr_emb_notext",      "frames": S / "frame_lists" / "AFRICAN_BIOMETRIC_unique.npz"},
    "HC18": {"cache": D / "hc18_emb",            "frames": S / "frame_lists" / "HC18_BIOMETRIC.npz"},
}
PLANE_COHORTS = {"brain": ["FP", "UCL", "AFR", "HC18"], "abdomen": ["FP", "UCL", "AFR"],
                 "femur": ["FP", "UCL", "AFR"]}
DECODE_COHORTS = ["FP", "UCL", "AFR"]   # HC18 excluded from decoding


def load_cohort(name):
    cfg = COHORTS[name]
    spec, paths, rows, patient, plane = frame_lists.read(str(cfg["frames"]))
    rows = np.asarray(rows, dtype=int); patient = np.asarray(patient).astype(str)
    plane = np.asarray(plane).astype(str)
    return {"rows": rows, "patient": patient, "plane": plane}


def disjoint_sample(patient, idx, target, rng):
    pats = list(dict.fromkeys(patient[idx].tolist())); rng.shuffle(pats)
    by = {p: idx[patient[idx] == p] for p in set(pats)}
    chosen, c = [], 0
    for p in pats:
        if c >= target: break
        chosen.append(by[p]); c += len(by[p])
    return np.concatenate(chosen)[:target]


def spectrum_crossing(bases):
    stacked = np.concatenate(bases, axis=1)
    eig = np.clip(np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0, None)
    shared = eig / len(bases)
    # majority crossing: last index whose sharedness exceeds 0.5
    above = np.where(shared > 0.5)[0]
    crossing = int(above.max() + 1) if above.size else 0
    return float(shared[0]), crossing, [float(x) for x in shared[:10]]


def fit_space(pooled_feats):
    config = Config(); config.apply_threads()
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    E, B = {}, {}
    for name in PANEL:
        sp = builder.build(name, pooled_feats[name].astype(np.float64))
        E[name] = sp.unwhitened
        B[name] = sp.whitened if False else _orthonormal(sp.unwhitened)
    return E, B


def _orthonormal(F):
    Q, _r = np.linalg.qr(F)
    return Q[:, :F.shape[1]]


def oof_group(F, labels, groups):
    uniq = np.array(sorted(set(groups.tolist())))
    splits = min(5, len(uniq))
    if splits < 2:
        return float("nan")
    gk = GroupKFold(n_splits=splits)
    probe = GroupedProbe(width=None, penalty=0.1, max_iter=2000, seed=0, svd_solver="full")
    pred = np.empty(len(labels), dtype=object)
    for tr, te in gk.split(F, labels, groups):
        pred[te] = probe.fit(F[tr], labels[tr]).predict(F[te])
    return float(balanced_accuracy(labels.astype(str), pred.astype(str)))


def main():
    ap = argparse.ArgumentParser(description="E27 pooled")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--decode-draws", type=int, default=5,
                    help="draws on which the (heavy) decoding runs; counts/fits/maps run on all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    data = {c: load_cohort(c) for c in COHORTS}
    # matched count per plane = smallest participating cohort's count
    matched = {}
    for pl, code in PLANES.items():
        counts = {c: int(np.sum(data[c]["plane"] == code)) for c in PLANE_COHORTS[pl]}
        matched[pl] = {"count": min(counts.values()), "per_cohort_available": counts}
    print("matched counts: %s" % {pl: matched[pl]["count"] for pl in PLANES}, flush=True)

    # per-encoder native caches per cohort, loaded once
    caches = {}
    for c in COHORTS:
        caches[c] = {nm: np.load(COHORTS[c]["cache"] / ("E_%s.npy" % nm)) for nm in PANEL}

    draws_record = []
    out_dir = Path(a.out).parent
    for dn in range(a.draws):
        rng = np.random.default_rng(a.seed + dn)
        sel = {}  # (plane,cohort) -> absolute cache rows
        digests = {}
        for pl, code in PLANES.items():
            tgt = matched[pl]["count"]
            for c in PLANE_COHORTS[pl]:
                pool = np.flatnonzero(data[c]["plane"] == code)
                take = disjoint_sample(data[c]["patient"], pool, tgt, rng)
                sel[(pl, c)] = take
                digests["%s|%s_sha256" % (pl, c)] = hashlib.sha256(
                    ",".join(map(str, sorted(take.tolist()))).encode()).hexdigest()
        draw_entry = {"draw": dn, "digests_sha256": digests,
                      "counts": {"%s|%s" % (pl, c): len(sel[(pl, c)])
                                 for pl in PLANES for c in PLANE_COHORTS[pl]}}

        do_decode = dn < a.decode_draws
        # ---- whole-pooled fit ----
        order_rows = [(pl, c) for pl in PLANES for c in PLANE_COHORTS[pl]]
        pooled_feats = {}
        meta = {"cohort": [], "plane": [], "cache_row": []}
        for nm in PANEL:
            blocks = []
            for (pl, c) in order_rows:
                blocks.append(caches[c][nm][data[c]["rows"][sel[(pl, c)]]])
            pooled_feats[nm] = np.concatenate(blocks, axis=0)
        pats = []
        for (pl, c) in order_rows:
            k = len(sel[(pl, c)])
            meta["cohort"] += [c] * k
            meta["plane"] += [pl] * k
            meta["cache_row"] += list(map(int, data[c]["rows"][sel[(pl, c)]]))
            pats += ["%s_%s" % (c, p) for p in data[c]["patient"][sel[(pl, c)]]]
        cohort_lab = np.array(meta["cohort"]); plane_lab = np.array(meta["plane"])
        patient_lab = np.array(pats)

        E, B = fit_space(pooled_feats)
        n = E[PANEL[0]].shape[0]
        pooled_n = n
        bases = [B[nm] for nm in PANEL]
        s1, crossing, spec = spectrum_crossing(bases)
        # shared directions + 2d coords
        M = np.zeros((n, n))
        for nm in PANEL:
            M += B[nm] @ B[nm].T
        vals, vecs = np.linalg.eigh((M + M.T) / 2.0)
        U = vecs[:, ::-1][:, :max(crossing, 2)]
        coords2d = U[:, :2]
        fit_rec = {"n": int(n), "e1_direction1_sharedness": s1, "e1_majority_crossing": crossing,
                   "e1_spectrum_top10": spec}

        if do_decode:
            d = max(crossing, 2)
            # consensus shared features for decoding = U (frame coords in shared space)
            Ud = U[:, :d]
            rngd = np.random.default_rng(a.seed + 1000 + dn)
            randoms = [np.linalg.qr(rngd.standard_normal((n, d)))[0] for _ in range(a.random)]
            dec_mask = np.isin(cohort_lab, DECODE_COHORTS)
            def decode(space_feats):
                res = {}
                m = dec_mask
                res["plane_overall"] = oof_group(space_feats[m], plane_lab[m], patient_lab[m])
                for c in DECODE_COHORTS:
                    cm = m & (cohort_lab == c)
                    res["plane_in_%s" % c] = oof_group(space_feats[cm], plane_lab[cm], patient_lab[cm])
                for pl in PLANES:
                    pm = m & (plane_lab == pl)
                    res["cohort_in_%s" % pl] = oof_group(space_feats[pm], cohort_lab[pm], patient_lab[pm])
                return res
            full150 = U[:, :150] if U.shape[1] >= 150 else vecs[:, ::-1][:, :150]
            fit_rec["decode_shared"] = decode(Ud)
            fit_rec["decode_full150"] = decode(full150)
            rand_plane = [decode(Q)["plane_overall"] for Q in randoms]
            fit_rec["decode_random_plane_overall_mean"] = float(np.nanmean(rand_plane))
            fit_rec["decode_random_plane_overall_p95"] = float(np.nanpercentile(rand_plane, 95))

        # save bases + coords for export (whole fit)
        npz = out_dir / ("e27_pooled_draw%02d.npz" % dn)
        np.savez_compressed(npz, coords2d=coords2d, cohort=cohort_lab, plane=plane_lab,
                            cache_row=np.array(meta["cache_row"]),
                            **{("B_%s" % nm): B[nm] for nm in PANEL})
        draw_entry["whole_fit"] = fit_rec
        draw_entry["bases_coords_npz"] = str(npz.name)
        draws_record.append(draw_entry)
        print("  draw %02d n=%d crossing=%d dir1=%.4f%s"
              % (dn, n, crossing, s1, " decoded" if do_decode else ""), flush=True)
        del pooled_feats, E, B, M, vecs; gc.collect()

    record = {"item": "E27 pooled [exploratory]", "cohort": "POOLED",
              "matched_counts": matched, "n_draws": a.draws, "decode_draws": a.decode_draws,
              "random_subspaces": a.random,
              "plane_cohorts": PLANE_COHORTS, "decode_cohorts": DECODE_COHORTS,
              "hc18_note_method": "HC18 is in the fits and maps and excluded from decoding",
              "interpretation_method": "fit (a) the whole-pooled shared subspace is built on all 20 draws with "
                                       "bases, E1 and 2-D map coordinates; the heavy decoding runs on the "
                                       "first decode_draws draws. Fit (b) per-plane pooled subspaces are "
                                       "a documented follow-up, not in this record.",
              "draws": draws_record, "added": "8 Nov 2026"}
    frozen.stamp(record, "FETAL_PLANES", pooled_n, width=150, k=1, chance=1.0,
                 width_criterion="e27_pooled_draws", encoder_order=list(PANEL), extra={"item": "E27"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=pooled_n, extra={"item": "E27"})
    frozen.write_json(a.out, record)
    print("E27_POOLED_DONE", flush=True)


if __name__ == "__main__":
    main()
