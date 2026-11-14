#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Table 2: our mutual k-NN against the published same-recipe band. No language-model column.

Primary row: mutual k-NN at k=10 on 20 patient-disjoint 2,500-frame draws from the biometric set,
mean and spread, labelled "matched on k and n (frames, not independent images)".
Secondary rows: E2's mutual k-NN at k=19 on 4,632 frames, and E3's raw value at k=4 on the 1,062
pin, each with chance and enrichment.
Published column (typed, fixed): Tayebi Arasteh et al. 2026, chest radiographs, k=10, n=2,500:
0.091 +/- 0.009; UNI / Phikon-v2 0.245 (one same-recipe pair); random network 0.036.
"""
from __future__ import annotations
import argparse, gc, itertools, json
from pathlib import Path
import numpy as np
import torch
import frozen, frame_lists
from reference_metrics import AlignmentMetrics
from representation_analysis.config import Config
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP","RAD-DINO",
         "ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
PUBLISHED = {
    "source": "Tayebi Arasteh et al. 2026, chest radiographs, mutual k-NN, k=10, n=2500",
    "overall_mean_pm_sd": [0.091, 0.009],
    "UNI_Phikon_v2_same_recipe_pair": 0.245,
    "random_network": 0.036}


def patient_disjoint_draw(patient, pool, target, rng):
    pats = list(dict.fromkeys(patient[pool].tolist())); rng.shuffle(pats)
    by = {p: pool[patient[pool] == p] for p in set(pats)}
    chosen, c = [], 0
    for p in pats:
        if c >= target: break
        chosen.append(by[p]); c += len(by[p])
    return np.concatenate(chosen)[:target]


def mknn_barred_mean(feats, rows, patient, k, names):
    pr = patient[rows]
    same = pr[:, None] == pr[None, :]
    def knn(f):
        sim = f @ f.T
        np.fill_diagonal(sim, -1e18)
        sim[same] = -1e18
        # determinism: round to 12 dp then a STABLE argsort, ties broken by ascending frame index
        return np.argsort(-np.round(sim, 12), axis=1, kind="stable")[:, :k]
    knns = {nm: knn(feats[nm][rows]) for nm in names}
    nrow = len(rows)
    vals = []
    for x, y in itertools.combinations(names, 2):
        ka, kb = knns[x], knns[y]
        ov = sum(len(set(ka[i]).intersection(kb[i])) for i in range(nrow)) / (nrow * k)
        vals.append(ov)
    # chance under exclusion: k / eligible neighbours, averaged over frames
    eligible = nrow - 1 - (same.sum(1) - 1)
    chance = float(np.mean(k / np.maximum(eligible, 1)))
    return float(np.mean(vals)), chance


def mknn_mean(feats, rows, k, names):
    sub = {nm: feats[nm][rows] for nm in names}
    vals = [float(AlignmentMetrics.mutual_knn(torch.from_numpy(sub[x]), torch.from_numpy(sub[y]),
                                              topk=k))
            for x, y in itertools.combinations(names, 2)]
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description="Table 2")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--e2", default=str(S / "results_biometric_v1" / "e2_FP_BIOMETRIC_natural.json"))
    ap.add_argument("--e3", default=str(S / "results_biometric_v1" / "e3_pin1062.json"))
    ap.add_argument("--n-draw", type=int, default=2500)
    ap.add_argument("--k-primary", type=int, default=10)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=a.k_primary, chance=1.0,
                       width_criterion="write_check_placeholder")

    spec, paths, rows, patient, plane = frame_lists.read(a.frame_list)
    keep = np.asarray(rows, dtype=int); patient = np.asarray(patient); n = len(keep)
    config = Config(); config.apply_threads()
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    feats = {}
    for name in PANEL:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        feats[name] = builder.build(name, block).unwhitened
        del block; gc.collect()

    # raw pooled features, L2-normalized per vector, SD-DIFT excluded (Tayebi Arasteh preprocessing)
    NAMES_NODIFT = tuple(x for x in PANEL if x != "SD-DIFT")
    raw = {}
    for name in PANEL:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        raw[name] = block / (np.linalg.norm(block, axis=1, keepdims=True) + 1e-12)
        del block; gc.collect()

    rng = np.random.default_rng(a.seed)
    pool = np.arange(n)
    draw_rows = []
    draw_vals = []
    for _ in range(a.draws):
        drow = patient_disjoint_draw(patient, pool, a.n_draw, rng)
        draw_rows.append(drow)
        draw_vals.append(mknn_mean(feats, drow, a.k_primary, PANEL))
    draw_vals = np.array(draw_vals)
    # preprocessing-matched row on the IDENTICAL draws
    prep_vals = np.array([mknn_mean(raw, dr, a.k_primary, PANEL) for dr in draw_rows])
    # same-patient-barred version of the preprocessing-matched row
    barred = [mknn_barred_mean(raw, dr, patient, a.k_primary, PANEL) for dr in draw_rows]
    barred_vals = np.array([b[0] for b in barred]); barred_chance = float(np.mean([b[1] for b in barred]))
    chance_primary = a.k_primary / float(a.n_draw - 1)
    primary = {"measure": "mutual k-NN", "k": a.k_primary, "n": a.n_draw, "draws": a.draws,
               "mean": float(draw_vals.mean()), "sd": float(draw_vals.std(ddof=1)),
               "chance": chance_primary, "enrichment_over_chance": float(draw_vals.mean() / chance_primary),
               "label_method": "matched on k and n (frames, not independent images)",
               "per_draw": [round(float(x), 6) for x in draw_vals]}

    e2 = json.loads(Path(a.e2).read_text())
    e2a = e2["measures"]["mutual_knn"]["means"]["all_120"]
    e2_mean = float(e2a["mean"]); e2_k = int(e2a["k"]); e2_n = int(e2a["n"])
    e2_chance = float(e2a["chance_level"])
    e3 = json.loads(Path(a.e3).read_text())
    e3m = e3["measures"]["mutual_knn"]
    e3_raw = float(e3m.get("mean_raw")); e3_k = int(e3m.get("k") or e3.get("k"))
    e3_n = int(e3.get("n_rows_calibration") or e3m.get("n")); e3_chance = float(e3m.get("chance_level"))
    secondary = {
        "E2_k19_n4632": {"measure": "mutual k-NN", "k": e2_k, "n": e2_n, "mean": e2_mean,
                         "chance": e2_chance, "enrichment_over_chance": e2_mean / e2_chance},
        "E3_raw_k4_pin1062": {"measure": "mutual k-NN raw", "k": e3_k, "n": e3_n, "value": e3_raw,
                              "chance": e3_chance, "enrichment_over_chance": e3_raw / e3_chance}}

    import math
    prep_chance = chance_primary
    preprocessing_row = {
        "measure": "mutual k-NN", "k": a.k_primary, "n": a.n_draw, "draws": a.draws,
        "space_method": "raw pooled native features, L2-normalized per vector, cosine distance "
                        "(Tayebi Arasteh et al. preprocessing: L2-normalized embeddings under "
                        "cosine, each case excluded from its own neighbourhood)",
        "n_encoders": len(PANEL), "n_pairs": len(PANEL) * (len(PANEL) - 1) // 2, "encoder_order": list(PANEL),
        "sd_dift_included_method": "SD-DIFT INCLUDED (v2 16-draw resolved the single-draw question); the Tayebi Arasteh preprocessing is L2-normalisation, which SD-DIFT takes with no re-extraction; 120 pairs",
        "mean": float(prep_vals.mean()), "sd": float(prep_vals.std(ddof=1)),
        "chance": prep_chance, "enrichment_over_chance": float(prep_vals.mean() / prep_chance),
        "label_method": "matched on preprocessing, k and n"}
    primary["n_encoders"] = len(PANEL)
    primary["n_pairs"] = len(PANEL) * (len(PANEL) - 1) // 2
    primary["encoder_order"] = list(PANEL)
    primary["space_method"] = ("standardised 150-component space (our main analysis space); mutual "
                               "k-NN on the ReleaseSpace unwhitened features, inner-product route")
    preprocessing_barred_row = {
        "measure": "mutual k-NN", "neighbourhood_method": "same-patient frames barred from each neighbourhood",
        "k": a.k_primary, "n": a.n_draw, "draws": a.draws,
        "space_method": "raw pooled native features, L2-normalised per vector, cosine distance; "
                        "each frame's same-patient frames excluded from its neighbours",
        "n_encoders": len(PANEL), "n_pairs": len(PANEL) * (len(PANEL) - 1) // 2, "encoder_order": list(PANEL),
        "mean": float(barred_vals.mean()), "sd": float(barred_vals.std(ddof=1)),
        "chance_under_exclusion": barred_chance,
        "enrichment_over_chance": float(barred_vals.mean() / barred_chance),
        "label_method": "matched on preprocessing, k and n; same-patient barred"}
    record = {"item": "Table 2 published comparison", "cohort": "FETAL_PLANES",
              "primary_row": primary, "preprocessing_matched_row": preprocessing_row,
              "preprocessing_matched_same_patient_barred_row": preprocessing_barred_row,
              "secondary_rows": secondary, "published_column": PUBLISHED,
              "no_language_model_column": True, "added": "8 Nov 2026"}
    frozen.stamp(record, "FETAL_PLANES", a.n_draw, width=150, k=a.k_primary, chance=chance_primary,
                 width_criterion="table2_primary_draw", encoder_order=list(PANEL),
                 extra={"item": "Table 2"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=a.frame_list,
                                         n_rows=a.n_draw, extra={"item": "Table 2"})
    frozen.write_json(a.out, record)
    print("primary mutual_knn k=10 n=2500: %.6f +/- %.6f (enrich %.1fx) | published 0.091+/-0.009"
          % (primary["mean"], primary["sd"], primary["enrichment_over_chance"]), flush=True)
    print("TABLE2_DONE", flush=True)


if __name__ == "__main__":
    main()
