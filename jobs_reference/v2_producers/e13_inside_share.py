#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E13 (corrected): per-encoder inside-share with the nested_150 null, the rank_matched_null way.

The random comparison is drawn INSIDE a 150-dimensional ambient that contains the shared basis (the
panel span's top 150 left-directions), not in the full frame space -- the construction error item 1
names. inside_share, the shared basis, the leave-one-out panel values and the nested_150 null are
the exact code path of rank_matched_null.py, extracted here so it can run on an arbitrary row set.

Each encoder's share is its leave-one-out inside-share: scored against a shared basis built from the
OTHER fifteen, so it cannot contribute to the subspace it is scored in. The null is 20 draws (item 1
ruling) of a random SHARED_RANK-of-150 subspace within the nested ambient.
"""
from __future__ import annotations
import argparse, gc, json
from pathlib import Path
import numpy as np
import frozen, frame_lists
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.space import ReleaseSpace
from frame_maps import derive_shared_rank

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
ENCODERS = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP","RAD-DINO",
            "ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
AMBIENT = int(frozen.axis("analysis_space", "components"))   # 150


def inside_share(centred, basis, total):
    if total <= 0:
        return float("nan")
    return float(np.sum((basis.T @ centred) ** 2) / total)


def main():
    ap = argparse.ArgumentParser(description="E13 inside-share, nested_150 null")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--frame-list", default=None)
    ap.add_argument("--rows-json", default=None, help="json with an analysis_rows list")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="biometric")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=16, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    config = Config(); config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(a.labels))
    keep_full = np.asarray(cohort.keep)
    if a.frame_list:
        _s, _p, rows, _pt, _pl = frame_lists.read(a.frame_list)
        sel = np.asarray(rows, dtype=int)              # indices into the cache
        def view_rows(block):
            return block[sel]
        n = len(sel)
    elif a.rows_json:
        ar = np.asarray(json.loads(Path(a.rows_json).read_text())["analysis_rows"], dtype=int)
        def view_rows(block):
            return block[keep_full][ar]
        n = len(ar)
    else:
        raise SystemExit("need --frame-list or --rows-json")
    print("E13 on %s: %d rows" % (a.label, n), flush=True)

    builder = ReleaseSpace(config, width=AMBIENT, prescale="standardise")
    panel_views = {}
    for name in ENCODERS:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))
        panel_views[name] = builder.build(name, view_rows(block).astype(np.float64)).unwhitened
        del block; gc.collect()

    concatenated = np.concatenate([panel_views[x] for x in ENCODERS], axis=1)
    centred_block = concatenated - concatenated.mean(0, keepdims=True)
    left, singular, _ = np.linalg.svd(centred_block, full_matrices=False)
    SHARED_RANK = int(derive_shared_rank(panel_views, list(ENCODERS)))
    panel_rank = int((singular > 1e-10 * singular.max()).sum())
    panel_span = np.ascontiguousarray(left[:, :panel_rank])
    if panel_rank < AMBIENT:
        raise SystemExit("REFUSING: panel span rank %d < %d ambient" % (panel_rank, AMBIENT))
    nested_ambient = np.ascontiguousarray(panel_span[:, :AMBIENT])
    shared_basis = np.ascontiguousarray(left[:, :SHARED_RANK])
    overlap = float(np.sum((nested_ambient.T @ shared_basis) ** 2) / SHARED_RANK)
    del concatenated, centred_block
    print("SHARED_RANK %d | panel_rank %d | nested-150 contains shared basis %.6f"
          % (SHARED_RANK, panel_rank, overlap), flush=True)

    rng = np.random.default_rng(a.seed)
    nested_draws = [np.linalg.qr(rng.normal(size=(AMBIENT, SHARED_RANK)))[0] for _ in range(a.draws)]

    # leave-one-out shared bases
    loo_bases = {}
    for held in ENCODERS:
        blk = np.concatenate([panel_views[x] for x in ENCODERS if x != held], axis=1)
        c = blk - blk.mean(0, keepdims=True)
        l, _, _ = np.linalg.svd(c, full_matrices=False)
        loo_bases[held] = np.ascontiguousarray(l[:, :SHARED_RANK])
        del blk, c, l; gc.collect()

    per_encoder = {}
    for name in ENCODERS:
        centred = panel_views[name] - panel_views[name].mean(0, keepdims=True)
        total = float(np.sum(centred ** 2))
        loo_share = inside_share(centred, loo_bases[name], total)
        all16 = inside_share(centred, shared_basis, total)
        projected = nested_ambient.T @ centred
        nv = np.array([float(np.sum((q.T @ projected) ** 2) / total) for q in nested_draws])
        per_encoder[name] = {
            "inside_share_leave_one_out": loo_share,
            "inside_share_all_sixteen": all16,
            "nested_150_null_mean": float(nv.mean()), "nested_150_null_p95": float(np.percentile(nv, 95)),
            "margin_vs_p95": float(loo_share - np.percentile(nv, 95)),
            "beats_p95": bool(loo_share > np.percentile(nv, 95))}
        print("  %-13s LOO inside-share %.4f | nested_150 null %.4f (p95 %.4f) | beats %s"
              % (name, loo_share, nv.mean(), np.percentile(nv, 95), per_encoder[name]["beats_p95"]),
              flush=True)
        del centred, projected; gc.collect()

    series = np.array([per_encoder[x]["inside_share_leave_one_out"] for x in ENCODERS])
    record = {"item": "E13 inside-share nested_150", "cohort": "FETAL_PLANES",
              "frame_set_label": a.label, "n_rows": int(n),
              "shared_rank": SHARED_RANK, "nested_ambient_dim": AMBIENT,
              "nested_contains_shared_basis": overlap, "draws": a.draws,
              "null_method": "random SHARED_RANK-of-150 orthonormal subspaces from a seeded Gaussian "
                             "inside the panel's top-150 ambient that contains the shared basis",
              "share_method": "leave-one-out inside-share: ||B_-i^T centred_i||^2 / ||centred_i||^2",
              "panel_leave_one_out_mean": float(series.mean()),
              "panel_leave_one_out_interval_2_5_97_5": [float(np.percentile(series, 2.5)),
                                                        float(np.percentile(series, 97.5))],
              "panel_range": [float(series.min()), float(series.max())],
              "per_encoder": per_encoder, "added": "9 Nov 2026"}
    hood = frozen.neighbourhood(int(n), "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", int(n), width=150, k=int(hood["k"]), chance=float(hood["chance"]),
                 width_criterion="e13_inside_share", encoder_order=list(ENCODERS), extra={"item": "E13"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=int(n), extra={"item": "E13"})
    frozen.write_json(a.out, record)
    print("E13_DONE", flush=True)


if __name__ == "__main__":
    main()
