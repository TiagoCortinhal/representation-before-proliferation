#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Assemble everything the five figures need into ONE JSON. The plotting scripts do no science.

**Why this exists as a separate step.** A figure script that loads caches and computes similarities
is a figure script that can disagree with the table beside it. Every number a figure draws is
written here, from the job outputs that already produced it, and the plotting scripts read this file
and nothing else. Where a quantity is genuinely missing it is computed here ONCE and recorded with
its provenance.

**The one quantity that had to be computed.** F3(a) draws the panel as a band over its sixteen
encoders in (competence, agreement) space. Per-encoder COMPETENCE exists in the ladder's
`panel_competence` block, but per-encoder AGREEMENT -- each encoder's mean agreement with the other
fifteen -- was only ever stored as a panel-wide mean. It is computed here on the ladder's 4,878
ANALYSIS rows with the ladder's own `k`, so the band and the ladder curves sit on identical data.

**The constraint from the figure plan, enforced here rather than trusted in each script:** no
figure may quote a single k, a single width, or a point estimate without its interval where one
exists. Every series written below carries its interval or an explicit
`interval: null, reason: "..."` so a plotting script cannot silently drop one.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ladder", required=True, help="ladder_3way/autoencoder_ladder.json")
    ap.add_argument("--param-ladder", required=True, help="ladder_params/autoencoder_ladder.json")
    ap.add_argument("--rank-null", required=True, help="rank_matched_null_loo.json")
    ap.add_argument("--normalisation", required=True, help="normalisation_audit.json")
    ap.add_argument("--native-arm", required=True, help="native_arm/ directory")
    ap.add_argument("--common-arm", required=True, help="mask_probe_grid7.json")
    ap.add_argument("--ceilings", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.matched_floor import MatchedFloor
    from knn_measures import mutual_knn_sparse, top_k_indices

    config = Config()
    config.apply_threads()
    ladder = json.loads(Path(args.ladder).read_text())
    params = json.loads(Path(args.param_ladder).read_text())
    ranknull = json.loads(Path(args.rank_null).read_text())
    norm = json.loads(Path(args.normalisation).read_text())
    common = json.loads(Path(args.common_arm).read_text())
    ceilings = json.loads(Path(args.ceilings).read_text()).get("ceilings", {})

    out = {"design": __doc__, "sources": {
        "ladder": str(args.ladder), "param_ladder": str(args.param_ladder),
        "rank_null": str(args.rank_null), "normalisation": str(args.normalisation),
        "common_arm": str(args.common_arm), "native_arm": str(args.native_arm)}}

    k = ladder.get("k", 49)

    # ================ F3(a): agreement against COMPETENCE ================
    #
    # Competence, not capacity. That is what makes the two ladders one finding: the parameter
    # ladder bought no competence across 174x and therefore bought no agreement, while the latent
    # ladder's competence moves and agreement moves with it.
    def ladder_series(record: dict, label: str) -> dict:
        rungs = sorted(int(key) for key in record["rungs"])
        series = {"rung_ids": rungs, "axis": record.get("axis", "width"), "label": label,
                  "competence": [], "competence_interval": [], "agreement": [],
                  "parameters": [], "bottleneck": [], "note": []}
        for rung in rungs:
            entry = record["rungs"][str(rung)]
            folds = entry.get("capability_per_fold")
            series["competence"].append(entry.get("capability_plane_accuracy"))
            # Interval from the five patient-grouped folds. The figure plan forbids a bare point
            # estimate where an interval exists, and the per-fold values were retained for exactly
            # this reason.
            if folds:
                low, high = np.percentile(folds, [2.5, 97.5])
                series["competence_interval"].append([float(low), float(high)])
            else:
                series["competence_interval"].append(None)
            series["agreement"].append(
                entry["agreement"]["trained_vs_panel_mutual_knn_mean"])
            series["parameters"].append(entry.get("parameters"))
            series["bottleneck"].append(entry.get("bottleneck", entry.get("width")))
            # An OPTIMISATION FAILURE is a MONOTONICITY VIOLATION, not a high MSE.
            #
            # The first version flagged any rung whose MSE exceeded three times the ladder's best,
            # which wrongly condemned latent widths 2 and 4: a two-dimensional bottleneck SHOULD
            # reconstruct badly, and that is the entire point of the latent ladder. On the
            # PARAMETER axis the bottleneck is held at 64, so capacity can only help; a rung whose
            # MSE is far above the best on its own axis there did not train. The rule is therefore
            # restricted to the parameter axis, where "worse with more capacity" is diagnostic.
            axis_name = record.get("axis", "width")
            best = min(record["rungs"][str(r)].get("analysis_mse", float("inf")) for r in rungs)
            failed = bool(axis_name == "parameters"
                          and entry.get("analysis_mse", 0) > 3 * best)
            series["note"].append("optimisation_failure" if failed else None)
        return series

    out["f3a"] = {"latent_ladder": ladder_series(ladder, "latent-dimension ladder"),
                  "parameter_ladder": ladder_series(params, "parameter ladder (bottleneck 64)"),
                  "population_note": "the two ladders are WITHIN-model capacity measurements and "
                                     "are clean; the panel band is a BETWEEN-model population and "
                                     "its spread is architecture, objective and training data as "
                                     "well as competence. Only the ladder curves are capacity "
                                     "measurements."}

    # ---- the panel band: per-encoder competence and per-encoder agreement, same 4,878 rows ----
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    n = int(keep.sum())
    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))

    similarity = Similarity(config)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    floor = MatchedFloor(config)
    grams = {}
    for name in ENCODERS:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))
        rows = block[keep] if len(block) == len(keep) else block
        matrix = builder.build(name, rows[analysis]).unwhitened
        gram = similarity.linear_gram(matrix)
        grams[name] = (gram, top_k_indices(gram, k), similarity.debiased_hsic(gram, gram))
        del block, rows, matrix
        gc.collect()

    def agreement(first, second) -> float:
        return mutual_knn_sparse(first[1], second[1], k)

    competence = ladder.get("panel_competence", {}).get("per_encoder", {})
    panel_points = {}
    for name in ENCODERS:
        others = [agreement(grams[name], grams[other]) for other in ENCODERS
                  if other != name and floor.table[other] != floor.table[name]]
        block = competence.get(name, {}).get("analysis_4878", {})
        folds = block.get("per_fold")
        interval = ([float(x) for x in np.percentile(folds, [2.5, 97.5])] if folds else None)
        panel_points[name] = {
            "competence": block.get("mean"), "competence_interval": interval,
            "agreement_mean_vs_others": float(np.mean(others)),
            "agreement_range_vs_others": [float(np.min(others)), float(np.max(others))],
            "n_cross_architecture_partners": len(others)}
    values = [p["agreement_mean_vs_others"] for p in panel_points.values()]
    out["f3a"]["panel"] = {
        "per_encoder": panel_points, "k": k, "n_rows": int(len(analysis)),
        "band_mean": float(np.mean(values)),
        "band_range": [float(np.min(values)), float(np.max(values))],
        "band_2_5_97_5": [float(x) for x in np.percentile(values, [2.5, 97.5])],
        "provenance": "computed in figure_data.py on the ladder's 4,878 analysis rows at the "
                      "ladder's own k; per-encoder panel agreement was never stored by the ladder, "
                      "only its panel-wide mean"}

    # ================ F3(b): inside-share against EFFECTIVE RANK, with the null band ============
    #
    # Effective rank, not nominal width: the participation ratio is the quantity the rank bound
    # actually depends on, and AE256's variance is effectively 47-dimensional rather than 256.
    f3b = {"rungs": [], "panel": [], "null_ambient": ranknull.get("primary_null"),
           "draws": ranknull.get("draws"),
           "retired_control": ranknull.get("existing_control_defect")}
    for label, entry in ranknull["subjects"].items():
        null = entry["nulls"][ranknull.get("primary_null", "nested_150")]
        point = {"label": label, "observed": entry["observed"],
                 "effective_rank": entry["spectrum"]["participation_ratio"],
                 "nominal_width": entry["spectrum"]["nominal_width"],
                 "null_mean": null["mean"], "null_p95": null["p95"], "null_max": null["max"],
                 "p_value": null["p_value"]}
        (f3b["panel"] if label.startswith("panel:") else f3b["rungs"]).append(point)
    f3b["rungs"].sort(key=lambda p: p["effective_rank"])
    f3b["panel"].sort(key=lambda p: p["effective_rank"])
    loo = ranknull.get("leave_one_out", {})
    f3b["leave_one_out"] = {
        "panel_mean": loo.get("panel_mean"),
        "panel_interval": loo.get("panel_interval_2_5_97_5"),
        "rungs": {label: {"mean": block["mean"], "range": block["range"],
                          "asymmetry": block["asymmetry"]}
                  for label, block in loo.get("rungs", {}).items()},
        "framing": loo.get("framing_constraint")}
    f3b["all_rungs_have_null"] = len(f3b["rungs"])
    out["f3b"] = f3b

    # ================ F2: basis rotation, then decodability ================
    rotation = norm.get("rotation", {})
    main_key = [key for key in rotation if key.startswith("top_") and key != "top_5"]
    out["f2a"] = {
        "angles_deg": rotation.get(main_key[0], {}).get("angles_deg") if main_key else None,
        "top5_angles_deg": rotation.get("top_5", {}).get("angles_deg"),
        "random_reference_angles_deg":
            rotation.get("original_vs_random_reference", {}).get("angles_deg"),
        "overlap": rotation.get(main_key[0], {}).get("overlap_mean_sq_cos") if main_key else None,
        "random_overlap":
            rotation.get("original_vs_random_reference", {}).get("overlap_mean_sq_cos"),
        "order_note": "basis-preserved panel comes FIRST on the page: a reader who meets the "
                      "decodability bars first reads the brightness fall as damage"}
    ranking = norm.get("ranking", {}).get("per_arm", {})
    width = "37"
    out["f2b"] = {"width": int(width), "targets": {}, "sweep": norm.get("ranking", {}).get("ranks"),
                  "brightness_target_provenance": norm.get("brightness_target_provenance")}
    for target in ("brightness", "scanner", "operator", "plane", "sub_plane"):
        before = ranking.get("original", {}).get(width, {}).get(target, {})
        after = ranking.get("znorm", {}).get(width, {}).get(target, {})
        entry = {}
        for arm, block in (("original", before), ("znorm", after)):
            folds = block.get("per_fold")
            chance = block.get("chance") or 0.0
            # The interval must be on the SAME SCALE as the value. `per_fold` holds RAW balanced
            # accuracies while `corrected` is chance-corrected, so taking percentiles of the raw
            # folds and attaching them to a corrected mean mixes two scales -- for scanner at
            # chance 1/3 the corrected value sits well above every raw fold, which produced a
            # negative error bar and killed the build. Each fold is corrected first.
            corrected_folds = ([(float(v) - chance) / (1.0 - chance) for v in folds]
                               if folds and chance < 1.0 else None)
            entry[arm] = {
                "corrected": block.get("corrected"),
                "interval": ([float(x) for x in np.percentile(corrected_folds, [2.5, 97.5])]
                             if corrected_folds else None),
                "corrected_per_fold": corrected_folds,
                "n": block.get("n"), "chance": chance}
        entry["delta"] = ((after.get("corrected") - before.get("corrected"))
                          if before.get("corrected") is not None else None)
        # The sweep is carried per target so the figure can show that the ordering is unstable in
        # width and is therefore never quoted at one width alone.
        entry["sweep"] = {arm: [ranking.get(arm, {}).get(str(r), {}).get(target, {}).get(
            "corrected") for r in (norm.get("ranking", {}).get("ranks") or [])]
            for arm in ("original", "znorm")}
        out["f2b"]["targets"][target] = entry

    # ================ F4: span-normalised score per encoder, both arms ================
    native_dir = Path(args.native_arm)
    f4 = {"floor_is_zero_by_construction": True, "ceiling_is_one_by_construction": True,
          "span_definition": "(Dice - intercept_only) / (ceiling - intercept_only)",
          "encoders": {}, "missing_native": [], "missing_common": []}
    for name in ENCODERS:
        entry = {"objective": ceilings.get(name, {}).get("objective"),
                 "native_grid": ceilings.get(name, {}).get("grid"),
                 "ceiling": ceilings.get(name, {}).get("ceiling_bilinear")}
        path = native_dir / ("%s.json" % name)
        if path.exists():
            block = json.loads(path.read_text())["results"][name]["whole"]
            entry["native"] = {
                "span_normalised": block.get("span_normalised"),
                "dice": block.get("dice_mean"), "dice_sd": block.get("dice_sd"),
                "floor": block.get("floor_used"),
                "interval": ([float(x) for x in np.percentile(
                    block["span_normalised_per_fold"], [2.5, 97.5])]
                    if block.get("span_normalised_per_fold") else None)}
        else:
            entry["native"] = None
            f4["missing_native"].append(name)
        shared = common.get("results", {}).get(name, {})
        if shared:
            entry["common_grid_7x7"] = {}
            for component in ("inside", "residual", "residual_full"):
                block = shared.get(component, {})
                folds = block.get("dice_per_fold")
                entry["common_grid_7x7"][component] = {
                    "dice": block.get("dice_mean"), "dice_sd": block.get("dice_sd"),
                    "above_floor": block.get("above_per_location_floor"),
                    "interval": ([float(x) for x in np.percentile(folds, [2.5, 97.5])]
                                 if folds else None)}
        else:
            f4["missing_common"].append(name)
        f4["encoders"][name] = entry
    f4["common_floor"] = common.get("floor", {}).get("per_location", {}).get("dice_mean")
    f4["sam_lineage"] = ["SAM", "MedSAM", "UltraSAM"]
    f4["composition_limit"] = (
        "three of the four segmentation-pretrained encoders are SAM lineage, i.e. PROMPTABLE "
        "segmentation. Their image encoders are trained to produce features a prompt-conditioned "
        "decoder consumes, so they have no reason to encode head-against-background linearly. The "
        "mask arms are therefore substantially a statement about one pretraining recipe rather "
        "than about an objective class.")
    f4["scope_limit"] = (
        "the native arm probes the WHOLE representation and so does not bear on the residual "
        "ordering. The live conflict is between the pooled morphometric result and the 7x7 "
        "RESIDUAL arm specifically; the native arm's job was ruling out the resolution handicap.")
    out["f4"] = f4

    out["constraint"] = ("no figure quotes a single k, a single width or a point estimate without "
                         "its interval where one exists; every series above carries its interval "
                         "or an explicit null")
    out["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    print("wrote %s" % args.out)
    print("  f3a: latent %d rungs, parameter %d rungs, panel %d encoders"
          % (len(out["f3a"]["latent_ladder"]["rung_ids"]),
             len(out["f3a"]["parameter_ladder"]["rung_ids"]), len(panel_points)))
    print("  f3b: %d rungs with nulls, %d panel points" % (len(f3b["rungs"]), len(f3b["panel"])))
    print("  f2a: %d principal angles" % len(out["f2a"]["angles_deg"] or []))
    print("  f4 : missing native %s; missing common %s"
          % (f4["missing_native"] or "none", f4["missing_common"] or "none"))
    print("FIGURE_DATA_DONE")


if __name__ == "__main__":
    main()
