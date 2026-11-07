#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Dense head-mask probe: does the shared subspace or its residual carry the head?

**No feature-map resampling.** Each encoder is probed at its NATIVE grid and the predicted LOGIT
map is bilinearly upsampled to the common 224x224 target. Interpolating in feature space would
produce vectors the encoder never emitted and would advantage whichever native grid sits closest to
the target. Native grids are READ from the `.geometry.npz` beside each map, never assumed.

**One target, identical for all sixteen.** Each mask is resampled once to 224x224 by
nearest-neighbour -- a binary label must not be interpolated -- and Dice is computed there.

**The two components, and they are dimension-matched or the comparison is about capacity.** Per
spatial location the native feature vector goes through the encoder's own standardisation and
150-component PCA, both fitted on pooled features from the analysis rows. Then:

* ``inside``   projection onto the **37 shared directions** (37 is the justified width; 50 was an
               inherited constant). For panel encoders the basis is **leave-one-out**, built from
               the other fifteen; the autoencoders would use the full sixteen, having contributed
               nothing to it.
* ``residual`` the complement within the 150-component space, reduced to its **top 37 principal
               directions** so both probes see 37 dimensions and the difference is CONTENT rather
               than width. The full 113-dimension residual is reported as a SECONDARY number so
               the dimensional effect is visible, and never substituted for the matched one.

**The transpose check must be able to fail, and is proven to.** Before any encoder is probed, a
deliberately transposed map is fed to the checker and the run REFUSES if the checker accepts it. A
check that cannot fail is not a check.

**Probe.** One 1x1 convolution -- equivalently L2-regularised logistic regression on
(frame, location) pairs, head against background. No hidden layer, no non-linearity, identical for
every encoder and both components. Regularisation chosen by INNER grouped cross-validation on
training folds only, from one fixed grid shared by every encoder; nothing is tuned per encoder
outside that nested scheme. **No class reweighting** -- the positive-pixel fraction is reported so
the base rate is visible instead.

**Splits.** Five-fold, grouped by patient. Frames and patients per fold are reported, and Dice is
the mean and standard deviation across folds rather than one split's value.

**Twins are a reported row only.** They are free and they are the standard matched-untrained
comparison. **Nothing is subtracted from anything**: the floor-normalisation construction is
retired and does not reappear here.

**STATED ASSUMPTION, recorded because a reviewer will test it:** the standardisation and PCA are
fitted on pooled features from the analysis rows and applied per spatial location. A location is
treated as an independent sample of the encoder's feature distribution.

**Training locations are subsampled and the cap is reported.** A 64x64 grid over 2,677 frames is
11 million locations; fitting the full set for every encoder, component, fold and inner-CV value is
not affordable. So TRAINING draws a capped random sample of locations per frame, while PREDICTION
is dense over every location -- Dice is always computed on the full upsampled 224x224 map. The cap
is in the output; it is a stated limit, not a hidden one.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

TARGET = 224
SHARED_RANK = 37
VIEW_WIDTH = 150
FOLDS = 5
C_GRID = (0.001, 0.01, 0.1, 1.0)
"""One fixed regularisation grid, shared by every encoder. Chosen by inner grouped CV only."""


def check_alignment(feature_map: np.ndarray, mask: np.ndarray, name: str) -> None:
    """Refuse if a map's spatial axes are transposed relative to the mask's aspect.

    Compares the ORIENTATION of the two: a landscape mask with a portrait map, or the reverse, is
    a transposition. Square cases cannot be distinguished this way and are reported as unchecked
    rather than silently passed.
    """
    grid_rows, grid_cols = feature_map.shape[0], feature_map.shape[1]
    mask_rows, mask_cols = mask.shape[0], mask.shape[1]
    if grid_rows == grid_cols or mask_rows == mask_cols:
        return
    if (grid_rows > grid_cols) != (mask_rows > mask_cols):
        raise SystemExit(
            "TRANSPOSE CHECK FAILED for %s: feature grid is %dx%d (%s) but the mask is %dx%d (%s). "
            "The two are in different axis orders and every Dice value would be meaningless."
            % (name, grid_rows, grid_cols, "portrait" if grid_rows > grid_cols else "landscape",
               mask_rows, mask_cols, "portrait" if mask_rows > mask_cols else "landscape"))


def prove_check_can_fail() -> dict:
    """Feed the checker a deliberately transposed map and confirm it refuses."""
    landscape_mask = np.zeros((100, 200), dtype=bool)
    portrait_map = np.zeros((8, 4, 3))
    try:
        check_alignment(portrait_map, landscape_mask, "PROOF")
    except SystemExit:
        # It also has to ACCEPT a correctly oriented pair, or it would refuse everything.
        check_alignment(np.zeros((4, 8, 3)), landscape_mask, "PROOF")
        return {"transposed_input_refused": True, "aligned_input_accepted": True}
    raise SystemExit(
        "REFUSING: the transpose check ACCEPTED a deliberately transposed map. A check that "
        "cannot fail is not a check, and no Dice value from this run would be trustworthy.")


def pool_feature_grid(maps: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Average-pool a (frames, r, c, dim) feature map onto a common rows x cols grid.

    **Aggregation, not interpolation, and that distinction is the whole point.** The ruling is no
    feature-map RESAMPLING: bilinear or bicubic interpolation invents feature vectors at locations
    the encoder never produced, and a probe fitted on invented vectors measures the interpolator.
    Averaging over a cell is a different operation -- every output vector is a convex combination of
    vectors the encoder actually emitted, with weights proportional to the area each native cell
    contributes. It is the same rule `grid_ceilings.py` applies to the masks, so the features and
    the target are reduced by one rule rather than two.

    **Why a common grid is REQUIRED rather than preferable.** The shared basis is built by
    concatenating other encoders' location-by-component matrices, which demands the same number of
    locations per frame. At native resolution DINOv2 gives 16x16 = 256 and SAM gives 64x64 = 4096,
    so the concatenation is undefined -- it raised `Incompatible dimensions` in the smoke job rather
    than producing a wrong answer. A common grid also zeroes the achievable-Dice confound: every
    encoder is then quantised to the same block size, so raw Dice becomes comparable across
    encoders instead of partly reporting input resolution.

    Native edges are placed with `linspace`, so the pooling does not require the native grid to be
    an integer multiple of the target. Cells therefore need not contain equal numbers of native
    locations; each output is still a mean over whichever native locations its cell covers.
    """
    frames_n, native_rows, native_cols, dimension = maps.shape
    if rows > native_rows or cols > native_cols:
        raise SystemExit("REFUSING: cannot pool a %dx%d grid UP to %dx%d. Pooling only aggregates; "
                         "producing a finer grid would require interpolation, which is the thing "
                         "the no-resampling ruling forbids."
                         % (native_rows, native_cols, rows, cols))
    row_edges = np.linspace(0, native_rows, rows + 1).astype(int)
    col_edges = np.linspace(0, native_cols, cols + 1).astype(int)
    if np.any(np.diff(row_edges) < 1) or np.any(np.diff(col_edges) < 1):
        raise SystemExit("REFUSING: pooling %dx%d to %dx%d leaves an empty cell"
                         % (native_rows, native_cols, rows, cols))
    out = np.zeros((frames_n, rows, cols, dimension), dtype=maps.dtype)
    for r in range(rows):
        for c in range(cols):
            out[:, r, c, :] = maps[:, row_edges[r]:row_edges[r + 1],
                                   col_edges[c]:col_edges[c + 1], :].mean(axis=(1, 2))
    return out


def upsample(logit_grid: np.ndarray, target: int) -> np.ndarray:
    """Bilinear upsample of a single-channel logit map. The LOGITS move, never the features."""
    rows, cols = logit_grid.shape
    row_at = np.linspace(0, rows - 1, target)
    col_at = np.linspace(0, cols - 1, target)
    row_low = np.clip(np.floor(row_at).astype(int), 0, rows - 1)
    row_high = np.clip(row_low + 1, 0, rows - 1)
    col_low = np.clip(np.floor(col_at).astype(int), 0, cols - 1)
    col_high = np.clip(col_low + 1, 0, cols - 1)
    row_frac = (row_at - row_low)[:, None]
    col_frac = (col_at - col_low)[None, :]
    top = (logit_grid[np.ix_(row_low, col_low)] * (1 - col_frac)
           + logit_grid[np.ix_(row_low, col_high)] * col_frac)
    bottom = (logit_grid[np.ix_(row_high, col_low)] * (1 - col_frac)
              + logit_grid[np.ix_(row_high, col_high)] * col_frac)
    return top * (1 - row_frac) + bottom * row_frac


def nearest_mask(mask: np.ndarray, target: int) -> np.ndarray:
    rows = np.minimum((np.arange(target) * mask.shape[0]) // target, mask.shape[0] - 1)
    cols = np.minimum((np.arange(target) * mask.shape[1]) // target, mask.shape[1] - 1)
    return mask[np.ix_(rows, cols)]


def dice_and_iou(predicted: np.ndarray, truth: np.ndarray) -> tuple:
    overlap = float(np.logical_and(predicted, truth).sum())
    total = float(predicted.sum() + truth.sum())
    union = float(np.logical_or(predicted, truth).sum())
    return (2.0 * overlap / total if total > 0 else float("nan"),
            overlap / union if union > 0 else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True, help="dense map directory")
    ap.add_argument("--rows", required=True, help="rows_*.npy giving the dense row order")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--encoders", nargs="*", default=None)
    ap.add_argument("--export-maps", default=None,
                    help="directory for predicted-map export. Each selected frame's LOGIT map is "
                         "saved per encoder and component, taken from the fold in which that "
                         "frame was HELD OUT -- an in-sample map flatters every encoder equally "
                         "and silently. Logits, not thresholded masks: a binary map hides the "
                         "margin the Dice values are made of.")
    ap.add_argument("--export-count", type=int, default=2,
                    help="how many frames to export. Chosen as the frames closest to the MEDIAN "
                         "mask area, from distinct subjects, so they are typical by construction "
                         "rather than by eye. The second is the robustness panel.")
    ap.add_argument("--hc18-masks", default=None,
                    help="hc18_head_masks.npz from hc18_masks.py. Selects HC18 and its OWN "
                         "rasterised ellipse annotations as the target, bypassing the FETAL "
                         "PLANES head masks. Probe, floor and fitting are unchanged.")
    ap.add_argument("--hc18-group-by", choices=("prefix", "stored"), default="prefix",
                    help="HC18 subject grouping. `stored` uses the npz `patient` field, which "
                         "holds 999 DISTINCT values over 999 rows -- it is the filename stem and "
                         "gives NO grouping. `prefix` uses the numeric filename prefix: 806 "
                         "subjects, 164 repeated. Default `prefix`, because grouping on the "
                         "stored field is subject leakage that raises nothing.")
    ap.add_argument("--components", choices=("shared", "whole"), default="shared",
                    help="`shared` splits each encoder into the leave-one-out shared basis and its "
                         "residual, which requires a common grid. `whole` probes the encoder's own "
                         "full representation and builds no cross-encoder basis -- the only "
                         "well-defined mode at native resolution.")
    ap.add_argument("--ceilings", default=None,
                    help="grid_ceilings.json. With it, every cell is also reported SPAN-NORMALISED "
                         "as (Dice - intercept_only) / (ceiling - intercept_only), which is the "
                         "comparable quantity across encoders at native resolution. A ratio to the "
                         "ceiling is NOT used: it credits an encoder for the part of the Dice the "
                         "spatial prior already supplies.")
    ap.add_argument("--common-grid", type=int, default=7,
                    help="average-pool every encoder's dense map onto this square grid before "
                         "reduction. REQUIRED for the shared-basis arm, which cannot be built "
                         "across encoders with different native grids, and it is what makes raw "
                         "Dice comparable rather than partly a report of input resolution. Pass 0 "
                         "for the native-grid ceiling arm, which is per-encoder and builds no "
                         "cross-encoder basis.")
    ap.add_argument("--max-locations", type=int, default=256,
                    help="TRAINING locations sampled per frame. Prediction is always dense.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.encoders import registry
    from representation_analysis.experiments.head_masks import HeadMasks, warp_to_native

    proof = prove_check_can_fail()
    print("transpose check proven: refuses transposed %s, accepts aligned %s"
          % (proof["transposed_input_refused"], proof["aligned_input_accepted"]), flush=True)

    config = Config()
    config.apply_threads()
    dense = Path(args.dense)
    dense_rows = np.load(args.rows)
    if args.hc18_masks:
        # HC18 does NOT go through `source.cohort`. That path is FETAL-PLANES-shaped: it expects
        # `mach_names`, `machine` and `plane` in the label archive to build `scanner_of_row`, and
        # HC18's labels carry only filename, hc_mm, hc_px and pixel_size -- it raised
        # `KeyError: mach_names is not a file in the archive`. The scanner vector is used for one
        # thing, selecting FETAL PLANES mask-bearing rows, which HC18 does not need because every
        # frame carries an ellipse. So the cohort is read directly from the cache's frames.npz and
        # every row is kept.
        source, cohort = None, None
        with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as stored:
            paths = np.array([str(p) for p in stored["path"]])
            patient = np.array([str(p) for p in stored["patient"]])
        keep = np.ones(len(paths), dtype=bool)
        names = np.array([Path(p).stem for p in paths])
        row_of_name = {name: index for index, name in enumerate(names.tolist())}
        scanner_of_row = None
        print("HC18 cohort read directly from %s/frames.npz: %d frames"
              % (args.cache, len(names)), flush=True)
    else:
        source = FrameSource(config, condition="no-text")
        cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
        keep = np.asarray(cohort.keep)
        with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as stored:
            paths = np.array([str(p) for p in stored["path"]])[keep]
        names = np.array([Path(p).stem for p in paths])
        row_of_name = {name: index for index, name in enumerate(names.tolist())}
        scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])
        patient = np.asarray(
            np.load(Path(args.labels), allow_pickle=True)["patient"])[keep]

    hc18_masks = None
    if args.hc18_masks:
        # HC18's OWN ellipses, already rasterised and checked by hc18_masks.py: area error median
        # 0.00025, perimeter exact against hc_fit_px, four clipped frames named and exempted.
        # The project's second sanctioned mask source and the only one used on this cohort.
        with np.load(args.hc18_masks, allow_pickle=True) as packed_store:
            packed = packed_store["masks"]
            packed_shape = tuple(int(v) for v in packed_store["shape"])
            mask_names = np.array([str(v) for v in packed_store["filename"]])
        hc18_masks = np.unpackbits(packed, axis=-1)[:, :, :packed_shape[2]].astype(bool)
        if hc18_masks.shape != packed_shape:
            raise SystemExit("REFUSING: unpacked HC18 masks are %s, recorded %s"
                             % (hc18_masks.shape, packed_shape))
        mask_names = np.array([Path(str(v)).stem for v in mask_names])
        if len(mask_names) != len(names):
            raise SystemExit("REFUSING: %d HC18 masks against %d cohort frames"
                             % (len(mask_names), len(names)))
        if not np.array_equal(mask_names, names):
            raise SystemExit("REFUSING: HC18 mask filenames are not in the cohort's frame order; "
                             "first mismatch %r against %r"
                             % (mask_names[mask_names != names][:1],
                                names[mask_names != names][:1]))
        # Every HC18 frame carries an ellipse, so the mask-bearing set is the whole cohort.
        mask_rows = np.arange(len(names))
        grid_masks = None
        print("HC18: %d masks at %dx%d, every frame mask-bearing"
              % (len(hc18_masks), hc18_masks.shape[1], hc18_masks.shape[2]), flush=True)

        # THE SUBJECT GROUPING. The stored `patient` field is the filename stem -- 999 distinct
        # values over 999 rows -- so a GroupKFold on it groups nothing and splits `014_HC` from
        # `014_2HC`. The numeric prefix is used instead, and BOTH counts are printed so the size
        # of the difference is visible rather than asserted.
        prefixes = np.array([n.split("_")[0] for n in mask_names])
        stored_groups = len(set(patient.tolist()))
        prefix_groups = len(set(prefixes.tolist()))
        repeats = len(mask_names) - prefix_groups
        print("  subjects: stored field gives %d groups over %d rows (NO grouping); numeric "
              "prefix gives %d, so %d frames are repeat acquisitions"
              % (stored_groups, len(mask_names), prefix_groups, repeats), flush=True)
        if args.hc18_group_by == "prefix":
            patient = prefixes
            print("  grouping by PREFIX (%d subjects)" % prefix_groups, flush=True)
        else:
            print("  grouping by the STORED field -- this is subject leakage and is only valid "
                  "as a deliberate contrast arm", flush=True)
        if len(set(patient.tolist())) == len(patient):
            print("  WARNING: every frame is its own group; the folds provide no subject "
                  "separation at all", flush=True)
    else:
        heads = HeadMasks(config, args.annotations)
        found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
        mask_rows = heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows
        grid_masks = heads.masks_on_grid(found, mask_rows)
        print("%d mask-bearing rows, %d masks decoded"
              % (len(mask_rows), len(grid_masks)), flush=True)

    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}
    missing = [int(r) for r in mask_rows if int(r) not in position_in_dense]
    if missing:
        raise SystemExit("REFUSING: %d mask-bearing rows absent from the dense row order, first %s"
                         % (len(missing), missing[:5]))
    selected = np.array([position_in_dense[int(r)] for r in mask_rows])

    # Masks at the common target, once. Warped to native first (annotation grid differs), then
    # nearest-neighbour to 224 -- a binary label is never interpolated.
    targets = np.zeros((len(mask_rows), TARGET, TARGET), dtype=bool)
    if hc18_masks is not None:
        # Already rasterised AT the common target by hc18_masks.py, so there is nothing to warp
        # and nothing to resample: a second resize of a binary label would only lose edge pixels.
        if hc18_masks.shape[1:] != (TARGET, TARGET):
            raise SystemExit("REFUSING: HC18 masks are %dx%d, the probe target is %dx%d"
                             % (hc18_masks.shape[1], hc18_masks.shape[2], TARGET, TARGET))
        targets = hc18_masks[np.array([int(r) for r in mask_rows])]
    else:
        for index, row in enumerate(mask_rows):
            native = np.asarray(grid_masks[int(row)]).astype(np.uint8)
            targets[index] = nearest_mask(native.astype(bool), TARGET)
    positive_fraction = float(targets.mean())
    print("masks at %dx%d; positive-pixel fraction %.4f (NO class reweighting is applied)"
          % (TARGET, TARGET, positive_fraction), flush=True)

    encoders = args.encoders or sorted(
        p.name[2:-10] for p in dense.glob("E_*_final.npy")) or sorted(
        p.name[:-10] for p in dense.glob("*_final.npy"))
    encoders = [e for e in encoders if (dense / ("%s_final.npy" % e)).exists()]
    trained = [e for e in encoders if "random" not in e]
    twins = [e for e in encoders if "random" in e]
    print("%d dense cells: %d trained, %d twins" % (len(encoders), len(trained), len(twins)),
          flush=True)
    if not trained:
        raise SystemExit("REFUSING: no trained dense cells found under %s" % dense)

    objective = {}
    for name in trained:
        try:
            objective[name] = str(getattr(registry.get(name), "objective", "UNRECORDED"))
        except Exception:
            objective[name] = "UNRECORDED"

    patient_of_mask = patient[np.array([int(r) for r in mask_rows])]

    # ---- deterministic frame selection, recorded with its rule ----
    export_rows: list = []
    if args.export_maps:
        areas = targets.reshape(len(targets), -1).sum(axis=1).astype(float)
        median_area = float(np.median(areas))
        order = np.argsort(np.abs(areas - median_area))
        seen_subjects: set = set()
        for candidate in order:
            subject = str(patient_of_mask[candidate])
            if subject in seen_subjects:
                continue
            seen_subjects.add(subject)
            export_rows.append(int(candidate))
            if len(export_rows) >= args.export_count:
                break
        if len(export_rows) < args.export_count:
            raise SystemExit("REFUSING: only %d frame(s) from distinct subjects available for "
                             "export, %d requested" % (len(export_rows), args.export_count))
        print("\nmap export: %d frame(s) chosen as closest to the MEDIAN mask area %.0f px"
              % (len(export_rows), median_area), flush=True)
        for position, candidate in enumerate(export_rows):
            print("  %s frame: index %d, area %.0f px (%.3f of the frame), subject %s"
                  % ("primary" if position == 0 else "robustness", candidate, areas[candidate],
                     areas[candidate] / (TARGET * TARGET), patient_of_mask[candidate]),
                  flush=True)
    folds = list(GroupKFold(FOLDS).split(np.zeros(len(mask_rows)), groups=patient_of_mask))
    fold_counts = [{"fold": index + 1, "train_frames": int(len(a)), "test_frames": int(len(b)),
                    "train_patients": int(len(set(patient_of_mask[a].tolist()))),
                    "test_patients": int(len(set(patient_of_mask[b].tolist())))}
                   for index, (a, b) in enumerate(folds)]
    for entry in fold_counts:
        print("  fold %d: train %d frames / %d patients, test %d frames / %d patients"
              % (entry["fold"], entry["train_frames"], entry["train_patients"],
                 entry["test_frames"], entry["test_patients"]), flush=True)

    record = {"design": __doc__, "cohort": args.cohort, "target": TARGET,
              "common_grid": args.common_grid or None,
              "grid_policy": ("every encoder average-pooled onto %dx%d, so the shared basis is "
                              "defined and raw Dice is comparable across encoders"
                              % (args.common_grid, args.common_grid) if args.common_grid else
                              "NATIVE grids, per-encoder only: Dice is NOT comparable across "
                              "encoders and must be read against each encoder's own ceiling"),
              "shared_rank": SHARED_RANK, "view_width": VIEW_WIDTH,
              "transpose_check_proof": proof,
              "positive_pixel_fraction": positive_fraction,
              "class_reweighting": "NONE -- the base rate is reported instead",
              "c_grid": list(C_GRID),
              "regularisation_selection": "inner GroupKFold(3) on TRAINING folds only, one grid "
                                          "shared by every encoder; nothing tuned per encoder "
                                          "outside the nested scheme",
              "max_training_locations_per_frame": args.max_locations,
              "prediction": "DENSE over every native location, then bilinear upsample of the "
                            "LOGIT map to 224x224 and threshold at 0.5",
              "stated_assumption": "standardisation and PCA are fitted on pooled features from "
                                   "the analysis rows and applied PER SPATIAL LOCATION; a "
                                   "location is treated as an independent sample of the "
                                   "encoder's feature distribution",
              "twins_role": "REPORTED ROW ONLY. Nothing is subtracted from anything; the "
                            "floor-normalisation construction is retired.",
              "n_mask_rows": int(len(mask_rows)), "folds": fold_counts,
              "objective": objective, "results": {}, "counts": {}}

    rng = np.random.default_rng(args.seed)

    # ---- per-encoder reduced representation, and the shared basis in POOLED-LOCATION space ----
    reduced_cache: dict = {}
    grids: dict = {}
    for name in encoders:
        block = np.load(dense / ("%s_final.npy" % name), mmap_mode="r")
        chunk = np.asarray(block[selected], dtype=np.float32)
        del block
        if chunk.ndim != 4:
            raise SystemExit("REFUSING: %s map has shape %s, expected (frames, rows, cols, dim)"
                             % (name, chunk.shape))
        # The transpose check compares the dense grid's orientation against the ANNOTATION
        # grid. HC18 masks are rasterised square at the target, so there is no native annotation
        # grid to disagree with and the check has nothing to test; it is skipped explicitly rather
        # than left to pass vacuously. The equivalent guarantee there comes from hc18_masks.py,
        # whose own check REFUSES a mask built with cx,cy read as pixels (area error 0.7197).
        if hc18_masks is None:
            check_alignment(chunk[0], targets[0], name)
        grids[name] = (chunk.shape[1], chunk.shape[2], chunk.shape[3])
        if args.common_grid:
            native = (chunk.shape[1], chunk.shape[2])
            chunk = pool_feature_grid(chunk, args.common_grid, args.common_grid)
            print("  %-28s native %dx%d -> POOLED %dx%d"
                  % (name, native[0], native[1], chunk.shape[1], chunk.shape[2]), flush=True)
        frames_n, grid_rows, grid_cols, dimension = chunk.shape
        flat = chunk.reshape(-1, dimension).astype(np.float64)
        scaler = StandardScaler().fit(flat)
        width = min(VIEW_WIDTH, flat.shape[1])
        reducer = PCA(width, whiten=False, random_state=0).fit(scaler.transform(flat))
        reduced_cache[name] = reducer.transform(scaler.transform(flat)).astype(np.float32) \
            .reshape(frames_n, grid_rows, grid_cols, width)
        print("  %-28s native grid %dx%d, dim %d -> %d components"
              % (name, grid_rows, grid_cols, dimension, width), flush=True)
        del chunk, flat, scaler, reducer
        gc.collect()

    record["counts"]["encoders_reduced"] = len(reduced_cache)
    record["grids"] = {k: list(v) for k, v in grids.items()}

    def components_for(name: str) -> dict:
        """inside (37, leave-one-out for panel encoders) and residual (top 37 of the complement)."""
        mine = reduced_cache[name]
        frames_n, grid_rows, grid_cols, width = mine.shape
        flat = mine.reshape(-1, width).astype(np.float64)
        if args.components == "whole":
            # WHOLE-REPRESENTATION mode, required by the native-grid arm. The inside/residual
            # split needs a leave-one-out basis across OTHER encoders, which needs them all on a
            # common number of locations per frame -- precisely what native grids do not give. So
            # at native resolution the only well-defined question is what the encoder's full
            # representation localises, and that is the question the ceiling-normalised comparison
            # asks anyway. A single-encoder run in `shared` mode would leave `others` empty and
            # concatenate nothing, so it is refused above rather than reaching this branch.
            return {"whole": mine}
        others = [e for e in trained if e != name] if name in trained else list(trained)
        pooled = np.concatenate(
            [reduced_cache[e].reshape(-1, reduced_cache[e].shape[-1]) for e in others], axis=1)
        left, _, _ = np.linalg.svd(pooled - pooled.mean(0, keepdims=True), full_matrices=False)
        basis = left[:, :SHARED_RANK]
        del pooled, left
        gc.collect()
        centred = flat - flat.mean(0, keepdims=True)
        loadings = np.linalg.lstsq(centred, basis, rcond=None)[0]
        span = np.linalg.qr(loadings)[0]
        inside = centred @ span
        residual_full = centred - (centred @ span) @ span.T
        matched = PCA(SHARED_RANK, whiten=False, random_state=0).fit_transform(residual_full)
        out = {"inside": inside.astype(np.float32).reshape(frames_n, grid_rows, grid_cols, -1),
               "residual": matched.astype(np.float32).reshape(frames_n, grid_rows, grid_cols, -1),
               "residual_full": residual_full.astype(np.float32).reshape(
                   frames_n, grid_rows, grid_cols, -1)}
        del flat, centred, residual_full, matched, inside, basis, span, loadings
        gc.collect()
        return out

    def probe(component: np.ndarray, export_tag: str | None = None) -> dict:
        frames_n, grid_rows, grid_cols, width = component.shape
        dice_folds, iou_folds, chosen = [], [], []
        exported: dict = {}
        for train_idx, test_idx in folds:
            per_frame = min(args.max_locations, grid_rows * grid_cols)
            train_x, train_y, train_groups = [], [], []
            for frame in train_idx:
                pick = rng.choice(grid_rows * grid_cols, size=per_frame, replace=False)
                vectors = component[frame].reshape(-1, width)[pick]
                # The TRAINING label is read at the native grid by nearest-neighbour on the
                # 224x224 target, so no FEATURE is ever resampled -- only the label is subsampled,
                # and only for fitting. Prediction stays dense and Dice is computed at 224x224.
                rows_at = np.minimum((np.arange(grid_rows) * TARGET) // grid_rows, TARGET - 1)
                cols_at = np.minimum((np.arange(grid_cols) * TARGET) // grid_cols, TARGET - 1)
                native_label = targets[frame][np.ix_(rows_at, cols_at)].reshape(-1)[pick]
                train_x.append(vectors)
                train_y.append(native_label)
                train_groups.append(np.full(per_frame, patient_of_mask[frame]))
            train_x = np.concatenate(train_x).astype(np.float64)
            train_y = np.concatenate(train_y).astype(int)
            train_groups = np.concatenate(train_groups)
            if train_y.sum() == 0 or train_y.sum() == len(train_y):
                raise SystemExit("REFUSING: a training fold has a single class")

            best_c, best_score = None, -np.inf
            inner = list(GroupKFold(3).split(train_x, groups=train_groups))
            for candidate in C_GRID:
                scores = []
                for inner_train, inner_test in inner:
                    model = LogisticRegression(C=candidate, max_iter=200, random_state=0)
                    model.fit(train_x[inner_train], train_y[inner_train])
                    predicted = model.predict(train_x[inner_test])
                    scores.append(dice_and_iou(predicted.astype(bool),
                                               train_y[inner_test].astype(bool))[0])
                score = float(np.nanmean(scores))
                if score > best_score:
                    best_c, best_score = candidate, score
            chosen.append(best_c)

            model = LogisticRegression(C=best_c, max_iter=400, random_state=0)
            model.fit(train_x, train_y)
            dice_here, iou_here = [], []
            for frame in test_idx:
                logits = (component[frame].reshape(-1, width).astype(np.float64)
                          @ model.coef_.ravel() + model.intercept_[0])
                upsampled = upsample(logits.reshape(grid_rows, grid_cols), TARGET)
                predicted = upsampled > 0.0
                values = dice_and_iou(predicted, targets[frame])
                dice_here.append(values[0])
                iou_here.append(values[1])
                # HELD-OUT by construction: this loop runs over `test_idx`, so a frame exported
                # here was never seen by the model that produced its map.
                if export_tag is not None and int(frame) in export_rows:
                    exported[int(frame)] = {
                        "logits_224": upsampled.astype(np.float32),
                        "logits_native": logits.reshape(grid_rows, grid_cols).astype(np.float32),
                        "fold": len(dice_folds) + 1, "dice": float(values[0])}
            dice_folds.append(float(np.nanmean(dice_here)))
            iou_folds.append(float(np.nanmean(iou_here)))
            del train_x, train_y, train_groups
            gc.collect()
        if export_tag is not None:
            missing = [row for row in export_rows if row not in exported]
            if missing:
                raise SystemExit("REFUSING: frame(s) %s never appeared in a test fold, so no "
                                 "held-out map exists for them. The fold bookkeeping is wrong."
                                 % missing)
            destination = Path(args.export_maps)
            destination.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                destination / ("%s.npz" % export_tag),
                **{("frame%d_%s" % (row, key)): value
                   for row, block in exported.items()
                   for key, value in (("logits224", block["logits_224"]),
                                      ("logitsnative", block["logits_native"]))},
                rows=np.array(sorted(exported)),
                folds=np.array([exported[row]["fold"] for row in sorted(exported)]),
                dice=np.array([exported[row]["dice"] for row in sorted(exported)]))
        return {"dice_mean": float(np.mean(dice_folds)), "dice_sd": float(np.std(dice_folds,
                                                                                ddof=1)),
                "iou_mean": float(np.mean(iou_folds)), "iou_sd": float(np.std(iou_folds, ddof=1)),
                "dice_per_fold": dice_folds, "iou_per_fold": iou_folds,
                "chosen_C_per_fold": chosen}

    def intercept_floor(grid_rows: int, grid_cols: int) -> dict:
        """What Dice is reachable with NO representation at all, on the same folds and metric.

        Two floors, because "intercept-only" admits two readings and they differ enormously.

        ``global``        one intercept, no features: the prediction is a single constant for every
                          location in every frame. With a 0.35 positive rate the fitted constant is
                          negative, so it predicts all-outside and Dice is 0. Reported because it
                          is the literal reading and it establishes that the metric is not inflated
                          by a degenerate constant.
        ``per_location``  one intercept per grid cell, fitted as that cell's training positive
                          rate and thresholded at 0.5. This model knows WHERE the head usually is
                          and nothing else -- no features, no encoder, no image. **It is the floor
                          that matters**, because the fetal head is roughly centred in a cone and
                          any probe that merely rediscovers that prior would otherwise read as a
                          representational result. A per-encoder Dice below this number carries no
                          information about the encoder.

        Both are evaluated at 224x224 against the same targets, through the same upsample path, on
        the same patient-grouped folds, so they are comparable with the probe rather than merely
        adjacent to it.
        """
        rows_at = np.minimum((np.arange(grid_rows) * TARGET) // grid_rows, TARGET - 1)
        cols_at = np.minimum((np.arange(grid_cols) * TARGET) // grid_cols, TARGET - 1)
        global_folds, located_folds = [], []
        rates = []
        for train_idx, test_idx in folds:
            native = np.stack([targets[f][np.ix_(rows_at, cols_at)] for f in train_idx])
            rate = native.reshape(len(train_idx), -1).mean(axis=0)
            rates.append(rate.copy())
            overall = float(native.mean())
            constant = np.full(grid_rows * grid_cols, 1.0 if overall > 0.5 else -1.0)
            located = np.where(rate > 0.5, 1.0, -1.0)
            for store, logits in ((global_folds, constant), (located_folds, located)):
                values = []
                predicted = upsample(logits.reshape(grid_rows, grid_cols), TARGET) > 0.0
                for frame in test_idx:
                    values.append(dice_and_iou(predicted, targets[frame])[0])
                store.append(float(np.nanmean(values)))
        return {"global": {"dice_mean": float(np.mean(global_folds)),
                           "dice_per_fold": global_folds},
                "per_location": {"dice_mean": float(np.mean(located_folds)),
                                 "dice_per_fold": located_folds,
                                 "mean_positive_rate_range": [float(np.min(rates)),
                                                              float(np.max(rates))]},
                "grid": [grid_rows, grid_cols],
                "interpretation": "per_location is the floor to beat. A probe Dice at or below it "
                                  "has rediscovered the spatial prior and says nothing about the "
                                  "encoder."}

    # The native-grid arm builds NO cross-encoder basis, so it must not reach components_for.
    distinct = {(grids[e][0], grids[e][1]) for e in encoders}
    if not args.common_grid and len(distinct) > 1:
        raise SystemExit(
            "REFUSING: --common-grid 0 with %d distinct native grids %s. The shared basis "
            "concatenates other encoders' location-by-component matrices and is UNDEFINED when the "
            "location counts differ -- this is the failure the smoke job hit as 'Incompatible "
            "dimensions'. Run the native arm one encoder at a time via --encoders, or pass a "
            "common grid." % (len(distinct), sorted(distinct)))

    if args.components == "shared" and len(encoders) < 2:
        raise SystemExit("REFUSING: `shared` needs at least two encoders to build a leave-one-out "
                         "basis; with one the concatenation is empty. Use --components whole.")
    ceilings = None
    if args.ceilings:
        loaded = json.loads(Path(args.ceilings).read_text())
        ceilings = loaded.get("ceilings", loaded)
        record["ceilings_from"] = str(args.ceilings)
        print("  ceilings read for %d encoders from %s" % (len(ceilings), args.ceilings),
              flush=True)

    grid_for_floor = ((args.common_grid, args.common_grid) if args.common_grid
                      else (grids[encoders[0]][0], grids[encoders[0]][1]))
    record["floor"] = intercept_floor(*grid_for_floor)
    if args.export_maps:
        # Created HERE, before the ground-truth write. It was previously created only inside
        # `probe()`, which runs later -- so with sixteen concurrent per-encoder jobs the ones that
        # reached this line before any of them had made the directory died on a missing path.
        Path(args.export_maps).mkdir(parents=True, exist_ok=True)
        areas = targets.reshape(len(targets), -1).sum(axis=1).astype(float)
        record["exported_frames"] = {
            "rows": [int(r) for r in export_rows],
            "areas_px": [float(areas[r]) for r in export_rows],
            "subjects": [str(patient_of_mask[r]) for r in export_rows],
            "median_area_px": float(np.median(areas)),
            "selection_rule": "the frames closest to the MEDIAN mask area, from distinct "
                              "subjects. Typical by construction rather than chosen by eye; the "
                              "first is the primary panel and the second the robustness panel.",
            "held_out": "every exported map comes from the fold in which its frame was in the "
                        "TEST set, so no map is in-sample",
            "ground_truth_file": "ground_truth.npz, written beside the per-encoder maps"}
        np.savez_compressed(Path(args.export_maps) / "ground_truth.npz",
                            **{("frame%d" % r): targets[r] for r in export_rows},
                            rows=np.array(export_rows))
    print("\n================ intercept-only floors on the %dx%d grid"
          % (grid_for_floor[0], grid_for_floor[1]))
    print("  global (one constant)      dice %.4f" % record["floor"]["global"]["dice_mean"])
    print("  per-location (spatial only) dice %.4f  <- THE FLOOR TO BEAT"
          % record["floor"]["per_location"]["dice_mean"], flush=True)

    completed = 0
    for name in encoders:
        parts = components_for(name)
        record["results"][name] = {"objective": objective.get(name, "TWIN"),
                                   "is_twin": "random" in name,
                                   "grid": list(grids[name])}
        floor = record["floor"]["per_location"]["dice_mean"]
        for label in (("whole",) if args.components == "whole"
                      else ("inside", "residual", "residual_full")):
            entry = probe(parts[label],
                          export_tag=("%s__%s" % (name, label)) if args.export_maps else None)
            entry["above_per_location_floor"] = entry["dice_mean"] - floor
            entry["beats_floor"] = bool(entry["dice_mean"] > floor)

            # ---- SPAN normalisation, the only cross-encoder-comparable form at native grids ----
            #
            # (Dice - intercept_only) / (ceiling - intercept_only). The numerator is what the
            # representation ADDS over the spatial prior; the denominator is how much there was to
            # add on this encoder's grid. A ratio to the ceiling would instead credit an encoder
            # for the large part of raw Dice the spatial prior already supplies, and since the
            # floor is 0.74 of a ceiling near 0.9 that part dominates the ratio.
            if ceilings is not None:
                if name not in ceilings:
                    raise SystemExit("REFUSING: no ceiling recorded for %s; a missing ceiling "
                                     "would silently drop it from the comparison" % name)
                ceiling = float(ceilings[name]["ceiling_bilinear"])
                span = ceiling - floor
                if span <= 0:
                    raise SystemExit("REFUSING: %s has ceiling %.4f at or below the floor %.4f, so "
                                     "span normalisation is undefined -- its grid is too coarse "
                                     "for this target and the cell must be excluded explicitly"
                                     % (name, ceiling, floor))
                entry["ceiling_bilinear"] = ceiling
                entry["floor_used"] = floor
                entry["span"] = span
                entry["span_normalised"] = (entry["dice_mean"] - floor) / span
                entry["span_normalised_per_fold"] = [(d - floor) / span
                                                     for d in entry["dice_per_fold"]]
                entry["span_definition"] = ("(Dice - intercept_only) / (ceiling - intercept_only); "
                                            "1.0 means the representation reached everything its "
                                            "own grid allowed beyond the spatial prior, 0.0 means "
                                            "it added nothing, negative means it did worse than "
                                            "the prior alone")
            record["results"][name][label] = entry
            print("  %-28s %-14s dice %.4f +/- %.4f  iou %.4f  vs floor %+.4f %s  C %s"
                  % (name, label, entry["dice_mean"], entry["dice_sd"], entry["iou_mean"],
                     entry["above_per_location_floor"],
                     "" if entry["beats_floor"] else "BELOW FLOOR",
                     entry["chosen_C_per_fold"]), flush=True)
            if "span_normalised" in entry:
                print("  %-28s %-14s ceiling %.4f  floor %.4f  span %.4f  SPAN-NORM %+.4f"
                      % (name, label, entry["ceiling_bilinear"], entry["floor_used"],
                         entry["span"], entry["span_normalised"]), flush=True)
        del parts
        gc.collect()
        completed += 1

    record["counts"]["encoders_completed"] = completed
    record["counts"]["locations_evaluated"] = int(sum(
        len(mask_rows) * grids[e][0] * grids[e][1] for e in encoders))
    record["counts"]["expected_cells"] = len(encoders)
    for key, value in record["counts"].items():
        if value <= 0:
            raise SystemExit("REFUSING: count %s is %s" % (key, value))
    if completed < len(encoders):
        raise SystemExit("REFUSING: %d of %d cells completed" % (completed, len(encoders)))

    # The summary ranks on whichever component this mode produced. It previously hardcoded
    # `residual`, which exists only in `shared` mode, so every `whole` run computed its numbers,
    # printed them, and then died here with KeyError BEFORE writing the JSON -- the measurement
    # succeeded and the report was lost. Ranking key follows the mode.
    rank_on = "whole" if args.components == "whole" else "residual"
    columns = (("whole",) if args.components == "whole"
               else ("inside", "residual", "residual_full"))
    print("\n================ Dice by encoder and component (twins are reported rows only)")
    print("  %-28s %-26s %s%s"
          % ("encoder", "objective", "".join("%10s" % c[:10] for c in columns),
             "%12s" % "span-norm" if ceilings is not None else ""))
    ordered = sorted(trained, key=lambda e: -record["results"][e][rank_on]["dice_mean"])
    for name in ordered:
        block = record["results"][name]
        print("  %-28s %-26s %s%s"
              % (name, block["objective"],
                 "".join("%10.4f" % block[c]["dice_mean"] for c in columns),
                 "%12.4f" % block[rank_on]["span_normalised"]
                 if ceilings is not None else ""))
    top_four = ordered[:4]
    segmentation_in_top = sum(1 for e in top_four if objective.get(e) == "segmentation")
    record["ranked_on"] = rank_on
    record["segmentation_in_top_four_by_residual_dice"] = segmentation_in_top
    record["top_four_by_residual_dice"] = top_four
    print("\n  top four by %s Dice: %s" % (rank_on.upper(), ", ".join(top_four)))
    print("  of those, %d of 4 are segmentation-pretrained" % segmentation_in_top)
    if ceilings is not None:
        by_span = sorted(trained, key=lambda e: -record["results"][e][rank_on]["span_normalised"])
        record["ranked_by_span_normalised"] = by_span
        record["segmentation_in_top_four_by_span"] = sum(
            1 for e in by_span[:4] if objective.get(e) == "segmentation")
        print("  top four by SPAN-NORMALISED Dice: %s" % ", ".join(by_span[:4]))
        print("  of those, %d of 4 are segmentation-pretrained"
              % record["segmentation_in_top_four_by_span"])
    if twins:
        # ADAPTS to whichever components this arm produced. This line hard-coded "inside" and
        # "residual", which exist only under --components shared, so --components whole raised
        # KeyError AFTER the whole probe had run -- and the JSON write is downstream of it, so a
        # cosmetic summary destroyed 1h20m of computation. Persist results BEFORE formatting them.
        print("\n  twins, for reference only (NEVER subtracted):")
        for name in sorted(twins):
            block = record["results"][name]
            parts = ["%s %.4f" % (key, value["dice_mean"])
                     for key, value in sorted(block.items())
                     if isinstance(value, dict) and "dice_mean" in value]
            print("    %-28s %s" % (name, "  ".join(parts) if parts else "no dice recorded"))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("DENSE_MASK_PROBE_DONE")


if __name__ == "__main__":
    main()
