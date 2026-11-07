#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""A capacity ladder of plain convolutional autoencoders. Does agreement rise or fall with width?

**THE PREDICTION, FIXED BEFORE ANY NUMBER EXISTS.** A reconstruction objective must preserve what
carries the most PIXEL VARIANCE, which in this cohort is brightness and gross layout -- exactly what
the shared subspace has been measured to contain (brightness +0.2347 corrected margin, scanner
+0.1654, plane +0.0999, sub-plane +0.0486). **So the NARROWEST autoencoder should agree with the
panel MOST, and agreement should FALL as the bottleneck widens. PRH predicts the opposite.** The
direction of the effect is the test; either outcome is a result.

**THE CONFOUND, which cannot be removed and is therefore stated in the output.** These
autoencoders are trained on this cohort; the sixteen panel encoders are not. So autoencoder-to-panel
agreement is IN-DOMAIN where every other agreement figure in this project is out-of-domain. It is a
property of the design rather than a nuisance to control for, and it biases the comparison in a
direction that FLATTERS the autoencoders. Any reading that compares autoencoder-to-panel agreement
with panel-to-panel agreement inherits that bias.

**The architecture is deliberately plain and identical across widths.** Four stride-2 convolutional
blocks down, a single linear map to the bottleneck, and the mirror back up. Only the bottleneck
width changes, so capacity is the only varying quantity -- not depth, not kernel size, not
normalisation. The pooled feature is the bottleneck activation.

**THREE-WAY patient-disjoint split, and the middle block exists because of a measured defect.** The
first version of this script passed the ANALYSIS rows as `train_one`'s `holdout_rows`, so every
rung's weights were early-stopped on the very 4,878 frames the agreement is then measured on.
Patient-disjoint from training, so no fetus leaked -- but each rung was SELECTED for those frames.
That is not a level shift that cancels across rungs: **selection pressure scales with capacity**, a
width-256 model fits 4,878 specific frames far more closely than a width-8 model can, so the bias is
a function of the exact variable every within-ladder trend is plotted against and can bend a curve
rather than shift it.

The fix keeps the analysis block FIXED and carves early stopping out of the training patients:

    all patients  ->  train patients (60%)  ->  fit patients      (train minus early-stop)
                                            ->  early-stop patients (`--stop-share` of train)
                  ->  analysis patients (40%, UNTOUCHED)

So the 4,878 analysis rows are identical to the contaminated run's and the two are comparable
rung-for-rung; only the fitting set shrinks. All three blocks are asserted pairwise patient-disjoint
and the script REFUSES on any overlap. Both the early-stop MSE and the analysis MSE are reported per
rung, because their gap IS the selection bias and it is the quantity the defect was about.

**Two capacity axes, selected by `--axis`.** `width` varies the bottleneck with the channel stack
fixed; `parameters` fixes the bottleneck and scales every convolutional channel by one global
multiplier with DEPTH HELD CONSTANT, which is the axis that answers whether convergence tracks model
size rather than code size. Only one changes per run, and the resolved value of every rung's
parameter count is printed rather than assumed.

**Reconstruction loss per width anchors the capacity axis to something measurable.** Parameter count
alone would not distinguish a width that learned from one that did not; held-out reconstruction MSE
does.

**Frames are cached once, masked and resized, before any training.** One pass over 12,058 images at
128x128 uint8 is 197 MB and makes six trainings cheap; re-reading JPEGs per epoch per width would
dominate the cost and measure the filesystem rather than the model.

`--timing-probe` trains the narrowest and widest rungs for a few epochs and reports seconds per
epoch for each, so the full ladder can be costed before it is started rather than after.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

WIDTHS = (2, 4, 8, 16, 32, 64, 128, 256)
"""Bottleneck rungs. 2 and 4 were added on 1 Nov to TEST the compression hypothesis: they are the
only rungs where the proposed pressure is stronger than at width 8, so they are the only rungs that
can turn the lone positive excess at width 8 into the end of a trend."""
SIDE = 128
"""Input side. Fixed across widths; the only varying quantity is the bottleneck."""


def cache_frames(paths, base, side: int, out_path: Path) -> np.ndarray:
    """Masked, greyscale, resized frames as uint8. Cached: six trainings reuse one pass."""
    from PIL import Image
    if out_path.exists():
        array = np.load(out_path)
        print("frames read from %s %s" % (out_path, array.shape), flush=True)
        return array
    array = np.zeros((len(paths), side, side), dtype=np.uint8)
    for index, path in enumerate(paths):
        masked = base(Image.open(path), path)
        array[index] = np.asarray(
            masked.convert("L").resize((side, side), Image.BILINEAR), dtype=np.uint8)
        if index % 2000 == 0:
            print("  frames %d/%d" % (index, len(paths)), flush=True)
    np.save(out_path, array)
    print("cached %s to %s" % (array.shape, out_path), flush=True)
    return array


BASE_CHANNELS = (32, 64, 128, 256)
"""Convolutional stack of the width axis. DEPTH, not capacity: the parameter axis scales these four
numbers by one multiplier and never adds or removes a block."""


def scaled_channels(channel_mult: float) -> tuple:
    if channel_mult <= 0:
        raise SystemExit("REFUSING: channel_mult must be positive, got %r" % channel_mult)
    return tuple(max(1, int(round(c * channel_mult))) for c in BASE_CHANNELS)


def count_parameters(width: int, side: int, channel_mult: float) -> int:
    """Parameter count WITHOUT instantiating on a device, so a ladder can be solved before it runs.

    Counted from the same constructor the training path uses rather than from a formula, because a
    formula would silently drift from the architecture the moment either changes.
    """
    model = build_model(width, side, channel_mult)
    return int(sum(p.numel() for p in model.parameters()))


def solve_multiplier(target: int, width: int, side: int,
                     low: float = 0.02, high: float = 24.0, tolerance: float = 0.004) -> dict:
    """Find the channel multiplier whose parameter count lands on `target`.

    Bisection on a monotone integer-valued function. The RESOLVED count is returned alongside the
    multiplier and both are printed, never assumed: the channel widths are rounded to integers, so
    the achievable counts are a lattice and an exact target is generally not on it. The caller
    reports what it got rather than what it asked for -- the standing rule that a parameter whose
    default silently substitutes a different value must print the resolved value.
    """
    lowest, highest = count_parameters(width, side, low), count_parameters(width, side, high)
    if not lowest <= target <= highest:
        raise SystemExit("REFUSING: target %d parameters is outside the achievable range "
                         "[%d, %d] at multipliers [%g, %g]" % (target, lowest, highest, low, high))
    for _ in range(80):
        middle = 0.5 * (low + high)
        got = count_parameters(width, side, middle)
        if abs(got - target) <= tolerance * target:
            break
        if got < target:
            low = middle
        else:
            high = middle
    else:
        middle = 0.5 * (low + high)
        got = count_parameters(width, side, middle)
    return {"target_parameters": int(target), "channel_mult": float(middle),
            "resolved_parameters": int(got),
            "relative_error": float((got - target) / target),
            "channels": list(scaled_channels(middle))}


def build_model(width: int, side: int, channel_mult: float = 1.0):
    import torch
    from torch import nn

    scaled = scaled_channels(channel_mult)
    channels = (1,) + scaled
    reduced = side // (2 ** (len(channels) - 1))
    flat = channels[-1] * reduced * reduced

    class Autoencoder(nn.Module):
        """Plain, and identical at every width except the two linear maps at the bottleneck."""

        def __init__(self):
            super().__init__()
            down = []
            for position in range(len(channels) - 1):
                down += [nn.Conv2d(channels[position], channels[position + 1], 4, 2, 1),
                         nn.ReLU(inplace=True)]
            self.down = nn.Sequential(*down)
            self.to_code = nn.Linear(flat, width)
            self.from_code = nn.Linear(width, flat)
            up = []
            for position in range(len(channels) - 1, 0, -1):
                up += [nn.ConvTranspose2d(channels[position], channels[position - 1], 4, 2, 1)]
                if position > 1:
                    up += [nn.ReLU(inplace=True)]
            self.up = nn.Sequential(*up)
            self.reduced, self.last = reduced, channels[-1]

        def encode(self, image):
            return self.to_code(self.down(image).flatten(1))

        def forward(self, image):
            code = self.encode(image)
            grid = self.from_code(code).view(-1, self.last, self.reduced, self.reduced)
            return self.up(grid), code

    return Autoencoder()


def mse_on(model, frames: np.ndarray, rows: np.ndarray, batch: int, device: str) -> float:
    """Reconstruction MSE on an arbitrary row block, with no gradient and no selection."""
    import torch
    from torch import nn

    loss_fn = nn.MSELoss()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            chunk = torch.from_numpy(frames[rows[start:start + batch]]).float() \
                .div_(255.0).unsqueeze(1).to(device)
            rebuilt, _ = model(chunk)
            total += float(loss_fn(rebuilt, chunk)) * len(chunk)
    return total / len(rows)


def train_one(width: int, frames: np.ndarray, fit_rows: np.ndarray, stop_rows: np.ndarray,
              max_epochs: int, patience: int, batch: int, device: str, seed: int,
              channel_mult: float = 1.0, analysis_rows: np.ndarray | None = None) -> dict:
    """Train to CONVERGENCE, not to a fixed budget.

    A fixed epoch count would under-train the wide rungs -- larger models converge more slowly --
    and turn a capacity comparison into a training-budget comparison. Early stopping on the
    EARLY-STOP block's MSE with a stated patience, and the final epoch is reported per rung so the
    budget is visible rather than assumed equal.

    `stop_rows` is the early-stopping block and `analysis_rows` is scored once, AFTER selection, and
    never consulted by the stopping rule. The caller must keep them patient-disjoint; this function
    will not re-derive the split, but it does REFUSE if the two blocks share a row index, because
    that is the exact defect the three-way split was introduced to remove and it must not be
    reachable by passing the same array twice.
    """
    import copy

    import torch
    from torch import nn

    if analysis_rows is not None and np.intersect1d(stop_rows, analysis_rows).size:
        raise SystemExit("REFUSING: early-stop and analysis blocks share %d row(s); selecting on "
                         "the analysis rows is the defect this split exists to remove"
                         % np.intersect1d(stop_rows, analysis_rows).size)
    holdout_rows = stop_rows

    torch.manual_seed(seed)
    model = build_model(width, frames.shape[1], channel_mult).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    parameters = int(sum(p.numel() for p in model.parameters()))

    train_rows = fit_rows
    train_data = torch.from_numpy(frames[train_rows]).float().div_(255.0).unsqueeze(1)
    holdout = torch.from_numpy(frames[holdout_rows]).float().div_(255.0).unsqueeze(1)
    per_epoch, history = [], []
    best, best_epoch, best_state, waited = float("inf"), 0, None, 0
    for epoch in range(max_epochs):
        model.train()
        started = time.time()
        order = torch.randperm(len(train_data))
        total = 0.0
        for start in range(0, len(order), batch):
            chunk = train_data[order[start:start + batch]].to(device)
            optimiser.zero_grad()
            rebuilt, _ = model(chunk)
            loss = loss_fn(rebuilt, chunk)
            loss.backward()
            optimiser.step()
            total += float(loss) * len(chunk)
        per_epoch.append(time.time() - started)
        model.eval()
        with torch.no_grad():
            held = 0.0
            for start in range(0, len(holdout), batch):
                chunk = holdout[start:start + batch].to(device)
                rebuilt, _ = model(chunk)
                held += float(loss_fn(rebuilt, chunk)) * len(chunk)
        held /= len(holdout)
        history.append({"epoch": epoch + 1, "train_mse": total / len(train_data),
                        "holdout_mse": held, "seconds": per_epoch[-1]})
        if held < best - 1e-7:
            best, best_epoch, waited = held, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        if (epoch + 1) % 10 == 0 or waited >= patience:
            print("    width %-4d epoch %3d train %.6f holdout %.6f best %.6f @%d waited %d"
                  % (width, epoch + 1, history[-1]["train_mse"], held, best, best_epoch,
                     waited), flush=True)
        if waited >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    # Scored AFTER selection, on rows the stopping rule never saw. The GAP between these two is the
    # selection bias, which is the whole reason the three-way split exists; reporting both makes it
    # a measured number per rung rather than an argument.
    analysis_mse = (mse_on(model, frames, analysis_rows, batch, device)
                    if analysis_rows is not None else None)
    record = {"width": width, "parameters": parameters, "channel_mult": float(channel_mult),
              "channels": list(scaled_channels(channel_mult)),
              "n_fit_frames": int(len(fit_rows)), "n_stop_frames": int(len(stop_rows)),
              "epochs_run": len(history), "best_epoch": best_epoch,
              "stopped_early": bool(len(history) < max_epochs),
              "patience": patience, "max_epochs": max_epochs,
              "seconds_per_epoch_mean": float(np.mean(per_epoch)),
              "seconds_per_epoch_median": float(np.median(per_epoch)),
              "final_train_mse": history[-1]["train_mse"],
              "best_stop_mse": best,
              "best_holdout_mse": best,
              "history": history, "model": model}
    if analysis_mse is not None:
        record["analysis_mse"] = analysis_mse
        record["selection_gap"] = analysis_mse - best
        print("    width %-4d mult %.4g  params %10d  stop MSE %.6f  analysis MSE %.6f  "
              "gap %+.6f" % (width, channel_mult, parameters, best, analysis_mse,
                             record["selection_gap"]), flush=True)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--frame-cache", required=True)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--widths", type=int, nargs="*", default=list(WIDTHS))
    ap.add_argument("--epochs", type=int, default=400, help="MAX epochs; early stopping decides")
    ap.add_argument("--k", type=int, default=49, help="neighbours for mutual k-NN")
    ap.add_argument("--shared-rank", type=int, default=37,
                    help="rank of the 16-encoder shared basis for the inside-share test. 37 is "
                         "the derived majority criterion (sharedness >= 0.5, i.e. at least 8 of "
                         "16 encoders span the direction), not the inherited 50.")
    ap.add_argument("--patience", type=int, default=15,
                    help="epochs without holdout improvement before stopping")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--train-share", type=float, default=0.6)
    ap.add_argument("--panel-twin-cache", default=None,
                    help="directory holding POOLED untrained panel twins as E_<name><suffix>.npy "
                         "on the SAME rows and the SAME host as the trained panel. This is the "
                         "MATCHED comparator for the specificity control: the sixteen untrained "
                         "twins carry the panel's architectural diversity without its training, "
                         "whereas an autoencoder's OWN twin shares its architecture and so hands "
                         "the wide rungs an advantage the panel comparison structurally cannot "
                         "have. Omitted means the arm is SKIPPED and recorded as skipped -- it is "
                         "never silently substituted by the own-twin numbers.")
    ap.add_argument("--panel-twin-suffix", default="-random_s0",
                    help="filename suffix of a panel twin. Printed and resolved per encoder; a "
                         "missing file REFUSES rather than shortening the panel.")
    ap.add_argument("--bootstrap-draws", type=int, default=20000)
    ap.add_argument("--stop-share", type=float, default=0.25,
                    help="share of the TRAINING patients held out for early stopping. Carved from "
                         "the training side so the analysis block stays identical to the earlier "
                         "run; the analysis rows are never a stopping criterion.")
    ap.add_argument("--axis", choices=("width", "parameters"), default="width",
                    help="which capacity axis the ladder varies. 'width' moves the bottleneck "
                         "with the channel stack fixed; 'parameters' fixes the bottleneck at "
                         "--fixed-width and scales every convolutional channel by one global "
                         "multiplier with DEPTH HELD CONSTANT.")
    ap.add_argument("--parameter-targets", type=float, nargs="*",
                    default=[0.5e6, 2e6, 10e6, 40e6, 87e6, 160e6],
                    help="parameter-count rungs for --axis parameters. The achievable counts are a "
                         "lattice because channel widths are integers, so the RESOLVED count is "
                         "reported per rung and the target is not quoted as if it were reached.")
    ap.add_argument("--fixed-width", type=int, default=64,
                    help="bottleneck held constant along the parameter axis. 64 is the width at "
                         "which the width ladder's own curves had already plateaued, so the "
                         "parameter axis is not confounded with an unsaturated bottleneck.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timing-probe", action="store_true",
                    help="train only the narrowest and widest rungs, few epochs, and report "
                         "seconds per epoch so the ladder can be costed before it starts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.experiments.detector_masks import masking_transform

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    cache = Path(args.cache)
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[keep]
    patient = np.asarray(np.load(Path(args.labels), allow_pickle=True)["patient"])[keep]
    n = int(keep.sum())

    store = source.masks(Path(args.masks), args.cohort)
    index_of = source.frame_index(args.listing, args.cohort)
    frames = cache_frames(paths, masking_transform(store, index_of, "no-text"), SIDE,
                          Path(args.frame_cache))
    if len(frames) != n:
        raise SystemExit("REFUSING: frame cache has %d rows, cohort has %d" % (len(frames), n))

    # THREE-WAY PATIENT-GROUPED split. The analysis block is the complement of the training
    # patients and is derived FIRST with the same seed and the same permutation as the earlier
    # two-way run, so the 4,878 analysis rows are byte-identical to the contaminated ladder's and
    # the two are comparable rung for rung. Early stopping is then carved out of the TRAINING
    # patients, which shrinks the fitting set and touches nothing on the analysis side.
    rng = np.random.default_rng(args.seed)
    patients = np.unique(patient)
    shuffled = rng.permutation(patients)
    cut = int(round(args.train_share * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    train_rows = np.flatnonzero(np.array([p in train_patients for p in patient]))
    analysis_rows = np.flatnonzero(np.array([p not in train_patients for p in patient]))

    train_ordered = shuffled[:cut]
    stop_cut = int(round(args.stop_share * len(train_ordered)))
    if stop_cut < 1 or stop_cut >= len(train_ordered):
        raise SystemExit("REFUSING: --stop-share %g gives %d early-stop patients out of %d"
                         % (args.stop_share, stop_cut, len(train_ordered)))
    stop_patients = set(train_ordered[-stop_cut:].tolist())
    fit_patients = set(train_ordered[:-stop_cut].tolist())
    fit_rows = np.flatnonzero(np.array([p in fit_patients for p in patient]))
    stop_rows = np.flatnonzero(np.array([p in stop_patients for p in patient]))

    blocks = {"fit": (fit_patients, fit_rows), "stop": (stop_patients, stop_rows),
              "analysis": (set(np.setdiff1d(patients, shuffled[:cut]).tolist()), analysis_rows)}
    for first, second in itertools.combinations(sorted(blocks), 2):
        shared_patients = blocks[first][0] & blocks[second][0]
        shared_rows = np.intersect1d(blocks[first][1], blocks[second][1])
        if shared_patients or shared_rows.size:
            raise SystemExit("REFUSING: %s and %s share %d patient(s) and %d row(s)"
                             % (first, second, len(shared_patients), shared_rows.size))
    covered = sum(len(rows) for _, rows in blocks.values())
    if covered != n:
        raise SystemExit("REFUSING: the three blocks cover %d of %d rows" % (covered, n))
    if np.intersect1d(fit_rows, analysis_rows).size or np.intersect1d(stop_rows,
                                                                     analysis_rows).size:
        raise SystemExit("REFUSING: analysis rows reachable from training")

    print("%d frames, %d patients -> THREE-WAY patient-disjoint split" % (n, len(patients)))
    print("  fit      %6d frames / %5d patients   (weights)" % (len(fit_rows), len(fit_patients)))
    print("  stop     %6d frames / %5d patients   (early stopping ONLY)"
          % (len(stop_rows), len(stop_patients)))
    print("  analysis %6d frames / %5d patients   (every reported agreement number)"
          % (len(analysis_rows), len(patients) - len(train_patients)))
    print("  all three pairwise disjoint in BOTH patients and row indices; they partition the "
          "%d rows exactly" % n, flush=True)

    # ---- the ladder, resolved BEFORE any training so the whole design is printed up front ----
    #
    # Both axes produce the same object: a list of (label, bottleneck, channel multiplier). The
    # width axis moves the bottleneck at multiplier 1; the parameter axis fixes the bottleneck and
    # bisects the multiplier onto each target count. Nothing downstream branches on the axis, so a
    # rung is a rung and the agreement code is shared rather than duplicated.
    # Every rung carries a RUNG ID: an integer that is unique within the ladder and orders it by
    # increasing capacity. On the width axis the id IS the bottleneck width, so nothing changes. On
    # the parameter axis the id is the resolved parameter count, because the bottleneck is constant
    # there and would collide. Downstream code keys caches, per-pair tables and figure labels off
    # the id alone and never needs to know which axis produced it.
    if args.axis == "width":
        requested = ([min(args.widths), max(args.widths)] if args.timing_probe else args.widths)
        ladder = [{"rung_id": w, "width": w, "channel_mult": 1.0} for w in requested]
    else:
        targets = args.parameter_targets
        if args.timing_probe:
            targets = [min(targets), max(targets)]
        ladder = []
        print("\nsolving the parameter ladder at fixed bottleneck %d, depth fixed at %d blocks:"
              % (args.fixed_width, len(BASE_CHANNELS)), flush=True)
        for target in targets:
            solved = solve_multiplier(int(round(target)), args.fixed_width, SIDE)
            solved.update({"rung_id": solved["resolved_parameters"], "width": args.fixed_width})
            ladder.append(solved)
            print("  target %13d -> mult %.5f -> RESOLVED %13d  (%+.3f%%)  channels %s"
                  % (solved["target_parameters"], solved["channel_mult"],
                     solved["resolved_parameters"],
                     100.0 * solved["relative_error"], solved["channels"]), flush=True)
        monotone = all(ladder[i]["resolved_parameters"] < ladder[i + 1]["resolved_parameters"]
                       for i in range(len(ladder) - 1))
        if not monotone:
            raise SystemExit("REFUSING: resolved parameter counts are not strictly increasing; "
                             "two targets collapsed onto the same channel lattice point")
        eighty_seven = [r["resolved_parameters"] for r in ladder
                        if 86e6 <= r["resolved_parameters"] <= 90e6]
        record_band = eighty_seven or None
        print("  rung(s) landing inside the 86-90M band: %s" % (eighty_seven or "NONE"), flush=True)
        if record_band is None:
            print("  NOTE: no rung lands in 86-90M; the comparison to a ViT-B-sized model is not "
                  "available from this ladder and must not be claimed.", flush=True)

    # NAME, not an identity: `widths` now holds the rung ids. On the width axis they are widths; on
    # the parameter axis they are resolved parameter counts. Kept under this name so the agreement,
    # per-pair and figure code below is shared verbatim between the two axes.
    widths = [rung["rung_id"] for rung in ladder]
    epochs = (3 if args.timing_probe else args.epochs)
    print("\n%s: axis %s, %d rungs, ids %s, %d epochs each, batch %d, device %s"
          % ("TIMING PROBE" if args.timing_probe else "FULL LADDER", args.axis, len(ladder),
             widths, epochs, args.batch, args.device), flush=True)

    record = {"design": __doc__, "side": SIDE, "axis": args.axis,
              "widths_requested": list(args.widths),
              "widths_run": widths, "ladder": ladder, "fixed_width": args.fixed_width,
              "base_channels": list(BASE_CHANNELS),
              "epochs": epochs, "batch": args.batch,
              "n_frames": n, "n_train_frames": int(len(train_rows)),
              "n_fit_frames": int(len(fit_rows)), "n_stop_frames": int(len(stop_rows)),
              "n_analysis_frames": int(len(analysis_rows)),
              "n_train_patients": len(train_patients),
              "n_fit_patients": len(fit_patients), "n_stop_patients": len(stop_patients),
              "stop_share": args.stop_share, "train_share": args.train_share,
              "patient_overlap": 0,
              "split": "THREE-WAY patient-disjoint: fit / early-stop / analysis. The analysis "
                       "block is derived first from the same seed and permutation as the earlier "
                       "two-way run, so its rows are identical and the two ladders are comparable "
                       "rung for rung; early stopping is carved out of the TRAINING patients. The "
                       "earlier run selected every rung on the analysis rows, and because "
                       "selection pressure scales with capacity that bias was a function of the "
                       "very axis the trends are plotted against -- so this retrain settles the "
                       "TRENDS, not only the levels.",
              "timing_probe": bool(args.timing_probe),
              "confound": "THE AUTOENCODERS ARE TRAINED ON THIS COHORT AND THE SIXTEEN PANEL "
                          "ENCODERS ARE NOT. Autoencoder-to-panel agreement is therefore "
                          "IN-DOMAIN where every other agreement figure in this project is "
                          "out-of-domain. This is a property of the design, cannot be removed, "
                          "and biases the comparison in a direction that FLATTERS the "
                          "autoencoders.",
              "prediction": "A reconstruction objective preserves what carries the most pixel "
                            "variance -- here brightness and gross layout, which is what the "
                            "shared subspace was measured to contain. So the NARROWEST "
                            "autoencoder should agree with the panel MOST and agreement should "
                            "FALL as the bottleneck widens. PRH predicts the opposite. Recorded "
                            "before any number existed.",
              "rungs": {}}

    for rung in ladder:
        rung_id, width, mult = rung["rung_id"], rung["width"], rung["channel_mult"]
        print("\n  ---- rung %d (bottleneck %d, channel mult %.5f)"
              % (rung_id, width, mult), flush=True)
        result = train_one(width, frames, fit_rows, stop_rows,
                           epochs, args.patience, args.batch, args.device, args.seed,
                           channel_mult=mult, analysis_rows=analysis_rows)
        result["rung_id"] = rung_id
        result["bottleneck"] = width
        if args.axis == "parameters":
            result["target_parameters"] = rung["target_parameters"]
            result["resolved_parameters"] = rung["resolved_parameters"]
            if result["parameters"] != rung["resolved_parameters"]:
                raise SystemExit("REFUSING: rung %d solved to %d parameters but the trained model "
                                 "has %d" % (rung_id, rung["resolved_parameters"],
                                             result["parameters"]))
        model = result.pop("model")
        if not args.timing_probe:
            import torch
            model.eval()
            codes = np.zeros((n, width), dtype=np.float32)
            with torch.no_grad():
                for start in range(0, n, args.batch):
                    chunk = torch.from_numpy(frames[start:start + args.batch]).float() \
                        .div_(255.0).unsqueeze(1).to(args.device)
                    codes[start:start + args.batch] = model.encode(chunk).cpu().numpy()
            destination = Path(args.out).parent / ("E_AE%d.npy" % rung_id)
            np.save(destination, codes)
            result["features"] = str(destination)
            print("    wrote %s %s" % (destination, codes.shape), flush=True)
        record["rungs"][str(rung_id)] = result
        del model

    # ---- agreement, ALL of it on the 4,878 ANALYSIS frames ----
    #
    # Specification 1: the panel's own 111 cross-architecture pairs are RECOMPUTED on these same
    # rows, so the panel baseline and the autoencoder comparison sit on identical data. Comparing
    # autoencoder agreement at n = 4,878 against the panel's at n = 12,058 would be the sample-size
    # error this project has already made twice -- once against the literature, once across lattice
    # conditions. The full-cohort figure is reported beside it so the difference is visible.
    if not args.timing_probe:
        # itertools now comes from module scope: the split checks above need it as well, and a
        # function-local import here shadowed it and made those checks raise UnboundLocalError.

        from representation_analysis.experiments.matched_floor import MatchedFloor
        from representation_analysis.similarity import Similarity
        from representation_analysis.space import ReleaseSpace
        from knn_measures import top_k_indices, mutual_knn_sparse

        similarity = Similarity(config)
        builder = ReleaseSpace(config, width=150, prescale="standardise")
        floor = MatchedFloor(config)
        panel = sorted(floor.table)
        k = args.k

        def grams_for(matrix: np.ndarray):
            gram = similarity.linear_gram(matrix)
            return gram, top_k_indices(gram, k), similarity.debiased_hsic(gram, gram)

        def agreement(first, second) -> dict:
            gram_a, knn_a, self_a = first
            gram_b, knn_b, self_b = second
            scale = np.sqrt(self_a * self_b)
            return {"mutual_knn": mutual_knn_sparse(knn_a, knn_b, k),
                    "cka": (float(similarity.debiased_hsic(gram_a, gram_b) / scale)
                            if scale > 0 else float("nan"))}

        analysis = analysis_rows
        print("\n================ agreement on the %d ANALYSIS frames, k=%d"
              % (len(analysis), k), flush=True)

        def paired_interval(first: list, second: list | None, draws: int,
                            seed: int = 0) -> dict:
            """Percentile interval on a mean, or on a PAIRED difference of two means.

            The sixteen per-encoder values are not independent draws from a population of
            encoders, so this interval is a statement about resampling THIS panel and nothing
            wider. It is reported because a point estimate on sixteen pairs is the same shape as
            the five-encoder residual exception that was already withdrawn once: a lone positive
            rung with no interval is not reportable.

            When `second` is given the resampling is PAIRED -- encoder i's trained and untrained
            values are drawn together -- because the two arms differ only in training and the
            pairing removes the between-encoder variance that would otherwise swamp the
            difference. When `second` is None the interval is on `first`'s mean alone.
            """
            rng_boot = np.random.default_rng(seed)
            left = np.asarray(first, dtype=np.float64)
            if second is None:
                stat = left
            else:
                right = np.asarray(second, dtype=np.float64)
                if left.shape != right.shape:
                    raise SystemExit("REFUSING: paired bootstrap over %d and %d values"
                                     % (left.size, right.size))
                stat = left - right
            picks = rng_boot.integers(0, stat.size, size=(draws, stat.size))
            means = stat[picks].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            return {"mean": float(stat.mean()), "ci95": [float(low), float(high)],
                     "n_pairs": int(stat.size), "draws": int(draws),
                     "excludes_zero": bool(low > 0.0 or high < 0.0),
                     "scope": "resampling of THESE %d panel encoders, not of encoders in general"
                              % stat.size}

        # ---- the MATCHED comparator for the specificity control ----
        #
        # Loaded here, before any rung, so a missing file fails in seconds rather than after the
        # whole ladder has trained. The own-twin arm is kept either way: it answers a DIFFERENT
        # question (is a wide autoencoder approaching its own architectural prior?) and that is
        # worth reporting beside the matched one rather than instead of it.
        panel_twin_sub = {}
        twin_cache = Path(args.panel_twin_cache) if args.panel_twin_cache else None
        if twin_cache is not None:
            print("\n  panel twins from %s with suffix %r" % (twin_cache, args.panel_twin_suffix),
                  flush=True)
            for name in panel:
                path = twin_cache / ("E_%s%s.npy" % (name, args.panel_twin_suffix))
                if not path.exists():
                    raise SystemExit(
                        "REFUSING: panel twin %s does not exist. A shortened panel would make the "
                        "matched control a different population from the trained panel, which is "
                        "exactly the comparison error this arm exists to fix." % path)
                block = np.load(path)
                rows = block[keep] if len(block) == len(keep) else block
                if len(rows) != n:
                    raise SystemExit("REFUSING: panel twin %s has %d rows, cohort has %d"
                                     % (path, len(rows), n))
                panel_twin_sub[name] = grams_for(
                    builder.build("%s%s" % (name, args.panel_twin_suffix),
                                  rows[analysis]).unwhitened)
                del block, rows
                gc.collect()
            twin_pairs = [p for p in itertools.combinations(panel, 2)
                          if floor.table[p[0]] != floor.table[p[1]]]
            twin_values = [agreement(panel_twin_sub[a], panel_twin_sub[b]) for a, b in twin_pairs]
            record["panel_twin_baseline"] = {
                "n_encoders": len(panel_twin_sub), "suffix": args.panel_twin_suffix,
                "cache": str(twin_cache), "n_pairs": len(twin_pairs),
                "mutual_knn_mean": float(np.mean([v["mutual_knn"] for v in twin_values])),
                "cka_mean": float(np.mean([v["cka"] for v in twin_values]))}
            print("  panel TWIN cross-architecture (n=%d): mutual k-NN %.6f  CKA %.6f"
                  % (len(analysis), record["panel_twin_baseline"]["mutual_knn_mean"],
                     record["panel_twin_baseline"]["cka_mean"]), flush=True)
        else:
            record["panel_twin_baseline"] = {
                "status": "SKIPPED -- no --panel-twin-cache given",
                "consequence": "the specificity control runs against each autoencoder's OWN "
                               "untrained twin only. That comparator shares the autoencoder's "
                               "architecture while the panel does not, so part of any rise it "
                               "shows is a wide autoencoder approaching its own architectural "
                               "prior -- an advantage the panel comparison structurally cannot "
                               "have. The own-twin trend therefore CANNOT settle whether "
                               "AE-vs-panel rises faster than a matched control."}
            print("\n  panel twin arm SKIPPED: no --panel-twin-cache. The own-twin control is NOT "
                  "a substitute and the record says so.", flush=True)

        panel_full, panel_sub = {}, {}
        for name in panel:
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))
            rows = block[keep] if len(block) == len(keep) else block
            panel_full[name] = grams_for(builder.build(name, rows).unwhitened)
            panel_sub[name] = grams_for(builder.build(name, rows[analysis]).unwhitened)
            del block, rows
            gc.collect()
        pairs = [p for p in itertools.combinations(panel, 2)
                 if floor.table[p[0]] != floor.table[p[1]]]
        baseline = {}
        for label, store in (("full_cohort_12058", panel_full), ("analysis_4878", panel_sub)):
            values = [agreement(store[a], store[b]) for a, b in pairs]
            baseline[label] = {
                "n_pairs": len(pairs), "n_rows": (n if label.endswith("12058")
                                                  else int(len(analysis))),
                "mutual_knn_mean": float(np.mean([v["mutual_knn"] for v in values])),
                "cka_mean": float(np.mean([v["cka"] for v in values]))}
            print("  panel cross-architecture (%-18s n=%5d): mutual k-NN %.6f  CKA %.6f"
                  % (label, baseline[label]["n_rows"], baseline[label]["mutual_knn_mean"],
                     baseline[label]["cka_mean"]), flush=True)
        record["panel_baseline"] = baseline
        del panel_full
        gc.collect()

        import torch
        rungs = {}
        for width in widths:
            entry = record["rungs"][str(width)]
            trained = np.load(Path(args.out).parent / ("E_AE%d.npy" % width))[analysis]
            # The MATCHED UNTRAINED network: same architecture, same bottleneck, same channel
            # multiplier, no training. This is what reconstruction training ADDS over the
            # architectural prior AT IDENTICAL CAPACITY -- and "matched" is load-bearing. Omitting
            # the multiplier here (as this line did before the parameter axis existed) leaves the
            # twin at mult 1.0 while the trained rung is at 8x, so the pair would differ in BOTH
            # training and architecture and the difference would be attributed to training. It
            # raises nothing, because both models have the same bottleneck and the same output
            # shape; the standing rule is that a parameter whose default silently substitutes a
            # different value must print the resolved value, so it is printed.
            twin_mult = float(entry["channel_mult"])
            twin_bottleneck = int(entry.get("bottleneck", entry["width"]))
            torch.manual_seed(args.seed + 9973)
            naive = build_model(twin_bottleneck, SIDE, twin_mult).to(args.device).eval()
            twin_parameters = int(sum(p.numel() for p in naive.parameters()))
            if twin_parameters != entry["parameters"]:
                raise SystemExit("REFUSING: rung %d has %d parameters but its untrained twin has "
                                 "%d; the twin is not matched"
                                 % (width, entry["parameters"], twin_parameters))
            entry["twin_channel_mult"] = twin_mult
            entry["twin_parameters"] = twin_parameters
            print("    twin matched: bottleneck %d, mult %.5f, %d parameters (= trained rung)"
                  % (twin_bottleneck, twin_mult, twin_parameters), flush=True)
            # BOTTLENECK, not the rung id. On the parameter axis the loop variable is a parameter
            # count, so allocating (n, width) here would ask for an 87-million-column array.
            codes = np.zeros((n, twin_bottleneck), dtype=np.float32)
            with torch.no_grad():
                for start in range(0, n, args.batch):
                    chunk = torch.from_numpy(frames[start:start + args.batch]).float() \
                        .div_(255.0).unsqueeze(1).to(args.device)
                    codes[start:start + args.batch] = naive.encode(chunk).cpu().numpy()
            del naive
            untrained = codes[analysis]
            trained_g = grams_for(builder.build("AE%d" % width, trained).unwhitened)
            untrained_g = grams_for(builder.build("AE%d-rand" % width, untrained).unwhitened)

            against_panel = {name: agreement(trained_g, panel_sub[name]) for name in panel}
            naive_panel = {name: agreement(untrained_g, panel_sub[name]) for name in panel}
            against_twins = ({name: agreement(trained_g, panel_twin_sub[name]) for name in panel}
                             if panel_twin_sub else {})
            entry["agreement"] = {
                "k": k, "n_rows": int(len(analysis)),
                "trained_vs_panel_mutual_knn_mean": float(np.mean(
                    [v["mutual_knn"] for v in against_panel.values()])),
                "trained_vs_panel_cka_mean": float(np.mean(
                    [v["cka"] for v in against_panel.values()])),
                "untrained_vs_panel_mutual_knn_mean": float(np.mean(
                    [v["mutual_knn"] for v in naive_panel.values()])),
                "untrained_vs_panel_cka_mean": float(np.mean(
                    [v["cka"] for v in naive_panel.values()])),
                "trained_vs_untrained": agreement(trained_g, untrained_g),
                "per_encoder_trained": against_panel,
                "per_encoder_untrained": naive_panel}

            # ---- THE SPECIFICITY CONTROL, both comparators side by side ----
            #
            # The question is whether AE-vs-panel rises FASTER than a matched control, and the
            # comparator decides the answer. Against the autoencoder's own twin, a wide rung is
            # partly measured against its own architectural prior. Against the sixteen untrained
            # PANEL twins, the control has the panel's architectural diversity and no training,
            # which is the only comparator that makes "faster than control" a claim about
            # training rather than about architecture matching.
            excess = {}
            for measure in ("mutual_knn", "cka"):
                trained_values = [against_panel[name][measure] for name in panel]
                own = float(entry["agreement"]["trained_vs_untrained"][measure])
                panel_mean = paired_interval(trained_values, None, args.bootstrap_draws,
                                             args.seed + 11)
                shifted = [panel_mean["ci95"][0] - own, panel_mean["ci95"][1] - own]
                block = {
                    "panel_mean": panel_mean,
                    "vs_own_twin": {
                        "excess": panel_mean["mean"] - own,
                        "own_twin_value": own,
                        "ci95": shifted,
                        "excludes_zero": bool(shifted[0] > 0.0 or shifted[1] < 0.0),
                        "interval_basis": "bootstrap over the sixteen AE-vs-panel pairs with the "
                                          "own-twin value held FIXED -- it is a single pair and "
                                          "has no pairing to resample, so this interval UNDERSTATES "
                                          "the uncertainty in the difference and must not be read "
                                          "as a significance test"}}
                if panel_twin_sub:
                    twin_values_here = [against_twins[name][measure] for name in panel]
                    block["vs_panel_twins"] = paired_interval(
                        trained_values, twin_values_here, args.bootstrap_draws, args.seed + 13)
                    block["vs_panel_twins"]["panel_twin_mean"] = float(np.mean(twin_values_here))
                    block["vs_panel_twins"]["comparator"] = (
                        "MATCHED: sixteen untrained panel twins, same architectural diversity as "
                        "the panel, no training. Paired per encoder.")
                excess[measure] = block
            entry["specificity"] = excess
            if panel_twin_sub:
                entry["agreement"]["per_encoder_panel_twins"] = against_twins
                entry["agreement"]["trained_vs_panel_twins_mutual_knn_mean"] = float(np.mean(
                    [v["mutual_knn"] for v in against_twins.values()]))
                entry["agreement"]["trained_vs_panel_twins_cka_mean"] = float(np.mean(
                    [v["cka"] for v in against_twins.values()]))
            rungs[width] = (trained_g, untrained_g,
                            builder.build("AE%d" % width, trained).unwhitened,
                            builder.build("AE%d-rand" % width, untrained).unwhitened)
            a = entry["agreement"]
            print("  width %-4d vs panel: mknn %.6f CKA %.6f | untrained %.6f / %.6f | "
                  "trained-vs-untrained mknn %.6f"
                  % (width, a["trained_vs_panel_mutual_knn_mean"], a["trained_vs_panel_cka_mean"],
                     a["untrained_vs_panel_mutual_knn_mean"], a["untrained_vs_panel_cka_mean"],
                     a["trained_vs_untrained"]["mutual_knn"]), flush=True)
            own_block = entry["specificity"]["mutual_knn"]["vs_own_twin"]
            print("            excess vs OWN twin   %+.6f [%+.6f, %+.6f]%s"
                  % (own_block["excess"], own_block["ci95"][0], own_block["ci95"][1],
                     "  excludes 0" if own_block["excludes_zero"] else ""), flush=True)
            if "vs_panel_twins" in entry["specificity"]["mutual_knn"]:
                matched = entry["specificity"]["mutual_knn"]["vs_panel_twins"]
                print("            excess vs PANEL twins %+.6f [%+.6f, %+.6f]%s  (MATCHED)"
                      % (matched["mean"], matched["ci95"][0], matched["ci95"][1],
                         "  excludes 0" if matched["excludes_zero"] else ""), flush=True)
            del trained, untrained, codes
            gc.collect()

        # ---- ITEM 5, THE SHARPEST TEST: how much of each autoencoder lands INSIDE the
        # sixteen-encoder shared basis? If a pixel-reconstruction model at bottleneck width 8 sits
        # squarely inside the subspace sixteen foundation models share, that subspace IS image
        # statistics and we can say so directly rather than inferring it from probe margins.
        #
        # The quantity is the share of the autoencoder's variance captured by projecting onto the
        # shared basis. Reported against (a) a rank-matched RANDOM-direction control and (b) the
        # same quantity for the sixteen panel encoders, so there is a reference on both sides.
        shared_rank = args.shared_rank
        panel_views = {}
        for name in panel:
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))
            rows = block[keep] if len(block) == len(keep) else block
            panel_views[name] = builder.build(name, rows[analysis]).unwhitened
            del block, rows
        concatenated = np.concatenate([panel_views[name] for name in panel], axis=1)
        left, _, _ = np.linalg.svd(concatenated, full_matrices=False)
        shared_basis = left[:, :min(shared_rank, left.shape[1])]
        del concatenated, left
        gc.collect()
        rng_share = np.random.default_rng(args.seed + 4242)
        random_basis = np.linalg.qr(
            rng_share.normal(size=(len(analysis), shared_basis.shape[1])))[0]

        def inside_share(matrix: np.ndarray, basis: np.ndarray) -> float:
            """Share of a representation's variance lying in the span of `basis` (orthonormal)."""
            centred = matrix - matrix.mean(0, keepdims=True)
            total = float(np.sum(centred ** 2))
            if total <= 0:
                return float("nan")
            return float(np.sum((basis.T @ centred) ** 2) / total)

        inside = {"shared_rank": int(shared_basis.shape[1]),
                  "basis": "left singular vectors of the 16 concatenated 150-component views, on "
                           "the analysis frames",
                  "control": "rank-matched random orthonormal basis of the same dimension",
                  "panel": {}, "autoencoders": {}, "untrained": {}}
        # LEAVE-ONE-OUT for the panel. Each encoder contributed its view to the full basis, so a
        # full-basis inside-share is IN-SAMPLE for the panel and OUT-of-sample for the
        # autoencoders -- the difference would be the fit, not the representation. So each panel
        # encoder is measured against a basis built from the other FIFTEEN; the autoencoders,
        # which contributed nothing, are measured against the full sixteen.
        for name in panel:
            others = [e for e in panel if e != name]
            block = np.concatenate([panel_views[e] for e in others], axis=1)
            loo_left, _, _ = np.linalg.svd(block, full_matrices=False)
            loo_basis = loo_left[:, :shared_basis.shape[1]]
            inside["panel"][name] = {
                "shared_leave_one_out": inside_share(panel_views[name], loo_basis),
                "shared_in_sample": inside_share(panel_views[name], shared_basis),
                "random": inside_share(panel_views[name], random_basis)}
            del block, loo_left, loo_basis
            gc.collect()
        inside["panel_basis"] = "leave-one-out: 15 views, the held-out encoder projected"
        inside["autoencoder_basis"] = "full 16 views; the autoencoders contributed nothing to it"
        print("\n================ ITEM 5: variance share INSIDE the 16-encoder shared basis "
              "(rank %d)" % shared_basis.shape[1], flush=True)
        panel_shared = [v["shared_leave_one_out"] for v in inside["panel"].values()]
        panel_in_sample = [v["shared_in_sample"] for v in inside["panel"].values()]
        panel_random = [v["random"] for v in inside["panel"].values()]
        print("  panel, LEAVE-ONE-OUT: shared %.4f [%.4f-%.4f]  random %.4f"
              % (float(np.mean(panel_shared)), float(np.min(panel_shared)),
                 float(np.max(panel_shared)), float(np.mean(panel_random))), flush=True)
        print("  panel, in-sample (for contrast only): %.4f -- the in-sample advantage is %.4f"
              % (float(np.mean(panel_in_sample)),
                 float(np.mean(panel_in_sample)) - float(np.mean(panel_shared))), flush=True)
        print("  %-8s %12s %12s %12s %12s %12s"
              % ("width", "AE shared", "AE random", "AE margin", "rand-net", "vs panel"))
        for width in widths:
            trained_matrix = builder.build(
                "AE%d" % width,
                np.load(Path(args.out).parent / ("E_AE%d.npy" % width))[analysis]).unwhitened
            naive_matrix = rungs[width][3]
            entry_in = {
                "shared": inside_share(trained_matrix, shared_basis),
                "random": inside_share(trained_matrix, random_basis),
                "untrained_shared": inside_share(naive_matrix, shared_basis),
                "untrained_random": inside_share(naive_matrix, random_basis)}
            entry_in["margin"] = entry_in["shared"] - entry_in["random"]
            entry_in["relative_to_panel_mean"] = (entry_in["shared"]
                                                  / float(np.mean(panel_shared)))
            inside["autoencoders"][str(width)] = entry_in
            record["rungs"][str(width)]["inside_shared_basis"] = entry_in
            print("  %-8d %12.4f %12.4f %+12.4f %12.4f %11.2fx"
                  % (width, entry_in["shared"], entry_in["random"], entry_in["margin"],
                     entry_in["untrained_shared"], entry_in["relative_to_panel_mean"]),
                  flush=True)
            del trained_matrix
            gc.collect()
        # PER-DIRECTION alignment: how much of each autoencoder lies along shared direction 1,
        # 2, ... If a width-8 model covers the top directions (shared by 15 of 16 encoders) and
        # the tail not at all, the top of the shared spectrum is pixel statistics and the curve
        # shows it rather than the probe margins arguing it.
        per_direction = {}
        for width in widths:
            matrix = rungs[width][2]
            centred = matrix - matrix.mean(0, keepdims=True)
            total = float(np.sum(centred ** 2))
            along = (shared_basis.T @ centred)
            per_direction[str(width)] = (np.sum(along ** 2, axis=1) / total).tolist()
        control_direction = {}
        for width in widths:
            matrix = rungs[width][3]
            centred = matrix - matrix.mean(0, keepdims=True)
            total = float(np.sum(centred ** 2))
            control_direction[str(width)] = (
                np.sum((shared_basis.T @ centred) ** 2, axis=1) / total).tolist()
        inside["per_direction_trained"] = per_direction
        inside["per_direction_untrained"] = control_direction
        print("\n  per-direction share, first 6 directions and the tail mean:")
        print("  %-8s %s %12s" % ("width", "".join("%9s" % ("d%d" % (i + 1)) for i in range(6)),
                                  "tail mean"))
        for width in widths:
            values = np.asarray(per_direction[str(width)])
            print("  %-8d %s %12.5f"
                  % (width, "".join("%9.5f" % v for v in values[:6]),
                     float(values[6:].mean())))
        record["inside_shared_basis"] = inside
        del panel_views
        gc.collect()

        # ---- ITEM 3: agreement AMONG the autoencoders. No pretraining confound at all: same
        # data, same objective, same architecture, only capacity varying. If any part of this
        # project can test the scaling claim cleanly, it is this.
        among = {}
        for first, second in itertools.combinations(sorted(widths), 2):
            among["%d|%d" % (first, second)] = agreement(rungs[first][0], rungs[second][0])
        record["among_autoencoders"] = {
            "n_pairs": len(among), "pairs": among,
            "mutual_knn_mean": float(np.mean([v["mutual_knn"] for v in among.values()])),
            "cka_mean": float(np.mean([v["cka"] for v in among.values()])),
            "note": "no pretraining confound: same data, same objective, same architecture, only "
                    "capacity varies"}
        print("\n================ ITEM 3: agreement AMONG the autoencoders (%d pairs)"
              % len(among), flush=True)
        print("  mutual k-NN %.6f   CKA %.6f   (no pretraining confound)"
              % (record["among_autoencoders"]["mutual_knn_mean"],
                 record["among_autoencoders"]["cka_mean"]), flush=True)
        for key, value in sorted(among.items()):
            print("    %-12s mknn %.6f  CKA %.6f" % (key, value["mutual_knn"], value["cka"]))

        # ---- ITEM 1: the autoencoder's OWN capability, measured exactly as the panel's ----
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler

        plane_all = np.load(Path(args.labels), allow_pickle=True)["plane"][keep].astype(int)
        sub_folds = list(GroupKFold(5).split(np.zeros(len(analysis)),
                                             groups=patient[analysis]))
        print("\n================ ITEM 1: autoencoder capability, measured as the panel's is")
        print("  %-8s %14s %16s %14s" % ("width", "holdout MSE", "plane accuracy", "epochs"))
        for width in widths:
            codes = builder.build(
                "AE%d" % width,
                np.load(Path(args.out).parent / ("E_AE%d.npy" % width))[analysis]).unwhitened
            labels = plane_all[analysis]
            scores = []
            for train_idx, test_idx in sub_folds:
                scaler = StandardScaler().fit(codes[train_idx])
                model = LogisticRegression(**{"C": 0.1, "max_iter": 2000,
                                              "random_state": 0}).fit(
                    scaler.transform(codes[train_idx]), labels[train_idx])
                scores.append(float(balanced_accuracy_score(
                    labels[test_idx], model.predict(scaler.transform(codes[test_idx])))))
            entry = record["rungs"][str(width)]
            entry["capability_plane_accuracy"] = float(np.mean(scores))
            entry["capability_per_fold"] = scores
            print("  %-8d %14.6f %16.4f %14d"
                  % (width, entry["best_holdout_mse"], entry["capability_plane_accuracy"],
                     entry["epochs_run"]), flush=True)
            del codes
            gc.collect()

        # ---- PANEL COMPETENCE ON THE SAME 4,878 ROWS ----
        #
        # The ladder's capability came from these analysis frames and the panel's came from all
        # 12,058, so the two were not comparable: a difference in accuracy could be a difference in
        # the evaluation population. This recomputes the panel's plane probe with the SAME rows,
        # the SAME patient-grouped folds and the SAME probe hyperparameters, and reports both so
        # the size of the population effect is visible rather than assumed negligible. It is a
        # recomputation of an existing quantity on matched frames, not a new analysis arm.
        print("\n================ PANEL competence, recomputed on the %d analysis rows"
              % len(analysis), flush=True)
        print("  %-16s %16s %16s %12s" % ("encoder", "plane acc (4878)", "plane acc (12058)",
                                          "difference"))
        panel_competence = {}
        full_folds = list(GroupKFold(5).split(np.zeros(n), groups=patient))
        for name in panel:
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))
            rows = block[keep] if len(block) == len(keep) else block
            per_population = {}
            for label, subset, fold_set in (("analysis_4878", analysis, sub_folds),
                                            ("full_cohort_12058", np.arange(n), full_folds)):
                codes = builder.build(name, rows[subset]).unwhitened
                labels = plane_all[subset]
                scores = []
                for train_idx, test_idx in fold_set:
                    scaler = StandardScaler().fit(codes[train_idx])
                    model = LogisticRegression(**{"C": 0.1, "max_iter": 2000,
                                                  "random_state": 0}).fit(
                        scaler.transform(codes[train_idx]), labels[train_idx])
                    scores.append(float(balanced_accuracy_score(
                        labels[test_idx], model.predict(scaler.transform(codes[test_idx])))))
                per_population[label] = {"mean": float(np.mean(scores)), "per_fold": scores,
                                         "n_rows": int(len(subset))}
                del codes
            panel_competence[name] = per_population
            print("  %-16s %16.4f %16.4f %+12.4f"
                  % (name, per_population["analysis_4878"]["mean"],
                     per_population["full_cohort_12058"]["mean"],
                     per_population["analysis_4878"]["mean"]
                     - per_population["full_cohort_12058"]["mean"]), flush=True)
            del block, rows
            gc.collect()

        shifts = [panel_competence[e]["analysis_4878"]["mean"]
                  - panel_competence[e]["full_cohort_12058"]["mean"] for e in panel]
        analysis_means = [panel_competence[e]["analysis_4878"]["mean"] for e in panel]
        record["panel_competence"] = {
            "per_encoder": panel_competence,
            "population_shift_mean": float(np.mean(shifts)),
            "population_shift_max_abs": float(np.max(np.abs(shifts))),
            "analysis_mean": float(np.mean(analysis_means)),
            "analysis_range": [float(np.min(analysis_means)), float(np.max(analysis_means))],
            "comparable_to_ladder": "the ladder's capability_plane_accuracy and the "
                                    "analysis_4878 column are now scored on identical frames, "
                                    "identical folds and an identical probe; the full-cohort "
                                    "column is kept only to show how much of any earlier gap was "
                                    "population rather than encoder."}
        print("\n  mean population shift %+.4f, largest absolute shift %.4f"
              % (record["panel_competence"]["population_shift_mean"],
                 record["panel_competence"]["population_shift_max_abs"]))
        print("  panel plane accuracy on the analysis rows: mean %.4f, range [%.4f, %.4f]"
              % (record["panel_competence"]["analysis_mean"],
                 record["panel_competence"]["analysis_range"][0],
                 record["panel_competence"]["analysis_range"][1]), flush=True)

        # ---- MDS of the panel with the autoencoders placed in it ----
        from sklearn.manifold import MDS
        names = list(panel) + ["AE%d" % w for w in widths] + ["AE%d-rand" % w for w in widths]
        stores = dict(panel_sub)
        for width in widths:
            stores["AE%d" % width] = rungs[width][0]
            stores["AE%d-rand" % width] = rungs[width][1]
        size = len(names)
        matrix = np.zeros((size, size))
        for i in range(size):
            for j in range(i + 1, size):
                value = agreement(stores[names[i]], stores[names[j]])["cka"]
                matrix[i, j] = matrix[j, i] = value
        distance = np.sqrt(np.clip(1.0 - matrix, 0.0, None))
        np.fill_diagonal(distance, 0.0)
        placed = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
                     normalized_stress="auto").fit(distance)
        record["mds"] = {"names": names, "coordinates": placed.embedding_.tolist(),
                         "stress": float(placed.stress_),
                         "dissimilarity": "sqrt(1 - debiased linear CKA), on the analysis frames",
                         "cka_matrix": matrix.tolist()}
        print("\n  MDS placed %d points (16 panel + %d trained + %d untrained), stress %.4f"
              % (size, len(widths), len(widths), placed.stress_), flush=True)

        # ---- PER-PAIR MATRICES. A mean over sixteen hides the thing worth seeing: WHICH panel
        # encoders are closest to a pixel-reconstruction model is the claim about image statistics
        # stated directly. Every cell is saved; these are small matrices and the figures come from
        # the per-pair structure.
        from representation_analysis.encoders import registry

        objective = {}
        for name in panel:
            try:
                objective[name] = str(getattr(registry.get(name), "objective", "UNRECORDED"))
            except Exception:
                objective[name] = "UNRECORDED"

        panel_internal_mean = {}
        for name in panel:
            others = [agreement(panel_sub[name], panel_sub[e])
                      for e in panel if e != name and floor.table[e] != floor.table[name]]
            panel_internal_mean[name] = {
                "mutual_knn": float(np.mean([v["mutual_knn"] for v in others])),
                "cka": float(np.mean([v["cka"] for v in others]))}

        matrices = {"ae_vs_panel": {}, "ae_vs_ae": {}, "ae_vs_untrained": {},
                    "panel_internal_mean": panel_internal_mean,
                    "panel_objective": objective,
                    "note": "6x16, 6x6 and 6 untrained cells, both measures, every cell retained"}
        for width in widths:
            matrices["ae_vs_panel"][str(width)] = {
                name: record["rungs"][str(width)]["agreement"]["per_encoder_trained"][name]
                for name in panel}
            matrices["ae_vs_untrained"][str(width)] = \
                record["rungs"][str(width)]["agreement"]["trained_vs_untrained"]
        for first, second in itertools.combinations(sorted(widths), 2):
            matrices["ae_vs_ae"]["%d|%d" % (first, second)] = agreement(
                rungs[first][0], rungs[second][0])
        record["matrices"] = matrices

        for measure in ("cka", "mutual_knn"):
            print("\n================ %s: 6 x 16, every cell. Panel-internal mean beside it."
                  % measure.upper())
            header = "  %-14s %-26s %10s " % ("panel encoder", "objective", "panel mean")
            print(header + "".join("%10s" % ("AE%d" % w) for w in widths))
            for name in sorted(panel, key=lambda e: -np.mean(
                    [matrices["ae_vs_panel"][str(w)][e][measure] for w in widths])):
                cells = "".join("%10.5f" % matrices["ae_vs_panel"][str(w)][name][measure]
                                for w in widths)
                print("  %-14s %-26s %10.5f %s"
                      % (name, objective[name], panel_internal_mean[name][measure], cells))

        print("\n================ ordering per autoencoder, with objective. Two things to look")
        print("  for: are the most autoencoder-like encoders the supervised and denoising ones,")
        print("  and do the four segmentation encoders sit at the bottom?")
        for width in widths:
            cells = matrices["ae_vs_panel"][str(width)]
            ordered = sorted(panel, key=lambda e: -cells[e]["mutual_knn"])
            print("  AE%-4d %s" % (width, " > ".join(
                "%s(%s)" % (e, objective[e][:4]) for e in ordered[:6])))
            bottom = [e for e in ordered[-4:]]
            seg_at_bottom = sum(1 for e in bottom if objective[e] == "segmentation")
            record["rungs"][str(width)]["segmentation_in_bottom_four"] = seg_at_bottom
            print("        bottom four: %s -- %d of 4 are segmentation"
                  % (", ".join(bottom), seg_at_bottom))

        # ---- the capacity axis, parameter count across BOTH populations ----
        panel_params = {}
        try:
            from representation_analysis.encoders_zoo import EncoderZoo
            zoo = EncoderZoo(config)
            for name in panel:
                loaded = zoo.load(name, device="cpu")
                panel_params[name] = int(EncoderZoo.fingerprint(loaded)["n_parameters"])
                del loaded
                gc.collect()
        except Exception as error:
            panel_params = {"error": "%s: %s" % (type(error).__name__, error)}
        record["capacity_axis"] = {
            "autoencoder_parameters": {str(w): record["rungs"][str(w)]["parameters"]
                                       for w in widths},
            "autoencoder_holdout_mse": {str(w): record["rungs"][str(w)]["best_holdout_mse"]
                                        for w in widths},
            "panel_parameters": panel_params,
            "panel_internal_agreement_on_analysis_rows": {
                "mutual_knn": record["panel_baseline"]["analysis_4878"]["mutual_knn_mean"],
                "cka": record["panel_baseline"]["analysis_4878"]["cka_mean"]},
            "two_axes_note": "parameter count is CAPACITY; holdout MSE is what the capacity "
                             "ACHIEVED. The width-8 model has 1.66M parameters and width-256 has "
                             "9.78M -- a 6x parameter ratio against a 3.3x reconstruction ratio -- "
                             "so the two axes are not interchangeable and both are informative.",
            "population_note": "The PANEL is a high-capacity cluster (22M-866M) sitting ABOVE the "
                               "LADDER (1.66M-9.78M); together about 500x. There is no trend to "
                               "find INSIDE the panel -- it occupies one region of the axis and "
                               "the ladder occupies the one below. **Only the "
                               "autoencoder-against-autoencoder curve is a clean capacity "
                               "measurement.** The autoencoder-against-panel curve CROSSES A "
                               "TRAINING-DATA AND OBJECTIVE BOUNDARY and is not."}

        print("\n================ THE PREDICTION: does agreement FALL as the bottleneck widens?")
        print("  %-8s %12s %14s %16s %16s %16s"
              % ("width", "holdout MSE", "epochs", "mknn vs panel", "CKA vs panel",
                 "mknn untrained"))
        for width in widths:
            entry = record["rungs"][str(width)]
            a = entry["agreement"]
            print("  %-8d %12.6f %14s %16.6f %16.6f %16.6f"
                  % (width, entry["best_holdout_mse"],
                     "%d (best %d)" % (entry["epochs_run"], entry["best_epoch"]),
                     a["trained_vs_panel_mutual_knn_mean"], a["trained_vs_panel_cka_mean"],
                     a["untrained_vs_panel_mutual_knn_mean"]))
        ordered = sorted(widths)
        series = [record["rungs"][str(w)]["agreement"]["trained_vs_panel_mutual_knn_mean"]
                  for w in ordered]
        falling = all(b <= a + 1e-9 for a, b in zip(series, series[1:]))
        rising = all(b >= a - 1e-9 for a, b in zip(series, series[1:]))
        record["prediction_outcome"] = {
            "mutual_knn_by_width": dict(zip(map(str, ordered), series)),
            "monotone_falling": bool(falling), "monotone_rising": bool(rising),
            "verdict": ("agreement FALLS monotonically with width: the recorded prediction holds "
                        "and PRH's direction is contradicted" if falling else
                        "agreement RISES monotonically with width: PRH's direction holds and the "
                        "recorded prediction is contradicted" if rising else
                        "agreement is NON-MONOTONIC in width: neither the recorded prediction nor "
                        "PRH's direction is supported as stated")}
        print("\n  %s" % record["prediction_outcome"]["verdict"])
        print("  NOTE: all autoencoder figures are IN-DOMAIN; the panel's are not. See `confound`.")

        # ---- THE MECHANISM, RECORDED AS A HYPOTHESIS AND NOT AS A CONCLUSION ----
        #
        # One mechanism fits three separate measurements, which is why it is worth stating -- and
        # three consistent measurements are not a test, which is why it is stated as a hypothesis.
        # The width-2 and width-4 rungs are what test it: they are the only rungs where the
        # proposed pressure is STRONGER than at width 8, so they are the only rungs that can turn
        # the lone positive excess at width 8 into the end of a trend rather than a single point.
        narrow = sorted(w for w in widths if w <= 8)

        def excess_of(w: int, comparator: str) -> float | None:
            block = record["rungs"][str(w)].get("specificity", {}).get("mutual_knn", {})
            if comparator == "vs_panel_twins":
                return block.get("vs_panel_twins", {}).get("mean")
            return block.get("vs_own_twin", {}).get("excess")

        comparator = ("vs_panel_twins" if panel_twin_sub else "vs_own_twin")
        narrow_excess = {str(w): excess_of(w, comparator) for w in narrow}
        record["compression_hypothesis"] = {
            "status": "HYPOTHESIS, not a conclusion",
            "statement": "A narrow bottleneck is FORCED to discard almost everything and keep "
                         "what reconstructs best, which moves it off the architectural prior and "
                         "onto the directions the panel shares. A wide bottleneck is under no "
                         "such pressure and drifts back toward being a generic function of the "
                         "input. On this account it is COMPRESSION rather than capacity that "
                         "aligns a model with the shared directions.",
            "supporting_measurements": [
                "own-twin agreement overtakes panel agreement above width 8",
                "inside-share falls 0.674 -> 0.247 across the ladder while the matched untrained "
                "net's RISES 0.273 -> 0.340, so at widths 128 and 256 the trained model is LESS "
                "inside the shared basis than an untrained one",
                "the panel-level result that untrained networks agree more than trained ones, "
                "CKA 0.551 against 0.479"],
            "why_not_a_conclusion": "three measurements consistent with one mechanism are not a "
                                    "test of it. Each is also consistent with the weaker reading "
                                    "that wide models simply become less similar to everything, "
                                    "and none of the three varies the proposed cause.",
            "the_test": "the width-2 and width-4 rungs. If compression is the cause, the excess "
                        "over the MATCHED control must GROW as the bottleneck narrows below 8. If "
                        "width 8 stays the only positive rung, the hypothesis is not supported "
                        "and the width-8 excess is a lone point.",
            "comparator_used": comparator,
            "narrow_rung_excess": narrow_excess,
            "rungs_below_8_present": [int(w) for w in narrow if w < 8]}
        if len(narrow) >= 2 and all(v is not None for v in narrow_excess.values()):
            ascending = [narrow_excess[str(w)] for w in narrow]
            grows_as_it_narrows = all(b <= a + 1e-12 for a, b in zip(ascending, ascending[1:]))
            record["compression_hypothesis"]["excess_grows_as_bottleneck_narrows"] = bool(
                grows_as_it_narrows)
            record["compression_hypothesis"]["outcome"] = (
                "SUPPORTED on this axis: the excess over the matched control grows monotonically "
                "as the bottleneck narrows below 8" if grows_as_it_narrows else
                "NOT SUPPORTED: the excess does not grow monotonically as the bottleneck narrows, "
                "so the width-8 value is not the end of a trend")
        else:
            record["compression_hypothesis"]["outcome"] = (
                "UNTESTED: %s" % ("no rung below width 8 was run" if not
                                  [w for w in narrow if w < 8] else
                                  "the matched comparator was unavailable, and the own-twin "
                                  "comparator cannot test a hypothesis about moving OFF the "
                                  "architectural prior because it is itself that prior"))
        print("\n================ compression hypothesis (NOT a conclusion)")
        print("  comparator: %s" % comparator)
        for w in narrow:
            value = narrow_excess[str(w)]
            print("    width %-4d excess %s" % (w, "%+.6f" % value if value is not None else "n/a"))
        print("  outcome: %s" % record["compression_hypothesis"]["outcome"], flush=True)

    # The selection gap is printed beside the cost, because it is the number the retrain exists to
    # produce: stop-block MSE is what the stopping rule saw, analysis MSE is what no rung was
    # selected for, and if the gap GROWS with capacity then the earlier ladder's trends were bent
    # by selection rather than merely offset by it.
    print("\n================ cost and selection gap per rung")
    print("  %-12s %6s %14s %12s %12s %12s %10s"
          % ("rung", "bneck", "parameters", "s/epoch", "stop MSE", "analysis MSE", "gap"))
    for width in widths:
        rung = record["rungs"][str(width)]
        print("  %-12d %6d %14d %12.2f %12.6f %12.6f %+10.6f"
              % (width, rung.get("bottleneck", rung["width"]), rung["parameters"],
                 rung["seconds_per_epoch_mean"], rung["best_stop_mse"],
                 rung.get("analysis_mse", float("nan")),
                 rung.get("selection_gap", float("nan"))))
    gaps = [record["rungs"][str(w)].get("selection_gap") for w in sorted(widths)]
    if all(g is not None for g in gaps) and len(gaps) > 2:
        from scipy.stats import spearmanr
        rho, pvalue = spearmanr(sorted(widths), gaps)
        record["selection_gap_vs_capacity"] = {
            "rung_ids": sorted(widths), "gaps": gaps,
            "spearman_rho": float(rho), "spearman_p": float(pvalue),
            "reading": "a POSITIVE rho means the selection bias grows with capacity, which is "
                       "what makes the earlier contaminated ladder's TRENDS unsafe rather than "
                       "only its levels; a rho near zero would mean the bias was a common offset "
                       "after all and the earlier trends survive."}
        print("\n  selection gap vs capacity: Spearman rho %+.4f (p %.4g)" % (rho, pvalue))
        print("  %s" % record["selection_gap_vs_capacity"]["reading"])

    if args.timing_probe:
        slowest = max(record["rungs"].values(), key=lambda r: r["seconds_per_epoch_mean"])
        per_epoch = slowest["seconds_per_epoch_mean"]
        rung_count = (len(args.parameter_targets) if args.axis == "parameters"
                      else len(args.widths))
        full = per_epoch * args.epochs * rung_count
        record["projected_full_ladder_hours"] = full / 3600.0
        record["projection_basis"] = ("slowest probed rung %d at %.2f s/epoch x %d epochs x %d "
                                      "rungs on the %s axis"
                                      % (slowest["rung_id"], per_epoch, args.epochs, rung_count,
                                         args.axis))
        print("\n  PROJECTION for the full ladder: %.2f GPU hours"
              % record["projected_full_ladder_hours"])
        print("  basis: %s" % record["projection_basis"])
        print("  (upper bound -- it costs every rung at the slowest rung's rate)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    record["provenance"] = config.provenance()
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("AUTOENCODER_LADDER_DONE")


if __name__ == "__main__":
    main()
