#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal
"""One fine-tuning adaptation cell: train, checkpoint, re-embed four cohorts, score.

Corrected against the HPC bundle as measured on 4 November 2026. The differences from the
specification this was written from are deliberate and are listed in CORRECTIONS below; each one
was a measured fact about the bundle, not a preference.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from representation_analysis.encoders.loading import missing_requirements
from representation_analysis.encoders.registry import ENCODERS, get as get_encoder
from representation_analysis.experiments.adaptation import (
    CELL_SCANNERS,
    TRAINING_ARMS,
    Adaptation,
    Recipe,
)
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.training import (
    Augmentation,
    _backbone,
    _optimiser,
    _run_epoch,
    _training_loader,
    embed_all,
)

CORRECTIONS = [
    "cohort sizes: UCL is 424 frames and AFRICAN 450, not 3466 and 1728; four cohorts total "
    "13931 rows, not 18251. Row counts are asserted against the frame lists rather than trusted.",
    "the 15 fine-tunable encoders are the registry's fine_tuned=True set; SD-DIFT is the one "
    "excluded, and that is read from the registry rather than hardcoded.",
    "task index: sorted() puts MOFO before MedSAM ('O' < 'e'), so ids 42-47 are MOFO and 48-53 "
    "MedSAM. The specification's prose table had these two swapped against its own code.",
    "SAM, MedSAM and UltraSAM carry finetune_batch=1 at side=1024 in the registry, so their "
    "cells are hours to days, not 14-18 minutes. They are submitted as a separate array.",
    "FetalCLIP, MOFO, USFM and UltraSAM are Family.LOCAL and need their weights_env variables; "
    "missing_requirements() is checked before anything is trained.",
    "there is no 'gpu' partition on this cluster; the default partition carries every GPU node.",
]

SCANNERS = CELL_SCANNERS
ARMS = TRAINING_ARMS
COHORTS = ("FETAL_PLANES", "HC18", "UCL", "AFRICAN")
COHORT_ROWS = {"FETAL_PLANES": 12058, "HC18": 999, "UCL": 424, "AFRICAN": 450}
FROZEN_CACHE_ROWS = 12400

RECIPES: dict[str, dict] = {
    "DINOv2": {"epochs": 8, "lr": 1e-5},
    "FetalCLIP": {"epochs": 8, "lr": 1e-5},
    "ResNet50": {"epochs": 8, "lr": 1e-3},
    "SAM": {"epochs": 8, "lr": 1e-5},
    "Sup-ViT-B": {"epochs": 8, "lr": 1e-5},
    "USFM": {"epochs": 8, "lr": 1e-4},
    "BiomedCLIP": {"epochs": 20, "lr": 1e-5},
    "CLIP-LAION-B": {"epochs": 20, "lr": 1e-5},
    "ConvNeXt-B": {"epochs": 20, "lr": 1e-4},
    "DINOv2-B": {"epochs": 20, "lr": 1e-5},
    "MAE-B": {"epochs": 20, "lr": 1e-4},
    "MOFO": {"epochs": 20, "lr": 1e-3},
    "MedSAM": {"epochs": 20, "lr": 1e-5},
    "RAD-DINO": {"epochs": 20, "lr": 1e-4},
    "UltraSAM": {"epochs": 20, "lr": 1e-5},
}
RECIPE_SOURCE = (
    "supplied with the task specification, NOT recovered from an inner-fold search in this "
    "bundle: no adaptation cell or recipe record exists under results/, so these pairs are "
    "asserted rather than reproduced. adaptation.py's LEARNING_RATES x EPOCHS grid is the "
    "published selection procedure and this is not it."
)

FINE_TUNABLE = tuple(sorted(e.name for e in ENCODERS if e.fine_tuned))

TASKS: list[tuple[str, str, str]] = [
    (enc, scan, arm) for enc in FINE_TUNABLE for scan in SCANNERS for arm in ARMS
]


def parse_args():
    H = Path("/mnt/beegfs/home/tiago.fernandes")
    B = H / "paper_bundle_20261104"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-id", type=int, default=None, help=f"index into {len(TASKS)} tasks")
    p.add_argument("--encoder", type=str, default=None)
    p.add_argument("--held-out", type=str, default=None, choices=SCANNERS)
    p.add_argument("--arm", type=str, default=None, choices=ARMS)
    p.add_argument("--frame-lists", type=Path, default=B / "frame_lists")
    p.add_argument("--labels", type=Path, default=B / "embeddings/pooled/labels")
    p.add_argument("--frozen-cache", type=Path,
                   default=H / "PyCharmProjects/data_paper_ISBI/fp_emb_notext")
    p.add_argument("--out-dir", type=Path, default=H / "finetune_export")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true", help="print the task table and exit")
    p.add_argument("--preflight", action="store_true", help="check inputs, train nothing, exit")
    p.add_argument("--force", action="store_true", help="recompute a cell that is already done")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="skip the ~0.1-1.4 GB state_dict; embeddings are what gets analysed")
    p.add_argument("--resume-checkpoint", type=Path, default=None,
                   help="load this state_dict and SKIP training, then embed and score. Only "
                        "valid for a checkpoint written after its final epoch: the file carries "
                        "no epoch count, so a partially trained one cannot be detected and would "
                        "be scored as if complete. Never set this from a worker loop.")
    return p.parse_args()


def print_table():
    print(f"{len(TASKS)} tasks over {len(FINE_TUNABLE)} fine-tunable encoders")
    print(f"excluded by registry fine_tuned=False: "
          f"{sorted(e.name for e in ENCODERS if not e.fine_tuned)}")
    for index, (enc, scan, arm) in enumerate(TASKS):
        spec = get_encoder(enc)
        ft_batch = spec.options.get("finetune_batch", spec.options.get("batch", 32))
        print("  %2d  %-13s side=%-5d ft_batch=%-3s ep=%-3d lr=%-6g %-12s %s"
              % (index, enc, spec.side, ft_batch, RECIPES[enc]["epochs"], RECIPES[enc]["lr"],
                 scan, arm))


def cohort_paths(frame_lists: Path, cohort: str) -> list[str]:
    data = np.load(frame_lists / f"{cohort}.npz", allow_pickle=True)
    paths = [str(p) for p in data["path"]]
    expected = COHORT_ROWS[cohort]
    if len(paths) != expected:
        raise SystemExit(f"{cohort}: frame list has {len(paths)} rows, expected {expected}")
    return paths


def done(cell_json: Path, emb_dir: Path) -> bool:
    return cell_json.exists() and all((emb_dir / f"E_{c}.npy").exists() for c in COHORTS)


def claim(out_dir: Path, tag: str, stale_hours: float = 20.0) -> bool:
    """Take an exclusive claim on a cell. False when another live job already holds it.

    More than one worker may be handed overlapping task lists on purpose: the opportunistic A100
    workers get the WHOLE SAM list and rely on this to skip whatever the V100 workers already
    hold, which avoids re-partitioning or cancelling a running worker to add capacity.

    ``mkdir`` is the atomic primitive rather than a check-then-write, because two workers on two
    nodes reach this within the same second and beegfs offers no other cheap exclusion. The claim
    is deliberately NOT released on success: the cell JSON is the completion signal, and a claim
    left behind costs nothing while a claim released early reopens the race.
    """
    claims = out_dir / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    mine = claims / f"{tag}.claim"
    try:
        mine.mkdir()
    except FileExistsError:
        age_hours = (time.time() - mine.stat().st_mtime) / 3600
        owner = mine / "owner.json"
        who = owner.read_text() if owner.exists() else "unknown"
        if age_hours < stale_hours:
            print(f"held by {who} since {age_hours:.1f} h ago; skipping", flush=True)
            return False
        # Longer than the slowest cell (~12 h) plus margin, so this only fires for a worker that
        # died mid-cell rather than one that is merely slow.
        print(f"stale claim {age_hours:.1f} h old from {who}; taking it over", flush=True)
    (mine / "owner.json").write_text(json.dumps({
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }))
    os.utime(mine, None)
    return True


def write_atomic(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def main():
    args = parse_args()

    if args.list:
        print_table()
        return

    if args.task_id is not None:
        if not 0 <= args.task_id < len(TASKS):
            raise SystemExit(f"task-id {args.task_id} outside [0, {len(TASKS) - 1}]")
        encoder_name, held_out, arm_name = TASKS[args.task_id]
    elif args.encoder and args.held_out and args.arm:
        encoder_name, held_out, arm_name = args.encoder, args.held_out, args.arm
    else:
        raise SystemExit("give --task-id, or all of --encoder --held-out --arm")

    if encoder_name not in FINE_TUNABLE:
        raise SystemExit(f"{encoder_name} is not fine-tunable in this registry: {FINE_TUNABLE}")

    # The cell FILENAMES hyphenate; the cohort's own machine_names use a space. Holding out by the
    # hyphenated spelling matches nothing and silently trains on all three scanners.
    scanner = held_out.replace("-", " ")
    tag = f"{encoder_name}_{held_out}_{arm_name}"

    emb_dir = args.out_dir / "embeddings" / tag
    cell_json = args.out_dir / "cells" / f"cell_{tag}.json"
    ckpt_path = args.out_dir / "checkpoints" / f"ckpt_{tag}.pt"
    for directory in (emb_dir, cell_json.parent, ckpt_path.parent):
        directory.mkdir(parents=True, exist_ok=True)

    spec = get_encoder(encoder_name)
    print("=" * 74, flush=True)
    print(f"cell      {tag}", flush=True)
    print(f"encoder   {encoder_name} dim={spec.dim} side={spec.side} family={spec.family.value}",
          flush=True)
    print(f"held out  {scanner!r} (filename spelling {held_out!r})", flush=True)
    print(f"host      {socket.gethostname()}  python {platform.python_version()}  "
          f"torch {torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu       {torch.cuda.get_device_name(0)}", flush=True)
    elif args.device.startswith("cuda"):
        raise SystemExit("--device cuda but no CUDA device is visible")
    print("=" * 74, flush=True)

    if done(cell_json, emb_dir) and not args.force:
        print(f"already complete: {cell_json}. Pass --force to recompute.", flush=True)
        return

    if not args.preflight and not claim(args.out_dir, tag):
        print("SKIP_CLAIMED", flush=True)
        return

    missing = missing_requirements([encoder_name])
    if missing:
        raise SystemExit("cannot load %s: %s" % (encoder_name, missing[encoder_name]))

    # ---- cohort one: the adaptation benchmark -------------------------------------------------
    fp = np.load(args.frame_lists / "FETAL_PLANES.npz", allow_pickle=True)
    fp_paths = [str(p) for p in fp["path"]]
    if len(fp_paths) != COHORT_ROWS["FETAL_PLANES"]:
        raise SystemExit(f"FETAL_PLANES has {len(fp_paths)} rows, expected 12058")
    fp_rows = fp["row"]
    patient = fp["patient"]
    plane = fp["plane"].astype(int)

    labels = np.load(args.labels / "fp_labels.npz", allow_pickle=True)
    mach_names = [str(m) for m in labels["mach_names"]]
    if scanner not in mach_names:
        raise SystemExit(f"{scanner!r} is not in machine_names {mach_names}")
    machine = np.array([mach_names[i] for i in labels["machine"][fp_rows]])

    split = Adaptation().split(machine=machine, groups=patient, held_out=scanner,
                               share=0.2, seed=args.seed)
    train, evaluation, unseen = split.train, split.evaluation, split.unseen
    print(f"split     {split.counts}  "
          f"train patients={len(np.unique(patient[train]))} "
          f"eval patients={len(np.unique(patient[evaluation]))}", flush=True)
    if not unseen.any():
        raise SystemExit(f"no rows carry machine {scanner!r}")

    if args.preflight:
        for cohort in COHORTS[1:]:
            cohort_paths(args.frame_lists, cohort)
        frozen = args.frozen_cache / f"E_{encoder_name}.npy"
        print(f"preflight frozen control {frozen.name}: exists={frozen.exists()}", flush=True)
        print("preflight ok", flush=True)
        return

    # ---- train --------------------------------------------------------------------------------
    recipe = Recipe(epochs=RECIPES[encoder_name]["epochs"],
                    learning_rate=RECIPES[encoder_name]["lr"],
                    augment=(arm_name == "finetune-aug"))
    print(f"recipe    {recipe.label}", flush=True)

    torch.manual_seed(args.seed)
    backbone = _backbone(spec, args.device).train()

    if args.resume_checkpoint is not None:
        if not args.resume_checkpoint.exists():
            raise SystemExit(f"--resume-checkpoint {args.resume_checkpoint} does not exist")
        backbone.load_state_dict(torch.load(args.resume_checkpoint, map_location=args.device))
        losses, train_seconds, resumed = [], 0.0, str(args.resume_checkpoint)
        print(f"resumed   {args.resume_checkpoint.name} "
              f"({args.resume_checkpoint.stat().st_size / 1e6:.0f} MB); training SKIPPED",
              flush=True)
    else:
        resumed = None
        head = nn.Linear(spec.dim, int(plane.max()) + 1).to(args.device)
        loader = _training_loader(fp_paths, plane, train, spec)
        perturb = Augmentation(recipe.augment).for_encoder(spec)
        optimiser = _optimiser(backbone, head, recipe)
        print(f"steps     {len(loader)} per epoch x {recipe.epochs} epochs", flush=True)

        losses, started = [], time.time()
        for epoch in range(recipe.epochs):
            mark = time.time()
            losses.append(float(_run_epoch(backbone, head, loader, perturb, optimiser,
                                           args.device, epoch, spec)))
            print("    epoch %02d/%02d loss %.4f  %.1f s"
                  % (epoch + 1, recipe.epochs, losses[-1], time.time() - mark), flush=True)
        train_seconds = time.time() - started
        print(f"trained   {train_seconds / 60:.1f} min", flush=True)

        if not args.no_checkpoint:
            torch.save(backbone.state_dict(), ckpt_path)
            print(f"saved     {ckpt_path.name} "
                  f"({ckpt_path.stat().st_size / 1e6:.0f} MB)", flush=True)

    # ---- re-embed all four cohorts ------------------------------------------------------------
    features, embed_seconds = {}, {}
    for cohort in COHORTS:
        mark = time.time()
        paths = fp_paths if cohort == "FETAL_PLANES" else cohort_paths(args.frame_lists, cohort)
        value = embed_all(backbone, paths, spec, args.device)
        if value.shape[0] != COHORT_ROWS[cohort]:
            raise SystemExit(f"{cohort}: embedded {value.shape[0]} rows, "
                             f"expected {COHORT_ROWS[cohort]}")
        if not np.isfinite(value).all():
            raise SystemExit(f"{cohort}: embedding carries non-finite values")
        np.save(emb_dir / f"E_{cohort}.npy", value)
        features[cohort] = value
        embed_seconds[cohort] = time.time() - mark
        print(f"    E_{cohort}.npy {value.shape} {value.dtype} "
              f"{embed_seconds[cohort]:.0f} s", flush=True)

    # ---- score, against this cell's own frozen control ----------------------------------------
    probe = GroupedProbe(penalty=0.1, max_iter=2000, seed=args.seed)
    adapted = features["FETAL_PLANES"]

    def score(E: np.ndarray) -> tuple[float, float, float]:
        on_plane = probe.fit(E[train], plane[train])
        on_machine = probe.fit(E[train], machine[train])
        return (balanced_accuracy(plane[evaluation], on_plane.predict(E[evaluation])),
                balanced_accuracy(plane[unseen], on_plane.predict(E[unseen])),
                balanced_accuracy(machine[evaluation], on_machine.predict(E[evaluation])))

    pooled, unseen_accuracy, machine_accuracy = score(adapted)

    frozen_file = args.frozen_cache / f"E_{encoder_name}.npy"
    if frozen_file.exists():
        raw = np.load(frozen_file)
        if raw.shape[0] == FROZEN_CACHE_ROWS:
            frozen = raw[fp_rows]
        elif raw.shape[0] == COHORT_ROWS["FETAL_PLANES"]:
            frozen = raw
        else:
            raise SystemExit(f"{frozen_file.name} has {raw.shape[0]} rows, expected "
                             f"{FROZEN_CACHE_ROWS} or {COHORT_ROWS['FETAL_PLANES']}")
        # float16 on disk; the scaler would otherwise reduce in half precision.
        fz_pooled, fz_unseen, fz_machine = score(frozen.astype(np.float32))
    else:
        print(f"no frozen control at {frozen_file}; the cell carries no reference arm", flush=True)
        fz_pooled = fz_unseen = fz_machine = float("nan")

    record = {
        "design": "Experiment 5: can better adaptation close the unseen-machine gap?",
        "cell": tag,
        "probe": probe.label,
        "held_out_machine": scanner,
        "held_out_filename_spelling": held_out,
        "encoder": encoder_name,
        "encoder_dim": spec.dim,
        "encoder_side": spec.side,
        "encoder_family": spec.family.value,
        "arm": arm_name,
        "recipe": recipe.label,
        "recipe_source": RECIPE_SOURCE,
        "split": split.counts,
        "checkpoint": None if args.no_checkpoint else str(ckpt_path),
        "embeddings": {c: str(emb_dir / f"E_{c}.npy") for c in COHORTS},
        "cohort_rows": COHORT_ROWS,
        "rows": [
            {"encoder": encoder_name, "arm": "frozen", "recipe": "n/a",
             "pooled": float(fz_pooled), "unseen": float(fz_unseen),
             "machine_decodability": float(fz_machine),
             "gap": float(fz_pooled - fz_unseen)},
            {"encoder": encoder_name, "arm": arm_name, "recipe": recipe.label,
             "pooled": float(pooled), "unseen": float(unseen_accuracy),
             "machine_decodability": float(machine_accuracy),
             "gap": float(pooled - unseen_accuracy)},
        ],
        "delta_unseen": None if np.isnan(fz_unseen) else float(unseen_accuracy - fz_unseen),
        "delta_gap": None if np.isnan(fz_pooled) else float(
            (pooled - unseen_accuracy) - (fz_pooled - fz_unseen)),
        "losses": losses,
        "provenance": {
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seed": args.seed,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "train_seconds": round(train_seconds, 1),
            "resumed_from_checkpoint": resumed,
            "embed_seconds": {c: round(v, 1) for c, v in embed_seconds.items()},
            "corrections_applied": CORRECTIONS,
        },
    }
    write_atomic(cell_json, record)

    print(f"wrote     {cell_json}", flush=True)
    print("    pooled   %.4f  (frozen %.4f)" % (pooled, fz_pooled), flush=True)
    print("    unseen   %.4f  (frozen %.4f)" % (unseen_accuracy, fz_unseen), flush=True)
    print("    gap      %.4f  (frozen %.4f)"
          % (pooled - unseen_accuracy, fz_pooled - fz_unseen), flush=True)
    print("    machine  %.4f  (frozen %.4f)" % (machine_accuracy, fz_machine), flush=True)
    print("CELL_DONE", flush=True)


if __name__ == "__main__":
    main()
