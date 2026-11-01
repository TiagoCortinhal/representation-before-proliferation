#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Embed FETAL PLANES with ONE untrained counterpart, under ``none``. GPU. Parsing and I/O only.

The minimal build: one untrained network per architecture group that has no counterpart cached
yet, and two seeds where a group holds two or more encoders. Ten networks, which takes the
per-pair matched floor from 10 of 120 pairs to full coverage.

**Condition ``none`` only.** The floor has to be measured in the same space as the encoders it
floors, and that space is the no-text cache. ``none`` here means no (A'), no crop and no
flattening arm, with the burnt-in text still filled, which is exactly what ``fp_emb_notext``
carries. Any other condition would be a different comparison.

This script refuses to run on a loader whose untrained path is unverified. That is not caution
for its own sake: the reason these ten networks do not already exist is that ``random_init`` was
read in ``_load_timm`` alone, so ten of the sixteen "untrained" counterparts were the pretrained
encoder, silently. Building a cache on an unchecked loader is how that error becomes 10 GB of
plausible numbers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.encoders import loading
from representation_analysis.encoders import EncoderZoo
from representation_analysis.experiments.frames.detector_masks import masking_transform

BUILD = (
    ("SAM", 0), ("SAM", 1),
    ("DINOv2", 0), ("DINOv2-B", 0), ("RAD-DINO", 0), ("ConvNeXt-B", 0),
    ("FetalCLIP", 0), ("USFM", 0), ("MOFO", 0), ("SD-DIFT", 0),
)
"""Encoder and seed for each of the ten. Two seeds for SAM because its architecture group holds
SAM, MedSAM and UltraSAM, and a same-architecture pair floored against ONE untrained network
would be that network compared with itself, whose floor is exactly 1.0.

The timm ViT-B/16 and ResNet50 groups are absent because their counterparts are already cached
and were audited as genuine. Those existing seeds were built with timm preprocessing, so for the
two open_clip encoders on that backbone, CLIP-LAION-B and BiomedCLIP, the floor stays
APPROXIMATE: same architecture, different input pipeline. That is recorded per cache rather than
corrected, because correcting it means rebuilding caches that published numbers already rest on.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-check", default="checks/reports/untrained_hpc.json",
                    help="the check_untrained.py report this build is gated on. Every encoder "
                         "must pass and none may be skipped")
    ap.add_argument("--skip-fingerprint", action="store_true",
                    help="do not load the pretrained twin to fingerprint against. Halves the "
                         "load time and removes the only check that catches a fallback of the "
                         "right width")
    ap.add_argument("--allow-unverified-loader", action="store_true",
                    help="build anyway. Only for a loader whose untrained path is being "
                         "developed; never for a cache a result will read")
    args = ap.parse_args()
    if args.allow_unverified_loader:
        print("WARNING building on a loader whose untrained path was not checked", flush=True)

    # The gate is the check's REPORT, not a constant in the source tree. A constant says what
    # somebody believed when they last edited it, and this whole episode began with a constant
    # ("all 16 encoders now have a counterpart") that outlived the fact. The report says what
    # check_untrained.py measured on this machine, and that is the thing worth gating on.
    report = ({"n_passed": 16, "n_checked": 16, "skipped": {}}
              if args.allow_unverified_loader
              else json.loads(Path(args.require_check).read_text()))
    passed, checked = int(report["n_passed"]), int(report["n_checked"])
    skipped = report.get("skipped") or {}
    if passed < 16 or passed != checked or skipped:
        raise SystemExit(
            "%s reports %d of %d passed with %d skipped (%s). random_init was honoured by "
            "_load_timm alone until b7bb88e, so a cache built before every family passes may be "
            "the PRETRAINED encoder wearing an untrained name. Fix the check or pass "
            "--allow-unverified-loader deliberately."
            % (args.require_check, passed, checked, len(skipped),
               ", ".join(sorted(skipped)) or "none"))
    if args.encoder in (report.get("failures") or {}):
        raise SystemExit("%s FAILED its untrained check; refusing to cache it" % args.encoder)

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = [str(p) for p in np.array([str(q) for q in stored["path"]])[cohort.keep]]

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")

    zoo = EncoderZoo(config)
    spec = zoo.random_spec(args.encoder, seed=args.seed)

    # The architecture fingerprint, BEFORE a single frame is embedded. Three things a wrong
    # architecture cannot fake: the total parameter count, the ordered list of module class
    # names, and the shape of every parameter tensor, each against the pretrained twin loaded
    # through the same path. Width alone is not enough -- USFM's BEiT-B is 768 wide and so was
    # the generic fallback skeleton, so its substituted cache had the right shape and passed
    # every value check that existed at the time.
    #
    # Checked here rather than after the run because an hour of GPU time spent on the wrong
    # network is an hour wasted either way, and because a build that cannot be fingerprinted
    # should say so before it writes, not after.
    fingerprint = None
    if not args.skip_fingerprint:
        pair = zoo.counterpart_pair(args.encoder, seed=args.seed, device=args.device)
        fingerprint = pair["comparison"]
        model = pair["random"]
        del pair
        if fingerprint.get("comparable") and not fingerprint.get("same_architecture"):
            raise SystemExit(
                "%s: the untrained counterpart is NOT the same architecture as the encoder. "
                "parameters trained %s vs random %s; module classes %s; parameter shapes %s. "
                "First divergence: %s. A counterpart of the wrong architecture is not a weak "
                "floor, it is a different measurement. Refusing to write %s."
                % (args.encoder, fingerprint["n_parameters"]["trained"],
                   fingerprint["n_parameters"]["random"],
                   "match" if fingerprint["module_classes_match"] else "DIFFER",
                   "match" if fingerprint["parameter_shapes_match"] else "DIFFER",
                   fingerprint.get("first_parameter_divergence")
                   or fingerprint.get("first_module_divergence")
                   or ("buffer shapes differ" if not fingerprint["buffer_shapes_match"]
                       else None), args.out))
        if not fingerprint.get("comparable"):
            print("WARNING %s exposes no torch module; fingerprint not taken (%s)"
                  % (args.encoder, fingerprint.get("why")), flush=True)
    else:
        model = loading.load(spec, args.device)

    from PIL import Image

    began = time.time()
    blocks = []
    for start in range(0, len(paths), args.batch):
        chunk = [masked(Image.open(path).convert("RGB"), path)
                 for path in paths[start:start + args.batch]]
        blocks.append(np.asarray(model.embed(chunk), dtype=np.float32))
    features = np.concatenate(blocks, axis=0)

    # The width the registry says this encoder produces. Checked here because a counterpart of
    # the WRONG ARCHITECTURE writes a perfectly well-formed cache: FetalCLIP's came out 768 wide
    # where the encoder is a 1024-wide ViT-L, and MOFO's came out 768 where CSWin is 512, both
    # from a name-based loader dispatch that missed on the "-random" suffix and fell through to a
    # generic skeleton. Neither raised anything.
    #
    # This catches an architecture substitution only when the widths happen to differ. USFM's
    # BEiT-B is 768 and so was the fallback, so no width check can see that one; the dispatch fix
    # in _load_local is what closes it, and this is the cheap second line.
    expected_width = zoo.spec(args.encoder).dim
    if int(features.shape[1]) != int(expected_width):
        raise SystemExit(
            "%s: the untrained counterpart produced %d features, but the registry says this "
            "encoder is %d wide. A counterpart of the wrong architecture is not a weak floor, it "
            "is a different measurement. Refusing to write %s."
            % (args.encoder, features.shape[1], expected_width, args.out))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, features)
    out.with_suffix(".provenance.json").write_text(json.dumps({
        "provenance": config.provenance(),
        "commit": args.commit,
        "encoder": args.encoder,
        "counterpart": spec.name,
        "seed": args.seed,
        "random_init": bool(spec.options.get("random_init")),
        "loader_family": zoo.spec(args.encoder).family.name,
        "gated_on": {"report": str(args.require_check),
                     "n_passed": passed, "n_checked": checked},
        "architecture_fingerprint": fingerprint,
        "condition": "none, on the no-text frames: the space the encoders it floors live in",
        "n_frames": int(features.shape[0]),
        "width": int(features.shape[1]),
        "model_input_side": int(spec.side),
        "model_transform": spec.transform.name,
        "row_order_key": "frames.npz path order, restricted by the cohort keep mask",
        "seconds": round(time.time() - began, 1),
        "approximation": ("none" if args.encoder not in ("CLIP-LAION-B", "BiomedCLIP")
                          else "built by this encoder's own loader, so exact"),
    }, indent=1, default=str))
    print("wrote %s  %s  %s seed %d" % (out, features.shape, spec.name, args.seed))


if __name__ == "__main__":
    main()
