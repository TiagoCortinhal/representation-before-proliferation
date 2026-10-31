#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Convert UltraSAM's published detector checkpoint into the vision encoder the audit embeds with.

Run::

    PYTHONPATH=src:scripts python scripts/convert_ultrasam.py \\
        --detector UltraSam.pth --out ultrasam_vision_encoder.pt

With ``--against``, the conversion is compared tensor by tensor with an existing file. The key
mapping is documented in :mod:`acquisition_audit.encoders.ultrasam`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from representation_analysis.encoders.ultrasam import (
    differences,
    extract_vision_encoder,
    load_onto_stock_encoder,
)

ARCHITECTURE = "facebook/sam-vit-base"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True, help="the published UltraSam.pth")
    parser.add_argument("--out", type=Path, default=None, help="where to write the encoder")
    parser.add_argument("--against", type=Path, default=None, help="compare, do not write")
    parser.add_argument("--architecture", default=ARCHITECTURE)
    parser.add_argument("--skip-load", action="store_true", help="skip the strict load check")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse()
    tensors = extract_vision_encoder(args.detector)
    print("converted %d vision-encoder tensors" % len(tensors))

    if not args.skip_load:
        load_onto_stock_encoder(tensors, args.architecture)
        print("loaded onto %s with strict=True" % args.architecture)

    if args.against:
        # A plain state dict; only the published detector needs weights_only=False.
        reference = torch.load(args.against, map_location="cpu", weights_only=True)
        reasons = differences(tensors, reference)
        print("compared against %s: %d tensors" % (args.against, len(reference)))
        for reason in reasons[:10]:
            print("   %s" % reason)
        print("TENSORS IDENTICAL" if not reasons else "DIFFERS in %d place(s)" % len(reasons))
        raise SystemExit(0 if not reasons else 1)

    if args.out:
        torch.save(tensors, args.out)
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
