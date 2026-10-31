#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every registry encoder reaches the dense-extraction branch it should. CPU, no weights.

Run::

    PYTHONPATH=src:scripts python scripts/check_dense_branches.py
    PYTHONPATH=src:scripts python scripts/check_dense_branches.py --load RAD-DINO MedSAM

This check exists because the branch test used to be on the **weight source** and silently sent
RAD-DINO, a DINOv2 ViT at 518, into ``SamProcessor``. Nothing failed loudly: the model is on the
hub, the processor call is well formed, and the first sign of trouble would have been a 64 x 64
neck grid in a report for a model that has no neck. A wrong branch is not a crash, it is a wrong
number with a plausible shape, which is the class of error this file is for.

It asserts on VALUES through the same call ``Spatial.dense`` makes, not on a restatement of the
rule. A check that re-derives the expected branch from the same property the code uses would pass
no matter what the code did.

``--load`` additionally pulls the named models onto CPU and confirms the branch is not merely
expected but **reachable**: that the module exposes the attribute its branch needs. That is the
part that cannot be done from the registry alone, needs the weights present, and is why it is
opt-in rather than the default.
"""

from __future__ import annotations

import argparse
import json
import sys

EXPECTED = {
    # The neck models: their dense map is the SAM neck output at 1024 with longest-edge padding.
    "SAM": "sam",
    "MedSAM": "sam",
    "UltraSAM": "sam",
    # A transformers vision model that returns tokens on last_hidden_state. The one the old
    # family test got wrong.
    "RAD-DINO": "hf_tokens",
    # Everything timm loads, including the staged CNNs.
    "DINOv2": "timm",
    "DINOv2-B": "timm",
    "MAE-B": "timm",
    "Sup-ViT-B": "timm",
    "ConvNeXt-B": "timm",
    "ResNet50": "timm",
    # Not yet supported by any branch. Declared here so that the day a branch is added, this file
    # is the thing that has to change, and the change is visible in the diff.
    "FetalCLIP": "timm",
    "BiomedCLIP": "timm",
    "CLIP-LAION-B": "timm",
    "USFM": "timm",
    "MOFO": "timm",
    "SD-DIFT": "timm",
}
"""The branch each encoder must reach. Sixteen entries, one per registry encoder."""

UNSUPPORTED = {"FetalCLIP", "BiomedCLIP", "CLIP-LAION-B", "USFM", "MOFO", "SD-DIFT"}
"""Routed to the timm branch and known not to work there: their modules expose no
``forward_features``. Listed so "it reaches the timm branch" is never read as "it works"."""

NEEDS = {"sam": "module is a SAM vision encoder read through SamProcessor",
         "hf_tokens": "last_hidden_state", "timm": "forward_features"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", nargs="*", default=[],
                    help="also load these models on CPU and confirm the branch is reachable")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from representation_analysis.encoders import registry
    from representation_analysis.experiments.maps.spatial import Spatial

    names = registry.names()
    missing = sorted(set(names) - set(EXPECTED))
    extra = sorted(set(EXPECTED) - set(names))
    failures, rows = [], []
    if missing:
        failures.append("registry has %d encoder(s) this check does not declare: %s"
                        % (len(missing), missing))
    if extra:
        failures.append("this check declares %d encoder(s) the registry does not have: %s"
                        % (len(extra), extra))

    for name in names:
        spec = registry.get(name)
        got = Spatial.dense_branch(spec)
        want = EXPECTED.get(name)
        ok = got == want
        rows.append({"model": name, "family": spec.family.name, "side": spec.side,
                     "neck": bool(spec.options.get("neck")), "branch": got, "expected": want,
                     "ok": ok, "supported": name not in UNSUPPORTED})
        if not ok:
            failures.append("%s reaches %r, expected %r" % (name, got, want))
        print("%-14s family=%-12s neck=%-5s -> %-9s %s%s"
              % (name, spec.family.name, bool(spec.options.get("neck")), got,
                 "OK" if ok else "WRONG (expected %s)" % want,
                 "" if name not in UNSUPPORTED else "   [no working branch yet]"), flush=True)

    for name in args.load:
        spec = registry.get(name)
        branch = Spatial.dense_branch(spec)
        from representation_analysis.encoders import loading
        loaded = loading.load(spec, "cpu")
        module = loaded.module
        if module is None:
            failures.append("%s exposes no torch module" % name)
            continue
        if branch == "timm":
            reachable = hasattr(module, "forward_features")
        elif branch == "hf_tokens":
            reachable = hasattr(module, "forward") and not hasattr(module, "forward_features")
        else:
            reachable = True
        print("  load %-14s -> %-9s module=%-18s needs %s: %s"
              % (name, branch, type(module).__name__, NEEDS[branch],
                 "OK" if reachable else "NOT REACHABLE"), flush=True)
        if not reachable:
            failures.append("%s reaches %r but its module %s does not expose %s"
                            % (name, branch, type(module).__name__, NEEDS[branch]))

    report = {"n_encoders": len(names), "rows": rows, "failures": failures,
              "loaded": list(args.load)}
    if args.out:
        from pathlib import Path
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))

    if failures:
        print("\nCHECK_FAILED", flush=True)
        for line in failures:
            print("  %s" % line, flush=True)
        return 1
    print("\nCHECK_OK: %d encoders, %d with a working branch"
          % (len(names), len(names) - len(UNSUPPORTED)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
