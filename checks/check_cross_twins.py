#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Can one encoder's untrained counterpart serve as ANOTHER encoder's matched floor?

Run::

    PYTHONPATH=src:scripts python checks/check_cross_twins.py --commit <hash> \\
        --out <outside-the-worktree>/cross_twins.json

**Why this question exists.** Two of the ten trained arms on the uniform maps have no untrained
counterpart of their own: ``Sup-ViT-B`` and ``MedSAM``. Without one, any clean pair involving
either has no matched floor, and the floor is the comparison that survives the granularity
attenuation a within-frame measure suffers. The ruling is that **a twin is defined by
architecture, not by source or seed** -- so ``MAE-B``'s random counterpart can floor
``Sup-ViT-B`` if the two are the same network, and ``SAM``'s can floor ``MedSAM`` if likewise.
``MedSAM`` is a fine-tuned SAM ViT-B at 1024, and ``Sup-ViT-B`` and ``MAE-B`` are both ViT-B/16 at
224, so both substitutions are expected to hold. Expected is not measured.

**The check is the project's own fingerprint**, not a new one: ``EncoderZoo.fingerprint`` and
``EncoderZoo.compare_fingerprints``, which compare total parameter count, the ORDERED list of
module class names, the ORDERED list of parameter shapes, and buffer shapes. Width alone would not
do -- USFM's BEiT-B and the generic fallback skeleton are both 768 wide, which is how a
substitution once produced a correctly shaped cache no shape check could flag.

**A negative control runs in the same job**, because a check that only ever agrees has not been
shown to discriminate. ``Sup-ViT-B`` against ``DINOv2-B``'s random counterpart must FAIL: both are
ViT-B/16 at 224 and both are 768 wide, so this is the hardest available negative and exactly the
case a width check would wave through.

Everything is loaded on CPU. Loading SD-DIFT on a GPU in a gate run has OOM'd before, and nothing
here needs a device.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# (trained arm, arm whose random counterpart is proposed as its floor, what the pair is for)
PROPOSED = [
    ("Sup-ViT-B", "MAE-B", "substitution under test: both ViT-B/16 at 224"),
    ("MedSAM", "SAM", "substitution under test: MedSAM is a fine-tuned SAM ViT-B at 1024"),
]

# Same-architecture baselines. These already hold -- each arm's own counterpart -- and are run so
# that a PASS above is read against a known PASS rather than in isolation.
BASELINE = [
    ("MAE-B", "MAE-B", "baseline: an arm against its own counterpart"),
    ("SAM", "SAM", "baseline: an arm against its own counterpart"),
]

# Must fail. Same family, same patch size, same width: if the fingerprint cannot separate these it
# is not separating anything.
NEGATIVE = [
    ("Sup-ViT-B", "DINOv2-B", "negative control: both ViT-B/16 at 224 and both 768 wide"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="counterpart seed, as the builds use")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.encoders import EncoderZoo

    began = time.time()
    config = Config()
    config.apply_threads()
    zoo = EncoderZoo(config)

    def fingerprint_of(name: str, random_init: bool):
        loaded = zoo.load(name, "cpu", random_init=random_init, seed=args.seed)
        return EncoderZoo.fingerprint(loaded)

    taken: dict = {}

    def cached(name: str, random_init: bool):
        key = (name, random_init)
        if key not in taken:
            taken[key] = fingerprint_of(name, random_init)
            got = taken[key]
            print("  fingerprinted %-14s %-9s params=%s tensors=%s modules=%s"
                  % (name, "random" if random_init else "trained",
                     got.get("n_parameters"), got.get("n_parameter_tensors"),
                     len(got.get("module_classes", []))), flush=True)
        return taken[key]

    results = []
    for group, rows in (("proposed", PROPOSED), ("baseline", BASELINE), ("negative", NEGATIVE)):
        for trained_name, twin_name, why in rows:
            trained = cached(trained_name, False)
            random = cached(twin_name, True)
            comparison = EncoderZoo.compare_fingerprints(trained, random)
            same = bool(comparison.get("same_architecture"))
            row = {"group": group, "trained": trained_name,
                   "proposed_twin": "random_%s_s%d" % (twin_name, args.seed),
                   "twin_source": twin_name, "why": why,
                   "same_architecture": same, "comparison": comparison}
            # A negative control that agrees is a failure of the check, not a finding.
            row["as_expected"] = (not same) if group == "negative" else same
            results.append(row)
            print("%-9s %-14s vs random_%-10s same_architecture=%-5s as_expected=%s"
                  % (group, trained_name, twin_name, same, row["as_expected"]), flush=True)

    usable = {r["trained"]: r["proposed_twin"]
              for r in results if r["group"] == "proposed" and r["same_architecture"]}
    every_expectation_met = all(r["as_expected"] for r in results)

    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "seed": int(args.seed),
        "fingerprint_code_path": ("src/representation_analysis/encoders_zoo.py: "
                                  "EncoderZoo.fingerprint, EncoderZoo.compare_fingerprints"),
        "results": results,
        "usable_substitutions": usable,
        "every_expectation_met": every_expectation_met,
        "verdict": ("a twin is defined by architecture, not by source or seed; a substitution is "
                    "admissible only where same_architecture is true AND the negative control is "
                    "false, which is what every_expectation_met reports"),
        "seconds": round(time.time() - began, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\nusable substitutions: %s" % (usable or "none"), flush=True)
    print("every expectation met: %s" % every_expectation_met, flush=True)
    print("wrote %s in %.1fs" % (out, time.time() - began), flush=True)
    raise SystemExit(0 if every_expectation_met else 1)


if __name__ == "__main__":
    main()
