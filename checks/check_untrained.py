#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does ``random_init`` actually build an untrained network, for every loader family?

Before this check, ``random_init`` was read inside ``_load_timm`` only. The other eight loaders
ignored it and constructed from pretrained weights, so ``EncoderZoo.random_spec`` returned a record
that produced *the encoder itself* for ten of the sixteen -- silently, with no error. A matched
untrained floor built that way equals the encoder it is supposed to floor, which would drive the Q1
agreement margins toward zero for a reason that is pure loader behaviour.

One assertion would have caught it, so that assertion is what this check makes. Per encoder:

* **(a) the weights differ.** At least one tensor shared by both state dicts differs. This is the
  direct statement that two different networks were built, and it is checked on the state dict
  rather than on the output so that an encoder whose output happens to be near-constant cannot
  pass by accident;
* **(b) the outputs differ** on one fixed input. The image is built ONCE, outside the per-encoder
  helper, and reused. Drawing it inside the helper from a shared ``Generator`` advances the
  generator, so the two loads see different images and always differ -- which is exactly how this
  bug first hid from its own test;
* **(d) the architecture fingerprint**: the total parameter count, the ordered list of module
  class names, and the shape of every parameter tensor, all compared against the pretrained twin
  loaded through the same path. Width alone cannot catch a fallback with the right width;
* **(c) keys and shapes match.** The counterpart must be the SAME architecture: identical state
  dict keys and identical shapes. Weights that differ while shapes do not is the definition of
  "same network, untrained"; a shape difference means a different architecture was built and the
  floor is not matched to anything.

An encoder whose counterpart cannot be built at all (MOFO without ``$MOFO_CODE``) is reported as
skipped with its reason, never as passing. Run with ``--names`` to check a subset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402


def _fixed_image(side: int):
    """One deterministic image per side, built once per side and reused for both loads."""
    import numpy as np
    from PIL import Image

    pixels = np.random.default_rng(20261027).integers(0, 255, (side, side, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _state(module) -> dict:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def check_one(name: str, device: str, images: dict) -> dict:
    """Load the encoder and its counterpart THROUGH THE BUILD'S OWN PATH, then compare.

    ``EncoderZoo.counterpart_pair`` is the single way to obtain an untrained counterpart, and
    ``scripts/run_untrained_build.py`` calls the same ``random_spec`` and the same loader entry
    point. This check previously built its own record with ``dataclasses.replace(spec, options=
    ...)``, which KEPT the encoder's name where ``random_spec`` renames it, and the LOCAL loader
    dispatched on exactly that name. So the check exercised ``_load_fetalclip`` and measured
    1024, while the build fell through to a generic skeleton and wrote 768, and both agreed the
    encoder was fine. A check that constructs its own object is checking its own construction.
    """
    import numpy as np
    import torch
    from representation_analysis.encoders import registry
    from representation_analysis.encoders import EncoderZoo

    zoo = EncoderZoo()
    spec = registry.get(name)
    record = {"encoder": name, "family": spec.family.name, "identifier": spec.identifier,
              "side": spec.side, "seed": 0,
              "random_spec_name": zoo.random_spec(name, 0).name,
              "path": "EncoderZoo.counterpart_pair, the same calls the build makes"}

    pair = zoo.counterpart_pair(name, seed=0, device=device)
    trained, random = pair["trained"], pair["random"]

    trained_out = np.asarray(trained.embed([images[spec.side]]), dtype=np.float64)
    random_out = np.asarray(random.embed([images[spec.side]]), dtype=np.float64)
    trained_state = _state(trained.module) if trained.module is not None else {}
    random_state = _state(random.module) if random.module is not None else {}

    shared = sorted(set(trained_state) & set(random_state))
    differing = [k for k in shared if not torch.equal(trained_state[k], random_state[k])]
    mismatched = [k for k in shared
                  if tuple(trained_state[k].shape) != tuple(random_state[k].shape)]

    fingerprint = pair["comparison"]
    record.update({
        "a_weights_differ": bool(differing),
        "n_tensors_shared": len(shared),
        "n_tensors_differing": len(differing),
        "b_outputs_differ": not bool(np.array_equal(trained_out, random_out)),
        "max_output_difference": float(np.abs(trained_out - random_out).max()),
        "c_keys_match": sorted(trained_state) == sorted(random_state),
        "c_shapes_match": not mismatched,
        "only_in_trained": sorted(set(trained_state) - set(random_state))[:5],
        "only_in_random": sorted(set(random_state) - set(trained_state))[:5],
        "mismatched_shapes": mismatched[:5],
        "out_dim": int(trained_out.shape[-1]),
        "random_out_dim": int(random_out.shape[-1]),
        "dim_matches_registry": int(trained_out.shape[-1]) == spec.dim,
        "random_dim_matches_registry": int(random_out.shape[-1]) == spec.dim,
        # d: the architecture fingerprint. Width alone cannot catch a fallback that happens to
        # have the right width, which is exactly USFM's case: BEiT-B is 768 and so is the
        # generic skeleton.
        "d_fingerprint": fingerprint,
    })
    del trained, random, pair
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    record["passed"] = bool(
        record["a_weights_differ"] and record["b_outputs_differ"]
        and record["c_keys_match"] and record["c_shapes_match"]
        and record["random_dim_matches_registry"]
        and (fingerprint.get("same_architecture") if fingerprint.get("comparable") else True)
    )
    if fingerprint.get("comparable") and not fingerprint.get("same_architecture"):
        record["why_failed"] = (
            "the untrained counterpart is NOT the same architecture as its pretrained twin: "
            "parameters %s, module classes %s, parameter shapes %s"
            % (fingerprint["n_parameters"],
               "match" if fingerprint["module_classes_match"] else "DIFFER",
               "match" if fingerprint["parameter_shapes_match"] else "DIFFER"))
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--names", nargs="*", help="default: every encoder in the paper set")
    ap.add_argument("--out", default="checks/reports/untrained.json")
    args = ap.parse_args()

    import traceback

    from representation_analysis.encoders import loading, registry
    from representation_analysis.encoders import EncoderZoo

    names = args.names or EncoderZoo.names(paper_only=True)
    missing = loading.missing_requirements(names)

    sides = sorted({registry.get(name).side for name in names})
    images = {side: _fixed_image(side) for side in sides}
    print("fixed images built once, one per side: %s" % sides, flush=True)

    rows, failures, skipped = {}, [], []
    for name in names:
        if name in missing:
            rows[name] = {"encoder": name, "status": "SKIPPED", "reason": missing[name]}
            skipped.append(name)
            print("SKIP %-14s %s" % (name, missing[name][:70]), flush=True)
            continue
        try:
            record = check_one(name, args.device, images)
            record["status"] = "OK" if record["passed"] else "FAILED"
            rows[name] = record
            if not record["passed"]:
                failures.append(name)
            print("%s %-14s weights_differ=%-5s outputs_differ=%-5s keys=%-5s shapes=%-5s "
                  "max_out_diff=%.3e"
                  % ("PASS" if record["passed"] else "FAIL", name,
                     record["a_weights_differ"], record["b_outputs_differ"],
                     record["c_keys_match"], record["c_shapes_match"],
                     record["max_output_difference"]), flush=True)
        except Exception:
            rows[name] = {"encoder": name, "status": "ERROR",
                          "error": traceback.format_exc()[-700:]}
            failures.append(name)
            print("ERR  %-14s %s" % (name, traceback.format_exc().strip().split("\n")[-1][:90]),
                  flush=True)

    checked = [n for n in names if n not in skipped]
    report = {"design": __doc__, "stamp": stamp(), "device": args.device,
              "n_checked": len(checked), "n_passed": len(checked) - len(failures),
              "failures": failures, "skipped": {n: missing[n] for n in skipped},
              "encoders": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("\n%d/%d checked encoders pass; %d skipped for missing requirements"
          % (len(checked) - len(failures), len(checked), len(skipped)), flush=True)
    if failures:
        raise SystemExit("untrained check FAILED for: %s" % ", ".join(failures))


if __name__ == "__main__":
    main()
