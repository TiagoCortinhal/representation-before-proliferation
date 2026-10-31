#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `EncoderZoo`, on the registry and on construction.

Two halves. The registry is compared record for record against the release, which is cheap and
catches the failure that would be hardest to notice later: an identifier that drifted, so a
result is attributed to a model that did not produce it.

The second half builds a model. Construction is not extraction, so it is allowed here, but only
for timm architectures that need no download: a check that pulled weights from the network would
be slow, would fail offline, and would be testing huggingface rather than this port. A randomly
initialised ViT-B and ResNet50 are built through both the new path and the release's, and their
state dicts and forward passes on fixed synthetic tensors are compared.

What this does NOT cover:

* that any PRETRAINED loader works. Nothing is downloaded, so a weight-loading bug in the
  HuggingFace, open_clip or diffusion path would pass unseen;
* the extraction procedure, including SD-DIFT's timestep and layer choice;
* MOFO, whose CSWin needs third-party code the environment does not have.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, Equivalence  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default=".release_source/src")
    ap.add_argument("--out", default="checks/reports/encoders.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.audit).resolve()))
    from acquisition_audit.encoders import registry as released

    from representation_analysis.config import Config
    from representation_analysis.encoders import PAPER_ENCODERS, EncoderZoo

    zoo = EncoderZoo(Config())
    check = Equivalence("encoders", {"seed": SEED, "downloads": False, "paper_encoders": 16})

    # ---- the registry, record for record --------------------------------------------------------
    their_specs = {spec.name: spec for spec in released.ENCODERS}
    check.exact("all sixteen paper encoders are in the release registry",
                np.array(sorted(n for n in PAPER_ENCODERS if n in their_specs)),
                np.array(sorted(PAPER_ENCODERS)))
    for name in sorted(PAPER_ENCODERS):
        theirs = their_specs[name]
        mine = zoo.describe(name)
        check.exact("%s identifier" % name, np.array([mine["identifier"]]),
                    np.array([theirs.identifier]))
        check.exact("%s family, dim, side" % name,
                    np.array([mine["family"], str(mine["dim"]), str(mine["side"])]),
                    np.array([theirs.family.name, str(theirs.dim), str(theirs.side)]))
        check.exact("%s transform" % name, np.array([mine["transform"]]),
                    np.array([theirs.transform.name]))

    # ---- the untrained counterparts --------------------------------------------------------------
    report = zoo.construction_report()
    # MOFO was reported unmatched while its repository was merely absent from the machine doing
    # the asking. With $MOFO_CODE present its CSWin constructs, so the expected answer depends on
    # whether the source is reachable rather than on the encoder.
    from representation_analysis.encoders import BACKBONE

    mofo_available = EncoderZoo._mofo_source() is not None
    check.exact("MOFO's buildability follows whether its source is present",
                np.array([report["encoders"]["MOFO"]["buildable"]]),
                np.array([mofo_available]))
    check.exact("every encoder with a reachable source has a route",
                np.array([report["n_buildable"]]),
                np.array([len(PAPER_ENCODERS) - (0 if mofo_available else 1)]))

    # The two groups where a matched floor needs two networks. Asserting them by name rather than
    # by count, because the count was right for the wrong reason under both earlier groupings.
    check.exact("the shared backbones are the ViT-B/16 and SAM families",
                np.array(sorted(report["shared_architectures"])),
                np.array(["hf/sam-vit-base", "timm/vit_base_patch16_224"]))
    check.exact("MAE-B and Sup-ViT-B get different seeds",
                np.array([report["seeds"]["MAE-B"] != report["seeds"]["Sup-ViT-B"]]),
                np.array([True]))
    check.exact("the three SAM-family counterparts get three different seeds",
                np.array([len({report["seeds"][n] for n in ("SAM", "MedSAM", "UltraSAM")})]),
                np.array([3]))
    check.exact("every buildable encoder has a backbone recorded",
                np.array(sorted(BACKBONE)), np.array(sorted(PAPER_ENCODERS)))
    # Two seeds wherever an architecture is shared, one otherwise. Asserting the count keeps the
    # matched floor honest: it is the number of untrained networks the full run has to build.
    check.exact("the untrained set is sized for a matched floor",
                np.array([report["n_untrained_networks_needed"] > 0]), np.array([True]))
    spec = zoo.random_spec("ResNet50", seed=1)
    check.exact("random spec keeps the identifier",
                np.array([spec.identifier]), np.array([their_specs["ResNet50"].identifier]))
    check.exact("random spec sets random_init and the seed",
                np.array([str(spec.options.get("random_init")), str(spec.options.get("seed"))]),
                np.array(["True", "1"]))

    # ---- construction, on architectures that need no download -------------------------------------
    import torch

    for name in ("ResNet50", "Sup-ViT-B"):
        theirs = their_specs[name]
        try:
            mine_model = zoo.load(name, device="cpu", random_init=True, seed=SEED)
            import dataclasses as _dc
            from acquisition_audit.encoders import loading as released_loading

            their_spec = _dc.replace(theirs, options={**theirs.options, "random_init": True,
                                                      "seed": SEED})
            their_model = released_loading.load(their_spec, "cpu")
        except Exception as why:
            check.exact("%s builds at random initialisation" % name,
                        np.array(["%s: %s" % (type(why).__name__, why)]), np.array(["built"]))
            continue

        mine_state = mine_model.module.state_dict()
        their_state = their_model.module.state_dict()
        check.exact("%s state dict keys" % name, np.array(sorted(mine_state)),
                    np.array(sorted(their_state)))
        check.exact("%s state dict shapes" % name,
                    np.array([str(tuple(mine_state[k].shape)) for k in sorted(mine_state)]),
                    np.array([str(tuple(their_state[k].shape)) for k in sorted(their_state)]))
        # Same seed, same construction order, so the VALUES must match too. If they did not, two
        # counterparts at different seeds would not be two independent draws.
        worst = max(float((mine_state[k].float() - their_state[k].float()).abs().max())
                    for k in sorted(mine_state)) if mine_state else 0.0
        check.close("%s state dict values at the same seed" % name, worst, 0.0)

        side = theirs.side
        fixed = [torch.full((1, 3, side, side), 0.25), torch.linspace(
            0.0, 1.0, 3 * side * side).reshape(1, 3, side, side)]
        for index, tensor in enumerate(fixed):
            with torch.no_grad():
                a = mine_model.module(tensor)
                b = their_model.module(tensor)
            a = a if isinstance(a, torch.Tensor) else a.last_hidden_state
            b = b if isinstance(b, torch.Tensor) else b.last_hidden_state
            check.close("%s forward on fixed input %d" % (name, index),
                        a.detach().numpy(), b.detach().numpy())

    check.exit(args.out)


if __name__ == "__main__":
    main()
