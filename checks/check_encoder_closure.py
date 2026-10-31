# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every encoder declaration and every untrained floor, against the pinned baseline.

Moving the three parallel encoder tables onto the declaration is a refactor of the thing the whole
audit is measured against, and the dangerous half is not the specs. A wrong spec fails loudly: the
width check catches it, or the loader raises. A wrong FLOOR does not fail at all. Ten of the
sixteen untrained counterparts once returned the PRETRAINED model, because ``loading`` read
``random_init`` in ``_load_timm`` and nowhere else, and the result was a floor of exactly 1.0
wearing a floor's name. ``equivalence_encoders.py`` passed 68/68 throughout, because it compared
keys and shapes and never a weight or an output.

So the floors are pinned as hard as the specs, against
``checks/encoder_specs_baseline.json`` captured before the change:

    every field of all 16 Encoder declarations, including the new ``backbone``
    every counterpart's family, identifier, route, buildable flag and detail
    every counterpart's generated name and its ``random_init``/``seed`` options
    the derived BACKBONE and PAPER_ENCODERS, including PAPER_ENCODERS' ORDER
    the registry contains exactly the baseline's encoders and no more

Two claims that are about the new structure rather than the baseline:

    an Encoder with no ``backbone`` is refused at construction
    registering a second encoder under a taken name is refused

**``backbone`` is expected to be new.** It is compared against the baseline's separate
``backbone`` table rather than against the baseline specs, which predate the field; that is the
one field whose absence from the old spec is correct.

**MOFO's buildability depends on the machine.** It is buildable only with ``$MOFO_CODE`` pointing
at the authors' repository, so that one flag is compared only when the baseline and this host
agree about whether the source is present, and reported as environment-dependent otherwise. It was
once recorded unmatched while the repository was merely absent from the machine doing the asking,
which is a statement about the machine and not about the encoder.

    PYTHONPATH=src python checks/check_encoder_closure.py [--out checks/reports/encoder_closure.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "encoder_specs_baseline.json"

SPEC_FIELDS = ("name", "family", "identifier", "dim", "transform", "side", "options",
               "architecture", "objective", "domain", "fine_tuned")
"""Declaration fields pinned by the baseline. ``backbone`` is handled separately: it did not
exist when the baseline was captured, so it is checked against the baseline's table instead."""

COUNTERPART_FIELDS = ("family", "identifier", "route", "detail", "random_name", "random_options")
"""Floor fields pinned regardless of host. ``buildable`` is host-dependent for MOFO only."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import Config
    from representation_analysis.encoders import registry, zoo
    from representation_analysis.encoders.zoo import EncoderZoo
    from representation_analysis.registry import DuplicateName

    baseline = json.loads(BASELINE.read_text())
    config = Config()
    pack = EncoderZoo(config)
    rows: list = []

    def record(case: str, passed, detail: str = "") -> None:
        rows.append({"case": case, "passed": passed, "detail": detail})

    # ---- the registry holds exactly the baseline's encoders --------------------------------------
    expected_names = sorted(baseline["specs"])
    record("registry holds exactly the baseline's encoders",
           sorted(registry.names()) == expected_names,
           "registry %d, baseline %d" % (len(registry.names()), len(expected_names)))

    # ---- every declaration, field by field -------------------------------------------------------
    for name in expected_names:
        if name not in registry.BY_NAME:
            record("%s: declared" % name, False, "absent from the registry")
            continue
        got = dataclasses.asdict(registry.get(name))
        got["family"] = registry.get(name).family.value
        got["transform"] = registry.get(name).transform.value
        want = baseline["specs"][name]
        differing = [f for f in SPEC_FIELDS if got.get(f) != want.get(f)]
        record("%s: declaration unchanged" % name, not differing,
               "" if not differing
               else "; ".join("%s %r -> %r" % (f, want.get(f), got.get(f)) for f in differing))
        record("%s: backbone matches the retired table" % name,
               got.get("backbone") == baseline["backbone"].get(name),
               "declared %r, table %r" % (got.get("backbone"), baseline["backbone"].get(name)))

    # ---- every floor -----------------------------------------------------------------------------
    mofo_source_now = pack._mofo_source() is not None
    for name in expected_names:
        want = baseline["counterparts"][name]
        counterpart = pack.counterpart(name)
        random_spec = pack.random_spec(name, seed=0)
        got = {"family": counterpart.family, "identifier": counterpart.identifier,
               "route": counterpart.route, "detail": counterpart.detail,
               "buildable": counterpart.buildable, "random_name": random_spec.name,
               "random_options": {k: v for k, v in random_spec.options.items()
                                  if k in ("random_init", "seed")}}
        differing = [f for f in COUNTERPART_FIELDS if got.get(f) != want.get(f)]
        record("%s: floor unchanged" % name, not differing,
               "" if not differing
               else "; ".join("%s %r -> %r" % (f, want.get(f), got.get(f)) for f in differing))

        if name == "MOFO" and want["buildable"] != got["buildable"]:
            record("MOFO: buildable flag is environment-dependent", None,
                   "baseline %s, here %s ($MOFO_CODE %s)"
                   % (want["buildable"], got["buildable"],
                      "set" if mofo_source_now else "unset"))
        else:
            record("%s: buildable unchanged" % name,
                   got["buildable"] == want["buildable"],
                   "baseline %s, here %s" % (want["buildable"], got["buildable"]))

    # ---- the derived views -----------------------------------------------------------------------
    record("BACKBONE matches the retired table",
           zoo.BACKBONE == baseline["backbone"],
           "%d entries" % len(zoo.BACKBONE))
    record("PAPER_ENCODERS unchanged, order included",
           list(zoo.PAPER_ENCODERS) == list(baseline["paper_encoders"]),
           "%d names" % len(zoo.PAPER_ENCODERS))
    record("PAPER_AUDIT order unchanged",
           list(registry.PAPER_AUDIT) == list(baseline["paper_audit_order"]), "")
    record("every registered encoder is in PAPER_AUDIT",
           sorted(registry.names()) == sorted(registry.PAPER_AUDIT),
           "a model added to the registry and forgotten in PAPER_AUDIT would drop out of every "
           "default encoder list")

    # ---- the new refusals ------------------------------------------------------------------------
    try:
        registry.Encoder("probe-no-backbone", registry.Family.TIMM, "resnet18", 512)
        record("an encoder with no backbone is refused", False, "it was accepted")
    except ValueError:
        record("an encoder with no backbone is refused", True, "ValueError")

    try:
        registry.register(dataclasses.replace(registry.get("ResNet50")))
        record("a duplicate encoder name is refused", False, "it was accepted")
    except DuplicateName:
        record("a duplicate encoder name is refused", True, "DuplicateName")

    failures = [r["case"] for r in rows if r["passed"] is False]
    skipped = [r["case"] for r in rows if r["passed"] is None]
    for row in rows:
        mark = "SKIP" if row["passed"] is None else ("ok  " if row["passed"] else "FAIL")
        if row["passed"] is False or row["passed"] is None or row["detail"].startswith("registry"):
            print("  %s  %-52s %s" % (mark, row["case"], row["detail"]))
    print("\n%d claims, %d failing, %d environment-dependent" % (len(rows), len(failures),
                                                                 len(skipped)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "encoder_closure", "baseline": str(BASELINE),
             "n_claims": len(rows), "n_failures": len(failures), "failures": failures,
             "environment_dependent": skipped, "claims": rows},
            indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: all %d declarations and all %d floors match the pinned baseline"
          % (len(expected_names), len(expected_names)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
