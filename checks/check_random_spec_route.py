#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every untrained counterpart the extraction driver builds comes from ``EncoderZoo``, not from a
local ``dataclasses.replace``.

``Controls._encoder_spec`` used to construct its own counterpart spec. That is the defect this
check exists to keep closed, and it is worth stating why a behavioural check alone is not enough:
the hand-built spec was *almost* right. It set ``random_init`` and the seed correctly and differed
from the sanctioned route in one field, ``name``. For the eleven encoders whose loader dispatches
on the identifier that field is inert, so a spot check on those would pass and prove nothing. For
the LOCAL family the name is the dispatch key, and a spec that keeps the encoder's own name takes
the PRETRAINED branch: the cache is the encoder wearing an untrained label, full width, finite,
and silent.

So the check has four parts, in increasing cost:

A. the source of ``_encoder_spec`` calls ``random_spec`` and does not call ``dataclasses.replace``
B. all 16 counterpart specs are equal, field for field, to ``EncoderZoo.random_spec``'s, and
   carry the rename, ``random_init`` and the stated seed
C. the two legacy control names resolve through the same route to the same objects
D. all 16 build through ``EncoderZoo.counterpart_pair`` and pass its architecture fingerprint

Part D is what ``counterpart_pair`` is for: the gate in ``Controls.extract`` and this check call
the same function, so a check that passed while the build used something else is not possible.

``--isbi-route`` additionally answers one historical question: did the two released control
networks, ``random_resnet50`` and ``random_vitb16``, go through the buggy route, and does the fix
change those objects? Both are timm, so the expectation is no. The check measures it rather than
asserting it, by building the historical spec alongside the current one and comparing the
fingerprint and a forward pass.

Run::

    PYTHONPATH=src python checks/check_random_spec_route.py --device cuda:1 \\
        --out reports/random_spec_route.json
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402

SEEDS = {
    "ResNet50": 0, "Sup-ViT-B": 1, "ConvNeXt-B": 0, "MAE-B": 0, "DINOv2": 0, "DINOv2-B": 0,
    "CLIP-LAION-B": 0, "BiomedCLIP": 0, "RAD-DINO": 0, "SAM": 0, "MedSAM": 1, "UltraSAM": 2,
    "SD-DIFT": 0, "FetalCLIP": 0, "USFM": 0, "MOFO": 0,
}
"""Encoder and seed, from the 27 October work order, section 2. Distinct seeds inside a shared
backbone: MAE-B 0 / Sup-ViT-B 1 on timm ``vit_base_patch16_224``, and SAM 0 / MedSAM 1 /
UltraSAM 2 on ``sam-vit-base``."""

LEGACY = {"random_resnet50": "ResNet50", "random_vitb16": "Sup-ViT-B"}


def historical_spec(registry, encoder: str, seed: int):
    """The spec ``_encoder_spec`` built before this fix. For comparison only; never loaded by the
    library. Reproduced here so the question "does the fix change the released control networks"
    is answered by measurement rather than by reading the diff."""
    spec = registry.get(encoder)
    options = dict(spec.options)
    options.update({"random_init": True, "seed": int(seed)})
    return dataclasses.replace(spec, options=options)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fingerprint", action="store_true",
                    help="skip part D. Leaves the check unable to say that any counterpart "
                         "actually builds, so it is not a default")
    ap.add_argument("--isbi-route", action="store_true",
                    help="also compare the historical route for the two released control "
                         "networks, including a forward pass")
    a = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.encoders import registry
    from representation_analysis.encoders import RANDOM_SUFFIX, EncoderZoo

    config = Config()
    config.apply_threads()
    controls = Controls(config)
    zoo = EncoderZoo(config)
    report: dict = {"stamp": stamp(), "device": a.device, "seeds": SEEDS, "parts": {}}
    failures: list = []

    # ---- A. the source of the one route -------------------------------------------------------
    # Over the AST, not over the text. The docstring of `_encoder_spec` names `dataclasses.replace`
    # on purpose -- it explains the defect being removed -- and a substring scan would read that
    # explanation as the defect itself. What matters is what the body CALLS, so the docstring is
    # dropped and the calls are collected.
    source = textwrap.dedent(inspect.getsource(Controls._encoder_spec))
    body = ast.parse(source).body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    called = sorted({ast.unparse(node.func) for stmt in body
                     for node in ast.walk(stmt) if isinstance(node, ast.Call)})
    part_a = {
        "calls": called,
        "calls_random_spec": any(c.endswith("random_spec") or c.endswith("counterpart_pair")
                                 for c in called),
        "calls_dataclasses_replace": any(c == "replace" or c.endswith(".replace")
                                         for c in called),
        "is_static": isinstance(inspect.getattr_static(Controls, "_encoder_spec"), staticmethod),
    }
    part_a["passed"] = part_a["calls_random_spec"] and not part_a["calls_dataclasses_replace"]
    report["parts"]["A_source"] = part_a
    if not part_a["passed"]:
        failures.append(
            "A: _encoder_spec %s random_spec and %s dataclasses.replace"
            % ("calls" if part_a["calls_random_spec"] else "does NOT call",
               "DOES call" if part_a["calls_dataclasses_replace"] else "does not call"))
    print("A  _encoder_spec calls %s" % (called or "nothing"), flush=True)
    print("A  random_spec/counterpart_pair=%s  dataclasses.replace=%s  -> %s"
          % (part_a["calls_random_spec"], part_a["calls_dataclasses_replace"],
             "PASS" if part_a["passed"] else "FAIL"), flush=True)

    # ---- B. every counterpart spec is the zoo's ------------------------------------------------
    rows = []
    for name, seed in SEEDS.items():
        space = "%s%s_s%d" % (name, RANDOM_SUFFIX, seed)
        row = {"encoder": name, "seed": seed, "space": space}
        request = Controls.counterpart_request(space)
        row["request"] = None if request is None else [request[0], int(request[1])]
        got = controls._encoder_spec(space, registry)
        want = zoo.random_spec(name, seed=seed)
        row["spec_name"] = got.name
        row["equals_random_spec"] = bool(got == want)
        row["renamed"] = bool(got.name.endswith(RANDOM_SUFFIX))
        row["random_init"] = bool(got.options.get("random_init"))
        row["seed_option"] = got.options.get("seed")
        row["family"] = got.family.name
        row["registry_width"] = int(got.dim)
        # A spec equal to the PRETRAINED one is the failure this whole check is about.
        row["differs_from_pretrained"] = bool(got != registry.get(name))
        row["passed"] = bool(request == (name, seed) and row["equals_random_spec"]
                             and row["renamed"] and row["random_init"]
                             and row["seed_option"] == seed and row["differs_from_pretrained"])
        rows.append(row)
        if not row["passed"]:
            failures.append("B: %s resolves to %r, not EncoderZoo.random_spec" % (space, got.name))
        print("B  %-14s seed=%d %-12s %-22s equals_random_spec=%s renamed=%s -> %s"
              % (name, seed, row["family"], row["spec_name"], row["equals_random_spec"],
                 row["renamed"], "PASS" if row["passed"] else "FAIL"), flush=True)
    report["parts"]["B_specs"] = rows

    # ---- C. the legacy control names ----------------------------------------------------------
    legacy_rows = []
    for legacy, encoder in LEGACY.items():
        for seed in (0, 1, 2):
            space = "%s_s%d" % (legacy, seed)
            request = Controls.counterpart_request(space)
            got = controls._encoder_spec(space, registry)
            want = zoo.random_spec(encoder, seed=seed)
            row = {"space": space, "encoder": encoder, "seed": seed,
                   "request": None if request is None else [request[0], int(request[1])],
                   "equals_random_spec": bool(got == want),
                   "spec_name": got.name}
            row["passed"] = bool(request == (encoder, seed) and row["equals_random_spec"])
            legacy_rows.append(row)
            if not row["passed"]:
                failures.append("C: legacy %s does not resolve through random_spec" % space)
    report["parts"]["C_legacy"] = legacy_rows
    print("C  legacy control names: %d of %d resolve through random_spec"
          % (sum(r["passed"] for r in legacy_rows), len(legacy_rows)), flush=True)

    # ---- D. they build, and the fingerprint agrees ---------------------------------------------
    if not a.no_fingerprint:
        built = []
        for name, seed in SEEDS.items():
            row = {"encoder": name, "seed": seed}
            try:
                pair = zoo.counterpart_pair(name, seed=seed, device=a.device)
                comparison = pair["comparison"]
                row["comparable"] = bool(comparison.get("comparable"))
                row["same_architecture"] = bool(comparison.get("same_architecture"))
                row["n_parameters"] = comparison.get("n_parameters")
                row["builds"] = True
                del pair
            except Exception as exc:
                row["builds"] = False
                row["error"] = "%s: %s" % (type(exc).__name__,
                                           str(exc).strip().splitlines()[0][:300])
            row["passed"] = bool(row.get("builds") and row.get("same_architecture"))
            built.append(row)
            if not row["passed"]:
                failures.append("D: %s seed %d did not build or did not match its twin"
                                % (name, seed))
            print("D  %-14s seed=%d builds=%-5s same_architecture=%-5s -> %s"
                  % (name, seed, row.get("builds"), row.get("same_architecture"),
                     "PASS" if row["passed"] else "FAIL"), flush=True)
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        report["parts"]["D_fingerprint"] = built
    else:
        report["parts"]["D_fingerprint"] = "skipped (--no-fingerprint)"

    # ---- the historical question ---------------------------------------------------------------
    if a.isbi_route:
        from PIL import Image

        from representation_analysis.encoders import loading

        probe = [Image.new("RGB", (640, 392), color=(37, 37, 37)),
                 Image.new("RGB", (959, 661), color=(90, 90, 90))]
        isbi = []
        for legacy, encoder in LEGACY.items():
            for seed in (0, 1, 2):
                old = historical_spec(registry, encoder, seed)
                new = zoo.random_spec(encoder, seed=seed)
                row = {"space": "%s_s%d" % (legacy, seed), "encoder": encoder, "seed": seed,
                       "family": new.family.name,
                       "historical_spec_name": old.name, "current_spec_name": new.name,
                       "specs_equal": bool(old == new),
                       "differing_fields": [f.name for f in dataclasses.fields(new)
                                            if getattr(old, f.name) != getattr(new, f.name)]}
                try:
                    old_model = loading.load(old, a.device)
                    new_model = loading.load(new, a.device)
                    old_fp = zoo.fingerprint(old_model)
                    new_fp = zoo.fingerprint(new_model)
                    row["fingerprints_equal"] = bool(
                        old_fp.get("n_parameters") == new_fp.get("n_parameters")
                        and old_fp.get("module_classes") == new_fp.get("module_classes")
                        and old_fp.get("parameter_shapes") == new_fp.get("parameter_shapes")
                        and old_fp.get("buffer_shapes") == new_fp.get("buffer_shapes"))
                    old_emb = np.asarray(old_model.embed(list(probe)), dtype=np.float32)
                    new_emb = np.asarray(new_model.embed(list(probe)), dtype=np.float32)
                    row["embedding_shape"] = list(new_emb.shape)
                    row["embeddings_byte_identical"] = bool(np.array_equal(old_emb, new_emb))
                    row["max_abs_difference"] = float(np.abs(
                        old_emb.astype(np.float64) - new_emb.astype(np.float64)).max())
                    del old_model, new_model
                except Exception as exc:
                    row["error"] = "%s: %s" % (type(exc).__name__,
                                               str(exc).strip().splitlines()[0][:300])
                isbi.append(row)
                print("ISBI %-18s fields_differing=%s fingerprints_equal=%s "
                      "embeddings_identical=%s max_abs=%s"
                      % (row["space"], row["differing_fields"],
                         row.get("fingerprints_equal"), row.get("embeddings_byte_identical"),
                         row.get("max_abs_difference")), flush=True)
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
        report["isbi_route"] = isbi
        changed = [r for r in isbi if not r.get("embeddings_byte_identical", False)]
        report["isbi_route_unchanged"] = not changed
        print("ISBI the fix %s the two released control networks"
              % ("does NOT change" if not changed else "CHANGES"), flush=True)

    report["failures"] = failures
    report["passed"] = not failures
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    print()
    if failures:
        print("CHECK_RANDOM_SPEC_ROUTE FAILED, %d problem(s):" % len(failures))
        for line in failures:
            print("  " + line)
    else:
        print("CHECK_RANDOM_SPEC_ROUTE OK")
    where, who = report["stamp"]["repository"], report["stamp"]["machine"]
    print("  at %s %s%s on %s"
          % (where.get("commit_short", "?"), where.get("branch", "?"),
             "" if where.get("clean_source", True) else " (DIRTY SOURCE)", who.get("host", "?")))
    print("json -> %s" % a.out)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
