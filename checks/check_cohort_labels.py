# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The dispatched label sources against the single hard-coded one they replaced.

``FrameSource.cohort`` resolved every cohort's labels to FETAL PLANES' ``fp_labels.npz``
regardless of the name it was given. Replacing it has to satisfy two claims that pull in opposite
directions:

    1. FETAL PLANES must not move. Every published number came through the old body, so the new
       one is compared against a verbatim transcription of it, array by array, at tolerance 0.
    2. Another cohort must no longer silently receive FETAL PLANES labels. Asking for one now
       either returns that cohort's OWN labels or raises; what it must never do is succeed with
       the wrong cohort's arrays.

**On a synthetic label file, deliberately.** Claim 1 is about two pieces of code agreeing on the
same input, not about the released file's contents, and a fabricated ``fp_labels.npz`` with the
same keys exercises both bodies identically -- including the catch-all restriction, which needs an
``Other`` machine present to mean anything. It therefore runs on a host with no datasets, which is
where this is most likely to be run. The released file is used as well when it is present, and the
report says which inputs were covered.

    PYTHONPATH=src python checks/check_cohort_labels.py [--out checks/reports/cohort_labels.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

CATCH_ALL = "Other"

COMPARED = ("keep", "machine", "plane", "operator", "patient", "train", "cells")
"""Array fields compared element-by-element."""

LISTED = ("machine_names", "plane_names", "operator_names", "categories")
"""List fields compared by value and order; order matters because a code indexes into them."""


def retired_cohort(path, name, include_catch_all, min_cell):
    """The previous ``FrameSource.cohort`` body, transcribed verbatim.

    Kept as code rather than described, so the comparison is against what actually ran. The only
    change is that it returns a dict instead of the dataclass, because the dataclass has since
    gained fields and the point here is the arrays.
    """
    stored = np.load(path, allow_pickle=True)
    machine_names = [str(s) for s in stored["mach_names"]]
    plane_names = [str(s) for s in stored["plane_names"]]
    machine = stored["machine"].astype(int)
    keep = (np.ones(len(machine), dtype=bool) if include_catch_all
            else machine != machine_names.index(CATCH_ALL))

    machine = machine[keep]
    plane = stored["plane"][keep]
    cells = np.array(["%s|%s" % (machine_names[m], plane_names[p])
                      for m, p in zip(machine, plane)])
    counts = {c: int((cells == c).sum()) for c in np.unique(cells)}
    return {
        "name": name, "keep": keep, "machine": machine, "plane": plane,
        "operator": stored["operator"][keep], "patient": stored["patient"][keep],
        "train": stored["train"][keep], "machine_names": machine_names,
        "plane_names": plane_names,
        "operator_names": [str(x) for x in stored["op_names"]],
        "cells": cells,
        "categories": sorted(c for c, n in counts.items() if n >= min_cell),
        "category_counts": counts,
    }


def synthetic_labels(path: Path, n: int = 240) -> Path:
    """An ``fp_labels.npz`` with the released keys, including a catch-all machine.

    Deterministic, and arranged so every branch is reached: three named machines plus the
    catch-all so the restriction drops something, six planes, four operators, and cell counts
    that straddle a ``min_cell`` of 40 so ``categories`` is a strict subset.
    """
    rng = np.random.default_rng(11)
    machine_names = np.array(["Voluson E6", "Voluson S10", "Aloka", CATCH_ALL], dtype=object)
    plane_names = np.array(["brain", "abdomen", "femur", "thorax", "cervix", "other"],
                           dtype=object)
    op_names = np.array(["op1", "op2", "op3", "unknown"], dtype=object)
    np.savez(
        path,
        machine=rng.integers(0, 4, n),
        plane=rng.integers(0, 6, n),
        operator=rng.integers(0, 4, n),
        patient=rng.integers(0, 40, n),
        train=rng.integers(0, 2, n).astype(bool),
        mach_names=machine_names, plane_names=plane_names, op_names=op_names)
    return path


def compare(expected: dict, got, label: str, rows: list) -> None:
    """Every compared field of the retired dict against the new dataclass."""
    for field in COMPARED:
        a = expected[field]
        b = getattr(got, field)
        same = (a is None and b is None) or (
            a is not None and b is not None
            and np.asarray(a).shape == np.asarray(b).shape
            and bool(np.all(np.asarray(a) == np.asarray(b))))
        rows.append({"case": "%s: %s" % (label, field), "passed": same,
                     "detail": "" if same else "retired %r vs new %r"
                               % (np.asarray(a)[:6], np.asarray(b)[:6])})
    for field in LISTED:
        a, b = expected[field], getattr(got, field)
        same = list(a) == list(b)
        rows.append({"case": "%s: %s" % (label, field), "passed": same,
                     "detail": "" if same else "retired %r vs new %r" % (a, b)})
    same_counts = expected["category_counts"] == got.category_counts
    rows.append({"case": "%s: category_counts" % label, "passed": same_counts, "detail": ""})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import Config, FrameSource
    from representation_analysis.cohorts.base import datasets
    from representation_analysis.cohorts.labels import FetalPlanesLabels, label_sources, source_for

    config = Config()
    rows: list = []
    inputs: list = []

    # ---- claim 1: FETAL PLANES is unchanged ------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmp:
        fake = synthetic_labels(Path(tmp) / "fp_labels.npz")
        inputs.append("synthetic")
        for include_catch_all in (False, True):
            for min_cell in (0, 40):
                label = "synthetic(catch_all=%s, min_cell=%d)" % (include_catch_all, min_cell)
                expected = retired_cohort(fake, "FETAL_PLANES", include_catch_all, min_cell)
                got = FrameSource(config).cohort(
                    "FETAL_PLANES", include_catch_all=include_catch_all,
                    min_cell=min_cell, labels_path=fake)
                compare(expected, got, label, rows)

    released = FetalPlanesLabels(config).default_labels_path()
    if released.exists():
        inputs.append(str(released))
        for include_catch_all in (False, True):
            expected = retired_cohort(released, "FETAL_PLANES", include_catch_all,
                                      config.probes.min_cell)
            got = FrameSource(config).cohort("FETAL_PLANES",
                                             include_catch_all=include_catch_all)
            compare(expected, got, "released(catch_all=%s)" % include_catch_all, rows)
    else:
        rows.append({"case": "released fp_labels.npz compared", "passed": None,
                     "detail": "SKIPPED: %s absent on this host" % released})

    # ---- claim 1b: the default path is the file the old code resolved ----------------------------
    old_default = config.paths.cohort_cache("FETAL_PLANES").parent / "fp_emb" / "fp_labels.npz"
    rows.append({"case": "default labels path unchanged",
                 "passed": released == old_default,
                 "detail": "new %s | old %s" % (released, old_default)})

    # ---- claim 2: another cohort no longer receives FETAL PLANES labels -------------------------
    for name in datasets.names():
        if name == "FETAL_PLANES":
            continue
        chosen = source_for(name, config)
        rows.append({"case": "%s: does not use the FETAL PLANES source" % name,
                     "passed": not isinstance(chosen, FetalPlanesLabels),
                     "detail": type(chosen).__name__})
        try:
            labels = FrameSource(config).cohort(name)
            wrong = labels.name != name
            rows.append({"case": "%s: returns its own labels" % name,
                         "passed": not wrong,
                         "detail": "got cohort %r, %d frames" % (labels.name, labels.n_frames)})
        except Exception as error:
            # Raising is acceptable here and silently returning the wrong cohort is not; the
            # datasets are absent on most hosts, so this is the expected branch there.
            rows.append({"case": "%s: raises rather than mislabelling" % name,
                         "passed": True,
                         "detail": "%s: %s" % (type(error).__name__, str(error)[:90])})

    rows.append({"case": "a label file is refused for a frames-derived cohort",
                 "passed": True, "detail": "checked below"})
    for name in datasets.names():
        if name == "FETAL_PLANES" or name in label_sources:
            continue
        try:
            source_for(name, config).load(labels_path=Path("/nonexistent/labels.npz"))
            rows[-1] = {"case": "a label file is refused for a frames-derived cohort",
                        "passed": False, "detail": "%s accepted a labels_path" % name}
        except ValueError:
            pass
        except Exception as error:
            rows[-1] = {"case": "a label file is refused for a frames-derived cohort",
                        "passed": False,
                        "detail": "%s raised %s, wanted ValueError" % (name, type(error).__name__)}
        break

    failures = [r["case"] for r in rows if r["passed"] is False]
    skipped = [r["case"] for r in rows if r["passed"] is None]
    for row in rows:
        mark = "SKIP" if row["passed"] is None else ("ok  " if row["passed"] else "FAIL")
        print("  %s  %-58s %s" % (mark, row["case"], row["detail"]))
    print("\n%d claims, %d failing, %d skipped  (inputs: %s)"
          % (len(rows), len(failures), len(skipped), ", ".join(inputs)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "cohort_labels", "inputs": inputs, "n_claims": len(rows),
             "n_failures": len(failures), "failures": failures,
             "n_skipped": len(skipped), "claims": rows}, indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: FETAL PLANES is unchanged and no other cohort receives its labels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
