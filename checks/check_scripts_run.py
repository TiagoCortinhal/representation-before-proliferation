#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Can every script under `scripts/` still be started? One job, one line per script.

`experiments.stitching` is verified and `run_stitch_matrix.py` could not reach its first line of
work: it asked for `stitching.WIDTH`, a module constant the class layout does not have.
`run_property_stitch.py` could not even import, wanting `stitching.prepare`. Both had sat in
`scripts/` since the port, and nothing noticed because no job had run them. Before that it was
`data.py` importing `detector_masks_local`, a file not in the repository, which passed its
equivalence check because the check never opened an image.

The pattern is always the same: a module is verified, the thing that CALLS it is not, and the gap
is invisible until a job dies. `--help` is a weak test and a cheap one, and it catches exactly
this class of failure, because argparse construction forces every module-level import and every
default that is computed from one.

Each script runs in a SUBPROCESS, so an import that poisons the interpreter cannot take the rest
of the run with it, and in a CLEAN environment with only the variables a job really sets. A
script is reported as:

* **works** — exit 0 on `--help`;
* **import error** — the traceback names ImportError, ModuleNotFoundError or AttributeError on a
  module, which is the ported-against-the-wrong-API case;
* **other failure** — anything else, including a parser whose default needs a file.

Any script that is not `works` is either ported against the class API or moved to `superseded/`
with a reason. This check is meant to be rerun after every merge.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa

IMPORT_MARKERS = ("ImportError", "ModuleNotFoundError", "AttributeError: module")


def classify(returncode: int, text: str) -> str:
    if returncode == 0:
        return "works"
    if any(marker in text for marker in IMPORT_MARKERS):
        return "import error"
    return "other failure"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scripts", default="scripts", help="the directory to sweep")
    ap.add_argument("--data", default=None,
                    help="ACQAUDIT_DATA for the clean environment. Required, because Config now "
                         "refuses an unset or relative path and every script would fail the same "
                         "way for the same uninformative reason")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/scripts_run.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = sorted(p for p in (root / args.scripts).glob("*.py") if p.name != "__init__.py")

    data = args.data or os.environ.get("ACQAUDIT_DATA")
    if not data:
        raise SystemExit("--data (or ACQAUDIT_DATA) is required: Config refuses an unset path, "
                         "so without it every script fails identically and the sweep says "
                         "nothing about any of them")

    # A clean environment: the interpreter, the package, the paths a job sets, and nothing else.
    # Inheriting the full environment would let a variable set by hand in one shell make a script
    # look runnable to everybody.
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(root / "src"),
        "ACQAUDIT_DATA": data,
        "ACQAUDIT_CACHE": os.environ.get("ACQAUDIT_CACHE", data),
        "REFACTOR_RESULTS": os.environ.get("REFACTOR_RESULTS", str(root / "results_refactor")),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    for optional in ("HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MOFO_CODE",
                     "USFM_WEIGHTS", "MOFO_WEIGHTS", "FETALCLIP_WEIGHTS", "ULTRASAM_WEIGHTS",
                     "SD_DIFT_WEIGHTS", "CONDA_PREFIX", "LD_LIBRARY_PATH"):
        if os.environ.get(optional):
            env[optional] = os.environ[optional]

    rows = {}
    for script in scripts:
        try:
            got = subprocess.run([sys.executable, str(script), "--help"],
                                 capture_output=True, text=True, env=env,
                                 timeout=args.timeout, cwd=str(root))
            text = got.stdout + got.stderr
            verdict = classify(got.returncode, text)
            detail = ""
            if verdict != "works":
                lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
                detail = lines[-1][:200] if lines else ""
        except subprocess.TimeoutExpired:
            verdict, detail = "other failure", "timed out after %ds on --help" % args.timeout
        rows[script.name] = {"verdict": verdict, "detail": detail}
        print("  %-34s %-13s %s" % (script.name, verdict, detail[:100]), flush=True)

    counts: dict = {}
    for row in rows.values():
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1

    check = Equivalence("scripts_run", {"commit": args.commit, "n_scripts": len(rows),
                                        "counts": counts})
    broken = sorted(name for name, row in rows.items() if row["verdict"] != "works")
    check.exact("every script under scripts/ can be started",
                np.array(broken), np.array([], dtype=object))
    check.exact("the sweep found some scripts at all",
                np.array([len(rows) > 0]), np.array([True]))

    payload = check.report(args.out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {**payload, "counts": counts, "scripts": rows,
         "rule": "a script that is not 'works' is either ported against the class API or moved "
                 "to superseded/ with a reason; rerun this after every merge"}, indent=1))

    print("\n%d scripts: %s" % (len(rows), counts))
    if broken:
        print("NOT RUNNABLE: %s" % ", ".join(broken))
    print("wrote %s" % args.out)
    sys.exit(0 if check.passed else 1)


if __name__ == "__main__":
    main()
