#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does a bad path variable stop the run? One check, four ways of being bad.

Three jobs died eight to seventeen seconds in because ``ACQAUDIT_DATA`` arrived EMPTY from a
nested quoted ``--wrap``: ``paths.data`` became ``""`` and ``fp_emb/fp_labels.npz`` resolved
against the working directory. The error named a missing file, not a missing setting, which is
the wrong thing to be told.

Each case is run in a SUBPROCESS with a doctored environment, because the failure is about what
the process sees at start-up and an in-process monkeypatch would not test that.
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

PROBE = ("from representation_analysis.config import Config; "
         "print('STARTED', Config().paths.data)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--good", required=True, help="an absolute path that exists")
    ap.add_argument("--out", default="checks/reports/required_paths.json")
    args = ap.parse_args()

    check = Equivalence("required_paths", {"good": args.good})
    cases = (("unset", None, False), ("empty", "", False), ("whitespace", "   ", False),
             ("relative", "data", False), ("missing", "/nowhere/at/all/zzz", False),
             ("good", args.good, True))
    seen = {}
    for label, value, should_start in cases:
        env = {k: v for k, v in os.environ.items() if k != "ACQAUDIT_DATA"}
        env["ACQAUDIT_CACHE"] = args.good
        if value is not None:
            env["ACQAUDIT_DATA"] = value
        got = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True,
                             env=env)
        text = got.stdout + got.stderr
        started = "STARTED" in got.stdout
        names_it = "ACQAUDIT_DATA" in text
        seen[label] = {"returncode": got.returncode, "started": started,
                       "names_the_variable": names_it,
                       "message": next((l for l in text.splitlines()
                                        if "ACQAUDIT_DATA" in l), "")[:160]}
        check.exact("%s: the run %s" % (label, "starts" if should_start else "REFUSES"),
                    np.array([started]), np.array([should_start]))
        if not should_start:
            check.exact("%s: the error names the variable" % label,
                        np.array([names_it]), np.array([True]))
            check.exact("%s: a relative path never resolves against the cwd" % label,
                        np.array([bool(got.returncode)]), np.array([True]))

    payload = check.report(args.out)
    Path(args.out).write_text(json.dumps({**payload, "cases": seen}, indent=1))
    for label, row in seen.items():
        print("  %-11s rc=%d started=%-5s %s" % (label, row["returncode"], row["started"],
                                                 row["message"][:90]))
    sys.exit(0 if check.passed else 1)


if __name__ == "__main__":
    main()
