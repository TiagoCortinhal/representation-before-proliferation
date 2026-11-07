#!/usr/bin/env python3
"""Apply the sentinel pattern to the two silent narrows -- with the RIGHT default for each.

A blanket "0 means all" would be wrong here, because the two scripts have different correct
cohorts under the standing rules:

* `ladder_effect_sizes` compares AUTOENCODER RUNGS against the panel. The rungs were trained on the
  complement of the holdout, so their comparison MUST use the 4,878 holdout -- 4878 is the correct
  default and always was. Its defect is that the number was undocumented and unprinted, so a reader
  could not tell which cohort produced it.
* `calibration_levels` is PANEL-ONLY after the ruling that dropped the rung block, so it should use
  all 12,058. Here 4878 is genuinely wrong.

Both get: a sentinel-aware slice, a default that states its own reason, and a printed line naming
the cohort actually used. The last is what would have caught this in minutes rather than a round.
"""

import pathlib
import re

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')

SLICE_OLD = '    rows = np.arange(int(keep.sum()))[:args.max_rows]'
SLICE_NEW = ('    rows = (np.arange(int(keep.sum())) if not args.max_rows\n'
             '            else np.arange(int(keep.sum()))[:args.max_rows])\n'
             '    print("COHORT: %d frames (--max-rows %s)" % (len(rows), args.max_rows or "all"),\n'
             '          flush=True)')

LADDER_HELP = (
    '    ap.add_argument("--max-rows", type=int, default=4878,\n'
    '                    help="4878 is CORRECT here and is not a silent narrow: this arm compares "\n'
    '                         "autoencoder rungs against the panel, and the rungs were trained on "\n'
    '                         "the complement of this holdout, so any other cohort would score "\n'
    '                         "them on their own training data. 0 means all 12,058 and is wrong "\n'
    '                         "for this arm. The cohort is printed at run time either way.")')

CALIB_HELP = (
    '    ap.add_argument("--max-rows", type=int, default=0,\n'
    '                    help="0 means ALL 12,058. This arm is PANEL-ONLY since the rung block was "\n'
    '                         "dropped from the calibration, and panel-only analyses take 12,058 "\n'
    '                         "by the standing rule. The previous default of 4878 answered on the "\n'
    '                         "holdout without saying so -- the same defect that made width_sweep "\n'
    '                         "report a crossing of 42 against gcca_spectrum\'s 38.")')

for name, replacement in (("ladder_effect_sizes", LADDER_HELP),
                          ("calibration_levels", CALIB_HELP)):
    path = S / ("%s.py" % name)
    text = path.read_text()
    before = text
    text = re.sub(r'^    ap\.add_argument\("--max-rows", type=int, default=\d+\)$',
                  replacement, text, count=1, flags=re.M)
    text = text.replace(SLICE_OLD, SLICE_NEW)
    if text == before:
        print("%-22s NO CHANGE -- patterns did not match, inspect by hand" % name)
        continue
    path.write_text(text)
    import ast
    ast.parse(text)
    print("%-22s patched: sentinel slice, documented default, cohort printed" % name)
