#!/usr/bin/env python3
"""Per-replicate timing in the calibration bootstrap, and an env-driven cohort in its wrapper.

Two fixes, both exposed by the smoke run.

1. The wrapper hard-codes `--max-rows 4878`. The script's default was corrected to 0 (= all), but
   an explicit flag beats a fixed default, so the run that was ruled to be at 12,058 ran at 4,878.
   This is the exact defect the cohort-printing rule exists to surface, and it surfaced it. The
   cohort now comes from CL_ROWS, defaulting to 0, so the wrapper carries no cohort of its own.

2. Progress printed every 10 replicates, so a run whose per-replicate cost is unknown gives no
   rate until 10 are done -- and at 12,058 that could be hours. Each replicate now prints its own
   elapsed time and a projected finish, so the ETA is measured rather than extrapolated from the
   smaller cohort.

Validated before writing.
"""
import ast, pathlib

S = pathlib.Path('.')
path = S / 'calibration_levels.py'
text = path.read_text()

old = '''        if (replicate + 1) % 10 == 0:
            print("  %d/%d replicates" % (replicate + 1, args.replicates), flush=True)'''
new = '''        # EVERY replicate reports its own cost and a projected finish. The per-replicate cost
        # at this cohort is not known in advance (the mask set scales with n^2), so a rate that
        # only appears after ten replicates can hide an infeasible run for hours.
        done = replicate + 1
        spent = _time.time() - _t0
        print("  %d/%d replicates  %.1f s/replicate  elapsed %.1f min  projected total %.1f min"
              % (done, args.replicates, spent / done, spent / 60.0,
                 (spent / done) * args.replicates / 60.0), flush=True)'''
if text.count(old) != 1:
    raise SystemExit("REFUSING: progress anchor appears %d times" % text.count(old))
cand = text.replace(old, new)

anchor = '    for replicate in range(args.replicates):'
if cand.count(anchor) != 1:
    raise SystemExit("REFUSING: replicate loop anchor not unique")
cand = cand.replace(anchor, '    _t0 = _time.time()\n' + anchor)

if 'import time as _time' not in cand:
    cand = cand.replace('import gc\n', 'import gc\nimport time as _time\n', 1)
    if 'import time as _time' not in cand:
        raise SystemExit("REFUSING: could not place the time import")

ast.parse(cand)
path.write_text(cand)
print("calibration_levels: per-replicate timing and projected finish")

w = S / 'run_calib.sh'
wt = w.read_text()
if '--max-rows 4878' not in wt:
    raise SystemExit("REFUSING: wrapper no longer carries --max-rows 4878")
wt = wt.replace('--max-rows 4878', '--max-rows "${CL_ROWS:-0}"')
w.write_text(wt)
print("run_calib.sh: cohort from CL_ROWS, default 0 = all (was hard-coded 4878)")
