#!/usr/bin/env python3
"""Find every row-limiting default that silently narrows the data without saying so.

`width_sweep.py` defaulted `--max-rows` to 4878 and sliced `[:args.max_rows]`, so it answered on
the holdout while `gcca_spectrum` answered on all 12,058 -- and neither output said which. That
cost a round of analysis and produced two "crossings" that were never in conflict.

This is the same class as the cohort_name audit's twelve files and twenty-four call sites: a
default that answers a different question than the caller intends and does not announce it.

Reported per script: every argparse option whose name suggests a row, sample or subset limit,
its default, and whether that default is a SENTINEL (0 or None, meaning "all") or a SILENT NARROW
(a positive integer). Also flagged: bare slices against an argument, which is where a sentinel
would be mishandled even if the default were correct.
"""

import ast
import json
import re
from pathlib import Path

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')

# Scripts feeding a Q1 figure or a Q1 number, per the frozen list.
Q1 = ["gcca_spectrum", "normalisation_audit", "knn_measures", "knn_lattice",
      "ladder_effect_sizes", "calibration_levels", "width_sweep", "granularity",
      "knn_reconcile", "f2_heatmap", "crossing_2x2", "trace_crossing",
      "mds_three_populations", "figure_knn_curves", "rank_matched_null",
      "autoencoder_ladder", "mds_supplementary", "mds_honest", "dissim_claims"]

LIMIT = re.compile(r'(max.?rows|n_?rows|n_?samples|limit|subsample|max.?frames|'
                   r'n_?frames|head|take|first|max.?pairs|draws?_?limit)', re.I)

findings = {"sentinel": [], "silent_narrow": [], "bare_slice": []}
for name in Q1:
    path = S / ("%s.py" % name)
    if not path.exists():
        continue
    text = path.read_text()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        option = str(node.args[0].value)
        if not LIMIT.search(option):
            continue
        default = None
        for keyword in node.keywords:
            if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                default = keyword.value.value
        entry = {"script": name, "option": option, "default": default,
                 "line": node.lineno}
        if default in (0, None):
            findings["sentinel"].append(entry)
        elif isinstance(default, int) and default > 0:
            findings["silent_narrow"].append(entry)
    # a slice whose stop is an args attribute, with no sentinel guard on the same or prior line
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.search(r'\[\s*:\s*args\.([a-z_]+)\s*\]', line)
        if match and 'if not args.' not in line:
            findings["bare_slice"].append({"script": name, "line": number,
                                           "arg": match.group(1),
                                           "code": line.strip()[:90]})

print("=" * 76)
print("SILENT NARROW -- a positive default that answers a different question: %d"
      % len(findings["silent_narrow"]))
for e in findings["silent_narrow"]:
    print("  %-24s %-14s default=%-8s line %d" % (e["script"], e["option"], e["default"],
                                                  e["line"]))
print()
print("BARE SLICE -- [:args.x] with no sentinel guard: %d" % len(findings["bare_slice"]))
for e in findings["bare_slice"]:
    print("  %-24s line %-4d %s" % (e["script"], e["line"], e["code"]))
print()
print("SENTINEL -- already 0/None meaning all: %d" % len(findings["sentinel"]))
for e in findings["sentinel"]:
    print("  %-24s %-14s default=%s" % (e["script"], e["option"], e["default"]))

(S / 'audit_limits.json').write_text(json.dumps(
    {"design": __doc__, "q1_scripts_scanned": len(Q1), "findings": findings},
    indent=1, default=str))
print("\nwrote audit_limits.json")
