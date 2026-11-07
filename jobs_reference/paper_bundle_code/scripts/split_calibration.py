#!/usr/bin/env python3
"""Make calibration_levels purely panel-only, and move the ladder geometry out of it.

Dropping the rung levels left two references behind that would both have raised AFTER the
200-replicate bootstrap -- the mask-probe failure shape again, where a summary line destroys hours
of completed work:

1. `record["levels"]["mutual_knn"]["near_identity"]` -- a level that no longer exists.
2. The ladder raw-geometry block, which indexes `position[n] for n in rungs` against an `order`
   that is now PANEL only.

The second is not just a stale reference, it is a COHORT CONFLICT. The ladder's collinearity and
consecutive-rung dissimilarities are autoencoder-against-autoencoder quantities, so by the standing
rule they belong on the 4,878 holdout the rungs did not train on. The panel calibration belongs on
all 12,058. One script cannot hold both without answering one of them on the wrong cohort -- which
is precisely the defect the cohort-printing rule exists to surface.

So the ladder geometry leaves this script. It is a capacity result and will be recomputed in its
own run at 4,878, with the rungs loaded there.

Validated before writing.
"""

import ast
import pathlib

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
path = S / 'calibration_levels.py'
text = path.read_text()

stale_level = '''        "our_near_identity_mutual_knn":
            record["levels"]["mutual_knn"]["near_identity"]["mean"],
'''
if stale_level not in text:
    raise SystemExit("REFUSING: near_identity reference not found; nothing written")
candidate = text.replace(stale_level, '')

start = candidate.index('    # ---- the ladder\'s collinearity, in the RAW geometry ----')
end = candidate.index('    separates = record["levels"]["procrustes"]')
removed = candidate[start:end]
if 'rung_index' not in removed:
    raise SystemExit("REFUSING: the block found is not the ladder geometry; nothing written")
candidate = candidate[:start] + (
    '    # The ladder raw-geometry block has MOVED OUT of this script. Its collinearity and\n'
    '    # consecutive-rung dissimilarities are autoencoder-against-autoencoder quantities, so\n'
    '    # they belong on the 4,878 holdout the rungs did not train on, while this calibration is\n'
    '    # panel-only and belongs on all 12,058. One script cannot answer both without putting one\n'
    '    # of them on the wrong cohort.\n'
    '    record["ladder_geometry"] = "moved: see ladder_geometry.py, which runs at 4,878"\n\n'
) + candidate[end:]

ast.parse(candidate)
path.write_text(candidate)
print("calibration_levels: panel-only, stale level reference gone, ladder geometry moved out")
print("  removed %d lines of rung-dependent code" % removed.count("\n"))
