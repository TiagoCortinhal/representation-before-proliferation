#!/usr/bin/env python3
"""Reduce the calibration to the levels that survive the rulings, and add the check-count rule.

**calibration_levels**: the rung block is not a reference. Eight models differing in one scalar are
near-identity, not shared process, so `near_identity` goes; and `cross` is panel-against-rungs, so
it goes with it. What remains is panel-only: `unrelated` (the cross-architecture block),
`shared_lineage` and its two sub-levels, and `all_panel`. Those are the levels the published band
is read against.

Removing them also removes the reason the arm was mixed-convention -- the rungs were the only
part drawn from bottleneck embeddings while the panel came from pooled features.

**knn_measures**: `pairs[:args.check_pairs]` narrows a sanity check rather than the data, so it
changes no reported number. But a check that examines fewer items than it appears to is the shape
that has caught us repeatedly, so it now prints how many pairs it actually evaluated beside its
result.
"""

import pathlib
import re

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')

# ---- 1. calibration: drop the rung-involving levels ----
path = S / 'calibration_levels.py'
text = path.read_text()
old = '''        return {"near_identity": pairs(rungs),
                "shared_lineage": np.concatenate([sam, dino]),
                "shared_lineage_sam_only": sam,
                "shared_lineage_dino_only": dino,
                "unrelated": unrelated,
                "all_panel": pairs(PANEL),
                "cross": matrix[np.ix_(panel_index, rung_index)].ravel()}'''
new = '''        # PANEL-ONLY. `near_identity` (the rung block) and `cross` (panel against rungs) are
        # removed by ruling: eight models differing in one scalar are near-identity rather than
        # shared process, so they are not a reference. Their removal also removes the only
        # mixed-convention part of this arm -- the rungs were bottleneck embeddings while the
        # panel is pooled features.
        return {"shared_lineage": np.concatenate([sam, dino]),
                "shared_lineage_sam_only": sam,
                "shared_lineage_dino_only": dino,
                "unrelated": unrelated,
                "all_panel": pairs(PANEL)}'''
if old in text:
    text = text.replace(old, new)
    # the rung views are no longer needed
    text = text.replace('''    for name in rungs:
        block = np.load(Path(args.ladder) / ("E_%s.npy" % name))[rows].astype(np.float64)
        views[name] = builder.build(name, block).unwhitened
        del block
        gc.collect()''',
'''    # The rungs are not loaded: no surviving level involves them.''')
    text = text.replace('    order = [n for n in order]', '    order = list(PANEL)')
    text = re.sub(r'^    order = .*$', '    order = list(PANEL)', text, count=1, flags=re.M)
    path.write_text(text)
    import ast
    ast.parse(text)
    print("calibration_levels: rung levels removed, panel-only, rungs not loaded")
else:
    print("calibration_levels: level block not found -- inspect by hand")

# ---- 2. knn_measures: a check must report how many items it evaluated ----
path = S / 'knn_measures.py'
text = path.read_text()
before = text
text = text.replace(
    'grams, spaces, pairs[:args.check_pairs], args.check_rows, args.seed)',
    'grams, spaces, pairs[:args.check_pairs], args.check_rows, args.seed)\n'
    '    # Every check reports how many items it evaluated. This one examines a SUBSET of pairs\n'
    '    # and a SUBSET of rows, and a check that looks at less than it appears to is the shape\n'
    '    # that has caught us repeatedly -- so the counts travel with the verdict.\n'
    '    print("  sanity check evaluated %d of %d pairs on %d of %d rows"\n'
    '          % (min(args.check_pairs, len(pairs)), len(pairs), args.check_rows,\n'
    '             len(next(iter(spaces.values())))), flush=True)')
if text != before:
    path.write_text(text)
    import ast
    ast.parse(text)
    print("knn_measures: sanity check now prints its pair and row counts")
else:
    print("knn_measures: call site not found -- inspect by hand")
