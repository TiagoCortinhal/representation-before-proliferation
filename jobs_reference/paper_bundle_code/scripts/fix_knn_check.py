#!/usr/bin/env python3
"""Make the sanity check report how many items it evaluated. VALIDATE BEFORE WRITING.

Two fixes in one file.

The code fix: `knn_measures`' sanity check runs on `pairs[:args.check_pairs]` and
`args.check_rows` rows. It narrows nothing reported, but a check that examines fewer items than it
appears to is the shape that keeps catching us, so the counts now travel with the verdict.

The process fix: my previous patcher called `path.write_text(text)` and THEN `ast.parse(text)`, so
when the inserted lines had the wrong indentation it left a broken file on disk and only then
raised. That is the same family as "persist before formatting" and "an artefact's existence is not
evidence of its currency": **validate, then write.** This script parses the candidate text first
and writes nothing unless it compiles.
"""

import ast
import pathlib

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
path = S / 'knn_measures.py'
text = path.read_text()

old = '''            print("  sanity check PASSED", flush=True)'''
new = '''            # Every check reports how many items it evaluated. This one examines a SUBSET of
            # pairs and a SUBSET of rows, and a check that looks at less than it appears to is
            # the shape that has caught us repeatedly -- so the counts travel with the verdict.
            print("  sanity check PASSED on %d of %d pairs, %d of %d rows"
                  % (min(args.check_pairs, len(pairs)), len(pairs), args.check_rows,
                     len(next(iter(spaces.values())))), flush=True)'''

if old not in text:
    raise SystemExit("REFUSING: anchor not found; nothing written")
if text.count(old) != 1:
    raise SystemExit("REFUSING: anchor appears %d times, so the edit is ambiguous; nothing "
                     "written" % text.count(old))

candidate = text.replace(old, new)
ast.parse(candidate)          # validate FIRST
path.write_text(candidate)    # write only if it compiles
print("knn_measures: sanity check now reports its pair and row counts (validated before write)")
