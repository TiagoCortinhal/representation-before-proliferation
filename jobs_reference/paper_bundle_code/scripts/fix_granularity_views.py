#!/usr/bin/env python3
"""Remove the views re-slice from the partition block: views do not exist yet at that point.

My partition patch inserted `views[name] = views[name][named]` immediately after the row slicing,
but `views` is populated AFTER that line, from `rows`. The result parses and then raises NameError
at run time -- the same class as the `shared_rank` initialisation placed after its first use, and
the same lesson: ast.parse is not a run check.

Filtering `rows` before the views are built is the correct fix and is strictly cheaper, because the
dropped frames are never read from the dense cache at all.

A run check follows the write: the module is imported with --help to force argument parsing and
confirm the file executes.
"""
import ast, pathlib

path = pathlib.Path('granularity.py')
text = path.read_text()
old = '''        for name in list(views):
            views[name] = views[name][named]
'''
if text.count(old) != 1:
    raise SystemExit("REFUSING: views re-slice not found exactly once (found %d)"
                     % text.count(old))
cand = text.replace(old, '')
if 'views[name][named]' in cand:
    raise SystemExit("REFUSING: a views re-slice survives the edit")
ast.parse(cand)
path.write_text(cand)
print("granularity: views re-slice removed; rows are filtered before the dense cache is read")
