#!/usr/bin/env python3
"""Which scripts read E_SD-DIFT.npy directly, and which of those would now see the 342 NaN rows.

The swap left the 342 non-analysis rows as NaN so that reading them fails loudly. That is only
safe for code that applies the cohort filter. `ReleaseSpace.load` does -- but only when
`len(block) == len(keep)`, and anything that bypasses it has to apply `[keep]` itself.

Classification is syntactic and deliberately CONSERVATIVE: a read is called FILTERED only if the
cohort mask is applied on the same line or within the next three, which is how every correct
instance in this tree is written. Anything else is reported as NEEDS REVIEW rather than as broken,
because a false "safe" here is the failure this audit exists to prevent.
"""
import re
from pathlib import Path

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
LOAD = re.compile(r'np\.load\([^)]*E_[^)]*\)')
FILTER = re.compile(r'\[keep\]|\[\s*keep\s*\]|keep=|keep\b.*\]|cohort\.keep')

filtered, review, viaload = [], [], []
for path in sorted(S.glob('*.py')):
    try:
        lines = path.read_text().splitlines()
    except Exception:
        continue
    if 'ReleaseSpace' in '\n'.join(lines) and not LOAD.search('\n'.join(lines)):
        if re.search(r'\.load\(\s*(Path\()?\s*args?\.', '\n'.join(lines)):
            viaload.append(path.name)
        continue
    for number, line in enumerate(lines):
        if not LOAD.search(line):
            continue
        window = '\n'.join(lines[number:number + 4])
        entry = (path.name, number + 1, line.strip()[:110])
        (filtered if FILTER.search(window) else review).append(entry)

print("=" * 78)
print("FILTERED -- applies the cohort mask within 3 lines of the read: %d" % len(filtered))
for name, number, line in filtered:
    print("  %-28s :%-4d %s" % (name, number, line))
print()
print("=" * 78)
print("NEEDS REVIEW -- no cohort mask found near the read: %d" % len(review))
for name, number, line in review:
    print("  %-28s :%-4d %s" % (name, number, line))
print()
print("via ReleaseSpace.load (filter applied inside, when lengths match): %d" % len(viaload))
for name in viaload:
    print("  %s" % name)
