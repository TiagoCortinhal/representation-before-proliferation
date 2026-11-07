import ast, pathlib, re
p = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/calibration_levels.py')
t = p.read_text()
dead = '        rung_index = [position[n] for n in rungs]\n'
if dead not in t:
    raise SystemExit('REFUSING: dead line not found; nothing written')
c = t.replace(dead, '')
# order must be PANEL only
m = re.search(r'^    order = (.+)$', c, flags=re.M)
print('order line:', m.group(0).strip() if m else 'NOT FOUND')
ast.parse(c)
p.write_text(c)
# now prove no remaining name in the body resolves to rungs at runtime
remaining = [(i+1, l.strip()) for i, l in enumerate(c.splitlines())
             if re.search(r'\brungs\b', l) and not l.strip().startswith('#')
             and 'moved' not in l and '"""' not in l]
print('executable lines still naming rungs:', len(remaining))
for ln, code in remaining[:6]:
    print('  line %d: %s' % (ln, code[:100]))
