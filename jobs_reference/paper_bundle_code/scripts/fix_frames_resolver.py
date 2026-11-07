#!/usr/bin/env python3
"""Resolve the frames file per cache instead of assuming `frames.npz`.

UCL's cache names it `ucl_frames.npz`; HC18 and the African set use `frames.npz`. Assuming one name
made UCL a FileNotFoundError, which is the right failure mode but not a working interface -- and
hard-coding a name per cohort would reintroduce exactly the per-cohort special-casing the frame-list
interface exists to remove.

So the name is resolved: prefer `frames.npz`, else a single `*frames*.npz` that is not a
`_readable` companion. More than one candidate is a STOP rather than a guess, because picking the
wrong frames file silently changes which images a number came from.

Validated before writing.
"""
import ast, pathlib

path = pathlib.Path('frame_lists.py')
text = path.read_text()

helper = '''
def _frames_file(cache):
    """The frames manifest inside a cache, by resolution rather than by assumed name.

    `frames.npz` where it exists, else the single `*frames*.npz` that is not a `_readable`
    companion. Ambiguity stops the run: the wrong frames file silently changes which images a
    reported number came from.
    """
    cache = pathlib.Path(cache)
    direct = cache / "frames.npz"
    if direct.exists():
        return direct
    candidates = [p for p in sorted(cache.glob("*frames*.npz"))
                  if "readable" not in p.name.lower()]
    if len(candidates) == 1:
        return candidates[0]
    raise SystemExit("REFUSING: %d frames manifests in %s (%s); the name must resolve to exactly "
                     "one, because the wrong one silently changes which images a number came from"
                     % (len(candidates), cache, [p.name for p in candidates]))


'''
anchor = 'def _strings(values):'
if text.count(anchor) != 1:
    raise SystemExit("REFUSING: _strings anchor not unique")
cand = text.replace(anchor, helper.lstrip('\n') + anchor)

before = cand.count('cache / "frames.npz"')
cand = cand.replace('_npz(cache / "frames.npz")', '_npz(_frames_file(cache))')
if 'cache / "frames.npz"' in cand.replace('direct = cache / "frames.npz"', ''):
    raise SystemExit("REFUSING: an assumed frames.npz path survives outside the resolver")
ast.parse(cand)
path.write_text(cand)
print("frame_lists: frames manifest resolved per cache (%d call sites rewritten)" % (before - 1))
