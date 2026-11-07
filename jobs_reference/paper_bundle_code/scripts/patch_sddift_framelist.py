#!/usr/bin/env python3
"""Put the extraction on the frame-list interface, and REMOVE the cohort route rather than branch.

The extraction hard-coded `source.cohort("FETAL_PLANES", ...)`, so it could not run on HC18 at all:
the library has no HC18 builder. The fix is not a path-list branch beside a `--cohort` flag, because
that makes HC18 the exception and the next cohort an exception too. The cohort route is removed and
`--frame-list` is the only way in; `frame_lists.build` produces a list from a builder where one
exists and from the cache's own `frames.npz` where none does, so a cohort without a builder is the
ordinary case.

`--labels` and `--cache` are still ACCEPTED, because the existing sbatch files pass them, but they
are ignored and say so at run time. Silently ignoring an argument that used to select the frame set
is exactly the defect class that put the calibration on 4,878: an argument that no longer does what
its name says must announce that, not disappear quietly.

Validated before writing, then run-checked with --help.
"""
import ast, pathlib

path = pathlib.Path('sddift_reextract.py')
text = path.read_text()

old = '''    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames_store:
        every = np.array([str(p) for p in frames_store["path"]])
    paths = every[keep]
    n = len(paths)'''
new = '''    config = Config()
    config.apply_threads()

    # The FRAME LIST is the only way the frame set enters. No cohort branch: `frame_lists.build`
    # uses a builder where the library has one and the cache's own frames.npz where it does not,
    # so HC18 -- which has no builder -- is handled by the ordinary path rather than an exception.
    import frame_lists
    spec, paths, rows, patient, plane = frame_lists.read(args.frame_list)
    n = len(paths)
    print("FRAME LIST %s" % args.frame_list, flush=True)
    print("  cohort %s | %d frames | %s | d/n at 150 = %.4f | k %d | chance %.5f"
          % (spec["cohort"], n,
             "%d patients" % spec["n_patients"] if spec.get("has_patient_grouping")
             else "NO patient grouping", spec["d_over_n_at_150"], spec["k_at_0p406pct"],
             spec["chance_at_that_k"]), flush=True)
    print("  derivation: %s" % spec["derivation"], flush=True)
    print("  cache rows %d..%d (these index E_<encoder>.npy for the analysis side)"
          % (int(rows.min()), int(rows.max())), flush=True)
    if args.labels or args.cache:
        print("  NOTE --labels/--cache were passed and are IGNORED: the frame list selects the "
              "frame set. Stated rather than silent, because an argument that no longer does "
              "what its name says is how the calibration ended up on 4,878.", flush=True)'''
if text.count(old) != 1:
    raise SystemExit("REFUSING: cohort-route block not found verbatim (found %d)" % text.count(old))
cand = text.replace(old, new)

anchor = '    ap.add_argument("--listing", required=True)'
if cand.count(anchor) != 1:
    raise SystemExit("REFUSING: --listing anchor not unique")
cand = cand.replace(anchor, '''    ap.add_argument("--frame-list", required=True,
                    help="npz written by frame_lists.py: the ONLY way the frame set enters. "
                         "Carries path (for extraction), row (for analysis indexing), patient "
                         "and plane.")
''' + anchor)
for name in ("--labels", "--cache"):
    cand = cand.replace('ap.add_argument("%s", required=True)' % name,
                        'ap.add_argument("%s", default="")  # accepted, ignored, announced' % name)

if 'FrameSource' in cand and 'source.cohort' in cand:
    raise SystemExit("REFUSING: a cohort route survives the edit")
ast.parse(cand)
path.write_text(cand)
print("sddift_reextract: --frame-list is the only frame-set interface; cohort route removed")
