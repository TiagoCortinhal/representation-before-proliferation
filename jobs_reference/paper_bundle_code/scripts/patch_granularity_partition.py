#!/usr/bin/env python3
"""Category-level RSA on the five NAMED planes as primary, six-class as a labelled sensitivity.

This is not an extra test. It is the same test on the partition it should always have used, and it
REPLACES the existing category-level RSA number rather than adding to it.

`Other` holds 4,197 of 12,058 frames, 34.8%, and is the largest class. It is a catch-all of
non-standard planes, not an anatomical category. Correlating representational dissimilarity matrices
over a partition whose largest cell is a catch-all measures agreement that a plane is UNNAMED
alongside agreement on anatomy, so a headline computed over the six-class partition is partly a
number about a non-category. The published value and its ceiling were both computed that way.

Primary is therefore the five named planes, 7,861 frames. The six-class value is reported beside it
and labelled as a sensitivity. If the five-class value is lower, that is the honest number.

The `Other` code is DERIVED from `plane_names` at run time, never hard-coded: a label index is a
property of the cache, and hard-coding one reproduces the defect class at the next re-export.

Restricting the rows changes n, so it changes d/n and the fraction-scaled k as well. Those are
recomputed per partition and printed, rather than inherited from the 12,058 run.

Validated before writing.
"""
import ast, pathlib

path = pathlib.Path('granularity.py')
text = path.read_text()

anchor = '    ap.add_argument("--boot", type=int, default=2000)'
if text.count(anchor) != 1:
    raise SystemExit("REFUSING: --boot anchor not unique")
cand = text.replace(anchor, anchor + '''
    ap.add_argument("--partition", choices=("named5", "all6"), default="named5",
                    help="named5 (PRIMARY): the five named planes, Other excluded. "
                         "all6: every label including the Other catch-all, reported as a "
                         "labelled SENSITIVITY. Primary is named5 because Other is 34.8%% of "
                         "the data and is not an anatomical category.")''')

old = '''    patient, plane, scanner = patient[rows], plane[rows], scanner[rows]'''
new = '''    patient, plane, scanner = patient[rows], plane[rows], scanner[rows]

    # ---- PARTITION. Other is a catch-all, not a category. Its code is derived, never literal. ----
    plane_names = [str(name) for name in stored["plane_names"]] if "plane_names" in stored else []
    other_codes = [index for index, name in enumerate(plane_names)
                   if name.strip().lower() == "other"]
    if args.partition == "named5":
        if len(other_codes) != 1:
            raise SystemExit("REFUSING: expected exactly one 'Other' label in plane_names, found "
                             "%s in %s. The code must be derived, so an ambiguous vocabulary is a "
                             "stop rather than a guess." % (other_codes, plane_names))
        named = plane != other_codes[0]
        dropped = int((~named).sum())
        rows = rows[named]
        patient, plane, scanner = patient[named], plane[named], scanner[named]
        for name in list(views):
            views[name] = views[name][named]
        print("PARTITION named5 (PRIMARY): dropped %d '%s' frames, %d remain in %d classes"
              % (dropped, plane_names[other_codes[0]], len(rows), len(set(plane.tolist()))),
              flush=True)
    else:
        print("PARTITION all6 (SENSITIVITY, includes the Other catch-all): %d frames in %d classes"
              % (len(rows), len(set(plane.tolist()))), flush=True)

    # n changed with the partition, so d/n and the fraction-scaled k change with it and are
    # recomputed here rather than inherited from the 12,058 run.
    _k = max(1, int(round(0.00406 * len(rows))))
    print("CONFIGURATION: cohort FETAL PLANES | partition %s | %d frames | %d patients | "
          "d/n at 150 = %.6f | pooling native | k %d | chance %.5f"
          % (args.partition, len(rows), len(set(patient.tolist())), 150.0 / len(rows), _k,
             _k / float(len(rows) - 1)), flush=True)'''
if cand.count(old) != 1:
    raise SystemExit("REFUSING: row-slicing anchor not unique")
cand = cand.replace(old, new)

ast.parse(cand)
path.write_text(cand)
print("granularity: --partition named5 (primary) / all6 (sensitivity), Other code derived")
