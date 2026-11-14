#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""One interface for "which frames": a FRAME LIST. Cohort builders are a convenience over it.

HC18 proved the builder abstraction does not cover every cohort -- the library has no HC18 builder,
its cache is pinned by name in `COHORT_CACHES` alone, and its only authority is its own
`frames.npz`. Adding a path-list BRANCH beside a `--cohort` flag would make HC18 the exception and
guarantee the next cohort is an exception too. So the path list is the primary interface and the
builders feed it: a cohort with no builder is the ordinary case rather than the broken one.

A frame list is deliberately more than paths, because an analysis needs to index the cached
embeddings, not just read images:

* ``path``    absolute image path, which is what an EXTRACTION consumes.
* ``row``     row index into that cohort's ``E_<encoder>.npy``, which is what an ANALYSIS consumes.
              For FETAL PLANES these differ from ``arange(n)`` because the analysis set is a
              12,058-of-12,400 filter; for HC18, UCL and the African set the caches are already
              exactly the cohort, so ``row`` is ``arange(n)``.
* ``patient`` grouping key where one exists, and the empty string where it does not. HC18's public
              release ships no subject structure, so its ``patient`` column is empty BY RECORD
              rather than by omission -- and an analysis that needs patient grouping can then fail
              loudly instead of silently treating 999 filename stems as 999 subjects.
* ``plane``   category label where one exists, as an integer code, with the vocabulary carried
              alongside. HC18 carries a single value.

Every list also records how it was derived, so a number can be traced to a frame set without
re-deriving it. Writing one is cheap and reading one is exact, which is the point: the frame set
stops being an argument reconstructed per script.
"""

import argparse
import json
import pathlib

import numpy as np

CACHES = {
    "FETAL_PLANES": ("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/"
                     "fp_emb_notext"),
    "HC18": "/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/hc18_emb",
    "UCL": ("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/"
            "ucl_emb_notext_v2"),
    "AFRICAN": ("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/"
                "afr_emb_notext"),
}
"""Cache directory per cohort. UCL is pinned to ``ucl_emb_notext_v2`` DELIBERATELY: the library's
``cohorts/ucl.py`` names ``ucl_emb_notext``, which has no manifest record, while
``config.COHORT_CACHES`` pins the v2 directory. Both exist, both hold all sixteen encoders, and they
differ (max abs diff 0.0306 on SAM), so the name alone is not enough and the choice is recorded
here rather than left to whichever route a caller takes."""

LABELS = {
    "FETAL_PLANES": ("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/"
                     "fp_emb/fp_labels.npz"),
    "AFRICAN": ("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/"
                "afr_emb/afr_labels.npz"),
}


def _npz(path):
    """Load an npz that may have been written by a newer numpy than this environment.

    The African and HC18 label files carry object arrays pickled by a numpy whose private module
    moved to ``numpy._core``. Aliasing it is preferable to re-exporting the labels, because
    re-exporting would change the bytes a pinned digest covers.
    """
    import importlib
    import sys

    import numpy.core
    sys.modules.setdefault("numpy._core", numpy.core)
    for sub in ("multiarray", "umath", "numeric", "numerictypes"):
        try:
            sys.modules.setdefault("numpy._core." + sub,
                                   importlib.import_module("numpy.core." + sub))
        except Exception:
            pass
    return np.load(path, allow_pickle=True)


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


def _strings(values):
    return np.array([str(v) for v in values])


def build(cohort):
    """A frame list for `cohort`, from its builder where one exists and its cache where not."""
    cache = pathlib.Path(CACHES[cohort])
    note, keep = "", None

    if cohort == "FETAL_PLANES":
        # The builder exists and is the authority for the no-text analysis filter, so it is used
        # -- as a PRODUCER of the list, not as a separate code path.
        from representation_analysis.config import Config
        from representation_analysis.data import FrameSource
        config = Config()
        source = FrameSource(config, condition="no-text")
        built = source.cohort("FETAL_PLANES", labels_path=LABELS["FETAL_PLANES"])
        keep = np.asarray(built.keep)
        stored = _npz(LABELS["FETAL_PLANES"])
        row = np.flatnonzero(keep)
        with _npz(_frames_file(cache)) as frames:
            path = _strings(frames["path"])[keep]
        patient = _strings(stored["patient"][keep])
        plane = np.asarray(stored["plane"][keep], dtype=int)
        vocabulary = [str(v) for v in stored["plane_names"]]
        # fp_labels.npz carries no per-frame identifier, so comparing its `patient` column -- which
        # is what the library's guard does -- cannot detect a swap of two frames of the SAME
        # patient, and 84.6% of frames sit in groups where such a swap could hide. The filenames
        # carry a Plane<n> token on all 12,400 frames and each token maps to exactly one class, so
        # the PATH verifies the plane row by row. One disagreement refuses the build.
        import re as _re

        token = _re.compile(r"[Pp]lane[_-]?(\d+)")
        found = [token.search(pathlib.Path(str(p)).name) for p in path]
        if all(found):
            from_path = np.array([int(m.group(1)) for m in found])
            mapping = {}
            for value in np.unique(from_path):
                classes = {int(c) for c in plane[from_path == value]}
                if len(classes) != 1:
                    raise SystemExit(
                        "REFUSING: filename token Plane%d covers fp_labels classes %s. The label "
                        "order does not match the frame order." % (value, sorted(classes)))
                mapping[int(value)] = classes.pop()
            if len(set(mapping.values())) != len(mapping):
                raise SystemExit(
                    "REFUSING: two filename tokens map to one fp_labels class: %s" % mapping)
            note += ("; plane VERIFIED against the Plane<n> filename token on %d of %d frames"
                     % (len(path), len(path)))
        else:
            raise SystemExit(
                "REFUSING: %d of %d FETAL PLANES filenames carry no Plane<n> token, so the frame "
                "order cannot be verified and a positional attachment would be unchecked."
                % (sum(1 for m in found if not m), len(path)))
    else:
        # No builder, or none needed: the cache IS the cohort. This is the ordinary case.
        with _npz(_frames_file(cache)) as frames:
            keys = list(frames.keys())
            path = _strings(frames["path"])
            n = len(path)
            if "patient" in keys and cohort != "HC18":
                patient = _strings(frames["patient"])
            else:
                # HC18's `patient` field holds 999 filename stems, not subjects. Recording it as
                # EMPTY is the honest column: a downstream patient bootstrap must fail, not run on
                # 999 pseudo-subjects.
                patient = np.array([""] * n)
            if cohort == "FETAL_PLANES" and "plane" in keys:
                # fp_emb_notext/frames.npz holds a COARSENED 4-class plane column that folds
                # Fetal thorax, Maternal cervix and Other into one `other` bucket. The analysis
                # uses the 6-class column from fp_labels.npz. Refused here so no caller can reach
                # the wrong one by taking the cache's own file.
                raise SystemExit(
                    "REFUSING: frames.npz's `plane` for FETAL PLANES is the 4-class coarsening "
                    "(thorax, cervix and other collapsed). Read the 6-class column from "
                    "fp_labels.npz instead.")
            if "plane" in keys:
                raw = frames["plane"]
                try:
                    plane = np.asarray(raw, dtype=int)
                    vocabulary = []
                except (TypeError, ValueError):
                    vocabulary = sorted({str(v) for v in raw})
                    lookup = {name: index for index, name in enumerate(vocabulary)}
                    plane = np.array([lookup[str(v)] for v in raw], dtype=int)
            else:
                plane = np.zeros(n, dtype=int)
                vocabulary = ["unlabelled"]
            row = np.arange(n)
        note = "cache frames.npz is the authority (no builder in the library for this cohort)"
        if cohort == "AFRICAN" and pathlib.Path(LABELS["AFRICAN"]).exists():
            labels = _npz(LABELS["AFRICAN"])
            # JOIN BY ID, NEVER BY POSITION. The previous version attached these columns after a
            # length check alone, which displaced 402 of 450 labels: the label file runs
            # plane0, plane2, plane1 where the frame list runs plane0, plane1, plane2. Every
            # African plane probe then sat at chance. An unmatched frame refuses the build.
            if "filename" not in labels:
                raise SystemExit(
                    "REFUSING: %s has no `filename` column, so its columns can only be attached "
                    "positionally, which is the defect this guard exists to prevent."
                    % LABELS["AFRICAN"])
            index_of = {pathlib.Path(str(v)).stem: i
                        for i, v in enumerate(np.asarray(labels["filename"]).ravel())}
            order = [index_of.get(pathlib.Path(str(p)).stem) for p in path]
            missing = [str(p) for p, o in zip(path, order) if o is None]
            if missing:
                raise SystemExit(
                    "REFUSING: %d of %d African frames are absent from %s by filename, e.g. %s. "
                    "A positional fallback would put labels on the wrong frames."
                    % (len(missing), len(path), LABELS["AFRICAN"], missing[:3]))
            order = np.asarray(order, dtype=int)
            displaced = int((order != np.arange(len(order))).sum())
            patient = _strings(np.asarray(labels["patient"])[order])
            plane = np.asarray(labels["plane"], dtype=int)[order]
            vocabulary = [str(v) for v in labels["plane_names"]] \
                if "plane_names" in labels else vocabulary
            note += ("; patient and plane from afr_labels.npz, JOINED BY filename on %d of %d "
                     "frames, %d of which the old positional attachment would have displaced"
                     % (len(order), len(path), displaced))

    spec = {"cohort": cohort, "cache": str(cache), "n": int(len(path)),
            "derivation": note,
            "plane_vocabulary": vocabulary,
            "n_patients": int(len({p for p in patient.tolist() if p})),
            "has_patient_grouping": bool(any(patient.tolist())),
            "d_over_n_at_150": float(150.0 / len(path)),
            "k_at_0p406pct": int(max(1, round(0.00406 * len(path)))),
            "chance_at_that_k": float(max(1, round(0.00406 * len(path))) / (len(path) - 1))}
    return spec, path, row, patient, plane


def write(out, spec, path, row, patient, plane):
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, path=path, row=row, patient=patient, plane=plane,
             spec=json.dumps(spec))
    print("wrote %s: %s n=%d, %s, d/n=%.4f, k=%d, chance=%.5f, patient grouping %s"
          % (out, spec["cohort"], spec["n"],
             "%d patients" % spec["n_patients"] if spec["has_patient_grouping"]
             else "NO patient grouping", spec["d_over_n_at_150"], spec["k_at_0p406pct"],
             spec["chance_at_that_k"], "yes" if spec["has_patient_grouping"] else "no"),
          flush=True)
    return out


def read(path):
    """Read a frame list. Returns (spec, path, row, patient, plane)."""
    with np.load(path, allow_pickle=True) as store:
        return (json.loads(str(store["spec"])), _strings(store["path"]),
                np.asarray(store["row"], dtype=int), _strings(store["patient"]),
                np.asarray(store["plane"], dtype=int))


def matched_draws(cohort, label_substring, target_n, draws, seed, out_dir):
    """Patient-disjoint subsamples of one category, matched in n. Each draw is a frame list.

    The row-E control is 999 brain frames from FETAL PLANES, matching HC18's d/n = 0.1502 exactly
    so that category and d/n are held fixed and site alone varies. Twenty draws rather than one,
    because a single subsample of 999 from 1,018 patients can be lucky and the comparison against
    HC18 has to be trustworthy.

    Patient-disjoint means whole patients are taken until the target is reached, so no patient
    contributes to a draw twice; the last patient is truncated to land exactly on the target, and
    the truncation is recorded.
    """
    spec, path, row, patient, plane = build(cohort)
    codes = [index for index, name in enumerate(spec["plane_vocabulary"])
             if label_substring.lower() in str(name).lower()]
    if len(codes) != 1:
        raise SystemExit("REFUSING: %r matches %d labels in %s; the code must be derived, so an "
                         "ambiguous vocabulary is a stop rather than a guess"
                         % (label_substring, len(codes), spec["plane_vocabulary"]))
    inside = plane == codes[0]
    if inside.sum() < target_n:
        raise SystemExit("REFUSING: only %d frames carry %r, fewer than the %d requested"
                         % (inside.sum(), label_substring, target_n))
    subjects = sorted({p for p in patient[inside].tolist() if p})
    by_subject = {s: np.flatnonzero(inside & (patient == s)) for s in subjects}
    rng = np.random.default_rng(seed)
    written = []
    for draw in range(draws):
        order = rng.permutation(len(subjects))
        picked, taken, truncated = [], 0, None
        for position in order:
            block = by_subject[subjects[position]]
            if taken + len(block) <= target_n:
                picked.append(block)
                taken += len(block)
            else:
                need = target_n - taken
                if need > 0:
                    picked.append(rng.choice(block, need, replace=False))
                    truncated = {"subject": subjects[position], "took": int(need),
                                 "of": int(len(block))}
                    taken = target_n
                break
            if taken == target_n:
                break
        selected = np.sort(np.concatenate(picked))
        draw_spec = dict(spec)
        draw_spec.update({
            "cohort": "%s_%s_matched%d_draw%02d" % (cohort, label_substring.lower(),
                                                    target_n, draw),
            "n": int(len(selected)),
            "derivation": "patient-disjoint subsample of %s frames from %s, draw %d of %d, "
                          "seed %d; matched in n to HC18 so d/n is identical"
                          % (label_substring, cohort, draw, draws, seed),
            "control_for": "pre-registration row E: holds category and d/n fixed, varies site",
            "n_patients": int(len({p for p in patient[selected].tolist() if p})),
            "truncated_subject": truncated,
            "d_over_n_at_150": float(150.0 / len(selected)),
            "k_at_0p406pct": int(max(1, round(0.00406 * len(selected)))),
            "chance_at_that_k": float(max(1, round(0.00406 * len(selected)))
                                      / (len(selected) - 1))})
        written.append(str(write(pathlib.Path(out_dir) / ("%s.npz" % draw_spec["cohort"]),
                                 draw_spec, path[selected], row[selected],
                                 patient[selected], plane[selected])))
    print("\n%d draws written; each %d frames, d/n %.4f (HC18 is 0.1502)"
          % (draws, target_n, 150.0 / target_n), flush=True)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="/mnt/beegfs/home/tiago.fernandes/jobs_refactor/"
                                         "scratch/frame_lists")
    ap.add_argument("--cohorts", default="FETAL_PLANES,HC18,UCL,AFRICAN")
    ap.add_argument("--matched-draws", type=int, default=20)
    ap.add_argument("--matched-n", type=int, default=999)
    ap.add_argument("--matched-label", default="brain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-matched", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    for cohort in [c for c in args.cohorts.split(",") if c]:
        spec, path, row, patient, plane = build(cohort)
        write(out_dir / ("%s.npz" % cohort), spec, path, row, patient, plane)

    if not args.skip_matched:
        print("\n---- row-E matched control ----", flush=True)
        matched_draws("FETAL_PLANES", args.matched_label, args.matched_n,
                      args.matched_draws, args.seed, out_dir / "matched_brain")
    print("FRAME_LISTS_DONE")
