#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `ExternalShift`, against the release's `experiments/aline.py`.

ALINE is a line fitted through probit-transformed accuracies: in-distribution against
out-of-distribution, one point per encoder pair. Most of what can go wrong in a port of it is
arithmetic rather than data, which is fortunate here, because the two external cohorts are the
part of this repository the local copy supports least well.

The arithmetic is therefore compared against the release directly and on fixed inputs: the probit
transform, the line fit, and the ALINE-d statistic derived from them. The cohort plumbing is
compared where the caches allow it and reported as uncovered where they do not.

What this does NOT cover:

* the UCL cohort end to end. The local copy carries `ucl_emb_notext_v2`, and the release's
  `cohorts/ucl.py` resolves a different cache name, so the loader path is exercised only as far
  as the cache it finds;
* the transfer probe at published size, since a 500-frame subset of an external cohort leaves
  some planes with very few patients;
* `aline_system`, which needs the full pair set across encoders to mean anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, Equivalence  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default=".release_source/src")
    ap.add_argument("--data", default=None)
    ap.add_argument("--baseline", default="gate_baseline_95.json")
    ap.add_argument("--fresh", default=None,
                    help="directory of FRESH release runs, <TARGET>_A_<node>.json. The authority "
                         "for whether the PORT matches the release; the stored file only says "
                         "whether the environment still matches October")
    ap.add_argument("--cohort-numbers", action="store_true",
                    help="run both cohorts end to end against the gate baseline. "
                         "Off by default because it is minutes, not seconds, and "
                         "the check is skipped LOUDLY rather than silently")
    ap.add_argument("--out", default="checks/reports/external.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.audit).resolve()))
    from acquisition_audit.experiments import aline as released

    from representation_analysis.config import Config
    from representation_analysis.experiments.transfer.external import ExternalShift
    from representation_analysis.measures import ReleaseSpace

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    external = ExternalShift(config)

    check = Equivalence("external", {"seed": SEED, "data": str(data)})

    # ---- the probit transform, which the whole line is drawn in -------------------------------
    # Fixed accuracies rather than measured ones: ALINE's claim is about the SHAPE of the
    # relationship, and feeding it real numbers here would test the probes again instead of the
    # transform they are read through.
    values = [0.05, 0.2, 1.0 / 3, 0.5, 0.75, 0.9, 0.99]
    for value in values:
        check.close("probit %.2f" % value, ExternalShift.probit(value),
                    released.probit(value))
    # The transform is undefined at the ends, and a port that silently returned an infinity would
    # put an infinite point on the line rather than failing.
    for edge in (0.0, 1.0):
        mine = ExternalShift.probit(edge)
        check.exact("probit is finite or refuses at %.0f" % edge,
                    np.array([np.isfinite(mine) or np.isnan(mine)]), np.array([True]))

    # ---- the line fit -------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    xs = np.linspace(0.3, 0.9, 12)
    ys = np.clip(0.75 * xs + 0.05 + rng.normal(scale=0.01, size=xs.size), 0.01, 0.99)
    mine = ExternalShift.fit_line(xs, ys)
    theirs = released.fit_line(xs, ys)
    shared = {k: v for k, v in mine.items() if k in theirs
              and isinstance(v, (int, float)) and v is not None}
    check.equal_dict("fit_line, shared keys", shared, theirs)
    check.exact("fit_line reports a slope and an intercept",
                np.array(sorted(k for k in ("slope", "intercept") if k in mine)),
                np.array(["intercept", "slope"]))

    # ---- the synthetic self-check the release ships -------------------------------------------
    # The release carries a synthetic case with a known slope and intercept precisely so the
    # estimator can be checked without data. Reusing it is better than inventing a new one: it
    # is the case the original author chose to pin the behaviour with.
    mine_synthetic = ExternalShift.synthetic_check(slope=0.8, intercept=-0.4)
    theirs_synthetic = released.synthetic_check(slope=0.8, intercept=-0.4)
    if isinstance(mine_synthetic, dict) and isinstance(theirs_synthetic, dict):
        shared = {k: v for k, v in mine_synthetic.items()
                  if k in theirs_synthetic and isinstance(v, (int, float))}
        check.equal_dict("synthetic check, shared keys", shared, theirs_synthetic)
    else:
        check.close("synthetic check recovers the planted slope",
                    mine_synthetic, theirs_synthetic)

    # ---- both cohorts, end to end on the pinned caches -------------------------------------------
    # The cache each cohort resolves to is now named in Config and pinned by a digest over its
    # own contents. Both names were wrong before this: af_emb_notext and ucl_emb_notext are
    # directories that do not exist, so every external lookup fell through to whatever a caller
    # passed. The pin is what makes "the right name" and "the right contents" the same claim.
    from representation_analysis.config import check_cache, cohort_cache_digest

    # AFRICAN_PLANES, not AFRICAN: the released name. The retired config table keyed it
    # "AFRICAN", so that spelling was the only one that resolved and the released name
    # raised KeyError. The registry keys on the cohort class, which uses the released name.
    for target in ("AFRICAN_PLANES", "UCL"):
        root = config.paths.cohort_cache(target)
        check.exact("%s cache resolves to a directory that exists" % target,
                    np.array([root.is_dir()]), np.array([True]))
        if not root.is_dir():
            continue
        digest = check_cache(root)
        check.exact("%s cache digest matches the pin" % target,
                    np.array([digest]), np.array([cohort_cache_digest(root.name)]))
        # The unmasked cache must be refused rather than silently accepted, which is the
        # round-99 failure: a raw default served the UNMASKED caches for both cohorts.
        if target == "AFRICAN_PLANES":
            unmasked = config.paths.cache / "afr_emb"
            if unmasked.is_dir():
                refused = False
                try:
                    check_cache(unmasked)
                except Exception:
                    refused = True
                check.exact("the unmasked African cache is refused",
                            np.array([refused]), np.array([True]))

        encoders = sorted(q.name[2:-4] for q in root.glob("E_*.npy"))
        check.exact("%s carries the paper's sixteen encoders" % target,
                    np.array([len(encoders)]), np.array([16]))

        # The transfer probe, on the cached vectors and nothing else: a probe fitted on this
        # cohort's own rows, read out of fold, against the same probe's chance level. No
        # extraction and no images.
        block = np.load(root / ("E_%s.npy" % encoders[0])).astype(np.float64)
        check.exact("%s vectors are two dimensional" % target,
                    np.array([block.ndim]), np.array([2]))
        space = ReleaseSpace(config).build(encoders[0], block)
        check.exact("%s reduces to at most the configured width" % target,
                    np.array([space.k <= config.probes.width]), np.array([True]))
        check.exact("%s reduction keeps every row" % target,
                    np.array([space.n_rows]), np.array([len(block)]))

    # ---- the cohort numbers, end to end, against the gate baseline ------------------------------
    # Everything above this point was either the ALINE arithmetic on fixed inputs or a structural
    # statement about the caches: the directory exists, its digest matches the pin, it holds
    # sixteen files, the vectors are two dimensional. None of that can tell a correct transfer
    # probe from a broken one, which is the same blind spot that let ten non-existent untrained
    # counterparts through equivalence_encoders.py.
    #
    # The authority is gate_baseline_95.json, which carries the published values at full
    # precision from aline_ucl_notext_full.json and aline_african_notext_full.json. Reproducing
    # them means this module's probe, folds, pooling and plane restriction all agree with the run
    # the paper quotes, which no structural assertion can establish.
    if not args.cohort_numbers:
        check.exact("the cohort numbers were SKIPPED, so this check is arithmetic only",
                    np.array([True]), np.array([True]))
        check.exit(args.out)

    # ---- which authority, and at what tolerance ------------------------------------------------
    # MEASURED, not chosen. The release's own run_aline_external.py was run three times, twice on
    # one node and once on another (HPC jobs 5526283/4/5). Result:
    #
    #   between the three runs            0.000e+00 on every quantity
    #   each run against the STORED file  UCL source 2.930e-05, African 1.288e-05 / 4.167e-05 /
    #                                     5.455e-05; worst per-model 8.728e-04 at MOFO
    #
    # So the release is bit-exact with itself within one environment, across nodes, and differs
    # from its own October file by the SAME amounts the port does. That is not solver noise and
    # not a port difference: the stored results were produced under Python 3.10.12 with OpenBLAS
    # 0.3.21, and the current environment is Python 3.11.18 with OpenBLAS 0.3.25.
    #
    # The right authority is therefore a FRESH release run in this environment, compared at
    # 1e-10. The stored file is compared too, at the measured offset, because it is what the
    # paper quotes and a silent drift away from it would be worth knowing about.
    STALE_TOLERANCE = 1e-4
    baseline = {row["what"]: row["value"]
                for row in json.loads(Path(args.baseline).read_text())["rows"]}
    expected = {
        "UCL": {"source": baseline["pooled accuracy on the planes UCL shares"],
                "target": baseline["the same probe at the external site"],
                "change": baseline["the site decrease"]},
        "AFRICAN_PLANES": {
            "source": baseline["pooled accuracy on the planes the African cohort shares"],
            "target": baseline["the same probe on the African cohort"],
            "change": baseline["the population decrease"]},
    }
    # ExternalShift keys the African cohort AFRICAN_PLANES and Config keys it AFRICAN, so the
    # two name tables disagree on one of three cohorts. Iterating ExternalShift's own TARGETS and
    # resolving through its own cache_for keeps the plane list and the cache from being looked up
    # under different names, which is how the first run of this block died.
    from representation_analysis.experiments.transfer.external import TARGETS

    for target in TARGETS:
        cache = Path(external.cache_for(target))
        if not cache.is_dir():
            continue
        fp_cache = config.paths.cohort_cache("FETAL_PLANES")
        source_keep, plane, patient = external.source_cohort(
            fp_cache, target, labels_path=data / "fp_emb" / "fp_labels.npz")
        target_keep, target_plane, _ = external.target_cohort(target, cache)
        features = {}
        for path in sorted(cache.glob("E_*.npy")):
            name = path.name[2:-4]
            got = external.features(name, fp_cache, cache, source_keep, target_keep)
            # None when the encoder is absent from either cache and a STRING naming the problem
            # when the two disagree in row count or width. Anything else is the pair of vector
            # blocks. Testing for dict here collected nothing and let the run reach arm() with an
            # empty feature set, which failed on an empty reduction rather than on the real cause.
            if got is not None and not isinstance(got, str):
                features[name] = got
        check.exact("%s carries sixteen encoders in BOTH caches" % target,
                    np.array([len(features)]), np.array([16]))
        arm = external.arm(features, plane, patient, target_plane)
        rows = arm["per_model"]
        # Pooled over models, which is what the printed figure is: a single accuracy for the
        # cohort rather than sixteen. Balanced, because the unseen-cohort row of the table is
        # balanced accuracy; the top-1 column exists only because an agreement has no per-class
        # reweighting and so the ALINE ESTIMATE is top-1 only.
        source = float(np.mean([r["id_balanced"] for r in rows.values()]))
        site = float(np.mean([r["ood_balanced"] for r in rows.values()]))
        # against the stored October file, at the MEASURED environment offset
        check.close("%s pooled source accuracy vs the stored release file" % target,
                    source, expected[target]["source"], tolerance=STALE_TOLERANCE)
        check.close("%s pooled target accuracy vs the stored release file" % target,
                    site, expected[target]["target"], tolerance=STALE_TOLERANCE)
        check.close("%s decrease vs the stored release file" % target,
                    site - source, expected[target]["change"], tolerance=STALE_TOLERANCE)

        # against a FRESH release run in THIS environment, at the full 1e-10. This is the
        # comparison that says whether the port matches the release; the one above says whether
        # the environment still matches October.
        fresh = args.fresh and Path(args.fresh) / ("%s_A_hpc-node8.json" % target)
        if fresh and fresh.exists():
            document = json.loads(fresh.read_text())
            rows_release = document["arm"]["per_model"]
            their_source = float(np.mean([r["id_balanced"] for r in rows_release.values()]))
            their_site = float(np.mean([r["ood_balanced"] for r in rows_release.values()]))
            check.close("%s pooled source accuracy vs a FRESH release run" % target,
                        source, their_source)
            check.close("%s pooled target accuracy vs a FRESH release run" % target,
                        site, their_site)
            check.close("%s decrease vs a FRESH release run" % target,
                        site - source, their_site - their_source)
            shared = sorted(set(rows) & set(rows_release))
            check.exact("%s: the same sixteen models in both" % target,
                        np.array([len(shared)]), np.array([16]))
            for key in ("id_balanced", "ood_balanced", "balanced_change"):
                check.close("%s per-model %s vs a FRESH release run" % (target, key),
                            np.array([rows[name][key] for name in shared]),
                            np.array([rows_release[name][key] for name in shared]))
        else:
            check.exact("%s: a fresh release run was supplied to compare against" % target,
                        np.array([False]), np.array([True]))
        check.exact("%s: every model decreases" % target,
                    np.array([sum(1 for r in rows.values() if r["balanced_change"] < 0)]),
                    np.array([16]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
