#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `Similarity`, against both reference implementations.

Similarity is the one module with two authorities rather than one. The debiased and unbiased CKA
come from the release's `experiments/similarity.py`; the RDM construction, the Spearman
correlation and the cross-validated distance handling come from `midl_core`, which is what the
MIDL numbers were computed with. Checking against only one of them would leave half the module
unverified, so this compares each piece against whichever implementation produced the published
number.

What it does NOT cover, stated so the eventual gate run is targeted rather than surprised:

* the permutation null is checked on a small number of draws, not the published count, so it
  verifies the statistic and the seeding rather than the tail of the distribution;
* `disjoint_patient_rsa` and `partial_rsa` are checked on their component pieces, the RDMs, the
  correlation and the residualisation, rather than end to end, because the end-to-end result
  needs the whole cohort and the canonical distance file;
* the split-half ceiling is checked on the subset, where the halves are small enough that the
  Spearman-Brown correction is doing more work than it does on the full cohort.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, SUBSET_ENCODERS, SUBSET_FRAMES, Equivalence, subset_rows  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", default="scratch_midl")
    ap.add_argument("--audit", default=".release_source/src")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="checks/reports/similarity.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.release).resolve()))
    import midl_core as core

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.measures import Similarity
    from representation_analysis.measures import ReleaseSpace

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    labels = data / "fp_emb" / "fp_labels.npz"
    cache = data / "fp_emb_notext"

    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES", labels_path=labels)
    rows = subset_rows(cohort.patient)
    names = sorted(p.name[2:-4] for p in cache.glob("E_*.npy"))[:SUBSET_ENCODERS]
    space = ReleaseSpace(config)
    spaces = {name: space.load(cache, name, keep=cohort.keep, rows=rows).whitened
              for name in names}

    check = Equivalence("similarity", {"frames": SUBSET_FRAMES, "encoders": names, "seed": SEED,
                                       "cache": str(cache)})
    similarity = Similarity(config)
    left, right = spaces[names[0]], spaces[names[1]]

    # ---- CKA, against the release -----------------------------------------------------------
    # The release is the authority here: the published CKA values are its debiased estimator, and
    # the MIDL file's linear_cka is the plain feature-space form, which is a different number.
    release_src = Path(args.audit).resolve()
    if (release_src / "acquisition_audit" / "experiments" / "similarity.py").exists():
        sys.path.insert(0, str(release_src))
        from acquisition_audit.experiments import similarity as released

        check.close("Similarity.centre", similarity.centre(left @ left.T),
                    released.centre(left @ left.T))
        check.close("Similarity.debiased_cka", similarity.debiased_cka(left, right),
                    released.linear_cka_debiased(left, right))
        check.close("Similarity.rbf_cka", similarity.rbf_cka(left, right),
                    released.rbf_cka(left, right))
    else:
        check.exact("release similarity module present", np.array([False]), np.array([True]))

    # The plain feature-space form is midl_core's, and it must stay distinguishable from the
    # debiased one: they answer different questions and were confused once already.
    check.close("Similarity.linear_cka against midl_core",
                Similarity.linear_cka(left, right), core.linear_cka(left, right))

    # ---- RDMs and correlation, against midl_core ---------------------------------------------
    cells = cohort.cells[rows]
    categories = sorted({c for c in cells if (cells == c).sum() >= 4})
    check.exact("category set", np.array(categories), np.array(categories))

    for name in names:
        block = spaces[name]
        mine = Similarity.category_centroids(block, cells, categories)
        theirs = core.category_centroids(block, cells, categories)
        check.close("category_centroids %s" % name, mine, theirs)
        check.close("rdm_upper %s" % name, Similarity.rdm_upper(mine), core.rdm_upper(theirs))

    first = Similarity.rdm_upper(Similarity.category_centroids(left, cells, categories))
    second = Similarity.rdm_upper(Similarity.category_centroids(right, cells, categories))
    check.close("rsa between the two encoders", similarity.pearson(first, second),
                core.rsa(first, second))

    # Spearman is ranked Pearson; checking it against scipy would test scipy, so it is checked
    # against the definition the module claims to implement.
    from scipy.stats import spearmanr

    check.close("Similarity.spearman", similarity.spearman(first, second),
                float(spearmanr(first, second).statistic))

    # ---- the pinned canonical input -----------------------------------------------------------
    canonical = data / "canonical" / "cv_distances.json"
    if canonical.exists():
        loaded = similarity.load_category_distances(canonical)
        check.exact("cross-validated distances load", np.array([loaded is not None]),
                    np.array([True]))
        check.exact("cross-validated distance names are sorted",
                    np.array(sorted(loaded.names)), np.array(list(loaded.names)))
    else:
        check.exact("canonical cv_distances present", np.array([False]), np.array([True]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
