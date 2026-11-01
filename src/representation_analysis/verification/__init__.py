# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Which modules have passed their equivalence check, and a warning for those that have not.

A ported module that nobody has compared against the implementation it came from is a claim, not
a result. The claim is easy to forget once the code reads well, which is precisely when it is
most dangerous: a module that looks finished gets used, and its numbers enter a table without
anyone recalling that nothing ever checked them.

So an unverified module says so, out loud, every time it is imported. The warning is one line on
stderr, not an exception, because the module must stay usable for the work that finishes its
verification. It is noisy on purpose and it goes away by passing the check, not by silencing it.

`VERIFICATION.md` at the repository root is the readable version of `STATE` below. The two are
meant to agree, and `verification_report()` is what a reader runs to see whether they do.
"""

from __future__ import annotations

import sys

VERIFIED = "verified"
MERGED_UNVERIFIED = "merged-unverified"
NOT_STARTED = "not-started"
INCOMPLETE = "incomplete"
"""Written but not finished. Distinct from merged-unverified: an unverified module runs and
might be right, whereas an incomplete one does not even parse and cannot be imported, so its
warning never fires and the state table is the only place its condition is recorded."""

STATE = {
    "config": (VERIFIED, "equivalence_base.py, 106/106, max abs difference 0; includes 20 frames on disk under none and no-text"),
    "resampling": (VERIFIED, "equivalence_base.py, 106/106, max abs difference 0; includes 20 frames on disk under none and no-text"),
    "data": (VERIFIED, "equivalence_base.py, 106/106, max abs difference 0; includes 20 frames on disk under none and no-text"),
    "space": (VERIFIED, "equivalence_base.py, 106/106, max abs difference 0; includes 20 frames on disk under none and no-text"),
    "probes": (VERIFIED, "equivalence_probes.py, 45/45, max abs difference 0"),
    "similarity": (VERIFIED, "equivalence_similarity.py, 13/13, worst 2.2e-16"),
    "experiments.stitching": (VERIFIED, "equivalence_stitching.py, 26/26, max abs difference 0"),
    "experiments.geometry": (VERIFIED, "equivalence_geometry.py, 21/21, worst 4.4e-16"),
    "controls": (VERIFIED, "equivalence_controls.py, 57/57, all exact"),
    "experiments.external": (MERGED_UNVERIFIED, "equivalence_external.py on the HPC, 30/35. "
                             "The ALINE arithmetic is verified against aline.py. The six cohort "
                             "numbers reproduce to 5 decimals but 5 of them miss the 1e-10 "
                             "tolerance by 1.3e-5 to 5.5e-5; UCL pooled TARGET is exact at "
                             "1.1e-16 while UCL pooled SOURCE is not, which points at the "
                             "source-side probe rather than at the pooling. Not loosening the "
                             "tolerance to make it pass"),
    "experiments.adaptation": (VERIFIED, "equivalence_adaptation.py, 19/19, worst 5.6e-17; nothing trained"),
    "encoders_zoo": (VERIFIED, "equivalence_encoders.py on the HPC, 68/68, max abs difference "
                     "0, now including forward-pass comparisons that the keys-and-shapes version "
                     "lacked; the untrained loader path it relies on is verified separately"),
    "encoders.loading untrained path": (VERIFIED, "check_untrained.py, HPC job 5526248: 16 of "
                                        "16 checked, 16 passed, 0 failures, 0 skipped. Per "
                                        "encoder the weights differ, the OUTPUTS differ on one "
                                        "fixed input, and keys and shapes match. Every loader "
                                        "family is exercised, including the three skipped as "
                                        "merged: FetalCLIP, SD-DIFT, UltraSAM"),
    "experiments.head_masks": (VERIFIED, "check_head_masks.py, 14/14. No equivalence check against block_m/m1_mapping.py is possible: the port changes the row set from image-present to mask-bearing on purpose, so the comparison would have to fail on the thing it fixes. The condition this entry previously named is what was run instead -- it reproduces both counts against the annotations, 2,677 mask-bearing (E6 1,945, Aloka 490, S10 242) and 2,717 image-present (E6 1,949, Aloka 525, S10 243), with the 40-frame difference split per scanner and per sub-plane. Geometric correctness of the warp is not in that check and cannot be, since warp_to_native indexes rows and columns independently; it was reviewed as overlays on 5 frames per scanner"),
    "experiments.radial": (MERGED_UNVERIFIED, "check_radial.py, 28/28 on the synthetic half: "
                           "the median radius over a filled ellipse is 1/sqrt(2) to 6e-04, r = 0 "
                           "at the centroid and r = 1 at the major-axis endpoint to 2.2e-16, and "
                           "the radius is invariant to head size to 2.2e-16. The REAL-mask half "
                           "needs --annotations and has not been run on the HPC rows yet, so the "
                           "0.705-0.719 range the K80 measured is not yet reproduced here"),
    "experiments.spectrum": (VERIFIED, "check_spectrum.py, 65/65, synthetic and closed-form "
                             "throughout: a sinusoid peaks in the ring holding its frequency at "
                             "four frequencies from both axes, the ring populations equal a "
                             "brute-force count of the Nyquist disc (64,279 coefficients on a "
                             "256x320 image), a brightness offset is invisible to 8e-12 and a "
                             "scale by c shifts every log bin by 2 log10 c to 1e-11, a constant "
                             "image gives no finite profile, and one physical pattern sampled on "
                             "two grids lands in the SAME cycles/mm ring and DIFFERENT "
                             "cycles/pixel rings. The last of those is the confound the module "
                             "exists to measure, asserted rather than described. Also pins the "
                             "FIVE native crop sides 106/134/179/179/212 (959x496 is a third "
                             "Voluson E6 native size, found in the smoke run and not covered by "
                             "run_size_probe.py's two-size premise), which decide the scanner on "
                             "the shared row set, and reproduces the empty-ring regression that "
                             "64 cycles/mm bins caused on a 20 mm crop, ring counts [1,0,0,4] "
                             "exactly. There is nothing to be equivalent TO: no "
                             "released code computed a power spectrum, so this is a check of the "
                             "arithmetic and not a port comparison"),
    "experiments.spatial": (VERIFIED, "equivalence_spatial.py on the HPC, 11/11. The port's "
                            "NATIVE maps, pooled onto 7x7 by i1_dense_maps.py's OWN imported "
                            "area weights, against the pilot caches on the 219 frames the two "
                            "row sets share: minimum per-cell cosine 0.99999993 (ResNet50) and "
                            "0.99999996 (DINOv2-B), max relative difference 2.6e-04 and 4.8e-04, "
                            "both at the float16 quantisation floor, no cell below 0.9999"),
    "config.required_path": (VERIFIED, "check_required_paths.py, 16/16 in SUBPROCESSES with a "
                             "doctored environment: unset, empty, whitespace, relative and "
                             "missing all refuse with ACQAUDIT_DATA named, and only an "
                             "absolute existing path starts"),
    "scripts": (VERIFIED, "check_scripts_run.py, 41/41 start on --help in a clean "
                "environment, each in a subprocess. Was 34/41: seven died at argument parsing "
                "or import on stitching.WIDTH and stitching.prepare, both restored at module "
                "level"),
    "legacy": ("copied-unchanged", "legacy_manifest.py; byte-for-byte against the release"),
}


def warn_unverified(module: str) -> None:
    """Announce on import that this module's behaviour has never been compared.

    Called at module scope rather than per method, so the warning appears once per process and
    cannot be missed in the middle of a long run. A module that has passed its check must delete
    its call and move its entry in `STATE`, which is one edit rather than two places to forget.
    """
    state, detail = STATE.get(module, (NOT_STARTED, "not listed in verification_state.STATE"))
    if state == VERIFIED:
        return
    print("UNVERIFIED  representation_analysis.%s: %s (%s). No result may rest on it."
          % (module, state, detail), file=sys.stderr, flush=True)


def verification_report() -> dict:
    """The state of every module, for a reader or a release check to assert against."""
    counts: dict = {}
    for state, _ in STATE.values():
        counts[state] = counts.get(state, 0) + 1
    return {"modules": {name: {"state": state, "detail": detail}
                        for name, (state, detail) in sorted(STATE.items())},
            "counts": counts,
            "fit_for_results": sorted(name for name, (state, _) in STATE.items()
                                      if state == VERIFIED)}

# --------------------------------------------------------------------------------------------- #
# the checks themselves: which ones gate a paper number, and which are internal hygiene
# --------------------------------------------------------------------------------------------- #

GATES_PAPER = "gates-paper-number"
HYGIENE = "internal-hygiene"

DEMONSTRATED = "demonstrated"
NOT_DEMONSTRATED = "not-demonstrated"
CANNOT_DEMONSTRATE_HERE = "cannot-demonstrate-on-a-code-only-host"

CHECKS = {
    # ---- gates a number on the release manifest's IN list -------------------------------------
    "equivalence_similarity": (
        GATES_PAPER, CANNOT_DEMONSTRATE_HERE,
        "The CKNNA and unbiased-CKA estimators. Manifest experiments 3, 4, 10 and 12 all route "
        "through the metrics module, and the release reimplements it, so this is the check that "
        "stands behind the 5.6e-17 agreement the methods must cite. Needs the embedding caches; "
        "demonstrate it on a host that has them."),

    # ---- internal hygiene: structure, wiring, and ports of the PREVIOUS paper's code ----------
    "verify_refactor": (HYGIENE, DEMONSTRATED,
                        "reintroduced CohortLabelsLabels, a double-applied rename inside a method "
                        "body; the undefined-name pass went red where every import-time check "
                        "stayed green"),
    "check_public_api_surface": (HYGIENE, DEMONSTRATED,
                                 "disabled ProbeSuite.label; all six call sites were reported"),
    "check_encoder_closure": (HYGIENE, DEMONSTRATED,
                              "caught an unintended PAPER_ENCODERS reorder during its own stage"),
    "check_cohort_metadata": (HYGIENE, DEMONSTRATED,
                              "refused HC18 while its manifest cache record was absent"),
    "check_registry": (HYGIENE, DEMONSTRATED,
                       "asserts its own refusals positively: duplicate, unnamed and unknown names"),
    "check_checks": (HYGIENE, DEMONSTRATED,
                     "emptied check_registry's result list; it still exited 0 on its own and "
                     "check_checks reported it as evaluating zero items"),
    "check_cohort_labels": (HYGIENE, DEMONSTRATED,
                        "left the operator column unrestricted in FetalPlanesLabels; the port no longer matched the transcribed retired body and the check refused"),
    "check_analysis_contract": (HYGIENE, DEMONSTRATED,
                        "made Analysis.execute skip its requirement check; the dispatch-refusal claim went red"),
    "check_hc18_cohort": (HYGIENE, DEMONSTRATED,
                        "returned HC18's CSV order instead of sorted order; the row-order claim against the cache's frame list went red"),
    "equivalence_generation_a": (HYGIENE, DEMONSTRATED,
                        "perturbed ProbeSuite.balanced_accuracy by 1e-12; the tolerance-0 comparison refused"),
    "equivalence_legacy_ports": (HYGIENE, DEMONSTRATED,
                        "shifted the ridge penalty by 0.1 per cent; the comparison against the frozen GroupedRidge refused"),
    "legacy_manifest": (HYGIENE, DEMONSTRATED,
                        "added one comment to a frozen legacy file; the hash comparison refused. Restored byte-exactly, verified by md5"),
}
"""Every check this tree runs, classified and with its demonstration status.

**The classification is scoped to what is in THIS tree, and that is most of the answer.** Of the
manifest's fourteen IN-list experiments, the code for GCCA sharedness, lattice enrichment, the
capability probe, slot churn and the autoencoder ladder is not here at all -- it is the working
repository. What is here and routes to an IN-list number is the CKNNA estimator, so exactly one
check falls in the gating class.

Everything else is internal hygiene or an equivalence against the PREVIOUS paper's implementation.
Those are worth having and are not worth the same obligation: a hygiene check that cannot fail
wastes a reader's trust, while a gating check that cannot fail can put a wrong number in a table.

``NOT_DEMONSTRATED`` is a recorded status, not a failure. It says the check has never been watched
going red, which is a weaker claim than passing and is written down rather than assumed away.

**How a demonstration is done here: perturb the SUBJECT, not the check.** Emptying a check's own
result list proves only that ``check_checks`` notices an empty run. What the rule asks for is that
the check refuses a wrong input, so each entry below names the change made to the code the check
watches, and each was run three times -- clean, mutated, restored -- with the file's md5 compared
before and after. ``legacy_manifest`` was demonstrated by editing a frozen file and is the one
where that matters: it was restored byte-exactly and re-verified at 21/21.
"""


def check_report() -> dict:
    """The checks by class and demonstration status, for a release check to assert against."""
    out: dict = {"by_class": {}, "gating_not_demonstrated": []}
    for name, (kind, status, detail) in sorted(CHECKS.items()):
        out["by_class"].setdefault(kind, []).append(
            {"check": name, "status": status, "detail": detail})
        if kind == GATES_PAPER and status == NOT_DEMONSTRATED:
            out["gating_not_demonstrated"].append(name)
    out["counts"] = {kind: len(rows) for kind, rows in out["by_class"].items()}
    return out
