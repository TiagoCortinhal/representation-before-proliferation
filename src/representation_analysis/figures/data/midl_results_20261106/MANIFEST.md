# MIDL results bundle, assembled 2026-11-06 09:26:14

## Read this first

**No file in this bundle is a tagged number.** Tag 1 has not been made. Every result
here is a pre-tag cross-check, and rule 8 of the frozen plan recomputes all of them in
the tagged pass. Where a file is superseded by a fix or ran on a withdrawn row set,
that is stated against the item.

Known defects that affect several files at once:

- intervals labelled ci95 in older files are PAIR bootstraps, which understate the
  uncertainty of a mean by roughly three times; the encoder bootstrap replaces them;
- the probe out-of-fold predictions were never persisted, so every capability and
  error-consistency number is recomputed after the probe pass;
- files written before today carry no configuration stamp and no commit, because the
  analysis directory was not a git repository until 17:45 on 5 November;
- outputs written before the write gate may contain interpretive prose, published
  constants, or bare NaN tokens.

## Items

### E1 — SUPERSEDED BY A FIX

Ran before majority_crossing was recorded. It carries above-null count 342 and no crossing; the crossing is the paper's dimension and must come from the rerun. Sharedness top five 0.9678 0.9607 0.9406 0.9310 0.9085; sharedness at index 50 = 0.421953.

- `e1_spectrum_FETAL_PLANES.json (175231 bytes)`

### E2 — PARTIAL

No single E2 run exists yet. cka_two_intervals is a PARTIAL file. E2 must also store the four 16x16 matrices per cohort, which no script does yet.

- `cka_two_intervals.partial.json (11981 bytes)`
- `f2_heatmap.json (21334 bytes)`
- `cka_spaces.json (27939 bytes)`
- `cka_biased_probe.json (9386 bytes)`

### E3 — CROSS-CHECK

T3 native. Ran before the cell rule, the stamp and the gate.

- `calibration_levels.json (19572 bytes)`

### E4 — NO FILE

The k = 1..49 curves have not been run.

- no file

### E5 — CROSS-CHECK

Architecture contrast material; the 41/79 partition is not separately recorded.

- `knn_reconcile.json (30214 bytes)`

### E6 — CURRENT, WITH CAVEATS

The two native files are the primary and the sensitivity. Their brackets are ci95_pair_bootstrap, which understates the mean's uncertainty by roughly 3x; the encoder bootstrap replaces them at the tag. k was 121/79 at the 1% lattice fraction, not the canonical 0.406%, so mutual k-NN moves at the frame and patient levels. The two _ceiling files are E6's between-model ceiling, which is not estimable at frame or patient level. granularity_named5/all6 without `native` are the earlier mean-pooled runs.

- `granularity_native_named5.json (12608 bytes)`
- `granularity_native_all6.json (12572 bytes)`
- `granularity_native_named5_ceiling.json (16918 bytes)`
- `granularity_native_all6_ceiling.json (16918 bytes)`
- `granularity_named5.json (12600 bytes)`
- `granularity_all6.json (12604 bytes)`

### E7 — NO FILE

HC18 against the 20 matched draws has not been run.

- no file

### E8 — CROSS-CHECK

Restriction lattice at a fixed fraction.

- `knn_lattice.json (91847 bytes)`

### E9 — NO FILE

Same-patient share of mutual neighbours has not been run.

- no file

### E10 — INPUTS ONLY

The recorded split and its digests. The 13 rungs are NOT retrained: P2 failed in 68 s and rung_cache_digests.json is the vacuous run that passed on zero caches.

- `ladder_split_20261105.json (89473 bytes)`
- `rung_cache_digests.json (2114 bytes)`
- `check_holdout_disjoint.json (1694 bytes)`
- `recover_split.json (2448 bytes)`

### E11 — CROSS-CHECK, PROBES DISCARDED

These used probe predictions that were never saved, so E11's capability values are recomputed from the probe pass (P3). Pair-level analysis at n=120, not per-encoder.

- `capability_trend_jackknife_20261105.json (55722 bytes)`
- `capability_trend_withmofo_20261104.json (19855 bytes)`
- `capability_trend_nomofo_20261104.json (19855 bytes)`

### E12 — NO FILE

New script, tag 2. The rung-to-panel distance and the collinearity control were never computed.

- no file

### E13 — CROSS-CHECK ON A WITHDRAWN ROW SET

n_analysis_rows 4878, the positional holdout withdrawn for 57.5% training contamination, and shared_rank 41 rather than the majority crossing. Panel observed mean 0.7006, null p95 mean 0.2508, all 16 beat their own p95. Two-arm respecification applies.

- `rank_matched_null.json (57960 bytes)`

### E14 — CROSS-CHECK

The 2x2 of pooling by cohort and the dimension against n.

- `crossing_2x2.json (9691 bytes)`
- `width_vs_dn.json (12246 bytes)`
- `width_sweep.json (13154 bytes)`
- `trace_crossing.json (10075 bytes)`

### E15 — NO FILE

Thin runner over E2's matrices; E2 does not store them yet.

- no file

### E16 — CURRENT

cka_impl_compare is the three-implementation check: max |cka_fast - library| 6.661e-16, max |cka_fast - vendored| 6.966e-11, both inside 1e-10, so CKA routes to cka_fast. Procrustes, mutual k-NN and CKNNA against their references are not yet run.

- `cka_impl_compare.json (4586 bytes)`
- `verify_cka_fast.json (6361 bytes)`
- `verify_null_parallel2.json (2192 bytes)`
- `verify_spec.json (3891 bytes)`

### E17 — CROSS-CHECK, PROBES DISCARDED

Same defect as E11: the out-of-fold predictions were not persisted, so E17 is recomputed from P3. The per-category extension does not exist.

- `e17_functional.json (73866 bytes)`

### E18 — NO FILE

New script, tag 2.

- no file

### E20 — NO FILE

Invocations of the E2 and E1 runners per cell; not yet run.

- no file

### E21 — CURRENT, ALL FOUR COHORTS

Pixel reference, 64x64 greyscale through the cohort's own mask store, then standardise -> 150 unwhitened. Per-encoder values for all four measures, the 2,000-draw bootstrap over the 16 encoder values, and range_min/range_max labelled as a range. Ranks verified against the files: 0 of 256 cells differ from the log-parsed table. MOFO is lowest on CKA and rank 16 on every measure in every cohort; USFM is rank 1 on CKA and Procrustes in all four.

- `e21_pixels_FETAL_PLANES.json (14830 bytes)`
- `e21_pixels_HC18.json (14804 bytes)`
- `e21_pixels_UCL.json (14777 bytes)`
- `e21_pixels_AFRICAN_PLANES.json (14795 bytes)`

### S1 — CROSS-CHECK

Mean-pooled granularity, the labelled sensitivity.

- `granularity_named5.json (12600 bytes)`
- `granularity_all6.json (12604 bytes)`

### S2 — CURRENT

The six-class partition including Other, same file as E6's sensitivity arm.

- `granularity_native_all6.json (12572 bytes)`

### S4 — TIMING ONLY

Frame-MDS timing profile. The S4 run itself is not complete.

- `profile_mds.json (9477 bytes)`

### subsample — CURRENT

One frame per patient, seed 20261106, pinned by digest: FETAL PLANES 1,670 rows at k=7, UCL 51 at k=1 (CKNNA 2), African 127 at k=1 (CKNNA 2), HC18 none (no subject structure). E2's calibration and E1's sensitivity check both read these rows.

- `patient_subsample_20261106.json (46689 bytes)`

### config — SUPPORTING

The frozen configuration and the auditors. audit_literals still records 30 failures.

- `midl_frozen_config.json (30039 bytes)`
- `audit_literals.json (9219 bytes)`
- `cohort_facts.json (8679 bytes)`
- `spec_audit.json (25648 bytes)`
- `audit_limits.json (2632 bytes)`
