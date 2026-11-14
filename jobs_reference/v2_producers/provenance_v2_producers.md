# v2 / phase-2 producer provenance (rebuilt)

Scratch commit (local, no push): `43fd0bbe05da0e56cb9f951618df99f1a9750732`
Analysis tree (representation_analysis) pinned at `10aed6bc32bf319d41803ee929693255ea43b018`.

Its files correspond to scratch commit 43fd0bbe05da0e56cb9f951618df99f1a9750732. No file job 5529590 uses changed after it started (Start 2026-11-09T11:48:19; all wave-1 producer mtimes <= 11:48:18), so the committed versions equal the loaded versions.

## v2 core wave 1 — job 5529590
chain `wave1_chain.py` sha `831e7295ee67e60b`; sbatch `core_v2_wave1.sbatch` sha `a5a2ac4399b858df`
- primary_space (per frame set) — `primary_space_check.py` sha `6087ecfce7cac962`
- E1 (natural, pin, 14 balanced draws, externals) — `gcca_spectrum.py` sha `2967c7667f4a5060`
- E2 (natural, externals) — `e2_agreement.py` sha `3ae67fc904fa9d79`
- E21 (natural, externals) — `e21_pixel_reference.py` sha `7ec63a32d97e4c9b`
- E5 (117, 120) — `arch_contrast.py` sha `e51dcb205b36b214`
- E3 (pin1062) — `e3_calibration.py` sha `e367c6fb14179982`
- E6 (natural; dense_full_v2) — `granularity.py` sha `082ce47f7c43ffbd`
- P3 (biometric) — `probe_pass.py` sha `2829725bf48fba83`
- reference_metrics (vendored kNN/CKNNA) — `reference_metrics.py` sha `ce67e51bb2984e0c`
- frozen (gate/stamp) — `frozen.py` sha `5b59225ae1b03b14`
- frame_lists — `frame_lists.py` sha `566a7c73b30aaaaa`
- space_store — `space_store.py` sha `a7a91ad236ee92f6`

## v2 wave 2 (pending launch) — producers
- E2 external k=5 — `e2_agreement.py` sha `3ae67fc904fa9d79`
- E3 external (--frame-list) — `e3_calibration.py` sha `e367c6fb14179982`
- C7 (intervals + difference) — `c7_correctness_split.py` sha `41ec281974934938`
- E11 capability (LOEO all-16) — `e11_capability.py` sha `e4551a4347bf8666`
- E11 few-shot arm — `e11_fewshot_arm.py` sha `73c07e72984cbf77`
- E17 errors (LOEO all-16) — `e17_errors.py` sha `4a66126e224b00c3`
- E18 model map — `e18_model_map.py` sha `a606b88b1a4ea1fa`
- E13 inside-share — `e13_inside_share.py` sha `d3f1f626f41d18e3`
- E26 shared content (both arms + complement) — `e26_shared_content.py` sha `661f1a37cb9de6b4`
- E26 v2 — `e26_v2.py` sha `7f15a50e2f1001eb`
- E27 pooled (per-plane + corrected random) — `e27_pooled.py` sha `0826ef04811027f3`
- Table 2 (three rows) — `table2_published.py` sha `c040c2286496346a`
- matched partners (same-patient bar) — `matched_partners.py` sha `3770b35f4f29031c`

## phase 2 (pending) — 9 producers
- `e21_paired.py` sha `c489b5b13cb239eb`
- `e21_decomposition.py` sha `e8aab8e315562428`
- `c8_local_linear.py` sha `c32a168c90fad3c1`
- `space_study.py` sha `a5e00c1276ad2674`
- `e26_content_audit.py` sha `4a73b0d1804a414a`
- `e26_curves.py` sha `b17f54b11a0f4183`
- `subplane_level.py` sha `caa38afaec6a556d`
- `c7_fewshot_correctness.py` sha `d5901940160f30df`
- `rtd_pairs.py` sha `7d44e3c449420100`

## ISBI legacy manifest — NOT v2
ISBI legacy manifest, NOT v2. These are the old ISBI-paper repro producers (abl_analyze.py, isbi_corpus_harvest.py, verify_refs.py, make_bib.py, deckfig16.py, and one provenance entry with no script). They do NOT produce v2 results and were mislisted as 'v2 producers' in the zip's PROVENANCE.md.
