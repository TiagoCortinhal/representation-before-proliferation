# MIDL paper bundle — 4 November 2026

`/mnt/beegfs/home/tiago.fernandes/paper_bundle_20261104/` on the CiTIUS HPC.

Everything the paper needs to be recomputed from cached embeddings: the library at a pinned commit,
every analysis script, every result JSON, all four cohorts' embeddings, the comparison populations,
and the frame lists. Nothing was deleted or moved to build it; the bundle is additive.

## What is a real copy and what is a link

| part | size | form |
|---|---|---|
| `code/library/src` | 3.2 MB | real copy, commit `10aed6bc32bf319d41803ee929693255ea43b018`, tree clean |
| `code/scripts` | — | real copy, 125 Python scripts |
| `code/jobs` | — | real copy, 95 shell/sbatch wrappers |
| `results` | 7.7 MB | real copy, 124 result JSONs |
| `embeddings/pooled` | 391 MB | real copy |
| `embeddings/comparison` | 110 MB | real copy |
| `frame_lists` | 14 MB | real copy |
| `embeddings/dense` | 259 GB apparent | **symlinks**, 33 files, 0 broken |

Real additional disk usage: **525 MB**.

**The dense caches are symlinks, and that is a weaker guarantee than the rest of this bundle.**
Hard links were attempted first — they would have been real directory entries costing no space —
but this filesystem refused them, so the fallback is symbolic. Consequences, stated rather than
discovered later:

- They resolve correctly today (verified: 0 broken of 33).
- They break if `data_repr_before_prolif/dense_full/` is moved, renamed or deleted.
- They do not survive a plain copy off this filesystem. To relocate the bundle intact use
  `tar -czhf` (the `h` dereferences links and materialises 259 GB) or copy `dense_full` separately.

Duplicating 261 GB was rejected deliberately: the caches are immutable, the filesystem has 35 TB
free but the copy buys nothing, and the risk it removes is not storage but accidental source
deletion — which a `superseded/` move policy already covers.

## Cohorts, as the frame lists record them

Produced by `code/scripts/frame_lists.py`, which is the single interface the extraction and the
analyses both take. Builders feed it where the library has one; the cache's own frames manifest is
the authority where it does not.

| cohort | frames | patients | d/n at 150 | k at 0.406% | chance |
|---|---|---|---|---|---|
| FETAL PLANES | 12,058 | 1,670 | 0.0124 | 49 | 0.00406 |
| HC18 | 999 | **none** | 0.1502 | 4 | 0.00401 |
| UCL | 424 | 51 | 0.3538 | 2 | 0.00473 |
| African | 450 | 127 | 0.3333 | 2 | 0.00445 |

Plus `frame_lists/matched_brain/`: **20 draws** of 999 brain frames from FETAL PLANES, drawn
patient-disjointly, each at d/n = 0.1502 — matching HC18 exactly. This is the pre-registration
row-E control, which holds category and d/n fixed and varies site alone. It is a control, not a
cohort, and is not a column in T2 or T3. Draws span roughly 320–345 patients each; per-draw patient
counts and any final-patient truncation are recorded in each list's own spec.

HC18's `patient` column is empty **by record**, not by omission: its public release ships no
subject structure, and its `patient` field holds 999 filename stems. An analysis needing patient
grouping therefore fails loudly instead of silently treating 999 images as 999 subjects.

## Embeddings

`embeddings/pooled/` — 16 encoders each for `fp_emb_notext`, `ucl_emb_notext_v2` and
`afr_emb_notext`; `hc18_emb` holds 26 caches, a superset of the panel. `labels/` carries
`fp_labels.npz`, `afr_labels.npz`, `hc18_labels.npz` and `hc18_derived.npz`.

**UCL is pinned to `ucl_emb_notext_v2` deliberately.** The library disagrees with itself here:
`cohorts/ucl.py` names `ucl_emb_notext`, which has no manifest record at all, while
`config.COHORT_CACHES` pins the v2 directory at digest `bb1aa2d606b35739dcf913e911295e2e`. Both
directories exist, both hold all sixteen encoders, and they differ — max abs diff 0.0306 on SAM. So
"UCL" resolves to different embeddings depending on which route a caller takes. The bundle contains
the pinned one. Related and worth knowing: `check_cache`, the digest guard the library's own
documentation describes as the protection against this, is **called from nowhere**.

`embeddings/comparison/` — `ladder_3way` (the latent-dimension and parameter ladders) and
`rand_HC18`, `rand_UCL`, `rand_AFRICAN_PLANES` (untrained twins for the external cohorts). The
FETAL PLANES untrained twins are **not** here as pooled caches because they do not exist in that
form: they exist only as dense maps, and are the 17 `*-random_s*_final.npy` files under
`embeddings/dense/`. That is also why the panel-twin comparator is mean-pooled on both sides.

`embeddings/dense/` — 33 files: 16 trained encoders and 17 untrained twins. Needed for the
mean-pooled sensitivity arm, the granularity curve, and the twin specificity control.

## Caveats on the SD-DIFT column

FETAL PLANES carries the post-swap N=16 per-row-keyed ensemble. The three external cohorts' SD-DIFT
caches predate it (2 Oct for HC18, 4 Oct for UCL and African) and are single-draw,
batch-position-keyed. They are **not comparable across cohorts** until re-extracted at N=16 on the
1,873 external frames. Any cross-cohort SD-DIFT pair read off this bundle as it stands confounds
cohort with extraction convention.

## Reproducing from the bundle

`code/library/src` on `PYTHONPATH` ahead of `code/scripts`, which is the layout the job wrappers in
`code/jobs` assume. The library refuses to run anywhere except HPC compute nodes, `hpc-fat*`, and
`gpu-server` — the login node is rejected by design, so analyses go through `sbatch`. Two
environments exist and are not interchangeable: the stored ISBI results reproduce only under
sklearn 1.4.0, and the figure PNG is byte-exact only under conda-forge matplotlib with
freetype 2.14.1.
