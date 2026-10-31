# What this tree is, and what is verified about it

A consolidation of the `representation-before-proliferation` code onto one class API, built from
the `release-v1.0-2026-10-31` tree. It follows the target structure in `REFACTOR_PLAN.md`: the
eight classes are the only public surface, the retired helpers are kept with their reasons, and
nothing was deleted.

## Why this was not built on v1.0's `core/` and `registries/`

The v1.0 tree carried a `core/` + `registries/` + `cli.py` layer that looked like the intended
architecture. It was not used by anything and could not compute a paper row; the five measurements
behind that judgement are in `superseded/WHY.txt`. It had also broken the tree it was added to, by
overwriting `cohorts/` with a stub and displacing the real package to `cohorts_old/` — one swap
that broke 24 of 113 scripts and checks, the gate scripts among them.

The class layer that already existed and already carried the behaviour is the base instead:
`Config`, `FrameSource`, `Controls`, `ReleaseSpace`, `ProbeSuite`, `Similarity`, `Resampler`,
`EmbeddingCache`, `EncoderZoo`, plus the real cohort classes restored from `cohorts_old/`.

## The public surface

| class | module | owns |
|---|---|---|
| `Config` | `config.py` | every constant and path; `with_probes()` for ablations |
| `FrameSource` | `data.py` | frames, labels, masks, the catch-all restriction |
| `EncoderZoo` | `encoders/zoo.py` | the 16 encoders and their untrained counterparts |
| `EmbeddingCache` | `embedding.py` | extracted vectors on disk and their provenance |
| `ReleaseSpace` | `space.py` | the exact-SVD fixed-width space |
| `Similarity` | `similarity.py` | CKA, CKNNA, RSA, partial RSA |
| `ProbeSuite` | `probes.py` | patient-grouped probes, balanced accuracy, erasure |
| `Resampler` | `resampling.py` | jackknife, half-sample, nulls, intervals |
| `Stitching` | `experiments/stitching.py` | the retention matrix and the release's randomized space |

`import representation_analysis` constructs no model, reads no cache and does not import `torch`.

## What changed

**Retirements.** `spaces.py` and `probing.py` moved to `superseded/generation_a/`; `core/`,
`registries/`, `cli.py`, the cohort stub and five `encoders/*_models.py` moved to
`superseded/v1.0_scaffold/`. `cohorts_old/` was restored to `cohorts/`. `encoders_zoo.py` became
`encoders/zoo.py` and is re-exported from `encoders/__init__.py`.

**Ports.** 13 scripts moved off `spaces`, 12 off `probing`, 12 off `encoders_zoo`; 4 experiment
modules moved off `probing`.

**Three additions, each because a call site needed it and nothing provided it.**

- `Fitted.predict_proba` — `external.py` and `run_external.py` read confidences off a fitted
  probe, which `ProbeSuite` had no way to return. Carries the retired copy's class-alignment
  argument so stacked folds cannot put different classes in the same column.
- `Config.with_probes()` — two scripts sweep the penalty from the command line. Routing that
  through the config keeps one source for the constants and puts the override in the provenance,
  instead of a probe constructor carrying its own default beside a config that declares the same
  number. Unknown field names raise rather than being silently ignored.
- `Stitching.load_spaces()` — the cached-and-reduced loader the 5 matrix scripts needed. On
  `Stitching` and not `ReleaseSpace` deliberately; see below.

**`FrameSource.available`, `.restricted` and `.frame_paths` are static** because none of them
touches instance state, so a caller does not need a `Config` and therefore does not need the host
guard satisfied to use them.

## The one trap worth repeating

`load_spaces` was NOT folded into `ReleaseSpace`. `ReleaseSpace` takes an exact
`numpy.linalg.svd`; every published retention came from `StandardScaler` then
`PCA(whiten=True, random_state=0)` at sklearn's default solver, which is the randomized solver at
every shape in this audit. The two agree to 1e-13 on leading components and diverge by order one
on trailing ones — on a 500x512 block the 149th whitened component differs by 2.65 — and the
whitening carries `sqrt(n)` against sklearn's `sqrt(n - 1)`, which neither a ridge at fixed alpha
nor a logistic probe at fixed C is invariant to. A caller who wanted published numbers and reached
for `ReleaseSpace` would get a plausible table matching nothing in the paper. `Stitching.reduced`
is the release path, and `load_spaces` sits beside it so the choice cannot be made by accident.

## What is verified, and what is not

Verified, reproducible with the commands below:

- **69/69** package modules import.
- **113/113** scripts and checks resolve every internal import.
- **0** undefined names and **0** syntax errors across `src/`, `scripts/`, `checks/` (pyflakes).
- **All 9 classes** construct and compute on synthetic input.
- **19/19 exact equivalences** between each retired helper and its replacement, at tolerance
  `0.0`, including the whitened space at max absolute difference `0.0` across four widths.

**Not verified: no paper row has been recomputed.** Nothing here establishes that the gate still
reads 95/95 or that any MIDL row reproduces. That needs the embedding caches and an allowed host,
and it is the gate's job. The equivalence check covers the retired helpers as pure functions, not
the experiment modules that call them.

Two further caveats, stated rather than worked around:

- `Config()` cannot be instantiated on media-server. `require_allowed_host()` allows only the HPC
  compute nodes and `gpu-server`; the verification below sets `ACQAUDIT_ALLOW_HOST=media-server`,
  which is the documented single-host override and shows up in the provenance. Real runs should
  happen on an allowed host without it.
- The verification ran under the `midl_refactor` env with one BLAS thread, matching
  `refactor.lock`. The stored ISBI results reproduce under scikit-learn 1.4.0 and not 1.7.2, and
  the figure PNG is byte-exact only under conda-forge matplotlib with freetype 2.14.1, so the
  two-environment split still applies.

## Re-running the verification

```sh
export ACQAUDIT_ALLOW_HOST=<this host>
export ACQAUDIT_DATA=<absolute path>  ACQAUDIT_CACHE=<absolute path>
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PYTHONPATH=src python checks/verify_refactor.py
PYTHONPATH=src python checks/equivalence_generation_a.py --out checks/reports/generation_a.json
PYTHONPATH=src python checks/legacy_manifest.py --out checks/reports/legacy.json
```

The first two are new. `legacy_manifest.py` is the release's own check that the frozen copies in
`src/representation_analysis/legacy/` are byte-identical to their originals modulo import lines;
it should still pass 21/21, and it is the reason that directory was not tidied away.
