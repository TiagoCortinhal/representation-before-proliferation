# `legacy/`: three ISBI analyses, copied rather than ported

Three analyses in this refactor are not being rewritten. They sit here as copies of
`release_0dbaf60`, byte for byte except for their import lines, and they will be refactored only
if they are still in the paper when the rest of the tree is finished.

## Why a copy and not a port

Every other module in `src/representation_analysis/` was rewritten against the frozen base in
`INTERFACES.md`, and each rewrite hands back an equivalence check showing the new method agrees
with the release function it replaced. That trade is worth making for a module whose numbers are
on the gate and whose shape will be read by someone else. It is not worth making for an analysis
whose place in the paper is undecided.

The cost of porting is not the typing, it is the verification. A port has to be proved equal to
the release on real data before anyone may quote its output, and the three analyses here are
expensive to prove: the robustness row fits a probe per scanner per condition per encoder, and
brain sub-plane retention is 240 ridge fits. Spending that on an analysis that may be cut is
spending it twice, because if it stays it will be ported against a base that has moved by then and
proved again. If it goes, it was spent on nothing.

So these three are isolated instead. They keep their own copies of everything they import, down to
`probing`, `spaces`, the cohort loaders and the encoder registry, and they reach into no part of
the new base. That is the whole point of the directory, and it is why the dependencies below were
copied rather than repointed at `Config`, `FrameSource`, `ProbeSuite` and `ReleaseSpace`. A
repointed dependency would make these three depend on five workers' ports, and a change in any one
of them could silently move a number in a paper section nobody is currently editing. A copy cannot
be moved by anyone. It is frozen in the only sense that matters, which is that its inputs and its
code are both fixed.

The claim this directory rests on is narrow and checkable: each file is its release original with
the import lines listed below changed, and nothing else. `checks/legacy_manifest.py` substitutes
every repointed import back to the line the release shipped, hashes the result and compares it
against the release original, so the claim fails loudly if anyone reformats a docstring, drops an
unused import or renames a variable in here. Run it with:

    jobs_refactor/rf_run.sh legacy python checks/legacy_manifest.py --out checks/reports/legacy.json

As of this commit it passes on all 21 files, with 14 import lines changed across the three
runners and none changed in any of the other 18.

## The three analyses, and what each computes

- **lineage** (`experiments/lineage.py`, `scripts/run_lineage.py`) recomputes every mean over model
  pairs that the paper prints, with and without the seven pairs that share initial weights or a
  training recipe, and reports the largest absolute change against the 0.004 the manuscript claims.
  Unrefactored, copied as released.
- **the robustness row** (`scripts/run_robustness_row.py`) measures what each of the four masking
  conditions costs: scanner decodability, pooled and unseen-scanner plane accuracy against a
  random patient split of the same size, and chance-corrected scanner and plane neighbourhood
  purity, on every frame and again on the subset where a sector was genuinely found. It carries no
  module of its own, all of its analysis code is in the script. Unrefactored, copied as released.
- **brain subplanes** (`cohorts/brain_subplanes.py`, `scripts/run_brain_subplane.py`) asks whether
  the scanner still dominates within one anatomical plane, over the three brain sub-planes: cell
  counts, sub-plane against scanner decodability, the unseen-scanner decrease against a patient
  split, purity, and sub-plane retention under the linear maps. Unrefactored, copied as released.

## Every file copied

`md5 copied` is the hash of the file as it landed here, before any import line was touched, so the
byte-for-byte claim can be checked without trusting this README. For the 18 dependencies it is
also the hash of the file now, because nothing in them changed.

| release path in `release_0dbaf60` | here | md5 original | md5 copied |
|---|---|---|---|
| `src/acquisition_audit/experiments/lineage.py` | `experiments/lineage.py` | `703c034f68d00dbebdf4585cd0dbfe2a` | `703c034f68d00dbebdf4585cd0dbfe2a` |
| `src/acquisition_audit/cohorts/brain_subplanes.py` | `cohorts/brain_subplanes.py` | `0ce028d16971c4edf606e9f5697bd5b8` | `0ce028d16971c4edf606e9f5697bd5b8` |
| `scripts/run_lineage.py` | `scripts/run_lineage.py` | `04e5b532cffd9861d8387d485a4b9416` | `04e5b532cffd9861d8387d485a4b9416` |
| `scripts/run_robustness_row.py` | `scripts/run_robustness_row.py` | `91cb7d98f04e117ea65d0f7abc50c93f` | `91cb7d98f04e117ea65d0f7abc50c93f` |
| `scripts/run_brain_subplane.py` | `scripts/run_brain_subplane.py` | `ee2391aaacea57959d6ba721db1b9b1b` | `ee2391aaacea57959d6ba721db1b9b1b` |
| `src/acquisition_audit/environment.py` | `environment.py` | `cbbecbe63435f81f55edf6c3d5eb762c` | `cbbecbe63435f81f55edf6c3d5eb762c` |
| `src/acquisition_audit/paths.py` | `paths.py` | `f6967b2fc43662458cc68d5751972d9c` | `f6967b2fc43662458cc68d5751972d9c` |
| `src/acquisition_audit/fp_labels.py` | `fp_labels.py` | `3fd6e16dec15ce9b672174973a9c6c00` | `3fd6e16dec15ce9b672174973a9c6c00` |
| `src/acquisition_audit/probing.py` | `probing.py` | `810a3061c91643d9848c0a9b1fd5cc43` | `810a3061c91643d9848c0a9b1fd5cc43` |
| `src/acquisition_audit/spaces.py` | `spaces.py` | `326653e6a7c265f675a816d524618689` | `326653e6a7c265f675a816d524618689` |
| `src/acquisition_audit/experiments/__init__.py` | `experiments/__init__.py` | `f4eb83f1ff6aab69ce34c6114f1fe131` | `f4eb83f1ff6aab69ce34c6114f1fe131` |
| `src/acquisition_audit/experiments/stitching.py` | `experiments/stitching.py` | `9a6b7955866dac8edb791bbf568f9638` | `9a6b7955866dac8edb791bbf568f9638` |
| `src/acquisition_audit/cohorts/__init__.py` | `cohorts/__init__.py` | `f3ae70409762eb3cd8979b3f4042446d` | `f3ae70409762eb3cd8979b3f4042446d` |
| `src/acquisition_audit/cohorts/base.py` | `cohorts/base.py` | `25c6d95332b5b99ffa710d8f73898c9e` | `25c6d95332b5b99ffa710d8f73898c9e` |
| `src/acquisition_audit/cohorts/african.py` | `cohorts/african.py` | `d9d8fe1bc1b3d3ec29434e5b9d9e0caa` | `d9d8fe1bc1b3d3ec29434e5b9d9e0caa` |
| `src/acquisition_audit/cohorts/ucl.py` | `cohorts/ucl.py` | `5918aacc0f082e848bd3ff8e4af47e98` | `5918aacc0f082e848bd3ff8e4af47e98` |
| `src/acquisition_audit/cohorts/fetal_planes.py` | `cohorts/fetal_planes.py` | `c2702d038a13eb27d26ab3cc54ccf869` | `c2702d038a13eb27d26ab3cc54ccf869` |
| `src/acquisition_audit/encoders/__init__.py` | `encoders/__init__.py` | `2adf0ca926f374d7ad38624916eabd1a` | `2adf0ca926f374d7ad38624916eabd1a` |
| `src/acquisition_audit/encoders/registry.py` | `encoders/registry.py` | `53b90170eae7035debea5289263d0d43` | `53b90170eae7035debea5289263d0d43` |
| `src/acquisition_audit/encoders/loading.py` | `encoders/loading.py` | `308f5589c0ca3530c090736f5f2a71ef` | `308f5589c0ca3530c090736f5f2a71ef` |
| `src/acquisition_audit/encoders/dift.py` | `encoders/dift.py` | `80e5cdfd417ea1241a9144dc02e3e35d` | `80e5cdfd417ea1241a9144dc02e3e35d` |

The first five rows are the three analyses. The remaining 16 are dependencies, pulled in because
the three import them and because repointing them at the new base is the one thing this directory
must not do. They arrive in three chains. `run_robustness_row.py` and `run_brain_subplane.py` need
`probing`, `spaces` and `fp_labels`; `spaces` needs `cohorts`, and `cohorts/__init__.py` imports all
five cohort modules including `african` and `ucl`, which neither analysis uses but which cannot be
left out without editing that file. Both also need `experiments/stitching.py` for the
neighbourhood and the ridge map, and `stitching` needs `encoders/registry`, which arrives through
`encoders/__init__.py` and so brings `loading` and `dift` with it. `paths` and `environment` are
needed by all three.

Three hashes changed when the runners' imports were repointed:
`run_lineage.py` is now `4c26d5c8041bbe852dbd475000ade878`, `run_robustness_row.py`
`3ea4309d87bbe507686ffcfd4b5975c3` and `run_brain_subplane.py`
`16a8e42cccc04ba1fe85dbfb1710828e`. Line counts are unchanged at 92, 397 and 349.

## Every import line changed

Fourteen lines in three files, all of them in the runners, because the copied package modules
import each other relatively and a relative import survives the move unaltered.

`scripts/run_lineage.py`, 2 lines:

| old | new |
|---|---|
| `from acquisition_audit import environment` | `from representation_analysis.legacy import environment` |
| `from acquisition_audit.experiments import lineage` | `from representation_analysis.legacy.experiments import lineage` |

`scripts/run_robustness_row.py`, 6 lines:

| old | new |
|---|---|
| `from acquisition_audit import environment, paths` | `from representation_analysis.legacy import environment, paths` |
| `from acquisition_audit.encoders import registry` | `from representation_analysis.legacy.encoders import registry` |
| `from acquisition_audit.experiments import stitching` | `from representation_analysis.legacy.experiments import stitching` |
| `from acquisition_audit.fp_labels import add_labels_argument, load_fp_labels` | `from representation_analysis.legacy.fp_labels import add_labels_argument, load_fp_labels` |
| `from acquisition_audit.probing import GroupedProbe, NestedProbe, balanced_accuracy` | `from representation_analysis.legacy.probing import GroupedProbe, NestedProbe, balanced_accuracy` |
| `from acquisition_audit.spaces import restricted` | `from representation_analysis.legacy.spaces import restricted` |

`scripts/run_brain_subplane.py`, 6 lines:

| old | new |
|---|---|
| `from acquisition_audit import environment, paths` | `from representation_analysis.legacy import environment, paths` |
| `from acquisition_audit.cohorts import SUBPLANES, BrainSubplanes` | `from representation_analysis.legacy.cohorts import SUBPLANES, BrainSubplanes` |
| `from acquisition_audit.encoders import registry` | `from representation_analysis.legacy.encoders import registry` |
| `from acquisition_audit.experiments import stitching` | `from representation_analysis.legacy.experiments import stitching` |
| `from acquisition_audit.fp_labels import add_labels_argument` | `from representation_analysis.legacy.fp_labels import add_labels_argument` |
| `from acquisition_audit.probing import GroupedProbe, balanced_accuracy` | `from representation_analysis.legacy.probing import GroupedProbe, balanced_accuracy` |

Five docstrings still name `acquisition_audit`, in `probing.py`, `spaces.py`, `paths.py`,
`cohorts/base.py` and `run_brain_subplane.py`, where they are Sphinx cross references to modules
that now live here. They were left exactly as released. Correcting them would be an improvement to
a docstring, which is the kind of change this directory exists to prevent, and it would break the
hash comparison that makes the unchanged claim checkable. They are prose, not imports, and nothing
resolves them at run time.

## Two release files deliberately not copied

`src/acquisition_audit/__init__.py` is not here, and `legacy/` is therefore a namespace package
with no `__init__.py` of its own. The released file eagerly imports `cohorts` and `encoders`, so
copying it would make `legacy.experiments.lineage`, which needs numpy and PyYAML and reads only
JSON, load pandas and the whole model zoo first. The new base's own `__init__` was rewritten to be
lazy for exactly that reason. Nothing the three analyses use comes from it: they take `environment`
and `paths` as modules and name nothing it exports, and `environment.describe()` records package
versions through `importlib.metadata` without importing anything, so the provenance block each
analysis writes is identical either way.

`src/acquisition_audit/encoders/ultrasam.py` is not here because nothing in the chain imports it.
`encoders/loading.py` loads UltraSAM through `transformers.SamModel` directly; the module is used
by `scripts/convert_ultrasam.py`, which is not one of these three.

## Running them

Output goes under `results_refactor/legacy/`, as `INTERFACES.md` requires of every worker.

    jobs_refactor/rf_run.sh legacy python src/representation_analysis/legacy/scripts/run_lineage.py \
        --results <the release results tree> --lineage configs/lineage.yaml \
        --out results_refactor/legacy/lineage.json

    jobs_refactor/rf_run.sh legacy python src/representation_analysis/legacy/scripts/run_robustness_row.py \
        --status rev8_cone_status_FETAL_PLANES.json --mask-frames cone_frames_all.json \
        --out results_refactor/legacy/robustness_row.json

    jobs_refactor/rf_run.sh legacy python src/representation_analysis/legacy/scripts/run_brain_subplane.py \
        --out results_refactor/legacy/brain_subplane.json

Only the first of those runs in `midl_refactor` as it is built today. `envs/refactor.yml` has no
pandas, because the base it was built for does not use it, and the four cohort modules copied here
import pandas at module scope exactly as the release did. So `legacy.cohorts`, `legacy.spaces` and
the two runners that need them raise `ModuleNotFoundError` on import, which is recorded in
`checks/reports/legacy_imports.json`. The other 12 copied modules import cleanly, and all 21 import
cleanly once a pandas module is present, so the gap is a missing pin and not a defect in the copy.
The release pins `pandas==1.5.1` in `pyproject.toml` and in `envs/analysis.yml`. Adding it to
`envs/refactor.yml` and to `midl_refactor` is a change to a shared environment and to a file this
worker does not own, so it is left for the lead rather than done here.
