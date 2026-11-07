#!/usr/bin/env python3
"""One headline measure, two intervals, side by side: what each is an interval OVER.

The encoder bootstrap is the right unit for a claim about encoders agreeing with each other, and it
is the only unit the small cohorts support. But if it is the ONLY interval in the paper, there is no
frame- or patient-level uncertainty statement anywhere, and a reviewer will read encoder-to-encoder
spread as sampling uncertainty however it is labelled. FETAL PLANES has 1,670 patients and can
afford a patient bootstrap on a single headline measure, so the distinction is made VISIBLE on one
quantity rather than asserted in prose.

The two intervals are computed on the SAME estimand -- the mean debiased linear CKA over the 111
cross-architecture pairs -- so the only thing that differs is the resampling unit:

* ENCODER bootstrap: resamples the 16 encoders with replacement off the observed 16x16 matrix.
  Pairs whose two draws are the same encoder are dropped as diagonal (similarity 1.0, which no
  measurement produced), so the effective denominator moves per replicate and its range is
  reported. Describes encoder-to-encoder heterogeneity. 16 units, so percentile intervals
  under-cover; this is stated, not hidden.
* PATIENT bootstrap: resamples the 1,670 patients with replacement and RECOMPUTES the matrix on the
  resampled frames. Describes frame/patient sampling uncertainty. Duplicate patients produce
  duplicate rows, which is inherent to the bootstrap rather than a defect, and is stated.

**Both widths are reported** because "CKA at the resolved width" admits two readings: the canonical
analysis space of 150 components that every other reported CKA uses, and the run-time resolved
majority crossing. Computing both costs little and settles the ambiguity with numbers instead of a
guess over which was meant.

CKA is the library's `Similarity.debiased_cka`, not a local reimplementation. Writing a second
implementation of a measure the project already had is what produced the withdrawn CKNNA numbers.
"""

import argparse
import gc
import itertools
import json
import pathlib
import time

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.encoders import registry
from representation_analysis.similarity import Similarity
from representation_analysis.space import ReleaseSpace
from frame_maps import derive_shared_rank

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150
NEIGHBOUR_FRACTION = 0.00406

ap = argparse.ArgumentParser()
ap.add_argument("--patient-replicates", type=int, default=200)
ap.add_argument("--encoder-replicates", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(S / 'cka_two_intervals.json'))
args = ap.parse_args()

config = Config()
config.apply_threads()
similarity = Similarity(config)
builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)
patient = np.load(D / 'fp_emb' / 'fp_labels.npz', allow_pickle=True)["patient"][keep]
n_rows = int(keep.sum())

views = {}
for name in PANEL:
    block = np.load(D / 'fp_emb_notext' / ("E_%s.npy" % name))[keep]
    views[name] = builder.build(name, block.astype(np.float64)).unwhitened
    del block
    gc.collect()

resolved = derive_shared_rank(views, list(PANEL))
k = max(1, int(round(NEIGHBOUR_FRACTION * n_rows)))
print("CONFIGURATION", flush=True)
print("  cohort            FETAL PLANES analysis set, %d frames, %d patients"
      % (n_rows, len(set(patient.tolist()))))
print("  d/n at %d comps   %.6f" % (VIEW_WIDTH, VIEW_WIDTH / float(n_rows)))
print("  pooling           native (each model's own)")
print("  space             standardise -> %d components -> unwhitened" % VIEW_WIDTH)
print("  resolved width    %d (majority crossing, derived at run time)" % resolved)
print("  k / chance        %d / %.5f  (reported for comparability; CKA does not use k)"
      % (k, k / float(n_rows - 1)))
print("  measure           Similarity.debiased_cka (library implementation)")
print("  cache             %s" % (D / 'fp_emb_notext'), flush=True)

architecture = {n: str(getattr(registry.get(n), "architecture", n)) for n in PANEL}
cross = [(a, b) for a, b in itertools.combinations(PANEL, 2)
         if architecture.get(a) != architecture.get(b)]
print("\nestimand: mean debiased linear CKA over %d cross-architecture pairs" % len(cross),
      flush=True)

WIDTHS = {"pc150": VIEW_WIDTH, "resolved_%d" % resolved: resolved}


def cka_matrix(selected, width):
    """Full 16x16 debiased CKA on `selected` rows, truncated to `width` components."""
    matrix = np.eye(len(PANEL))
    blocks = [views[name][selected][:, :width] for name in PANEL]
    for i in range(len(PANEL)):
        for j in range(i + 1, len(PANEL)):
            value = similarity.debiased_cka(blocks[i], blocks[j])
            matrix[i, j] = matrix[j, i] = value
    del blocks
    gc.collect()
    return matrix


position = {name: index for index, name in enumerate(PANEL)}
cross_index = [(position[a], position[b]) for a, b in cross]


def cross_mean(matrix):
    return float(np.nanmean([matrix[i, j] for i, j in cross_index]))


def percentile_ci(values):
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if finite.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


record = {"design": __doc__, "n_frames": n_rows,
          "n_patients": int(len(set(patient.tolist()))),
          "d_over_n": {label: VIEW_WIDTH / float(n_rows) for label in WIDTHS},
          "resolved_width": int(resolved), "k": int(k),
          "chance": float(k / float(n_rows - 1)),
          "pooling": "native", "space": "standardise -> %d -> unwhitened" % VIEW_WIDTH,
          "measure": "Similarity.debiased_cka", "n_cross_pairs": len(cross), "widths": {}}

rng = np.random.default_rng(args.seed)
subjects = np.array(sorted(set(patient.tolist())))
index_of = {s: np.flatnonzero(patient == s) for s in subjects}
all_rows = np.arange(n_rows)

for label, width in WIDTHS.items():
    print("\n================ width %s (%d components)" % (label, width), flush=True)
    started = time.time()
    observed = cka_matrix(all_rows, width)
    point = cross_mean(observed)
    print("  observed mean cross-architecture CKA = %.6f  (matrix in %.1f s)"
          % (point, time.time() - started), flush=True)

    # ---- ENCODER bootstrap, off the observed matrix: free ----
    encoder_draws, retained = [], []
    total_pairs = len(PANEL) * (len(PANEL) - 1) // 2
    boot_rng = np.random.default_rng(args.seed + 1)
    for _ in range(args.encoder_replicates):
        picked = boot_rng.integers(0, len(PANEL), len(PANEL))
        values, kept = [], 0
        for a in range(len(picked)):
            for b in range(a + 1, len(picked)):
                i, j = int(picked[a]), int(picked[b])
                if i == j:
                    continue                  # same encoder twice: diagonal, not a measurement
                kept += 1
                if architecture.get(PANEL[i]) != architecture.get(PANEL[j]):
                    values.append(float(observed[i, j]))
        retained.append(kept)
        encoder_draws.append(float(np.nanmean(values)) if values else float("nan"))
    retained = np.asarray(retained, dtype=float)
    encoder_ci = percentile_ci(encoder_draws)
    print("  ENCODER bootstrap  %d replicates  95%% CI [%.6f, %.6f]"
          % (args.encoder_replicates, encoder_ci[0], encoder_ci[1]))
    print("    retained pairs per replicate %d to %d (mean %.1f) of %d; interval is over "
          "ENCODER-to-encoder heterogeneity, not frame sampling"
          % (retained.min(), retained.max(), retained.mean(), total_pairs), flush=True)

    # ---- PATIENT bootstrap, recomputing the matrix: the expensive one ----
    patient_draws = []
    t0 = time.time()
    for replicate in range(args.patient_replicates):
        picked = rng.choice(subjects, len(subjects), replace=True)
        selected = np.concatenate([index_of[s] for s in picked])
        patient_draws.append(cross_mean(cka_matrix(selected, width)))
        done = replicate + 1
        spent = time.time() - t0
        if done <= 3 or done % 20 == 0:
            print("    %d/%d patient replicates  %.1f s each  projected %.1f min"
                  % (done, args.patient_replicates, spent / done,
                     (spent / done) * args.patient_replicates / 60.0), flush=True)
        gc.collect()
    patient_ci = percentile_ci(patient_draws)
    print("  PATIENT bootstrap  %d replicates  95%% CI [%.6f, %.6f]"
          % (args.patient_replicates, patient_ci[0], patient_ci[1]))
    print("    interval is over FRAME/PATIENT sampling (1,670 patients resampled with "
          "replacement, matrix recomputed each replicate)", flush=True)

    record["widths"][label] = {
        "components": int(width),
        "observed_mean_cross_architecture_cka": point,
        "encoder_bootstrap": {
            "replicates": args.encoder_replicates, "ci95": encoder_ci,
            "unit": "encoder (16 resampled with replacement; same-encoder pairs dropped)",
            "interval_over": "encoder-to-encoder heterogeneity",
            "retained_pairs_min": int(retained.min()),
            "retained_pairs_max": int(retained.max()),
            "retained_pairs_mean": float(retained.mean()),
            "pairs_in_observed_matrix": int(total_pairs),
            "caveat": "16 units: coarse sampling distribution, percentile intervals under-cover"},
        "patient_bootstrap": {
            "replicates": args.patient_replicates, "ci95": patient_ci,
            "unit": "patient (1,670 resampled with replacement, matrix recomputed)",
            "interval_over": "frame/patient sampling uncertainty",
            "caveat": "duplicate patients give duplicate rows; inherent to the bootstrap"},
        "width_ratio": float(np.diff(encoder_ci)[0] / np.diff(patient_ci)[0])
        if np.isfinite(np.diff(patient_ci)[0]) and np.diff(patient_ci)[0] != 0 else None}

print("\n%-14s %10s %26s %26s" % ("width", "observed", "95% CI encoder", "95% CI patient"))
for label, block in record["widths"].items():
    print("%-14s %10.6f %26s %26s"
          % (label, block["observed_mean_cross_architecture_cka"],
             "[%.6f, %.6f]" % tuple(block["encoder_bootstrap"]["ci95"]),
             "[%.6f, %.6f]" % tuple(block["patient_bootstrap"]["ci95"])))
print("\nthe two intervals answer different questions and are not comparable as precision: the "
      "encoder interval is over which encoders were chosen, the patient interval over which "
      "patients were scanned.")

record["provenance"] = config.provenance()
pathlib.Path(args.out).write_text(json.dumps(record, indent=1, default=str))
print("\nwrote %s" % args.out)
print("CKA_TWO_INTERVALS_DONE")
