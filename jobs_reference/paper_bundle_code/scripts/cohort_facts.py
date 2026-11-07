#!/usr/bin/env python3
"""Plane composition of the FETAL PLANES analysis set, for the row-E control question.

Answers one thing: if FETAL PLANES is restricted to its brain-plane frames, how many frames and how
many patients remain. That subset would be the clean control for row E -- same category as HC18,
different site -- and the decision on whether it goes in depends on whether its n is large enough
not to be noise. Nothing is run on it here.

Also reports every plane's count, because the brain share is only interpretable against the others,
and the per-plane patient counts, since a subset with many frames from few patients is not the same
control as one with frames spread across patients.
"""
import collections
import json
import pathlib

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

S = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')

config = Config()
config.apply_threads()
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)

raw = np.load(D / 'fp_emb' / 'fp_labels.npz', allow_pickle=True)
print("label keys:", list(raw.keys()), flush=True)
plane = raw["plane"][keep]
patient = raw["patient"][keep]
names = raw["plane_names"] if "plane_names" in raw else None

print("COHORT: %d frames, %d patients (analysis set)"
      % (len(plane), len(set(patient.tolist()))), flush=True)

record = {"design": __doc__, "n_frames": int(len(plane)),
          "n_patients": int(len(set(patient.tolist()))), "planes": {}}
counts = collections.Counter(plane.tolist())
print("\n%-22s %8s %10s %10s" % ("plane", "frames", "patients", "share"))
for code, n in sorted(counts.items(), key=lambda item: -item[1]):
    label = str(names[code]) if names is not None and code < len(names) else str(code)
    subject = patient[plane == code]
    n_pat = len(set(subject.tolist()))
    print("%-22s %8d %10d %9.1f%%" % (label, n, n_pat, 100.0 * n / len(plane)))
    record["planes"][label] = {"frames": int(n), "patients": int(n_pat),
                              "share": float(n / len(plane)),
                              "d_over_n_at_150": float(150.0 / n),
                              "k_at_0p406pct": int(round(0.00406 * n)),
                              "chance_at_that_k": float(round(0.00406 * n) / (n - 1))}

brain = [label for label in record["planes"] if "brain" in label.lower()]
record["brain_label_matches"] = brain
if len(brain) == 1:
    block = record["planes"][brain[0]]
    print("\nROW-E CONTROL CANDIDATE: %s" % brain[0])
    print("  frames %d, patients %d, d/n at 150 = %.4f, k at 0.406%% = %d, chance %.5f"
          % (block["frames"], block["patients"], block["d_over_n_at_150"],
             block["k_at_0p406pct"], block["chance_at_that_k"]))
else:
    print("\nROW-E CONTROL CANDIDATE: AMBIGUOUS, brain-like labels = %s" % brain)

record["provenance"] = config.provenance()
(S / 'cohort_facts.json').write_text(json.dumps(record, indent=1, default=str))
print("\nwrote cohort_facts.json")
print("COHORT_FACTS_DONE")
