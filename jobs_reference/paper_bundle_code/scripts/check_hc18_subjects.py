import sys
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
with np.load(root / "hc18_emb" / "frames.npz", allow_pickle=True) as frames:
    paths = np.array([str(p) for p in frames["path"]])
    patient = np.array([str(p) for p in frames["patient"]])
names = np.array([Path(p).name for p in paths])
print("rows %d; unique patient ids %d; unique filenames %d"
      % (len(names), len(set(patient.tolist())), len(set(names.tolist()))))
counts = Counter(patient.tolist())
repeats = {k: v for k, v in counts.items() if v > 1}
print("patients with more than one frame: %d" % len(repeats))
if repeats:
    for key in sorted(repeats)[:10]:
        print("   %-8s %d frames: %s" % (key, repeats[key],
                                         ", ".join(names[patient == key].tolist())))
# The filename convention is the independent check: HC18 names carry a `_2` for a second plane
# of the same subject, so a patient id derived from the numeric prefix must agree with it.
prefix = np.array([n.split("_")[0] for n in names])
print("\nunique numeric prefixes: %d" % len(set(prefix.tolist())))
pcounts = Counter(prefix.tolist())
prepeats = {k: v for k, v in pcounts.items() if v > 1}
print("prefixes appearing more than once: %d" % len(prepeats))
for key in sorted(prepeats)[:10]:
    print("   %-6s %s" % (key, ", ".join(names[prefix == key].tolist())))
print("\npatient field agrees with the numeric prefix: %s"
      % bool(np.array_equal(patient, prefix)))
