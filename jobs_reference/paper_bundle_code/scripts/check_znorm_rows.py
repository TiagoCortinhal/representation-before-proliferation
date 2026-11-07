import sys
from pathlib import Path

import numpy as np

original, normalised = Path(sys.argv[1]), Path(sys.argv[2])
rows = {}
for label, root in (("original", original), ("znorm", normalised)):
    with np.load(root / "frames.npz", allow_pickle=True) as stored:
        keys = sorted(stored.files)
        paths = np.array([str(p) for p in stored["path"]])
    rows[label] = paths
    print("%-10s %6d rows, frames.npz keys %s" % (label, len(paths), keys))
    print("%-10s first %s" % ("", Path(paths[0]).name))

a, b = rows["original"], rows["znorm"]
print("\nsame length: %s" % (len(a) == len(b)))
if len(a) == len(b):
    print("ELEMENTWISE IDENTICAL ORDER: %s" % bool(np.array_equal(a, b)))
    stems_a = np.array([Path(p).stem for p in a])
    stems_b = np.array([Path(p).stem for p in b])
    print("identical by STEM: %s" % bool(np.array_equal(stems_a, stems_b)))
    if not np.array_equal(stems_a, stems_b):
        shared = np.intersect1d(stems_a, stems_b)
        print("shared stems: %d" % len(shared))
else:
    stems_a = {Path(p).stem for p in a}
    stems_b = {Path(p).stem for p in b}
    print("shared stems: %d; only-original %d; only-znorm %d"
          % (len(stems_a & stems_b), len(stems_a - stems_b), len(stems_b - stems_a)))

for label, root in (("original", original), ("znorm", normalised)):
    block = np.load(root / "E_DINOv2.npy", mmap_mode="r")
    print("%-10s E_DINOv2 shape %s dtype %s" % (label, block.shape, block.dtype))
