"""Can HC18's own ellipse annotations be rasterised into masks, and do they align with the maps?

HC18's ellipses are the SECOND of the project's two sanctioned mask sources, so this asks whether
they are usable as-is rather than going looking for anything else.
"""
import sys
from pathlib import Path

import numpy as np

data = Path(sys.argv[1])
dense = Path(sys.argv[2])

derived = np.load(data / "hc18_derived.npz", allow_pickle=True)
geom = np.load(data / "hc18_geom.npz", allow_pickle=True)
for label, store in (("derived", derived), ("geom", geom)):
    print("%-8s %s" % (label, {k: store[k].shape for k in store.files}))

names = np.array([str(x) for x in derived["filename"]])
ok_d = np.asarray(derived["ok"]).astype(bool)
ok_g = np.asarray(geom["ok"]).astype(bool)
print("\nrows %d; derived ok %d; geom ok %d; both ok %d"
      % (len(names), ok_d.sum(), ok_g.sum(), (ok_d & ok_g).sum()))

both = ok_d & ok_g
for field, store in (("bpd_px", derived), ("ofd_px", derived), ("hc_fit_px", derived),
                     ("cx", geom), ("cy", geom), ("ang", geom), ("ratio", geom)):
    values = np.asarray(store[field], dtype=float)[both]
    print("  %-10s min %10.3f  median %10.3f  max %10.3f  finite %d/%d"
          % (field, np.nanmin(values), np.nanmedian(values), np.nanmax(values),
             int(np.isfinite(values).sum()), values.size))

# The five numbers an ellipse mask needs: centre, two semi-axes, rotation. bpd/ofd are the two
# DIAMETERS, so the semi-axes are half of them; `ang` is the rotation. Checked for consistency
# against `ratio`, which should be the axis ratio -- if it is not, the field means something else
# and must not be used.
bpd = np.asarray(derived["bpd_px"], dtype=float)[both]
ofd = np.asarray(derived["ofd_px"], dtype=float)[both]
ratio = np.asarray(geom["ratio"], dtype=float)[both]
implied = np.minimum(bpd, ofd) / np.maximum(bpd, ofd)
print("\n  min/max axis ratio implied by bpd,ofd: median %.4f" % np.nanmedian(implied))
print("  `ratio` field:                         median %.4f" % np.nanmedian(ratio))
print("  correlation of the two: %.4f"
      % float(np.corrcoef(implied[np.isfinite(implied) & np.isfinite(ratio)],
                          ratio[np.isfinite(implied) & np.isfinite(ratio)])[0, 1]))

rows_path = dense / "rows_HC18_all.npy"
rows = np.load(rows_path, allow_pickle=True)
print("\nrows_HC18_all.npy: shape %s dtype %s" % (rows.shape, rows.dtype))
print("  first 3: %s" % rows[:3])
cell = sorted(dense.glob("*_final.npy"))[0]
block = np.load(cell, mmap_mode="r")
print("  dense cell %s shape %s" % (cell.name, block.shape))
print("  dense frames == label rows: %s" % (block.shape[0] == len(names)))
