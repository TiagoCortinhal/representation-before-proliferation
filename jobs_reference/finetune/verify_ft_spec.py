#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal
"""Read-only verification of the fine-tuning sweep spec against the HPC bundle."""
from pathlib import Path
import numpy as np

H = Path("/mnt/beegfs/home/tiago.fernandes")
B = H / "paper_bundle_20261104"
FL = B / "frame_lists"
LB = B / "embeddings" / "pooled" / "labels"

from representation_analysis.encoders.registry import ENCODERS, get

print("== registry ==")
names = [e.name for e in ENCODERS] if not isinstance(ENCODERS, dict) else list(ENCODERS)
print("count:", len(names))
for n in sorted(names):
    e = get(n)
    print("  %-14s dim=%-5s fine_tuned=%s family=%s opts=%s"
          % (n, e.dim, e.fine_tuned, e.family.value, {k: v for k, v in e.options.items()
                                                      if k in ("batch", "finetune_batch", "neck")}))

print("\n== frame lists ==")
for c in ("FETAL_PLANES", "HC18", "UCL", "AFRICAN"):
    p = FL / f"{c}.npz"
    d = np.load(p, allow_pickle=True)
    print(f"  {c}: keys={list(d.keys())}")
    for k in d.keys():
        try:
            print(f"      {k}: shape={d[k].shape} dtype={d[k].dtype}")
        except Exception as ex:
            print(f"      {k}: {ex}")
    if "path" in d:
        paths = [str(x) for x in d["path"]]
        missing = [q for q in paths[:400] if not Path(q).exists()]
        print(f"      first-400 missing: {len(missing)}")
        if missing:
            print("      example missing:", missing[0])
        else:
            print("      example path:", paths[0])
        allmiss = sum(0 if Path(q).exists() else 1 for q in paths)
        print(f"      FULL missing: {allmiss}/{len(paths)}")

print("\n== fp_labels ==")
d = np.load(LB / "fp_labels.npz", allow_pickle=True)
print("  keys:", list(d.keys()))
for k in d.keys():
    print(f"   {k}: shape={d[k].shape} dtype={d[k].dtype}")
if "mach_names" in d:
    print("  mach_names:", [str(m) for m in d["mach_names"]])
if "machine" in d:
    mn = [str(m) for m in d["mach_names"]]
    fp = np.load(FL / "FETAL_PLANES.npz", allow_pickle=True)
    rows = fp["row"]
    raw = d["machine"][rows]
    ms = np.array([mn[i] for i in raw])
    u, c = np.unique(ms, return_counts=True)
    print("  machine counts on the 12,058 rows:", dict(zip(u.tolist(), c.tolist())))
    print("  plane classes:", np.unique(fp["plane"].astype(int)).tolist())
    print("  n patients:", len(np.unique(fp["patient"])))

print("\n== frozen cache shapes ==")
fz = H / "PyCharmProjects/data_paper_ISBI/fp_emb_notext"
for f in sorted(fz.glob("E_*.npy")):
    a = np.load(f, mmap_mode="r")
    print(f"  {f.name}: {a.shape} {a.dtype}")

print("\n== other cohort caches ==")
for p in (H / "PyCharmProjects/data_paper_ISBI/hc18_emb",
          H / "PyCharmProjects/data_repr_before_prolif/afr_emb_notext",
          H / "PyCharmProjects/data_paper_ISBI/ucl_emb_notext_v2",
          H / "PyCharmProjects/data_repr_before_prolif/ucl_emb_notext_v2"):
    print(f"  {p}: exists={p.exists()}")

print("\n== torch / gpu ==")
import torch, sklearn, sys
print("  python:", sys.version.split()[0])
print("  torch:", torch.__version__, "cuda avail:", torch.cuda.is_available())
print("  sklearn:", sklearn.__version__)
