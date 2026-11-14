#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""One space implementation for the release run: built once per frame set, saved, then read.

Every producer reads a saved space instead of building its own. That is the whole point: E1 used
its own StandardScaler-plus-PCA chain while every other item used `ReleaseSpace`, and the two
differ by up to 3.4e-03 in the mid-spectrum, which moved a majority crossing by one index.

What is saved, per frame set and per variant:

    E_<Enc>   the unwhitened scores, n x k float64
    B_<Enc>   the orthonormal basis of the same subspace, n x k float64 -- what E1 consumes
    variance_share_<Enc>   the component variance shares, k float64

plus `encoder_order`, `rows` (the frame set's row indices in its cohort), `rows_sha256`,
`variant`, `components`, `solver`, and a per-encoder `k` and native width. A loader refuses a
space whose row digest does not match what the caller expects, so no producer can silently read
the wrong fit.

**The solver is exact.** `numpy.linalg.svd(..., full_matrices=False)` on the scaled block, LAPACK
`gesdd`, no randomised solver and no random state. `sklearn.decomposition.PCA` with its default
`svd_solver="auto"` chooses the RANDOMIZED solver at these shapes, which is what made E1's route
approximate.

Two variants, both 150 components and unwhitened:

    covariance   centre only, no per-feature scaling
    standardise  centre, then divide by the per-feature standard deviation
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
STORE = S / "spaces"
VARIANTS = {"covariance": "centre", "standardise": "standardise"}
SOLVER = ("numpy.linalg.svd(full_matrices=False), exact LAPACK gesdd; no randomised solver and "
          "no random state")


def rows_digest(rows) -> str:
    return hashlib.sha256(",".join(str(int(index)) for index in rows).encode()).hexdigest()


def path_for(label: str, variant: str) -> Path:
    if variant not in VARIANTS:
        raise SystemExit("REFUSING: unknown variant %r, not one of %s"
                         % (variant, sorted(VARIANTS)))
    return STORE / ("%s__%s.npz" % (label, variant))


def build(label: str, variant: str, rows, cache: Path, panel, components: int = 150,
          config=None) -> dict:
    """Build one frame set's space in one variant and save it. Returns the metadata."""
    from representation_analysis.config import Config
    from representation_analysis.space import ReleaseSpace

    config = config or Config()
    builder = ReleaseSpace(config, width=components, prescale=VARIANTS[variant])
    rows = np.asarray(rows, dtype=int)
    payload = {"encoder_order": np.array(list(panel)), "rows": rows}
    meta = {"label": label, "variant": variant, "prescale": VARIANTS[variant],
            "components": int(components), "n_rows": int(len(rows)),
            "rows_sha256": rows_digest(rows), "solver_method": SOLVER,
            "per_encoder": {}}
    for name in panel:
        block = np.load(Path(cache) / ("E_%s.npy" % name))[rows].astype(np.float64)
        space = builder.build(name, block)
        scores = np.ascontiguousarray(space.unwhitened)
        # The basis of the same subspace: the scores are already centred, so an SVD of them gives
        # the orthonormal basis E1 consumes without a second centring step.
        left, _values, _ = np.linalg.svd(scores, full_matrices=False)
        payload["E_%s" % name] = scores
        payload["B_%s" % name] = np.ascontiguousarray(left[:, : space.k])
        payload["variance_share_%s" % name] = np.asarray(space.variance_share, dtype=np.float64)
        meta["per_encoder"][name] = {"k": int(space.k), "native_width": int(space.native_dim),
                                     "top_variance_share": float(space.variance_share[0]),
                                     "n_rows": int(space.n_rows)}
        del block, space, scores, left

    STORE.mkdir(parents=True, exist_ok=True)
    out = path_for(label, variant)
    np.savez_compressed(out, **payload)
    meta["path"] = str(out)
    meta["bytes"] = int(out.stat().st_size)
    meta["file_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    meta["space_fit_rows"] = {"count": int(len(rows)), "indices_sha256": meta["rows_sha256"],
                              "fit_method": "fitted on this frame set's own rows"}
    (STORE / ("%s__%s.json" % (label, variant))).write_text(json.dumps(meta, indent=1))
    return meta


def load(label: str, variant: str, expect_rows_sha256: str | None = None) -> dict:
    """Read a saved space. Refuses when the row digest is not what the caller expects."""
    out = path_for(label, variant)
    if not out.exists():
        raise SystemExit("REFUSING: no saved space at %s; build it first" % out)
    store = np.load(out, allow_pickle=True)
    meta = json.loads((STORE / ("%s__%s.json" % (label, variant))).read_text())
    if expect_rows_sha256 and meta["rows_sha256"] != expect_rows_sha256:
        raise SystemExit("REFUSING: %s was fitted on rows %s, the caller expects %s"
                         % (out.name, meta["rows_sha256"][:16], expect_rows_sha256[:16]))
    names = [str(name) for name in store["encoder_order"]]
    return {"meta": meta, "rows": np.asarray(store["rows"], dtype=int),
            "encoder_order": names,
            "scores": {name: np.asarray(store["E_%s" % name], dtype=np.float64)
                       for name in names},
            "bases": {name: np.asarray(store["B_%s" % name], dtype=np.float64)
                      for name in names},
            "variance_share": {name: np.asarray(store["variance_share_%s" % name],
                                                dtype=np.float64) for name in names}}


def participation_ratio(shares) -> float:
    """(sum lambda)^2 / sum lambda^2 on the component variances: the effective component count."""
    values = np.asarray(shares, dtype=np.float64)
    total = values.sum()
    if total <= 0:
        return 0.0
    return float(total ** 2 / float((values ** 2).sum()))
