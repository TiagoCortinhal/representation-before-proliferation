# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The fixed-width space every cross-model comparison is made in.

Embedding widths here run from 256 to 2048. A wider embedding inflates every similarity score, so
no comparison between two models is meaningful on raw vectors. Each space is therefore reduced to
the same number of unit-variance components before anything is compared.

**Two prescalings, and they are not interchangeable.** ``standardise`` divides each dimension by
its standard deviation before the decomposition and reproduces the release's pre-PCA
``StandardScaler``; ``centre`` only removes the mean. Every published number states which it used,
because a dimension with small variance and a strong class signal survives one and is suppressed
by the other.

**The decomposition is on the rows the analysis will use.** Restricting after the fit would
describe a cohort nobody measured: the components would be the whole cohort's and the scores a
subset's. ``rows`` is applied first.

**Whitened and unwhitened are both returned from one decomposition.** They differ only in whether
the singular values are kept, and computing them separately means two SVDs of the same matrix
whose low-order digits need not agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config

PRESCALINGS = ("centre", "standardise")
PCA_SOLVER = "LAPACK dgesdd exact SVD"
WHITENED_IS_CANCELLED: bool = True
"""The canonical configuration freezes scaling to 'unwhitened'. Whitened is cancelled (5 Nov 2026)."""


@dataclass(frozen=True)
class Space:
    """One encoder's reduced representation, in both scalings, with what produced it.

    Under the 5 Nov 2026 freeze, the canonical representation is UNWHITENED.
    """

    name: str
    unwhitened: np.ndarray
    whitened: np.ndarray
    variance_share: np.ndarray
    k: int
    native_dim: int
    n_rows: int
    prescale: str
    basis: np.ndarray | None = None
    solver: str = PCA_SOLVER

    def matrix(self, whitened: bool = False) -> np.ndarray:
        """Return the representation matrix. Defaults to unwhitened per the 5 Nov freeze."""
        return self.whitened if whitened else self.unwhitened

    def describe(self) -> dict:
        return {"space": self.name, "k": self.k, "native_dim": self.native_dim,
                "n_rows": self.n_rows, "prescale": self.prescale,
                "solver": self.solver,
                "variance_share_total": float(self.variance_share.sum())}


def save_saved_space(path: Path | str, spaces: dict[str, Space], *,
                     frame_rows: np.ndarray, digest: str, prescale: str) -> None:
    """Save all encoder spaces for a frame set with digest and space_fit_rows."""
    import hashlib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame_rows": np.asarray(frame_rows, dtype=np.int64),
        "digest": np.asarray([str(digest)]),
        "prescale": np.asarray([str(prescale)]),
        "solver": np.asarray([PCA_SOLVER]),
    }
    for name, sp in spaces.items():
        payload[f"E_{name}"] = sp.unwhitened.astype(np.float32)
        payload[f"var_{name}"] = sp.variance_share.astype(np.float64)
        if sp.basis is not None:
            payload[f"basis_{name}"] = sp.basis.astype(np.float64)
        else:
            # Orthonormal basis: left singular vectors
            U, _, _ = np.linalg.svd(sp.unwhitened.astype(np.float64), full_matrices=False)
            payload[f"basis_{name}"] = U.astype(np.float64)
    np.savez_compressed(path, **payload)


def load_saved_space(path: Path | str) -> dict:
    """Load a saved space archive and return a dict with spaces, bases and metadata."""
    data = np.load(path, allow_pickle=True)
    frame_rows = data["frame_rows"]
    digest = str(data["digest"].item() if hasattr(data["digest"], "item") else data["digest"][0])
    prescale = str(data["prescale"].item() if hasattr(data["prescale"], "item") else data["prescale"][0])
    solver = str(data["solver"].item() if "solver" in data and hasattr(data["solver"], "item") else PCA_SOLVER)
    
    encoders = [k[2:] for k in data.files if k.startswith("E_")]
    spaces = {}
    bases = {}
    for enc in encoders:
        unwhitened = data[f"E_{enc}"]
        var_share = data[f"var_{enc}"] if f"var_{enc}" in data else np.array([])
        basis = data[f"basis_{enc}"] if f"basis_{enc}" in data else None
        if basis is None:
            basis, _, _ = np.linalg.svd(unwhitened.astype(np.float64), full_matrices=False)
        bases[enc] = basis
        spaces[enc] = Space(
            name=enc,
            unwhitened=unwhitened,
            whitened=unwhitened,
            variance_share=var_share,
            k=int(unwhitened.shape[1]),
            native_dim=int(unwhitened.shape[1]),
            n_rows=int(unwhitened.shape[0]),
            prescale=prescale,
            basis=basis,
            solver=solver,
        )
    return {
        "frame_rows": frame_rows,
        "digest": digest,
        "prescale": prescale,
        "solver": solver,
        "encoders": encoders,
        "spaces": spaces,
        "bases": bases,
    }


class ReleaseSpace:
    """Builds the fixed-width space, and projects new rows into one already built."""

    def __init__(self, config: Config | None = None, width: int | None = None,
                 prescale: str = "standardise"):
        if prescale not in PRESCALINGS:
            raise ValueError("prescale must be one of %s, not %r" % (list(PRESCALINGS), prescale))
        self.config = config or Config()
        self.width = self.config.probes.width if width is None else width
        self.prescale = prescale

    def _scaled(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.float64)
        block = block - block.mean(0, keepdims=True)
        if self.prescale == "standardise":
            block = block / np.clip(block.std(0, keepdims=True, ddof=0), 1e-12, None)
        return block

    def build(self, name: str, block: np.ndarray, rows: np.ndarray | None = None) -> Space:
        """Reduce one encoder's vectors to ``width`` components.

        The rank cut uses ``s > s[0] * 1e-8`` rather than ``width`` alone: a space whose native
        dimension or whose cohort is smaller than the requested width has fewer real components,
        and padding with numerical noise would give those components equal weight to real ones.
        """
        block = np.asarray(block)
        if rows is not None:
            block = block[rows]
        scaled = self._scaled(block)
        left, values, _ = np.linalg.svd(scaled, full_matrices=False)
        k = min(self.width, int((values > values[0] * 1e-8).sum()))
        return Space(
            name=name,
            unwhitened=np.ascontiguousarray(left[:, :k] * values[:k]),
            whitened=np.ascontiguousarray(left[:, :k] * np.sqrt(len(scaled))),
            variance_share=(values ** 2 / (values ** 2).sum())[:k],
            k=k, native_dim=int(block.shape[1]), n_rows=int(len(scaled)),
            prescale=self.prescale,
            basis=np.ascontiguousarray(left[:, :k]),
            solver=PCA_SOLVER)

    def load(self, cache: Path, name: str, keep: np.ndarray | None = None,
             rows: np.ndarray | None = None) -> Space:
        """Build the space straight from a cached ``E_<name>.npy``."""
        block = np.load(Path(cache) / ("E_%s.npy" % name))
        if keep is not None and len(block) == len(keep):
            block = block[keep]
        return self.build(name, block, rows)

    def fitted_projection(self, block: np.ndarray, rows: np.ndarray | None = None):
        """A projection fitted on ``rows`` that new vectors can be pushed through.

        The swap and dose analyses need this: a composite frame is not in the cohort the space
        was fitted on, and refitting per composite would compare each one against a different
        basis. ``sklearn`` rather than the SVD above because the release fits this arm with
        ``StandardScaler`` then ``PCA(whiten=True, svd_solver="full")`` and the two differ in
        sign conventions and in how they treat the degenerate directions.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        reference = np.asarray(block, dtype=np.float64)
        if rows is not None:
            reference = reference[rows]
        scaler = StandardScaler().fit(reference)
        pca = PCA(n_components=min(self.width, reference.shape[1]), whiten=True,
                  svd_solver="full", random_state=0).fit(scaler.transform(reference))

        def project(new: np.ndarray) -> np.ndarray:
            return pca.transform(scaler.transform(np.asarray(new, dtype=np.float64)))

        return project
