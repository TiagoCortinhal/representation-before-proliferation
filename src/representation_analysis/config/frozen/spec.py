# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Frozen MIDL biometric specification and record verification helpers.

Provides deterministic access to ``midl_frozen_config.json`` parameters
(PCA spaces, canonical axis budgets, neighbourhood scaling, cell-size rules,
lineage pairs, and result JSON verification/sanitization).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


def _find_cfg() -> Path:
    env_p = os.environ.get("MIDL_FROZEN_CONFIG")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    cand1 = Path(__file__).resolve().parent / "midl_frozen_config.json"
    if cand1.exists():
        return cand1
    cand2 = Path(__file__).resolve().parents[1] / "midl_frozen_config.json"
    if cand2.exists():
        return cand2
    return cand1


_CFG_PATH = _find_cfg()
SPEC: dict[str, Any] = json.loads(_CFG_PATH.read_text())

K_MIN: int = int(SPEC["neighbourhood"]["k_min"])
MEASURE_K_MIN: dict[str, int] = {"mutual_knn": 1, "cknna": 2}
CANONICAL_K_FRACTION: float = 0.00406
NEIGHBOUR_ROUND_DP: int = 2
LINEAGE_PAIRS: list[tuple[str, str]] = [
    tuple(p) for p in SPEC["panel"]["lineage_pairs"]
]
FORBIDDEN_KEYS: tuple[str, ...] = (
    "pca50_posthoc",
    "pca_50_inside",
    "frame_level_cv",
    "frame_level_bootstrap",
)


def axis() -> tuple[int, list[int]]:
    """Return ``(primary_k, reported_k_list)`` from the frozen specification."""
    return int(SPEC["axes"]["primary_k"]), [int(k) for k in SPEC["axes"]["reported_k"]]


def measure_neighbourhood(
    n: int,
    measure: str = "mutual_knn",
    fraction: float = CANONICAL_K_FRACTION,
) -> dict[str, Any]:
    """Compute the measure-specific neighbourhood ``k = max(round(0.00406 * n), k_min)``."""
    if measure not in MEASURE_K_MIN:
        raise ValueError(
            f"Unknown neighbour measure {measure!r}; expected one of {sorted(MEASURE_K_MIN)}"
        )
    n_int = int(n)
    if n_int < 2:
        raise ValueError(f"Neighbourhood requires at least 2 units; got {n_int}")
    k_min = MEASURE_K_MIN[measure]
    unbounded = int(round(float(fraction) * n_int))
    k = min(max(unbounded, k_min), n_int - 1)
    if k >= n_int - 1:
        return {
            "estimable": False,
            "category": "not_estimable",
            "k": None,
            "measure": measure,
            "k_min": k_min,
            "n": n_int,
            "fraction_requested": float(fraction),
            "chance": None,
            "reason": (
                f"k would be {k} with n - 1 = {n_int - 1}, so chance is 1 and "
                f"{measure} is not estimable."
            ),
            "rule": f"not estimable when k >= n - 1; k = max(round({fraction:.5f} * n), {k_min})",
        }
    return {
        "estimable": True,
        "category": "minimum_bound" if k > unbounded else "fraction_held",
        "k": int(k),
        "measure": measure,
        "k_min": k_min,
        "n": n_int,
        "fraction_requested": float(fraction),
        "fraction_realised": float(k) / float(n_int),
        "chance": float(k) / float(n_int - 1),
        "minimum_binds": bool(k > unbounded),
        "capped_by_n": bool(k == n_int - 1 and unbounded > n_int - 1),
        "rule": f"k = max(round({fraction:.5f} * n), {k_min})",
    }


def check_neighbourhood_rule(
    n: int,
    measure: str,
    k_used: int,
    *,
    override: str | None = None,
    where: str = "",
) -> dict[str, Any]:
    """Verify ``k_used`` equals the rule ``k`` unless a non-empty ``override`` is given."""
    hood = measure_neighbourhood(int(n), measure)
    k_rule = int(hood["k"]) if hood.get("estimable") else None
    k_used_int = int(k_used)
    if k_used_int != k_rule and not (override and str(override).strip()):
        loc = f" ({where})" if where else ""
        raise ValueError(
            f"Refusing{loc}: k = {k_used_int} used on n = {int(n)} for {measure}, "
            f"but measure_neighbourhood({int(n)}, {measure!r}) gives k = {k_rule} "
            f"({hood.get('category')}) and no override reason was provided."
        )
    return {
        "where": where,
        "n": int(n),
        "measure": measure,
        "k_rule": k_rule,
        "k_rule_category": hood.get("category"),
        "k_used": k_used_int,
        "matches_rule": bool(k_used_int == k_rule),
        "override": str(override) if override else None,
        "source": "representation_analysis.config.frozen.measure_neighbourhood",
    }


class NeighbourhoodRuleGuard:
    """Enforces the canonical neighbourhood rule and records provenance entries."""

    def __init__(self, fraction: float = CANONICAL_K_FRACTION) -> None:
        self.fraction = float(fraction)

    def neighbourhood(self, n: int, measure: str = "mutual_knn") -> dict[str, Any]:
        """Return the rule neighbourhood dictionary for ``n`` and ``measure``."""
        return measure_neighbourhood(n, measure, fraction=self.fraction)

    def check(
        self,
        n: int,
        measure: str,
        k_used: int,
        *,
        override: str | None = None,
        where: str = "",
    ) -> dict[str, Any]:
        """Assert ``k_used`` matches the rule neighbourhood or carries an explicit override."""
        return check_neighbourhood_rule(
            n, measure, k_used, override=override, where=where
        )


def neighbourhood(
    n: int,
    measure: str | None = None,
    fraction: float | None = None,
) -> dict[str, Any]:
    """Compute the frozen neighbourhood size.

    When ``measure`` is given (``'mutual_knn'`` or ``'cknna'``), delegates to
    :func:`measure_neighbourhood` with ``k = max(round(0.00406 * n), k_min)``.
    Otherwise returns the 1% specification block ``k = max(10, round(0.01 * N))``.
    """
    if measure is not None:
        return measure_neighbourhood(
            n,
            measure,
            fraction=CANONICAL_K_FRACTION if fraction is None else float(fraction),
        )
    n_int = int(n)
    frac = float(SPEC["neighbourhood"]["fraction"]) if fraction is None else float(fraction)
    k = max(K_MIN, int(round(frac * n_int)))
    return {
        "k": k,
        "k_over_n": round(k / n_int, 6) if n_int else 0.0,
        "k_over_n_2dp": round(k / n_int, NEIGHBOUR_ROUND_DP) if n_int else 0.0,
        "n": n_int,
        "rule": SPEC["neighbourhood"]["rule"],
        "at_floor": k == K_MIN and round(frac * n_int) <= K_MIN,
    }


def cell(n: int, label: str = "") -> dict[str, Any]:
    """Check whether cell size ``n`` meets the frozen minimum ``n_min = 30``."""
    from representation_analysis.registry.analysis_base import check_cell_size

    res = check_cell_size(int(n), min_n=int(SPEC["small_cell"]["n_min"]))
    if label:
        res["cell"] = label
    return res


def space_fit(
    X: np.ndarray,
    row_ids: np.ndarray | list[Any],
    kind: str = "primary",
    cohort: str = "FETAL_PLANES",
    name: str = "encoder",
):
    """Fit a primary (d=128) or sensitivity (full-rank on pin) ``Space``."""
    from representation_analysis.measures.spaces import ReleaseSpace

    arr = np.asarray(X, dtype=np.float64)
    _ = np.asarray(row_ids)
    n_fit = int(arr.shape[0])
    if kind == "primary":
        d_cap = int(SPEC["space"]["primary"]["d_cap"])
        return ReleaseSpace(width=d_cap, prescale="centre").build(name, arr)
    if kind == "sensitivity":
        allowed_n = int(SPEC["frame_rule"]["fetal_planes_balanced"]["n_total"])
        if cohort != "FETAL_PLANES" or n_fit != allowed_n:
            raise ValueError(
                f"sensitivity space is evaluated on FETAL_PLANES balanced pin "
                f"(n={allowed_n}) only; got cohort={cohort!r} n={n_fit}"
            )
        d_full = min(int(arr.shape[1]), n_fit - 1)
        return ReleaseSpace(width=d_full, prescale="centre").build(name, arr)
    raise ValueError(f"unknown space kind {kind!r}")


def encoder_bootstrap(
    statistic_fn,
    encoder_names: list[str] | tuple[str, ...],
    n_boot: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Resample the encoder panel with replacement using frozen bootstrap spec."""
    from representation_analysis.measures.resampling.bootstrap import (
        encoder_bootstrap as _encoder_bootstrap,
    )

    b_cfg = SPEC["axes"]["bootstrap"]
    return _encoder_bootstrap(
        statistic_fn,
        list(encoder_names),
        n_boot=int(b_cfg["n_resamples"] if n_boot is None else n_boot),
        seed=int(b_cfg["seed"] if seed is None else seed),
    )


def stamp() -> dict[str, Any]:
    """Return the frozen specification provenance stamp."""
    primary_k, reported_k = axis()
    return {
        "spec_id": SPEC["spec_id"],
        "frozen_date": SPEC["frozen_date"],
        "primary_k": primary_k,
        "reported_k": reported_k,
        "neighbourhood_rule": SPEC["neighbourhood"]["rule"],
        "sampling_unit": SPEC["resampling"]["sampling_unit"],
        "n_min_cell": int(SPEC["small_cell"]["n_min"]),
        "n_encoders_panel": int(SPEC["panel"]["n_encoders"]),
        "lineage_pairs": [list(p) for p in LINEAGE_PAIRS],
    }


def realised(
    *,
    cohort: str,
    n_frames: int,
    n_patients: int | None = None,
    space: str = "primary",
    d: int | dict[str, int] | None = None,
    k_axes: int | list[int] | None = None,
    k_knn: int | None = None,
    sampling_unit: str = "patient_id",
    cv_folds: int | None = None,
    n_boot: int | None = None,
    n_perm: int | None = None,
    seed: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the ``realised`` metadata block required on v2 result records."""
    nb = neighbourhood(n_frames)
    primary_k, reported_k = axis()
    out: dict[str, Any] = {
        "spec_id": SPEC["spec_id"],
        "cohort": str(cohort),
        "n_frames": int(n_frames),
        "n_patients": None if n_patients is None else int(n_patients),
        "sampling_unit": str(sampling_unit),
        "space": str(space),
        "d": d,
        "primary_k": primary_k,
        "reported_k": reported_k if k_axes is None else k_axes,
        "neighbourhood": (
            nb
            if k_knn is None
            else {
                **nb,
                "k": int(k_knn),
                "k_over_n": round(int(k_knn) / int(n_frames), 6),
            }
        ),
        "cv_folds": (
            int(SPEC["resampling"]["cv_folds"])
            if cv_folds is None
            else int(cv_folds)
        ),
        "n_boot": (
            int(SPEC["resampling"]["bootstrap_B"])
            if n_boot is None
            else int(n_boot)
        ),
        "n_perm": (
            int(SPEC["resampling"]["permutation_B"])
            if n_perm is None
            else int(n_perm)
        ),
        "seed": int(seed),
    }
    if extra:
        out.update(extra)
    return out


def _find_nonfinite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_nonfinite(v, f"{path}[{i}]"))
    return bad


def _find_forbidden(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            for f in FORBIDDEN_KEYS:
                if f in ks:
                    hits.append(f"{path}.{k}")
            hits.extend(_find_forbidden(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits.extend(_find_forbidden(v, f"{path}[{i}]"))
    return hits


def check_record(rec: dict[str, Any], *, require_realised: bool = True) -> list[str]:
    """Validate a result record against the frozen MIDL specification."""
    errors: list[str] = []
    if not isinstance(rec, dict):
        return ["record is not a dict"]
    if require_realised:
        r = rec.get("realised")
        if not isinstance(r, dict):
            errors.append("missing 'realised' block")
        else:
            if r.get("spec_id") != SPEC["spec_id"]:
                errors.append(
                    f"realised.spec_id={r.get('spec_id')!r} != {SPEC['spec_id']!r}"
                )
            n = r.get("n_frames")
            nb = r.get("neighbourhood") or {}
            if isinstance(n, int) and n > 0 and isinstance(nb, dict) and "k" in nb:
                expected_k = neighbourhood(n)["k"]
                if int(nb["k"]) != expected_k and not nb.get("companion_k10"):
                    errors.append(
                        f"realised.neighbourhood.k={nb['k']} != "
                        f"frozen k(N={n})={expected_k}"
                    )
            su = r.get("sampling_unit")
            cohort = r.get("cohort", "")
            if cohort in ("FETAL_PLANES", "AFRICAN", "AFRICAN_PLANES") and su not in (
                "patient_id",
                "encoder",
                "none_deterministic",
            ):
                errors.append(
                    f"cohort {cohort}: sampling_unit={su!r} (must be 'patient_id')"
                )
    errors.extend(f"non-finite: {p}" for p in _find_nonfinite(rec))
    errors.extend(f"forbidden key: {p}" for p in _find_forbidden(rec))
    return errors


def write_json(
    path: str | Path,
    payload: dict[str, Any],
    *,
    require_realised: bool = True,
) -> Path:
    """Sanitize, validate, and write a JSON record to ``path``."""
    from representation_analysis.registry.analysis_base import sanitize_for_json

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if "frozen_stamp" not in payload:
        payload = {**payload, "frozen_stamp": stamp()}
    clean = sanitize_for_json(payload)
    errs = check_record(clean, require_realised=require_realised)
    if errs:
        raise ValueError(f"frozen check failed for {p.name}: {errs}")
    txt = json.dumps(clean, indent=2, allow_nan=False)
    p.write_text(txt)
    json.loads(p.read_text())
    return p


def write_check(path: str | Path, *, require_realised: bool = True) -> dict[str, Any]:
    """Read back a written JSON record and verify it passes ``check_record``."""
    p = Path(path)
    raw = p.read_text()
    for token in ("NaN", "Infinity", "-Infinity"):
        if f": {token}" in raw or f"[{token}" in raw or f",{token}" in raw:
            raise ValueError(f"{p}: raw text contains {token}")
    rec = json.loads(raw)
    errs = check_record(rec, require_realised=require_realised)
    if errs:
        raise ValueError(f"{p}: check_record failed: {errs}")
    return rec


def sanction(path: str | Path, note: str) -> Path:
    """Record a sanction note on an existing JSON file."""
    from representation_analysis.registry.analysis_base import sanitize_for_json

    p = Path(path)
    rec = json.loads(p.read_text()) if p.exists() else {}
    rec["sanctioned"] = False
    rec["sanction_reason"] = str(note)
    p.write_text(json.dumps(sanitize_for_json(rec), indent=2, allow_nan=False))
    return p


def cohort_of(label: str) -> str:
    """Map a frame-set label to its canonical cohort name."""
    u = str(label).upper()
    if u.startswith("FP") or "FETAL" in u:
        return "FETAL_PLANES"
    if u.startswith("UCL"):
        return "UCL"
    if u.startswith("HC18"):
        return "HC18"
    if u.startswith("AFR"):
        return "AFRICAN"
    return label
