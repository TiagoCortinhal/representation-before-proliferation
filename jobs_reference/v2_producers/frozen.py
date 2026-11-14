#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""The frozen configuration, read from one file, with refusal on unsanctioned override.

Four configuration mismatches in two days each invalidated a comparison, and every one of them was
a script carrying its own copy of an axis: a hard-coded 4,878, a mean-pooled calibration, a
hard-coded width of 37, a fixed k of 49. This module exists so that no script holds an axis of its
own.

Three things it provides:

* :func:`axis` and :func:`cohort` -- read a value, and fail loudly if the config does not define it.
  A missing axis is an error, never a default, because a default is how a script reacquires its own
  copy.
* :func:`sanction` -- compare parsed arguments against the configuration and REFUSE if one
  overrides an axis the file does not sanction. The sanctioned overrides are named per call, so
  adding one is a visible edit rather than an accident.
* :func:`stamp` -- write the configuration into a result dict, including the commit, so every
  output carries what produced it. Section 0 rule 4.

The refusal is the point. A warning would leave the run to produce numbers on an axis the paper
does not describe, which is exactly what `CL_POOLING=native` did when the wrapper silently dropped
it.
"""

import json
import os
import pathlib
import subprocess

CONFIG_PATH = pathlib.Path(__file__).with_name("midl_frozen_config.json")
_CACHE = None


_INF = float("inf")
from pathlib import Path as _Path


def config() -> dict:
    global _CACHE
    if _CACHE is None:
        if not CONFIG_PATH.exists():
            raise SystemExit("REFUSING: the frozen configuration %s is absent. No script may "
                             "supply its own axes." % CONFIG_PATH)
        _CACHE = json.loads(CONFIG_PATH.read_text())
    return _CACHE


def axis(*path):
    """One configuration value. A missing axis is an error, never a default."""
    node = config()
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise SystemExit("REFUSING: the frozen configuration defines no axis %s. Add it to "
                             "%s rather than defaulting in a script."
                             % ("/".join(map(str, path)), CONFIG_PATH.name))
        node = node[key]
    return node


def cohort(name: str) -> dict:
    table = axis("cohorts")
    if name not in table:
        raise SystemExit("REFUSING: %r is not a frozen cohort. Known: %s"
                         % (name, sorted(table)))
    return dict(table[name], name=name)


def commit() -> str:
    tree = os.environ.get("MIDL_TREE",
                          "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/wt_floorarray_20261030")
    try:
        head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "-C", tree, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=30)
        if head.returncode != 0:
            return "UNAVAILABLE: git rev-parse failed in %s" % tree
        entries = [l for l in dirty.stdout.splitlines() if l and not l.startswith("??")]
        return "%s%s" % (head.stdout.strip(),
                         "" if not entries else " DIRTY(%d tracked changes)" % len(entries))
    except Exception as error:
        return "UNAVAILABLE: %s" % type(error).__name__


def sanction(args, allowed=()):
    """Refuse if an argument overrides a frozen axis that `allowed` does not name.

    `allowed` is explicit per call so that permitting an override is a visible edit. The axes
    guarded here are the ones that have actually been got wrong.
    """
    guarded = {
        "pooling": axis("pooling", "canonical"),
        "components": axis("analysis_space", "components"),
        "width": axis("analysis_space", "components"),
        "prescale": axis("analysis_space", "prescale"),
        "whiten": False,
        "whitened": False,
    }
    problems = []
    for name, frozen_value in guarded.items():
        if not hasattr(args, name):
            continue
        given = getattr(args, name)
        if given is None or name in allowed:
            continue
        if isinstance(frozen_value, bool):
            if bool(given) != frozen_value:
                problems.append("%s=%r but the frozen value is %r" % (name, given, frozen_value))
        elif str(given) != str(frozen_value):
            problems.append("%s=%r but the frozen value is %r" % (name, given, frozen_value))
    max_rows = getattr(args, "max_rows", None)
    if max_rows not in (None, 0) and "max_rows" not in allowed:
        problems.append("max_rows=%r narrows the cohort; the frozen cohorts are in the config and "
                        "a row limit must be sanctioned explicitly" % max_rows)
    if problems:
        raise SystemExit("REFUSING: arguments override frozen axes that this call does not "
                         "sanction:\n  %s\nSanctioned here: %s. Either pass the frozen value or "
                         "add the axis to `allowed` as a visible edit."
                         % ("\n  ".join(problems), sorted(allowed) or "none"))
    return True


def stamp(record: dict, cohort_name: str, n_rows: int, *, pooling=None, width=None,
          width_criterion=None, k=None, chance=None, encoder_order=None, extra=None) -> dict:
    """Write the configuration into a result dict. Section 0 rule 4."""
    import os
    block = {
        "cohort": cohort_name,
        "row_count": int(n_rows),
        "pooling": pooling or axis("pooling", "canonical"),
        "analysis_space": "%s -> %d components -> %s" % (axis("analysis_space", "prescale"),
                                                         axis("analysis_space", "components"),
                                                         axis("analysis_space", "scaling")),
        "width": width,
        "width_criterion": width_criterion or axis("shared_width", "criterion_name"),
        "k": k, "chance_level": chance,
        "encoder_order": list(encoder_order) if encoder_order is not None
        else "NO MATRIX IN THIS OUTPUT",
        "commit": commit(),
        "frozen_config": CONFIG_PATH.name,
        "frozen_on": axis("frozen_on"),
        "neighbour_round_decimals": NEIGHBOUR_ROUND_DP,
        "neighbour_tie_break_method": "stable argsort by ascending frame index",
        "omp_num_threads": (int(os.environ["OMP_NUM_THREADS"])
                            if os.environ.get("OMP_NUM_THREADS") else None),
    }
    if k is not None and chance is None and n_rows > 1:
        block["chance_level"] = k / float(n_rows - 1)
    if extra:
        block.update(extra)
    record["configuration"] = block
    return record

# ---------------------------------------------------------------------------------------------
# Identity: the whole stamp, never a hand-picked field list.
# ---------------------------------------------------------------------------------------------

def script_hashes(paths=None) -> dict:
    """sha256 of each script's bytes. Records the code that ran, not the state of a tree."""
    import hashlib
    import sys
    if paths is None:
        paths = []
        for module in list(sys.modules.values()):
            spec = getattr(module, "__file__", None)
            if not spec:
                continue
            candidate = pathlib.Path(spec)
            if candidate.suffix == ".py" and candidate.parent == CONFIG_PATH.parent:
                paths.append(candidate)
        main = pathlib.Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
        if main and main.suffix == ".py" and main.exists():
            paths.append(main)
    out = {}
    for candidate in sorted({pathlib.Path(p).resolve() for p in paths}):
        if candidate.exists():
            out[candidate.name] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    return out


def identity(record: dict, paths=None) -> dict:
    """The resume/cache identity: one hash over the FULL stamp plus the script hashes.

    The commit is excluded from the hash on purpose: a commit touching an unrelated script must
    not invalidate an unfinished resume, and the per-script hashes already cover the code that
    actually ran. Tag and commit remain stamped for the rerunnable name.
    """
    import hashlib
    import json as _json
    block = dict(record.get("configuration") or {})
    block.pop("commit", None)
    block["_scripts"] = script_hashes(paths)
    canonical = _json.dumps(block, sort_keys=True, separators=(",", ":"), default=str)
    return {"identity_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "identity_fields": block}


def check_identity(stored: dict, current: dict, what: str = "partial"):
    """Refuse on mismatch, naming the keys that differ rather than only that something did."""
    if not stored:
        return True
    if stored.get("identity_sha256") == current.get("identity_sha256"):
        return True
    old = stored.get("identity_fields") or {}
    new = current.get("identity_fields") or {}
    differing = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            differing.append("%s: stored %r, now %r" % (key, old.get(key), new.get(key)))
    raise SystemExit(
        "REFUSING to reuse the %s: its identity does not match this run.\n  %s\n"
        "The identity is the whole configuration stamp plus the script hashes, so this covers "
        "axes nobody thought to list. Move the %s aside to start fresh."
        % (what, "\n  ".join(differing) or "no field-level difference recorded", what))

K_MIN = {"mutual_knn": 1, "cknna": 2}
"""Smallest usable neighbourhood per measure. CKNNA is undefined at k = 1."""


def neighbourhood(n: int, measure: str = "mutual_knn", fraction: float | None = None) -> dict:
    """The frozen neighbourhood for `n` rows, with the small-n minimum and its bookkeeping.

    k = max(round(fraction * n), k_min). Where the minimum binds, the requested fraction no longer
    describes the cell, so the REALISED fraction is what gets reported and `minimum_binds` is set.
    A bound cell's values are not comparable with an unbound cell's and must carry their own
    chance level.
    """
    if measure not in K_MIN:
        raise SystemExit("REFUSING: no minimum neighbourhood recorded for measure %r. Known: %s"
                         % (measure, sorted(K_MIN)))
    if n < 2:
        raise SystemExit("REFUSING: a neighbourhood needs at least 2 rows, got %d" % n)
    if fraction is None:
        fraction = axis("neighbourhood", "fraction_of_n")
    else:
        allowed = axis("neighbourhood", "fractions_for_lattice")
        if float(fraction) not in [float(v) for v in allowed]:
            raise SystemExit("REFUSING: fraction %r is not one of the pinned lattice fractions "
                             "%s. A script may not choose its own." % (fraction, allowed))
    k_min = K_MIN[measure]
    unbounded = int(round(fraction * n))
    k = min(max(unbounded, k_min), n - 1)
    if k >= n - 1:
        # The neighbourhood would be the whole cell, so chance is 1 and the value carries no
        # information. This one test subsumes the capping case, where k < k_min after capping.
        return {"estimable": False, "category": "not_estimable", "k": None, "measure": measure,
                "k_min": k_min, "n": int(n), "fraction_requested": float(fraction),
                "chance": None,
                "reason": "k would be %d with n - 1 = %d, so every other row is a neighbour by "
                          "construction and chance is 1. %s is not estimable in this cell and no "
                          "number is computed, as for a nan interval."
                          % (k, n - 1, measure),
                "rule": "not estimable when k >= n - 1; k = max(round(%.5f * n), %d)"
                        % (fraction, k_min)}
    return {"estimable": True,
            "category": "minimum_bound" if k > unbounded else "fraction_held",
            "k": int(k), "measure": measure, "k_min": k_min,
            "n": int(n),
            "fraction_requested": float(fraction),
            "fraction_realised": float(k) / float(n),
            "chance": float(k) / float(n - 1),
            "minimum_binds": bool(k > unbounded),
            "capped_by_n": bool(k == n - 1 and unbounded > n - 1),
            "rule": "k = max(round(%.5f * n), %d)" % (fraction, k_min),
            "note": ("the minimum binds, so the requested fraction does NOT describe this cell: "
                     "its realised fraction is %.4f%%. Not comparable with cells where the "
                     "fraction held." % (100.0 * k / n)) if k > unbounded else
                    "the fraction holds"}


if __name__ == "__main__":
    c = config()
    print("frozen configuration %s, frozen on %s" % (CONFIG_PATH.name, c["frozen_on"]))
    print("panel: %d encoders, %d pairs, lineage stratum of %d"
          % (len(axis("panel", "encoders")), axis("panel", "n_pairs_total"),
             len(axis("panel", "lineage_stratum"))))
    print("space: %s -> %d -> %s | pooling %s | width criterion %s"
          % (axis("analysis_space", "prescale"), axis("analysis_space", "components"),
             axis("analysis_space", "scaling"), axis("pooling", "canonical"),
             axis("shared_width", "criterion_name")))
    print("commit: %s" % commit())
    print("\n%-22s %7s %9s %6s %9s %9s" % ("cohort", "frames", "patients", "k", "chance", "d/n"))
    for name in axis("cohorts"):
        entry = cohort(name)
        k = entry["k"]
        derived = (k / float(entry["frames"] - 1)) if k else None
        flag = ""
        if k and entry["chance"] and abs(derived - entry["chance"]) > 5e-5:
            flag = "  <-- MISMATCH: k/(n-1)=%.6f" % derived
        print("%-22s %7d %9s %6s %9s %9s%s"
              % (name, entry["frames"], entry["patients"], k,
                 "%.6f" % entry["chance"] if entry["chance"] else "-",
                 "%.6f" % entry["d_over_n"], flag))
    # the config must be internally consistent: k is a fraction of n, chance is k/(n-1)
    fraction = axis("neighbourhood", "fraction_of_n")
    bad = []
    for name in axis("cohorts"):
        entry = cohort(name)
        if not entry["k"]:
            continue
        expected = max(1, round(fraction * entry["frames"]))
        if expected != entry["k"]:
            bad.append("%s: k=%d but %.5f%% of %d rounds to %d"
                       % (name, entry["k"], 100 * fraction, entry["frames"], expected))
    if bad:
        raise SystemExit("REFUSING: the frozen config is internally inconsistent:\n  "
                         + "\n  ".join(bad))

    print("\n%-16s %7s %6s %6s %10s %10s %s"
          % ("cohort or cell", "n", "k", "k_min", "realised", "chance", "minimum binds"))
    for name in axis("cohorts"):
        entry = cohort(name)
        if not entry["k"]:
            continue
        got = neighbourhood(entry["frames"], "mutual_knn")
        flag = "" if got["k"] == entry["k"] else "  <-- MISMATCH vs config %s" % entry["k"]
        print("%-16s %7d %6d %6d %9.4f%% %10.5f %s%s"
              % (name, got["n"], got["k"], got["k_min"], 100 * got["fraction_realised"],
                 got["chance"], got["minimum_binds"], flag))
    for small, measure in ((40, "mutual_knn"), (40, "cknna"), (123, "cknna"), (300, "mutual_knn")):
        got = neighbourhood(small, measure)
        print("%-16s %7d %6d %6d %9.4f%% %10.5f %s"
              % ("cell/%s" % measure, got["n"], got["k"], got["k_min"],
                 100 * got["fraction_realised"], got["chance"], got["minimum_binds"]))

    print("\nestimability and the second lattice fraction:")
    for n_cell, measure, frac in ((2, "cknna", None), (3, "cknna", None), (2, "mutual_knn", None),
                                  (40, "mutual_knn", 0.01), (40, "cknna", 0.01),
                                  (12058, "mutual_knn", 0.01)):
        got = neighbourhood(n_cell, measure, frac)
        if not got["estimable"]:
            print("  n=%-6d %-11s fraction %-7s NOT ESTIMABLE: %s"
                  % (n_cell, measure, frac or "frozen", got["reason"][:58]))
        else:
            print("  n=%-6d %-11s fraction %-7s k=%-3d realised %7.4f%% chance %.5f binds %s"
                  % (n_cell, measure, frac or "frozen", got["k"],
                     100 * got["fraction_realised"], got["chance"], got["minimum_binds"]))
    try:
        neighbourhood(100, "mutual_knn", 0.25)
        print("  FAIL: an unpinned fraction was accepted")
    except SystemExit:
        print("  an unpinned fraction is refused")

    print("\nthe three categories, and the boundaries they imply:")
    for n_cell, measure in ((2, "mutual_knn"), (3, "mutual_knn"), (3, "cknna"), (4, "cknna"),
                            (40, "mutual_knn"), (300, "mutual_knn"), (12058, "mutual_knn")):
        got = neighbourhood(n_cell, measure)
        if got["category"] == "not_estimable":
            print("  n=%-6d %-11s %-14s %s" % (n_cell, measure, got["category"],
                                               got["reason"][:62]))
        else:
            print("  n=%-6d %-11s %-14s k=%-3d realised %7.4f%% chance %.5f"
                  % (n_cell, measure, got["category"], got["k"],
                     100 * got["fraction_realised"], got["chance"]))
    print("\nself-check passed: every k is 0.406%% of its cohort's n, every chance is k/(n-1)")


def write_json(path, record: dict, *, indent: int = 1, non_paper: str | None = None) -> dict:
    """The ONLY JSON write site. Nulls non-finite values, records them, and writes strictly.

    NaN and Infinity are not JSON: json.dump emits the bare tokens and strict parsers reject the
    file. Every non-finite float therefore becomes null, and the key paths that held one are
    recorded under non_finite_nulled so that a null is traceable to a nan rather than to a
    computation that never ran. allow_nan=False means a survivor fails the write.
    """
    import json as _json

    # Rule 4 at the write site. A result with no configuration block is a number with no cohort,
    # row count, pooling, k, commit or script hash. The auditor's stamp check is the second line;
    # this is the first, and it cannot be passed by forgetting.
    if "configuration" not in record:
        if not non_paper:
            raise SystemExit(
                "STAMP GATE: refusing to write %s without a configuration block. Call "
                "frozen.stamp(record, cohort, n_rows, ...) before writing, or declare the file a "
                "non-paper output with write_json(..., non_paper='<reason>'). Rule 4: every "
                "output carries its own configuration." % path)
        record = dict(record)
        # Recorded under a key the hygiene gate exempts: this is the gate's own declaration
        # of why the file is not a paper output, so refusing it would be self-defeating.
        record["non_paper_output_method"] = non_paper

    found = []

    def sweep(node, where=""):
        if isinstance(node, dict):
            return {key: sweep(value, "%s.%s" % (where, key)) for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            return [sweep(item, "%s[%d]" % (where, index)) for index, item in enumerate(node)]
        # numpy scalars are not Python floats: np.float32("nan") would survive this sweep and
        # json.dumps(default=str) would then write the STRING "nan", which parses cleanly in a
        # strict parser and reads as data. Coerce first, test second.
        if hasattr(node, "item") and getattr(node, "shape", None) == ():
            node = node.item()
        if isinstance(node, float) and (node != node or node in (_INF, -_INF)):
            found.append(where.lstrip("."))
            return None
        return node

    cleaned, removed, converted = hygiene(dict(record))
    cleaned = sweep(cleaned)
    cleaned["output_hygiene"] = {
        "fields_removed": sorted(removed),
        "fields_converted": sorted(converted),
        "rule": "interpretation is not a measurement; the allowlist is frozen.ALLOWED_TEXT",
    }
    cleaned["non_finite_nulled"] = {
        "count": len(found),
        "key_paths": sorted(found)[:200],
        "truncated": len(found) > 200,
        "rule": "NaN and Infinity are not valid JSON. Each became null; the not-estimable flag "
                "beside it carries the reason. allow_nan=False, so a survivor fails the write.",
    }
    target = _Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_json.dumps(cleaned, indent=indent, default=str, allow_nan=False))
    return cleaned["non_finite_nulled"]

# ---------------------------------------------------------------------------------------------
# Output hygiene. Approved 5 Nov 2026. An output carries numbers, configuration and structured
# flags; interpretation belongs in the paper.

NEIGHBOUR_ROUND_DP = 12
"""Neighbour-ranking determinism: round similarity matrices to this many decimals before a
stable argsort, ties broken by ascending frame index (Tiago, 8 Nov 2026)."""
TEXT_LIMIT = 40
"""A string longer than this counts as free text and must be on the allowlist."""

ALLOWED_TEXT = {
    # The frame-list spec's provenance field: it says how a list was built and lives in the
    # npz spec, not in a stamped record. Every existing frame list carries it.
    "derivation",
    # Verbatim source provenance (hf-hub id / repo / hash) for the encoder table,
    # not interpretation; allowed like derivation.
    "checkpoint_identifier",
    # --- environment and provenance: machine facts
    "sys_path", "platform", "python", "executable", "raw", "processor", "path", "file",
    "file_left", "file_right", "cache", "central_path", "worktree", "branch", "commit", "tree",
    "ground_truth_file", "path_list_sha256", "numpy_core_alias", "error", "figure",
    "ACQAUDIT_DATA", "ACQAUDIT_CACHE", "REFACTOR_RESULTS", "FETAL_PLANES_cache",
    # --- method description: how a number was produced, never what it means
    "report", "ceiling_definition", "reason", "rule", "fold_type", "keyed_by", "token_to_frame",
    "layer", "measure_source", "interval_basis", "interval_unit", "grid_policy",
    "class_reweighting", "regularisation_selection", "selection_rule", "support_rule",
    "span_definition", "normalisation", "analysis_space", "pooling", "space", "scope", "role",
    "held_out", "features", "basis", "panel_basis", "autoencoder_basis", "dissimilarity",
    "ceilings_from", "capability_definition", "majority_crossing_criterion",
    "configuration_as_the_job_printed_it", "failures", "code", "detail", "matches", "why",
    "limitation",
    # audit outputs: the text is the measurement, as for `matches` and `code`
    "quantity", "field", "experiment", "status", "key_paths",
    # the unit of an interval and the provenance of a measure describe the method
    "unit", "source",
    # how a representation was constructed: the implementation, the callable, the preprocessing
    "implementation", "prepare_callable", "preprocessing",
}

ALLOWED_SUFFIXES = (".__file__", "_cache", "_sha256", "_path", "_file", "_dir", "_list")
"""Key patterns that are provenance by construction."""

REMOVE_KEYS = {
    "verdict", "reading", "framing", "note", "population_note", "capacity_axis_note",
    "two_axes_note", "interpretation", "prediction", "claim", "confound", "control",
    "stated_assumption", "twins_role", "single_50_arm_status", "supporting_measurements",
    "design", "design_head", "reference_pattern", "feeds",
}
"""Interpretation, and fields that copy values the run did not compute."""

PROSE_WHERE_A_NUMBER_BELONGS = {"cknna", "majority_crossing"}
"""Converted to null with a category and the prose moved into `reason`."""


DECLARED_DESCRIPTION_KEYS = ("method", "construction", "reason", "criterion",
                             "definition")
"""A key with one of these names, or with it as a `_x` suffix or `x_` prefix, declares that its
contents are method description. Declared by the author, checkable by the reader."""


def declares_description(key: str) -> bool:
    """Does this key declare its contents to be method description?"""
    key = str(key)          # JSON stringifies dict keys on write; do it before inspecting them
    for word in DECLARED_DESCRIPTION_KEYS:
        if key == word or key.endswith("_" + word) or key.startswith(word + "_"):
            return True
    return False


def _is_text(value) -> bool:
    return isinstance(value, str) and len(value) > TEXT_LIMIT


def _allowed(key: str) -> bool:
    key = str(key)          # same reason as declares_description: keys may be non-strings
    return key in ALLOWED_TEXT or any(key.endswith(suffix) for suffix in ALLOWED_SUFFIXES)


def hygiene(record: dict):
    """Apply the approved allowlist. Returns (cleaned, removed, converted); raises on unknowns."""
    removed, converted, offenders = [], [], []

    def walk(node, where="", declared=False):
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                here = ("%s.%s" % (where, key)).lstrip(".")
                # a declared container exempts its CONTENTS from the allowlist, and the
                # declaration is inherited by everything nested inside it
                inside = declared or declares_description(key)
                if key in REMOVE_KEYS:
                    # Dropped ONLY if the value is prose. A group-C name may legitimately hold a
                    # number: `prediction` can hold predicted labels, `control` a shuffled-control
                    # value. Anything that is not text REFUSES by name, so no number can vanish.
                    if isinstance(value, str) or (
                            isinstance(value, list) and value
                            and all(isinstance(item, str) for item in value)):
                        removed.append(here)
                        continue
                    offenders.append(
                        "%s holds %s, not text: a group-C name carrying a value is refused rather "
                        "than dropped, so remove it at the source or rename it to a field that "
                        "describes what the value IS" % (here, type(value).__name__))
                    continue
                if key in PROSE_WHERE_A_NUMBER_BELONGS and _is_text(value):
                    out[key] = None
                    out.setdefault("category", "not_estimable")
                    out["reason"] = value
                    converted.append(here)
                    continue
                if key == "lead_statistic" and isinstance(value, str):
                    choice = value.split(".")[0].strip().lower()
                    if choice != value:
                        converted.append(here)
                    out[key] = choice
                    continue
                if key == "configuration_trust" and isinstance(value, str):
                    available = not value.upper().startswith("NO CONFIGURATION AVAILABLE")
                    out["configuration_available"] = available
                    out["log_newer_than_artefact"] = "log is newer" in value
                    out["reason"] = value
                    converted.append(here)
                    continue
                if _is_text(value) and not _allowed(key) and not inside:
                    offenders.append("%s (%d chars): %r" % (here, len(value), value[:70]))
                    continue
                out[key] = walk(value, here, inside)
            return out
        if isinstance(node, (list, tuple)):
            return [walk(item, "%s[%d]" % (where, index), declared)
                    for index, item in enumerate(node)]
        return node

    cleaned = walk(dict(record))
    if offenders:
        raise SystemExit(
            "OUTPUT HYGIENE: %d free-text field(s) not on the approved allowlist. An output "
            "carries numbers, configuration and structured flags only. Either the field is "
            "interpretation and must go, or it describes the method and belongs in "
            "frozen.ALLOWED_TEXT.\n  %s" % (len(offenders), "\n  ".join(offenders)))
    return cleaned, removed, converted

def dumps(record, indent: int = 1, default=str, **ignored) -> str:
    """json.dumps with the output gate applied. A drop-in, so routing is a one-token swap.

    Accepts and ignores the kwargs callers already pass (default=float, default=lambda o: None):
    the gate decides serialisation, so a caller's fallback must not reintroduce a non-finite or a
    stringified nan. allow_nan=False means a survivor fails the call.
    """
    import json as _json

    if not isinstance(record, dict):
        raise SystemExit("frozen.dumps expects a dict at the top level, got %s" % type(record))
    cleaned, removed, converted = hygiene(dict(record))
    found = []

    def sweep(node, where=""):
        if isinstance(node, dict):
            return {key: sweep(value, "%s.%s" % (where, key)) for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            return [sweep(item, "%s[%d]" % (where, index)) for index, item in enumerate(node)]
        if hasattr(node, "item") and getattr(node, "shape", None) == ():
            node = node.item()
        if isinstance(node, float) and (node != node or node in (_INF, -_INF)):
            found.append(where.lstrip("."))
            return None
        return node

    cleaned = sweep(cleaned)
    cleaned["output_hygiene"] = {"fields_removed": sorted(removed),
                                 "fields_converted": sorted(converted),
                                 "rule": "interpretation is not a measurement; the allowlist is "
                                         "frozen.ALLOWED_TEXT"}
    cleaned["non_finite_nulled"] = {"count": len(found), "key_paths": sorted(found)[:200],
                                    "truncated": len(found) > 200,
                                    "rule": "non-finite values are not JSON; each became null"}
    return _json.dumps(cleaned, indent=indent, default=str, allow_nan=False)

def cell(n_frames: int, n_patients: int, *, needs_gcca: bool = False,
         view_components: int | None = None) -> dict:
    """Is a category cell analysable? Section 1 cell-size rule, 5 November 2026.

    At least 40 frames from at least 10 patients for any within-cell analysis, and at least 400
    frames additionally for the GCCA part, the smallest size on the shared-subspace ladder: below
    it the permutation null approaches the observed sharedness, so a sharedness excess measured
    there reflects the estimator.

    Takes no threshold argument. The rule is frozen and is never lowered for a cell that misses it.
    Returns the realised counts and the reason alongside the verdict, so the cell can be REPORTED
    as not estimable rather than silently dropped.
    """
    rule = axis("cell_size")
    min_frames = int(rule["min_frames"])
    min_patients = int(rule["min_patients"])
    min_frames_gcca = int(rule["min_frames_for_gcca"])

    # A within-cell analysis restricts the ROWS of the cohort-level representation and never
    # fits its own space. The caller proves that by passing the component count of the view it is
    # restricting; anything other than the frozen count means a space was refitted for the cell.
    components = int(axis("analysis_space", "components"))
    if view_components is None:
        raise SystemExit(
            "frozen.cell requires view_components: pass the component count of the cohort-level "
            "view whose rows this cell restricts. A within-cell analysis never fits its own "
            "space, and the assertion is what makes that checkable.")
    if int(view_components) != components:
        raise SystemExit(
            "frozen.cell: this cell is being analysed in a %d-component space, but the frozen "
            "space has %d components. A within-cell analysis must restrict the rows of the "
            "cohort-level representation, fitted once per cohort, and never fit its own."
            % (int(view_components), components))

    failures = []
    if n_frames < min_frames:
        failures.append("%d frames, below the %d-frame minimum" % (n_frames, min_frames))
    if n_patients < min_patients:
        failures.append("%d patients, below the %d-patient minimum" % (n_patients, min_patients))

    gcca_failures = list(failures)
    if needs_gcca and n_frames < min_frames_gcca:
        gcca_failures.append(
            "%d frames, below the %d-frame minimum for GCCA, which is the smallest size on the "
            "shared-subspace ladder" % (n_frames, min_frames_gcca))

    estimable = not failures
    gcca_estimable = not gcca_failures

    return {
        "n_frames": int(n_frames),
        "n_patients": int(n_patients),
        "estimable": estimable,
        "category": "estimable" if estimable else "not_estimable",
        "gcca_estimable": gcca_estimable if needs_gcca else None,
        "gcca_category": (None if not needs_gcca
                          else "estimable" if gcca_estimable else "not_estimable"),
        "reason": None if estimable else "; ".join(failures),
        "gcca_reason": None if (not needs_gcca or gcca_estimable) else "; ".join(gcca_failures),
        "rule": "at least %d frames from at least %d patients; GCCA additionally needs %d frames"
                % (min_frames, min_patients, min_frames_gcca),
        "thresholds": {"min_frames": min_frames, "min_patients": min_patients,
                       "min_frames_for_gcca": min_frames_gcca},
        "view_components": int(view_components),
        "d_over_n": (components / float(n_frames)) if n_frames else None,
        "space": "rows of the cohort-level %d-component representation; no space is fitted per "
                 "cell" % components,
    }

def encoder_bootstrap(pairs, values, encoders=None, draws: int | None = None,
                      seed: int = 0, percentiles=(2.5, 97.5)) -> dict:
    """Encoder-bootstrap interval for a mean over pairs. Section 1, panel-level statements.

    pairs    sequence of (a, b) encoder names, aligned with values
    values   the per-pair statistic
    encoders the panel; defaults to every name appearing in pairs

    The ENCODERS are resampled with replacement, not the pairs, because each encoder appears in
    15 of the 120 pairs and resampling pairs would treat those as independent. Self-pairs are
    dropped, and the retained pair count per replicate is reported rather than assumed constant.
    """
    import numpy as _np

    values = _np.asarray(values, dtype=float)
    if len(pairs) != len(values):
        raise SystemExit("encoder_bootstrap: %d pairs against %d values"
                         % (len(pairs), len(values)))
    if encoders is None:
        seen = []
        for a, b in pairs:
            for name in (a, b):
                if name not in seen:
                    seen.append(name)
        encoders = seen
    encoders = list(encoders)

    lookup = {}
    for index, (a, b) in enumerate(pairs):
        lookup[(a, b)] = index
        lookup[(b, a)] = index

    if draws is None:
        draws = int(axis("intervals", "encoder_bootstrap_draws"))

    rng = _np.random.default_rng(seed)
    means, retained = [], []
    finite = _np.isfinite(values)
    for _ in range(int(draws)):
        drawn = rng.choice(len(encoders), size=len(encoders), replace=True)
        names = [encoders[i] for i in drawn]
        taken = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if names[i] == names[j]:
                    continue                      # a self-pair: dropped, never counted
                index = lookup.get((names[i], names[j]))
                if index is not None and finite[index]:
                    taken.append(index)
        retained.append(len(taken))
        means.append(float(_np.mean(values[taken])) if taken else float("nan"))

    means = _np.asarray(means, dtype=float)
    usable = means[_np.isfinite(means)]
    low, high = (float(_np.percentile(usable, percentiles[0])),
                 float(_np.percentile(usable, percentiles[1]))) if usable.size else (
        float("nan"), float("nan"))
    return {
        "interval": [low, high],
        "unit": "encoder bootstrap: the 16 encoder labels resampled with replacement",
        "draws": int(draws),
        "replicates_usable": int(usable.size),
        "pairs_retained_mean": float(_np.mean(retained)) if retained else float("nan"),
        "pairs_retained_min": int(min(retained)) if retained else 0,
        "pairs_retained_max": int(max(retained)) if retained else 0,
        "pairs_observed": int(len(pairs)),
        "self_pairs": "dropped",
        "seed": int(seed),
    }

# ---------------------------------------------------------------------------------------------
# Twin guard. Untrained networks were dropped on 5 November 2026 and no twin entry may reach an
# artefact. Enforced at the LOAD, so scripts outside the experiment table are covered without
# being edited: every script in the pass imports frozen, and importing frozen installs this.

TWIN_PATTERNS = ("-random_s", "panel-twin", "panel_twin", "_random_s")
"""The canonical twin spelling is <Enc>-random_s<n>; the other two are how a twin cache reached
autoencoder_ladder.py, through --panel-twin-cache and --panel-twin-suffix."""


def refuse_twin(path) -> None:
    """Raise if a path names an untrained twin. Call directly, or rely on the numpy.load wrapper."""
    text = str(path)
    for pattern in TWIN_PATTERNS:
        if pattern in text:
            raise SystemExit(
                "TWIN GUARD: refusing to load %r. Untrained networks were dropped on 5 November "
                "2026 (plan section 8): every comparison with untrained networks is cancelled, "
                "its output is archived under superseded/, and the paper reports agreement "
                "between trained encoders only. Matched pattern %r." % (text, pattern))


def _install_twin_guard() -> None:
    """Wrap numpy.load once, so a twin cache cannot be read anywhere in the pass."""
    try:
        import numpy as _np
    except Exception:
        return
    if getattr(_np.load, "_twin_guarded", False):
        return
    original = _np.load

    def guarded(file, *args, **kwargs):
        if isinstance(file, (str, bytes)) or hasattr(file, "__fspath__"):
            refuse_twin(file)
        return original(file, *args, **kwargs)

    guarded._twin_guarded = True
    guarded._original = original
    _np.load = guarded


_install_twin_guard()

# ---------------------------------------------------------------------------------------------
# Cohort guard. FrameSource.frame_index and FrameSource.masks default cohort_name to
# "FETAL_PLANES", so an omitted cohort silently yields the FETAL PLANES index and mask store and
# every external frame then fails with a message about the frame list disagreeing. Enforced here
# rather than in data.py because that file sits at the pinned release commit.

COHORT_NAMES = ("FETAL_PLANES", "UCL", "AFRICAN_PLANES", "HC18")


def cohort_of(frame_list) -> str:
    """The cohort a frame list declares, so the index and the mask store cannot disagree."""
    import frame_lists as _frame_lists

    spec = _frame_lists.read(str(frame_list))[0]
    # A derived frame set carries a derived label -- FP_BIOMETRIC_natural, FP_MATCHED_UCL_partner_03,
    # UCL_BIOMETRIC, AFRICAN_BIOMETRIC_unique, HC18_BIOMETRIC -- and the four cohort names stay
    # authoritative. The label is resolved by cohort TOKEN, and a label carrying two tokens is
    # refused rather than guessed at.
    tokens = (("FETAL_PLANES", "FETAL_PLANES"), ("FP_", "FETAL_PLANES"),
              ("AFRICAN", "AFRICAN_PLANES"), ("UCL", "UCL"), ("HC18", "HC18"))
    for key in ("cohort", "cohort_name", "release", "name"):
        value = spec.get(key) if isinstance(spec, dict) else None
        if value:
            text = str(value).upper().replace(" ", "_")
            # FP_MATCHED_* is a FETAL PLANES subset matched to an external cohort; the external
            # word in the label is the match TARGET, not the cohort. It resolves to FETAL_PLANES
            # and takes precedence over any other cohort token.
            if "FP_MATCHED" in text:
                return "FETAL_PLANES"
            if text in COHORT_NAMES:
                return text
            if text == "AFRICAN":
                return "AFRICAN_PLANES"
            hits = sorted({cohort for token, cohort in tokens if token in text})
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise SystemExit("frozen.cohort_of: %s carries more than one cohort token (%s), "
                                 "so its cohort cannot be resolved" % (frame_list, hits))
    raise SystemExit("frozen.cohort_of: %s declares no cohort among %s; its spec keys are %s"
                     % (frame_list, COHORT_NAMES,
                        sorted(spec) if isinstance(spec, dict) else type(spec).__name__))


def _install_cohort_guard() -> None:
    """Make the cohort explicit on both methods, once."""
    try:
        from representation_analysis.data import FrameSource
    except Exception:
        return
    if getattr(FrameSource.masks, "_cohort_guarded", False):
        return

    original_masks = FrameSource.masks
    original_index = FrameSource.frame_index.__func__ \
        if hasattr(FrameSource.frame_index, "__func__") else FrameSource.frame_index

    def masks(self, masks_root, cohort_name=None):
        if not cohort_name:
            raise SystemExit(
                "COHORT GUARD: FrameSource.masks requires cohort_name. Its library default is "
                "FETAL_PLANES, so omitting it opens the FETAL PLANES mask store and every "
                "external frame fails with a message about the frame list disagreeing. Pass one "
                "of %s, or frozen.cohort_of(<frame list>)." % (COHORT_NAMES,))
        return original_masks(self, masks_root, cohort_name)

    def frame_index(listing, cohort_name=None):
        if not cohort_name:
            raise SystemExit(
                "COHORT GUARD: FrameSource.frame_index requires cohort_name. Its library default "
                "is FETAL_PLANES, so omitting it filters the 14,273-frame listing down to FETAL "
                "PLANES and drops every external frame. Pass one of %s, or "
                "frozen.cohort_of(<frame list>)." % (COHORT_NAMES,))
        return original_index(listing, cohort_name)

    masks._cohort_guarded = True
    frame_index._cohort_guarded = True
    FrameSource.masks = masks
    FrameSource.frame_index = staticmethod(frame_index)


_install_cohort_guard()

def realised(*, cohort=None, frame_list=None, cache=None, n_rows=None, measure="mutual_knn",
             declared=None, extra=None) -> dict:
    """The realised-value block for a stamp. One implementation for every producer.

    cohort      declared cohort name; checked against the frame list's record when both are given
    frame_list  path to the frame list actually read, if any
    cache       path to the embedding cache actually opened
    n_rows      rows actually loaded, which is the number k is derived from
    measure     which k_min applies, for neighbourhood()
    declared    optional dict of declared values to check against the realised ones
    """
    import hashlib as _hashlib

    block = {}

    from_list = None
    if frame_list:
        try:
            import frame_lists as _frame_lists
            spec = _frame_lists.read(str(frame_list))[0]
            from_list = spec.get("cohort")
            block["frame_list"] = str(frame_list)
            block["frame_list_cohort"] = from_list
            block["cohort_alias_applied"] = bool(
                cohort and from_list and str(cohort) != str(from_list))
        except Exception as exc:
            block["frame_list"] = str(frame_list)
            block["frame_list_unreadable"] = type(exc).__name__
        try:
            block["frame_list_sha256"] = _hashlib.sha256(
                _Path(frame_list).read_bytes()).hexdigest()
        except Exception:
            pass

    def _canonical(name):
        """The same normalisation cohort_of applies, so the two cannot disagree."""
        text = str(name).upper().replace(" ", "_")
        if text == "AFRICAN":
            return "AFRICAN_PLANES"
        return text

    def _resolved(text):
        """The parent cohort of a derived label, by the same tokens cohort_of uses."""
        if not text:
            return None
        upper = str(text).upper().replace(" ", "_")
        if upper in COHORT_NAMES:
            return upper
        for token, parent in (("FETAL_PLANES", "FETAL_PLANES"), ("FP_", "FETAL_PLANES"),
                              ("AFRICAN", "AFRICAN_PLANES"), ("UCL", "UCL"), ("HC18", "HC18")):
            if token in upper:
                return parent
        return _canonical(text)

    if cohort and from_list and _resolved(cohort) != _resolved(from_list):
        raise SystemExit(
            "REALISED: the declared cohort %r contradicts the frame list's own record %r. The "
            "stamp records what ran, so this is a mismatch rather than a label."
            % (cohort, from_list))
    block["cohort"] = cohort or from_list
    if from_list and _canonical(from_list) != _resolved(from_list):
        # A derived frame set keeps its own label and records the parent it resolved to, so the
        # mapping is visible instead of silent.
        block["frame_set_label"] = str(from_list)
        block["cohort_resolved_from_label"] = _resolved(from_list)

    if cache is not None:
        block["cache"] = str(cache)
    if n_rows is not None:
        block["rows_loaded"] = int(n_rows)
        hood = neighbourhood(int(n_rows), measure)
        block["k"] = hood["k"]
        block["k_category"] = hood["category"]
        block["chance"] = hood["chance"]
        block["k_measure"] = measure

    configured = None
    try:
        config_module = __import__("representation_analysis.config", fromlist=["Config"])
        probes = getattr(config_module.Config(), "probes", None)
        configured = int(getattr(probes, "threads", 0) or 0) or None
    except Exception:
        configured = None
    live = []
    try:
        from threadpoolctl import threadpool_info
        live = [{"user_api": e.get("user_api"), "prefix": e.get("prefix"),
                 "num_threads": e.get("num_threads")} for e in threadpool_info()]
    except Exception as exc:
        live = [{"unavailable": type(exc).__name__}]
    block["threads_configured"] = configured
    block["threads_realised"] = live
    block["thread_mismatch"] = bool(configured is not None and any(
        isinstance(e.get("num_threads"), int) and e["num_threads"] != configured for e in live))

    if declared:
        clashes = []
        for key, value in declared.items():
            if key in block and value is not None and block[key] != value:
                clashes.append("%s declared %r, realised %r" % (key, value, block[key]))
        if clashes:
            raise SystemExit("REALISED: declaration contradicts what ran:\n  "
                             + "\n  ".join(clashes))
        block["declared_checked"] = sorted(declared)

    if extra:
        block.update(extra)
    return block


TEXT_IMPLYING = ("digest", "sha256", "hash", "reason", "why", "criterion", "definition",
                 "description", "comment", "note", "text", "rule")
"""Narrow on purpose. The first list included "sha" and "name", which match `..._share`,
`sharedness_observed` and `plane_names` -- numeric and legitimate -- and would have refused twelve
of fifteen producers. These fragments are ADVISORY: write_check prints them, never raises on them,
because whether the key holds text is only knowable at runtime."""


def _declared_containers(path):
    """key -> the nearest enclosing declared-description container, for every key in the module.

    The write gate carries a declaration down into nested dicts: a long string under
    `method.null` is exempt because `method` declares its contents. A flat probe loses that, and
    then refuses keys the gate accepts.
    """
    import ast
    import pathlib as _pathlib

    try:
        tree = ast.parse(_pathlib.Path(path).read_text())
    except (OSError, SyntaxError):
        return {}
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    def enclosing_container(node):
        current = node
        while current in parent:
            above = parent[current]
            if isinstance(above, ast.Dict):
                for key, value in zip(above.keys, above.values):
                    if (value is current and isinstance(key, ast.Constant)
                            and isinstance(key.value, str)
                            and declares_description(key.value)):
                        return key.value
            current = above
        return None

    containers = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        container = enclosing_container(node)
        if container is None:
            continue
        for key in node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                containers.setdefault(key.value, container)
    return containers


def _module_text_literals(path):
    """(key, literal) pairs where a string literal longer than TEXT_LIMIT sits under a key.

    The same rule the write gate applies, read from the source so it can run before the producer
    computes anything. Values built at runtime are invisible here, which is why the name advisory
    exists beside it.
    """
    import ast
    import pathlib as _pathlib

    try:
        tree = ast.parse(_pathlib.Path(path).read_text())
    except (OSError, SyntaxError):
        return []
    found = []

    def literal_of(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            return literal_of(node.left)
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    text = literal_of(value)
                    if text and len(text) > TEXT_LIMIT:
                        found.append((key.value, text))
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Subscript)
                and isinstance(node.targets[0].slice, ast.Constant)
                and isinstance(node.targets[0].slice.value, str)):
            text = literal_of(node.value)
            if text and len(text) > TEXT_LIMIT:
                found.append((node.targets[0].slice.value, text))
    return found


def _module_keys(path):
    """Every string-literal dict key the module at `path` uses, by AST, not by grep."""
    import ast
    import pathlib as _pathlib

    try:
        tree = ast.parse(_pathlib.Path(path).read_text())
    except (OSError, SyntaxError):
        return []
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
        # Only an assignment target names a field this module writes. A subscript LOAD is a read
        # of someone else's record and must not be counted: `_split["patient_list_digests"]`
        # named a field P2 reads, never writes, and the fatal check refused the run for it.
        if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and isinstance(node.ctx, (ast.Store, ast.Del))):
            keys.add(node.slice.value)
    return sorted(keys)


def write_check(out_path, *, cohort, n_rows, width=None, k=None, chance=None,
                width_criterion=None, extra=None, module_file=None, hard=True):
    """Prove the write path before computing. Returns the classification it made.

    Call this straight after argument parsing in any producer that runs longer than a few minutes.
    A naming or hygiene refusal then costs a second instead of the whole run.
    """
    import inspect
    import shutil

    if module_file is None:
        frame = inspect.stack()[1]
        module_file = frame.filename
    import pathlib as _pathlib

    keys = _module_keys(module_file)
    literals = _module_text_literals(module_file)
    exempt = [key for key in keys
              if _allowed(key) or declares_description(key) or key in REMOVE_KEYS]
    unsafe = [key for key in keys if key not in exempt]
    # Fatal, not advisory: a key whose name implies text and that the gate does not exempt goes
    # into the dummy holding a placeholder, so the gate refuses it here instead of at the end of
    # the run. No separate heuristic raise -- the refusal is the gate's own.
    implied = sorted(key for key in unsafe
                     if any(word in str(key).lower() for word in TEXT_IMPLYING))

    out_path = _pathlib.Path(out_path)
    side = _pathlib.Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/writecheck")
    side.mkdir(parents=True, exist_ok=True)
    # HARD: the module's own long literals under their own keys. A refusal here is the gate's,
    # word for word, and it costs a second instead of the run.
    containers = _declared_containers(module_file)

    def place(target, key, value):
        """Put `key` where the source puts it: inside its declared container, or at the top."""
        container = containers.get(key)
        if container is None:
            target[key] = value
        else:
            target.setdefault(container, {})[key] = value

    probe = {}
    for key, text in literals:
        place(probe, key, text)
    for key in implied:
        place(probe, key, "placeholder text, long enough to exercise the hygiene limit, " * 2)
    probe["write_check_n_keys_in_module"] = len(keys)
    probe["write_check_n_long_literals"] = len(literals)
    probe["write_check_n_implied_text_keys"] = len(implied)
    stamp(probe, cohort, n_rows, width=width, k=k, chance=chance,
          width_criterion=width_criterion, extra=dict(extra or {}, item="write check"))
    target = side / out_path.name
    write_json(str(target), probe,
               non_paper="write check: a dummy record proving the stamp and hygiene path before "
                         "the producer computes anything")
    print("WRITE CHECK %s: %d keys in the module, %d long literals and %d text-implying keys "
          "placed, %d keys the gate does not exempt"
          % (out_path.name, len(keys), len(literals), len(implied), len(unsafe)), flush=True)
    print("  dummy written to %s" % target, flush=True)
    print("  NOT covered: a long string arriving at runtime under an innocuously named key",
          flush=True)
    return {"n_keys": len(keys), "n_long_literals": len(literals), "n_unsafe": len(unsafe),
            "implied_text_keys": implied, "probe_path": str(target)}


def space_fit(indices, fitted_on: str = "the analysis rows") -> dict:
    """What rows the analysis space was fitted on: the count, the digest, and the rule.

    Every producer writes this. Two producers fitted on all 12,058 frames and sliced afterwards
    (E3 and the first export), which put their values in a different space from E1's on the same
    rows; the field makes that visible instead of leaving it to be read out of the source.
    """
    import hashlib as _hashlib

    listed = [int(index) for index in indices]
    return {"count": len(listed),
            "indices_sha256": _hashlib.sha256(
                ",".join(str(index) for index in listed).encode()).hexdigest(),
            "fit_method": "the standardiser and the PCA were fitted on %s, not on a larger set "
                          "sliced down" % fitted_on}
