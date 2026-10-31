# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What a result was computed in, recorded beside the result.

Every file in ``results/`` already records which cache and which labels it read. None of them
recorded the versions of the libraries that turned those vectors into numbers, and that omission
cost four rounds of review: regenerating under scikit-learn 1.7.2 instead of 1.4.0 moved every
probe value in the third or fourth decimal, and with nothing written down there was no way to tell
a changed environment from a changed input. The search went looking for a lost cache that had never
been lost.

So this records the five things that decide a floating-point answer and that a reader can check:

* the Python version, because wheel resolution follows it;
* ``numpy``, ``scipy`` and ``scikit-learn``, because the probes and the ridge maps are theirs;
* ``joblib`` and ``threadpoolctl``, because they decide how a reduction is split;
* the BLAS the numpy build links, because reassociation is not commutative in floating point --
  an MKL build and an OpenBLAS build do not agree bit for bit;
* the thread count in force, because the same BLAS at four threads and at one does not either.

``torch`` is reported only when it is already imported. Importing it to record its version would
make every CPU analysis depend on a GPU stack, which is the separation ``pyproject``'s optional
``encoders`` group exists to keep.

A note on byte identity. Adding this block changes the bytes of every result that carries it, so a
comparison against a file written before it existed has to skip it, exactly as such comparisons
already skip ``design``. The gate lists results without the block rather than failing them: the
shipped files predate it, and failing them would say the environment was wrong when the truth is
that nobody wrote it down.
"""

from __future__ import annotations

import os
import platform
import sys


def _version(module: str) -> str | None:
    """The installed version of a distribution, without importing it."""
    try:
        from importlib.metadata import version

        return version(module)
    except Exception:
        return None


def blas() -> dict[str, str | None]:
    """Which BLAS numpy links, and its version where the library reports one.

    ``threadpoolctl`` is the only portable way to ask: ``numpy.show_config`` changed shape between
    1.24 and 2.x, so parsing it gives a different answer in the two environments this release
    documents -- which is precisely the comparison it would be used for.
    """
    try:
        import threadpoolctl

        for entry in threadpoolctl.threadpool_info():
            if entry.get("user_api") == "blas":
                return {
                    "name": entry.get("internal_api"),
                    "version": entry.get("version"),
                    "threads": str(entry.get("num_threads")),
                }
    except Exception:
        pass
    return {"name": None, "version": None, "threads": None}


THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def describe() -> dict:
    """The environment block a result file records. Cheap enough to call on every run."""
    packages = {
        name: _version(name)
        for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "pandas")
    }
    if "torch" in sys.modules:
        packages["torch"] = _version("torch")
    return {
        "python": platform.python_version(),
        "packages": packages,
        "blas": blas(),
        "threads_requested": {
            name: os.environ.get(name) for name in THREAD_VARIABLES if os.environ.get(name)
        },
    }


def differences(recorded: dict, expected: dict) -> list[str]:
    """Which fields of a recorded environment disagree with the one the release pins.

    Compared field by field rather than as a whole, so the report names what moved. A missing
    recorded value is reported as absent, not as a mismatch: the shipped results were written
    before this block existed.
    """
    out = []
    if not recorded:
        return ["no environment recorded"]
    if recorded.get("python") != expected.get("python"):
        out.append("python %s, pinned %s" % (recorded.get("python"), expected.get("python")))
    for name, want in (expected.get("packages") or {}).items():
        got = (recorded.get("packages") or {}).get(name)
        if got is None:
            out.append("%s not recorded" % name)
        elif want is not None and got != want:
            out.append("%s %s, pinned %s" % (name, got, want))
    recorded_blas = (recorded.get("blas") or {}).get("name")
    expected_blas = (expected.get("blas") or {}).get("name")
    if expected_blas and recorded_blas and recorded_blas != expected_blas:
        out.append("BLAS %s, pinned %s" % (recorded_blas, expected_blas))
    return out


def add_thread_argument(parser) -> None:
    """The escape hatch for the single-thread rule, worded the same way everywhere."""
    parser.add_argument(
        "--allow-threads",
        action="store_true",
        help="run with more than one BLAS thread. The shipped results were computed at one, and "
        "the thread count changes them in the fourth decimal, so this is for exploration and the "
        "output must not be compared with results/",
    )


def require_single_thread(allow: bool = False) -> None:
    """Refuse to run on more than one BLAS thread unless asked to.

    The thread count is the second thing that was never recorded. Two shipped results reproduce
    only at a thread count other than one -- ``operator_shift_notext.json`` byte for byte at FOUR
    threads, ``balanced_probe.json`` with the variables unset -- because each original job inherited
    whatever ``--cpus-per-task`` it happened to request. BLAS reductions are not associative in
    floating point, so the same code on the same data gives a different fourth decimal.

    Refusing is better than warning. A warning on a cluster goes into a log nobody reads, and the
    result it produced then sits in ``results/`` looking exactly like one that was checked.
    """
    if allow:
        return
    threads = blas().get("threads")
    if threads is None:
        # No threadpoolctl, so fall back on what was requested. Absent variables mean the BLAS
        # default, which is every core.
        requested = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        unset = [name for name, value in requested.items() if value is None]
        if unset:
            raise SystemExit(
                "refusing to run: %s unset, so BLAS will use every core, and the shipped results "
                "were computed at one thread. Set them to 1, or pass --allow-threads and do not "
                "compare the output with results/." % ", ".join(sorted(unset))
            )
        threads = requested["OMP_NUM_THREADS"]
    if str(threads) != "1":
        raise SystemExit(
            "refusing to run: BLAS reports %s threads and the shipped results were computed at "
            "one. The difference reaches the fourth decimal. Set OMP_NUM_THREADS, "
            "OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS to 1, or pass "
            "--allow-threads and do not compare the output with results/." % threads
        )
