# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""One place for every constant and every path the analyses resolve.

Before this, the same numbers were declared in each script that needed them: the probe's ``C``,
the five-fold interleave, the jackknife group count, the catch-all machine name, the component
width. Scripts drifted. ``CATCH_ALL = "Other"`` was declared five times, and ``restricted``
existed twice with different defaults. Where a value differed between two scripts there was no
way to tell which was intended, so the values here are the ones the released results were
computed with, and a different value is a new result rather than a tidier spelling.

Three things live here:

:class:`Paths`      the two roots and the cohort directories under them
:class:`Probes`     the probe and resampling constants
:class:`Config`     the two above plus the thread count, carrying the provenance of a run

The thread count is a constant because it is not free. The release results were computed under a
fixed BLAS thread count, and the count changes low-order digits of anything that reduces over a
large matrix; it is recorded per result rather than assumed.
"""

from __future__ import annotations

import os
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path, PurePath

DATA_VARIABLE = "ACQAUDIT_DATA"
CACHE_VARIABLE = "ACQAUDIT_CACHE"
RESULTS_VARIABLE = "REFACTOR_RESULTS"
FRAMES_VARIABLE = "ACQAUDIT_FRAMES"

RAW_FETAL_PLANES_CACHE = "fp_emb"
"""The unmasked cache, by name, for the one arm that needs it. Never a default."""

CATCH_ALL = "Other"
"""``US_Machine == "Other"`` is a bucket, not a device. Probes drop it; counts may keep it."""

MANIFEST = Path(__file__).resolve().parents[3] / "data" / "MANIFEST.json"
"""The one place a path or a digest is written down.

``parents[3]`` counts out of ``src/representation_analysis/config/`` to the repository root, and
the index moved with this module: it was ``parents[2]`` while this file sat at the package root.
Counting parents is fragile in exactly this way, and it failed silently at first -- resolving to
``src/data/MANIFEST.json``, which does not exist, so every digest lookup raised FileNotFoundError
rather than reading the wrong file.

Every digest in this module used to be a literal here, and a literal is a statement about what
somebody believed when they last edited the file. Two of the three cohort cache names WERE wrong
for exactly that reason. The manifest is generated from the files themselves and records, per
file, the md5, the size, the shape, the dtype, the commit that produced it, the machine, the date
and whether it is current or superseded; this module reads it and holds no second copy."""

_MANIFEST_CACHE: dict = {}


def manifest() -> dict:
    """The parsed manifest, read once per process."""
    import json

    if not _MANIFEST_CACHE:
        _MANIFEST_CACHE.update(json.loads(MANIFEST.read_text()))
    return _MANIFEST_CACHE


def manifest_entry(name: str) -> dict:
    """One file's record, found by its repository path or by its bare filename.

    By filename as well as by path because three files are called ``cv_distances.json`` and the
    point of looking one up is to find out WHICH; a bare name that matches more than one current
    entry is an error rather than a first match.
    """
    files = manifest()["files"]
    if name in files:
        return files[name]
    hits = {k: v for k, v in files.items()
            if PurePath(k).name == PurePath(name).name and v.get("status") == "current"}
    if not hits:
        raise KeyError("%s is not in %s; add it rather than hard-coding its digest"
                       % (name, MANIFEST))
    if len(hits) > 1:
        raise KeyError("%s matches %d current manifest entries (%s); ask for the full repository "
                       "path, since telling them apart is the whole point"
                       % (name, len(hits), ", ".join(sorted(hits))))
    return next(iter(hits.values()))


def pinned_md5(name: str) -> str:
    """A pinned input's md5, out of the manifest."""
    return manifest_entry(name)["md5"]


PINNED_INPUTS_DOC = """Inputs identified by their FULL md5, not by name and not by a prefix.

Three files are called ``cv_distances.json``. ``061d10da9cb2f6f15d1f6234fa4a9fbc`` carries
``n_splits = 20`` and is the one every published RSA number comes from;
``950a9464...`` is a second run with the same splits and the same seed but different values, and
it is the copy that sits inside the package directory of ``isbi_repro``; ``240ce605...`` is the
superseded 5 x 10 construction. A prefix would have been enough to tell these three apart today
and is the wrong thing to check: a prefix match is a statement about eight characters, and the
whole point of pinning an input is that the file is exactly the one the numbers came from.
"""


def check_pinned(path, expected: str | None = None) -> str:
    """Return a pinned input's md5, raising if it is not the file that was pinned."""
    import hashlib

    path = Path(path)
    expected = expected or pinned_md5(path.name)
    state = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            state.update(block)
    found = state.hexdigest()
    if found != expected:
        raise ValueError("%s has md5 %s; the pinned input is %s. Three files share this name and "
                         "two of them carry different numbers, so this is not a warning."
                         % (path, found, expected))
    return found


@dataclass(frozen=True)
class Paths:
    """Where the data, the caches and this tree's own results live."""

    data: Path = field(default_factory=lambda: required_path(DATA_VARIABLE))
    cache: Path = field(default_factory=lambda: required_path(CACHE_VARIABLE))
    results: Path = field(
        default_factory=lambda: Path(os.environ.get(RESULTS_VARIABLE, "results_refactor")))
    frames: Path | None = field(default_factory=lambda: (
        required_path(FRAMES_VARIABLE) if str(os.environ.get(FRAMES_VARIABLE, "")).strip()
        else None))
    """Where the raw frames are on THIS machine, when that is not where they were built.

    ``frames.npz`` records absolute paths on the machine the cohort was built on, and the mask
    store is keyed by those paths. On a second machine the same frames exist at a different
    prefix, which is the case ``FrameSource.frame``'s ``key`` argument was written for: read the
    bytes locally, keep the original path as the identity. This field supplies the first half of
    that, so a run on another host needs no edit to a cache and no rewriting of the frame list.

    Unset means the stored paths are read as they are, which is correct on the machine that built
    them.
    """

    def cohort_root(self, cohort: str) -> Path:
        """One cohort's released files, from the cohort class that reads them.

        Deferred import: ``cohorts`` reaches back into this module, and resolving a path is not
        worth a circular import at module scope. The two frozen tables this replaces are in
        ``superseded/config_cohort_tables/`` with the five values they had wrong.
        """
        from ..cohorts.base import datasets

        return self.data / datasets.get(cohort).directory

    def local_frame(self, stored: str | Path) -> Path:
        """Where to read this frame on this machine, given the path the frame list records.

        Resolved by basename under :attr:`frames`, because only the directory differs between a
        copy and the original; the row order and the frame identity still come from the stored
        list. A missing file raises here rather than at ``Image.open`` several frames later, since
        a half-copied dataset is otherwise reported as a decode error on an arbitrary frame.
        """
        if self.frames is None:
            return Path(stored)
        candidate = self.frames / Path(stored).name
        if not candidate.exists():
            raise FileNotFoundError(
                "%s names a local frame root but %s is not in it (stored as %s)"
                % (FRAMES_VARIABLE, candidate.name, stored))
        return candidate

    def local_frames(self, stored) -> dict:
        """Resolve a whole frame list locally, after proving the basenames can carry the mapping.

        :meth:`local_frame` keys on the basename, which is only safe while basenames are unique on
        both sides. Two frames sharing one basename would silently collapse onto a single file:
        two cohort rows would then embed the same image, the mask store would still key each row
        to its own mask, and nothing downstream could detect it -- the cache would have the right
        shape, the right row order and the wrong pixels for one of the two.

        So the uniqueness is asserted rather than assumed, once per run, on both collections. The
        frame root is walked recursively: resolution itself is not recursive, but a root holding
        the same frame twice under different subdirectories means the operator pointed at an
        ambiguous tree, and which copy is read then depends on nothing a result records.
        """
        stored = [str(p) for p in stored]
        if self.frames is None:
            return {path: Path(path) for path in stored}

        seen: dict = {}
        for path in stored:
            seen.setdefault(Path(path).name, []).append(path)
        collisions = {name: paths for name, paths in seen.items() if len(paths) > 1}
        if collisions:
            name, paths = next(iter(collisions.items()))
            raise ValueError(
                "%d basenames occur more than once in the frame list, so resolving frames by "
                "basename would map two rows onto one file: %s appears as %s. Resolution by "
                "basename is unsafe for this cohort."
                % (len(collisions), name, " and ".join(paths[:2])))

        on_disk: dict = {}
        for candidate in self.frames.rglob("*"):
            if candidate.is_file():
                on_disk.setdefault(candidate.name, []).append(candidate)
        ambiguous = {name: found for name, found in on_disk.items()
                     if len(found) > 1 and name in seen}
        if ambiguous:
            name, found = next(iter(ambiguous.items()))
            raise ValueError(
                "%d frames occur more than once under %s=%s, so which copy is read is not "
                "determined: %s is at %s. Point the variable at one copy."
                % (len(ambiguous), FRAMES_VARIABLE, self.frames, name,
                   " and ".join(str(p) for p in found[:2])))

        return {path: self.local_frame(path) for path in stored}

    def cohort_cache(self, cohort: str) -> Path:
        """A cohort's TEXT-FILLED cache, which is what every published number used.

        The directory name comes from the cohort class and is gated against the manifest's
        ``caches`` record by ``checks/check_cohort_metadata.py``. One resolver now, where there
        were three: this method, ``paths.cohort_cache`` and ``external.EXTERNAL_CACHES``, which
        disagreed about UCL.
        """
        from ..cohorts.base import datasets

        return self.cache / datasets.get(cohort).cache

    def result(self, name: str) -> Path:
        """A result of the ORIGINAL tree. Reading one of these never counts towards the gate."""
        return self.cache / name

    def refactor_result(self, module: str, name: str) -> Path:
        """Where this tree writes. The gate reads only below here."""
        return self.results / module / name

    def label(self, cache: Path | str) -> str:
        """A cache's own directory name, so a result records which input produced it.

        ``PurePath`` because this is a name for a record: a result file read on another machine
        still has to say which cache produced it, and that path may not exist there.
        """
        return PurePath(str(cache)).name

    def describe(self) -> dict:
        return {DATA_VARIABLE: str(self.data), CACHE_VARIABLE: str(self.cache),
                RESULTS_VARIABLE: str(self.results),
                # Recorded even when unset: "the frames were read where the frame list says" and
                # "the frames were read from a copy" are different provenance, and a cache that
                # does not say which is indistinguishable from one that was never rebased.
                FRAMES_VARIABLE: str(self.frames) if self.frames else None,
                "frames_rebased": self.frames is not None,
                "FETAL_PLANES_cache": str(self.cohort_cache("FETAL_PLANES"))}


ALLOWED_HOSTS = (
    r"^hpc-node\d+$",
    r"^hpc-gpu\d+$",
    r"^hpc-fat\d+$",
    r"^gpu-server$",
)
r"""Hostnames this package may run on, as full-match patterns.

Everything else is refused, including by omission. An allowlist rather than a blocklist because
a blocklist is a list of the machines somebody already thought of, and the machine that matters
is the next one.

What is deliberately NOT here:

* ``media-server``. The rule is that it does git and file copies and nothing else, and I broke it
  six times today while believing I was following it: every ``rf_run.sh`` invocation ran Python
  that loaded caches, built PCA spaces and fitted probes. Six figures quoted in VERIFICATION.md
  came from those runs. A rule I have to remember is a rule I will break again, so it is enforced
  here instead;
* the HPC login nodes. A login node submits, monitors, reads text and copies files. Nothing
  that imports this package belongs there, and ``^hpc-node\d+$`` does not match a login
  node's hostname precisely so that it cannot be reached by a pattern meant for compute nodes.

``gpu-server`` is the K80 host, which owns Task 1.
"""

HOST_VARIABLE = "ACQAUDIT_ALLOW_HOST"
"""Names one extra host, for a machine added after this list was written.

It takes a HOSTNAME, not a boolean, so setting it is a statement about which machine is being
allowed and shows up in the provenance. ``ACQAUDIT_ALLOW_HOST=1`` does not work and is not meant
to: a flag that means "whatever this is, allow it" is the thing an allowlist exists to prevent.
"""


def host_allowed(hostname: str | None = None) -> bool:
    """Whether this package may run on ``hostname`` (this machine's, by default).

    ``None`` means "not supplied, ask the machine". An empty or whitespace-only string means
    "supplied, and empty", which is REFUSED rather than resolved. The two were the same thing
    until 28 October: ``(hostname or socket.gethostname())`` reads ``""`` as absent, so
    ``require_allowed_host("")`` returned the real hostname and **approved** on every host this
    package is allowed to run on. That is the unexpanded-shell-variable shape ``required_path``
    exists to refuse, sitting inside the guard itself.

    Two faults, and they mask each other, so both are fixed together. The empty case is refused
    BEFORE the ``ACQAUDIT_ALLOW_HOST`` comparison, and that comparison now requires a non-empty
    value. Removing the fallback alone makes the guard strictly WORSE: with the hostname genuinely
    ``""`` and the variable unset, the membership test becomes ``"" in ("", "")`` and approves on
    EVERY host, refused ones included. Measured on media-server before this was written rather
    than reasoned about -- the obvious one-line fix returned True where the current code returns
    False.
    """
    import re
    import socket

    if hostname is None:
        hostname = socket.gethostname()
    hostname = (hostname or "").strip()
    if not hostname:
        return False
    short = hostname.split(".")[0]
    allowed_by_variable = os.environ.get(HOST_VARIABLE, "").strip()
    if allowed_by_variable and allowed_by_variable in (hostname, short):
        return True
    return any(re.match(pattern, short) for pattern in ALLOWED_HOSTS)


def require_allowed_host(hostname: str | None = None) -> str:
    """Return the hostname, or refuse to run here and say why."""
    import socket

    if hostname is None:
        hostname = socket.gethostname()
    hostname = (hostname or "").strip()
    if not hostname:
        raise SystemExit(
            "refusing to run: the hostname is empty. That is not a machine name, it is almost "
            "always a shell variable that never expanded inside a nested quoted command. Pass a "
            "hostname, or pass nothing at all to use this machine's.")
    if host_allowed(hostname):
        return hostname
    raise SystemExit(
        "refusing to run on %r. This package runs on HPC compute nodes and the K80 host only; "
        "media-server does git and file copies, and the login node submits and monitors. "
        "Allowed: %s. To add a machine, set %s to its hostname."
        % (hostname, ", ".join(ALLOWED_HOSTS), HOST_VARIABLE))


def required_path(variable: str, default: str | None = None, must_exist: bool = True) -> Path:
    """One required path variable, or an error that names it.

    Three ways a path variable goes wrong, and all three used to pass:

    * **unset**, so the default applies. A default like ``"data"`` is RELATIVE, which means the
      run reads whatever happens to sit beside the working directory;
    * **set to the empty string**, which is what a shell does when a variable in a nested quoted
      command never expanded. This is the one that cost three jobs: ``ACQAUDIT_DATA=""`` made
      ``paths.data`` empty, so ``fp_emb/fp_labels.npz`` resolved against the cwd and the job died
      eight seconds in with a FileNotFoundError that named a relative path and not the variable;
    * **set to a path that does not exist**, usually a stale copy or a machine that never had it.

    A relative path must never resolve against the working directory, because the same command
    then means different things from different directories and the failure is a missing file
    rather than a missing setting. So this refuses all three and says which variable to set.
    """
    raw = os.environ.get(variable)
    if raw is None:
        if default is None:
            raise SystemExit(
                "%s is not set. It must be an ABSOLUTE path to an existing directory; a relative "
                "default would resolve against the working directory, so the same command would "
                "mean different things from different places." % variable)
        raw = default
    if not str(raw).strip():
        raise SystemExit(
            "%s is set to an empty string. That is almost always a shell variable that never "
            "expanded inside a nested quoted command; it previously made paths.data empty and "
            "resolved fp_emb/fp_labels.npz against the working directory." % variable)
    path = Path(raw)
    if not path.is_absolute():
        raise SystemExit(
            "%s is %r, which is not absolute. A relative path resolves against the working "
            "directory, so set it to a full path." % (variable, str(raw)))
    if must_exist and not path.exists():
        raise SystemExit("%s is %s, which does not exist on this machine." % (variable, path))
    return path


def row_set(logical: str, root=None) -> Path:
    """The path to a row set, by LOGICAL name, with its md5 verified against the manifest.

    Row sets are the one input where a wrong file is both easy to supply and impossible to notice:
    three of them exist, they differ by 40 and 114 rows, and every one is a plain int64 array that
    loads without complaint. A cache keyed on 2,677 rows and indexed with 2,563 positions
    misaligns every row after the first difference, silently.

    So a caller names ``mask_bearing`` or ``shared_both_windows`` and gets a file whose contents
    have been checked, rather than passing a path and hoping. A superseded set raises: the
    2,717-row ``image_present`` file is still on disk, deliberately, so that work keyed to it can
    be identified, and asking for it by name has to fail rather than quietly succeed.
    """
    record = manifest().get("row_sets", {}).get(logical)
    if record is None:
        raise KeyError("%r is not a row set in %s; known: %s"
                       % (logical, MANIFEST, sorted(manifest().get("row_sets", {}))))
    if record.get("status") != "current":
        raise ValueError(
            "the %r row set is %s: %s. Name a current set instead."
            % (logical, record["status"], record.get("what", "")))
    path = Path(root) / record["file"] if root else MANIFEST.parent.parent / record["path"]
    if not path.exists():
        raise FileNotFoundError("%s names %s, which is not on this machine"
                                % (MANIFEST, path))
    found = check_pinned(path, record["md5"])
    return path


def row_set_record(logical: str) -> dict:
    """A row set's manifest record, for a result file to quote."""
    return dict(manifest().get("row_sets", {}).get(logical) or {})


def cohort_cache_digest(name: str) -> str:
    """The pinned directory digest for a cache, read from the manifest.

    READ, not recomputed from the manifest's per-file md5s. Deriving it means a second
    implementation of the same hash, which is a second thing to get wrong, and the first attempt
    at deriving it disagreed with every recorded pin. One fact, written once, by the function
    that checks it.
    """
    for record in manifest().get("caches", {}).values():
        if name in (record.get("source_directory_name"), record.get("cohort")):
            if record.get("status") == "refused":
                raise ValueError(
                    "%s is the %s cache and is REFUSED, not pinned: %s"
                    % (name, record.get("condition"), record.get("note", "")))
            return record["directory_md5"]
    raise KeyError("%s has no cache record in %s; add one rather than hard-coding its digest"
                   % (name, MANIFEST))


def refused_caches() -> dict:
    """Caches recorded so they can be refused by CONTENT rather than merely by name."""
    return {k: v for k, v in manifest().get("caches", {}).items()
            if v.get("status") == "refused"}


COHORT_CACHE_MANIFESTS_DOC = """md5 over each cache's ``E_*.npy`` files, name and content in sorted order.

A directory digest rather than a single file's, because the failure being guarded against is a
cache with the right name and the wrong contents. For the record, the unmasked African cache
``afr_emb`` digests to ``d3c790cd64480b882000c53a0156c46c``, which is what a raw-cache default
would have silently supplied."""


def cache_manifest(root) -> str:
    """The digest of a cache directory, over its encoder files in sorted order."""
    import hashlib

    root = Path(root)
    state = hashlib.md5()
    for path in sorted(root.glob("E_*.npy")):
        state.update(path.name.encode())
        state.update(hashlib.md5(path.read_bytes()).digest())
    return state.hexdigest()


def check_cache(root, expected: str | None = None) -> str:
    """Return a cache's digest, refusing one that is not the pinned cache for its name."""
    root = Path(root)
    expected = expected or cohort_cache_digest(root.name)
    found = cache_manifest(root)
    if found != expected:
        raise ValueError("%s digests to %s; the pinned cache for that name is %s. A cache with "
                         "the right name and different contents is the error this check exists "
                         "for, so this is not a warning." % (root, found, expected))
    return found


@dataclass(frozen=True)
class Probes:
    """The probe, cohort and resampling constants the released results were computed with."""

    width: int = 150
    """Components after whitening. Embedding widths run 256 to 2048 and a wider embedding
    inflates every similarity, so comparisons are made on a fixed number of unit-variance
    components."""

    folds: int = 5
    logistic_c: float = 0.1
    max_iter: int = 2000

    ridge_alpha: float = 10.0
    """Penalty for the REGRESSION probe, which the biometry readouts need.

    A separate constant from ``logistic_c`` and not a tidier spelling of it: the classifier scores
    plane and scanner and the regressor scores a continuous biometric, so the two estimators differ
    by necessity. What they must NOT differ in is the protocol -- whole patients held out, the
    scaler fitted inside the fold, one configuration for every cohort -- which is what makes HC18's
    millimetre readouts comparable with UCL's at all. The value is the retired
    ``probing.GroupedRidge.penalty``.
    """
    mlp_hidden: int = 256
    mlp_alpha: float = 1e-4
    mlp_validation: float = 0.2

    scanner_classes: int = 3
    plane_classes: int = 6
    operator_classes: int = 4
    min_cell: int = 40

    jackknife_groups: int = 20
    half_samples: int = 200
    seed: int = 0

    def chance(self, classes: int) -> float:
        return 1.0 / classes

    def corrected(self, value: float, classes: int) -> float:
        """Chance-corrected accuracy: ``(a - 1/k) / (1 - 1/k)``."""
        floor = self.chance(classes)
        return (value - floor) / (1.0 - floor)

    def fold_assignment(self, unique_patients) -> list:
        """The deterministic interleave ``unique[i::5]``, not a shuffle.

        A shuffle would need its seed recorded to be reproducible and would still differ between
        numpy versions. The interleave depends only on the sorted patient list.
        """
        return [unique_patients[index::self.folds] for index in range(self.folds)]


@dataclass(frozen=True)
class Config:
    """Everything a stage needs to resolve its inputs and record what it did."""

    paths: Paths = field(default_factory=Paths)
    probes: Probes = field(default_factory=Probes)
    threads: int = 1
    """BLAS threads. One by default because the released single-thread results are the reference;
    a stage that reproduced under a different count records the count it used."""

    def __post_init__(self) -> None:
        """Refuse to start on a machine this package may not run on.

        Here rather than in a job script because a job script can be bypassed, and six times
        today it was: every ``rf_run.sh`` call ran Python on media-server. The guard belongs
        where the import happens, so that no wrapper, no shell and no habit can route around it.
        """
        require_allowed_host()

    def with_probes(self, **overrides) -> "Config":
        """A copy whose probe constants differ in the named fields only.

        An ablation that sweeps the penalty needs a probe at a value the paper did not publish,
        and the alternative to this is a probe constructor that takes its own constants. That is
        how the released code drifted: ``GroupedProbe`` carried ``penalty=0.1`` as a default
        beside a config that declared the same number, so two scripts could disagree about the
        configuration while both looked correct in isolation.

        Here the override is visible in the object every stage records, so a sweep's provenance
        says which value produced it. Unknown field names raise rather than being accepted and
        ignored, because a silently dropped ``penalty=`` would report the default's number under
        the sweep's label.
        """
        known = {f.name for f in dataclasses.fields(Probes)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise TypeError("Probes has no field %s; one of %s"
                            % (", ".join(unknown), sorted(known)))
        return dataclasses.replace(self, probes=dataclasses.replace(self.probes, **overrides))

    def machine(self) -> dict:
        """Which computer produced a number, in the detail that explains a disagreement.

        Verification runs on two machines now, media-server and the HPC, and a row that agrees on
        one and not the other is a numerical difference rather than a port error. Telling those
        apart after the fact needs the host, the CPU model and the BLAS library written down at
        the time: the same code on two CPUs can differ in the last digits through FMA
        contraction and through which kernel the BLAS dispatches for the instruction set it
        finds. Recording only the package versions, as the release did, makes that difference
        indistinguishable from a bug in the port.
        """
        import platform
        import socket

        processor = platform.processor() or platform.machine()
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    processor = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        blas = {}
        try:
            import numpy as _numpy

            # numpy 1.24 prints the old-style dict and numpy >= 1.26 prints the meson table.
            # Both go through ``show()``; capturing stdout reads either, which matters because
            # media-server's base interpreter is 1.26 and the pinned environment is 1.24.4.
            import contextlib
            import io

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                _numpy.__config__.show()
            text = buffer.getvalue()
            for marker in ("openblas", "mkl", "blis", "accelerate", "lapack"):
                if marker in text.lower():
                    blas.setdefault("libraries", []).append(marker)
            blas["raw"] = text[:2000]
            try:
                import threadpoolctl

                blas["threadpools"] = [
                    {k: v for k, v in pool.items()
                     if k in ("user_api", "internal_api", "prefix", "version", "num_threads")}
                    for pool in threadpoolctl.threadpool_info()]
            except ImportError:
                blas["threadpools"] = "threadpoolctl absent"
        except Exception as why:
            blas["numpy_config"] = "unavailable (%s)" % type(why).__name__
        return {"host": socket.gethostname(), "platform": platform.platform(),
                "processor": processor, "cpu_count": os.cpu_count(), "blas": blas}

    @staticmethod
    def repository() -> dict:
        """Which checkout produced this result, and whether its SOURCE was committed.

        Two tasks run on this host at once, each from its own linked worktree of the same
        repository, so "the commit" is not enough to say which tree a cache came from. Without the
        path, a cache written from the Task 2 tree while Task 1 code was being edited in another is
        indistinguishable from one written the other way round -- and the first caches of the
        head-only control did record a commit on the radial branch for exactly that reason.

        ``dirty_tracked`` and ``untracked`` are counted apart, and only the first is a fault. The
        extraction writes its caches INTO the tree, under ``data/``, which stays untracked until
        it is committed through LFS; a rule that refused any non-empty ``git status`` would refuse
        every run for the whole of the extraction, on account of the output it is producing. What
        must be clean is the code: a modified tracked file means the commit recorded beside a
        cache is not the code that made it.

        Read from git rather than from a constant, because a constant is the thing that goes stale
        when a worktree is moved. A failure is recorded rather than raised: a result file that
        cannot say where it came from is worse than one that says it could not find out, but
        neither is a reason to lose the run.
        """
        import subprocess

        def ask(*arguments, strip=True):
            """``strip=False`` for column-oriented output. ``--porcelain`` puts the staged status
            in column 1 and the unstaged one in column 2, so an unstaged modification begins with
            a SPACE; stripping removes it from the FIRST line only, and the ``line[3:]`` below then
            takes one character too many, so the first modified file was reported under a name that
            does not exist (``hecks/check_crosscheck.py``). Found 28 October from the check stamp,
            which copied this function. Only the reported NAME was ever wrong -- the counts, and
            therefore ``clean_source`` and the refusal it drives, were always right."""
            try:
                done = subprocess.run(["git", *arguments], capture_output=True, text=True,
                                      timeout=20, check=True)
                return done.stdout.strip() if strip else done.stdout
            except Exception as why:  # noqa: BLE001 - the failure text is the datum
                return "unavailable (%s)" % type(why).__name__

        lines = [line for line in ask("status", "--porcelain", strip=False).splitlines()
                 if line.strip()]
        tracked = [line for line in lines if not line.startswith("??")]
        return {"worktree": ask("rev-parse", "--show-toplevel"),
                "branch": ask("rev-parse", "--abbrev-ref", "HEAD"),
                "commit": ask("rev-parse", "HEAD"),
                "is_linked_worktree": ask("rev-parse", "--git-common-dir") != ask("rev-parse",
                                                                                 "--git-dir"),
                "dirty_tracked": len(tracked),
                "dirty_tracked_files": [line[3:] for line in tracked][:20],
                "untracked": len(lines) - len(tracked),
                "clean_source": not tracked}

    @staticmethod
    def require_clean_source() -> dict:
        """Refuse to start when a tracked file is modified, and say which.

        A result from uncommitted code cannot be reproduced from the hash it records, so this is
        a precondition rather than a warning. Untracked files are allowed and reported: the
        caches the run is about to write are untracked by construction.
        """
        state = Config.repository()
        if state.get("dirty_tracked"):
            raise SystemExit(
                "refusing to run: %d tracked file(s) modified in %s on %s, so the commit this run "
                "would record (%s) is not the code that would run. Commit or discard first:\n  %s"
                % (state["dirty_tracked"], state["worktree"], state["branch"],
                   str(state["commit"])[:12], "\n  ".join(state["dirty_tracked_files"])))
        return state

    def provenance(self) -> dict:
        """What a result file must carry to be comparable with another."""
        import platform
        import sys

        versions = {}
        for name in ("numpy", "scipy", "sklearn", "torch", "timm", "transformers", "open_clip",
                     "einops", "diffusers", "huggingface_hub", "safetensors", "matplotlib", "PIL"):
            try:
                module = __import__(name)
                found = getattr(module, "__version__", None)
                if found is None:
                    from importlib import metadata
                    for candidate in (name, name.replace("_", "-"), name + "_torch"):
                        try:
                            found = metadata.version(candidate)
                            break
                        except Exception:  # noqa: BLE001
                            continue
                versions[name] = found or "unknown"
                versions["%s.__file__" % name] = getattr(module, "__file__", "unknown")
            except Exception as why:  # a loader this stage does not need
                versions[name] = "absent (%s)" % type(why).__name__
        return {"python": sys.version, "platform": platform.platform(),
                "executable": sys.executable, "sys_path": list(sys.path),
                "packages": versions, "threads": self.threads,
                "repository": self.repository(),
                "machine": self.machine(), "accelerator": self.accelerator(),
                "paths": self.paths.describe(),
                "probes": {k: getattr(self.probes, k)
                           for k in ("width", "folds", "logistic_c", "max_iter",
                                     "jackknife_groups", "half_samples", "seed")}}

    @staticmethod
    def pin_determinism() -> dict:
        """Turn off every source of cross-GPU-generation drift, and return what was set.

        Four flags, and all four matter for a different reason:

        * ``cudnn.deterministic`` picks algorithms whose output does not depend on scheduling;
        * ``cudnn.benchmark`` otherwise autotunes per input shape, so the chosen kernel -- and the
          bits it produces -- can differ between two runs on the same card;
        * ``cudnn.allow_tf32`` is the convolution path Ampere and Ada have and Volta does not,
          which is the flag that made ResNet50 third stage move 36% of its values across an
          L4-to-V100S re-extraction;
        * ``cuda.matmul.allow_tf32`` is the same for matmuls. It already defaulted to False here,
          so the ViT arms were far less exposed than the CNN ones, but it is pinned rather than
          assumed.

        Returns the settings so the caller can put them in the provenance. A run that pins these
        and does not record them is no more reproducible than one that did not pin them, because
        nothing downstream can tell the two apart.
        """
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:  # noqa: BLE001 - older torch has no setter
            pass
        return {"requested": "strict",
                "cudnn_deterministic": True, "cudnn_benchmark": False,
                "cudnn_allow_tf32": False, "matmul_allow_tf32": False,
                "float32_matmul_precision": "highest"}

    @staticmethod
    def accelerator() -> dict:
        """The GPU, its driver and the cuDNN setting that decides which kernels ran.

        Not cosmetic on every host. A Tesla K80 is compute capability 3.7 and cuDNN 9 carries no
        kernels for it, so every run there must set ``torch.backends.cudnn.enabled = False`` and
        convolve through the native path instead. That changes the low-order bits of every
        convolutional embedding, which makes it part of the result rather than part of the
        machine: a cache written with cuDNN on and one written with it off are not
        interchangeable, and without this block they are indistinguishable.

        ``open_clip`` is read through ``importlib.metadata`` in :meth:`provenance` above for the
        same class of reason -- open_clip_torch 2.24 defines no ``__version__``, and recording an
        import failure for a package that imported correctly is worse than recording nothing.
        """
        out: dict = {}
        try:
            import torch
        except Exception as why:  # noqa: BLE001 - the failure text is the datum
            return {"torch": "absent (%s)" % type(why).__name__}
        out["torch_cuda_version"] = torch.version.cuda
        out["cuda_available"] = bool(torch.cuda.is_available())
        out["cudnn_enabled"] = bool(torch.backends.cudnn.enabled)
        out["cudnn_version"] = torch.backends.cudnn.version()
        out["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        out["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        # TF32 is the flag that made two caches of the same model on different GPU generations
        # disagree: Ampere and Ada take a TF32 convolution path that Volta has none for, so a map
        # extracted on an A100 and one on a V100S differ in the low-order bits with every other
        # input identical. It was not recorded, which is why the difference took a day to find.
        out["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        out["matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            out["float32_matmul_precision"] = str(torch.get_float32_matmul_precision())
        except Exception:  # noqa: BLE001 - older torch has no getter
            out["float32_matmul_precision"] = "unavailable"
        if torch.cuda.is_available():
            out["arch_list"] = list(torch.cuda.get_arch_list())
            out["devices"] = [
                {"index": index, "name": torch.cuda.get_device_name(index),
                 "capability": list(torch.cuda.get_device_capability(index)),
                 "total_memory_bytes": int(torch.cuda.get_device_properties(index).total_memory)}
                for index in range(torch.cuda.device_count())]
        try:
            import subprocess

            out["driver_version"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20, check=True
            ).stdout.split("\n")[0].strip()
        except Exception as why:  # noqa: BLE001
            out["driver_version"] = "unavailable (%s)" % type(why).__name__
        try:
            import numpy as _np

            config_text = getattr(_np, "show_config", None)
            out["blas"] = (_np.__config__.blas_opt_info.get("libraries")
                           if hasattr(_np, "__config__")
                           and hasattr(_np.__config__, "blas_opt_info") else None)
            if out["blas"] is None and config_text is not None:
                out["blas"] = "see numpy.show_config()"
        except Exception as why:  # noqa: BLE001
            out["blas"] = "unavailable (%s)" % type(why).__name__
        return out

    def apply_threads(self) -> None:
        """Pin every BLAS implementation before numpy is used for real work."""
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[variable] = str(self.threads)
