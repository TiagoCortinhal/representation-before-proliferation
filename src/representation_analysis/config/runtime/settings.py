# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""One place for every constant and every path the analyses resolve."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from ..manifest import (
    COHORT_CACHE_MANIFESTS_DOC,
    MANIFEST,
    PINNED_INPUTS_DOC,
    cache_manifest,
    check_cache,
    check_pinned,
    cohort_cache_digest,
    manifest,
    manifest_entry,
    pinned_md5,
    refused_caches,
)

DATA_VARIABLE = "ACQAUDIT_DATA"
CACHE_VARIABLE = "ACQAUDIT_CACHE"
RESULTS_VARIABLE = "REFACTOR_RESULTS"
FRAMES_VARIABLE = "ACQAUDIT_FRAMES"

RAW_FETAL_PLANES_CACHE = "fp_emb"
"""The unmasked cache, by name, for the one arm that needs it. Never a default."""

CATCH_ALL = "Other"
"""``US_Machine == "Other"`` is a bucket, not a device. Probes drop it."""


def required_path(
    variable: str, default: str | None = None, must_exist: bool = True
) -> Path:
    """Return an absolute path from an environment variable."""
    raw = os.environ.get(variable, default)
    if not raw or not str(raw).strip():
        raise SystemExit(
            "%s is not set. It must be an ABSOLUTE path to an existing directory; "
            "a relative default would resolve against whichever working directory "
            "a caller was launched from." % variable
        )
    path = Path(raw)
    if not path.is_absolute():
        raise SystemExit(
            "%s is %r, which is not an absolute path. Resolving relative paths "
            "means two scripts run from different directories read different data, "
            "so set it to a full path." % (variable, str(raw))
        )
    if must_exist and not path.exists():
        raise SystemExit(
            "%s is %s, which does not exist on this machine." % (variable, path)
        )
    return path


def row_set(logical: str, root=None) -> Path:
    """The path to a row set, by LOGICAL name, verified against the manifest."""
    record = manifest().get("row_sets", {}).get(logical)
    if record is None:
        raise KeyError(
            "%r is not a row set in %s; known: %s"
            % (logical, MANIFEST, sorted(manifest().get("row_sets", {})))
        )
    if record.get("status") != "current":
        raise ValueError(
            "the %r row set is %s: %s. Name a current set instead."
            % (logical, record["status"], record.get("what", ""))
        )
    if root:
        path = Path(root) / record["file"]
    else:
        candidates = [
            MANIFEST.parent / "masks" / record["file"],
            MANIFEST.parent / "masks" / "controls" / record["file"],
            MANIFEST.parent.parent / record["path"],
        ]
        path = next((c for c in candidates if c.exists()), candidates[-1])
    if not path.exists():
        raise FileNotFoundError(
            "%s names %s, which is not on this machine" % (MANIFEST, path)
        )
    check_pinned(path, record["md5"])
    return path


def row_set_record(logical: str) -> dict:
    """A row set's manifest record, for a result file to quote."""
    return dict(manifest().get("row_sets", {}).get(logical) or {})


@dataclass(frozen=True)
class Paths:
    """Where data, caches and this tree's own results live."""

    data: Path = field(default_factory=lambda: required_path(DATA_VARIABLE))
    cache: Path = field(default_factory=lambda: required_path(CACHE_VARIABLE))
    results: Path = field(
        default_factory=lambda: Path(
            os.environ.get(RESULTS_VARIABLE, "results_refactor")
        )
    )
    frames: Path | None = field(
        default_factory=lambda: (
            required_path(FRAMES_VARIABLE)
            if str(os.environ.get(FRAMES_VARIABLE, "")).strip()
            else None
        )
    )

    def cohort_root(self, cohort: str) -> Path:
        """One cohort's released files, from the cohort class that reads them."""
        from ...cohorts.base import datasets

        return self.data / datasets.get(cohort).directory

    def local_frame(self, stored: str | Path) -> Path:
        """Where to read this frame on this machine."""
        if self.frames is None:
            return Path(stored)
        candidate = self.frames / Path(stored).name
        if not candidate.exists():
            raise FileNotFoundError(
                "%s names a local frame root but %s is not in it (stored as %s)"
                % (FRAMES_VARIABLE, candidate.name, stored)
            )
        return candidate

    def local_frames(self, stored) -> dict:
        """Resolve a whole frame list locally after proving basenames are unique."""
        stored = [str(p) for p in stored]
        if self.frames is None:
            return {path: Path(path) for path in stored}

        seen: dict = {}
        for path in stored:
            seen.setdefault(Path(path).name, []).append(path)
        collisions = {
            name: paths for name, paths in seen.items() if len(paths) > 1
        }
        if collisions:
            name, paths = next(iter(collisions.items()))
            raise ValueError(
                "%d basenames occur more than once in the frame list, so resolving "
                "frames by basename would map two rows onto one file: %s appears "
                "as %s. Resolution by basename is unsafe for this cohort."
                % (len(collisions), name, " and ".join(paths[:2]))
            )

        on_disk: dict = {}
        for candidate in self.frames.rglob("*"):
            if candidate.is_file():
                on_disk.setdefault(candidate.name, []).append(candidate)
        ambiguous = {
            name: found
            for name, found in on_disk.items()
            if len(found) > 1 and name in seen
        }
        if ambiguous:
            name, found = next(iter(ambiguous.items()))
            raise ValueError(
                "%d frames occur more than once under %s=%s, so which copy is read "
                "is not determined: %s is at %s. Point the variable at one copy."
                % (
                    len(ambiguous),
                    FRAMES_VARIABLE,
                    self.frames,
                    name,
                    " and ".join(str(p) for p in found[:2]),
                )
            )

        return {path: self.local_frame(path) for path in stored}

    def cohort_cache(self, cohort: str) -> Path:
        """A cohort's TEXT-FILLED cache, used for published numbers."""
        from ...cohorts.base import datasets

        name = datasets.get(cohort).cache
        for candidate in [
            self.cache / "embeddings" / "pooled" / name,
            self.cache / "embeddings" / name,
            self.cache / name,
        ]:
            if candidate.exists():
                return candidate
        return self.cache / "embeddings" / "pooled" / name

    def cohort_cache_v2(self, cohort: str = "FETAL_PLANES") -> Path:
        """Return the v2 pooled embedding cache for ``cohort``."""
        u = cohort.upper()
        if u in ("FETAL_PLANES", "FP"):
            names = ("fp_emb_v2", "fp_emb")
        elif u == "UCL":
            names = ("ucl_emb_v2",)
        elif u in ("AFRICAN", "AFRICAN_PLANES"):
            names = ("afr_emb",)
        elif u == "HC18":
            names = ("hc18_emb_v2", "hc18_emb")
        else:
            return self.cohort_cache(cohort)
        for name in names:
            for base in (
                self.cache / "embeddings" / "pooled",
                self.cache / "embeddings",
                self.cache,
            ):
                cand = base / name
                if cand.exists():
                    return cand
        return self.cache / "embeddings" / "pooled" / names[0]

    def resnet_series_cache(self, recipe: str = "a1") -> Path:
        """Return the ResNet depth-series pooled embedding cache."""
        name = (
            "fp_emb_v2_resnet_a1"
            if recipe == "a1"
            else "fp_emb_v2_resnetseries"
        )
        for base in (
            self.cache / "embeddings" / "pooled",
            self.cache / "embeddings",
            self.cache,
        ):
            cand = base / name
            if cand.exists():
                return cand
        return self.cache / "embeddings" / "pooled" / name

    def dense_cache(self, cohort: str = "FETAL_PLANES", v2: bool = True) -> Path:
        """Return the dense feature map directory for ``cohort``."""
        u = cohort.upper()
        if u == "HC18":
            names = ("dense_hc18_v2", "dense_hc18") if v2 else ("dense_hc18",)
        elif v2:
            names = ("dense_full_v2", "dense_full")
        else:
            names = ("dense_full",)
        for name in names:
            for base in (self.cache / "embeddings" / "dense", self.cache):
                cand = base / name
                if cand.exists():
                    return cand
        return self.cache / "embeddings" / "dense" / names[0]

    def frame_lists_root(self) -> Path:
        """Return the frame lists directory under data/metadata/frame_lists."""
        for cand in (
            self.data / "metadata" / "frame_lists",
            self.data / "frame_lists",
        ):
            if cand.exists():
                return cand
        return self.data / "metadata" / "frame_lists"

    def spaces_root(self) -> Path:
        """Return the saved PCA spaces directory under cache/spaces."""
        return self.cache / "spaces"

    def result(self, name: str) -> Path:
        """A result of the original tree."""
        return self.cache / name

    def refactor_result(self, module: str, name: str) -> Path:
        """Where this tree writes. The gate reads only below here."""
        return self.results / module / name

    def label(self, cache: Path | str) -> str:
        """A cache's directory name, so a result records which input produced it."""
        return PurePath(str(cache)).name

    def describe(self) -> dict:
        return {
            DATA_VARIABLE: str(self.data),
            CACHE_VARIABLE: str(self.cache),
            RESULTS_VARIABLE: str(self.results),
            FRAMES_VARIABLE: str(self.frames) if self.frames else None,
            "frames_rebased": self.frames is not None,
            "FETAL_PLANES_cache": str(self.cohort_cache("FETAL_PLANES")),
        }


ALLOWED_HOSTS: tuple[str, ...] = ()
HOST_VARIABLE = "ACQAUDIT_ALLOW_HOST"


def host_allowed(hostname: str | None = None) -> bool:
    """True for any host; host checking is disabled in release."""
    return True


def require_allowed_host(hostname: str | None = None) -> str:
    """Return the hostname without restriction."""
    import socket

    return socket.gethostname()


@dataclass(frozen=True)
class Probes:
    """Probe, cohort and resampling constants for published numbers."""

    width: int = 150
    folds: int = 5
    logistic_c: float = 0.1
    max_iter: int = 2000
    ridge_alpha: float = 10.0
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
        """Deterministic interleave ``unique[i::5]``, not a shuffle."""
        return [
            unique_patients[index :: self.folds] for index in range(self.folds)
        ]


@dataclass(frozen=True)
class Config:
    """Everything a stage needs to resolve inputs and record what it did."""

    paths: Paths = field(default_factory=Paths)
    probes: Probes = field(default_factory=Probes)
    threads: int = 1

    def with_probes(self, **overrides) -> "Config":
        """A copy whose probe constants differ in the named fields only."""
        known = {f.name for f in dataclasses.fields(Probes)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise TypeError(
                "Probes has no field %s; one of %s"
                % (", ".join(unknown), sorted(known))
            )
        return dataclasses.replace(
            self, probes=dataclasses.replace(self.probes, **overrides)
        )

    def machine(self) -> dict:
        """Which computer produced a number."""
        import contextlib
        import io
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
                    {
                        k: v
                        for k, v in pool.items()
                        if k
                        in (
                            "user_api",
                            "internal_api",
                            "prefix",
                            "version",
                            "num_threads",
                        )
                    }
                    for pool in threadpoolctl.threadpool_info()
                ]
            except ImportError:
                blas["threadpools"] = "threadpoolctl absent"
        except Exception as why:
            blas["numpy_config"] = "unavailable (%s)" % type(why).__name__
        return {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "processor": processor,
            "cpu_count": os.cpu_count(),
            "blas": blas,
        }

    @staticmethod
    def repository() -> dict:
        """Which checkout produced this result, and whether it was committed."""
        import subprocess

        def ask(*arguments, strip=True):
            try:
                done = subprocess.run(
                    ["git", *arguments],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=True,
                )
                return done.stdout.strip() if strip else done.stdout
            except Exception as why:
                return "unavailable (%s)" % type(why).__name__

        lines = [
            line
            for line in ask(
                "status", "--porcelain", strip=False
            ).splitlines()
            if line.strip()
        ]
        tracked = [line for line in lines if not line.startswith("??")]
        return {
            "worktree": ask("rev-parse", "--show-toplevel"),
            "branch": ask("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": ask("rev-parse", "HEAD"),
            "is_linked_worktree": ask("rev-parse", "--git-common-dir")
            != ask("rev-parse", "--git-dir"),
            "dirty_tracked": len(tracked),
            "dirty_tracked_files": [line[3:] for line in tracked][:20],
            "untracked": len(lines) - len(tracked),
            "clean_source": not tracked,
        }

    @staticmethod
    def require_clean_source() -> dict:
        """Refuse to start when a tracked file is modified, and say which."""
        state = Config.repository()
        if state.get("dirty_tracked"):
            raise SystemExit(
                "refusing to run: %d tracked file(s) modified in %s on %s, "
                "so the commit this run would record (%s) is not the code "
                "that would run. Commit or discard first:\n  %s"
                % (
                    state["dirty_tracked"],
                    state["worktree"],
                    state["branch"],
                    str(state["commit"])[:12],
                    "\n  ".join(state["dirty_tracked_files"]),
                )
            )
        return state

    def provenance(self) -> dict:
        """What a result file must carry to be comparable with another."""
        import platform
        import sys

        versions = {}
        for name in (
            "numpy",
            "scipy",
            "sklearn",
            "torch",
            "timm",
            "transformers",
            "open_clip",
            "einops",
            "diffusers",
            "huggingface_hub",
            "safetensors",
            "matplotlib",
            "PIL",
        ):
            try:
                module = __import__(name)
                found = getattr(module, "__version__", None)
                if found is None:
                    from importlib import metadata

                    for candidate in (
                        name,
                        name.replace("_", "-"),
                        name + "_torch",
                    ):
                        try:
                            found = metadata.version(candidate)
                            break
                        except Exception:
                            continue
                versions[name] = found or "unknown"
                versions["%s.__file__" % name] = getattr(
                    module, "__file__", "unknown"
                )
            except Exception as why:
                versions[name] = "absent (%s)" % type(why).__name__
        return {
            "python": sys.version,
            "platform": platform.platform(),
            "executable": sys.executable,
            "sys_path": list(sys.path),
            "packages": versions,
            "threads": self.threads,
            "repository": self.repository(),
            "machine": self.machine(),
            "accelerator": self.accelerator(),
            "paths": self.paths.describe(),
            "probes": {
                k: getattr(self.probes, k)
                for k in (
                    "width",
                    "folds",
                    "logistic_c",
                    "max_iter",
                    "jackknife_groups",
                    "half_samples",
                    "seed",
                )
            },
        }

    @staticmethod
    def pin_determinism() -> dict:
        """Turn off every source of cross-GPU drift, returning what was set."""
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass
        return {
            "requested": "strict",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": False,
            "matmul_allow_tf32": False,
            "float32_matmul_precision": "highest",
        }

    @staticmethod
    def accelerator() -> dict:
        """The GPU, its driver and the cuDNN setting deciding kernels."""
        out: dict = {}
        try:
            import torch
        except Exception as why:
            return {"torch": "absent (%s)" % type(why).__name__}
        out["torch_cuda_version"] = torch.version.cuda
        out["cuda_available"] = bool(torch.cuda.is_available())
        out["cudnn_enabled"] = bool(torch.backends.cudnn.enabled)
        out["cudnn_version"] = torch.backends.cudnn.version()
        out["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        out["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        out["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        out["matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            out["float32_matmul_precision"] = str(
                torch.get_float32_matmul_precision()
            )
        except Exception:
            out["float32_matmul_precision"] = "unavailable"
        if torch.cuda.is_available():
            out["arch_list"] = list(torch.cuda.get_arch_list())
            out["devices"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                    "total_memory_bytes": int(
                        torch.cuda.get_device_properties(index).total_memory
                    ),
                }
                for index in range(torch.cuda.device_count())
            ]
        try:
            import subprocess

            out["driver_version"] = (
                subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=True,
                )
                .stdout.split("\n")[0]
                .strip()
            )
        except Exception as why:
            out["driver_version"] = "unavailable (%s)" % type(why).__name__
        try:
            import numpy as _np

            config_text = getattr(_np, "show_config", None)
            out["blas"] = (
                _np.__config__.blas_opt_info.get("libraries")
                if hasattr(_np, "__config__")
                and hasattr(_np.__config__, "blas_opt_info")
                else None
            )
            if out["blas"] is None and config_text is not None:
                out["blas"] = "see numpy.show_config()"
        except Exception as why:
            out["blas"] = "unavailable (%s)" % type(why).__name__
        return out

    def apply_threads(self) -> None:
        """Pin every BLAS implementation before numpy is used for real work."""
        for variable in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[variable] = str(self.threads)


def _thread_pools() -> tuple[list[dict], str | None]:
    """Query active BLAS/OpenMP thread pools at runtime via threadpoolctl."""
    try:
        from threadpoolctl import threadpool_info

        return [
            {
                "user_api": p.get("user_api"),
                "internal_api": p.get("internal_api"),
                "version": p.get("version"),
                "num_threads": p.get("num_threads"),
                "architecture": p.get("architecture"),
            }
            for p in threadpool_info()
        ], None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def realised_threads() -> dict:
    """Capture realised thread pool state and environment variables at write time."""
    pools, err = _thread_pools()
    return {
        "method": "threadpoolctl.threadpool_info() when the record is written",
        "pools": pools,
        "error": err,
        "environment_at_write": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def thread_pool_value(env_key: str, *, as_int: bool = False) -> int | str | None:
    """Return the active thread count for ``env_key`` from threadpoolctl."""
    pools, _ = _thread_pools()
    u = env_key.upper()
    if "OPENBLAS" in u:
        cand = [p["num_threads"] for p in pools if p.get("internal_api") == "openblas"]
        if not cand:
            cand = [p["num_threads"] for p in pools if p.get("user_api") == "blas"]
    elif "MKL" in u:
        cand = [p["num_threads"] for p in pools if p.get("internal_api") == "mkl"]
    else:
        cand = [p["num_threads"] for p in pools if p.get("user_api") == "openmp"]
        if not cand:
            cand = [p["num_threads"] for p in pools if p.get("user_api") == "blas"]
    cand = [int(n) for n in cand if n is not None]
    if cand:
        val = max(cand)
        return int(val) if as_int else str(val)
    raw = os.environ.get(env_key)
    if as_int:
        return int(raw) if raw and str(raw).isdigit() else None
    return raw


class RuntimeThreadInspector:
    """Reads realised BLAS and OpenMP thread pool counts at record write time."""

    @staticmethod
    def realised() -> dict:
        """Return the realised thread pool dictionary."""
        return realised_threads()

    @staticmethod
    def value(env_key: str, *, as_int: bool = False) -> int | str | None:
        """Return the active thread count corresponding to ``env_key``."""
        return thread_pool_value(env_key, as_int=as_int)
