#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Can a job on a machine without git-lfs read a 133-byte pointer as if it were a cache?

The caches are in the repository as Git LFS objects. The HPC has no git-lfs, so a checkout there
holds POINTER FILES: 133 bytes of text beginning ``version https://git-lfs.github.com/spec/v1``.
``np.load`` on one raises, but it raises somewhere deep and late, and the interesting question is
not whether it eventually fails. It is whether anything can get far enough to produce a NUMBER
from one.

Three things have to hold, and each is asserted here rather than reasoned about:

1. **Config resolves caches outside the repository.** ``Paths.cache`` comes from
   ``ACQAUDIT_CACHE`` and the cohort caches hang off it, so on the HPC they resolve into the data
   root and never into ``data/``. The repository tree is the published copy, not the read path.
2. **The digest is taken over the bytes actually opened.** ``check_cache`` hashes the files it
   finds at the path it is given, and ``check_pinned`` hashes the file at the path it is given.
   Neither consults a stored value about a file it did not read, so a pointer cannot match.
3. **A pointer therefore fails loudly.** Pointed at a directory of pointer files, ``check_cache``
   must raise before any caller sees an array.

Point 3 is the one worth testing rather than asserting, because "it would obviously fail" is what
was said about ten untrained counterparts that were the pretrained encoder.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa

POINTER = (b"version https://git-lfs.github.com/spec/v1\n"
           b"oid sha256:67be4ade00f3048a8721ee7ea19255ee7b8660814641438e3fa96191ec1cec35\n"
           b"size 50790528\n")
"""A real pointer, copied from this repository's own E_ResNet50.npy entry."""


def is_pointer(path: Path) -> bool:
    with open(path, "rb") as handle:
        return handle.read(40).startswith(b"version https://git-lfs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="checks/reports/no_pointer_reads.json")
    args = ap.parse_args()

    from representation_analysis.config import (Config, MANIFEST, check_cache, check_pinned,
                                                cohort_cache_digest)

    config = Config()
    check = Equivalence("no_pointer_reads", {"manifest": str(MANIFEST)})
    repository = Path(__file__).resolve().parents[1]

    # ---- 1. where a cache actually resolves ---------------------------------------------------
    # AFRICAN_PLANES is the released name; the retired config table keyed it "AFRICAN".
    for cohort in ("FETAL_PLANES", "AFRICAN_PLANES", "UCL"):
        root = config.paths.cohort_cache(cohort)
        inside = repository in root.resolve().parents or root.resolve() == repository
        print("%-14s resolves to %s" % (cohort, root))
        check.exact("%s cache resolves OUTSIDE the repository" % cohort,
                    np.array([inside]), np.array([False]))
        if not root.is_dir():
            print("   (absent on this machine, digest not taken)")
            continue
        # the bytes actually opened, printed so a log proves which file was read
        first = sorted(root.glob("E_*.npy"))[0]
        with open(first, "rb") as handle:
            head = handle.read(8)
        own = hashlib.md5(first.read_bytes()).hexdigest()
        print("   opened %s" % first)
        print("   first 8 bytes %r  (a .npy starts \\x93NUMPY; a pointer starts 'version ')"
              % head)
        print("   md5 of the bytes opened %s" % own)
        check.exact("%s: the file opened is a real .npy, not a pointer" % cohort,
                    np.array([head[:6]]), np.array([b"\x93NUMPY"]))
        check.exact("%s: the file opened is not an LFS pointer" % cohort,
                    np.array([is_pointer(first)]), np.array([False]))
        digest = check_cache(root)
        print("   directory digest %s, pinned %s" % (digest, cohort_cache_digest(root.name)))
        check.exact("%s: digest over the opened bytes matches the pin" % cohort,
                    np.array([digest]), np.array([cohort_cache_digest(root.name)]))

    # ---- 2. the repository copy, whatever state it is in --------------------------------------
    # Reported rather than required: on media-server these are real files, on the HPC they are
    # pointers, and BOTH are correct. What must not happen is a job reading them either way.
    repo_cache = repository / "data" / "FETAL_PLANES" / "no-text"
    present = sorted(repo_cache.glob("E_*.npy")) if repo_cache.is_dir() else []
    pointers = [p for p in present if is_pointer(p)]
    print("\nrepository copy: %d files, %d of them pointers" % (len(present), len(pointers)))
    check.exact("the repository copy is never the resolved cache",
                np.array([config.paths.cohort_cache("FETAL_PLANES").resolve() ==
                          repo_cache.resolve()]), np.array([False]))

    # ---- 3. a pointer must fail loudly --------------------------------------------------------
    with tempfile.TemporaryDirectory() as temporary:
        fake = Path(temporary) / "fp_emb_notext"
        fake.mkdir()
        for name in ("E_ResNet50.npy", "E_Sup-ViT-B.npy"):
            (fake / name).write_bytes(POINTER)
        refused = False
        try:
            check_cache(fake)
        except ValueError:
            refused = True
        check.exact("check_cache REFUSES a directory of pointer files",
                    np.array([refused]), np.array([True]))

        loud = False
        try:
            np.load(fake / "E_ResNet50.npy")
        except Exception:
            loud = True
        check.exact("np.load on a pointer raises rather than returning something",
                    np.array([loud]), np.array([True]))

        pinned = Path(temporary) / "cv_distances.json"
        pinned.write_bytes(POINTER)
        refused = False
        try:
            check_pinned(pinned)
        except ValueError:
            refused = True
        check.exact("check_pinned REFUSES a pointer in place of the canonical input",
                    np.array([refused]), np.array([True]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
