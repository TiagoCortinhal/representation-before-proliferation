# SPDX-License-Identifier: CC-BY-4.0
"""Generate DISTATIS consensus and 4-panel cohort manifold/Shepard figures.

Reads pairwise agreement records for arbitrary cohorts and produces:
  - ``consensus_distatis_<measure>.{png,pdf}`` (main text)
  - ``cohort_maps_4panel_<measure>.{png,pdf}`` (appendix, panels a-d)
  - ``cohort_shepard_4panel_<measure>.{png,pdf}`` (appendix, panels a-d)
  - ``manifold_suite_<measure>_summary.json``
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from representation_analysis.biometrics.geometry.manifold_plots import (
    CohortSpec,
    generate_manifold_suite,
)
from representation_analysis.encoders import PAPER_ENCODERS


def _parse_cohort_arg(raw: str) -> CohortSpec:
    parts = raw.split("=", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Expected slug=title=path for --cohort, got {raw!r}"
        )
    slug, title, path_str = parts
    return CohortSpec(slug=slug.strip(), title=title.strip(), path=Path(path_str))


def _default_cohorts(root: Path) -> list[CohortSpec]:
    ag_dir = root / "results" / "agreement_calibration"
    archive_scratch = (
        root.parent / "hpc_scratch_archive" / "jobs_refactor_20261114" / "scratch"
    )
    fp_bio = archive_scratch / "results_biometric_v2" / "e2_FP_BIOMETRIC_natural.json"
    hc18_notext = (
        archive_scratch / "results_hc18_pair_20261111" / "e2_HC18new_k5.json"
    )
    return [
        CohortSpec(
            "fp",
            "FETAL PLANES",
            fp_bio if fp_bio.exists() else ag_dir / "e2_agreement.json",
        ),
        CohortSpec("ucl", "UCL", ag_dir / "e2_UCL_k5.json"),
        CohortSpec(
            "hc18",
            "HC18",
            hc18_notext if hc18_notext.exists() else ag_dir / "e2_HC18_k5.json",
        ),
        CohortSpec("afr", "African", ag_dir / "e2_AFRICAN_k5.json"),
    ]


def main() -> int:
    repo_root = Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        action="append",
        type=_parse_cohort_arg,
        default=None,
        help="Cohort spec 'slug=Title=path/to/record.json' (repeatable).",
    )
    parser.add_argument(
        "--measure",
        default="procrustes",
        help="Pairwise measure key (e.g. procrustes, debiased_cka, mutual_knn, cknna).",
    )
    parser.add_argument(
        "--encoders",
        default=",".join(PAPER_ENCODERS),
        help="Comma-separated model names.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "figures" / "cross_cohort_manifold",
        help="Output directory for figures and summary JSON.",
    )
    parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Comma-separated output formats (e.g. png,pdf).",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cohorts = args.cohort if args.cohort else _default_cohorts(repo_root)
    encoders = [e.strip() for e in args.encoders.split(",") if e.strip()]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    summary = generate_manifold_suite(
        cohorts,
        args.out_dir,
        measure=args.measure,
        encoders=encoders,
        formats=formats,
        seed=args.seed,
    )
    for row in summary["cohorts"]:
        print(
            f"{row['slug']}: n={row['n_images']} ({row['embedding_folder']}), "
            f"stress={row['stress_1']:.4f}, trust={row['trustworthiness_k5']:.3f}, cont={row['continuity_k5']:.3f}"
        )
    print("Common clades:", summary["common_cohort_clades"])
    print("DISTATIS weights:", summary["distatis_weights"])
    print(f"Wrote {len(summary['files'])} figure(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
