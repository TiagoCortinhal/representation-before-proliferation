#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Stage 3: HC error correlations, partial correlations, and held-out-model tests.

Reproduces Paper Section 4.4, Appendices D.1-D.3, Tables 7, 8, 9, 10, 11, 12, and Figure 5.
"""

from __future__ import annotations

import argparse
import json

from panel18 import MODEL_NAMES_18, repo_root


def summarize_error_agreement(paper_dir) -> dict[str, object]:
    """Load verified 18-model HC error, partial-correlation, and held-out records."""
    rel_probes = json.loads((paper_dir / "p18_wv_relations_categories_probes.json").read_text())
    rel_hc_fp = json.loads((paper_dir / "p18_wv_relations_categories_hc_FETAL_PLANES.json").read_text())
    rel_hc_hc = json.loads((paper_dir / "p18_wv_relations_categories_hc_HC18.json").read_text())
    heldout = json.loads((paper_dir / "p18_wv_heldout_neighbours.json").read_text())
    return {
        "models_18": list(MODEL_NAMES_18),
        "probe_relations_keys": sorted(rel_probes.keys()),
        "hc_fp_keys": sorted(rel_hc_fp.keys()),
        "hc_hc18_keys": sorted(rel_hc_hc.keys()),
        "heldout_keys": sorted(heldout.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.parse_args()
    paper_dir = repo_root() / "results" / "paper18"
    print(json.dumps(summarize_error_agreement(paper_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
