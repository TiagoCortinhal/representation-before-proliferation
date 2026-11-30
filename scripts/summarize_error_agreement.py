#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Probe and HC error correlation summaries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from representation_analysis.paper import MODEL_NAMES


def summarize_error_agreement(reference_dir: Path) -> dict[str, object]:
    """Load probe error consistency, HC error correlation, and held-out neighbour records."""
    rel_probes = json.loads((reference_dir / "relations_probes.json").read_text())
    rel_hc_fp = json.loads((reference_dir / "relations_hc_FETAL_PLANES.json").read_text())
    rel_hc_hc = json.loads((reference_dir / "relations_hc_HC18.json").read_text())
    heldout = json.loads((reference_dir / "heldout_neighbours.json").read_text())
    return {
        "models": list(MODEL_NAMES),
        "probe_relations_keys": sorted(rel_probes.keys()),
        "hc_fp_keys": sorted(rel_hc_fp.keys()),
        "hc_hc18_keys": sorted(rel_hc_hc.keys()),
        "heldout_keys": sorted(heldout.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.parse_args()
    root = Path(os.environ.get("REPR_ROOT", Path(__file__).resolve().parents[1]))
    print(json.dumps(summarize_error_agreement(root / "results" / "reference"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
