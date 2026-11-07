# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Command-line entry point for registered analyses.

Usage::

    ra run decodability --cohort FETAL_PLANES --encoders DINOv2-B FetalCLIP --out results/dec.json
    ra run cka --cohort FETAL_PLANES --width 150 --k 10 --out results/cka.json
    ra run rsa --cohort FETAL_PLANES --width 150 --min-cell 30 --out results/rsa.json
    ra run stitch_matrix --cohort FETAL_PLANES --width 150 --out results/stitch.json
    ra run external --target UCL --fp-cache fp_emb_notext --out results/external_ucl.json
    ra run random_networks --pixels pixels32.npy --random-encoders rand --out results/rn.json

Every registered analysis is a subcommand. Each analysis declares its own arguments through
:meth:`Analysis.add_arguments`, so adding a new analysis never touches this file.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

from .registry import analyses
from .config import Config, paths
from .inputs import FrameSource

# Trigger registration side effects: experiments/ subpackages register their Analysis classes
# when imported. Import the full package to ensure all subpackage __init__.py files run.
import representation_analysis.experiments as _experiments_pkg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ra", description="Representation analysis dispatch")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- list analyses --------------------------------------------------------------------------
    sub_list = sub.add_parser("list", help="List all registered analyses")
    sub_list.set_defaults(func=_cmd_list)

    # ---- run subcommand: support "ra run <analysis>" as well as "ra <analysis>" ----------------
    sub_run = sub.add_parser("run", help="Run a registered analysis")
    run_sub = sub_run.add_subparsers(dest="analysis_name", required=True)

    # ---- register analyses ----------------------------------------------------------------------
    for name in analyses.names():
        cls = analyses.get(name)
        doc = cls.__doc__.splitlines()[0] if cls.__doc__ else ""

        # ra <analysis>
        p1 = sub.add_parser(name, help=doc)
        p1.set_defaults(func=_cmd_run, analysis_name=name)
        cls.add_arguments(p1)

        # ra run <analysis>
        p2 = run_sub.add_parser(name, help=doc)
        p2.set_defaults(func=_cmd_run, analysis_name=name)
        cls.add_arguments(p2)

    args = parser.parse_args(argv)
    return args.func(args)


def _cmd_list(args: argparse.Namespace) -> int:
    print("Registered analyses:")
    for name in analyses.names():
        cls = analyses.get(name)
        doc = (cls.__doc__ or "").strip().splitlines()[0]
        print("  %-20s %s" % (name, doc))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    config = Config()
    analysis_name = args.analysis_name
    cls = analyses.get(analysis_name)

    # Determine __init__ parameters accepted by the analysis class
    sig = inspect.signature(cls.__init__)
    params = set(sig.parameters.keys()) - {"self", "config"}
    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    # Map CLI flag variations to __init__ parameter names
    alias_map = {
        "results_dir": getattr(args, "results", None),
        "lineage_path": getattr(args, "lineage", None),
        "pixels_path": getattr(args, "pixels", None),
        "random_encoders_dir": getattr(args, "random_encoders", None),
        "labels_path": getattr(args, "labels", None),
    }

    if has_var_kwargs:
        dispatch_args = {"func", "command", "analysis_name", "cohort", "cache", "labels", "encoders", "out"}
        init_kwargs = {k: v for k, v in vars(args).items() if k not in dispatch_args and v is not None}
    else:
        init_kwargs = {}
        for p in params:
            if p in alias_map and alias_map[p] is not None:
                init_kwargs[p] = alias_map[p]
            elif hasattr(args, p) and getattr(args, p) is not None:
                init_kwargs[p] = getattr(args, p)

    analysis = cls(config, **init_kwargs)

    # Load cohort labels
    default_cohort = "HC18" if analysis.requires.needs_spacing else "FETAL_PLANES"
    cohort_name = getattr(args, "cohort", None) or default_cohort
    labels_path = getattr(args, "labels", None)

    if analysis.requires.min_encoders == 0 and not analysis.requires.columns and not analysis.requires.needs_spacing:
        try:
            labels = FrameSource(config).cohort(cohort_name, labels_path=Path(labels_path) if labels_path else None)
        except Exception:
            labels = None
        features = {}
    else:
        labels = FrameSource(config).cohort(cohort_name, labels_path=Path(labels_path) if labels_path else None)

        # Determine which encoders to use
        if hasattr(args, "encoders") and args.encoders is not None:
            encoders = args.encoders
        else:
            # Default to paper audit encoders for FETAL_PLANES
            from .encoders import registry
            encoders = list(registry.PAPER_AUDIT)

        # Load features for each encoder
        cache = getattr(args, "cache", None)
        if cache is None:
            cache = paths.cohort_cache(cohort_name)

        cache_path = Path(cache)
        features = {}
        available = FrameSource.available(cache_path, encoders)
        for name in available:
            features[name] = FrameSource(config).embedding(name, labels, cache=cache_path)

        if not features and analysis.requires.min_encoders > 0:
            print("No encoder features found in cache: %s" % cache_path, file=sys.stderr)
            return 1

    # Execute analysis
    out = Path(args.out)
    result = analysis.execute(labels, features, list(features.keys()))
    result.write(out)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
