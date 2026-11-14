# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""The sixteen encoders, their loaders, and an untrained counterpart for each.

The registry and loaders provide the five loader families. This module adds
the capability to build any encoder at random initialisation from its own
identifier, ensuring architecture-matched floors for representation comparison.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from ...config import Config
from ..declarations import base as registry_base
from ..declarations import catalog as registry_catalog
from ..loaders import factories as loading

PAPER_ENCODERS: tuple[str, ...] = tuple(sorted(registry_base.PAPER_AUDIT))
"""The sixteen encoders the paper reports, sorted."""

RANDOM_SUFFIX = "-random"

BACKBONE: dict[str, str] = {
    name: registry_catalog.get(name).backbone
    for name in registry_base.PAPER_AUDIT
}
"""Each encoder's architecture, read off its own declaration."""


@dataclass(frozen=True)
class Counterpart:
    """How an encoder's untrained twin can be built, or why it cannot."""

    encoder: str
    family: str
    identifier: str
    route: str
    buildable: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


ROUTES = {
    "TIMM": "timm.create_model(identifier, pretrained=False)",
    "HUGGINGFACE": "AutoModel.from_config(AutoConfig.from_pretrained(identifier))",
    "OPEN_CLIP": "open_clip.create_model(identifier, pretrained=None)",
    "DIFFUSION": (
        "UNet2DConditionModel.from_config and AutoencoderKL.from_config, "
        "both randomised"
    ),
    "LOCAL": "the local builder, with the checkpoint load skipped",
}


class EncoderZoo:
    """The registry, loaders, and untrained counterparts for all families."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    @staticmethod
    def names(paper_only: bool = True) -> list[str]:
        return list(PAPER_ENCODERS) if paper_only else registry_catalog.names()

    @staticmethod
    def spec(name: str):
        """One encoder's record, by the name the paper uses."""
        return registry_catalog.get(name)

    def describe(self, name: str) -> dict:
        got = self.spec(name)
        return {
            "name": got.name,
            "family": got.family.name,
            "identifier": got.identifier,
            "dim": got.dim,
            "side": got.side,
            "transform": got.transform.name,
            "architecture": got.architecture,
            "objective": got.objective,
            "domain": got.domain,
            "options": dict(got.options),
        }

    def random_spec(self, name: str, seed: int = 0):
        """The same encoder with no pretrained weights."""
        base = self.spec(name)
        options = dict(base.options)
        options["random_init"] = True
        options["seed"] = int(seed)
        return dataclasses.replace(
            base, name=f"{name}{RANDOM_SUFFIX}", options=options
        )

    @staticmethod
    def _mofo_source():
        """Where MOFO's own repository is, if visible."""
        import os

        candidates = [os.environ.get("MOFO_CODE")]
        for candidate in candidates:
            if candidate and (Path(candidate) / "model" / "MOFO.py").exists():
                return Path(candidate)
        return None

    def counterpart(self, name: str) -> Counterpart:
        """Whether this encoder's untrained twin can be built, and by route."""
        got = self.spec(name)
        family = got.family.name
        route = ROUTES.get(family, "unknown")
        if family in ("TIMM", "HUGGINGFACE", "OPEN_CLIP", "DIFFUSION"):
            return Counterpart(name, family, got.identifier, route, True)
        if name == "MOFO":
            buildable = self._mofo_source() is not None
            return Counterpart(
                name,
                family,
                got.identifier,
                route,
                buildable,
                (
                    "built from $MOFO_CODE with checkpoint load skipped; "
                    "43,029,523 parameters"
                    if buildable
                    else (
                        "$MOFO_CODE is not set and no MOFO source was found, "
                        "so CSWin cannot be instantiated here. Every pair "
                        "involving MOFO is unmatched rather than approximated "
                        "by a different architecture"
                    )
                ),
            )
        return Counterpart(
            name,
            family,
            got.identifier,
            route,
            True,
            "built from the local architecture with the checkpoint load skipped",
        )

    def construction_report(self, paper_only: bool = True) -> dict:
        """Per encoder, whether counterpart exists and how many needed."""
        rows = {
            name: self.counterpart(name).as_dict()
            for name in self.names(paper_only)
        }
        shared: dict = {}
        for name in rows:
            shared.setdefault(BACKBONE[name], []).append(name)

        needed, seeds = 0, {}
        for backbone, members in sorted(shared.items()):
            members = sorted(members)
            buildable = [m for m in members if rows[m]["buildable"]]
            if not buildable:
                continue
            for index, member in enumerate(buildable):
                seeds[member] = index
            needed += min(len(buildable), 2) if len(members) > 1 else 1
        for name in rows:
            rows[name]["backbone"] = BACKBONE[name]
            rows[name]["seed"] = seeds.get(name)
        return {
            "encoders": rows,
            "seeds": seeds,
            "n_buildable": sum(1 for row in rows.values() if row["buildable"]),
            "n_unmatched": sorted(
                n for n, row in rows.items() if not row["buildable"]
            ),
            "architectures": {k: sorted(v) for k, v in sorted(shared.items())},
            "shared_architectures": {
                k: sorted(v) for k, v in sorted(shared.items()) if len(v) > 1
            },
            "n_untrained_networks_needed": needed,
            "note": (
                "two seeds for every architecture shared by two or more "
                "encoders, one otherwise; an architecture whose counterpart "
                "cannot be built leaves every pair involving it unmatched"
            ),
        }

    def load(
        self,
        name: str,
        device: str = "cpu",
        random_init: bool = False,
        seed: int = 0,
    ):
        """Build an encoder, trained or untrained."""
        spec = self.random_spec(name, seed) if random_init else self.spec(name)
        return loading.load(spec, device)

    @staticmethod
    def fingerprint(loaded) -> dict:
        """What architecture this actually is."""
        module = getattr(loaded, "module", None)
        if module is None:
            return {
                "available": False,
                "why": "this loader exposes no torch module",
            }
        parameters = list(module.named_parameters())
        buffers = list(module.named_buffers())
        return {
            "available": True,
            "n_parameters": int(sum(p.numel() for _, p in parameters)),
            "n_parameter_tensors": len(parameters),
            "module_classes": [type(m).__name__ for m in module.modules()],
            "parameter_shapes": [
                [name, list(p.shape)] for name, p in parameters
            ],
            "buffer_shapes": [[name, list(b.shape)] for name, b in buffers],
        }

    @staticmethod
    def compare_fingerprints(trained: dict, random: dict) -> dict:
        """Whether an untrained counterpart is same architecture as twin."""
        if not trained.get("available") or not random.get("available"):
            return {
                "comparable": False,
                "why": "one side exposes no torch module; fingerprint not taken",
            }
        out = {
            "comparable": True,
            "n_parameters_match": (
                trained["n_parameters"] == random["n_parameters"]
            ),
            "module_classes_match": (
                trained["module_classes"] == random["module_classes"]
            ),
            "parameter_shapes_match": (
                trained["parameter_shapes"] == random["parameter_shapes"]
            ),
            "buffer_shapes_match": (
                trained.get("buffer_shapes") == random.get("buffer_shapes")
            ),
            "n_parameters": {
                "trained": trained["n_parameters"],
                "random": random["n_parameters"],
            },
            "n_modules": {
                "trained": len(trained["module_classes"]),
                "random": len(random["module_classes"]),
            },
        }
        if not out["parameter_shapes_match"]:
            theirs, mine = (
                trained["parameter_shapes"],
                random["parameter_shapes"],
            )
            first = None
            for index in range(max(len(theirs), len(mine))):
                left = theirs[index] if index < len(theirs) else None
                right = mine[index] if index < len(mine) else None
                if left != right:
                    first = {"index": index, "trained": left, "random": right}
                    break
            out["first_parameter_divergence"] = first
        if not out["module_classes_match"]:
            theirs, mine = trained["module_classes"], random["module_classes"]
            first = None
            for index in range(max(len(theirs), len(mine))):
                left = theirs[index] if index < len(theirs) else None
                right = mine[index] if index < len(mine) else None
                if left != right:
                    first = {"index": index, "trained": left, "random": right}
                    break
            out["first_module_divergence"] = first
        out["same_architecture"] = bool(
            out["n_parameters_match"]
            and out["module_classes_match"]
            and out["parameter_shapes_match"]
            and out["buffer_shapes_match"]
        )
        return out

    def counterpart_pair(
        self, name: str, seed: int = 0, device: str = "cpu"
    ) -> dict:
        """Load an encoder and untrained counterpart through same calls."""
        trained = loading.load(self.spec(name), device)
        random = loading.load(self.random_spec(name, seed), device)
        return {
            "trained": trained,
            "random": random,
            "comparison": self.compare_fingerprints(
                self.fingerprint(trained), self.fingerprint(random)
            ),
        }
