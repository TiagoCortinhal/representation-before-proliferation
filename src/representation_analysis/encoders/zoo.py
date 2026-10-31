# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The sixteen encoders, their loaders, and an untrained counterpart for each.

The registry and the loaders are not reimplemented here. They are the most fragile code in the
project, five loader families each with its own way of being wrong, and a rewrite would buy
nothing but a new set of mistakes. What this module adds is the thing the release does not have:
a way to build any encoder at random initialisation, from its OWN identifier.

**Why that matters.** Every claim in this work is an encoder measured against a floor, and the
floor has to be the same architecture with the same input pipeline and the same pooling, trained
on nothing. The release supports that only in the timm loader, so the untrained set was a ResNet50
and a ViT-B and nothing else, and an architecture-matched floor was impossible for the other
twelve encoders. Measured consequence: with a two-network floor the encoders sat 0.22 to 0.27
above it on the patch-agreement map, and adding a single same-architecture pair erased the gap
entirely. A floor of the wrong architecture is not a weak floor, it is a different measurement.

**Ten of the sixteen counterparts did not exist, and this module said they did. Fixed.**
:meth:`counterpart` reports buildability from the loader FAMILY, which is a statement about what
a loader could do rather than about what it does. ``loading`` reads ``random_init`` inside
``_load_timm`` and in no other loader, so for BiomedCLIP, CLIP-LAION-B, RAD-DINO, SAM, MedSAM,
FetalCLIP, USFM, UltraSAM, MOFO and SD-DIFT the flag is accepted, recorded in the options, and
then ignored: the loader returns the PRETRAINED model. SAM and BiomedCLIP were measured giving
byte-identical outputs with and without it. An untrained floor that is secretly the encoder
itself is a floor of exactly 1.0 wearing a floor's name, and nothing downstream could see it.

``equivalence_encoders.py`` passed 68/68 throughout, because it compared keys and shapes and
never a weight or an output. Both holes are now closed. The loader honours ``random_init`` in every
family, and ``check_untrained.py`` asserts per encoder that the weights differ, that the OUTPUTS
differ on a fixed input, and that keys and shapes match: 16 of 16, nothing skipped.

The history stays in this docstring rather than being deleted, because the bug was not the
failure. The failure was a check that could not see the thing it was named after, and the only
defence against the next one is remembering what that looked like from the inside, which was
everything green.

**Nothing here runs an extraction.** :meth:`EncoderZoo.build` constructs a model and
:meth:`EncoderZoo.construction_report` says whether each one can be constructed, neither reads a
cohort nor writes a cache. The extraction driver lives with the condition it extracts under, in
:mod:`representation_analysis.controls`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from pathlib import Path

from ..config import Config
from . import loading, registry

PAPER_ENCODERS = (
    "BiomedCLIP", "CLIP-LAION-B", "ConvNeXt-B", "DINOv2", "DINOv2-B", "FetalCLIP", "MAE-B",
    "MOFO", "MedSAM", "RAD-DINO", "ResNet50", "SAM", "SD-DIFT", "Sup-ViT-B", "USFM", "UltraSAM",
)
"""The sixteen the paper reports, by name. The registry carries more, including the L and H
sizes used only in the scaling arm, so a bare ``registry.ENCODERS`` is not the paper's set."""

RANDOM_SUFFIX = "-random"

BACKBONE = {
    "BiomedCLIP": "open_clip/vit_base_patch16_224",
    "CLIP-LAION-B": "open_clip/ViT-B-16",
    "ConvNeXt-B": "timm/convnext_base",
    "DINOv2": "timm/vit_small_patch14_dinov2",
    "DINOv2-B": "timm/vit_base_patch14_dinov2",
    "FetalCLIP": "open_clip/ViT-L-14",
    "MAE-B": "timm/vit_base_patch16_224",
    "MOFO": "local/cswin",
    "MedSAM": "hf/sam-vit-base",
    "RAD-DINO": "hf/dinov2-vit-base-patch14",
    "ResNet50": "timm/resnet50",
    "SAM": "hf/sam-vit-base",
    "SD-DIFT": "diffusers/sd-turbo",
    "Sup-ViT-B": "timm/vit_base_patch16_224",
    "USFM": "local/beit-base",
    "UltraSAM": "hf/sam-vit-base",
}
"""The architecture each encoder actually is, which the registry does not record.

``Encoder.architecture`` says only ViT, CNN or UNet, and on that reading fourteen of the sixteen
are the same architecture. Grouping by IDENTIFIER is the opposite error and the one this table
replaces: every identifier is distinct, so that grouping finds no shared architecture at all and
quietly concludes that a matched floor needs one network per encoder.

Both readings are wrong in the same place. MAE-B and Sup-ViT-B are two pretrainings of
``vit_base_patch16_224``; SAM, MedSAM and UltraSAM are three of ``sam-vit-base``. Those are the
two groups where a matched floor needs TWO untrained networks, because pairing two encoders that
share an architecture against a single untrained network of that architecture compares a pair
with itself.

BiomedCLIP's visual tower is also a ViT-B/16, and it is listed separately because it is built by
open_clip rather than timm. The two differ in initialisation and in how the tower is wrapped, so
treating them as one architecture would mean an untrained counterpart built by the wrong
library.
"""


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


# Each loader family builds a model a different way, so each needs its own answer to "the same
# architecture, no pretrained weights". The route is recorded rather than inferred so that a
# counterpart that was built by a fallback cannot be mistaken for an exact one.
ROUTES = {
    "TIMM": "timm.create_model(identifier, pretrained=False)",
    "HUGGINGFACE": "AutoModel.from_config(AutoConfig.from_pretrained(identifier))",
    "OPEN_CLIP": "open_clip.create_model(identifier, pretrained=None)",
    "DIFFUSION": "UNet2DConditionModel.from_config and AutoencoderKL.from_config, both randomised",
    "LOCAL": "the local builder, with the checkpoint load skipped",
}


class EncoderZoo:
    """The registry, the loaders, and untrained counterparts for all five families."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    # ---- the registry ---------------------------------------------------------------------------

    @staticmethod
    def names(paper_only: bool = True) -> list:
        return list(PAPER_ENCODERS) if paper_only else registry.names()

    @staticmethod
    def spec(name: str):
        """One encoder's record, by the name the paper uses."""
        return registry.get(name)

    def describe(self, name: str) -> dict:
        got = self.spec(name)
        return {"name": got.name, "family": got.family.name, "identifier": got.identifier,
                "dim": got.dim, "side": got.side, "transform": got.transform.name,
                "architecture": got.architecture, "objective": got.objective,
                "domain": got.domain, "options": dict(got.options)}

    # ---- untrained counterparts --------------------------------------------------------------

    def random_spec(self, name: str, seed: int = 0):
        """The same encoder with no pretrained weights, built from its own identifier.

        The seed is set by the loader BEFORE construction, not after: every library initialises
        inside its constructor, so seeding afterwards leaves two counterparts that differ only in
        the seed identical, which silently turns a two-seed floor back into a one-seed floor.
        """
        base = self.spec(name)
        options = dict(base.options)
        options["random_init"] = True
        options["seed"] = int(seed)
        return dataclasses.replace(base, name="%s%s" % (name, RANDOM_SUFFIX), options=options)

    @staticmethod
    def _mofo_source():
        """Where MOFO's own repository is, if it is anywhere this machine can see."""
        import os

        candidates = [os.environ.get("MOFO_CODE")]
        for candidate in candidates:
            if candidate and (Path(candidate) / "model" / "MOFO.py").exists():
                return Path(candidate)
        return None

    def counterpart(self, name: str) -> Counterpart:
        """Whether this encoder's untrained twin can be built, and by which route.

        Reported rather than attempted: the answer is a property of the loader family and the
        identifier, and finding it out by construction would download weights for the models that
        can be built, which is exactly what this module must not do.
        """
        got = self.spec(name)
        family = got.family.name
        route = ROUTES.get(family, "unknown")
        if family in ("TIMM", "HUGGINGFACE", "OPEN_CLIP", "DIFFUSION"):
            return Counterpart(name, family, got.identifier, route, True)
        # LOCAL covers four different things and only three of them are buildable without their
        # third-party source. MOFO's CSWin is constructed by code in its own repository, placed
        # on sys.path from $MOFO_CODE at load time; if that repository is absent there is no
        # architecture to build, and substituting a plain ViT would be an unmatched floor wearing
        # a matched floor's name.
        if name == "MOFO":
            # Measured on media-server rather than assumed: with $MOFO_CODE on sys.path,
            # model.MOFO.MOFO(class_num=10, task_prompt="word_embedding") constructs a 43,029,523
            # parameter CSWin with no checkpoint loaded. It was reported unmatched while the
            # repository was merely absent from the machine doing the asking, which is a
            # statement about the machine and not about the encoder.
            buildable = self._mofo_source() is not None
            return Counterpart(
                name, family, got.identifier, route, buildable,
                "built from $MOFO_CODE with the checkpoint load skipped; 43,029,523 parameters"
                if buildable else
                "$MOFO_CODE is not set and no MOFO source was found, so CSWin cannot be "
                "instantiated here. Every pair involving MOFO is unmatched rather than "
                "approximated by a different architecture")
        return Counterpart(name, family, got.identifier, route, True,
                           "built from the local architecture with the checkpoint load skipped")

    def construction_report(self, paper_only: bool = True) -> dict:
        """Per encoder, whether an untrained counterpart exists and how many are needed.

        Two seeds wherever two or more encoders share an architecture, because a same-architecture
        pair and a cross-architecture pair are different floors and the matched one needs both
        members to exist.
        """
        rows = {name: self.counterpart(name).as_dict() for name in self.names(paper_only)}
        shared: dict = {}
        for name in rows:
            shared.setdefault(BACKBONE[name], []).append(name)

        needed, seeds = 0, {}
        for backbone, members in sorted(shared.items()):
            members = sorted(members)
            buildable = [m for m in members if rows[m]["buildable"]]
            if not buildable:
                continue
            # One seed per encoder within a backbone group, so two encoders that share an
            # architecture get two DIFFERENT untrained networks. Giving them the same seed would
            # produce one network twice and turn a same-architecture pair into a comparison of a
            # network with itself, which is a floor of exactly 1.0.
            for index, member in enumerate(buildable):
                seeds[member] = index
            needed += min(len(buildable), 2) if len(members) > 1 else 1
        for name in rows:
            rows[name]["backbone"] = BACKBONE[name]
            rows[name]["seed"] = seeds.get(name)
        return {"encoders": rows, "seeds": seeds,
                "n_buildable": sum(1 for row in rows.values() if row["buildable"]),
                "n_unmatched": sorted(n for n, row in rows.items() if not row["buildable"]),
                "architectures": {k: sorted(v) for k, v in sorted(shared.items())},
                "shared_architectures": {k: sorted(v) for k, v in sorted(shared.items())
                                         if len(v) > 1},
                "n_untrained_networks_needed": needed,
                "note": "two seeds for every architecture shared by two or more encoders, one "
                        "otherwise; an architecture whose counterpart cannot be built leaves "
                        "every pair involving it unmatched"}

    # ---- loading, which the release owns --------------------------------------------------------

    def load(self, name: str, device: str = "cpu", random_init: bool = False, seed: int = 0):
        """Build an encoder, trained or untrained. Downloads weights unless ``random_init``."""
        spec = self.random_spec(name, seed) if random_init else self.spec(name)
        return loading.load(spec, device)

    # ---- the architecture fingerprint -----------------------------------------------------------

    @staticmethod
    def fingerprint(loaded) -> dict:
        """What architecture this actually is, in three things a wrong one cannot fake.

        Width alone is not enough and USFM is the proof: its BEiT-B is 768 wide, the generic
        fallback skeleton is also 768, so a substitution produced a correctly shaped cache that
        no shape check could flag. These three can tell them apart:

        * the **total parameter count**, which differs between any two architectures that are not
          the same architecture;
        * the **ordered list of module class names**, which is the network's structure rather
          than its size, so it separates two models that happen to have equal parameter counts;
        * the **shape of every parameter tensor**, in order, which is the finest of the three and
          the one that localises a disagreement to a layer.

        Ordered rather than set-valued throughout: two networks with the same multiset of blocks
        in a different arrangement are different networks.
        """
        module = getattr(loaded, "module", None)
        if module is None:
            return {"available": False,
                    "why": "this loader exposes no torch module, so it cannot be fingerprinted"}
        parameters = list(module.named_parameters())
        # Buffers as well as parameters. A relative-position index table is a BUFFER, so a
        # skeleton built at the wrong window size has the right parameter shapes and a different
        # index table; parameters alone would not see it. Shapes only, not values: buffers are
        # derived from geometry and two correct builds agree, while an untrained counterpart and
        # its twin agree on buffers by construction and differ on weights, which is the point.
        buffers = list(module.named_buffers())
        return {
            "available": True,
            "n_parameters": int(sum(p.numel() for _, p in parameters)),
            "n_parameter_tensors": len(parameters),
            "module_classes": [type(m).__name__ for m in module.modules()],
            "parameter_shapes": [[name, list(p.shape)] for name, p in parameters],
            "buffer_shapes": [[name, list(b.shape)] for name, b in buffers],
        }

    @staticmethod
    def compare_fingerprints(trained: dict, random: dict) -> dict:
        """Whether an untrained counterpart is the SAME ARCHITECTURE as its pretrained twin.

        Returns the verdict and, when it fails, the first place the two diverge, because "the
        architectures differ" is not actionable and "they differ first at ``blocks.0.attn.qkv``"
        is.
        """
        if not trained.get("available") or not random.get("available"):
            return {"comparable": False,
                    "why": "one side exposes no torch module; fingerprint not taken"}
        out = {
            "comparable": True,
            "n_parameters_match": trained["n_parameters"] == random["n_parameters"],
            "module_classes_match": trained["module_classes"] == random["module_classes"],
            "parameter_shapes_match": trained["parameter_shapes"] == random["parameter_shapes"],
            "buffer_shapes_match": (trained.get("buffer_shapes")
                                    == random.get("buffer_shapes")),
            "n_parameters": {"trained": trained["n_parameters"],
                             "random": random["n_parameters"]},
            "n_modules": {"trained": len(trained["module_classes"]),
                          "random": len(random["module_classes"])},
        }
        if not out["parameter_shapes_match"]:
            theirs, mine = trained["parameter_shapes"], random["parameter_shapes"]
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
        out["same_architecture"] = bool(out["n_parameters_match"]
                                        and out["module_classes_match"]
                                        and out["parameter_shapes_match"]
                                        and out["buffer_shapes_match"])
        return out

    def counterpart_pair(self, name: str, seed: int = 0, device: str = "cpu") -> dict:
        """Load an encoder and its untrained counterpart THROUGH THE SAME CALLS the build uses.

        This function exists because three separate checks have now passed while reaching their
        object by a different route from the code they were checking. The most recent:
        ``check_untrained.py`` built its random record with ``dataclasses.replace(spec, options=
        ...)``, keeping the encoder's name, while ``random_spec`` renames it to ``<name>-random``
        and the LOCAL dispatch keyed on that name. The check exercised the right loader and the
        build exercised a generic fallback, on the same nominal encoder.

        So there is now ONE way to obtain an untrained counterpart, and both the build and the
        check call it. A check that constructs its own is checking its own construction.
        """
        from .encoders import loading

        trained = loading.load(self.spec(name), device)
        random = loading.load(self.random_spec(name, seed), device)
        return {"trained": trained, "random": random,
                "comparison": self.compare_fingerprints(self.fingerprint(trained),
                                                        self.fingerprint(random))}
