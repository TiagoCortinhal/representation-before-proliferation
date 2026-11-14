# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Torchvision input transforms for declared encoder geometries."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..declarations.base import Encoder

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(encoder: Encoder):
    """Torchvision transform for the encoder geometry.

    Uses ImageNet normalisation by default. ``normalise: False`` (``MOFO``)
    skips the normalisation.
    """
    import torchvision.transforms as t_transforms

    from ..declarations.base import Transform

    if encoder.transform is Transform.STRETCH:
        resize = [t_transforms.Resize((encoder.side, encoder.side))]
    else:
        resize = [
            t_transforms.Resize(encoder.side),
            t_transforms.CenterCrop(encoder.side),
        ]
    steps = resize + [t_transforms.ToTensor()]
    if encoder.options.get("normalise", True):
        steps.append(t_transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return t_transforms.Compose(steps)
