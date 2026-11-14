# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Architectural capacity and ResNet depth-scaling experiments."""

from .encoder_map import (
    ACCEPTANCE_TOLERANCES,
    DEFAULT_SERIES_19,
    DEFAULT_SERIES_20,
    ExpandedEncoderMapBuilder,
)
from .resnet_series import (
    LEGACY_RESNET_SERIES,
    MEASURES,
    NEIGHBOUR_MEASURES,
    PANEL_ENCODERS,
    TIMM_RESNET_SERIES,
    ResNetDepthSeriesAnalyzer,
)

__all__ = [
    "ACCEPTANCE_TOLERANCES",
    "DEFAULT_SERIES_19",
    "DEFAULT_SERIES_20",
    "ExpandedEncoderMapBuilder",
    "LEGACY_RESNET_SERIES",
    "MEASURES",
    "NEIGHBOUR_MEASURES",
    "PANEL_ENCODERS",
    "ResNetDepthSeriesAnalyzer",
    "TIMM_RESNET_SERIES",
]
