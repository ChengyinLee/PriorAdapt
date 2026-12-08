"""Vendored Temporal Difference Weighting (TDW) block.

Source: Rokuss, Kirchhoff et al., "Longitudinal Segmentation of MS Lesions via
Temporal Difference Weighting", MICCAI 2024 LDTM workshop, arXiv:2409.13416.
Upstream repo: https://github.com/MIC-DKFZ/Longitudinal-Difference-Weighting
License: Apache-2.0 (see the upstream repository LICENSE).

This file is a verbatim copy of the upstream
``difference_weighting/building_blocks/difference_weighting_block.py`` so the
PriorAdapt-DWAdapter baseline reproduces Rokuss et al.'s block faithfully.
"""
from __future__ import annotations

from typing import List, Tuple, Type, Union

from torch import nn
from torch.nn.modules.conv import _ConvNd

from dynamic_network_architectures.building_blocks.helper import get_matching_instancenorm


class DifferenceWeightingBlock(nn.Module):
    def __init__(self, features_per_stage: Union[int, List[int], Tuple[int, ...]], conv_op: Type[_ConvNd]):
        super().__init__()
        for norm in range(len(features_per_stage)):
            setattr(
                self,
                f"norm_{norm}",
                get_matching_instancenorm(conv_op)(features_per_stage[norm], affine=True),
            )

    def forward(self, skips_current, skips_prior):
        for num_skip, (skip_current, skip_prior) in enumerate(zip(skips_current, skips_prior)):
            weighting = skip_current - skip_prior
            norm = getattr(self, f"norm_{num_skip}")
            weighting = norm(weighting)
            skips_current[num_skip] = skip_current * weighting + skip_current
        return skips_current
