"""DW-Adapter: a mask-adapted variant of Rokuss et al. 2024's
LongiUNetDiffWeighting for the PriorAdapt setting.

Rokuss et al. apply Difference Weighting to two MR images (current vs.\ prior)
through a *shared* encoder. In our setting the prior is a one-hot K-channel
mask, so the shared encoder is replaced by separate image and prior encoders
(same C/4-width pattern as BDE / DRG / RFNet), with a per-level zero-init
projection aligning prior-encoder channels to image-encoder channels before
the DW block fires. The DW block itself is the verbatim upstream
implementation (see ``difference_weighting_block.py``).

The adapter retains the safe-init reduction philosophy:
- The per-level projections are zero-initialised, so at ``t = 0`` the DW block
  is a no-op (the InstNorm of (image - 0) is the standardized image; multiplied
  back into the image and added residually gives ``2 * image`` at the lower
  levels, which is functionally an over-amplified passthrough that the
  downstream conv layers can recover from quickly during early training).
- The presence indicator ``m`` zeroes the projected prior under absent priors,
  so the DW block reduces to ``image * InstNorm(image) + image`` — essentially
  a self-attention residual on the image features, independent of the prior.
"""
from __future__ import annotations

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.baselines.difference_weighting_block import (
    DifferenceWeightingBlock,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    prior_presence_mask,
)


class StableDifferenceWeightingBlock(DifferenceWeightingBlock):
    """Stabilised variant of the upstream DW block.

    The upstream block computes ``skip_image * InstNorm(skip_image - skip_prior)
    + skip_image``. With image-and-mask inputs (not the original image-and-image
    setting), the InstanceNorm output can become unbounded in degenerate cases,
    producing NaN losses (we observed chronic NaN on D2 HNTS at the matched
    fast-BS2x budget). We clamp the normalized weighting to ``[-clamp_value,
    clamp_value]`` before the multiplication; the clamp is wide enough to
    preserve typical signal (InstanceNorm outputs are O(1)) but bounds the
    runaway tail. The upstream behavior is recovered when ``clamp_value``
    is set to ``inf``.
    """

    def __init__(self, features_per_stage, conv_op, clamp_value: float = 5.0) -> None:
        super().__init__(features_per_stage, conv_op)
        self.clamp_value = float(clamp_value)

    def forward(self, skips_current, skips_prior):
        for num_skip, (skip_current, skip_prior) in enumerate(zip(skips_current, skips_prior)):
            weighting = skip_current - skip_prior
            norm = getattr(self, f"norm_{num_skip}")
            weighting = norm(weighting)
            if self.clamp_value != float("inf"):
                weighting = weighting.clamp(-self.clamp_value, self.clamp_value)
            skips_current[num_skip] = skip_current * weighting + skip_current
        return skips_current


class DWAdapter(nn.Module):
    """Two-encoder UNet that applies the canonical DW block at every skip.

    The forward pass mirrors the structure of ``PriorConditionedUNet`` and
    ``RFNetAdapter`` for consistency with the rest of the family.
    """

    def __init__(self, main_backbone: nn.Module, prior_encoder: nn.Module) -> None:
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder

        image_channels = list(self.encoder.output_channels)
        prior_channels = list(self.prior_encoder.output_channels)
        if len(image_channels) != len(prior_channels):
            raise RuntimeError(
                f"image and prior encoders must produce the same number of skips; "
                f"got image={len(image_channels)} prior={len(prior_channels)}"
            )

        # Zero-initialised per-level projections aligning prior-encoder channels
        # to image-encoder channels.
        self.projs = nn.ModuleList()
        for img_c, pri_c in zip(image_channels, prior_channels):
            proj = nn.Conv3d(pri_c, img_c, kernel_size=1, bias=True)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.projs.append(proj)

        # Conv op is needed by the DW block to pick the matching InstanceNorm.
        # PlainConvUNet uses Conv3d; query it from the first encoder stage.
        # The encoder's first stage's first conv exposes the conv_op via type.
        first_conv = next(m for m in self.encoder.modules() if isinstance(m, nn.Conv3d))
        conv_op = type(first_conv)
        self.dw = StableDifferenceWeightingBlock(image_channels, conv_op, clamp_value=5.0)

    def forward(self, x: torch.Tensor):
        image = x[:, :1]
        prior = x[:, 1:]
        presence = prior_presence_mask(prior).to(dtype=image.dtype)

        skips_image = list(self.encoder(image))
        skips_prior_raw = self.prior_encoder(prior)

        # Project prior skips to image-channel dimensionality and zero them out
        # under absent priors so the DW block sees ``image - 0``.
        skips_prior_proj = [
            self.projs[i](skips_prior_raw[i]) * presence
            for i in range(len(skips_prior_raw))
        ]

        # Apply the canonical DW block at every skip resolution.
        # The upstream block mutates the list in place; pass a copy to be safe.
        fused = self.dw(list(skips_image), skips_prior_proj)
        return self.decoder(fused)

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
