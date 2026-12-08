"""HeMIS-style hetero-modal bottleneck fusion adapted for the (image, prior)
adaptive-prior setting.

The original HeMIS [Havaei et al., MICCAI 2016] handles missing modalities by
computing the *first moment* (mean) and *second moment* (variance) of
per-modality encoder features across the set of present modalities, and feeding
their concatenation to the decoder. The fusion is invariant to which modalities
are present, and reduces to passing a single modality's features through when
only one is available.

We adapt that mechanism to our two-modality setting:

* **Modalities.** Modality 0 is the current image (always present); modality 1
  is the optional mask prior (present iff the per-volume presence indicator
  ``m`` is 1).
* **Bottleneck-only fusion.** Following HeMIS, fusion happens at the deepest
  encoder stage. The image encoder is the standard nnU-Net image encoder and
  the prior encoder is the same ``~C/4``-width pattern used by BDE/DRG/RFNet/DW.
  The prior bottleneck features are first projected to the image-channel
  dimension via a zero-initialised ``1x1x1`` convolution so the fusion starts
  as image-feature identity.
* **Residual moment fusion.** To preserve the image-only safety floor at
  initialisation and under absent priors, we apply HeMIS' moment fusion as a
  *residual update*: ``F'_img = F_img + Proj([mean_residual, variance])`` where
  ``mean_residual = (m * (prior_proj - F_img)) / (1 + m)`` and ``variance`` is
  the unbiased second moment across the present modalities. The output
  projection is zero-initialised, so at ``t = 0`` the block is a no-op on the
  image bottleneck. At ``m = 0`` the residual is exactly zero by construction,
  so the network reduces to image-only nnU-Net.

This is a deliberately surgical adaptation: HeMIS' fusion at one resolution
gives a one-knob comparison against RFNet (region-aware, also bottleneck-only)
and BDE (concat-and-project, also bottleneck-only) at matched compute.
"""
from __future__ import annotations

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import prior_presence_mask


class HeMISMomentFusion(nn.Module):
    """First+second moment fusion across two modalities, as a residual update.

    Inputs at the bottleneck:
      * ``image_feat`` ``[B, C, D, H, W]`` — image encoder bottleneck features
      * ``prior_feat`` ``[B, C', D, H, W]`` — prior encoder bottleneck features
      * ``presence`` ``[B, 1, 1, 1, 1]`` — per-volume binary indicator

    Output: ``image_feat + Proj([mean_residual, variance])`` with the projection
    zero-initialised. The block is exactly a no-op at init and under ``m = 0``.
    """

    def __init__(self, image_channels: int, prior_channels: int) -> None:
        super().__init__()
        self.image_channels = int(image_channels)
        # Zero-init projection of the prior bottleneck to image-channel space.
        self.prior_proj = nn.Conv3d(prior_channels, image_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.prior_proj.weight)
        nn.init.zeros_(self.prior_proj.bias)
        # Output projection: from [mean_residual; variance] (2C) back to C.
        # Zero-init keeps the block as the image-only identity at t = 0.
        self.out_proj = nn.Conv3d(2 * image_channels, image_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        image_feat: torch.Tensor,
        prior_feat: torch.Tensor,
        presence: torch.Tensor,
    ) -> torch.Tensor:
        prior_proj = self.prior_proj(prior_feat)
        # n_present in {1, 2}; broadcast-compatible with [B,C,D,H,W]
        n_present = 1.0 + presence  # [B,1,1,1,1]
        # First moment: mean over present modalities.
        # When m=0: mean = image_feat. When m=1: mean = (image_feat + prior_proj) / 2.
        mean = (image_feat + presence * prior_proj) / n_present
        # Second moment: variance over present modalities (population, /n).
        # When m=0: var = 0. When m=1: var = ((image_feat - mean)^2 + (prior_proj - mean)^2) / 2.
        # Implemented as E[X^2] - mean^2 to avoid an extra stack.
        second_moment = (image_feat.pow(2) + presence * prior_proj.pow(2)) / n_present
        variance = (second_moment - mean.pow(2)).clamp_min_(0.0)
        # Mean-residual form so the fusion is zero at m=0 and zero-init projects -> 0.
        mean_residual = mean - image_feat
        fusion_input = torch.cat((mean_residual, variance), dim=1)
        fusion_residual = self.out_proj(fusion_input)
        return image_feat + fusion_residual


class HeMISAdapter(nn.Module):
    """Two-encoder UNet with HeMIS-style moment fusion at the bottleneck.

    Wraps an existing nnU-Net main backbone (image encoder + decoder) and adds
    a ``~C/4``-width prior encoder + a single ``HeMISMomentFusion`` module at
    the deepest scale. Reduces exactly to the image-only nnU-Net when the
    prior is absent.
    """

    def __init__(self, main_backbone: nn.Module, prior_encoder: nn.Module) -> None:
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder
        bottleneck_image = int(self.encoder.output_channels[-1])
        bottleneck_prior = int(self.prior_encoder.output_channels[-1])
        self.fusion = HeMISMomentFusion(bottleneck_image, bottleneck_prior)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        image = x[:, :1]
        prior = x[:, 1:]
        presence = prior_presence_mask(prior).to(dtype=image.dtype)

        main_skips = self.encoder(image)
        prior_skips = self.prior_encoder(prior)

        fused_skips = list(main_skips)
        fused_skips[-1] = self.fusion(main_skips[-1], prior_skips[-1], presence)

        seg = self.decoder(fused_skips)
        if return_aux:
            return seg, {"presence": presence}
        return seg

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
