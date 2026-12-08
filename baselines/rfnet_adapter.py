"""RFNet-style region-aware modality fusion adapted for the
adaptive-prior setting.

External baseline for PriorAdapt. The original RFNet
[Ding et al. 2021, ICCV] is a region-aware fusion network designed for binary
present/absent multi-modal brain tumour segmentation. Here we adapt its core
ideas — region-aware fusion and modality-invariant feature learning — to the
two-modality (image, prior) adaptive-prior setting:

* **Region-aware fusion (RAF) block at the bottleneck.** Given image and prior
  bottleneck features `F_img` and `F_pri`, we partition the spatial grid into a
  fixed `R = 4 x 4 x 4` region grid, average-pool each region of `F_pri`, and
  broadcast the per-region average back. The fused feature is
      F_fused = F_img + m_pri * RAF(F_pri)
  where `m_pri in {0,1}` is a per-volume binary modality-presence indicator
  (1 if the prior is non-zero, else 0). This matches RFNet's design intent:
  binary modality presence drives the fusion gate, and a region-block average
  carries each modality's regional context independently of voxel-level
  alignment. It also makes the architectural contrast with PriorAdapt-DRG
  explicit: RFNet has *binary* modality presence and *region-block* spatial
  resolution, whereas DRG has dense per-voxel reliability gating.

* **Auxiliary reconstruction loss.** Following RFNet's modality-invariant
  feature objective, a tiny linear head predicts the prior modality from the
  image-only bottleneck features; the reconstruction MSE is computed only on
  samples where the prior is actually present (when it isn't, the target is
  undefined). This pushes the image encoder to internalize a coarse imputation
  of the prior, which is what RFNet relies on at inference when a modality
  goes absent. Loss weight matches PriorAdapt's reliability-loss weight (0.1).

This is a *deliberately simplified* adaptation of RFNet so the comparison
isolates region-aware/binary-modality fusion vs.\ dense per-voxel reliability
fusion at matched compute. We do not claim verbatim RFNet reproduction; the
goal is a controlled head-to-head baseline at the same training budget. See
``refer/rfnet_adaptive/README.md`` for design rationale and risk notes.

The fusion only happens at the bottleneck; at all other decoder resolutions
the image-only path runs through unchanged. The network reduces exactly to
the underlying image-only nnU-Net when the prior is absent, by construction.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import prior_presence_mask


class RegionAwareFusion(nn.Module):
    """RFNet-style binary modality-presence fusion at one resolution.

    Parameters
    ----------
    image_channels:
        Number of channels in the image-stream feature map.
    prior_channels:
        Number of channels in the prior-stream feature map.
    region_grid:
        Tuple ``(rD, rH, rW)`` specifying the region partition. Each region
        is averaged independently and the average is broadcast back to the
        full spatial grid. Default ``(4, 4, 4)`` matches RFNet's default
        partition for 3D inputs.
    """

    def __init__(
        self,
        image_channels: int,
        prior_channels: int,
        region_grid: tuple[int, int, int] = (4, 4, 4),
    ) -> None:
        super().__init__()
        self.region_grid = region_grid
        # Project the prior feature to the image feature dimension; zero-init
        # so the fusion starts as the identity on `F_img`.
        self.proj = nn.Conv3d(prior_channels, image_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def _region_pool(x: torch.Tensor, region_grid: tuple[int, int, int]) -> torch.Tensor:
        # Use adaptive pool to handle non-divisible spatial sizes.
        return F.adaptive_avg_pool3d(x, region_grid)

    def forward(self, image_feat: torch.Tensor, prior_feat: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
        # presence is shaped [B, 1, 1, 1, 1] per the upstream prior_presence_mask helper.
        prior_proj = self.proj(prior_feat)
        pooled = self._region_pool(prior_proj, self.region_grid)
        # Broadcast back to the full spatial grid by trilinear upsampling.
        broadcast = F.interpolate(pooled, size=image_feat.shape[2:], mode="trilinear", align_corners=False)
        return image_feat + presence * broadcast


class RFNetAdapter(nn.Module):
    """Two-encoder UNet with RFNet-style region-aware fusion at the bottleneck.

    Wraps an existing nnU-Net main backbone (image encoder + decoder) and adds
    a lightweight prior encoder + a single region-aware fusion module at the
    deepest scale. Reconstruction head predicts the prior modality from the
    image bottleneck features.
    """

    def __init__(self, main_backbone: nn.Module, prior_encoder: nn.Module) -> None:
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder
        bottleneck_image = int(self.encoder.output_channels[-1])
        bottleneck_prior = int(self.prior_encoder.output_channels[-1])
        self.fusion = RegionAwareFusion(bottleneck_image, bottleneck_prior)
        # Reconstruction head: predict the prior bottleneck from the image
        # bottleneck. Linear (1x1x1 conv); kept tiny to match RFNet's design.
        self.recon_head = nn.Conv3d(bottleneck_image, bottleneck_prior, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        image = x[:, :1]
        prior = x[:, 1:]
        presence = prior_presence_mask(prior).to(dtype=image.dtype)  # shape [B, 1, 1, 1, 1]

        main_skips = self.encoder(image)
        prior_skips = self.prior_encoder(prior)

        fused_skips = list(main_skips)
        fused_skips[-1] = self.fusion(main_skips[-1], prior_skips[-1], presence)

        seg = self.decoder(fused_skips)
        if return_aux:
            recon = self.recon_head(main_skips[-1])
            # Auxiliary reconstruction target = the actual prior bottleneck;
            # ignored downstream when presence == 0.
            return seg, {"recon_pred": recon, "recon_target": prior_skips[-1].detach(), "presence": presence}
        return seg

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
