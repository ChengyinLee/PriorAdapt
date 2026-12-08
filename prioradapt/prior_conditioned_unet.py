from __future__ import annotations

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    init_identity_main_fusion,
    prior_presence_mask,
)


class PriorConditionedUNet(nn.Module):
    def __init__(self, main_backbone: nn.Module, prior_encoder: nn.Module):
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder

        bottleneck_channels = int(self.encoder.output_channels[-1])
        prior_bottleneck_channels = int(self.prior_encoder.output_channels[-1])
        self.bottleneck_fuse = nn.Conv3d(
            bottleneck_channels + prior_bottleneck_channels,
            bottleneck_channels,
            kernel_size=1,
            bias=True,
        )
        init_identity_main_fusion(self.bottleneck_fuse, bottleneck_channels)

    def forward(self, x: torch.Tensor):
        image = x[:, :1]
        prior = x[:, 1:]
        prior_presence = prior_presence_mask(prior).to(dtype=image.dtype)

        main_skips = self.encoder(image)
        prior_skips = [feature_map * prior_presence for feature_map in self.prior_encoder(prior)]

        fused_skips = list(main_skips)
        fused_bottleneck = self.bottleneck_fuse(torch.cat((main_skips[-1], prior_skips[-1]), dim=1))
        fused_skips[-1] = main_skips[-1] * (1.0 - prior_presence) + fused_bottleneck * prior_presence
        return self.decoder(fused_skips)

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
