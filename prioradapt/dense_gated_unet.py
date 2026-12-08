"""PriorAdapt-DRG network: dense reliability-gated decoder fusion.

DRG uses 8-token global gated cross-attention at decoder stage 0 (where global
context is the right inductive bias) and dense per-voxel gated residual fusion
from the prior encoder's feature map at matching resolution at decoder stages 1
and 2. No pooling, no token bottleneck at the dense stages.

The reliability loss in PriorConditionedTrainerBase resizes the target to each
gate's resolution already, so extending to additional stages is free.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    GatedCrossAttention,
    ReliabilityGate,
    TokenPool,
    init_prioradapt_module,
    prior_presence_mask,
)


class DenseGatedFusion(nn.Module):
    """Per-voxel gated residual fusion between a decoder feature map and a
    prior-encoder feature map at matching spatial resolution.

        prior_proj = Conv1x1(prior_feature)          # project to main channels
        gate       = sigmoid(Conv3x3(cat(main, prior_proj)) -> 1 channel)
        out        = main + scale * gate * prior_proj

    `prior_proj` is zero-initialised and `gate` has bias -2 (sigmoid ~0.12), so
    at init the fusion is a near-identity on the main feature and has to earn
    its way in. The returned gate is used by the reliability loss.
    """

    def __init__(
        self,
        feature_channels: int,
        prior_channels: int,
        hidden_channels: int = 32,
        gate_init_bias: float = -2.0,
    ) -> None:
        super().__init__()
        self.prior_proj = nn.Conv3d(prior_channels, feature_channels, kernel_size=1, bias=True)
        self.gate = nn.Sequential(
            nn.Conv3d(feature_channels * 2, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(hidden_channels, 1, kernel_size=1, bias=True),
        )
        self.apply(init_prioradapt_module)
        # Identity-ish at init: prior contribution starts at zero magnitude, gate near 0.12.
        nn.init.zeros_(self.prior_proj.weight)
        nn.init.zeros_(self.prior_proj.bias)
        nn.init.constant_(self.gate[-1].bias, gate_init_bias)

    def forward(
        self,
        feature_map: torch.Tensor,
        prior_feature: torch.Tensor,
        prior_presence: torch.Tensor | None = None,
        scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prior_proj = self.prior_proj(prior_feature)
        if prior_presence is not None:
            prior_proj = prior_proj * prior_presence
        gate_input = torch.cat((feature_map, prior_proj), dim=1)
        gate = torch.sigmoid(self.gate(gate_input))
        if prior_presence is not None:
            gate = gate * prior_presence

        if isinstance(scale, (int, float)) and abs(float(scale)) < 1e-8:
            # Skip the multiply but still return the gate so the reliability loss has a signal.
            return feature_map, gate

        scale_tensor = torch.as_tensor(scale, dtype=feature_map.dtype, device=feature_map.device)
        fused = feature_map + scale_tensor * gate * prior_proj
        return fused, gate


class DenseGatedUNet(nn.Module):
    """PriorAdapt-DRG network.

    - Decoder stage 0 (coarsest): 8-token global gated cross-attention.
    - Decoder stages in ``dense_stages`` (default 1, 2): dense per-voxel gated
      residual fusion with the prior encoder feature map at matching
      resolution.
    - All gates are multiplied by a per-volume prior_presence indicator so that
      absent priors produce zero fusion.
    - ``set_local_conditioning_scale(s)`` scales the dense fusions during the
      curriculum warmup (driven by the trainer).
    """

    def __init__(
        self,
        main_backbone: nn.Module,
        prior_encoder: nn.Module,
        dense_stages: Iterable[int] = (1, 2),
    ) -> None:
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder

        decoder_stage_channels = list(self.encoder.output_channels[:-1])[::-1]
        prior_channels = list(self.prior_encoder.output_channels)

        if len(decoder_stage_channels) < 2:
            raise RuntimeError("DenseGatedUNet requires at least two decoder stages")

        self.global_token_pool = TokenPool(8)
        self.global_gate = ReliabilityGate(decoder_stage_channels[0], prior_channels[-1])
        self.global_attention = GatedCrossAttention(decoder_stage_channels[0], prior_channels[-1])

        max_dense_stage = len(decoder_stage_channels) - 1
        requested_stages = tuple(int(s) for s in dense_stages)
        filtered_stages = tuple(s for s in requested_stages if 1 <= s <= max_dense_stage)
        # Only fall back to stage 1 if the caller requested at least one stage but all were
        # filtered out by the depth check. An explicit empty `dense_stages=()` is honoured so
        # the "no dense fusion" ablation can disable stages 1 and 2 entirely (stage-0 global
        # token conditioning still runs).
        if requested_stages and not filtered_stages:
            filtered_stages = (1,)

        self.dense_stages = tuple(sorted(set(filtered_stages)))
        self.dense_fusions = nn.ModuleDict()
        for stage_idx in self.dense_stages:
            feat_ch = decoder_stage_channels[stage_idx]
            # Decoder stage `stage_idx` output resolution matches prior_skips[-(stage_idx+2)].
            prior_level = -(stage_idx + 2)
            prior_ch = prior_channels[prior_level]
            self.dense_fusions[str(stage_idx)] = DenseGatedFusion(feat_ch, prior_ch)

        self.local_conditioning_scale = 1.0

    def set_local_conditioning_scale(self, scale: float) -> None:
        self.local_conditioning_scale = float(scale)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        image = x[:, :1]
        prior = x[:, 1:]
        prior_presence = prior_presence_mask(prior).to(dtype=image.dtype)

        main_skips = self.encoder(image)
        prior_skips = [feature_map * prior_presence for feature_map in self.prior_encoder(prior)]

        lres_input = main_skips[-1]
        seg_outputs: list[torch.Tensor] = []
        gate_outputs: list[torch.Tensor] = []

        for stage_idx in range(len(self.decoder.stages)):
            current = self.decoder.transpconvs[stage_idx](lres_input)
            current = torch.cat((current, main_skips[-(stage_idx + 2)]), dim=1)
            current = self.decoder.stages[stage_idx](current)

            if stage_idx == 0:
                tokens = self.global_token_pool(prior_skips[-1])
                gate = self.global_gate(current, tokens) * prior_presence
                current = self.global_attention(current, tokens, gate, scale=1.0)
                gate_outputs.append(gate)
            elif stage_idx in self.dense_stages:
                prior_feat = prior_skips[-(stage_idx + 2)]
                fusion = self.dense_fusions[str(stage_idx)]
                current, gate = fusion(
                    current,
                    prior_feat,
                    prior_presence=prior_presence,
                    scale=self.local_conditioning_scale,
                )
                gate_outputs.append(gate)

            if self.decoder.deep_supervision:
                seg_outputs.append(self.decoder.seg_layers[stage_idx](current))
            elif stage_idx == (len(self.decoder.stages) - 1):
                seg_outputs.append(self.decoder.seg_layers[-1](current))
            lres_input = current

        seg_outputs = seg_outputs[::-1]
        result = seg_outputs if self.decoder.deep_supervision else seg_outputs[0]
        if return_aux:
            return result, {"gate_maps": gate_outputs}
        return result

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
