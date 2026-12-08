from __future__ import annotations

from copy import deepcopy
from pydoc import locate

import torch
import torch.nn.functional as F
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from torch import nn


def resolve_arch_init_kwargs(arch_kwargs: dict, req_import: tuple[str, ...] | list[str]) -> dict:
    resolved = deepcopy(arch_kwargs)
    for key in req_import:
        if resolved.get(key) is not None:
            resolved[key] = locate(resolved[key])
    return resolved


def reduced_feature_channels(channels: list[int] | tuple[int, ...], denominator: float = 4.0) -> list[int]:
    return [max(8, int(round(float(ch) / float(denominator)))) for ch in channels]


def reduce_optional_channels(value, denominator: float = 4.0):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [max(8, int(round(float(item) / float(denominator)))) for item in value]
    return max(8, int(round(float(value) / float(denominator))))


def build_main_backbone(
    configuration_manager,
    input_channels: int,
    num_output_channels: int,
    enable_deep_supervision: bool,
) -> nn.Module:
    return get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        input_channels,
        num_output_channels,
        allow_init=True,
        deep_supervision=enable_deep_supervision,
    )


def build_prior_encoder(
    network_class_name: str,
    resolved_arch_kwargs: dict,
    input_channels: int,
    feature_denominator: float = 4.0,
) -> nn.Module:
    features = reduced_feature_channels(resolved_arch_kwargs["features_per_stage"], denominator=feature_denominator)

    if network_class_name.endswith("PlainConvUNet"):
        return PlainConvEncoder(
            input_channels=input_channels,
            n_stages=resolved_arch_kwargs["n_stages"],
            features_per_stage=features,
            conv_op=resolved_arch_kwargs["conv_op"],
            kernel_sizes=resolved_arch_kwargs["kernel_sizes"],
            strides=resolved_arch_kwargs["strides"],
            n_conv_per_stage=resolved_arch_kwargs["n_conv_per_stage"],
            conv_bias=resolved_arch_kwargs.get("conv_bias", False),
            norm_op=resolved_arch_kwargs.get("norm_op"),
            norm_op_kwargs=resolved_arch_kwargs.get("norm_op_kwargs"),
            dropout_op=resolved_arch_kwargs.get("dropout_op"),
            dropout_op_kwargs=resolved_arch_kwargs.get("dropout_op_kwargs"),
            nonlin=resolved_arch_kwargs.get("nonlin"),
            nonlin_kwargs=resolved_arch_kwargs.get("nonlin_kwargs"),
            return_skips=True,
            nonlin_first=resolved_arch_kwargs.get("nonlin_first", False),
            pool=resolved_arch_kwargs.get("pool", "conv"),
        )

    if network_class_name.endswith("ResidualEncoderUNet"):
        return ResidualEncoder(
            input_channels=input_channels,
            n_stages=resolved_arch_kwargs["n_stages"],
            features_per_stage=features,
            conv_op=resolved_arch_kwargs["conv_op"],
            kernel_sizes=resolved_arch_kwargs["kernel_sizes"],
            strides=resolved_arch_kwargs["strides"],
            n_blocks_per_stage=resolved_arch_kwargs["n_blocks_per_stage"],
            conv_bias=resolved_arch_kwargs.get("conv_bias", False),
            norm_op=resolved_arch_kwargs.get("norm_op"),
            norm_op_kwargs=resolved_arch_kwargs.get("norm_op_kwargs"),
            dropout_op=resolved_arch_kwargs.get("dropout_op"),
            dropout_op_kwargs=resolved_arch_kwargs.get("dropout_op_kwargs"),
            nonlin=resolved_arch_kwargs.get("nonlin"),
            nonlin_kwargs=resolved_arch_kwargs.get("nonlin_kwargs"),
            block=resolved_arch_kwargs.get("block"),
            bottleneck_channels=reduce_optional_channels(resolved_arch_kwargs.get("bottleneck_channels"), denominator=feature_denominator),
            return_skips=True,
            disable_default_stem=resolved_arch_kwargs.get("disable_default_stem", False),
            stem_channels=reduce_optional_channels(resolved_arch_kwargs.get("stem_channels"), denominator=feature_denominator),
            pool_type=resolved_arch_kwargs.get("pool_type", "conv"),
            stochastic_depth_p=resolved_arch_kwargs.get("stochastic_depth_p", 0.0),
            squeeze_excitation=resolved_arch_kwargs.get("squeeze_excitation", False),
            squeeze_excitation_reduction_ratio=resolved_arch_kwargs.get("squeeze_excitation_reduction_ratio", 0.0625),
        )

    raise RuntimeError(f"Unsupported nnU-Net backbone class for PriorAdapt: {network_class_name}")


def init_prioradapt_module(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv3d, nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, a=1e-2)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.InstanceNorm3d, nn.InstanceNorm2d, nn.BatchNorm3d, nn.BatchNorm2d, nn.LayerNorm)):
        if getattr(module, "weight", None) is not None:
            nn.init.ones_(module.weight)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


def init_identity_main_fusion(conv: nn.Conv3d, main_channels: int) -> None:
    if conv.kernel_size != (1, 1, 1):
        raise RuntimeError("Identity fusion init expects a 1x1x1 convolution")

    with torch.no_grad():
        conv.weight.zero_()
        if conv.bias is not None:
            conv.bias.zero_()
        for channel_idx in range(min(main_channels, conv.out_channels)):
            conv.weight[channel_idx, channel_idx, 0, 0, 0] = 1.0


def prior_presence_mask(prior: torch.Tensor) -> torch.Tensor:
    if prior.ndim != 5:
        raise RuntimeError(f"PriorAdapt expects 3D prior tensors, got shape {tuple(prior.shape)}")
    return (prior.abs().amax(dim=(1, 2, 3, 4), keepdim=True) > 0).to(dtype=prior.dtype)


class TokenPool(nn.Module):
    def __init__(self, num_tokens: int):
        super().__init__()
        self.num_tokens = int(num_tokens)
        if self.num_tokens == 8:
            self.grid_size = (2, 2, 2)
        elif self.num_tokens == 64:
            self.grid_size = (4, 4, 4)
        else:
            raise ValueError(f"Unsupported token count: {num_tokens}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise RuntimeError(f"TokenPool expects 3D feature maps, got shape {tuple(x.shape)}")
        pooled = F.adaptive_avg_pool3d(x, self.grid_size)
        return pooled.flatten(2).transpose(1, 2).contiguous()


class ReliabilityGate(nn.Module):
    def __init__(self, feature_channels: int, token_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.token_proj = nn.Linear(token_channels, feature_channels)
        self.gate = nn.Sequential(
            nn.Conv3d(feature_channels * 2, hidden_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(hidden_channels, 1, kernel_size=1, bias=True),
        )
        self.apply(init_prioradapt_module)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, feature_map: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        token_summary = self.token_proj(tokens.mean(dim=1))
        token_summary = token_summary[:, :, None, None, None].expand(-1, -1, *feature_map.shape[2:])
        gate_input = torch.cat((feature_map, token_summary), dim=1)
        return torch.sigmoid(self.gate(gate_input))


class GatedCrossAttention(nn.Module):
    def __init__(self, feature_channels: int, token_channels: int, num_heads: int | None = None):
        super().__init__()
        heads = 2 if num_heads is None and feature_channels % 2 == 0 else 1
        self.token_proj = nn.Linear(token_channels, feature_channels)
        self.query_norm = nn.LayerNorm(feature_channels)
        self.token_norm = nn.LayerNorm(feature_channels)
        self.attn = nn.MultiheadAttention(feature_channels, heads, batch_first=True)
        self.out_proj = nn.Linear(feature_channels, feature_channels)
        self.apply(init_prioradapt_module)

    def forward(
        self,
        feature_map: torch.Tensor,
        tokens: torch.Tensor,
        gate: torch.Tensor,
        scale: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        if isinstance(scale, (int, float)) and abs(float(scale)) < 1e-8:
            return feature_map

        scale_tensor = torch.as_tensor(scale, dtype=feature_map.dtype, device=feature_map.device)

        batch_size, channels = feature_map.shape[:2]
        spatial_shape = feature_map.shape[2:]
        query = feature_map.flatten(2).transpose(1, 2).contiguous()
        query = self.query_norm(query)

        key_value = self.token_proj(tokens)
        key_value = self.token_norm(key_value)
        attn_out, _ = self.attn(query, key_value, key_value, need_weights=False)
        attn_out = self.out_proj(attn_out)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, channels, *spatial_shape)
        return feature_map + (gate * attn_out * scale_tensor)
