"""nnU-Net trainer wrapping MONAI's SwinUNETR as the image-only backbone.

An external image-only baseline tracking
Rokuss et al. 2024 Table 2's single-timepoint comparison set (nnUNet, SwinUNETR).
SwinUNETR processes the image alone — prior channels are dropped at the
trainer-level forward, never reaching the backbone.

SwinUNETR requires each spatial dimension to be divisible by 32 (default
``2 ** (1 + len(depths))`` with ``patch_size = 2`` and 4 stages). nnU-Net's
plan patch sizes are not always 32-multiples (D1 Pancreas: 56x192x192). We
wrap SwinUNETR with a pad-then-crop wrapper that pads the input on the right
of each spatial dim to the next 32-multiple and crops the output back.

Schedule: matched fast-BS2x (AdamW lr 3e-4, weight decay 1e-4, cosine to 1e-6,
150 epochs, 250/20 train/val iters per epoch, batch size doubled). The
matched-schedule comparison isolates architectural inductive bias under our
budget; SwinUNETR's published recipes typically use longer schedules and may
benefit from more epochs at native rate, as noted in the paper.
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from monai.networks.nets import SwinUNETR

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptFastBudget import (
    _PriorAdaptFastAdamWMixin,
    _PriorAdaptV2BatchSizeMultiplierMixin,
)
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)


SWINUNETR_DIVISOR = 32  # default config: patch_size=2, depths=(2,2,2,2), window_size=7


def _next_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _pad_to_divisor(x: torch.Tensor, divisor: int) -> Tuple[torch.Tensor, List[int]]:
    """Right-pad each spatial dim of x (NCDHW) to a multiple of `divisor`.

    Returns the padded tensor and the padding amounts per spatial dim
    (same order as input shape: depth, height, width).
    """
    *_, d, h, w = x.shape
    new = (_next_multiple(d, divisor), _next_multiple(h, divisor), _next_multiple(w, divisor))
    pad = [new[2] - w, 0, new[1] - h, 0, new[0] - d, 0]  # F.pad order: last dim first, (left,right) per dim
    if any(p > 0 for p in pad[::2]):
        x = F.pad(x, pad, mode="constant", value=0)
    return x, [new[0] - d, new[1] - h, new[2] - w]


def _unpad(y: torch.Tensor, pad_amounts: List[int]) -> torch.Tensor:
    """Crop right-padding from each spatial dim of y (NCDHW)."""
    pd, ph, pw = pad_amounts
    if pd == 0 and ph == 0 and pw == 0:
        return y
    *_, d, h, w = y.shape
    return y[..., : d - pd, : h - ph, : w - pw]


class _DSAttr(nn.Module):
    """Tiny attribute carrier so nnU-Net's
    ``set_deep_supervision_enabled`` (which does ``mod.decoder.deep_supervision = ...``)
    can toggle our wrapper's deep-supervision state.
    """

    def __init__(self) -> None:
        super().__init__()
        self.deep_supervision = True


class SwinUNETRPaddedWrapper(nn.Module):
    """Pads input to a 32-multiple, runs SwinUNETR, crops the output back.

    For nnU-Net's deep-supervision interface, this wrapper returns a list of
    ``num_ds_levels`` tensors, each obtained by trilinear-down-sampling the
    SwinUNETR output. SwinUNETR has no native deep-supervision, but matching
    nnU-Net's convention lets us reuse the loss / scheduler unchanged.

    Exposes a stub ``decoder`` submodule with a ``deep_supervision`` flag so
    the upstream ``nnUNetTrainer.set_deep_supervision_enabled`` plumbing
    (which writes ``self.network.decoder.deep_supervision`` directly) works
    on this wrapper without modification.
    """

    def __init__(
        self,
        net: nn.Module,
        deep_supervision_scales: Iterable[Iterable[float]] | None,
        divisor: int = SWINUNETR_DIVISOR,
    ) -> None:
        super().__init__()
        self.net = net
        self.divisor = divisor
        # Store as list of 3-tuples; ``None`` means deep supervision disabled.
        if deep_supervision_scales is not None:
            self._ds_scales = [tuple(float(s) for s in lvl) for lvl in deep_supervision_scales]
        else:
            self._ds_scales = None
        # nnU-Net's trainer toggles deep supervision via
        # ``mod.decoder.deep_supervision = bool``; we mirror that surface.
        self.decoder = _DSAttr()
        self.decoder.deep_supervision = self._ds_scales is not None

    def forward(self, x: torch.Tensor):
        # SwinUNETR is image-only: drop any extra prior channels at the wrapper
        # boundary so the network is consistent across train (image-only
        # datasets) and inference (potentially run against the PriorOneHot
        # datasets if the corruption-sweep script invokes it).
        if x.shape[1] > 1:
            x = x[:, :1].contiguous()
        x_padded, pad = _pad_to_divisor(x, self.divisor)
        y_padded = self.net(x_padded)
        y = _unpad(y_padded, pad)
        # Honour the runtime ``decoder.deep_supervision`` toggle; nnU-Net's
        # validator turns this off for inference.
        if self._ds_scales is None or not self.decoder.deep_supervision:
            return y
        outs = []
        for scale in self._ds_scales:
            if all(abs(s - 1.0) < 1e-6 for s in scale):
                outs.append(y)
            else:
                target_size = tuple(max(1, int(round(s * d))) for s, d in zip(scale, y.shape[2:]))
                outs.append(F.interpolate(y, size=target_size, mode="trilinear", align_corners=False))
        return outs


class nnUNetTrainerSwinUNETR(nnUNetTrainer):
    """SwinUNETR baseline — image-only, drops prior channels in the train step.

    The default nnU-Net data pipeline yields a tensor of shape
    [B, 1+K, D, H, W] when training on the *PriorOneHot dataset variants
    (image + K prior channels). Since SwinUNETR is image-only, we slice the
    image channel inside ``train_step``/``validation_step``-equivalent hooks.
    Equivalently, we configure the trainer for the *non*-PriorOneHot dataset
    variants (Dataset501/502/505) where there is only the image channel; this
    is what the launcher does. This subclass keeps the trainer agnostic to
    which dataset is used and slices defensively.
    """

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        # Always image-only: ignore extra prior channels by configuring SwinUNETR
        # with in_channels=1.
        net = SwinUNETR(
            in_channels=1,
            out_channels=num_output_channels,
            feature_size=48,
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            use_checkpoint=False,
            spatial_dims=3,
        )
        ds_scales = None
        if enable_deep_supervision:
            ds_scales = configuration_manager.pool_op_kernel_sizes
            # Convert pool_op_kernel_sizes (cumulative downsamplings) to scales [1, 0.5, 0.25, ...]
            # by interpreting them the same way nnU-Net does in its default trainer.
            # nnU-Net's _get_deep_supervision_scales accumulates strides; we mirror it.
            scales: List[Tuple[float, float, float]] = [(1.0, 1.0, 1.0)]
            cum = [1.0, 1.0, 1.0]
            for kern in ds_scales[1:]:
                cum = [c / k for c, k in zip(cum, kern)]
                scales.append(tuple(cum))
            ds_scales = scales
        return SwinUNETRPaddedWrapper(net, ds_scales)

    def _slice_image_only(self, data: torch.Tensor) -> torch.Tensor:
        if data.shape[1] > 1:
            return data[:, :1].contiguous()
        return data

    def train_step(self, batch: dict) -> dict:
        batch = dict(batch)
        batch["data"] = self._slice_image_only(batch["data"])
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        batch = dict(batch)
        batch["data"] = self._slice_image_only(batch["data"])
        return super().validation_step(batch)


class nnUNetTrainerSwinUNETR_FastAdamW150(_PriorAdaptFastAdamWMixin, nnUNetTrainerSwinUNETR):
    FAST_NAME = "nnUNetTrainerSwinUNETR_FastAdamW150"
    FAST_NUM_EPOCHS = 150

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerSwinUNETR_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerSwinUNETR_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerSwinUNETR_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
