from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion
from torch import autocast
from torch._dynamo import OptimizedModule

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context


class PriorConditionedTrainerBase(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = 0.2
        self.prior_corruption_prob = 0.3
        self.prior_clean_prob = 0.5
        self.reliability_loss_weight = 0.1

    def _unwrap_network(self):
        module = self.network
        while True:
            if hasattr(module, "module"):
                module = module.module
                continue
            if isinstance(module, OptimizedModule) and hasattr(module, "_orig_mod"):
                module = module._orig_mod
                continue
            break
        return module

    def _curriculum_warmup_epochs(self) -> int:
        return int(min(50, 0.2 * self.num_epochs))

    def _curriculum_ramp_epochs(self) -> int:
        return int(min(50, 0.2 * self.num_epochs))

    def _local_conditioning_scale(self) -> float:
        warmup_epochs = self._curriculum_warmup_epochs()
        ramp_epochs = self._curriculum_ramp_epochs()
        if self.current_epoch < warmup_epochs:
            return 0.0
        if ramp_epochs <= 0:
            return 1.0
        if self.current_epoch >= warmup_epochs + ramp_epochs:
            return 1.0
        return float(self.current_epoch - warmup_epochs) / float(ramp_epochs)

    def _reliability_loss_active(self) -> bool:
        return self.current_epoch >= self._curriculum_warmup_epochs()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        module = self._unwrap_network()
        if hasattr(module, "set_local_conditioning_scale"):
            module.set_local_conditioning_scale(self._local_conditioning_scale())

    @staticmethod
    def _translate_binary_mask(mask: np.ndarray, shifts: tuple[int, int, int]) -> np.ndarray:
        result = np.zeros_like(mask, dtype=mask.dtype)
        src_slices = []
        dst_slices = []
        for dim, shift in enumerate(shifts):
            if shift >= 0:
                src_start = 0
                src_end = mask.shape[dim] - shift
                dst_start = shift
                dst_end = mask.shape[dim]
            else:
                src_start = -shift
                src_end = mask.shape[dim]
                dst_start = 0
                dst_end = mask.shape[dim] + shift
            if src_end <= src_start or dst_end <= dst_start:
                return result
            src_slices.append(slice(src_start, src_end))
            dst_slices.append(slice(dst_start, dst_end))
        result[tuple(dst_slices)] = mask[tuple(src_slices)]
        return result

    def _corrupt_prior_sample(self, prior_sample: torch.Tensor) -> np.ndarray:
        prior_np = prior_sample.detach().cpu().numpy().astype(np.uint8)
        radius = int(np.random.randint(1, 9))
        shifts = tuple(int(np.random.randint(-10, 11)) for _ in range(3))
        use_dilation = bool(np.random.rand() < 0.5)

        corrupted_channels = []
        for channel_idx in range(prior_np.shape[0]):
            channel = prior_np[channel_idx] > 0
            if use_dilation:
                channel = binary_dilation(channel, iterations=radius)
            else:
                channel = binary_erosion(channel, iterations=radius)
            channel = self._translate_binary_mask(channel.astype(np.uint8), shifts)
            corrupted_channels.append(channel.astype(np.float32))
        return np.stack(corrupted_channels, axis=0)

    @staticmethod
    def _extract_fullres_target(target):
        return target[0] if isinstance(target, list) else target

    @staticmethod
    def _labelmap_to_onehot(label_map: torch.Tensor, num_prior_channels: int) -> torch.Tensor:
        if label_map.ndim == 5:
            label_map = label_map[:, 0]
        elif label_map.ndim == 4 and label_map.shape[0] == 1:
            label_map = label_map[0]
        label_map = label_map.long()
        return torch.stack([(label_map == class_idx).float() for class_idx in range(1, num_prior_channels + 1)], dim=0)

    def _build_reliability_target_for_sample(
        self,
        degraded_prior: torch.Tensor,
        target_sample: torch.Tensor,
        prior_available: bool,
        dropped_out: bool,
    ) -> torch.Tensor:
        spatial_shape = degraded_prior.shape[1:]
        if (not prior_available) or dropped_out:
            return torch.zeros((1, *spatial_shape), dtype=torch.float32)

        gt_onehot = self._labelmap_to_onehot(target_sample, degraded_prior.shape[0]).to(degraded_prior.dtype)
        agreement = 1.0 - torch.abs(degraded_prior - gt_onehot).mean(dim=0, keepdim=True)
        agreement = agreement[None]
        agreement = F.avg_pool3d(agreement, kernel_size=3, stride=1, padding=1)
        return agreement[0].clamp_(0.0, 1.0)

    def _apply_prior_conditioning(self, data: torch.Tensor, target, compute_reliability_targets: bool):
        if data.shape[1] <= 1:
            return data, None

        conditioned = data.clone()
        fullres_target = self._extract_fullres_target(target) if compute_reliability_targets else None
        reliability_targets = [] if compute_reliability_targets else None
        warmup_only = self.current_epoch < self._curriculum_warmup_epochs()

        for batch_idx in range(conditioned.shape[0]):
            original_prior = (conditioned[batch_idx, 1:] > 0.5).float()
            prior_available = bool(original_prior.sum().item() > 0)
            dropped_out = warmup_only or (not prior_available)

            if dropped_out:
                degraded_prior = torch.zeros_like(original_prior)
            else:
                draw = float(np.random.rand())
                if draw < self.prior_dropout_prob:
                    degraded_prior = torch.zeros_like(original_prior)
                    dropped_out = True
                elif draw < self.prior_dropout_prob + self.prior_corruption_prob:
                    degraded_prior_np = self._corrupt_prior_sample(original_prior)
                    degraded_prior = torch.from_numpy(degraded_prior_np).to(dtype=conditioned.dtype)
                else:
                    degraded_prior = original_prior.to(dtype=conditioned.dtype)

            conditioned[batch_idx, 1:] = degraded_prior

            if compute_reliability_targets:
                reliability_targets.append(
                    self._build_reliability_target_for_sample(
                        degraded_prior.float(),
                        fullres_target[batch_idx],
                        prior_available=prior_available and (not warmup_only),
                        dropped_out=dropped_out,
                    )
                )

        if reliability_targets is None:
            return conditioned, None
        return conditioned, torch.stack(reliability_targets, dim=0)

    def _move_target_to_device(self, target):
        if isinstance(target, list):
            return [item.to(self.device, non_blocking=True) for item in target]
        return target.to(self.device, non_blocking=True)

    def _optimizer_step(self, loss: torch.Tensor) -> None:
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

    def train_step(self, batch: dict) -> dict:
        data, _ = self._apply_prior_conditioning(batch["data"], batch["target"], compute_reliability_targets=False)
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            loss = self.loss(output, target)

        self._optimizer_step(loss)
        return {"loss": loss.detach().cpu().numpy()}

    def _compute_reliability_loss(self, gate_maps: list[torch.Tensor], reliability_target: torch.Tensor) -> torch.Tensor:
        if len(gate_maps) == 0:
            return torch.zeros((), dtype=reliability_target.dtype, device=reliability_target.device)

        losses = []
        for gate in gate_maps:
            resized_target = F.interpolate(
                reliability_target,
                size=gate.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
            losses.append(F.mse_loss(gate, resized_target))
        return torch.stack(losses).mean()
