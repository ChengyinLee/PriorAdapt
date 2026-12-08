"""Plain nnU-Net v2 trainer under the matched schedule, used for the image-only
reference (image-only datasets) and for PriorAdapt-CC (datasets with the one-hot
prior as extra input channels).

AdamW (lr 5e-4, weight decay 1e-4), cosine decay to 1e-6 over 150 epochs, 250/20
train/val iterations per epoch, twice the nnU-Net plan batch size. The
prior-conditioned trainers and external baselines use the same schedule with
lr 3e-4."""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class _FastAdamWBudgetMixin:
    FAST_NAME = "FastAdamW"
    FAST_NUM_EPOCHS = 200
    FAST_NUM_ITERATIONS_PER_EPOCH = 250
    FAST_NUM_VAL_ITERATIONS_PER_EPOCH = 20
    FAST_INITIAL_LR = 3e-4
    FAST_WEIGHT_DECAY = 1e-4
    FAST_ETA_MIN = 1e-6

    def _apply_fast_budget(self) -> None:
        self.initial_lr = float(self.FAST_INITIAL_LR)
        self.weight_decay = float(self.FAST_WEIGHT_DECAY)
        self.num_epochs = int(self.FAST_NUM_EPOCHS)
        self.num_iterations_per_epoch = int(self.FAST_NUM_ITERATIONS_PER_EPOCH)
        self.num_val_iterations_per_epoch = int(self.FAST_NUM_VAL_ITERATIONS_PER_EPOCH)
        self.print_to_log_file(
            f"Using {self.FAST_NAME}: optimizer=AdamW, scheduler=CosineAnnealingLR, "
            f"lr={self.initial_lr:g}, weight_decay={self.weight_decay:g}, "
            f"epochs={self.num_epochs}, iter/epoch={self.num_iterations_per_epoch}, "
            f"val_iter/epoch={self.num_val_iterations_per_epoch}, eta_min={self.FAST_ETA_MIN:g}",
            also_print_to_console=True,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.initial_lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        lr_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.num_epochs,
            eta_min=self.FAST_ETA_MIN,
        )
        return optimizer, lr_scheduler


class _BatchSizeMultiplierMixin:
    BATCH_SIZE_MULTIPLIER = 2.0

    def _set_batch_size_and_oversample(self):
        super()._set_batch_size_and_oversample()
        multiplier = float(self.BATCH_SIZE_MULTIPLIER)
        if abs(multiplier - 1.0) > 1e-6:
            self.batch_size = max(1, int(round(float(self.batch_size) * multiplier)))
            self.print_to_log_file(
                f"Using batch_size_multiplier={multiplier:g}; batch_size={self.batch_size}",
                also_print_to_console=True,
            )


class nnUNetTrainer_FastAdamW150(_FastAdamWBudgetMixin, nnUNetTrainer):
    FAST_NAME = "nnUNetTrainer_FastAdamW150"
    FAST_NUM_EPOCHS = 150
    FAST_INITIAL_LR = 5e-4

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_budget()


class nnUNetTrainer_FastAdamW150_BS2x(
    _BatchSizeMultiplierMixin,
    nnUNetTrainer_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainer_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
