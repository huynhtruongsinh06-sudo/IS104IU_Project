"""Clean PyTorch implementation of SparseTSF (ICML 2024 Oral / TPAMI 2026).

Reference:
    Lin, S., Lin, W., Wu, W., Chen, H., & Yang, J. (2024).
    "SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters."
    Proceedings of the 41st International Conference on Machine Learning (ICML 2024, Oral).

Architecture (Cross-Period Sparse Forecasting):
    1. Instance mean centering: removes local level shift per lookback window.
    2. 1D sliding convolution aggregation + residual connection:
       kernel_size = 1 + 2 * (period_len // 2), padding = period_len // 2, bias=False.
       Aggregates intra-period neighborhood context and mitigates local spikes/outliers.
    3. Periodic downsampling:
       Splits length-L sequence into `period_len` cross-period sub-sequences of length
       `seg_num_x = seq_len // period_len` (e.g., 720 // 24 = 30 historical days per hour).
    4. Shared sparse cross-period linear projection:
       Maps `seg_num_x -> seg_num_y = pred_len // period_len` with a single bias-free
       Linear layer shared across all 24 diurnal phases (and across channels).
    5. Upsampling + instance mean restoration:
       Reassembles the predicted sub-sequences back to [Batch, pred_len, enc_in].

Parameter budget (period_len=24, seq_len=720, model_type="linear"):
    - H = 24  (seg_num_y = 1): 25 (Conv1d) + 30 * 1 (Linear)  =  55 parameters (< 1k)
    - H = 168 (seg_num_y = 7): 25 (Conv1d) + 30 * 7 (Linear)  = 235 parameters (< 1k)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SparseTSF(nn.Module):
    """Cross-Period Sparse Time Series Forecasting model (<1k trainable parameters)."""

    def __init__(
        self,
        seq_len: int = 720,
        pred_len: int = 24,
        enc_in: int = 1,
        period_len: int = 24,
        model_type: str = "linear",
        d_model: int = 128,
    ) -> None:
        super().__init__()
        if seq_len % period_len != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by period_len ({period_len})")
        if pred_len % period_len != 0:
            raise ValueError(f"pred_len ({pred_len}) must be divisible by period_len ({period_len})")
        if model_type not in ("linear", "mlp"):
            raise ValueError(f"Unsupported model_type={model_type!r}; expected 'linear' or 'mlp'")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.period_len = int(period_len)
        self.model_type = model_type
        self.d_model = int(d_model)

        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len

        kernel_size = 1 + 2 * (self.period_len // 2)
        padding = self.period_len // 2
        self.conv1d = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            padding_mode="zeros",
            bias=False,
        )

        if self.model_type == "linear":
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.seg_num_x, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.seg_num_y),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [Batch, seq_len, enc_in].

        Returns:
            Forecast tensor of shape [Batch, pred_len, enc_in].
        """
        batch_size = x.shape[0]

        # 1. Instance mean centering: [B, L, C] -> [B, C, L]
        seq_mean = torch.mean(x, dim=1, keepdim=True)
        x = (x - seq_mean).permute(0, 2, 1)

        # 2. 1D intra-period smoothing with residual skip connection
        x_flat = x.reshape(-1, 1, self.seq_len)
        x = self.conv1d(x_flat).reshape(batch_size, self.enc_in, self.seq_len) + x

        # 3. Downsampling into `period_len` cross-period sub-sequences
        # [B, C, L] -> [B*C, seg_num_x, period_len] -> [B*C, period_len, seg_num_x]
        y = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)

        # 4. Shared cross-period forecasting: [B*C, period_len, seg_num_x -> seg_num_y]
        if self.model_type == "linear":
            y = self.linear(y)
        else:
            y = self.mlp(y)

        # 5. Upsampling back to [B, pred_len, C] and restoring instance mean
        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.pred_len)
        y = y.permute(0, 2, 1) + seq_mean
        return y


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return exact trainable and total parameter counts plus per-layer breakdown."""
    breakdown = {name: int(p.numel()) for name, p in model.named_parameters()}
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total = int(sum(p.numel() for p in model.parameters()))
    return {
        "trainable_params": trainable,
        "total_params": total,
        "layer_breakdown": breakdown,
    }
