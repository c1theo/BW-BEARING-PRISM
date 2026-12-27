"""Causal 1D-CNN + BiLSTM + Attention Sequence Encoder (BWBearingSeqNet) and Differentiable
Asymmetric IEEE PHM 2012 Prognostic Loss for FEMTO-ST PRONOSTIA Bearing RUL Prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AsymmetricPHM2012Loss(nn.Module):
    """Differentiable asymmetric loss matching IEEE PHM 2012 risk asymmetry (late error 4x costlier).

    Operates in log1p(RUL_seconds) space:
      d = y_hat_log - y_true_log
      d > 0 => late/dangerous over-prediction (weighted 2.5x)
      d <= 0 => early/safe under-prediction (weighted 1.0x)
    """

    def __init__(self, late_weight: float = 2.5, delta: float = 0.5):
        super().__init__()
        self.late_weight = float(late_weight)
        self.delta = float(delta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        d = pred - target
        abs_d = torch.abs(d)
        huber = torch.where(abs_d < self.delta, 0.5 * d * d / self.delta, abs_d - 0.5 * self.delta)
        w = torch.where(d > 0.0, self.late_weight, 1.0)
        return torch.mean(w * huber)


class BWBearingSeqNet(nn.Module):
    """Compact GroupNorm 1D-CNN + BiLSTM + Attention sequence model over causal bearing health trajectories."""

    def __init__(self, in_dim: int, hidden: int = 24, dropout: float = 0.35):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        g, _ = self.lstm(h)
        w = torch.softmax(self.attn(g), dim=1)
        s_attn = (g * w).sum(dim=1)
        s_last = g[:, -1, :]
        return self.head(torch.cat([s_attn, s_last], dim=1)).squeeze(-1)
