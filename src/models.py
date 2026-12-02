"""
Lightweight causal black-box hysteresis compensation models for P62 Stage 0.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalLSTM(nn.Module):
    """Lightweight 2-layer causal LSTM mapping sensor stream x[0..k] -> force p_hat[k]."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, num_layers: int = 2, dropout: float = 0.0, warmup: int = 12):
        super().__init__()
        self.warmup = warmup
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strictly causal warmup by replicating x[:, 0:1, :] (matches CausalCNN1D replicate padding)
        if self.warmup > 0:
            prefix = x[:, :1, :].expand(-1, self.warmup, -1)
            x_in = torch.cat([prefix, x], dim=1)
            h, _ = self.lstm(x_in)
            h = h[:, self.warmup:, :]
        else:
            h, _ = self.lstm(x)
        return self.head(h).squeeze(-1)


class CausalConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], strictly causal left-only replicate/zero padding
        x = F.pad(x, (self.pad, 0), mode="replicate")
        return F.relu(self.conv(x))


class CausalCNN1D(nn.Module):
    """Lightweight 3-layer causal dilated 1D-CNN (receptive field = 29 steps)."""

    def __init__(self, in_dim: int, channels: int = 32, kernel_size: int = 5):
        super().__init__()
        self.block1 = CausalConvBlock(in_dim, channels, kernel_size=kernel_size, dilation=1)
        self.block2 = CausalConvBlock(channels, channels, kernel_size=kernel_size, dilation=2)
        self.block3 = CausalConvBlock(channels, channels, kernel_size=kernel_size, dilation=4)
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> out: [B, T]
        h = x.transpose(1, 2)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        return self.head(h).squeeze(1)


def build_model(model_type: str, in_dim: int) -> nn.Module:
    if model_type == "lstm":
        return CausalLSTM(in_dim=in_dim, hidden_dim=48, num_layers=2, dropout=0.0)
    if model_type == "cnn1d":
        return CausalCNN1D(in_dim=in_dim, channels=32, kernel_size=5)
    raise ValueError(f"Unknown model_type: {model_type}")
