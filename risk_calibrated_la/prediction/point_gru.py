"""
Point-Prediction GRU baseline model (B-3).
Predicts point estimate hat_gamma_{t+Delta} trained with MSE loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointGRU(nn.Module):
    """GRU neural network predicting a single point estimate of future SNR."""

    def __init__(self, input_dim: int = 1, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
            x: (batch_size, sequence_length) or (batch_size, sequence_length, 1).

        Returns:
            pred_gamma: (batch_size, 1) non-negative predicted SNR.
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        raw_pred = self.fc(last_hidden)

        # Enforce non-negativity
        pred_gamma = F.softplus(raw_pred)
        return pred_gamma
