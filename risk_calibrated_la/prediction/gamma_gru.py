"""
Gamma-GRU Probabilistic SNR Predictor and Gamma NLL Loss function.
FR-06, FR-07, NFR-03 compliant.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import gamma as scipy_gamma


def gamma_nll_loss(k: torch.Tensor, theta: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Computes exact Gamma Negative Log-Likelihood (NLL) loss.
    L = log(Gamma(k)) + k * log(theta) - (k - 1) * log(gamma) + gamma / theta

    FR-07 compliant.
    """
    k = torch.clamp(k, min=eps)
    theta = torch.clamp(theta, min=eps)
    target = torch.clamp(target, min=eps)

    nll = torch.lgamma(k) + k * torch.log(theta) - (k - 1.0) * torch.log(target) + (target / theta)
    return torch.mean(nll)


class GammaGRU(nn.Module):
    """
    GRU neural network that predicts future SNR Gamma distribution parameters (k_t, theta_t).
    FR-06 compliant.
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1, eps: float = 1e-4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eps = eps

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output head for shape (k) and scale (theta)
        self.head_k = nn.Linear(hidden_dim, 1)
        self.head_theta = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
            x: Tensor of shape (batch_size, sequence_length) or (batch_size, sequence_length, 1).

        Returns:
            (k, theta): Tuple of tensors of shape (batch_size, 1) with k > 0, theta > 0.
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]  # (batch_size, hidden_dim)

        raw_k = self.head_k(last_hidden)
        raw_theta = self.head_theta(last_hidden)

        # Softplus positivity guarantee (FR-06)
        k = F.softplus(raw_k) + self.eps
        theta = F.softplus(raw_theta) + self.eps

        return k, theta

    def predict_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes predictive mean and variance.
        Mean = k * theta, Variance = k * theta^2.
        """
        k, theta = self.forward(x)
        mean = k * theta
        var = k * (theta**2)
        return mean, var

    def cdf(self, gamma_val: float | np.ndarray, k: float | np.ndarray, theta: float | np.ndarray) -> float | np.ndarray:
        """
        Evaluates cumulative distribution function F_Gamma(gamma_val; k, theta).
        Using scipy.stats.gamma(a=k, scale=theta).
        """
        return scipy_gamma.cdf(gamma_val, a=k, scale=theta)
