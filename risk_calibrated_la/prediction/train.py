"""
Training and evaluation pipeline for Gamma-GRU and Point-GRU predictors.
NFR-01, NFR-03 compliant.
"""

import os
import torch
from torch.utils.data import DataLoader
from .gamma_gru import GammaGRU, gamma_nll_loss
from .point_gru import PointGRU
from ..data.generate import SNRSequenceDataset


def train_model(
    model: torch.nn.Module,
    train_dataset: SNRSequenceDataset,
    val_dataset: SNRSequenceDataset,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 5,
    checkpoint_path: str | None = None,
    device: str = "cpu",
) -> torch.nn.Module:
    """
    Trains GammaGRU (with NLL loss) or PointGRU (with MSE loss).

    Includes NaN detection, early stopping, and checkpoint saving.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    patience_counter = 0

    is_gamma = isinstance(model, GammaGRU)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0

        for batch in train_loader:
            histories = batch["history"].to(device)
            targets = batch["target"].to(device).unsqueeze(-1)

            optimizer.zero_grad()

            if is_gamma:
                k, theta = model(histories)
                loss = gamma_nll_loss(k, theta, targets)
            else:
                pred = model(histories)
                loss = torch.nn.functional.mse_loss(pred, targets)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN or Inf encountered during training at epoch {epoch}!")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item() * len(targets)

        train_loss = train_loss_sum / len(train_dataset)

        # Validation phase
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                histories = batch["history"].to(device)
                targets = batch["target"].to(device).unsqueeze(-1)

                if is_gamma:
                    k, theta = model(histories)
                    loss = gamma_nll_loss(k, theta, targets)
                else:
                    pred = model(histories)
                    loss = torch.nn.functional.mse_loss(pred, targets)

                val_loss_sum += loss.item() * len(targets)

        val_loss = val_loss_sum / len(val_dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            if checkpoint_path:
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))

    return model


def evaluate_model(
    model: torch.nn.Module,
    test_dataset: SNRSequenceDataset,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluates model performance metrics (NLL, RMSE, MAE)."""
    model.eval()
    model.to(device)
    loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    is_gamma = isinstance(model, GammaGRU)
    total_nll = 0.0
    total_sq_err = 0.0
    total_abs_err = 0.0
    count = 0

    with torch.no_grad():
        for batch in loader:
            histories = batch["history"].to(device)
            targets = batch["target"].to(device).unsqueeze(-1)
            b_size = len(targets)
            count += b_size

            if is_gamma:
                k, theta = model(histories)
                nll = gamma_nll_loss(k, theta, targets)
                total_nll += nll.item() * b_size
                pred_mean = k * theta
            else:
                pred_mean = model(histories)

            sq_err = torch.sum((pred_mean - targets) ** 2).item()
            abs_err = torch.sum(torch.abs(pred_mean - targets)).item()

            total_sq_err += sq_err
            total_abs_err += abs_err

    metrics = {
        "rmse": (total_sq_err / count) ** 0.5,
        "mae": total_abs_err / count,
    }
    if is_gamma:
        metrics["nll"] = total_nll / count

    return metrics
