"""
Experiment E-05: Horizon Risk Budget Estimation.
Measures empirical violation risk vs normalized prediction horizon eta = Delta / T_c
and validates the decaying risk budget function epsilon(eta) = epsilon_0 * exp(-alpha * max(0, eta - eta_0)).
FR-09, Section 4 compliant.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from ..calibration.conformal import DistributionalCalibrator
from ..link_adaptation.risk_policy import RiskBudgetPolicy
from ..data.generate import SNRSequenceDataset


def run_horizon_risk_analysis(
    gamma_gru_model,
    calibrator: DistributionalCalibrator,
    calib_dataset: SNRSequenceDataset,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator,
    target_bler: float = 0.10,
    fig_dir: str = "results/figures",
    device: str = "cpu",
) -> RiskBudgetPolicy:
    """Fits and validates data-driven Isotonic Risk Budget function epsilon*(eta)."""
    os.makedirs(fig_dir, exist_ok=True)
    gamma_gru_model.eval().to(device)

    histories = calib_dataset.histories.to(device)
    targets = calib_dataset.targets.numpy()
    etas = calib_dataset.etas.numpy()

    with torch.no_grad():
        k_tensor, theta_tensor = gamma_gru_model(histories)
        k_vals = k_tensor.cpu().numpy().flatten()
        theta_vals = theta_tensor.cpu().numpy().flatten()

    policy = RiskBudgetPolicy(target_bler=target_bler)
    policy.fit_from_data(
        etas=etas,
        k_vals=k_vals,
        theta_vals=theta_vals,
        targets=targets,
        calibrator=calibrator,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
    )

    unique_etas = np.sort(np.unique(etas))
    evaluated_eps = [policy.get_risk_budget(e) for e in unique_etas]

    plt.figure(figsize=(7, 5))
    plt.plot(unique_etas, evaluated_eps, "o-", color="forestgreen", lw=2.5, label="Data-Driven Isotonic Risk Budget $\\epsilon^*(\\eta)$")
    plt.axhline(y=target_bler, color="black", linestyle=":", label=f"Base Target $B_{{max}} = {target_bler}$")

    plt.title("Isotonic Horizon Risk Budget $\\epsilon^*(\\eta)$ vs Horizon $\\eta$")
    plt.xlabel("Normalized Prediction Horizon $\\eta = \\Delta / T_c$")
    plt.ylabel("Allowable Risk Budget $\\epsilon^*(\\eta)$")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    out_path = os.path.join(fig_dir, "fig8_horizon_risk_decay.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    return policy

