"""
Experiment E-04: Calibration Quality Evaluation.
Compares uncalibrated vs calibrated Gamma-GRU across prediction horizons.
Generates PIT histograms, Reliability Diagram, Failure Risk Calibration Table, and computes ECE & LT-ECE metrics.
FR-08, Audit C, Section 6 compliant.

Failure Risk Calibration (Table 6):
  - Correct event:  I_m(t) = 1[ gamma_{t+Delta} < gamma_m* ]
  - Predicted risk: q_m(t) = F_tilde_t(gamma_m*)  (calibrated lower-tail CDF)
  - Compare q_m(t) vs I_m(t) via Brier score, ECE, and reliability diagram.
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import gamma as scipy_gamma
from ..calibration.conformal import DistributionalCalibrator
from ..calibration.diagnostics import (
    compute_ece,
    lower_tail_calibration_error,
    plot_reliability_diagram,
    evaluate_failure_risk_calibration,
)
from ..data.generate import SNRSequenceDataset
from .ieee_style import apply_ieee_style


def run_calibration_eval(
    gamma_gru_model,
    calibrator: DistributionalCalibrator,
    test_dataset: SNRSequenceDataset,
    gamma_thresholds: dict[str, float] | None = None,
    fig_dir: str = "results/figures",
    tables_dir: str = "results/tables",
    device: str = "cpu",
) -> dict[str, float]:
    """
    Runs Experiment E-04 evaluating calibration quality.

    Key fix: failure risk calibration now uses the correct physical event:
        I_m(t) = 1[ gamma_{t+Delta} < gamma_m* ]
    against the predicted risk:
        q_m(t) = F_tilde_t(gamma_m*)  (calibrated lower-tail CDF at SNR threshold)
    """
    apply_ieee_style()
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    gamma_gru_model.eval().to(device)

    histories = test_dataset.histories.to(device)
    targets = test_dataset.targets.numpy()
    etas = test_dataset.etas.numpy()
    N = len(targets)

    with torch.no_grad():
        k_tensor, theta_tensor = gamma_gru_model(histories)
        k_vals = k_tensor.cpu().numpy().flatten()
        theta_vals = theta_tensor.cpu().numpy().flatten()

    # --- Global PIT-based Calibration Metrics ---
    # Uncalibrated PIT values u = F_hat(gamma)
    u_uncalibrated = scipy_gamma.cdf(targets, a=k_vals, scale=theta_vals)
    u_uncalibrated = np.clip(u_uncalibrated, 1e-6, 1.0 - 1e-6)

    # Calibrated PIT values u_cal = C(u)
    u_calibrated = calibrator.calibrated_cdf(targets, k=k_vals, theta=theta_vals)
    u_calibrated = np.clip(u_calibrated, 1e-6, 1.0 - 1e-6)

    ece_uncal = compute_ece(u_uncalibrated)
    ece_cal = compute_ece(u_calibrated)
    lt_ece_uncal = lower_tail_calibration_error(u_uncalibrated, tail_threshold=0.20)
    lt_ece_cal = lower_tail_calibration_error(u_calibrated, tail_threshold=0.20)

    # --- CORRECT Failure Risk Calibration (Table 6) ---
    # For each sample, compute per-MCS physical failure event and predicted risk.
    # The event is: I_m(t) = 1[ gamma_{t+Delta} < gamma_m* ]
    # The predicted risk is: q_m(t) = F_tilde_t(gamma_m*)
    all_rows = []
    mcs_labels = []
    all_predicted_risks = []
    all_actual_failures = []

    if gamma_thresholds is not None:
        mcs_names = sorted(gamma_thresholds.keys())
        unique_etas = np.sort(np.unique(etas))

        for mcs_name in mcs_names:
            g_thresh = gamma_thresholds[mcs_name]

            # Per-sample physical failure event: I_m(t) = 1[gamma < gamma_m*]
            actual_failures_m = (targets < g_thresh).astype(float)

            # Per-sample predicted failure risk: q_m(t) = F_tilde_t(gamma_m*)
            predicted_risks_m = np.array([
                calibrator.calibrated_cdf(g_thresh, k=k_vals[i], theta=theta_vals[i])
                for i in range(N)
            ])
            predicted_risks_m = np.clip(predicted_risks_m, 1e-6, 1.0 - 1e-6)

            mcs_labels.extend([mcs_name] * N)
            all_predicted_risks.extend(predicted_risks_m.tolist())
            all_actual_failures.extend(actual_failures_m.tolist())

            # Brier score for this MCS: MSE(q_m, I_m)
            brier = float(np.mean((predicted_risks_m - actual_failures_m) ** 2))
            mean_obs_fail = float(np.mean(actual_failures_m))
            mean_pred_risk = float(np.mean(predicted_risks_m))

            # Per-horizon breakdown
            for eta_val in unique_etas:
                eta_mask = np.isclose(etas, eta_val, rtol=1e-2, atol=1e-2)
                if np.sum(eta_mask) == 0:
                    continue
                obs_fail_eta = float(np.mean(actual_failures_m[eta_mask]))
                pred_risk_eta = float(np.mean(predicted_risks_m[eta_mask]))
                brier_eta = float(np.mean((predicted_risks_m[eta_mask] - actual_failures_m[eta_mask]) ** 2))
                n_eta = int(np.sum(eta_mask))

                all_rows.append({
                    "MCS": mcs_name,
                    "SNR Threshold (dB)": round(10 * np.log10(g_thresh), 2),
                    "Horizon eta": round(float(eta_val), 3),
                    "Mean Predicted Risk q_m": round(pred_risk_eta, 4),
                    "Observed Failure Rate I_m": round(obs_fail_eta, 4),
                    "Prediction Error (pred - obs)": round(pred_risk_eta - obs_fail_eta, 4),
                    "Brier Score": round(brier_eta, 4),
                    "Sample Count": n_eta,
                })

        df_failure_cal = pd.DataFrame(all_rows)
        df_failure_cal.to_csv(os.path.join(tables_dir, "table6_failure_risk_calibration.csv"), index=False)

        # Also produce the aggregate ECE-style reliability table (predicted vs observed)
        all_predicted_risks = np.array(all_predicted_risks)
        all_actual_failures = np.array(all_actual_failures)
        df_risk_ece = evaluate_failure_risk_calibration(
            predicted_risks=all_predicted_risks,
            actual_failures=all_actual_failures,
            target_probabilities=[0.01, 0.05, 0.10, 0.20],
        )

        # Compute aggregate Brier score
        total_brier = float(np.mean((all_predicted_risks - all_actual_failures) ** 2))

        # Plot Failure Risk Reliability Diagram (Fig 7)
        _plot_failure_risk_reliability(all_predicted_risks, all_actual_failures, fig_dir)

    else:
        # Fallback: write a placeholder noting fix required
        df_failure_cal = pd.DataFrame([{"Note": "gamma_thresholds not provided; skipped per-MCS calibration"}])
        df_failure_cal.to_csv(os.path.join(tables_dir, "table6_failure_risk_calibration.csv"), index=False)
        total_brier = float("nan")

    # --- Plot PIT Histograms (Fig 3: IEEE 2-column width: 7.16 in) ---
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))

    axes[0].hist(u_uncalibrated, bins=15, density=True, alpha=0.6, color="#d62728", edgecolor="#333333", linewidth=0.6)
    axes[0].axhline(y=1.0, color="black", linestyle="--", lw=1.2, label="Ideal Uniform(0,1)")
    axes[0].set_title(f"(a) Uncalibrated Gamma-GRU (ECE: {ece_uncal:.3f})")
    axes[0].set_xlabel(r"PIT Value $u = \hat{F}(\gamma)$")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper right", fontsize=7.5)

    axes[1].hist(u_calibrated, bins=15, density=True, alpha=0.6, color="#2ca02c", edgecolor="#333333", linewidth=0.6)
    axes[1].axhline(y=1.0, color="black", linestyle="--", lw=1.2, label="Ideal Uniform(0,1)")
    axes[1].set_title(f"(b) Calibrated (Proposed) (ECE: {ece_cal:.3f})")
    axes[1].set_xlabel(r"Calibrated PIT Value $\tilde{u} = \tilde{F}(\gamma)$")
    axes[1].set_ylabel("Density")
    axes[1].legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "fig3_calibration_pit.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "ece_uncalibrated": ece_uncal,
        "ece_calibrated": ece_cal,
        "lt_ece_uncalibrated": lt_ece_uncal,
        "lt_ece_calibrated": lt_ece_cal,
        "brier_score": total_brier if gamma_thresholds is not None else float("nan"),
    }


def _plot_failure_risk_reliability(
    predicted_risks: np.ndarray,
    actual_failures: np.ndarray,
    fig_dir: str = "results/figures",
    num_bins: int = 10,
):
    """
    Plots reliability diagram for failure risk (IEEE single column: 3.5 in):
    Predicted failure risk q_m(t) vs. Observed failure frequency I_m(t).
    Perfect calibration = diagonal line.
    """
    os.makedirs(fig_dir, exist_ok=True)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    obs_rates = []
    pred_means = []
    counts = []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (predicted_risks >= lo) & (predicted_risks < hi)
        n = np.sum(mask)
        if n > 0:
            obs_rates.append(float(np.mean(actual_failures[mask])))
            pred_means.append(float(np.mean(predicted_risks[mask])))
        else:
            obs_rates.append(float("nan"))
            pred_means.append(float(bin_centers[len(obs_rates) - 1]))
        counts.append(int(n))

    pred_means = np.array(pred_means)
    obs_rates = np.array(obs_rates)

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal Calibration")
    valid = ~np.isnan(obs_rates)
    ax.scatter(pred_means[valid], obs_rates[valid], color="#1b9e77", s=35, zorder=5, label="Observed Risk")
    ax.plot(pred_means[valid], obs_rates[valid], "-o", color="#1b9e77", lw=1.2, ms=4, alpha=0.8)

    ax.set_title(r"Failure Risk Reliability ($q_m$ vs. $I_m$)")
    ax.set_xlabel(r"Mean Predicted Risk $q_m(t) = \tilde{F}_t(\gamma_m^*)$")
    ax.set_ylabel(r"Observed Failure Rate $\hat{P}(I_m = 1)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "fig7_reliability_diagram.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

