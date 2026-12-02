"""
Calibration diagnostic tools: ECE, Lower-Tail ECE, Failure Risk Calibration, and Reliability Diagrams.
Audit C & Section 6 compliance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_pit_values(targets: np.ndarray, cdf_fn) -> np.ndarray:
    """Computes Probability Integral Transform values u_i = F(gamma_i)."""
    return cdf_fn(targets)


def compute_ece(pit_values: np.ndarray, num_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) for CDF calibration.
    ECE = sum_{b=1}^B (|freq_b - 1/B| * (1/B))
    """
    hist, bin_edges = np.histogram(pit_values, bins=num_bins, range=(0.0, 1.0))
    n = len(pit_values)
    observed_freq = hist / n
    expected_freq = 1.0 / num_bins

    ece = np.sum(np.abs(observed_freq - expected_freq))
    return float(ece)


def lower_tail_calibration_error(pit_values: np.ndarray, tail_threshold: float = 0.20, num_bins: int = 5) -> float:
    """
    Computes Lower-Tail ECE (LT-ECE) for p <= tail_threshold (e.g. p <= 0.20).
    Focuses specifically on the lower tail driving MCS link failure.
    """
    tail_mask = pit_values <= tail_threshold
    if np.sum(tail_mask) == 0:
        return 0.0

    bins = np.linspace(0.0, tail_threshold, num_bins + 1)
    n_tail = np.sum(tail_mask)
    hist, _ = np.histogram(pit_values[tail_mask], bins=bins)

    expected_per_bin = n_tail / num_bins
    lt_ece = np.sum(np.abs(hist - expected_per_bin)) / n_tail
    return float(lt_ece)


def evaluate_failure_risk_calibration(
    predicted_risks: np.ndarray,
    actual_failures: np.ndarray,
    target_probabilities: list[float] = [0.01, 0.05, 0.10, 0.20],
) -> pd.DataFrame:
    """
    Computes P(failure | P_hat_f approx p) for p in target_probabilities.
    Connects calibration directly to physical link failure risk.
    Section 6 compliant.
    """
    rows = []
    for p in target_probabilities:
        # Define bin window around target probability p
        lower_bound = max(0.0, p - 0.03)
        upper_bound = min(1.0, p + 0.03)

        mask = (predicted_risks >= lower_bound) & (predicted_risks <= upper_bound)
        count = np.sum(mask)

        if count > 0:
            obs_fail = float(np.mean(actual_failures[mask]))
            mean_pred = float(np.mean(predicted_risks[mask]))
        else:
            obs_fail = np.nan
            mean_pred = p

        rows.append(
            {
                "Target Probability (p)": p,
                "Mean Predicted Risk": mean_pred,
                "Observed Physical Failure Rate": obs_fail,
                "Sample Count": int(count),
            }
        )

    return pd.DataFrame(rows)


def plot_reliability_diagram(
    uncalibrated_pit: np.ndarray,
    calibrated_pit: np.ndarray,
    fig_dir: str = "results/figures",
):
    """
    Plots Reliability Diagram: Predicted Probability vs Observed Frequency.
    Audit C compliance.
    """
    os.makedirs(fig_dir, exist_ok=True)
    num_bins = 10
    bin_centers = np.linspace(0.05, 0.95, num_bins)

    uncal_hist, _ = np.histogram(uncalibrated_pit, bins=num_bins, range=(0.0, 1.0))
    cal_hist, _ = np.histogram(calibrated_pit, bins=num_bins, range=(0.0, 1.0))

    uncal_freq = uncal_hist / len(uncalibrated_pit)
    cal_freq = cal_hist / len(calibrated_pit)

    plt.figure(figsize=(7, 5))
    plt.bar(bin_centers - 0.015, uncal_freq, width=0.03, alpha=0.7, color="crimson", label="Uncalibrated Gamma-GRU")
    plt.bar(bin_centers + 0.015, cal_freq, width=0.03, alpha=0.7, color="forestgreen", label="Calibrated Gamma-GRU (Proposed)")
    plt.axhline(y=1.0 / num_bins, color="black", linestyle="--", lw=2, label="Ideal Calibration")

    plt.title("Reliability Diagram: Predicted Quantile vs Observed Frequency")
    plt.xlabel("Predicted Quantile Bin Center ($p$)")
    plt.ylabel("Observed Bin Density")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    out_path = os.path.join(fig_dir, "fig7_reliability_diagram.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
