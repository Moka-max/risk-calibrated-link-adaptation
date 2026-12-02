"""
Experiment E-08: Risk-Rate Trade-off Analysis.
Plots Goodput vs BLER Violation Rate for varying risk targets.
E-08 compliant.
"""

import os
import matplotlib.pyplot as plt
from ..data.generate import SNRSequenceDataset
from ..physical_layer.bler_curves import BLEREstimator
from ..link_adaptation.baselines import evaluate_all_baselines
from .ieee_style import apply_ieee_style, IEEE_ONE_COLUMN


def run_risk_rate_tradeoff(
    gamma_gru_model,
    point_gru_model,
    calibrator,
    risk_policy,
    test_dataset: SNRSequenceDataset,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator: BLEREstimator,
    fig_dir: str = "results/figures",
    device: str = "cpu",
):
    """Runs Experiment E-08 plotting Goodput vs BLER Violation Rate (IEEE single-column)."""
    apply_ieee_style()
    os.makedirs(fig_dir, exist_ok=True)

    risk_targets = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
    proposed_gp = []
    proposed_viol = []
    fixed_gp = []
    fixed_viol = []

    for eps in risk_targets:
        res = evaluate_all_baselines(
            gamma_gru_model=gamma_gru_model,
            point_gru_model=point_gru_model,
            calibrator=calibrator,
            risk_policy=risk_policy,
            test_dataset=test_dataset,
            mcs_rates=mcs_rates,
            gamma_thresholds=gamma_thresholds,
            bler_estimator=bler_estimator,
            target_bler=eps,
            device=device,
        )

        proposed_gp.append(res["B-5: Proposed Method"]["goodput"])
        proposed_viol.append(res["B-5: Proposed Method"]["violation_rate"])
        fixed_gp.append(res["B-4: Gamma-GRU + Fixed Risk"]["goodput"])
        fixed_viol.append(res["B-4: Gamma-GRU + Fixed Risk"]["violation_rate"])

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(proposed_viol, proposed_gp, "o-", color="#1b9e77", lw=1.5, ms=4.5, label="B-5: Proposed")
    ax.plot(fixed_viol, fixed_gp, "s--", color="#e7298a", lw=1.3, ms=4.0, label="B-4: Fixed Risk")

    ax.set_title("Risk–Rate Trade-off")
    ax.set_xlabel("BLER Violation Rate")
    ax.set_ylabel("Goodput (bps/Hz)")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "fig6_risk_rate_tradeoff.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
