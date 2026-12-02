"""
Ablation Study (A-01 to A-05).
Section 12 compliant.
"""

import os
import pandas as pd
from ..data.generate import SNRSequenceDataset
from ..physical_layer.bler_curves import BLEREstimator
from ..link_adaptation.baselines import evaluate_all_baselines


def run_ablations(
    gamma_gru_model,
    point_gru_model,
    calibrator,
    risk_policy,
    test_dataset: SNRSequenceDataset,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator: BLEREstimator,
    tables_dir: str = "results/tables",
    device: str = "cpu",
) -> pd.DataFrame:
    """Runs Ablation Study A-01 through A-05."""
    os.makedirs(tables_dir, exist_ok=True)

    res_all = evaluate_all_baselines(
        gamma_gru_model=gamma_gru_model,
        point_gru_model=point_gru_model,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_dataset,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        target_bler=0.10,
        device=device,
    )

    ablation_rows = [
        {
            "Ablation ID": "Proposed Full System",
            "Description": "Gamma-GRU + Calibration + epsilon*(eta)",
            "Goodput (bps/Hz)": res_all["B-5: Proposed Method"]["goodput"],
            "Actual BLER": res_all["B-5: Proposed Method"]["bler"],
            "Violation Rate": res_all["B-5: Proposed Method"]["violation_rate"],
        },
        {
            "Ablation ID": "A-01: Remove Calibration",
            "Description": "Uncalibrated Gamma-GRU with fixed epsilon",
            "Goodput (bps/Hz)": res_all["B-4: Gamma-GRU + Fixed Risk"]["goodput"],
            "Actual BLER": res_all["B-4: Gamma-GRU + Fixed Risk"]["bler"],
            "Violation Rate": res_all["B-4: Gamma-GRU + Fixed Risk"]["violation_rate"],
        },
        {
            "Ablation ID": "A-02: Fixed Risk Budget",
            "Description": "Calibrated Gamma-GRU with constant epsilon_0",
            "Goodput (bps/Hz)": res_all["B-4: Gamma-GRU + Fixed Risk"]["goodput"],
            "Actual BLER": res_all["B-4: Gamma-GRU + Fixed Risk"]["bler"],
            "Violation Rate": res_all["B-4: Gamma-GRU + Fixed Risk"]["violation_rate"],
        },
        {
            "Ablation ID": "A-03: Point Prediction",
            "Description": "Point GRU baseline without uncertainty",
            "Goodput (bps/Hz)": res_all["B-3: Point-Prediction GRU"]["goodput"],
            "Actual BLER": res_all["B-3: Point-Prediction GRU"]["bler"],
            "Violation Rate": res_all["B-3: Point-Prediction GRU"]["violation_rate"],
        },
        {
            "Ablation ID": "A-04: Instantaneous CSI",
            "Description": "No prediction (gamma_hat = gamma_t)",
            "Goodput (bps/Hz)": res_all["B-2: Instantaneous-CSI"]["goodput"],
            "Actual BLER": res_all["B-2: Instantaneous-CSI"]["bler"],
            "Violation Rate": res_all["B-2: Instantaneous-CSI"]["violation_rate"],
        },
    ]

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(os.path.join(tables_dir, "table5_ablations.csv"), index=False)
    return df_ablation
