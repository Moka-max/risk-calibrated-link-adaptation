"""
Experiment E-09: MCS Switching Stability Analysis.
Measures switching frequency and policy stability.
E-09 compliant.
"""

import os
import pandas as pd
from ..data.generate import SNRSequenceDataset
from ..physical_layer.bler_curves import BLEREstimator
from ..link_adaptation.baselines import evaluate_all_baselines


def run_switching_stability(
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
    """Runs Experiment E-09 measuring switching rates across baselines."""
    os.makedirs(tables_dir, exist_ok=True)

    res = evaluate_all_baselines(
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

    rows = []
    for b_name, m_dict in res.items():
        rows.append(
            {
                "Baseline": b_name,
                "Switching Rate": m_dict["switching_rate"],
                "Spectral Efficiency (bps/Hz)": m_dict["spectral_efficiency"],
                "Goodput (bps/Hz)": m_dict["goodput"],
                "Actual BLER": m_dict["bler"],
            }
        )

    df_sw = pd.DataFrame(rows)
    df_sw.to_csv(os.path.join(tables_dir, "table4_switching_stability.csv"), index=False)
    return df_sw
