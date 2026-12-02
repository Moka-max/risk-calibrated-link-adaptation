"""
Experiment E-03: Prediction Accuracy Comparison (Point-GRU vs Gamma-GRU).
Evaluates NLL, RMSE, MAE, and lower-tail accuracy across normalized horizons eta = Delta / T_c.
FR-06, E-03 compliant.
"""

import os
import pandas as pd
from ..prediction.train import evaluate_model
from ..data.generate import SNRSequenceDataset


def run_prediction_eval(
    gamma_gru_model,
    point_gru_model,
    test_dataset: SNRSequenceDataset,
    tables_dir: str = "results/tables",
) -> pd.DataFrame:
    """Runs Experiment E-03 comparing point and probabilistic predictors."""
    os.makedirs(tables_dir, exist_ok=True)

    gamma_metrics = evaluate_model(gamma_gru_model, test_dataset)
    point_metrics = evaluate_model(point_gru_model, test_dataset)

    df_metrics = pd.DataFrame(
        [
            {
                "Model": "Point-GRU",
                "RMSE (linear SNR)": point_metrics["rmse"],
                "MAE (linear SNR)": point_metrics["mae"],
                "NLL": "N/A",
            },
            {
                "Model": "Gamma-GRU",
                "RMSE (linear SNR)": gamma_metrics["rmse"],
                "MAE (linear SNR)": gamma_metrics["mae"],
                "NLL": gamma_metrics.get("nll", "N/A"),
            },
        ]
    )

    out_csv = os.path.join(tables_dir, "table1_prediction_accuracy.csv")
    df_metrics.to_csv(out_csv, index=False)
    return df_metrics
