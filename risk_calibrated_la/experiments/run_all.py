"""
Master execution script running all experiments E-01 through E-09 and Ablations A-01 to A-05.
Generates publication-ready figures in results/figures and tables in results/tables.
"""

import os
import yaml
import torch
import numpy as np

from .channel_validation import run_channel_validation
from .bler_mapping import run_bler_mapping
from .prediction_eval import run_prediction_eval
from .calibration_eval import run_calibration_eval
from .link_adaptation_eval import run_link_adaptation_eval
from .distribution_shift_eval import run_distribution_shift_eval
from .risk_rate_tradeoff import run_risk_rate_tradeoff
from .switching_stability import run_switching_stability
from .ablations import run_ablations

from ..physical_layer.bler_curves import BLEREstimator
from ..data.generate import DatasetGenerator
from ..data.splits import build_and_split_multiregime_dataset
from ..prediction.gamma_gru import GammaGRU
from ..prediction.point_gru import PointGRU
from ..prediction.train import train_model
from ..calibration.conformal import DistributionalCalibrator
from ..link_adaptation.risk_policy import UCBRiskPolicy


def main():
    print("==========================================================================")
    print(" Risk-Calibrated Predictive Link Adaptation - Research Prototype Runner ")
    print("==========================================================================\n")

    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seed = config["data"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    fig_dir = config["paths"]["figures_dir"]
    tables_dir = config["paths"]["tables_dir"]
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[+] Using PyTorch execution device: {device}\n")

    # Step 1: E-01 Channel Validation
    print("--- [Step 1/9] Running E-01: Channel Validation ---")
    val_metrics = run_channel_validation(fig_dir=fig_dir, seed=seed)
    print(f"    Amplitude KS P-Value: {val_metrics['p_val_amp']:.4f}")
    print(f"    Autocorrelation RMSE: {val_metrics['autocorr_rmse']:.6f}\n")

    # Step 2: E-02 BLER Mapping & Threshold Determination
    print("--- [Step 2/9] Running E-02: BLER Mapping & Threshold Determination ---")
    gamma_thresholds = run_bler_mapping(
        target_bler=config["mcs"]["target_bler"],
        fig_dir=fig_dir,
        cache_dir="results/bler_cache",
    )
    bler_estimator = BLEREstimator(block_size_bits=512, cache_dir="results/bler_cache")
    print("    Extracted gamma_m* SNR thresholds (linear):")
    for mcs, val in gamma_thresholds.items():
        print(f"      {mcs}: {val:.3f} (linear) / {10*np.log10(val):.2f} dB")
    print()

    # Step 3: Dataset Generation & Splitting
    print("--- [Step 3/9] Generating & Splitting Multi-Horizon Datasets ---")
    gen = DatasetGenerator(
        history_length=config["data"]["history_length"],
        Ts=config["channel"]["sampling_interval"],
        seed=seed,
    )

    f_D_train = config["channel"]["train_doppler"]
    etas_train = config["data"]["horizons_eta"]

    train_ds, calib_ds, test_ds = build_and_split_multiregime_dataset(
        generator=gen,
        f_D_list=[f_D_train],
        eta_list=etas_train,
        samples_per_regime=1200,
        avg_snr_db=config["channel"]["default_snr_db"],
        train_ratio=config["data"]["train_split"],
        calib_ratio=config["data"]["calib_split"],
        test_ratio=config["data"]["test_split"],
    )
    print(f"    Train samples: {len(train_ds)}, Calib samples: {len(calib_ds)}, Test samples: {len(test_ds)}\n")

    # Step 4: Model Training (Gamma-GRU & Point-GRU)
    print("--- [Step 4/9] Training Predictor Models ---")
    print("    Training Gamma-GRU...")
    gamma_gru = GammaGRU(
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    )
    gamma_gru = train_model(
        model=gamma_gru,
        train_dataset=train_ds,
        val_dataset=calib_ds,
        epochs=config["model"]["epochs"],
        batch_size=config["model"]["batch_size"],
        lr=config["model"]["learning_rate"],
        patience=config["model"]["early_stopping_patience"],
        checkpoint_path=os.path.join(config["paths"]["checkpoints_dir"], "gamma_gru.pt"),
        device=device,
    )

    print("    Training Point-GRU Baseline...")
    point_gru = PointGRU(
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    )
    point_gru = train_model(
        model=point_gru,
        train_dataset=train_ds,
        val_dataset=calib_ds,
        epochs=config["model"]["epochs"],
        batch_size=config["model"]["batch_size"],
        lr=config["model"]["learning_rate"],
        patience=config["model"]["early_stopping_patience"],
        checkpoint_path=os.path.join(config["paths"]["checkpoints_dir"], "point_gru.pt"),
        device=device,
    )
    print("    Model training completed.\n")

    # Step 5: Fit Distributional Calibrator & UCB Risk Budget Policy
    print("--- [Step 5/9] Fitting Calibration & UCB Horizon Risk Budget ---")
    calibrator = DistributionalCalibrator()
    calibrator.fit(model=gamma_gru, calib_dataset=calib_ds, device=device)

    mcs_rates = {k: v["rate"] for k, v in config["mcs"]["schemes"].items()}

    # UCB Risk Policy — fit from per-sample failure events on calibration dataset.
    # Uses the lowest-order MCS threshold as the reference failure event:
    #   I_ref(t) = 1[ gamma_{t+Delta} < gamma_MCS-1* ]
    # Wilson 95% UCB applied per horizon eta.
    sorted_mcs_by_thresh = sorted(gamma_thresholds.keys(), key=lambda m: gamma_thresholds[m])
    ref_mcs = sorted_mcs_by_thresh[0]  # lowest threshold = most conservative
    g_thresh_ref = gamma_thresholds[ref_mcs]

    calib_targets = calib_ds.targets.numpy()
    calib_etas = calib_ds.etas.numpy()
    calib_failures = (calib_targets < g_thresh_ref).astype(float)

    # Training channel statistics for drift detection reference
    f_D_train = float(config["channel"].get("train_doppler", 20.0))
    avg_snr_db_train = float(config["channel"].get("default_snr_db", 10.0))

    risk_policy = UCBRiskPolicy(
        target_bler=config["mcs"]["target_bler"],
        z=1.645,                # one-sided Wilson 95% UCB
        kappa_max=3.0,
        drift_f_D_thresh=0.30,
        drift_snr_db_thresh=2.0,
    )
    risk_policy.fit_ucb(
        etas=calib_etas,
        actual_failures=calib_failures,
        f_D_train=f_D_train,
        snr_mean_train_db=avg_snr_db_train,
    )
    print("    UCB risk budget epsilon_op(eta) fitted (Wilson 95%):")
    for eta_val, eps_val in zip(risk_policy.eta_grid, risk_policy.ucb_grid):
        print(f"      eta={eta_val:.3f}  =>  epsilon_op={eps_val:.4f}")
    print()


    # Step 6: Prediction & Calibration Evaluation (E-03 & E-04)
    print("--- [Step 6/9] Running E-03 (Prediction Accuracy) & E-04 (Calibration Quality) ---")
    df_pred = run_prediction_eval(gamma_gru, point_gru, test_ds, tables_dir=tables_dir)
    print("    Prediction Accuracy Metrics:")
    print(df_pred.to_string(index=False))

    calib_res = run_calibration_eval(gamma_gru, calibrator, test_ds,
                                      gamma_thresholds=gamma_thresholds,
                                      fig_dir=fig_dir, tables_dir=tables_dir, device=device)

    print(f"\n    Uncalibrated ECE: {calib_res['ece_uncalibrated']:.4f} (LT-ECE: {calib_res['lt_ece_uncalibrated']:.4f})")
    print(f"    Calibrated ECE:   {calib_res['ece_calibrated']:.4f} (LT-ECE: {calib_res['lt_ece_calibrated']:.4f})")
    if not np.isnan(calib_res.get("brier_score", float("nan"))):
        print(f"    Failure Risk Brier Score: {calib_res['brier_score']:.4f}\n")
    else:
        print()


    # Step 7: Main Link Adaptation Evaluation (E-06)
    print("--- [Step 7/9] Running E-06: Primary Link Adaptation Evaluation ---")
    mcs_rates = {k: v["rate"] for k, v in config["mcs"]["schemes"].items()}
    df_la = run_link_adaptation_eval(
        gamma_gru_model=gamma_gru,
        point_gru_model=point_gru,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_ds,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        target_bler=config["mcs"]["target_bler"],
        fig_dir=fig_dir,
        tables_dir=tables_dir,
        device=device,
    )
    print("    Link Adaptation evaluation completed. Saved fig4_goodput_vs_horizon.png.\n")

    # Step 8: Distribution Shift Evaluation (E-07), Risk-Rate Trade-off (E-08), Switching (E-09)
    print("--- [Step 8/9] Running Robustness & Stability Experiments (E-07, E-08, E-09) ---")
    run_distribution_shift_eval(
        gamma_gru_model=gamma_gru,
        point_gru_model=point_gru,
        calibrator=calibrator,
        risk_policy=risk_policy,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        target_bler=config["mcs"]["target_bler"],
        fig_dir=fig_dir,
        tables_dir=tables_dir,
        device=device,
    )
    run_risk_rate_tradeoff(
        gamma_gru_model=gamma_gru,
        point_gru_model=point_gru,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_ds,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        fig_dir=fig_dir,
        device=device,
    )
    run_switching_stability(
        gamma_gru_model=gamma_gru,
        point_gru_model=point_gru,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_ds,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        tables_dir=tables_dir,
        device=device,
    )
    print("    Robustness and stability experiments completed.\n")

    # Step 9: Ablation Study (A-01 to A-05)
    print("--- [Step 9/9] Running Ablation Study (A-01 to A-05) ---")
    df_ablation = run_ablations(
        gamma_gru_model=gamma_gru,
        point_gru_model=point_gru,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_ds,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        tables_dir=tables_dir,
        device=device,
    )
    print("    Ablation Results Summary:")
    print(df_ablation.to_string(index=False))

    print("\n==========================================================================")
    print(" ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f" Figures saved to: {os.path.abspath(fig_dir)}")
    print(f" Tables saved to:  {os.path.abspath(tables_dir)}")
    print("==========================================================================\n")


if __name__ == "__main__":
    main()
