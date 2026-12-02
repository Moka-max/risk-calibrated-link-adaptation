"""
Experiment E-07: Distribution Shift Robustness Evaluation.

Tests performance when test distribution differs from training:
- Doppler sweep: 20 → 50, 100, 200, 500 Hz (Rayleigh).
- Fading model shift: Rayleigh train → Rician (K=6 dB) test.

Key new comparison (Phase 3):
  For B-5 Proposed, runs TWO variants at each condition:
    1. Standard context (f_D_hat = training Doppler 20 Hz) — no drift detection
    2. Drift-aware context (f_D_hat = actual test Doppler) — drift UCB kicks in

This directly tests whether drift detection reduces BLER violations at 200/500 Hz
before the BLER explosion occurs.

FR-12, E-07 compliant.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from scipy.stats import gamma as scipy_gamma
from ..data.generate import DatasetGenerator, SNRSequenceDataset
from ..link_adaptation.baselines import evaluate_all_baselines
from ..link_adaptation.risk_policy import LinkAdaptor
from ..physical_layer.bler_curves import BLEREstimator
from .ieee_style import apply_ieee_style, IEEE_ONE_COLUMN


def run_distribution_shift_eval(
    gamma_gru_model,
    point_gru_model,
    calibrator,
    risk_policy,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator: BLEREstimator,
    target_bler: float = 0.10,
    fig_dir: str = "results/figures",
    tables_dir: str = "results/tables",
    device: str = "cpu",
) -> pd.DataFrame:
    """Runs Experiment E-07 testing distribution shift robustness."""
    os.makedirs(fig_dir, exist_ok=True)
    apply_ieee_style()
    os.makedirs(tables_dir, exist_ok=True)

    gen = DatasetGenerator(history_length=50, seed=123)

    doppler_regimes = [20.0, 50.0, 100.0, 200.0, 500.0]
    shift_results = []

    # Collect sorted MCS list
    sorted_mcs = sorted(mcs_rates.keys(), key=lambda m: mcs_rates[m], reverse=True)
    adaptor = LinkAdaptor(mcs_rates=mcs_rates, gamma_thresholds=gamma_thresholds, target_bler=target_bler)

    # ------------------------------------------------------------------
    # 1. Doppler Distribution Shift (Train 20 Hz → Test higher Doppler)
    # ------------------------------------------------------------------
    for f_D_test in doppler_regimes:
        test_ds = gen.build_multiregime_dataset(
            f_D_list=[f_D_test],
            eta_list=[0.25],
            samples_per_regime=500,
            channel_type="rayleigh",
        )

        # Standard evaluation (all baselines, no explicit drift context)
        res = evaluate_all_baselines(
            gamma_gru_model=gamma_gru_model,
            point_gru_model=point_gru_model,
            calibrator=calibrator,
            risk_policy=risk_policy,
            test_dataset=test_ds,
            mcs_rates=mcs_rates,
            gamma_thresholds=gamma_thresholds,
            bler_estimator=bler_estimator,
            target_bler=target_bler,
            device=device,
        )

        # -- Proposed + Drift UCB (passes true f_D_test into context) --
        proposed_drift_mcs = _run_proposed_drift_aware(
            gamma_gru_model=gamma_gru_model,
            calibrator=calibrator,
            risk_policy=risk_policy,
            adaptor=adaptor,
            test_dataset=test_ds,
            f_D_actual=f_D_test,
            device=device,
        )
        targets_np = test_ds.targets.numpy()
        drift_goodput, drift_bler, drift_viol = _compute_metrics(
            proposed_drift_mcs, targets_np, mcs_rates, bler_estimator, target_bler
        )

        for b_name, metrics in res.items():
            shift_results.append({
                "Shift Type":       "Doppler Shift",
                "Condition":        f"Doppler = {f_D_test} Hz",
                "Baseline":         b_name,
                "Goodput (bps/Hz)": metrics["goodput"],
                "Actual BLER":      metrics["bler"],
                "Violation Rate":   metrics["violation_rate"],
                "Drift UCB Active": False,
            })

        # Add drift-aware proposed as a separate row
        shift_results.append({
            "Shift Type":       "Doppler Shift",
            "Condition":        f"Doppler = {f_D_test} Hz",
            "Baseline":         "B-5: Proposed + Drift UCB",
            "Goodput (bps/Hz)": drift_goodput,
            "Actual BLER":      drift_bler,
            "Violation Rate":   drift_viol,
            "Drift UCB Active": True,
        })

    # ------------------------------------------------------------------
    # 2. Fading Model Shift (Rayleigh Train → Rician Test)
    # ------------------------------------------------------------------
    rician_test_ds = gen.build_multiregime_dataset(
        f_D_list=[50.0],
        eta_list=[0.25],
        samples_per_regime=500,
        channel_type="rician",
        rician_k_db=6.0,
    )
    res_rician = evaluate_all_baselines(
        gamma_gru_model=gamma_gru_model,
        point_gru_model=point_gru_model,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=rician_test_ds,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        target_bler=target_bler,
        device=device,
    )
    proposed_drift_rician = _run_proposed_drift_aware(
        gamma_gru_model=gamma_gru_model,
        calibrator=calibrator,
        risk_policy=risk_policy,
        adaptor=adaptor,
        test_dataset=rician_test_ds,
        f_D_actual=50.0,
        device=device,
    )
    targets_rician = rician_test_ds.targets.numpy()
    d_g, d_b, d_v = _compute_metrics(proposed_drift_rician, targets_rician, mcs_rates, bler_estimator, target_bler)

    for b_name, metrics in res_rician.items():
        shift_results.append({
            "Shift Type":       "Fading Model Shift",
            "Condition":        "Rician (K=6dB)",
            "Baseline":         b_name,
            "Goodput (bps/Hz)": metrics["goodput"],
            "Actual BLER":      metrics["bler"],
            "Violation Rate":   metrics["violation_rate"],
            "Drift UCB Active": False,
        })
    shift_results.append({
        "Shift Type":       "Fading Model Shift",
        "Condition":        "Rician (K=6dB)",
        "Baseline":         "B-5: Proposed + Drift UCB",
        "Goodput (bps/Hz)": d_g,
        "Actual BLER":      d_b,
        "Violation Rate":   d_v,
        "Drift UCB Active": True,
    })

    df_shift = pd.DataFrame(shift_results)
    df_shift.to_csv(os.path.join(tables_dir, "table3_distribution_shift.csv"), index=False)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    _plot_doppler_sweep(df_shift, doppler_regimes, fig_dir)
    _plot_bler_vs_doppler(df_shift, doppler_regimes, target_bler, fig_dir)

    return df_shift


# ---------------------------------------------------------------------------
# Drift-aware proposed method evaluation
# ---------------------------------------------------------------------------

def _run_proposed_drift_aware(
    gamma_gru_model,
    calibrator,
    risk_policy,
    adaptor: LinkAdaptor,
    test_dataset: SNRSequenceDataset,
    f_D_actual: float,
    device: str = "cpu",
) -> list[str]:
    """
    Runs B-5 Proposed with the *actual* test Doppler fed into the context dict,
    so the drift-aware UCB tightening fires when f_D_actual >> f_D_train.
    """
    gamma_gru_model.eval().to(device)
    histories = test_dataset.histories.to(device)
    etas = test_dataset.etas.numpy()
    histories_np = histories.cpu().numpy()
    N = len(etas)

    with torch.no_grad():
        k_tensor, theta_tensor = gamma_gru_model(histories)
        k_vals = k_tensor.cpu().numpy().flatten()
        theta_vals = theta_tensor.cpu().numpy().flatten()

    selected = []
    for i in range(N):
        k, th = k_vals[i], theta_vals[i]
        eta = etas[i]

        recent_snr_lin = histories_np[i, -10:].flatten()
        recent_snr_lin = recent_snr_lin[recent_snr_lin > 0]
        snr_mean_db_i = float(10.0 * np.log10(np.mean(recent_snr_lin) + 1e-12)) if len(recent_snr_lin) > 0 else 10.0

        # Pass true test f_D so drift detector sees the actual mismatch
        context = {"f_D_hat": f_D_actual, "snr_mean_hat_db": snr_mean_db_i}

        def pred_cdf(g_val, _k=k, _th=th):
            return calibrator.calibrated_cdf(g_val, k=_k, theta=_th)

        sel_m, _, _ = adaptor.select_mcs(
            predicted_cdf_fn=pred_cdf,
            eta=eta,
            risk_budget_policy=risk_policy,
            context=context,
        )
        selected.append(sel_m)
    return selected


def _compute_metrics(
    selected_mcs: list[str],
    targets: np.ndarray,
    mcs_rates: dict[str, float],
    bler_estimator: BLEREstimator,
    target_bler: float,
) -> tuple[float, float, float]:
    """Returns (goodput, mean_bler, violation_rate) for a given MCS sequence."""
    rates = np.array([mcs_rates[m] for m in selected_mcs])
    blers = np.array([bler_estimator.get_actual_bler(m, g) for m, g in zip(selected_mcs, targets)])
    goodput = float(np.mean(rates * (1.0 - blers)))
    mean_bler = float(np.mean(blers))
    violation_rate = float(np.mean(blers > target_bler))
    return goodput, mean_bler, violation_rate


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_doppler_sweep(df_shift: pd.DataFrame, doppler_regimes: list, fig_dir: str):
    """Goodput vs Doppler for key baselines including drift-UCB variant (IEEE single-column)."""
    df_doppler = df_shift[df_shift["Shift Type"] == "Doppler Shift"].copy()
    df_doppler["f_D_val"] = df_doppler["Condition"].apply(lambda c: float(c.split("=")[1].split("Hz")[0].strip()))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))

    plot_lines = {
        "B-2: Instantaneous-CSI":     ("#7570b3", "^-",  1.1, 3.5, "B-2: Inst-CSI", False),
        "B-3: Point-Prediction GRU":  ("#d95f02", "v--", 1.1, 3.5, "B-3: Point-GRU", False),
        "B-4: Gamma-GRU + Fixed Risk":("#e7298a", "D:",  1.1, 3.5, "B-4: Fixed Risk", False),
        "B-5: Proposed Method":        ("#1b9e77", "o-",  1.6, 4.5, "B-5: Proposed", False),
        "B-5: Proposed + Drift UCB":   ("#005a32", "s--", 1.6, 4.0, "Proposed + Drift", True),
    }
    for b, (color, style, lw, ms, label, drift) in plot_lines.items():
        sub = df_doppler[df_doppler["Baseline"] == b].sort_values("f_D_val")
        if sub.empty:
            continue
        ax.plot(sub["f_D_val"].values, sub["Goodput (bps/Hz)"].values, style, color=color,
                lw=lw, ms=ms, label=label, zorder=4 if drift else 3)

    ax.axvline(x=20.0, color="#888888", linestyle=":", lw=1.0, label=r"Train $f_D$ (20 Hz)")
    ax.set_title(r"Goodput vs. Doppler Shift (Train $f_D=20$ Hz)")
    ax.set_xlabel(r"Test Doppler Frequency $f_D$ (Hz)")
    ax.set_ylabel("Goodput (bps/Hz)")
    ax.legend(fontsize=6.5, loc="lower left", framealpha=0.88, handletextpad=0.2, borderpad=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_distribution_shift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_bler_vs_doppler(df_shift: pd.DataFrame, doppler_regimes: list, target_bler: float, fig_dir: str):
    """BLER vs Doppler — showing drift UCB prevents BLER explosion (IEEE single-column)."""
    df_doppler = df_shift[df_shift["Shift Type"] == "Doppler Shift"].copy()
    df_doppler["f_D_val"] = df_doppler["Condition"].apply(lambda c: float(c.split("=")[1].split("Hz")[0].strip()))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))

    plot_lines = {
        "B-5: Proposed Method":        ("#1b9e77", "o-",  1.4, 4.0, "Proposed (no drift ctrl)"),
        "B-5: Proposed + Drift UCB":   ("#005a32", "s--", 1.6, 4.0, "Proposed + Drift UCB"),
        "B-3: Point-Prediction GRU":   ("#d95f02", "v-.", 1.1, 3.5, "Point-GRU"),
        "B-6: 3GPP OLLA Baseline":     ("#1f78b4", "X:",  1.1, 4.0, "OLLA"),
    }
    for b, (color, style, lw, ms, label) in plot_lines.items():
        sub = df_doppler[df_doppler["Baseline"] == b].sort_values("f_D_val")
        if sub.empty:
            continue
        ax.plot(sub["f_D_val"].values, sub["Actual BLER"].values, style, color=color, lw=lw, ms=ms, label=label)

    ax.axhline(y=target_bler, color="black", linestyle="--", lw=1.2, label=f"$B_{{\\max}}={target_bler}$")
    ax.axvline(x=20.0, color="#888888", linestyle=":", lw=1.0, label=r"Train $f_D$ (20 Hz)")
    ax.set_title(r"BLER vs. Doppler — Drift Tightening")
    ax.set_xlabel(r"Test Doppler Frequency $f_D$ (Hz)")
    ax.set_ylabel("Actual BLER")
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.88, handletextpad=0.2, borderpad=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5b_bler_vs_doppler_drift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

