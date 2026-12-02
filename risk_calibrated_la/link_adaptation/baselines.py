"""
Implementation and Comparative Evaluation of Baselines B-1 to B-5.
Section 9 & Section 10 compliant.
Physically grounded using exact coded BLER curves B_m(gamma).
"""

import numpy as np
import torch
from scipy.stats import gamma as scipy_gamma
from ..prediction.gamma_gru import GammaGRU
from ..prediction.point_gru import PointGRU
from ..calibration.conformal import DistributionalCalibrator
from .risk_policy import RiskBudgetPolicy, LinkAdaptor
from ..physical_layer.bler_curves import BLEREstimator
from ..data.generate import SNRSequenceDataset


def evaluate_all_baselines(
    gamma_gru_model: GammaGRU,
    point_gru_model: PointGRU,
    calibrator: DistributionalCalibrator,
    risk_policy: RiskBudgetPolicy,
    test_dataset: SNRSequenceDataset,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator: BLEREstimator,
    target_bler: float = 0.10,
    device: str = "cpu",
) -> dict[str, dict[str, float]]:
    """
    Evaluates Baselines B-1 through B-5 over test_dataset using physical BLER curves B_m(gamma).

    Returns dictionary mapping baseline name -> metrics dict:
    - goodput (bps/Hz)
    - bler (actual mean coded block error rate)
    - violation_rate (fraction of transmissions where BLER > target_bler)
    - spectral_efficiency (mean selected rate)
    - switching_rate (fraction of time steps where MCS changed)
    """
    adaptor = LinkAdaptor(mcs_rates=mcs_rates, gamma_thresholds=gamma_thresholds, target_bler=target_bler)

    gamma_gru_model.eval().to(device)
    point_gru_model.eval().to(device)

    histories = test_dataset.histories.to(device)
    targets = test_dataset.targets.numpy()  # True future SNR gamma_{t+Delta}
    etas = test_dataset.etas.numpy()
    f_Ds = test_dataset.f_Ds.numpy() if hasattr(test_dataset, 'f_Ds') else np.full(len(targets), 20.0)
    N = len(targets)

    # Get model predictions
    with torch.no_grad():
        k_tensor, theta_tensor = gamma_gru_model(histories)
        k_vals = k_tensor.cpu().numpy().flatten()
        theta_vals = theta_tensor.cpu().numpy().flatten()

        point_preds = point_gru_model(histories).cpu().numpy().flatten()

    histories_np = histories.cpu().numpy()
    last_snr_inst = histories_np[:, -1].flatten()
    sorted_mcs = sorted(mcs_rates.keys(), key=lambda m: mcs_rates[m], reverse=True)

    results = {}

    def simulate_policy_decisions(selected_mcs_list: list[str]) -> dict[str, float]:
        rates = np.array([mcs_rates[m] for m in selected_mcs_list])

        # Calculate actual physical BLER for every decision at actual future SNR gamma_target
        actual_blers = np.zeros(N)
        for i in range(N):
            m_name = selected_mcs_list[i]
            snr_actual = targets[i]
            actual_blers[i] = bler_estimator.get_actual_bler(m_name, snr_actual)

        # Physical metrics
        mean_bler = np.mean(actual_blers)
        violation_rate = np.mean(actual_blers > target_bler)

        # Goodput = Average delivered rate: R_m * (1 - BLER_m(gamma))
        goodput = np.mean(rates * (1.0 - actual_blers))
        spectral_eff = np.mean(rates)

        # Switching rate
        switches = 0
        for i in range(1, len(selected_mcs_list)):
            if selected_mcs_list[i] != selected_mcs_list[i - 1]:
                switches += 1
        switching_rate = switches / max(1, N - 1)

        return {
            "goodput": float(goodput),
            "bler": float(mean_bler),
            "violation_rate": float(violation_rate),
            "spectral_efficiency": float(spectral_eff),
            "switching_rate": float(switching_rate),
            # Return raw lists for bootstrap CI (episode-level resampling)
            "selected_mcs": list(selected_mcs_list),
        }

    # B-1: Fixed MCS (MCS-2 QPSK 1/2)
    b1_mcs = ["MCS-2"] * N
    results["B-1: Fixed MCS"] = simulate_policy_decisions(b1_mcs)

    # B-2: Instantaneous CSI (gamma_hat = gamma_t)
    b2_mcs = []
    for i in range(N):
        curr_snr = last_snr_inst[i]
        sel = sorted_mcs[-1]  # fallback
        for m in sorted_mcs:
            if curr_snr >= gamma_thresholds[m]:
                sel = m
                break
        b2_mcs.append(sel)
    results["B-2: Instantaneous-CSI"] = simulate_policy_decisions(b2_mcs)

    # B-3: Point-Prediction GRU
    b3_mcs = []
    for i in range(N):
        p_snr = point_preds[i]
        sel = sorted_mcs[-1]
        for m in sorted_mcs:
            if p_snr >= gamma_thresholds[m]:
                sel = m
                break
        b3_mcs.append(sel)
    results["B-3: Point-Prediction GRU"] = simulate_policy_decisions(b3_mcs)

    # B-4: Gamma-GRU + Fixed Risk (uncalibrated / fixed epsilon_0 = 0.10)
    b4_mcs = []
    for i in range(N):
        k, th = k_vals[i], theta_vals[i]
        sel = sorted_mcs[-1]
        for m in sorted_mcs:
            g_th = gamma_thresholds[m]
            pf = float(scipy_gamma.cdf(g_th, a=k, scale=th))
            if pf <= target_bler:
                sel = m
                break
        b4_mcs.append(sel)
    results["B-4: Gamma-GRU + Fixed Risk"] = simulate_policy_decisions(b4_mcs)

    # B-5: Proposed Method (Gamma-GRU + Calibration + UCB Horizon Risk Budget + Drift Detection)
    b5_mcs = []
    for i in range(N):
        k, th = k_vals[i], theta_vals[i]
        eta = etas[i]

        # Build runtime context for drift-aware tightening
        # f_D_hat: use per-sample Doppler stored in dataset
        f_D_hat_i = float(f_Ds[i]) if len(f_Ds) > i else 20.0
        # snr_mean_hat_db: sliding-window mean SNR from recent history (last 10 samples)
        recent_snr_lin = histories_np[i, -10:].flatten()
        recent_snr_lin = recent_snr_lin[recent_snr_lin > 0]
        snr_mean_db_i = float(10.0 * np.log10(np.mean(recent_snr_lin) + 1e-12)) if len(recent_snr_lin) > 0 else 10.0

        context = {"f_D_hat": f_D_hat_i, "snr_mean_hat_db": snr_mean_db_i}

        def pred_cdf(g_val, _k=k, _th=th):
            return calibrator.calibrated_cdf(g_val, k=_k, theta=_th)

        sel_m, _, _ = adaptor.select_mcs(
            predicted_cdf_fn=pred_cdf,
            eta=eta,
            risk_budget_policy=risk_policy,
            context=context,
        )
        b5_mcs.append(sel_m)
    results["B-5: Proposed Method"] = simulate_policy_decisions(b5_mcs)

    # B-6: 3GPP Outer-Loop Link Adaptation (OLLA)
    # Maintains dynamic SNR backoff Delta_OLLA updated based on ACK/NACK feedback:
    # Delta_down = Delta_up * (target_bler / (1 - target_bler))
    delta_up = 1.0  # dB step up on NACK
    delta_down = delta_up * (target_bler / (1.0 - target_bler))
    oll_offset = 0.0  # initial SNR offset in dB

    b6_mcs = []
    for i in range(N):
        curr_snr_db = 10.0 * np.log10(max(1e-5, last_snr_inst[i]))
        effective_snr_db = curr_snr_db - oll_offset
        effective_snr_lin = 10.0 ** (effective_snr_db / 10.0)

        sel = sorted_mcs[-1]
        for m in sorted_mcs:
            if effective_snr_lin >= gamma_thresholds[m]:
                sel = m
                break
        b6_mcs.append(sel)

        # Update OLLA offset based on physical outcome at target future SNR
        snr_actual = targets[i]
        actual_bler_i = bler_estimator.get_actual_bler(sel, snr_actual)
        # Random transmission outcome sampled from actual BLER
        tx_failed = (np.random.rand() < actual_bler_i)
        if tx_failed:
            oll_offset += delta_up
        else:
            oll_offset = max(0.0, oll_offset - delta_down)

    results["B-6: 3GPP OLLA Baseline"] = simulate_policy_decisions(b6_mcs)

    # B-7: Conservative Fallback Baseline
    # Uses Instantaneous CSI when eta <= 0.5, and forces conservative MCS-1 (BPSK 1/2) when eta > 0.5
    b7_mcs = []
    for i in range(N):
        eta = etas[i]
        if eta <= 0.5:
            curr_snr = last_snr_inst[i]
            sel = sorted_mcs[-1]
            for m in sorted_mcs:
                if curr_snr >= gamma_thresholds[m]:
                    sel = m
                    break
        else:
            sel = sorted_mcs[-1]  # MCS-1 fallback
        b7_mcs.append(sel)
    results["B-7: Naive Fallback Baseline"] = simulate_policy_decisions(b7_mcs)

    return results



