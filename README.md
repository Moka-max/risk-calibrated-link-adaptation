# Risk-Calibrated Predictive Link Adaptation under Fast Fading with Feedback Delay

A distribution-free, uncertainty-aware predictive link adaptation (AMC) framework for time-varying wireless channels subject to feedback and processing delays.

## Overview

In high-mobility wireless systems (V2X, high-speed rail, UAVs), delayed CSI causes severe mismatch between reported and instantaneous channel realizations when the normalized delay horizon $\eta = \Delta / T_c$ grows. Deterministic point predictors ignore aleatoric fading uncertainty and suffer catastrophic BLER violations (up to $28.6\%$), while reactive 3GPP OLLA lags behind fast fading cycles.

This project couples:
1. **Probabilistic Gamma-GRU Predictor** (`risk_calibrated_la/prediction/gamma_gru.py`): Outputs positive Gamma shape/scale parameters $(k_t, \theta_t)$ trained with exact Gamma Negative Log-Likelihood (NLL).
2. **Distributional Conformal PIT Recalibration** (`risk_calibrated_la/calibration/conformal.py`): Corrects tail miscalibration via Probability Integral Transform (PIT) and monotonic isotonic regression.
3. **Wilson-Score UCB Risk Budgeting** (`risk_calibrated_la/link_adaptation/risk_policy.py`): Governs MCS selection with a one-sided 95% Wilson upper confidence bound on empirical physical failure risk, Pool-Adjacent-Violators (PAV) monotonicity, and drift-aware tightening.
4. **Coded Physical Layer Validation** (`risk_calibrated_la/physical_layer/`, `risk_calibrated_la/channel/`): Clarke/Jakes Rayleigh & Rician ($K=6\text{ dB}$) fading, Rate-$1/2$ convolutional coding ($K=7$), and soft-decision Viterbi decoding over 512-bit frames.

## Key Results

- **33.3% RMSE reduction** in SNR prediction ($16.92$ vs. $25.36$ linear SNR for Point-GRU).
- **Mean empirical BLER $\le 8.17\%$** across all delay horizons $\eta \in [0.112, 2.011]$ (target $B_{\max} = 10\%$).
- **Up to $2.3\times$ goodput improvement** over conservative Naive Fallback at $\eta = 2.011$.
- **Robustness under $25\times$ Doppler drift** ($20\text{–}500\text{ Hz}$) and Rician ($K=6\text{ dB}$) distribution shifts.
- **Real-time footprint**: $156\text{ KB}$ model weights, $< 0.15\text{ ms}$ per-TTI inference latency.

## Repository Structure

```text
├── risk_calibrated_la/
│   ├── calibration/         # Conformal PIT isotonic calibrator & diagnostics
│   ├── channel/             # Clarke/Jakes Rayleigh & Rician fading simulators
│   ├── configs/             # default.yaml simulation configuration
│   ├── data/                # Sequence generation & train/calib/test splits
│   ├── experiments/         # E-01 to E-09 & ablation runners (run_all.py)
│   ├── link_adaptation/     # Wilson-UCB risk policy & 6 baseline policies
│   ├── physical_layer/      # Conv. encoder, soft Viterbi, modulation, BLER curves
│   └── prediction/          # Gamma-GRU, Point-GRU, and training loop
├── results/                 # Generated figures, CSV tables, and model checkpoints
├── manuscript/              # IEEE Transactions & Letters LaTeX sources
├── Risk_Calibrated_Link_Adaptation_Report.docx  # Full project report
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python -m risk_calibrated_la.experiments.run_all
```
