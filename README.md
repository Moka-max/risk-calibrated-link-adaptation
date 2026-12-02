<div align="center">

# Risk-Calibrated Predictive Link Adaptation Under Fast Fading with Feedback Delay

*A predictive and risk-aware framework for adaptive modulation and coding in wireless communication systems.*

</div>

---

## Table of Contents
- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Problem Statement](#problem-statement)
- [Methodology](#methodology)
- [System Architecture](#system-architecture)
- [Performance Evaluation](#performance-evaluation)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Research Contributions](#research-contributions)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Author](#author)
- [License](#license)

---

## Overview

Wireless systems operating over fast-fading channels struggle to maintain reliable transmission when Channel State Information (CSI) is outdated due to feedback delay. Conventional Link Adaptation (LA) selects transmission parameters from previously reported channel conditions. Under high mobility, the actual channel can differ substantially from the reported CSI, leading to poorly matched Modulation and Coding Scheme (MCS) choices.

This project develops a **Risk-Calibrated Predictive Link Adaptation** framework that accounts for channel uncertainty, feedback delay, and rapid fading dynamics. Instead of relying only on estimated channel quality, it predicts future channel conditions and incorporates transmission risk into the MCS decision.

The goal is a better balance among spectral efficiency, Block Error Rate (BLER), throughput, reliability, and outage probability.

> **Note:** This is an active research project. The repository currently documents the methodology; implementation and results will be added as development progresses.

---

## Research Objectives

1. Quantify the impact of feedback delay on conventional link adaptation.
2. Model fast-fading channels under time-varying conditions.
3. Predict future CSI from historical observations.
4. Quantify the uncertainty of the predicted channel conditions.
5. Develop a risk-aware MCS selection mechanism.
6. Evaluate the trade-off between spectral efficiency and reliability.
7. Benchmark predictive adaptation against conventional CSI-based link adaptation.

---

## Problem Statement

In conventional systems, the transmitter selects an MCS using receiver feedback, which is delayed by processing and transmission latency.

Let $h(t)$ be the actual channel coefficient, $\hat{h}(t-\tau)$ the previously estimated coefficient, $\tau$ the feedback delay, and $\gamma$ the SNR. The transmitter decides using outdated CSI, $\hat{\gamma}(t-\tau)$. Under fast fading:

$$\gamma(t) \neq \hat{\gamma}(t-\tau)$$

This mismatch causes increased BLER, throughput degradation, unnecessary retransmissions, reduced spectral efficiency, and higher outage probability.

---

## Methodology

### 1. Channel Modelling
Candidate models: Rayleigh fading, Rician fading, and the Jakes Doppler spectrum. Baseline signal model:

$$y(t) = h(t)\,x(t) + n(t)$$

### 2. Feedback Delay Modelling
$$CSI_{TX}(t) = CSI_{RX}(t-\tau)$$

The effect of different delays is studied across a range of Doppler frequencies.

### 3. Predictive Channel Estimation
The prediction target is $\hat{\gamma}(t+\tau)$. Candidate approaches:
- Autoregressive (AR) models
- Kalman filtering
- Statistical channel prediction
- Recurrent neural networks (optional extension)

### 4. Risk Calibration
Decisions account for prediction uncertainty rather than the expected SNR alone:

$$\gamma_{\text{risk}} = \hat{\gamma} - \lambda\,\sigma_{\gamma}$$

where $\sigma_{\gamma}$ is the prediction uncertainty and $\lambda$ the risk-sensitivity parameter. A larger $\lambda$ gives more conservative MCS decisions. This is a preliminary formulation; the final model will depend on the prediction-error distribution and reliability constraints.

### 5. Link Adaptation
$$\max_{MCS} \; \eta(MCS) \quad \text{subject to} \quad P\big(BLER > BLER_{\text{target}}\big) \leq \epsilon$$

where $\eta$ is spectral efficiency, $BLER_{\text{target}}$ the maximum acceptable BLER, and $\epsilon$ the permissible reliability-violation probability.

---

## System Architecture

```text
       Wireless Channel
              │
              ▼
       Fast Fading Model
              │
              ▼
       Channel Estimation
              │
              ▼
        Feedback Delay
              │
              ▼
      Historical CSI Data
              │
              ▼
      Predictive CSI Model
              │
              ▼
     Uncertainty Estimation
              │
              ▼
        Risk Calibration
              │
              ▼
         MCS Selection
              │
              ▼
       Data Transmission
              │
              ▼
   BLER / Throughput Evaluation
```

---

## Performance Evaluation

The framework will be compared against conventional link adaptation.

| Metric | Description |
|---|---|
| Throughput | Successfully transmitted data rate |
| BLER | Block error rate |
| Spectral efficiency | Bits per second per Hz |
| Outage probability | Probability of falling below the required SNR |
| Prediction error | Difference between predicted and actual channel conditions |
| Reliability | Probability of satisfying the BLER constraint |
| Feedback sensitivity | Performance degradation due to feedback delay |

<details>
<summary><b>Simulation parameters</b></summary>

| Parameter | Description |
|---|---|
| SNR | Signal-to-noise ratio |
| Doppler frequency | Rate of channel variation |
| Feedback delay | CSI reporting latency |
| Velocity | Relative transmitter-receiver mobility |
| MCS | Modulation and coding scheme |
| Fading model | Rayleigh or Rician |
| Risk factor | Risk-sensitivity coefficient ($\lambda$) |

</details>

---

## Getting Started

Implementation is in progress. The steps below describe the intended workflow.

**Prerequisites:** Python 3.9+ and MATLAB (for channel simulation).

```bash
git clone https://github.com/Moka-max/risk-calibrated-link-adaptation.git
cd risk-calibrated-link-adaptation
pip install -r requirements.txt
```

**Tech stack:** MATLAB (channel simulation), Python with NumPy, SciPy, Pandas (modelling and analysis), Matplotlib (visualization).

---

## Repository Structure

```text
risk-calibrated-link-adaptation/
├── README.md
├── requirements.txt
├── Risk_Calibrated_Link_Adaptation_Report.docx
├── risk_calibrated_la/
│   ├── __init__.py
│   ├── configs/
│   │   └── default.yaml
│   ├── channel/
│   │   ├── doppler.py
│   │   └── rayleigh.py
│   ├── physical_layer/
│   │   ├── bler_curves.py
│   │   ├── convolutional.py
│   │   ├── modulation.py
│   │   └── viterbi.py
│   ├── data/
│   │   ├── generate.py
│   │   └── splits.py
│   ├── prediction/
│   │   ├── gamma_gru.py
│   │   ├── point_gru.py
│   │   └── train.py
│   ├── calibration/
│   │   ├── conformal.py
│   │   └── diagnostics.py
│   ├── link_adaptation/
│   │   ├── baselines.py
│   │   └── risk_policy.py
│   └── experiments/
│       ├── run_all.py
│       ├── ablations.py
│       ├── bler_mapping.py
│       ├── calibration_eval.py
│       ├── channel_validation.py
│       ├── distribution_shift_eval.py
│       ├── horizon_risk.py
│       ├── ieee_style.py
│       ├── link_adaptation_eval.py
│       ├── prediction_eval.py
│       ├── risk_rate_tradeoff.py
│       └── switching_stability.py
├── results/
│   ├── bler_cache/
│   ├── checkpoints/
│   ├── figures/
│   └── tables/
├── manuscript/
│   ├── paper.tex
│   ├── paper_letters.tex
│   ├── references.bib
│   └── figures/
├── manuscript_full_10pages/
└── manuscript_letters_4pages/
```

---

## Research Contributions

- Predictive compensation for outdated CSI.
- Quantification of channel prediction uncertainty.
- Risk-calibrated MCS selection.
- Reliability-constrained spectral efficiency optimization.
- Evaluation under fast fading and varying feedback delays.

---

## Roadmap

- [x] Problem formulation and methodology
- [ ] Channel and feedback-delay simulation
- [ ] Baseline CSI-based link adaptation
- [ ] CSI prediction and uncertainty estimation
- [ ] Risk-calibrated MCS selection
- [ ] Performance evaluation and results
- [ ] Extensions: 5G NR / 6G, predictive beamforming, massive MIMO, non-stationary channels, deep-learning CSI prediction, risk-sensitive reinforcement learning, LEO satellite links

---

## Citation

If you use this work, please cite:

```bibtex
@misc{bhushanam_risk_calibrated_la,
  author = {Moka Uday Bhushanam},
  title  = {Risk-Calibrated Predictive Link Adaptation under Fast Fading with Feedback Delay},
  note   = {Work in progress},
  year   = {2026}
}
```

---

## Author

**Moka Uday Bhushanam**  
B.Tech, Electronics and Communication Engineering, Central University of Jammu

Research interests: wireless communication, 5G/6G systems, signal processing, predictive modelling, satellite communication.

---

## License

License to be determined. Add a `LICENSE` file (for example MIT or Apache-2.0) before public release.
