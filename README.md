# Risk-Calibrated Predictive Link Adaptation under Fast Fading with Feedback Delay

### A Predictive and Risk-Aware Framework for Adaptive Wireless Communication

---

## 📌 Overview

Wireless communication systems operating under fast-fading channels face significant challenges in maintaining reliable transmission, particularly when Channel State Information (CSI) is outdated due to feedback delays.

Conventional Link Adaptation (LA) techniques select transmission parameters based on previously reported channel conditions. However, under high mobility and rapid channel variations, the actual channel state may differ significantly from the reported CSI.

This project investigates a **Risk-Calibrated Predictive Link Adaptation Framework** that accounts for channel uncertainty, feedback delay, and rapid fading dynamics.

Instead of relying exclusively on estimated channel quality, the proposed approach aims to predict future channel conditions and incorporate transmission risk into the link adaptation decision.

The primary objective is to achieve a better balance between:

- Spectral Efficiency
- Block Error Rate (BLER)
- Throughput
- Reliability
- Outage Probability

---

## 🎯 Research Objectives

1. Investigate the impact of feedback delay on conventional link adaptation.
2. Model fast-fading wireless channels under time-varying conditions.
3. Predict future Channel State Information (CSI).
4. Quantify uncertainty in predicted channel conditions.
5. Develop a risk-aware Modulation and Coding Scheme (MCS) selection mechanism.
6. Evaluate the trade-off between spectral efficiency and transmission reliability.
7. Compare predictive adaptation with conventional CSI-based link adaptation.

---

## 📡 Problem Statement

In conventional wireless systems, the transmitter selects an appropriate MCS using feedback received from the receiver.

However, feedback processing and transmission introduce latency.

Let:

- \(h(t)\) = Actual channel coefficient at time \(t\).
- \(\hat{h}(t-\tau)\) = Previously estimated channel coefficient.
- \(\tau\) = Feedback delay.

The transmitter makes its decision using outdated CSI:

\[
\hat{\gamma}(t-\tau)
\]

where \(\gamma\) represents the Signal-to-Noise Ratio (SNR).

Under fast fading:

\[
\gamma(t) \neq \hat{\gamma}(t-\tau)
\]

This mismatch can cause inappropriate MCS selection, resulting in:

- Increased Block Error Rate.
- Throughput degradation.
- Unnecessary retransmissions.
- Reduced spectral efficiency.
- Increased outage probability.

The proposed research explores predictive and risk-calibrated adaptation to address this problem.

---

## 🧠 Proposed Methodology

The proposed framework consists of five major stages.

### 1. Channel Modelling

Model time-varying wireless channels using fading distributions.

Candidate channel models:

- Rayleigh fading.
- Rician fading.
- Jakes Doppler spectrum.

A simplified channel model is:

\[
y(t)=h(t)x(t)+n(t)
\]

Where:

- \(x(t)\) = Transmitted signal.
- \(h(t)\) = Channel coefficient.
- \(n(t)\) = Additive Gaussian noise.
- \(y(t)\) = Received signal.

### 2. Feedback Delay Modelling

Introduce feedback delay into the CSI reporting mechanism.

\[
CSI_{TX}(t)=CSI_{RX}(t-\tau)
\]

Study the effect of different feedback delays under varying Doppler frequencies.

### 3. Predictive Channel Estimation

Estimate future channel conditions using historical channel observations.

The prediction target is:

\[
\hat{\gamma}(t+\tau)
\]

Potential approaches include:

- Autoregressive (AR) models.
- Kalman filtering.
- Statistical channel prediction.
- Recurrent neural networks (optional future extension).

### 4. Risk Calibration

Account for uncertainty in the predicted SNR rather than making decisions using only its expected value.

A conceptual risk-adjusted SNR is:

\[
\gamma_{\text{risk}}=
\hat{\gamma}-\lambda\sigma_{\gamma}
\]

Where:

- \(\hat{\gamma}\) = Predicted SNR.
- \(\sigma_{\gamma}\) = Prediction uncertainty.
- \(\lambda\) = Risk sensitivity parameter.

A higher risk sensitivity produces more conservative MCS decisions.

This equation represents an initial risk-adjustment formulation; the final model will depend on the selected prediction-error distribution and reliability constraints.

### 5. Link Adaptation

Select the appropriate MCS according to the predicted and risk-adjusted channel conditions.

The optimization objective can be formulated as:

\[
\max_{MCS} \quad \eta(MCS)
\]

Subject to:

\[
P(BLER > BLER_{\text{target}})\leq \epsilon
\]

Where:

- \(\eta\) = Spectral efficiency.
- \(BLER_{\text{target}}\) = Maximum acceptable BLER.
- \(\epsilon\) = Permissible reliability violation probability.

---

## ⚙️ System Architecture

```text
       Wireless Channel
              |
              v
       Fast Fading Model
              |
              v
       Channel Estimation
              |
              v
        Feedback Delay
              |
              v
      Historical CSI Data
              |
              v
      Predictive CSI Model
              |
              v
       Uncertainty Estimation
              |
              v
        Risk Calibration
              |
              v
       MCS Selection
              |
              v
       Data Transmission
              |
              v
       BLER / Throughput
          Evaluation
```

---

## 📊 Performance Evaluation

The framework will be evaluated against conventional link adaptation.

| Performance Metric | Description |
|---|---|
| Throughput | Successfully transmitted data rate |
| BLER | Block Error Rate |
| Spectral Efficiency | Bits transmitted per second per Hz |
| Outage Probability | Probability of falling below the required SNR |
| Prediction Error | Difference between predicted and actual channel conditions |
| Reliability | Probability of satisfying the BLER constraint |
| Feedback Sensitivity | Performance degradation due to feedback delay |

### Experimental Parameters

The following parameters can be varied during simulation:

| Parameter | Description |
|---|---|
| SNR | Signal-to-Noise Ratio |
| Doppler Frequency | Channel variation rate |
| Feedback Delay | CSI reporting latency |
| Velocity | Relative transmitter-receiver mobility |
| MCS | Modulation and Coding Scheme |
| Fading Model | Rayleigh / Rician |
| Risk Factor | Risk sensitivity coefficient |

---

## 🛠️ Technology Stack

The implementation environment may include:

- **MATLAB** – Wireless channel simulation and mathematical modelling.
- **Python** – Predictive modelling and statistical analysis.
- **NumPy** – Numerical computations.
- **SciPy** – Statistical modelling and signal processing.
- **Matplotlib** – Performance visualization.
- **Pandas** – Experimental data analysis.

---

## 📁 Project Structure

```text
Risk-Calibrated-Predictive-Link-Adaptation/
│
├── README.md
│
├── src/
│   ├── channel_model.py
│   ├── feedback_delay.py
│   ├── csi_prediction.py
│   ├── uncertainty_estimation.py
│   ├── risk_calibration.py
│   └── link_adaptation.py
│
├── matlab/
│   ├── channel_simulation.m
│   └── performance_analysis.m
│
├── experiments/
│   ├── baseline_results/
│   └── predictive_results/
│
├── results/
│   ├── throughput/
│   ├── bler/
│   └── plots/
│
├── docs/
│   └── methodology.md
│
└── requirements.txt
```

*Note: This is a proposed repository structure. Files should be added as the implementation progresses.*

---

## 🔬 Research Contribution

The central research direction is to integrate predictive channel estimation with uncertainty-aware transmission decisions.

Unlike conventional link adaptation, which primarily relies on estimated channel quality, this framework considers the potential risk associated with prediction errors.

The intended contributions are:

1. Predictive compensation for outdated CSI.
2. Quantification of channel prediction uncertainty.
3. Risk-calibrated MCS selection.
4. Reliability-constrained spectral efficiency optimization.
5. Performance evaluation under fast-fading conditions and varying feedback delays.

---

## 🚀 Future Scope

Potential extensions include:

- Integration with 5G NR link adaptation.
- Extension to 6G wireless communication systems.
- Predictive beamforming.
- Massive MIMO channel adaptation.
- Non-stationary channel modelling.
- Deep learning-based CSI prediction.
- Risk-sensitive reinforcement learning.
- Application to LEO satellite communication systems.

---

## 📚 Research Domain

- Wireless Communication Systems
- Adaptive Modulation and Coding
- Channel State Information Prediction
- Fast Fading Channels
- Statistical Signal Processing
- Reliability-Aware Communication
- 5G and 6G Networks

---

## 📌 Project Status

**Research and Development — In Progress**

The project focuses on developing and evaluating a mathematical framework for risk-calibrated predictive link adaptation under fast-fading conditions with delayed channel feedback.

Simulation results, algorithm implementation, and experimental validation will be documented as development progresses.

---

## 👨‍💻 Author

**Moka Uday Bhushanam**

B.Tech – Electronics and Communication Engineering

Central University of Jammu

**Research Interests:**
- Wireless Communication
- 5G/6G Systems
- Signal Processing
- Predictive Modelling
- Satellite Communication

---

## 📄 License

License to be determined.
