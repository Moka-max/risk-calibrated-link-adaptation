"""
Experiment E-01: Channel Validation.
Verifies Rayleigh amplitude PDF, exponential SNR PDF, and J_0(2*pi*f_D*tau) autocorrelation.
FR-01, E-01 compliant.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rayleigh, expon, ks_2samp
from ..channel.rayleigh import RayleighFadingChannel
from .ieee_style import apply_ieee_style, IEEE_DOUBLE_COLUMN


def run_channel_validation(fig_dir: str = "results/figures", seed: int = 42) -> dict[str, float]:
    """Runs Experiment E-01 and saves IEEE-formatted diagnostic plots."""
    apply_ieee_style()
    os.makedirs(fig_dir, exist_ok=True)

    f_D = 50.0  # 50 Hz Doppler
    Ts = 0.001  # 1 ms sampling
    num_samples = 20000

    channel = RayleighFadingChannel(f_D=f_D, Ts=Ts, seed=seed)
    h = channel.generate_fading(num_samples)
    amplitudes = np.abs(h)
    snr_linear = amplitudes**2  # Avg SNR = 1.0 (0 dB)

    # 1. Autocorrelation estimation
    max_lags = 100
    tau_array = np.arange(max_lags) * Ts
    r_empirical = np.zeros(max_lags)
    for lag in range(max_lags):
        if lag == 0:
            r_empirical[lag] = np.mean(np.conj(h) * h).real
        else:
            r_empirical[lag] = np.mean(np.conj(h[:-lag]) * h[lag:]).real

    r_empirical /= r_empirical[0]
    r_theoretical = RayleighFadingChannel.theoretical_autocorrelation(tau_array, f_D)

    # 2. Kolmogorov-Smirnov test for Rayleigh amplitude
    ks_stat_amp, p_val_amp = ks_2samp(amplitudes, rayleigh.rvs(scale=1 / np.sqrt(2), size=len(amplitudes)))

    # Plotting (IEEE 2-column width: 7.16 in)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))

    # Subplot 1: Amplitude PDF
    axes[0].hist(amplitudes, bins=40, density=True, alpha=0.55, color="#1f77b4", edgecolor="#1f77b4", label="Empirical")
    x_amp = np.linspace(0, 3, 200)
    axes[0].plot(x_amp, rayleigh.pdf(x_amp, scale=1 / np.sqrt(2)), "r--", lw=1.4, label="Rayleigh PDF")
    axes[0].set_title("(a) Amplitude $|h_t|$")
    axes[0].set_xlabel("Amplitude")
    axes[0].set_ylabel("Probability Density")
    axes[0].legend(loc="upper right")

    # Subplot 2: SNR PDF (Exponential)
    axes[1].hist(snr_linear, bins=40, density=True, alpha=0.55, color="#ff7f0e", edgecolor="#ff7f0e", label="Empirical")
    x_snr = np.linspace(0, 6, 200)
    axes[1].plot(x_snr, expon.pdf(x_snr, scale=1.0), "r--", lw=1.4, label="Exponential PDF")
    axes[1].set_title(r"(b) Instantaneous SNR $\gamma_t$")
    axes[1].set_xlabel("Linear SNR")
    axes[1].set_ylabel("Probability Density")
    axes[1].legend(loc="upper right")

    # Subplot 3: Autocorrelation R_h(tau)
    axes[2].plot(tau_array * 1000, r_empirical, "o-", color="#1f77b4", ms=2.5, lw=1.0, markevery=4, label="Empirical (SoS)")
    axes[2].plot(tau_array * 1000, r_theoretical, "r--", lw=1.4, label=r"$J_0(2\pi f_D \tau)$")
    axes[2].set_title(f"(c) Autocorrelation ($f_D={f_D:.0f}$ Hz)")
    axes[2].set_xlabel(r"Delay $\tau$ (ms)")
    axes[2].set_ylabel(r"$R_h(\tau)$")
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "fig1_channel_validation.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "ks_stat_amp": float(ks_stat_amp),
        "p_val_amp": float(p_val_amp),
        "autocorr_rmse": float(np.sqrt(np.mean((r_empirical - r_theoretical) ** 2))),
    }
