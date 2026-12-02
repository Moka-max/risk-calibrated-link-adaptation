"""
Experiment E-02: BLER Mapping & Threshold Determination.
Estimates empirical coded BLER curves for all 4 MCS levels and extracts gamma_m* thresholds.
FR-05, E-02 compliant.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from ..physical_layer.bler_curves import BLEREstimator
from .ieee_style import apply_ieee_style, IEEE_ONE_COLUMN


def run_bler_mapping(
    target_bler: float = 0.10,
    fig_dir: str = "results/figures",
    cache_dir: str = "results/bler_cache",
) -> dict[str, float]:
    """Runs Experiment E-02 and extracts target thresholds."""
    apply_ieee_style()
    os.makedirs(fig_dir, exist_ok=True)
    estimator = BLEREstimator(block_size_bits=512, cache_dir=cache_dir)

    thresholds_linear = estimator.compute_snr_thresholds(target_bler=target_bler, use_cache=True)
    thresholds_db = {m: 10.0 * np.log10(v) for m, v in thresholds_linear.items()}

    # Plot BLER curves (IEEE single column: 3.5 in)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    colors = {"MCS-1": "#1f77b4", "MCS-2": "#2ca02c", "MCS-3": "#ff7f0e", "MCS-4": "#d62728"}
    markers = {"MCS-1": "o", "MCS-2": "s", "MCS-3": "^", "MCS-4": "D"}

    mcs_configs = {
        "MCS-1": {"mod": "BPSK", "sweep": np.linspace(-4, 6, 21)},
        "MCS-2": {"mod": "QPSK", "sweep": np.linspace(-1, 9, 21)},
        "MCS-3": {"mod": "16-QAM", "sweep": np.linspace(4, 16, 25)},
        "MCS-4": {"mod": "64-QAM", "sweep": np.linspace(9, 22, 27)},
    }

    for mcs_name, cfg in mcs_configs.items():
        snr_db, bler = estimator.estimate_bler_curve(cfg["mod"], cfg["sweep"], use_cache=True)
        ax.semilogy(snr_db, bler, marker=markers[mcs_name], ms=3.5, lw=1.2,
                    color=colors[mcs_name], label=f"{mcs_name} ({cfg['mod']})")
        ax.axvline(x=thresholds_db[mcs_name], color=colors[mcs_name], linestyle=":", lw=1.0, alpha=0.7)

    ax.axhline(y=target_bler, color="black", linestyle="--", lw=1.2,
               label=f"$B_{{\\max}}={target_bler}$")
    ax.set_title("Empirical Coded-BLER Curves (Rate-1/2)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Block Error Rate (BLER)")
    ax.set_ylim(1e-3, 1.0)
    ax.set_xlim(-4, 22)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.85)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "fig2_bler_curves.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return thresholds_linear
