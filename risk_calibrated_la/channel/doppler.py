"""
Doppler shift and coherence time calculation module.
FR-01, FR-02 compliance.
"""

import numpy as np

C_LIGHT = 299792458.0  # Speed of light in m/s


def compute_doppler(velocity_m_s: float, fc: float = 2.0e9) -> float:
    """
    Computes Doppler frequency f_D = (v * fc) / c.

    Parameters:
        velocity_m_s: Mobile velocity in meters/second.
        fc: Carrier frequency in Hz (default 2.0 GHz).

    Returns:
        Doppler frequency in Hz.
    """
    return (velocity_m_s * fc) / C_LIGHT


def compute_coherence_time(f_D: float, convention: str = "50_percent_correlation") -> float:
    """
    Computes channel coherence time T_c for a given Doppler frequency f_D.

    Conventions supported:
    1. '50_percent_correlation': T_c = 9 / (16 * pi * f_D) approx 0.179 / f_D.
       The delay at which J_0(2*pi*f_D*T_c) = 0.5.
    2. 'jakes_rms': T_c = sqrt(9 / (16 * pi * f_D^2)) approx 0.423 / f_D.
       Alternative common textbook convention (Rappaport).

    Parameters:
        f_D: Doppler frequency in Hz.
        convention: Coherence time convention string.

    Returns:
        Coherence time T_c in seconds.
    """
    if f_D <= 0:
        raise ValueError("Doppler frequency must be positive.")

    if convention == "50_percent_correlation":
        return 9.0 / (16.0 * np.pi * f_D)
    elif convention == "jakes_rms":
        return 0.423 / f_D
    else:
        raise ValueError(f"Unknown coherence time convention: {convention}")
