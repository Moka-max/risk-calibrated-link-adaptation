"""
Time-correlated Rayleigh and Rician fading channel simulator.
Supports Jakes/Clarke temporal correlation R_h(tau) = J_0(2 * pi * f_D * tau).
FR-01, FR-12 compliant.
"""

import numpy as np
from scipy.special import j0


class RayleighFadingChannel:
    """
    Time-correlated Rayleigh fading channel generator using the
    Modified Jakes Sum-of-Sinusoids (SoS) model (Zheng & Xi 2002).
    Ensures exact Rayleigh amplitude statistics and theoretical Jakes autocorrelation J_0(2*pi*f_D*tau).
    """

    def __init__(self, f_D: float, Ts: float = 0.001, num_sinusoids: int = 16, seed: int | None = None):
        """
        Parameters:
            f_D: Maximum Doppler frequency in Hz.
            Ts: Sampling interval in seconds (default 1ms).
            num_sinusoids: Number of sinusoids for Jakes model (M).
            seed: Random seed for phase initialization.
        """
        self.f_D = float(f_D)
        self.Ts = float(Ts)
        self.M = int(num_sinusoids)
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)

        self._init_jakes_parameters()

    def _init_jakes_parameters(self):
        """Initializes random phases for the Sum-of-Sinusoids model."""
        self.alpha = (2 * np.pi * np.arange(1, self.M + 1) - np.pi) / (4 * self.M)
        self.beta = np.random.uniform(-np.pi, np.pi, size=self.M)
        self.phi = np.random.uniform(-np.pi, np.pi, size=self.M)
        self.theta = np.random.uniform(-np.pi, np.pi, size=self.M)

    def generate_fading(self, num_samples: int) -> np.ndarray:
        """
        Generates complex fading process h_t of length num_samples normalized such that E[|h_t|^2] = 1.

        Parameters:
            num_samples: Total number of time samples to generate.

        Returns:
            h_t: 1D complex numpy array of normalized fading coefficients.
        """
        t = np.arange(num_samples) * self.Ts

        # Sum of sinusoids for in-phase and quadrature components
        # h_I(t) = 2/sqrt(M) * sum_{n=1}^M cos(beta_n) * cos(2*pi*f_D*t*cos(alpha_n) + phi_n)
        # h_Q(t) = 2/sqrt(M) * sum_{n=1}^M sin(beta_n) * cos(2*pi*f_D*t*cos(alpha_n) + theta_n)
        arg = 2 * np.pi * self.f_D * np.outer(t, np.cos(self.alpha))  # (num_samples, M)

        h_I = (2.0 / np.sqrt(self.M)) * np.sum(np.cos(self.beta) * np.cos(arg + self.phi), axis=1)
        h_Q = (2.0 / np.sqrt(self.M)) * np.sum(np.sin(self.beta) * np.cos(arg + self.theta), axis=1)

        h = (h_I + 1j * h_Q) / np.sqrt(2.0)
        return h

    def generate_snr_sequence(self, num_samples: int, avg_snr_db: float) -> np.ndarray:
        """
        Generates instantaneous SNR sequence gamma_t = |h_t|^2 * avg_snr_linear.

        Parameters:
            num_samples: Number of samples to generate.
            avg_snr_db: Average SNR in dB.

        Returns:
            gamma_t: 1D float array of linear instantaneous SNR values.
        """
        h = self.generate_fading(num_samples)
        avg_snr_linear = 10.0 ** (avg_snr_db / 10.0)
        gamma = (np.abs(h) ** 2) * avg_snr_linear
        return gamma

    @staticmethod
    def theoretical_autocorrelation(tau: np.ndarray, f_D: float) -> np.ndarray:
        """Computes J_0(2 * pi * f_D * tau)."""
        return j0(2 * np.pi * f_D * tau)


class RicianFadingChannel:
    """
    Time-correlated Rician fading channel simulator for distribution-shift testing (FR-12).
    h_rician = sqrt(K / (K+1)) * h_los + sqrt(1 / (K+1)) * h_rayleigh
    """

    def __init__(self, f_D: float, K_factor_db: float = 6.0, Ts: float = 0.001, seed: int | None = None):
        self.f_D = float(f_D)
        self.K_factor_db = float(K_factor_db)
        self.K_linear = 10.0 ** (K_factor_db / 10.0)
        self.Ts = float(Ts)
        self.rayleigh_gen = RayleighFadingChannel(f_D=f_D, Ts=Ts, seed=seed)

    def generate_fading(self, num_samples: int) -> np.ndarray:
        """Generates Rician fading envelope h_t normalized to E[|h_t|^2] = 1."""
        h_scattered = self.rayleigh_gen.generate_fading(num_samples)
        h_los = np.ones(num_samples, dtype=complex)

        h_rician = (np.sqrt(self.K_linear) * h_los + h_scattered) / np.sqrt(self.K_linear + 1.0)
        return h_rician

    def generate_snr_sequence(self, num_samples: int, avg_snr_db: float) -> np.ndarray:
        """Generates instantaneous SNR sequence for Rician channel."""
        h = self.generate_fading(num_samples)
        avg_snr_linear = 10.0 ** (avg_snr_db / 10.0)
        return (np.abs(h) ** 2) * avg_snr_linear
