"""
Distributional / Conformal Calibration module using Probability Integral Transform (PIT)
and monotonic isotonic regression.
FR-08 compliant.
"""

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from scipy.stats import gamma as scipy_gamma
from ..prediction.gamma_gru import GammaGRU
from ..data.generate import SNRSequenceDataset


class DistributionalCalibrator:
    """
    Calibrates predicted Gamma distributions using PIT values u_i = F_hat(gamma_i)
    and monotonic Isotonic Regression mapping C: [0, 1] -> [0, 1].
    Produces calibrated CDF F_tilde_t(gamma) = C(F_hat_t(gamma)).
    """

    def __init__(self):
        self.isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.is_fitted = False

    def fit(self, model: GammaGRU, calib_dataset: SNRSequenceDataset, device: str = "cpu"):
        """
        Fits the isotonic calibrator using an independent calibration dataset.

        Parameters:
            model: Trained GammaGRU predictor.
            calib_dataset: Independent calibration dataset.
        """
        model.eval()
        model.to(device)

        histories = calib_dataset.histories.to(device)
        targets = calib_dataset.targets.numpy()

        with torch.no_grad():
            k, theta = model(histories)
            k = k.cpu().numpy().flatten()
            theta = theta.cpu().numpy().flatten()

        # Compute uncalibrated PIT values u_i = F_hat_i(gamma_i)
        u_vals = scipy_gamma.cdf(targets, a=k, scale=theta)
        u_vals = np.clip(u_vals, 1e-6, 1.0 - 1e-6)

        # Empirical CDF ranks y_i for isotonic regression
        sorted_indices = np.argsort(u_vals)
        u_sorted = u_vals[sorted_indices]
        n = len(u_sorted)
        empirical_ranks = (np.arange(1, n + 1) - 0.5) / n

        # Fit monotonic mapping C: u -> empirical rank
        self.isotonic.fit(u_sorted, empirical_ranks)
        self.is_fitted = True

    def calibrated_cdf(self, gamma_val: float | np.ndarray, k: float | np.ndarray, theta: float | np.ndarray) -> float | np.ndarray:
        """
        Returns calibrated CDF F_tilde_t(gamma) = C(F_hat_t(gamma)).

        Parameters:
            gamma_val: SNR value(s) to evaluate.
            k: Gamma shape parameter(s).
            theta: Gamma scale parameter(s).

        Returns:
            F_tilde: Calibrated lower-tail probability value(s) in [0, 1].
        """
        u_raw = scipy_gamma.cdf(gamma_val, a=k, scale=theta)
        if not self.is_fitted:
            return u_raw

        # Apply isotonic calibration mapping
        u_flat = np.atleast_1d(u_raw)
        calibrated_flat = self.isotonic.predict(u_flat)

        if np.isscalar(u_raw):
            return float(calibrated_flat[0])
        return calibrated_flat.reshape(np.shape(u_raw))
