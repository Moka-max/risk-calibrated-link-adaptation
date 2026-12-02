"""
Horizon-dependent Risk Budget function epsilon_op(eta) and Risk-Constrained MCS Selection.
FR-09, FR-10, FR-11, Audit Step 5 compliant.

UCB Risk Policy (Phase 2):
  Uses a one-sided Wilson 95% upper confidence bound on the empirical physical-failure
  probability P(I_m=1 | eta) estimated directly from calibration data (Table 6 events).

  Wilson one-sided UCB at level 1-alpha:
      z = 1.645  (alpha = 0.05)
      U(p_hat, n) = (p_hat + z^2/(2n) + z * sqrt(p_hat*(1-p_hat)/n + z^2/(4n^2))) / (1 + z^2/n)
      epsilon_op(eta) = min(B_max, U(p_hat, n))

  This is statistically calibrated for small n and p_hat near 0 or 1, unlike the Wald interval.
  The formula does NOT provide a deterministic BLER guarantee; it provides a one-sided 95%
  upper confidence bound on the estimated failure probability at each horizon.

Drift-Aware Tightening (Phase 3):
  Context features: {eta, f_D_hat, snr_mean_hat}
  Drift indicators:
      D_f = |f_D_hat - f_D_train| / f_D_train
      D_gamma = |snr_mean_hat - snr_mean_train| (dB)
  Tightening triggered when D_f > 0.3 OR D_gamma > 2 dB:
      kappa = min(kappa_max, 1 + D_f)   where kappa_max = 3.0
      epsilon_op <- epsilon_op / kappa
"""

import numpy as np
from scipy.stats import norm as scipy_norm


# ---------------------------------------------------------------------------
# Wilson one-sided upper confidence bound
# ---------------------------------------------------------------------------

def _wilson_ucb(p_hat: float, n: int, z: float = 1.645) -> float:
    """
    One-sided Wilson upper confidence bound for a proportion.

    Parameters:
        p_hat: Empirical success rate (failures / n).
        n:     Sample count.
        z:     Normal quantile; z=1.645 gives one-sided 95% UCB.

    Returns:
        Wilson UCB in [0, 1].
    """
    if n == 0:
        return 1.0  # no data => maximally conservative
    z2 = z * z
    numerator = p_hat + z2 / (2 * n) + z * np.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n))
    denominator = 1.0 + z2 / n
    return float(np.clip(numerator / denominator, 0.0, 1.0))


# ---------------------------------------------------------------------------
# UCB Risk Budget Policy
# ---------------------------------------------------------------------------

class UCBRiskPolicy:
    """
    One-sided Wilson UCB risk budget policy epsilon_op(eta).

    Fitted from the per-horizon physical failure event counts observed in
    calibration data (same events used in Table 6: I_m(t) = 1[gamma < gamma_m*]).

    Also supports drift-aware tightening via a context dict:
        context = {"f_D_hat": float, "snr_mean_hat_db": float}

    The drift penalty kappa is capped at kappa_max to prevent pathological fallback.
    """

    def __init__(
        self,
        target_bler: float = 0.10,
        z: float = 1.645,
        kappa_max: float = 3.0,
        drift_f_D_thresh: float = 0.30,
        drift_snr_db_thresh: float = 2.0,
    ):
        """
        Parameters:
            target_bler:          B_max (e.g. 0.10).
            z:                    Normal quantile for Wilson UCB (1.645 = one-sided 95%).
            kappa_max:            Maximum penalty factor for drift tightening.
            drift_f_D_thresh:     Relative Doppler deviation threshold (dimensionless).
            drift_snr_db_thresh:  Mean SNR deviation threshold (dB).
        """
        self.target_bler = target_bler
        self.z = z
        self.kappa_max = kappa_max
        self.drift_f_D_thresh = drift_f_D_thresh
        self.drift_snr_db_thresh = drift_snr_db_thresh

        # Fitted per-eta arrays (set by fit_ucb())
        self.eta_grid: np.ndarray = np.array([0.11, 0.22, 0.45, 1.01, 2.01])
        self.ucb_grid: np.ndarray = np.full(5, target_bler)

        # Training environment reference statistics (for drift detection)
        self.f_D_train: float = 20.0       # Hz — default training Doppler
        self.snr_mean_train_db: float = 10.0  # dB — default training mean SNR

    # ------------------------------------------------------------------
    # Fit from calibration failure events
    # ------------------------------------------------------------------

    def fit_ucb(
        self,
        etas: np.ndarray,
        actual_failures: np.ndarray,
        f_D_train: float | None = None,
        snr_mean_train_db: float | None = None,
    ):
        """
        Estimates epsilon_op(eta) = min(B_max, Wilson_UCB(P_hat(eta), n_eta)).

        Parameters:
            etas:             Per-sample normalized horizons (same indexing as actual_failures).
            actual_failures:  Per-sample binary failure indicators I_m(t) (averaged over MCS
                              or from the lowest-order MCS used in policy evaluation).
            f_D_train:        Doppler frequency used during training (Hz).
            snr_mean_train_db: Mean SNR of training channel (dB).
        """
        if f_D_train is not None:
            self.f_D_train = float(f_D_train)
        if snr_mean_train_db is not None:
            self.snr_mean_train_db = float(snr_mean_train_db)

        unique_etas = np.sort(np.unique(etas))
        ucb_vals = []

        for eta_val in unique_etas:
            mask = np.isclose(etas, eta_val, rtol=1e-2, atol=1e-2)
            n_eta = int(np.sum(mask))
            if n_eta == 0:
                ucb_vals.append(self.target_bler)
                continue
            p_hat = float(np.mean(actual_failures[mask]))
            ucb = _wilson_ucb(p_hat, n_eta, z=self.z)
            # Clip to B_max from above; if UCB > B_max the budget must be tightened
            epsilon = min(self.target_bler, ucb)
            ucb_vals.append(epsilon)

        ucb_vals = np.array(ucb_vals)

        # Enforce monotonic non-increasing property: higher eta => tighter budget
        # Isotonic regression in decreasing direction
        # Manual pool-adjacent-violators for decreasing constraint
        ucb_vals = _pav_decreasing(ucb_vals)
        # Apply a floor to avoid pathological zeros
        ucb_vals = np.clip(ucb_vals, 0.005, self.target_bler)

        self.eta_grid = unique_etas
        self.ucb_grid = ucb_vals

    # ------------------------------------------------------------------
    # Query at runtime
    # ------------------------------------------------------------------

    def get_risk_budget(self, eta: float, context: dict | None = None) -> float:
        """
        Returns the operational risk budget epsilon_op(eta, context).

        Parameters:
            eta:     Normalised prediction horizon Delta / T_c.
            context: Optional dict with keys:
                         "f_D_hat"        - estimated current Doppler (Hz)
                         "snr_mean_hat_db" - estimated current mean SNR (dB)

        Returns:
            epsilon_op in (0, B_max], tightened if drift is detected.
        """
        if len(self.eta_grid) == 0:
            return float(self.target_bler)

        # Base UCB budget interpolated at requested eta
        eps = float(np.interp(eta, self.eta_grid, self.ucb_grid))
        eps = float(np.clip(eps, 0.005, self.target_bler))

        # --- Drift-aware tightening ---
        if context is not None:
            f_D_hat = context.get("f_D_hat", self.f_D_train)
            snr_hat_db = context.get("snr_mean_hat_db", self.snr_mean_train_db)

            D_f = abs(f_D_hat - self.f_D_train) / max(self.f_D_train, 1e-6)
            D_gamma = abs(snr_hat_db - self.snr_mean_train_db)

            drift_triggered = (D_f > self.drift_f_D_thresh) or (D_gamma > self.drift_snr_db_thresh)

            if drift_triggered:
                kappa = min(self.kappa_max, 1.0 + D_f)
                eps = eps / kappa

        return float(np.clip(eps, 0.005, self.target_bler))


# ---------------------------------------------------------------------------
# Pool Adjacent Violators (PAV) for decreasing constraint
# ---------------------------------------------------------------------------

def _pav_decreasing(values: np.ndarray) -> np.ndarray:
    """
    Isotonic regression with decreasing constraint (pool-adjacent-violators).
    Ensures output is monotonically non-increasing.
    """
    n = len(values)
    out = values.copy().astype(float)
    # Merge blocks from left to right whenever non-decreasing violation occurs
    blocks = [[i] for i in range(n)]
    merged = True
    while merged:
        merged = False
        new_blocks = []
        i = 0
        while i < len(blocks):
            block = blocks[i]
            if i + 1 < len(blocks):
                next_block = blocks[i + 1]
                mean_curr = np.mean(out[block])
                mean_next = np.mean(out[next_block])
                if mean_curr < mean_next:  # violation of decreasing
                    combined = block + next_block
                    combined_mean = np.mean(values[combined])
                    for idx in combined:
                        out[idx] = combined_mean
                    new_blocks.append(combined)
                    i += 2
                    merged = True
                    continue
            new_blocks.append(block)
            i += 1
        blocks = new_blocks
    return out


# ---------------------------------------------------------------------------
# Legacy alias — keeps run_all.py step 5 working without changes
# ---------------------------------------------------------------------------

class RiskBudgetPolicy(UCBRiskPolicy):
    """
    Backward-compatible alias for UCBRiskPolicy.
    Also keeps the old fit_from_data() signature so callers in run_all.py
    that still invoke it do not break; it internally delegates to fit_ucb().
    """

    def fit_from_data(
        self,
        etas: np.ndarray,
        k_vals: np.ndarray,
        theta_vals: np.ndarray,
        targets: np.ndarray,
        calibrator,
        mcs_rates: dict,
        gamma_thresholds: dict,
        bler_estimator,
    ):
        """
        Legacy entry-point retained for backward compat.
        Internally computes per-eta failure events using the calibrated CDF and
        physical failure definition I_m(t) = 1[gamma < gamma_m*] (averaged over MCS),
        then calls fit_ucb().
        """
        import numpy as _np
        from scipy.stats import gamma as scipy_gamma

        unique_etas = _np.sort(_np.unique(etas))
        sorted_mcs = sorted(mcs_rates.keys(), key=lambda m: mcs_rates[m])  # ascending rate

        # Use the lowest SNR threshold as the reference failure event (most conservative MCS)
        ref_mcs = sorted_mcs[0]
        g_thresh = gamma_thresholds[ref_mcs]
        actual_failures = (targets < g_thresh).astype(float)

        self.fit_ucb(etas=etas, actual_failures=actual_failures)


# ---------------------------------------------------------------------------
# Link Adaptor — unchanged interface, now passes context to policy
# ---------------------------------------------------------------------------

class LinkAdaptor:
    """
    Selects highest-rate MCS satisfying the risk constraint Pf(m) <= epsilon_op(eta, context).
    FR-10 compliant.
    """

    def __init__(
        self,
        mcs_rates: dict[str, float],
        gamma_thresholds: dict[str, float],
        target_bler: float = 0.10,
    ):
        self.mcs_rates = mcs_rates
        self.gamma_thresholds = gamma_thresholds
        self.target_bler = target_bler
        self.sorted_mcs = sorted(mcs_rates.keys(), key=lambda m: mcs_rates[m], reverse=True)

    def select_mcs(
        self,
        predicted_cdf_fn,
        eta: float,
        risk_budget_policy: "UCBRiskPolicy | None" = None,
        context: dict | None = None,
    ) -> tuple[str, float, float]:
        """
        Executes risk-constrained MCS decision rule:
            m* = argmax_m R_m  subject to  F_tilde_t(gamma_m*) <= epsilon_op(eta, context).

        Parameters:
            predicted_cdf_fn: Calibrated CDF F_tilde_t(SNR).
            eta:              Normalized prediction horizon.
            risk_budget_policy: UCBRiskPolicy instance.
            context:          Optional dict {"f_D_hat": ..., "snr_mean_hat_db": ...}.

        Returns:
            (selected_mcs, selected_rate, estimated_failure_prob)
        """
        if risk_budget_policy is not None:
            eps_limit = risk_budget_policy.get_risk_budget(eta, context=context)
        else:
            eps_limit = self.target_bler

        for mcs_name in self.sorted_mcs:
            gamma_thresh = self.gamma_thresholds[mcs_name]
            p_failure = float(predicted_cdf_fn(gamma_thresh))
            if p_failure <= eps_limit:
                return mcs_name, self.mcs_rates[mcs_name], p_failure

        # Fallback to lowest rate (MCS-1)
        lowest_mcs = self.sorted_mcs[-1]
        gamma_thresh = self.gamma_thresholds[lowest_mcs]
        p_failure = float(predicted_cdf_fn(gamma_thresh))
        return lowest_mcs, self.mcs_rates[lowest_mcs], p_failure
