"""
Empirical Block Error Rate (BLER) Estimation & Threshold Determination Module.
Simulates transmission: random bits -> Rate-1/2 convolutional encoder -> Modulator
-> AWGN / Fading -> Demodulator -> Viterbi Decoder -> BLER measurement.
FR-05 compliant.
"""

import os
import json
import numpy as np
from scipy.interpolate import interp1d
from .modulation import DigitalModulation
from .convolutional import ConvolutionalEncoder
from .viterbi import ViterbiDecoder


class BLEREstimator:
    """Estimates coded BLER curves, determines gamma_m* thresholds, and evaluates B_m(gamma)."""

    def __init__(self, block_size_bits: int = 512, cache_dir: str = "results/bler_cache"):
        self.block_size_bits = block_size_bits
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        self.encoder = ConvolutionalEncoder()
        self.decoder = ViterbiDecoder()

        self._interpolators = {}

    def simulate_single_block(
        self, modulator: DigitalModulation, snr_linear: float, use_soft_decisions: bool = True
    ) -> bool:
        """
        Simulates transmission of one codeword block over AWGN channel at given SNR.

        Returns:
            has_error: True if block has 1 or more decoded bit errors, False otherwise.
        """
        # Generate random message bits
        message_bits = np.random.randint(0, 2, size=self.block_size_bits)

        # Convolutional encoding with flush tail
        coded_bits = self.encoder.encode(message_bits, flush=True)

        # Zero-pad coded bits to multiple of bps if needed
        bps = modulator.bps
        rem = len(coded_bits) % bps
        if rem != 0:
            pad_len = bps - rem
            coded_bits_padded = np.concatenate([coded_bits, np.zeros(pad_len, dtype=int)])
        else:
            coded_bits_padded = coded_bits

        # Modulate
        tx_symbols = modulator.modulate(coded_bits_padded)

        # Add AWGN noise: Es = 1.0, N0 = Es / SNR_linear, noise_var per real dim = N0 / 2
        N0 = 1.0 / max(snr_linear, 1e-10)
        noise_std = np.sqrt(N0 / 2.0)
        noise = noise_std * (np.random.randn(len(tx_symbols)) + 1j * np.random.randn(len(tx_symbols)))
        rx_symbols = tx_symbols + noise

        # Demodulate & Viterbi decode
        if use_soft_decisions:
            llrs = modulator.demodulate_soft_llr(rx_symbols, noise_variance=N0 / 2.0)
            llrs = llrs[: len(coded_bits)]
            decoded_bits = self.decoder.decode_soft(llrs, message_length=self.block_size_bits)
        else:
            rx_bits = modulator.demodulate_hard(rx_symbols)
            rx_bits = rx_bits[: len(coded_bits)]
            decoded_bits = self.decoder.decode_hard(rx_bits, message_length=self.block_size_bits)

        # Block error if any bit differs
        bit_errors = np.sum(message_bits != decoded_bits)
        return bit_errors > 0

    def estimate_bler_curve(
        self,
        mod_type: str,
        snr_db_range: np.ndarray,
        num_blocks_per_snr: int = 50,
        use_cache: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Estimates BLER curve B_m(gamma) across an SNR sweep in dB.

        Returns:
            snr_db_range: Array of SNR values in dB.
            bler_values: Array of estimated BLER probabilities.
        """
        cache_file = os.path.join(self.cache_dir, f"bler_{mod_type}_{self.block_size_bits}.json")

        if use_cache and os.path.exists(cache_file):
            with open(cache_file, "r") as f:
                data = json.load(f)
            return np.array(data["snr_db"]), np.array(data["bler"])

        modulator = DigitalModulation(mod_type)
        bler_values = []

        for snr_db in snr_db_range:
            snr_linear = 10.0 ** (snr_db / 10.0)
            errors = 0
            for _ in range(num_blocks_per_snr):
                if self.simulate_single_block(modulator, snr_linear):
                    errors += 1
            bler = errors / num_blocks_per_snr
            bler_values.append(bler)

        bler_values = np.array(bler_values)

        if use_cache:
            with open(cache_file, "w") as f:
                json.dump({"snr_db": snr_db_range.tolist(), "bler": bler_values.tolist()}, f, indent=2)

        return snr_db_range, bler_values

    def compute_snr_thresholds(
        self,
        target_bler: float = 0.10,
        use_cache: bool = True,
    ) -> dict[str, float]:
        """
        Calculates gamma_m* (in linear SNR) such that B_m(gamma_m*) = target_bler
        for all 4 supported MCS levels.
        """
        mcs_configs = {
            "MCS-1": {"mod": "BPSK", "snr_sweep": np.linspace(-4, 4, 21)},
            "MCS-2": {"mod": "QPSK", "snr_sweep": np.linspace(-1, 7, 21)},
            "MCS-3": {"mod": "16-QAM", "snr_sweep": np.linspace(3, 13, 21)},
            "MCS-4": {"mod": "64-QAM", "snr_sweep": np.linspace(8, 18, 21)},
        }

        thresholds = {}

        for mcs_name, cfg in mcs_configs.items():
            snr_db, bler = self.estimate_bler_curve(
                mod_type=cfg["mod"],
                snr_db_range=cfg["snr_sweep"],
                num_blocks_per_snr=50,
                use_cache=use_cache,
            )

            # Monotonic inverse interpolation for threshold extraction
            sorted_idx = np.argsort(snr_db)
            snr_sorted = snr_db[sorted_idx]
            bler_sorted = np.maximum.accumulate(bler[sorted_idx][::-1])[::-1]  # Ensure monotonicity
            bler_sorted = np.clip(bler_sorted, 1e-4, 1.0)

            # Store interpolator for get_actual_bler
            self._interpolators[mcs_name] = interp1d(
                snr_sorted, bler_sorted, kind="linear", bounds_error=False, fill_value=(1.0, 0.0)
            )

            # Interpolate to find SNR corresponding to target_bler
            if target_bler > bler_sorted[0]:
                thresh_db = snr_sorted[0]
            elif target_bler < bler_sorted[-1]:
                thresh_db = snr_sorted[-1]
            else:
                f_interp = interp1d(np.log10(bler_sorted), snr_sorted, kind="linear")
                thresh_db = float(f_interp(np.log10(target_bler)))

            thresh_linear = 10.0 ** (thresh_db / 10.0)
            thresholds[mcs_name] = thresh_linear

        return thresholds

    def get_actual_bler(self, mcs_name: str, snr_linear: float | np.ndarray) -> float | np.ndarray:
        """Evaluates empirical BLER B_m(gamma) for a given MCS and received SNR."""
        if mcs_name not in self._interpolators:
            self.compute_snr_thresholds(target_bler=0.10, use_cache=True)

        snr_db = 10.0 * np.log10(np.maximum(snr_linear, 1e-6))
        bler = self._interpolators[mcs_name](snr_db)
        return bler
