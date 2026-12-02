"""
Digital Modulation and Demodulation Module (BPSK, QPSK, 16-QAM, 64-QAM).
Supports Gray mapping, hard demodulation, and soft LLR calculation.
FR-04 compliant.
"""

import numpy as np


class DigitalModulation:
    """Implements BPSK, QPSK, 16-QAM, and 64-QAM modulators and demodulators."""

    MODULATION_TYPES = ["BPSK", "QPSK", "16-QAM", "64-QAM"]

    def __init__(self, mod_type: str):
        if mod_type not in self.MODULATION_TYPES:
            raise ValueError(f"Unsupported modulation type: {mod_type}. Must be one of {self.MODULATION_TYPES}")

        self.mod_type = mod_type
        if mod_type == "BPSK":
            self.bps = 1
        elif mod_type == "QPSK":
            self.bps = 2
        elif mod_type == "16-QAM":
            self.bps = 4
        elif mod_type == "64-QAM":
            self.bps = 6

        self._init_constellation()

    def _init_constellation(self):
        """Constructs normalized constellation map with Gray coding."""
        if self.mod_type == "BPSK":
            # 0 -> +1, 1 -> -1
            self.constellation = np.array([1.0, -1.0], dtype=complex)
            self.es_avg = 1.0

        elif self.mod_type == "QPSK":
            # 2 bits per symbol
            # 00 -> 1+j, 01 -> -1+j, 11 -> -1-j, 10 -> 1-j
            c = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j], dtype=complex)
            self.constellation = c / np.sqrt(2.0)
            self.es_avg = 1.0

        elif self.mod_type == "16-QAM":
            # 4 bits per symbol, PAM levels: -3, -1, 1, 3
            levels = np.array([-3, -1, 3, 1])
            I, Q = np.meshgrid(levels, levels)
            c = (I + 1j * Q).flatten()
            # Normalize average energy to 1.0 (mean square of PAM levels is 5)
            self.constellation = c / np.sqrt(10.0)
            self.es_avg = 1.0

        elif self.mod_type == "64-QAM":
            # 6 bits per symbol, PAM levels: -7, -5, -3, -1, 7, 5, 3, 1
            levels = np.array([-7, -5, -3, -1, 7, 5, 3, 1])
            I, Q = np.meshgrid(levels, levels)
            c = (I + 1j * Q).flatten()
            # Normalize average energy to 1.0 (mean square of 64-QAM is 42)
            self.constellation = c / np.sqrt(42.0)
            self.es_avg = 1.0

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """
        Modulates a 1D binary array into complex symbols.

        Parameters:
            bits: 1D numpy array of 0s and 1s. Length must be a multiple of bps.

        Returns:
            symbols: 1D complex numpy array of modulated symbols.
        """
        if len(bits) % self.bps != 0:
            raise ValueError(f"Bit sequence length ({len(bits)}) must be a multiple of {self.bps} for {self.mod_type}.")

        num_symbols = len(bits) // self.bps
        bit_blocks = bits.reshape((num_symbols, self.bps))

        if self.mod_type == "BPSK":
            indices = bit_blocks.squeeze(-1)
            return self.constellation[indices]

        # Convert bit blocks to integer symbol indices
        powers_of_two = 2 ** np.arange(self.bps - 1, -1, -1)
        indices = np.dot(bit_blocks, powers_of_two)
        return self.constellation[indices]

    def demodulate_hard(self, received_symbols: np.ndarray) -> np.ndarray:
        """
        Hard decision minimum distance demodulator.

        Parameters:
            received_symbols: 1D complex numpy array.

        Returns:
            bits: 1D numpy array of 0s and 1s.
        """
        # Distance to all constellation points
        distances = np.abs(received_symbols[:, np.newaxis] - self.constellation[np.newaxis, :])
        nearest_indices = np.argmin(distances, axis=1)

        # Convert back to bit blocks
        bit_blocks = np.zeros((len(received_symbols), self.bps), dtype=int)
        for i in range(self.bps):
            bit_blocks[:, i] = (nearest_indices >> (self.bps - 1 - i)) & 1

        return bit_blocks.flatten()

    def demodulate_soft_llr(self, received_symbols: np.ndarray, noise_variance: float) -> np.ndarray:
        """
        Computes max-log Log-Likelihood Ratios (LLR) for each bit position.
        LLR > 0 favors bit 0, LLR < 0 favors bit 1.

        Parameters:
            received_symbols: 1D complex numpy array.
            noise_variance: N0 / 2 or noise power per complex dimension.

        Returns:
            llrs: 1D float array of LLR values for each encoded bit.
        """
        num_symbols = len(received_symbols)
        num_const = len(self.constellation)

        # Precompute bit mask matrices for constellation points
        const_indices = np.arange(num_const)
        bit_masks = np.zeros((num_const, self.bps), dtype=int)
        for b in range(self.bps):
            bit_masks[:, b] = (const_indices >> (self.bps - 1 - b)) & 1

        # Calculate squared distances
        dist_sq = np.abs(received_symbols[:, np.newaxis] - self.constellation[np.newaxis, :]) ** 2

        llrs = np.zeros((num_symbols, self.bps))

        for b in range(self.bps):
            mask_0 = bit_masks[:, b] == 0
            mask_1 = bit_masks[:, b] == 1

            min_dist_0 = np.min(dist_sq[:, mask_0], axis=1)
            min_dist_1 = np.min(dist_sq[:, mask_1], axis=1)

            # Max-log LLR approximation: LLR = (min_dist_1 - min_dist_0) / noise_variance
            llrs[:, b] = (min_dist_1 - min_dist_0) / max(noise_variance, 1e-12)

        return llrs.flatten()
