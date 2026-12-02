"""
Rate-1/2 Convolutional Encoder module.
Uses standard industry standard polynomials (171, 133) in octal with constraint length K=7.
FR-04 compliant.
"""

import numpy as np


class ConvolutionalEncoder:
    """Rate-1/2, Constraint Length K=7 Convolutional Encoder."""

    def __init__(self, g1: int = 0o171, g2: int = 0o133, K: int = 7):
        self.g1 = g1
        self.g2 = g2
        self.K = K
        self.code_rate = 0.5

        # Convert generator octals to bit masks
        self.mask1 = [(g1 >> i) & 1 for i in range(K)]
        self.mask2 = [(g2 >> i) & 1 for i in range(K)]

    def encode(self, data_bits: np.ndarray, flush: bool = True) -> np.ndarray:
        """
        Encodes input binary array.

        Parameters:
            data_bits: 1D numpy array of bits (0 or 1).
            flush: If True, appends (K-1) zero tail bits to return encoder to state 0.

        Returns:
            encoded_bits: 1D numpy array of encoded bits.
        """
        if flush:
            bits = np.concatenate([data_bits, np.zeros(self.K - 1, dtype=int)])
        else:
            bits = data_bits.copy()

        shift_reg = np.zeros(self.K, dtype=int)
        output_bits = np.zeros(2 * len(bits), dtype=int)

        for i, b in enumerate(bits):
            shift_reg[1:] = shift_reg[:-1]
            shift_reg[0] = b

            out1 = np.sum(shift_reg * self.mask1) % 2
            out2 = np.sum(shift_reg * self.mask2) % 2

            output_bits[2 * i] = out1
            output_bits[2 * i + 1] = out2

        return output_bits
