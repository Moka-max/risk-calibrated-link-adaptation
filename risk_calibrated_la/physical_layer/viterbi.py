"""
Viterbi Decoder implementation for Rate-1/2 K=7 Convolutional Code (g1=171_8, g2=133_8).
Supports both hard and soft decision Viterbi decoding with fast 2D matrix vectorization.
FR-04 compliant.
"""

import numpy as np


class ViterbiDecoder:
    """Viterbi Decoder for Rate-1/2, K=7 Convolutional Code (g1=171_8, g2=133_8)."""

    def __init__(self, g1: int = 0o171, g2: int = 0o133, K: int = 7):
        self.g1 = g1
        self.g2 = g2
        self.K = K
        self.num_states = 1 << (K - 1)

        self._build_trellis()

    def _build_trellis(self):
        """Precomputes state transitions and output bits for all 2^(K-1) states."""
        self.mask1 = [(self.g1 >> i) & 1 for i in range(self.K)]
        self.mask2 = [(self.g2 >> i) & 1 for i in range(self.K)]

        self.next_state = np.zeros((self.num_states, 2), dtype=int)
        self.output_bits = np.zeros((self.num_states, 2, 2), dtype=int)
        self.prev_state = np.zeros((self.num_states, 2), dtype=int)
        self.input_bit = np.zeros((self.num_states, 2), dtype=int)

        for s in range(self.num_states):
            for u in (0, 1):
                reg = np.zeros(self.K, dtype=int)
                reg[0] = u
                for j in range(1, self.K):
                    reg[j] = (s >> (j - 1)) & 1

                out1 = np.sum(reg * self.mask1) % 2
                out2 = np.sum(reg * self.mask2) % 2

                ns = u | ((s & 0x1F) << 1)
                self.next_state[s, u] = ns
                self.output_bits[s, u] = [out1, out2]

        pred_count = np.zeros(self.num_states, dtype=int)
        for s in range(self.num_states):
            for u in (0, 1):
                ns = self.next_state[s, u]
                idx = pred_count[ns]
                self.prev_state[ns, idx] = s
                self.input_bit[ns, idx] = u
                pred_count[ns] += 1

    def decode_hard(self, received_bits: np.ndarray, message_length: int) -> np.ndarray:
        """
        Hard decision Viterbi decoding with Hamming distance metric.
        """
        N = len(received_bits) // 2
        path_metrics = np.full(self.num_states, 1e9)
        path_metrics[0] = 0.0

        traceback_states = np.zeros((N, self.num_states), dtype=int)
        traceback_inputs = np.zeros((N, self.num_states), dtype=int)

        r_pairs = received_bits.reshape((N, 2))

        for t in range(N):
            new_metrics = np.full(self.num_states, 1e9)
            r = r_pairs[t]

            for s in range(self.num_states):
                if path_metrics[s] >= 1e8:
                    continue

                for u in (0, 1):
                    out = self.output_bits[s, u]
                    metric = path_metrics[s] + np.sum(out != r)
                    ns = self.next_state[s, u]

                    if metric < new_metrics[ns]:
                        new_metrics[ns] = metric
                        traceback_states[t, ns] = s
                        traceback_inputs[t, ns] = u

            path_metrics = new_metrics

        curr_state = 0  # End at state 0 due to flush tail
        decoded_inputs = np.zeros(N, dtype=int)

        for t in range(N - 1, -1, -1):
            decoded_inputs[t] = traceback_inputs[t, curr_state]
            curr_state = traceback_states[t, curr_state]

        return decoded_inputs[:message_length]

    def decode_soft(self, llrs: np.ndarray, message_length: int) -> np.ndarray:
        """
        Vectorized Soft decision Viterbi decoding using LLR branch metrics.
        LLR > 0 favors bit 0, LLR < 0 favors bit 1.
        """
        N = len(llrs) // 2
        path_metrics = np.full(self.num_states, -1e9)
        path_metrics[0] = 0.0

        traceback_states = np.zeros((N, self.num_states), dtype=int)
        traceback_inputs = np.zeros((N, self.num_states), dtype=int)

        llr_pairs = llrs.reshape((N, 2))

        # Output sign map: (64, 2, 2), bit 0 -> +1, bit 1 -> -1
        out_bits_sign = 1.0 - 2.0 * self.output_bits.astype(float)

        prev_s = self.prev_state  # (64, 2)
        in_b = self.input_bit     # (64, 2)

        for t in range(N):
            llr = llr_pairs[t]  # (2,)
            b_metrics = np.sum(out_bits_sign * llr, axis=-1)  # (64, 2)

            cand_metrics = path_metrics[prev_s] + b_metrics[prev_s, in_b]  # (64, 2)

            best_idx = np.argmax(cand_metrics, axis=1)  # (64,)
            path_metrics = cand_metrics[np.arange(self.num_states), best_idx]

            traceback_states[t] = prev_s[np.arange(self.num_states), best_idx]
            traceback_inputs[t] = in_b[np.arange(self.num_states), best_idx]

        curr_state = 0  # End at state 0 due to flush tail
        decoded_inputs = np.zeros(N, dtype=int)

        for t in range(N - 1, -1, -1):
            decoded_inputs[t] = traceback_inputs[t, curr_state]
            curr_state = traceback_states[t, curr_state]

        return decoded_inputs[:message_length]
