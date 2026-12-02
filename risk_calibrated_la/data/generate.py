"""
Dataset generator for time-correlated SNR sequences and multi-step prediction targets.
FR-03 compliant.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from ..channel.rayleigh import RayleighFadingChannel, RicianFadingChannel
from ..channel.doppler import compute_coherence_time


class SNRSequenceDataset(Dataset):
    """PyTorch Dataset holding (H_t, target_gamma, horizon_delta, Tc, f_D, eta) tuples."""

    def __init__(
        self,
        histories: np.ndarray,
        targets: np.ndarray,
        deltas: np.ndarray,
        Tcs: np.ndarray,
        f_Ds: np.ndarray,
        etas: np.ndarray,
    ):
        """
        Parameters:
            histories: (N, L) float array of linear SNR histories.
            targets: (N,) float array of target linear SNRs gamma_{t+Delta}.
            deltas: (N,) int array of prediction horizons in time steps.
            Tcs: (N,) float array of coherence times in seconds.
            f_Ds: (N,) float array of Doppler frequencies in Hz.
            etas: (N,) float array of normalized prediction horizons eta = Delta * Ts / Tc.
        """
        self.histories = torch.tensor(histories, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.deltas = torch.tensor(deltas, dtype=torch.int64)
        self.Tcs = torch.tensor(Tcs, dtype=torch.float32)
        self.f_Ds = torch.tensor(f_Ds, dtype=torch.float32)
        self.etas = torch.tensor(etas, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return {
            "history": self.histories[idx],
            "target": self.targets[idx],
            "delta": self.deltas[idx],
            "Tc": self.Tcs[idx],
            "f_D": self.f_Ds[idx],
            "eta": self.etas[idx],
        }


class DatasetGenerator:
    """Generates synthetic channel datasets across various Doppler regimes and horizons."""

    def __init__(
        self,
        history_length: int = 50,
        Ts: float = 0.001,
        coherence_convention: str = "50_percent_correlation",
        seed: int = 42,
    ):
        self.L = history_length
        self.Ts = Ts
        self.convention = coherence_convention
        self.seed = seed

    def generate_single_realization(
        self,
        f_D: float,
        eta: float,
        num_samples: int = 2000,
        avg_snr_db: float = 15.0,
        channel_type: str = "rayleigh",
        rician_k_db: float = 6.0,
    ) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
        """
        Generates history windows and target pairs for a specific f_D and eta.

        Delta (in time steps) is derived from eta: Delta = round(eta * T_c / Ts).
        """
        Tc = compute_coherence_time(f_D, convention=self.convention)
        delta_steps = max(1, int(np.round(eta * Tc / self.Ts)))

        if channel_type == "rayleigh":
            channel = RayleighFadingChannel(f_D=f_D, Ts=self.Ts, seed=self.seed)
        elif channel_type == "rician":
            channel = RicianFadingChannel(f_D=f_D, K_factor_db=rician_k_db, Ts=self.Ts, seed=self.seed)
        else:
            raise ValueError(f"Unknown channel type: {channel_type}")

        snr_seq = channel.generate_snr_sequence(num_samples=num_samples + self.L + delta_steps, avg_snr_db=avg_snr_db)

        # Sliding window extraction
        num_pairs = num_samples
        histories = np.zeros((num_pairs, self.L))
        targets = np.zeros(num_pairs)

        for i in range(num_pairs):
            t_curr = i + self.L - 1
            histories[i] = snr_seq[i : i + self.L]
            targets[i] = snr_seq[t_curr + delta_steps]

        actual_eta = (delta_steps * self.Ts) / Tc
        return histories, targets, delta_steps, Tc, f_D, actual_eta

    def build_multiregime_dataset(
        self,
        f_D_list: list[float],
        eta_list: list[float],
        samples_per_regime: int = 1000,
        avg_snr_db: float = 15.0,
        channel_type: str = "rayleigh",
        rician_k_db: float = 6.0,
    ) -> SNRSequenceDataset:
        """Constructs a composite dataset across multiple Doppler frequencies and normalized horizons."""
        all_histories = []
        all_targets = []
        all_deltas = []
        all_Tcs = []
        all_fDs = []
        all_etas = []

        run_seed = self.seed
        for f_D in f_D_list:
            for eta in eta_list:
                self.seed = run_seed
                h, t, d, Tc, fd, actual_eta = self.generate_single_realization(
                    f_D=f_D,
                    eta=eta,
                    num_samples=samples_per_regime,
                    avg_snr_db=avg_snr_db,
                    channel_type=channel_type,
                    rician_k_db=rician_k_db,
                )
                all_histories.append(h)
                all_targets.append(t)
                all_deltas.append(np.full(len(t), d, dtype=int))
                all_Tcs.append(np.full(len(t), Tc, dtype=float))
                all_fDs.append(np.full(len(t), fd, dtype=float))
                all_etas.append(np.full(len(t), actual_eta, dtype=float))
                run_seed += 1

        histories_arr = np.vstack(all_histories)
        targets_arr = np.concatenate(all_targets)
        deltas_arr = np.concatenate(all_deltas)
        Tcs_arr = np.concatenate(all_Tcs)
        fDs_arr = np.concatenate(all_fDs)
        etas_arr = np.concatenate(all_etas)

        return SNRSequenceDataset(
            histories=histories_arr,
            targets=targets_arr,
            deltas=deltas_arr,
            Tcs=Tcs_arr,
            f_Ds=fDs_arr,
            etas=etas_arr,
        )
