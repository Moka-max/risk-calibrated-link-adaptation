"""
Dataset splitting utilities.
Implements per-regime chronological block splits to ensure train, calibration,
and test sets contain samples across all evaluated prediction horizons.
NFR-01 compliance.
"""

import numpy as np
from .generate import SNRSequenceDataset, DatasetGenerator


def build_and_split_multiregime_dataset(
    generator: DatasetGenerator,
    f_D_list: list[float],
    eta_list: list[float],
    samples_per_regime: int = 1200,
    avg_snr_db: float = 15.0,
    train_ratio: float = 0.70,
    calib_ratio: float = 0.15,
    test_ratio: float = 0.15,
    channel_type: str = "rayleigh",
    rician_k_db: float = 6.0,
) -> tuple[SNRSequenceDataset, SNRSequenceDataset, SNRSequenceDataset]:
    """
    Generates datasets across Doppler frequencies and horizons, splitting each regime
    chronologically into 70% Train, 15% Calibration, and 15% Test.
    Prevents temporal leakage while ensuring all splits cover all horizons.
    """
    train_histories, train_targets, train_deltas, train_Tcs, train_fDs, train_etas = [], [], [], [], [], []
    calib_histories, calib_targets, calib_deltas, calib_Tcs, calib_fDs, calib_etas = [], [], [], [], [], []
    test_histories, test_targets, test_deltas, test_Tcs, test_fDs, test_etas = [], [], [], [], [], []

    run_seed = generator.seed
    for f_D in f_D_list:
        for eta in eta_list:
            generator.seed = run_seed
            h, t, d, Tc, fd, actual_eta = generator.generate_single_realization(
                f_D=f_D,
                eta=eta,
                num_samples=samples_per_regime,
                avg_snr_db=avg_snr_db,
                channel_type=channel_type,
                rician_k_db=rician_k_db,
            )
            n_regime = len(t)
            n_train = int(n_regime * train_ratio)
            n_calib = int(n_regime * calib_ratio)

            # Train block
            train_histories.append(h[:n_train])
            train_targets.append(t[:n_train])
            train_deltas.append(np.full(n_train, d, dtype=int))
            train_Tcs.append(np.full(n_train, Tc, dtype=float))
            train_fDs.append(np.full(n_train, fd, dtype=float))
            train_etas.append(np.full(n_train, actual_eta, dtype=float))

            # Calib block
            calib_histories.append(h[n_train : n_train + n_calib])
            calib_targets.append(t[n_train : n_train + n_calib])
            calib_deltas.append(np.full(n_calib, d, dtype=int))
            calib_Tcs.append(np.full(n_calib, Tc, dtype=float))
            calib_fDs.append(np.full(n_calib, fd, dtype=float))
            calib_etas.append(np.full(n_calib, actual_eta, dtype=float))

            # Test block
            test_histories.append(h[n_train + n_calib :])
            test_targets.append(t[n_train + n_calib :])
            n_test = len(t) - (n_train + n_calib)
            test_deltas.append(np.full(n_test, d, dtype=int))
            test_Tcs.append(np.full(n_test, Tc, dtype=float))
            test_fDs.append(np.full(n_test, fd, dtype=float))
            test_etas.append(np.full(n_test, actual_eta, dtype=float))

            run_seed += 1

    def make_ds(h_list, t_list, d_list, Tc_list, fd_list, eta_list):
        return SNRSequenceDataset(
            histories=np.vstack(h_list),
            targets=np.concatenate(t_list),
            deltas=np.concatenate(d_list),
            Tcs=np.concatenate(Tc_list),
            f_Ds=np.concatenate(fd_list),
            etas=np.concatenate(eta_list),
        )

    train_ds = make_ds(train_histories, train_targets, train_deltas, train_Tcs, train_fDs, train_etas)
    calib_ds = make_ds(calib_histories, calib_targets, calib_deltas, calib_Tcs, calib_fDs, calib_etas)
    test_ds = make_ds(test_histories, test_targets, test_deltas, test_Tcs, test_fDs, test_etas)

    return train_ds, calib_ds, test_ds


def split_dataset_chronological(
    dataset: SNRSequenceDataset,
    train_ratio: float = 0.70,
    calib_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[SNRSequenceDataset, SNRSequenceDataset, SNRSequenceDataset]:
    """Chronological split of a single dataset tensor."""
    total_len = len(dataset)
    train_end = int(total_len * train_ratio)
    calib_end = train_end + int(total_len * calib_ratio)

    def extract_sub_ds(start_idx: int, end_idx: int) -> SNRSequenceDataset:
        return SNRSequenceDataset(
            histories=dataset.histories[start_idx:end_idx].numpy(),
            targets=dataset.targets[start_idx:end_idx].numpy(),
            deltas=dataset.deltas[start_idx:end_idx].numpy(),
            Tcs=dataset.Tcs[start_idx:end_idx].numpy(),
            f_Ds=dataset.f_Ds[start_idx:end_idx].numpy(),
            etas=dataset.etas[start_idx:end_idx].numpy(),
        )

    return extract_sub_ds(0, train_end), extract_sub_ds(train_end, calib_end), extract_sub_ds(calib_end, total_len)
