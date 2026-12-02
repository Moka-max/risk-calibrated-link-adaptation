"""
Experiment E-06: Primary Link Adaptation Evaluation.
Compares all baselines (B-1 through B-7) across normalized prediction horizons eta = Delta / T_c.

Figures produced:
  fig4_goodput_vs_horizon.png       — Goodput vs eta (per-horizon breakdown, supplementary)
  fig4b_goodput_bler_frontier.png   — Goodput–BLER frontier (aggregate + short-horizon, headline)

Tables produced:
  table2_baselines_comparison.csv   — Per-baseline × per-eta metrics + 95% bootstrap CIs

FR-10, E-06 compliant. Bootstrap CIs follow per-packet resampling over channel episodes.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..link_adaptation.baselines import evaluate_all_baselines
from ..physical_layer.bler_curves import BLEREstimator
from ..data.generate import SNRSequenceDataset
from .ieee_style import (
    apply_ieee_style,
    IEEE_ONE_COLUMN,
    IEEE_ONE_COLUMN_TALL,
    IEEE_COLORS,
    IEEE_MARKERS,
    IEEE_LINESTYLES,
)


# ---------------------------------------------------------------------------
# Shannon Ergodic Capacity helper
# ---------------------------------------------------------------------------

def compute_ergodic_capacity(targets: np.ndarray) -> float:
    """
    Computes Shannon ergodic capacity C = E[log2(1 + gamma)] in bps/Hz.

    Parameters:
        targets: Array of instantaneous linear SNR values (gamma).

    Returns:
        Scalar ergodic capacity in bits/s/Hz.
    """
    targets_nonneg = np.maximum(targets, 0.0)
    return float(np.mean(np.log2(1.0 + targets_nonneg)))


# ---------------------------------------------------------------------------
# Bootstrap CI helper
# ---------------------------------------------------------------------------

def _bootstrap_ci(
    selected_mcs_list: list[str],
    targets: np.ndarray,
    mcs_rates: dict[str, float],
    bler_estimator: BLEREstimator,
    target_bler: float = 0.10,
    n_boot: int = 1000,
    ci: float = 0.95,
    episode_len: int = 10,
) -> dict[str, tuple[float, float]]:
    """
    Per-packet bootstrap CI on goodput and BLER.

    Resamples channel EPISODES of length `episode_len` rather than individual packets
    to respect temporal correlation in the channel traces.

    Returns dict with keys:
        "goodput_ci" -> (lower, upper)
        "bler_ci"    -> (lower, upper)
    """
    N = len(targets)
    rates_arr = np.array([mcs_rates[m] for m in selected_mcs_list])
    bler_arr = np.array([bler_estimator.get_actual_bler(m, g) for m, g in zip(selected_mcs_list, targets)])
    goodput_arr = rates_arr * (1.0 - bler_arr)
    violation_arr = (bler_arr > target_bler).astype(float)

    # Build episode indices
    n_episodes = max(1, N // episode_len)
    episode_starts = np.arange(n_episodes) * episode_len

    g_boots = np.empty(n_boot)
    b_boots = np.empty(n_boot)

    rng = np.random.default_rng(42)
    for b in range(n_boot):
        sampled_ep = rng.choice(episode_starts, size=n_episodes, replace=True)
        idx = np.concatenate([
            np.arange(s, min(s + episode_len, N)) for s in sampled_ep
        ])
        g_boots[b] = float(np.mean(goodput_arr[idx]))
        b_boots[b] = float(np.mean(bler_arr[idx]))

    alpha = 1.0 - ci
    q_lo, q_hi = (alpha / 2) * 100, (1 - alpha / 2) * 100
    return {
        "goodput_ci": (float(np.percentile(g_boots, q_lo)), float(np.percentile(g_boots, q_hi))),
        "bler_ci": (float(np.percentile(b_boots, q_lo)), float(np.percentile(b_boots, q_hi))),
    }


# ---------------------------------------------------------------------------
# Frontier plot
# ---------------------------------------------------------------------------

def _plot_goodput_bler_frontier(
    baseline_names: list[str],
    goodputs: dict[str, float],
    blers: dict[str, float],
    goodput_cis: dict[str, tuple],
    bler_cis: dict[str, tuple],
    target_bler: float,
    title_suffix: str,
    out_path: str,
    shannon_capacity: float | None = None,
):
    """
    Goodput–BLER frontier scatter plot.

    x-axis: Actual BLER (← methods left of B_max vertical line are reliability-admissible)
    y-axis: Goodput (bps/Hz) (↑ higher is better among admissible methods)

    Admissible methods (BLER ≤ B_max): filled markers, forest-green to highlight proposed.
    Violating methods (BLER > B_max): open markers, muted colors.
    """
    colors = {
        "B-1: Fixed MCS":             "#555555",
        "B-2: Instantaneous-CSI":     "#7570b3",
        "B-3: Point-Prediction GRU":  "#d95f02",
        "B-4: Gamma-GRU + Fixed Risk":"#e7298a",
        "B-5: Proposed Method":        "#1b9e77",
        "B-6: 3GPP OLLA Baseline":    "#1f78b4",
        "B-7: Naive Fallback Baseline":"#8c564b",
    }
    markers = {
        "B-1: Fixed MCS":             "s",
        "B-2: Instantaneous-CSI":     "^",
        "B-3: Point-Prediction GRU":  "v",
        "B-4: Gamma-GRU + Fixed Risk":"D",
        "B-5: Proposed Method":        "o",
        "B-6: 3GPP OLLA Baseline":    "X",
        "B-7: Naive Fallback Baseline":"P",
    }
    short_labels = {
        "B-1: Fixed MCS":             "B-1",
        "B-2: Instantaneous-CSI":     "B-2",
        "B-3: Point-Prediction GRU":  "B-3",
        "B-4: Gamma-GRU + Fixed Risk":"B-4",
        "B-5: Proposed Method":        "Proposed",
        "B-6: 3GPP OLLA Baseline":    "OLLA",
        "B-7: Naive Fallback Baseline":"B-7",
    }

    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    ax.axvline(x=target_bler, color="black", linestyle="--", lw=1.2,
               label=f"$B_{{\\max}}={target_bler}$", zorder=1)
    ax.axvspan(target_bler, 1.0, alpha=0.06, color="crimson", zorder=0)
    ax.text(target_bler + 0.005, 0.05,
            "Violation", color="crimson", fontsize=7.0, va="bottom")

    if shannon_capacity is not None:
        ax.axhline(
            y=shannon_capacity, color="#333333", linestyle=":", lw=1.2,
            label=f"Capacity ($C={shannon_capacity:.2f}$)", zorder=1
        )
        max_y = max(shannon_capacity, max(goodputs.values()))
        ax.set_ylim(bottom=0.0, top=max_y * 1.35)

    for b in baseline_names:
        g = goodputs[b]
        bl = blers[b]
        g_ci = goodput_cis.get(b, (g, g))
        bl_ci = bler_cis.get(b, (bl, bl))

        admissible = bl <= target_bler
        fc = colors[b] if admissible else "none"
        ec = colors[b]
        ms = 45 if b == "B-5: Proposed Method" else 28

        # Error bars
        ax.errorbar(
            bl, g,
            xerr=[[bl - bl_ci[0]], [bl_ci[1] - bl]],
            yerr=[[g - g_ci[0]], [g_ci[1] - g]],
            fmt="none", color=ec, alpha=0.5, capsize=2, linewidth=0.8,
        )
        ax.scatter(bl, g, s=ms, color=fc, edgecolors=ec, linewidths=1.2,
                   marker=markers[b], zorder=5,
                   label=f"{short_labels[b]} ({g:.2f}, {bl:.2f})")

    ax.set_xlabel("Actual BLER")
    ax.set_ylabel("Goodput (bps/Hz)")
    ax.set_title(f"Goodput–BLER Frontier{title_suffix}")
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9, handletextpad=0.2, borderpad=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def run_link_adaptation_eval(
    gamma_gru_model,
    point_gru_model,
    calibrator,
    risk_policy,
    test_dataset: SNRSequenceDataset,
    mcs_rates: dict[str, float],
    gamma_thresholds: dict[str, float],
    bler_estimator: BLEREstimator,
    target_bler: float = 0.10,
    fig_dir: str = "results/figures",
    tables_dir: str = "results/tables",
    device: str = "cpu",
) -> pd.DataFrame:
    """Runs Experiment E-06: generates per-eta comparison table and frontier plots."""
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    apply_ieee_style()

    etas_all = test_dataset.etas.numpy()
    etas_unique = np.sort(np.unique(etas_all))

    baseline_names = [
        "B-1: Fixed MCS",
        "B-2: Instantaneous-CSI",
        "B-3: Point-Prediction GRU",
        "B-4: Gamma-GRU + Fixed Risk",
        "B-5: Proposed Method",
        "B-6: 3GPP OLLA Baseline",
        "B-7: Naive Fallback Baseline",
    ]

    goodput_by_eta = {b: [] for b in baseline_names}
    bler_by_eta = {b: [] for b in baseline_names}
    capacity_by_eta = []
    summary_rows = []

    # ------------------------------------------------------------------
    # Per-eta results
    # ------------------------------------------------------------------
    for eta_val in etas_unique:
        mask = np.isclose(etas_all, eta_val, rtol=1e-2, atol=1e-2)
        sub_dataset = SNRSequenceDataset(
            histories=test_dataset.histories[mask].numpy(),
            targets=test_dataset.targets[mask].numpy(),
            deltas=test_dataset.deltas[mask].numpy(),
            Tcs=test_dataset.Tcs[mask].numpy(),
            f_Ds=test_dataset.f_Ds[mask].numpy(),
            etas=test_dataset.etas[mask].numpy(),
        )

        targets_sub = sub_dataset.targets.numpy()
        cap_val = compute_ergodic_capacity(targets_sub)
        capacity_by_eta.append(cap_val)

        res = evaluate_all_baselines(
            gamma_gru_model=gamma_gru_model,
            point_gru_model=point_gru_model,
            calibrator=calibrator,
            risk_policy=risk_policy,
            test_dataset=sub_dataset,
            mcs_rates=mcs_rates,
            gamma_thresholds=gamma_thresholds,
            bler_estimator=bler_estimator,
            target_bler=target_bler,
            device=device,
        )

        for b in baseline_names:
            goodput_by_eta[b].append(res[b]["goodput"])
            bler_by_eta[b].append(res[b]["bler"])

            # Bootstrap CI per (eta, baseline)
            ci_res = _bootstrap_ci(
                selected_mcs_list=res[b]["selected_mcs"],
                targets=targets_sub,
                mcs_rates=mcs_rates,
                bler_estimator=bler_estimator,
                target_bler=target_bler,
                n_boot=1000,
            )

            summary_rows.append({
                "Baseline": b,
                "Normalized Horizon (eta)": eta_val,
                "Goodput (bps/Hz)": res[b]["goodput"],
                "Goodput CI Lower": ci_res["goodput_ci"][0],
                "Goodput CI Upper": ci_res["goodput_ci"][1],
                "Shannon Capacity (bps/Hz)": cap_val,
                "Actual BLER": res[b]["bler"],
                "BLER CI Lower": ci_res["bler_ci"][0],
                "BLER CI Upper": ci_res["bler_ci"][1],
                "Violation Rate": res[b]["violation_rate"],
                "Switching Rate": res[b]["switching_rate"],
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(tables_dir, "table2_baselines_comparison.csv"), index=False)

    # ------------------------------------------------------------------
    # Fig A: Goodput vs eta (supplementary figure, kept for comparison)
    # ------------------------------------------------------------------
    short_labels_fig = {
        "B-1: Fixed MCS":             "B-1: Fixed MCS",
        "B-2: Instantaneous-CSI":     "B-2: Inst-CSI",
        "B-3: Point-Prediction GRU":  "B-3: Point-GRU",
        "B-4: Gamma-GRU + Fixed Risk":"B-4: Gamma-Fixed",
        "B-5: Proposed Method":        "B-5: Proposed",
        "B-6: 3GPP OLLA Baseline":    "B-6: OLLA",
        "B-7: Naive Fallback Baseline":"B-7: Fallback",
    }
    colors = {
        "B-1: Fixed MCS":             "#555555",
        "B-2: Instantaneous-CSI":     "#7570b3",
        "B-3: Point-Prediction GRU":  "#d95f02",
        "B-4: Gamma-GRU + Fixed Risk":"#e7298a",
        "B-5: Proposed Method":        "#1b9e77",
        "B-6: 3GPP OLLA Baseline":    "#1f78b4",
        "B-7: Naive Fallback Baseline":"#8c564b",
    }
    markers = {
        "B-1: Fixed MCS": "s", "B-2: Instantaneous-CSI": "^",
        "B-3: Point-Prediction GRU": "v", "B-4: Gamma-GRU + Fixed Risk": "D",
        "B-5: Proposed Method": "o", "B-6: 3GPP OLLA Baseline": "X",
        "B-7: Naive Fallback Baseline": "P",
    }

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(etas_unique, capacity_by_eta, marker="*", color="#111111",
            linestyle="--", linewidth=1.2, ms=4.5,
            label=f"Capacity ($C={np.mean(capacity_by_eta):.2f}$)")
    for b in baseline_names:
        lw = 1.6 if b == "B-5: Proposed Method" else 1.1
        ms = 4.5 if b == "B-5: Proposed Method" else 3.5
        ax.plot(etas_unique, goodput_by_eta[b], marker=markers[b],
                color=colors[b], linewidth=lw, ms=ms, label=short_labels_fig[b])
    ax.set_title(r"Goodput vs. Horizon $\eta = \Delta / T_c$")
    ax.set_xlabel(r"Normalized Horizon $\eta = \Delta / T_c$")
    ax.set_ylabel("Goodput (bps/Hz)")
    ax.set_ylim(bottom=0.0, top=max(capacity_by_eta) * 1.15)
    ax.legend(fontsize=6.2, loc="upper right", framealpha=0.88, handletextpad=0.2, borderpad=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_goodput_vs_horizon.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig B: Goodput–BLER frontier — AGGREGATE (all horizons)
    # ------------------------------------------------------------------
    agg_goodput_ci = {}
    agg_bler_ci = {}
    # Full-dataset bootstrap CI for aggregate frontier
    res_full = evaluate_all_baselines(
        gamma_gru_model=gamma_gru_model,
        point_gru_model=point_gru_model,
        calibrator=calibrator,
        risk_policy=risk_policy,
        test_dataset=test_dataset,
        mcs_rates=mcs_rates,
        gamma_thresholds=gamma_thresholds,
        bler_estimator=bler_estimator,
        target_bler=target_bler,
        device=device,
    )
    agg_goodputs = {b: res_full[b]["goodput"] for b in baseline_names}
    agg_blers = {b: res_full[b]["bler"] for b in baseline_names}
    for b in baseline_names:
        ci_res = _bootstrap_ci(
            selected_mcs_list=res_full[b]["selected_mcs"],
            targets=test_dataset.targets.numpy(),
            mcs_rates=mcs_rates,
            bler_estimator=bler_estimator,
            target_bler=target_bler,
            n_boot=1000,
        )
        agg_goodput_ci[b] = ci_res["goodput_ci"]
        agg_bler_ci[b] = ci_res["bler_ci"]

    agg_capacity = compute_ergodic_capacity(test_dataset.targets.numpy())
    _plot_goodput_bler_frontier(
        baseline_names=baseline_names,
        goodputs=agg_goodputs,
        blers=agg_blers,
        goodput_cis=agg_goodput_ci,
        bler_cis=agg_bler_ci,
        target_bler=target_bler,
        title_suffix=" — All Horizons ($0.11 \\leq \\eta \\leq 2.01$)",
        out_path=os.path.join(fig_dir, "fig4b_goodput_bler_frontier_all.png"),
        shannon_capacity=agg_capacity,
    )

    # ------------------------------------------------------------------
    # Fig C: Goodput–BLER frontier — SHORT HORIZON (eta <= 0.45)
    # ------------------------------------------------------------------
    short_mask = etas_all <= 0.45
    if np.sum(short_mask) > 0:
        short_ds = SNRSequenceDataset(
            histories=test_dataset.histories[short_mask].numpy(),
            targets=test_dataset.targets[short_mask].numpy(),
            deltas=test_dataset.deltas[short_mask].numpy(),
            Tcs=test_dataset.Tcs[short_mask].numpy(),
            f_Ds=test_dataset.f_Ds[short_mask].numpy(),
            etas=test_dataset.etas[short_mask].numpy(),
        )
        res_short = evaluate_all_baselines(
            gamma_gru_model=gamma_gru_model,
            point_gru_model=point_gru_model,
            calibrator=calibrator,
            risk_policy=risk_policy,
            test_dataset=short_ds,
            mcs_rates=mcs_rates,
            gamma_thresholds=gamma_thresholds,
            bler_estimator=bler_estimator,
            target_bler=target_bler,
            device=device,
        )
        sh_goodputs = {b: res_short[b]["goodput"] for b in baseline_names}
        sh_blers = {b: res_short[b]["bler"] for b in baseline_names}
        sh_goodput_ci, sh_bler_ci = {}, {}
        for b in baseline_names:
            ci_res = _bootstrap_ci(
                selected_mcs_list=res_short[b]["selected_mcs"],
                targets=short_ds.targets.numpy(),
                mcs_rates=mcs_rates,
                bler_estimator=bler_estimator,
                target_bler=target_bler,
                n_boot=1000,
            )
            sh_goodput_ci[b] = ci_res["goodput_ci"]
            sh_bler_ci[b] = ci_res["bler_ci"]

        short_capacity = compute_ergodic_capacity(short_ds.targets.numpy())
        _plot_goodput_bler_frontier(
            baseline_names=baseline_names,
            goodputs=sh_goodputs,
            blers=sh_blers,
            goodput_cis=sh_goodput_ci,
            bler_cis=sh_bler_ci,
            target_bler=target_bler,
            title_suffix=" — Short Horizon ($\\eta \\leq 0.45$)",
            out_path=os.path.join(fig_dir, "fig4c_goodput_bler_frontier_short.png"),
            shannon_capacity=short_capacity,
        )

    return df_summary
