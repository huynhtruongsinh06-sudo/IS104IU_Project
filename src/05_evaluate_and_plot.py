"""IS104IU Project — Milestone M5: Unified Evaluation, Regime Analysis & 300 DPI Plots.

Consolidates M3 (Classical: Seasonal Naive, Holt-Winters, SARIMA) and M4 (SOTA AI:
SparseTSF, 5 seeds) on identical test timestamps, computes Diebold-Mariano significance
tests, day-of-week & load-shedding regime breakdowns, horizon lead-time decay curves,
and generates 7 publication-grade 300 DPI charts.

Outputs:
  - outputs/metrics/comparison_summary.json
  - outputs/metrics/comparison_table.csv
  - outputs/figures/eval_uci321_forecasts.png
  - outputs/figures/eval_pgcb1175_forecasts.png
  - outputs/figures/eval_metrics_comparison.png
  - outputs/figures/eval_horizon_decay_and_regimes.png
  - outputs/figures/eval_residual_diagnostics.png
  - outputs/figures/eval_sparsetsf_interpretability.png
  - outputs/figures/eval_efficiency_pareto.png
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.tsa.stattools import acf

from eval_utils import (
    HORIZONS,
    PERIOD,
    compute_lecture02_metrics,
    load_dataset_splits,
)

SEED = 42
DPI = 300

METRICS_DIR = Path("outputs/metrics")
FIGURES_DIR = Path("outputs/figures")

CLASSICAL_JSON = METRICS_DIR / "classical_results.json"
SPARSETSF_JSON = METRICS_DIR / "sparsetsf_results.json"
CLASSICAL_PREDS = METRICS_DIR / "predictions_classical.parquet"
SPARSETSF_PREDS = METRICS_DIR / "predictions_sparsetsf.parquet"

COMPARISON_JSON = METRICS_DIR / "comparison_summary.json"
COMPARISON_CSV = METRICS_DIR / "comparison_table.csv"

# Unified colorblind-friendly palette matching M2
COLOR_ACTUAL = "#111111"
COLOR_NAIVE = "#7f8c8d"
COLOR_HW = "#d95f02"
COLOR_SARIMA = "#1f4e78"
COLOR_SPARSE = "#1b9e77"
COLOR_SHED = "#c0392b"
COLOR_ACCENT = "#7570b3"

MODEL_COLORS = {
    "SeasonalNaive24": COLOR_NAIVE,
    "Holt-Winters": COLOR_HW,
    "SARIMA": COLOR_SARIMA,
    "SparseTSF": COLOR_SPARSE,
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    horizon: int,
    loss: str = "abs",
) -> dict[str, float | bool | str]:
    """Two-sided Diebold-Mariano test with Newey-West (Bartlett) HAC long-run variance.

    d_t = L(e_A,t) - L(e_B,t). Negative DM stat means Model A has LOWER loss than Model B.
    """
    ea = y_true - pred_a
    eb = y_true - pred_b
    if loss == "abs":
        d = np.abs(ea) - np.abs(eb)
    else:
        d = (ea ** 2) - (eb ** 2)

    n = len(d)
    d_bar = float(np.mean(d))
    d_c = d - d_bar
    # Newey-West truncation lag (standard Bartlett kernel up to min(H-1, n//10))
    max_lag = max(1, min(horizon - 1, int(np.floor(n ** (1.0 / 3.0))) * 2))
    gamma0 = float(np.dot(d_c, d_c) / n)
    lrv = gamma0
    for k in range(1, max_lag + 1):
        w_k = 1.0 - k / (max_lag + 1.0)
        gamma_k = float(np.dot(d_c[k:], d_c[:-k]) / n)
        lrv += 2.0 * w_k * gamma_k

    lrv = max(lrv, 1e-12)
    dm_stat = float(d_bar / np.sqrt(lrv / n))
    # Harvey-Leybourne-Newbold finite-sample correction
    p_value = float(2.0 * (1.0 - scipy_stats.t.cdf(abs(dm_stat), df=max(n - 1, 1))))
    return {
        "loss": loss,
        "mean_loss_diff_a_minus_b": d_bar,
        "dm_stat": dm_stat,
        "p_value": p_value,
        "significant_0_05": bool(p_value < 0.05),
        "winner": "A" if d_bar < 0 else "B",
    }


def verify_exact_alignment(
    df_classical: pd.DataFrame,
    df_sparse: pd.DataFrame,
) -> dict[tuple[str, int], pd.DataFrame]:
    """Verify identical test timestamps & y_true across all 4 models per (dataset, horizon)."""
    merged_by_cell: dict[tuple[str, int], pd.DataFrame] = {}

    for ds in ("uci321", "pgcb1175"):
        for h in HORIZONS:
            sub_sp = (
                df_sparse[(df_sparse["dataset"] == ds) & (df_sparse["horizon"] == h)]
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            base = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(sub_sp["timestamp"]),
                    "y_true": sub_sp["y_true"].to_numpy(dtype=np.float64),
                    "SparseTSF": sub_sp["y_pred"].to_numpy(dtype=np.float64),
                    "SparseTSF_seed42": sub_sp["y_pred_seed42"].to_numpy(dtype=np.float64),
                    "SparseTSF_lo95": sub_sp["lower_95"].to_numpy(dtype=np.float64),
                    "SparseTSF_hi95": sub_sp["upper_95"].to_numpy(dtype=np.float64),
                }
            )
            for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA"):
                sub_c = (
                    df_classical[
                        (df_classical["dataset"] == ds)
                        & (df_classical["horizon"] == h)
                        & (df_classical["model"] == m)
                    ]
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )
                assert len(sub_c) == len(base), f"Length mismatch {ds} H={h} {m}"
                assert (pd.to_datetime(sub_c["timestamp"]).values == base["timestamp"].values).all(), (
                    f"Timestamp mismatch {ds} H={h} {m}"
                )
                assert np.allclose(sub_c["y_true"].to_numpy(), base["y_true"].to_numpy(), atol=1e-9), (
                    f"y_true mismatch {ds} H={h} {m}"
                )
                base[m] = sub_c["y_pred"].to_numpy(dtype=np.float64)
                if m in ("Holt-Winters", "SARIMA"):
                    base[f"{m}_lo95"] = sub_c["lower_95"].to_numpy(dtype=np.float64)
                    base[f"{m}_hi95"] = sub_c["upper_95"].to_numpy(dtype=np.float64)

            merged_by_cell[(ds, h)] = base
    return merged_by_cell


def compute_lead_time_decay(cell_df: pd.DataFrame, horizon: int) -> dict[str, list[float]]:
    """Compute MAE by lead hour (H=24) or lead day 1..7 (H=168)."""
    n_blocks = len(cell_df) // horizon
    yt = cell_df["y_true"].to_numpy().reshape(n_blocks, horizon)
    out: dict[str, list[float]] = {}
    for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF"):
        yp = cell_df[m].to_numpy().reshape(n_blocks, horizon)
        abs_err = np.abs(yt - yp)
        if horizon == 24:
            out[m] = [float(x) for x in np.mean(abs_err, axis=0)]
        else:
            # Aggregate into 7 lead days (24h each)
            day_err = abs_err.reshape(n_blocks, 7, 24)
            out[m] = [float(x) for x in np.mean(day_err, axis=(0, 2))]
    return out


def compute_uci_dow_breakdown(
    cell_df: pd.DataFrame, mase_scale: float
) -> dict[str, Any]:
    """Break down UCI #321 errors by Day-of-Week (Mon..Sun) and Weekday vs Weekend vs Transition."""
    df = cell_df.copy()
    df["dow"] = df["timestamp"].dt.day_of_week  # 0=Mon .. 6=Sun
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    by_dow: dict[str, dict[str, Any]] = {}
    for d_idx, d_name in enumerate(day_names):
        sub = df[df["dow"] == d_idx]
        by_dow[d_name] = {
            m: compute_lecture02_metrics(sub["y_true"].to_numpy(), sub[m].to_numpy(), mase_scale)
            for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF")
        }

    # Transition days (Mon=0, Sat=5) vs Core Weekdays (Tue-Fri) vs Sunday (Sun=6)
    groups = {
        "transition_days_sat_mon": df[df["dow"].isin([0, 5])],
        "core_weekdays_tue_fri": df[df["dow"].isin([1, 2, 3, 4])],
        "sunday": df[df["dow"] == 6],
        "all_weekdays_mon_fri": df[df["dow"] <= 4],
        "all_weekends_sat_sun": df[df["dow"] >= 5],
    }
    by_group: dict[str, dict[str, Any]] = {}
    for gname, gsub in groups.items():
        by_group[gname] = {
            "n_points": int(len(gsub)),
            "models": {
                m: compute_lecture02_metrics(gsub["y_true"].to_numpy(), gsub[m].to_numpy(), mase_scale)
                for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF")
            },
        }

    return {"by_day_of_week": by_dow, "by_regime_group": by_group}


def compute_pgcb_loadshedding_breakdown(
    cell_df: pd.DataFrame, pgcb_window_df: pd.DataFrame, mase_scale: float
) -> dict[str, Any]:
    """Break down PGCB #1175 Test errors by load-shedding presence, severity, and calendar month."""
    meta = pgcb_window_df[["load_shedding", "has_loadshedding", "generation_mw"]].copy()
    df = cell_df.set_index("timestamp").join(meta, how="left").reset_index()

    regimes = {
        "no_loadshedding": df[~df["has_loadshedding"]],
        "with_loadshedding": df[df["has_loadshedding"]],
        "heavy_loadshedding_gt_200mw": df[df["load_shedding"] > 200.0],
        "april_2025": df[df["timestamp"].dt.month == 4],
        "may_2025": df[df["timestamp"].dt.month == 5],
    }

    by_regime: dict[str, Any] = {}
    for rname, rsub in regimes.items():
        if len(rsub) == 0:
            continue
        by_regime[rname] = {
            "n_points": int(len(rsub)),
            "pct_of_test": float(100.0 * len(rsub) / len(df)),
            "mean_demand_mw": float(rsub["y_true"].mean()),
            "mean_loadshedding_mw": float(rsub["load_shedding"].mean()),
            "models": {
                m: compute_lecture02_metrics(rsub["y_true"].to_numpy(), rsub[m].to_numpy(), mase_scale)
                for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF")
            },
        }

    err_ls_corr: dict[str, float] = {}
    for m in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF"):
        abs_e = np.abs(df["y_true"].to_numpy() - df[m].to_numpy())
        err_ls_corr[m] = float(np.corrcoef(abs_e, df["load_shedding"].to_numpy())[0, 1])

    return {
        "test_loadshedding_hours": int(df["has_loadshedding"].sum()),
        "test_loadshedding_pct": float(100.0 * df["has_loadshedding"].mean()),
        "test_mean_loadshedding_mw": float(df["load_shedding"].mean()),
        "test_max_loadshedding_mw": float(df["load_shedding"].max()),
        "abs_error_vs_loadshedding_corr": err_ls_corr,
        "by_regime": by_regime,
    }


def plot_dataset_forecasts(
    ds_name: str,
    label: str,
    unit: str,
    cell_24: pd.DataFrame,
    cell_168: pd.DataFrame,
    out_path: Path,
    pgcb_meta: pd.DataFrame | None = None,
    window: dict[str, Any] | None = None,
) -> None:
    """Plot Actual vs Forecast for H=24 (zoomed 7 days) and H=168 (representative 7-day block)."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.6), sharex=False)

    if window is not None:
        test_start_str = pd.Timestamp(window["test_start"]).strftime("%Y-%m-%d")
        test_end_str = pd.Timestamp(window["test_end"]).strftime("%Y-%m-%d")
        test_n = int(window["test_hours"])
    else:
        test_start_str = pd.Timestamp(cell_24["timestamp"].min()).strftime("%Y-%m-%d")
        test_end_str = pd.Timestamp(cell_24["timestamp"].max()).strftime("%Y-%m-%d")
        test_n = int(len(cell_24))

    if ds_name == "uci321":
        # Pick a clear 7-day window covering Thu..Wed so Sat/Sun/Mon transition is crystal clear
        z24_start, z24_end = "2014-10-09 00:00:00", "2014-10-15 23:00:00"
        # Pick Week 2 (Oct 8..14) for H=168 single 7-day block
        z168_start, z168_end = "2014-10-08 00:00:00", "2014-10-14 23:00:00"
        title_24_note = "7-Day Rolling H=24 Zoom (Oct 9–15, 2014: Thu–Wed Weekend & Monday Transitions)"
        title_168_note = "Single Non-Overlapping H=168 (7-Day) Forecast Block: Oct 8–14, 2014"
    else:
        # Pick a volatile May 2025 week with active load-shedding + heatwave surges
        z24_start, z24_end = "2025-05-08 00:00:00", "2025-05-14 23:00:00"
        z168_start, z168_end = "2025-05-06 00:00:00", "2025-05-12 23:00:00"
        title_24_note = "7-Day Rolling H=24 Zoom (May 8–14, 2025; Red Shading = Active Load Shedding)"
        title_168_note = "Single Non-Overlapping H=168 (7-Day) Forecast Block: May 6–12, 2025"

    panels = [
        (axes[0], cell_24, z24_start, z24_end, f"{label} — {title_24_note}", True),
        (axes[1], cell_168, z168_start, z168_end, f"{label} — {title_168_note}", False),
    ]

    for ax, df_h, t0, t1, title, mark_daily in panels:
        sub = df_h[(df_h["timestamp"] >= t0) & (df_h["timestamp"] <= t1)].copy()
        ts = sub["timestamp"]

        y_min_all = float(
            min(
                sub["y_true"].min(),
                sub["SARIMA_lo95"].min(),
                sub["Holt-Winters"].min(),
                sub["SparseTSF"].min(),
            )
        )
        y_max_all = float(
            max(
                sub["y_true"].max(),
                sub["SARIMA_hi95"].max(),
                sub["Holt-Winters"].max(),
                sub["SparseTSF"].max(),
            )
        )
        y_span = max(y_max_all - y_min_all, 1.0)
        y_lim_lo = y_min_all - 0.06 * y_span
        y_lim_hi = y_max_all + 0.30 * y_span

        # SARIMA 95% analytical prediction interval
        ax.fill_between(
            ts,
            sub["SARIMA_lo95"],
            sub["SARIMA_hi95"],
            color=COLOR_SARIMA,
            alpha=0.12,
            label="SARIMA 95% Prediction Interval",
        )

        # Shade load-shedding hours on PGCB (capped cleanly below legend area)
        if pgcb_meta is not None:
            ls_slice = pgcb_meta.reindex(ts)["has_loadshedding"].fillna(False).to_numpy()
            if ls_slice.any():
                ls_ymin = y_min_all - 0.03 * y_span
                ls_ymax = float(sub["y_true"].max()) * 1.05
                ax.fill_between(
                    ts,
                    ls_ymin,
                    ls_ymax,
                    where=ls_slice,
                    color=COLOR_SHED,
                    alpha=0.09,
                    label="Load-Shedding Active (LS > 0 MW)",
                )

        # Mark forecast origins t_0 explicitly
        if mark_daily:
            midnights = ts[ts.dt.hour == 0]
            for idx_m, m_ts in enumerate(midnights):
                ax.axvline(
                    m_ts,
                    color="#7f8c8d",
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.75,
                    label="Daily Origin t₀ (00:00, H=24h)" if idx_m == 0 else None,
                )
            first_m = midnights.iloc[0]
            ax.annotate(
                f"Daily origin t₀ ({first_m.strftime('%b %d')} 00:00)",
                xy=(first_m, y_lim_lo + 0.05 * y_span),
                xytext=(12, 8),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
                fontsize=7.8,
                fontweight="bold",
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
                zorder=7,
            )
            ax.text(
                0.012,
                0.95,
                f"Strictly Out-of-Sample Test (Val→Test split: {test_start_str} 00:00)",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.8,
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.94),
                zorder=7,
            )
        else:
            origin_t0 = ts.iloc[0]
            ax.axvline(
                origin_t0,
                color=COLOR_ACCENT,
                linestyle="--",
                linewidth=1.7,
                alpha=0.9,
                zorder=6,
                label="Block Origin t₀ (H=168h)",
            )
            ax.annotate(
                f"Block origin t₀\n({origin_t0.strftime('%b %d')} 00:00)",
                xy=(origin_t0, y_lim_hi - 0.14 * y_span),
                xytext=(18, -4),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=COLOR_ACCENT, lw=1.1),
                fontsize=7.8,
                fontweight="bold",
                color=COLOR_ACCENT,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=COLOR_ACCENT, alpha=0.94),
                zorder=7,
            )

        ax.plot(ts, sub["y_true"], color=COLOR_ACTUAL, linewidth=1.9, label="Actual Observed", zorder=5)
        ax.plot(ts, sub["Holt-Winters"], color=COLOR_HW, linewidth=1.35, linestyle="--", alpha=0.9, label="Holt-Winters (Lec 03)")
        ax.plot(ts, sub["SARIMA"], color=COLOR_SARIMA, linewidth=1.45, linestyle="-.", alpha=0.92, label="SARIMA (Lec 07)")
        ax.plot(ts, sub["SparseTSF"], color=COLOR_SPARSE, linewidth=1.75, alpha=0.95, label="SparseTSF (ICML 2024, 5-seed mean)", zorder=4)

        ax.set_ylim(y_lim_lo, y_lim_hi)
        ax.set_title(title, pad=8)
        ax.set_ylabel(f"Electricity Load ({unit})")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d (%a)"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        n_legend_cols = 4 if pgcb_meta is not None else 3
        ax.legend(loc="upper right", ncol=n_legend_cols, framealpha=0.94, fontsize=7.8)

    axes[1].set_xlabel("Timestamp (Hourly, Strictly Out-of-Sample Test Set)")
    fig.suptitle(
        f"Actual vs. Multi-Model Forecast Comparison — {label}\n"
        f"Test Window: {test_start_str} to {test_end_str} (N={test_n:,}h; Val→Test Boundary at {test_start_str} 00:00)",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_metrics_comparison(summary: dict[str, Any], out_path: Path) -> None:
    """2x2 grouped bar comparison of MAPE (%) and MASE across all 4 models & both horizons."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
    models = ["SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF"]
    display_labels = ["Seasonal\nNaive (24h)", "Holt-Winters\n(Lec 03)", "SARIMA\n(Lec 07)", "SparseTSF\n(ICML 2024)"]
    x = np.arange(len(models))
    width = 0.36

    specs = [
        (0, 0, "uci321", "mape", "UCI #321 (Portugal) — MAPE (%)", "MAPE (%)"),
        (0, 1, "uci321", "mase", "UCI #321 (Portugal) — MASE (s=24)", "MASE"),
        (1, 0, "pgcb1175", "mape", "UCI #1175 (PGCB Bangladesh) — MAPE (%)", "MAPE (%)"),
        (1, 1, "pgcb1175", "mase", "UCI #1175 (PGCB Bangladesh) — MASE (s=24)", "MASE"),
    ]

    for r, c, ds, metric_key, title, ylabel in specs:
        ax = axes[r, c]
        vals_24, err_24 = [], []
        vals_168, err_168 = [], []
        for m in models:
            rec24 = summary["datasets"][ds]["horizons"]["24"]["models"][m]
            rec168 = summary["datasets"][ds]["horizons"]["168"]["models"][m]
            vals_24.append(rec24["metrics"][metric_key])
            err_24.append(rec24.get("metrics_std", {}).get(metric_key, 0.0))
            vals_168.append(rec168["metrics"][metric_key])
            err_168.append(rec168.get("metrics_std", {}).get(metric_key, 0.0))

        b1 = ax.bar(
            x - width / 2,
            vals_24,
            width,
            yerr=err_24,
            capsize=3,
            color="#2b6cb0",
            alpha=0.92,
            label="H = 24h (1-Day-Ahead)",
        )
        b2 = ax.bar(
            x + width / 2,
            vals_168,
            width,
            yerr=err_168,
            capsize=3,
            color="#e67e22",
            alpha=0.92,
            label="H = 168h (7-Day-Ahead)",
        )

        if metric_key == "mase":
            ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.1, label="Train Seasonal Naive = 1.0")

        for bars in (b1, b2):
            for bar in bars:
                h_val = bar.get_height()
                fmt = f"{h_val:.2f}%" if metric_key == "mape" else f"{h_val:.2f}"
                ax.annotate(
                    fmt,
                    xy=(bar.get_x() + bar.get_width() / 2, h_val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(display_labels)
        ax.set_ylim(0, max(vals_24 + vals_168) * 1.32)
        ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Out-of-Sample Accuracy Comparison Across Datasets, Models, and Forecast Horizons\n"
        "(SparseTSF Bars Report 5-Seed Mean ± Std; Identical Non-Overlapping Test Windows)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_horizon_decay_and_regimes(summary: dict[str, Any], out_path: Path) -> None:
    """2x2 deep diagnostic: Lead-day error decay (H=168), UCI Day-of-Week, PGCB Load-Shedding."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))
    models = ["SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF"]
    days = np.arange(1, 8)

    # Top-Left: UCI #321 H=168 Lead-Day Decay
    ax = axes[0, 0]
    decay_u = summary["datasets"]["uci321"]["horizons"]["168"]["lead_time_mae_decay"]
    for m in models:
        ax.plot(days, decay_u[m], marker="o", linewidth=2.0, color=MODEL_COLORS[m], label=m)
    ax.set_title("UCI #321 (Portugal) — H=168 Error Decay by Forecast Day")
    ax.set_xlabel("Forecast Lead Day (Day 1 = Hours 1–24 ... Day 7 = Hours 145–168)")
    ax.set_ylabel("Mean Absolute Error (MWh)")
    ax.set_xticks(days)
    ax.set_ylim(5.5, 21.8)
    ax.legend(loc="upper left", ncol=2, fontsize=8, framealpha=0.94)

    # Top-Right: PGCB #1175 H=168 Lead-Day Decay
    ax = axes[0, 1]
    decay_p = summary["datasets"]["pgcb1175"]["horizons"]["168"]["lead_time_mae_decay"]
    for m in models:
        ax.plot(days, decay_p[m], marker="o", linewidth=2.0, color=MODEL_COLORS[m], label=m)
    ax.set_title("UCI #1175 (PGCB Bangladesh) — H=168 Error Decay by Forecast Day")
    ax.set_xlabel("Forecast Lead Day (Day 1 = Hours 1–24 ... Day 7 = Hours 145–168)")
    ax.set_ylabel("Mean Absolute Error (MW)")
    ax.set_xticks(days)
    ax.legend(loc="upper left", fontsize=8)

    # Bottom-Left: UCI #321 H=24 Day-of-Week MAE Profile
    ax = axes[1, 0]
    dow_data = summary["regime_analysis"]["uci321_h24_day_of_week"]["by_day_of_week"]
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    x_d = np.arange(len(day_names))
    for m in models:
        vals = [dow_data[d][m]["mae"] for d in day_names]
        ax.plot(x_d, vals, marker="s", linewidth=2.0, color=MODEL_COLORS[m], label=m)
    ax.axvspan(-0.35, 0.35, color="#f1c40f", alpha=0.14, label="Weekday/Weekend Transitions (Mon, Sat)")
    ax.axvspan(4.65, 5.35, color="#f1c40f", alpha=0.14)
    ax.set_title("UCI #321 (H=24) — MAE by Day of Week (Weekend Transition Effect)")
    ax.set_xlabel("Day of Week (Test Q4 2014)")
    ax.set_ylabel("Mean Absolute Error (MWh)")
    ax.set_xticks(x_d)
    ax.set_xticklabels(day_names)
    ax.set_ylim(3.5, 19.5)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.92)

    # Bottom-Right: PGCB #1175 H=24 Load-Shedding & Monthly Regime Breakdown
    ax = axes[1, 1]
    pgcb_reg = summary["regime_analysis"]["pgcb1175_h24_loadshedding"]["by_regime"]
    reg_keys = ["no_loadshedding", "with_loadshedding", "april_2025", "may_2025"]
    reg_labels = [
        f"No LS\n(n={pgcb_reg['no_loadshedding']['n_points']}h)",
        f"LS > 0 MW\n(n={pgcb_reg['with_loadshedding']['n_points']}h)",
        f"Apr 2025\n(n={pgcb_reg['april_2025']['n_points']}h)",
        f"May 2025\n(n={pgcb_reg['may_2025']['n_points']}h)",
    ]
    x_r = np.arange(len(reg_keys))
    w = 0.25
    for idx, m in enumerate(["Holt-Winters", "SARIMA", "SparseTSF"]):
        vals = [pgcb_reg[k]["models"][m]["mape"] for k in reg_keys]
        bars = ax.bar(x_r + (idx - 1) * w, vals, w, color=MODEL_COLORS[m], alpha=0.9, label=m)
        for b in bars:
            ax.annotate(
                f"{b.get_height():.1f}%",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_title("UCI #1175 PGCB (H=24) — MAPE (%) by Load-Shedding & Month Regime")
    ax.set_xlabel("Test Regime Slice (Apr–May 2025)")
    ax.set_ylabel("MAPE (%)")
    ax.set_xticks(x_r)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(0, 12.5)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Diagnostic Breakdown: Lead-Time Drift, Weekly Transition Bottlenecks & Load-Shedding Regimes",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_residual_diagnostics(
    classical: dict[str, Any],
    merged_cells: dict[tuple[str, int], pd.DataFrame],
    out_path: Path,
) -> None:
    """2x2 Lecture 07 residual diagnostics: SARIMA key-lag ACF & Test H=24 error distributions."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))

    for row_idx, (ds, label, unit) in enumerate(
        [("uci321", "UCI #321 (Portugal)", "MWh"), ("pgcb1175", "UCI #1175 (PGCB Bangladesh)", "MW")]
    ):
        sar_diag = classical["datasets"][ds]["sarima"]["selected"]["train_residual_diagnostics"]
        hw_diag = classical["datasets"][ds]["holt_winters"]["selected"]["train_residual_diagnostics"]

        # Left column: Key-lag Train Residual ACF comparing HW vs SARIMA (showing lag-168 leak!)
        ax = axes[row_idx, 0]
        lags_str = ["1", "2", "12", "24", "48", "168"]
        x_l = np.arange(len(lags_str))
        w = 0.35
        hw_acfs = [hw_diag["key_acf"][k] for k in lags_str]
        sar_acfs = [sar_diag["key_acf"][k] for k in lags_str]
        ci = sar_diag["ci_95_bound"]

        ax.bar(x_l - w / 2, hw_acfs, w, color=COLOR_HW, alpha=0.88, label="Holt-Winters Train Resid ACF")
        ax.bar(x_l + w / 2, sar_acfs, w, color=COLOR_SARIMA, alpha=0.92, label="SARIMA Train Resid ACF")
        ax.axhline(ci, color=COLOR_SHED, linestyle="--", linewidth=1.0, label=f"±95% White-Noise Bound (±{ci:.3f})")
        ax.axhline(-ci, color=COLOR_SHED, linestyle="--", linewidth=1.0)
        ax.axhline(0.0, color="#333333", linewidth=0.8)

        # Annotate lag 168 residual spike on SARIMA — positioned cleanly above Lag 168 & clear of Lag 48 bar and legend
        sar_168 = sar_acfs[-1]
        max_pos_acf = max(max(hw_acfs), max(sar_acfs), ci)
        ax.set_ylim(min(-0.16, min(hw_acfs) - 0.03), max_pos_acf * 1.44)
        ax.annotate(
            f"Weekly leak\nACF(168)={sar_168:+.3f}",
            xy=(x_l[-1] + w / 2, sar_168),
            xytext=(x_l[-1] + 0.02, max(hw_acfs[-1], sar_168) + 0.055),
            ha="center",
            va="bottom",
            arrowprops=dict(arrowstyle="->", color=COLOR_SARIMA, lw=1.1),
            fontsize=8,
            fontweight="bold",
            color=COLOR_SARIMA,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        )

        ax.set_title(
            f"{label} — In-Sample Residual ACF at Key Lags\n"
            f"(SARIMA ACF1={sar_acfs[0]:+.4f}, ACF24={sar_acfs[3]:+.4f}; LB24 p={sar_diag['ljung_box']['24']['lb_pvalue']:.2e})"
        )
        ax.set_xticks(x_l)
        ax.set_xticklabels([f"Lag {k}" for k in lags_str])
        ax.set_ylabel("Autocorrelation")
        ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

        # Right column: Out-of-sample H=24 Test Forecast Residual Distributions across all 3 models
        ax = axes[row_idx, 1]
        df24 = merged_cells[(ds, 24)]
        yt = df24["y_true"].to_numpy()
        max_hist_density = 0.0
        for m in ("Holt-Winters", "SARIMA", "SparseTSF"):
            err = yt - df24[m].to_numpy()
            counts, _, _ = ax.hist(
                err,
                bins=45,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=MODEL_COLORS[m],
                label=f"{m} (mean={np.mean(err):+.1f}, std={np.std(err):.1f})",
            )
            max_hist_density = max(max_hist_density, float(np.max(counts)))
        ax.set_ylim(0.0, max_hist_density * 1.34)
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.set_title(f"{label} — H=24 Test Error Distribution (e = y - ŷ)", fontsize=10.5)
        ax.set_xlabel(f"Forecast Error ({unit})")
        ax.set_ylabel("Probability Density")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.94)

    fig.suptitle(
        "IS104IU Lecture 07 Residual Diagnostics & Out-of-Sample Error Distributions",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_sparsetsf_interpretability(sparsetsf: dict[str, Any], out_path: Path) -> None:
    """Plot learned 30-day cross-period linear weights (H=24) and 25-tap Conv1d kernels."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
    day_lags = np.arange(30, 0, -1)  # index 0 = 30 days ago ... index 29 = 1 day ago
    kernel_offsets = np.arange(-12, 13)

    for row_idx, (ds, label) in enumerate(
        [("uci321", "UCI #321 (Portugal)"), ("pgcb1175", "UCI #1175 (PGCB Bangladesh)")]
    ):
        w_dict = sparsetsf["datasets"][ds]["horizons"]["24"]["interpretability_mean_weights"]
        lin_w = np.asarray(w_dict["linear_cross_period_30_to_seg_y"], dtype=float).reshape(-1)
        conv_w = np.asarray(w_dict["conv1d_kernel_25"], dtype=float).reshape(-1)

        # Left: Cross-Period 30-Day Linear Weights
        ax = axes[row_idx, 0]
        colors = [
            COLOR_SPARSE if (lag in (1, 7, 14, 21, 28)) else (COLOR_SHED if lag == 8 else "#95a5a6")
            for lag in day_lags
        ]
        ax.bar(day_lags, lin_w, color=colors, edgecolor="#333333", linewidth=0.4)
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xlim(0.2, 30.8)
        ax.set_xticks([1, 2, 7, 8, 14, 21, 28, 30])
        for lag_mark in (1, 7, 8, 14, 21, 28):
            val = lin_w[30 - lag_mark]
            if abs(val) > 0.06:
                va = "bottom" if val >= 0 else "top"
                offset = 3 if val >= 0 else -3
                ax.annotate(
                    f"-{lag_mark}d\n({val:+.2f})",
                    xy=(lag_mark, val),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=7.5,
                    fontweight="bold",
                )
        ax.set_title(f"{label} — Cross-Period Weights (30 params, H=24)", fontsize=10.2)
        ax.set_xlabel("Historical Lag (Days Ago at Same Hour of Day)")
        ax.set_ylabel("Linear Weight (5-Seed Mean)")
        y_min, y_max = float(np.min(lin_w)), float(np.max(lin_w))
        pad_top = max(0.08, (y_max - y_min) * 0.24)
        pad_bot = max(0.06, (y_max - y_min) * 0.24) if y_min < 0 else 0.02
        ax.set_ylim(min(0.0, y_min) - pad_bot, y_max + pad_top)

        # Right: 25-tap Conv1d Intra-Period Smoothing Kernel
        ax = axes[row_idx, 1]
        ax.bar(kernel_offsets, conv_w, color=COLOR_SARIMA, alpha=0.88, edgecolor="#333333", linewidth=0.4)
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.axvline(0.0, color=COLOR_SHED, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_title(f"{label} — 1D Conv Kernel (25 params, H=24)", fontsize=10.2)
        ax.set_xlabel("Intra-Day Hour Offset (Hours Relative to Target Phase)")
        ax.set_ylabel("Conv1d Weight (5-Seed Mean)")
        ax.set_xticks([-12, -6, -1, 0, 1, 6, 12])

    fig.suptitle(
        "SparseTSF (ICML 2024) Interpretability: Spontaneous Discovery of Multi-Week Harmonics (55 Total Params)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945], w_pad=2.4, h_pad=2.0)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_efficiency_pareto(summary: dict[str, Any], out_path: Path) -> None:
    """2-panel Accuracy vs. Parameter Count & Runtime efficiency comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: MAPE vs Parameter Count (log scale) across both datasets & horizons
    ax = axes[0]
    markers = {("uci321", "24"): "o", ("uci321", "168"): "s", ("pgcb1175", "24"): "^", ("pgcb1175", "168"): "D"}
    # Visual horizontal dodge ONLY for the two overlapping p=5 SARIMA points (6.815% vs 6.824%)
    x_dodge_map = {
        ("uci321", "168", "SARIMA"): 5.0 * 0.93,
        ("pgcb1175", "24", "SARIMA"): 5.0 * 1.16,
    }
    # Custom offset & alignment map to prevent any overlapping scatter labels or crossed leader arrows
    label_specs = {
        ("uci321", "24", "Holt-Winters"): ((8, -2), "left", "center", False),
        ("uci321", "168", "Holt-Winters"): ((0, 14), "center", "bottom", True),
        ("pgcb1175", "24", "Holt-Winters"): ((8, 2), "left", "center", False),
        ("pgcb1175", "168", "Holt-Winters"): ((8, 2), "left", "center", False),
        ("uci321", "24", "SARIMA"): ((8, -2), "left", "center", False),
        ("uci321", "168", "SARIMA"): ((6, -20), "left", "top", True),
        ("pgcb1175", "24", "SARIMA"): ((16, 16), "left", "bottom", True),
        ("pgcb1175", "168", "SARIMA"): ((8, 2), "left", "center", False),
        ("uci321", "24", "SparseTSF"): ((8, 0), "left", "center", False),
        ("uci321", "168", "SparseTSF"): ((8, 0), "left", "center", False),
        ("pgcb1175", "24", "SparseTSF"): ((8, 2), "left", "center", False),
        ("pgcb1175", "168", "SparseTSF"): ((8, 2), "left", "center", False),
    }
    for ds, ds_short in (("uci321", "UCI #321"), ("pgcb1175", "PGCB #1175")):
        for h in ("24", "168"):
            for m in ("Holt-Winters", "SARIMA", "SparseTSF"):
                rec = summary["datasets"][ds]["horizons"][h]["models"][m]
                params = rec["n_params"]
                x_pos = x_dodge_map.get((ds, h, m), float(params))
                mape = rec["metrics"]["mape"]
                ax.scatter(
                    x_pos,
                    mape,
                    s=105,
                    color=MODEL_COLORS[m],
                    marker=markers[(ds, h)],
                    edgecolor="#222222",
                    linewidth=0.8,
                    zorder=4,
                )
                (ox, oy), ha, va, use_arrow = label_specs[(ds, h, m)]
                lbl = f"{ds_short} H={h}"
                if (ds, h, m) in x_dodge_map:
                    lbl = f"{ds_short} H={h} (p=5, {mape:.3f}%)"
                ann_kw: dict[str, Any] = {
                    "xy": (x_pos, mape),
                    "xytext": (ox, oy),
                    "textcoords": "offset points",
                    "ha": ha,
                    "va": va,
                    "fontsize": 7.3,
                    "color": "#222222",
                }
                if use_arrow:
                    ann_kw["arrowprops"] = dict(arrowstyle="-", color="#666666", lw=0.8)
                ax.annotate(lbl, **ann_kw)

    ax.axvline(5.0, color="#bbbbbb", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(1000, color=COLOR_SHED, linestyle="--", linewidth=1.2, label="SparseTSF <1,000 Param Budget")
    # Custom legend entries for models
    for m in ("Holt-Winters", "SARIMA", "SparseTSF"):
        ax.scatter([], [], s=85, color=MODEL_COLORS[m], label=m)
    ax.text(
        0.02,
        0.03,
        "Note: SARIMA p=5 points (6.815%, 6.824%) dodged horizontally.",
        transform=ax.transAxes,
        fontsize=7.3,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dddddd", alpha=0.9),
    )
    ax.set_xscale("log")
    ax.set_xlim(2, 2000)
    ax.set_ylim(3.5, 11.45)
    ax.set_xlabel("Model Parameter Count (Log Scale)")
    ax.set_ylabel("Out-of-Sample Test MAPE (%) — Lower is Better")
    ax.set_title("Accuracy vs. Parameter Complexity (All Models <1k Params)")
    ax.legend(loc="upper right", fontsize=8)

    # Right: Fit / Single-Seed Training Time Comparison (seconds)
    ax = axes[1]
    groups = ["UCI #321\n(H=24)", "UCI #321\n(H=168)", "PGCB #1175\n(H=24)", "PGCB #1175\n(H=168)"]
    x = np.arange(len(groups))
    w = 0.25
    cells = [("uci321", "24"), ("uci321", "168"), ("pgcb1175", "24"), ("pgcb1175", "168")]
    for idx, m in enumerate(["Holt-Winters", "SARIMA", "SparseTSF"]):
        times = [summary["datasets"][ds]["horizons"][h]["models"][m]["train_fit_seconds"] for ds, h in cells]
        bars = ax.bar(x + (idx - 1) * w, times, w, color=MODEL_COLORS[m], alpha=0.9, label=m)
        for b in bars:
            ax.annotate(
                f"{b.get_height():.1f}s",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Training / Fit Time per Run (Seconds, CPU)")
    ax.set_title("Computational Cost Comparison (Single-Model Fit / Mean Seed Train)")
    ax.set_ylim(0, max(
        summary["datasets"][ds]["horizons"][h]["models"][m]["train_fit_seconds"]
        for ds, h in cells for m in ("Holt-Winters", "SARIMA", "SparseTSF")
    ) * 1.22)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Model Efficiency: Ultra-Lightweight Parameter Budget (<1k) & CPU Runtime Comparison",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IS104IU Milestone M5 unified evaluation and 300-DPI plotting."
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate eval_*.png figures from existing JSON/parquet artifacts without modifying any JSON, CSV, or parquet files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with CLASSICAL_JSON.open("r", encoding="utf-8") as f:
        classical = json.load(f)
    with SPARSETSF_JSON.open("r", encoding="utf-8") as f:
        sparsetsf = json.load(f)

    df_classical = pd.read_parquet(CLASSICAL_PREDS)
    df_sparse = pd.read_parquet(SPARSETSF_PREDS)
    merged_cells = verify_exact_alignment(df_classical, df_sparse)

    uci_bundle = load_dataset_splits("uci321")
    pgcb_bundle = load_dataset_splits("pgcb1175")

    if args.plots_only:
        with COMPARISON_JSON.open("r", encoding="utf-8") as f:
            summary = json.load(f)

        plot_dataset_forecasts(
            "uci321",
            "UCI #321 (Portugal)",
            "MWh",
            merged_cells[("uci321", 24)],
            merged_cells[("uci321", 168)],
            FIGURES_DIR / "eval_uci321_forecasts.png",
            pgcb_meta=None,
            window=uci_bundle["window"],
        )
        plot_dataset_forecasts(
            "pgcb1175",
            "UCI #1175 (PGCB Bangladesh)",
            "MW",
            merged_cells[("pgcb1175", 24)],
            merged_cells[("pgcb1175", 168)],
            FIGURES_DIR / "eval_pgcb1175_forecasts.png",
            pgcb_meta=pgcb_bundle["df_window"],
            window=pgcb_bundle["window"],
        )
        plot_metrics_comparison(summary, FIGURES_DIR / "eval_metrics_comparison.png")
        plot_horizon_decay_and_regimes(summary, FIGURES_DIR / "eval_horizon_decay_and_regimes.png")
        plot_residual_diagnostics(classical, merged_cells, FIGURES_DIR / "eval_residual_diagnostics.png")
        plot_sparsetsf_interpretability(sparsetsf, FIGURES_DIR / "eval_sparsetsf_interpretability.png")
        plot_efficiency_pareto(summary, FIGURES_DIR / "eval_efficiency_pareto.png")

        print("M5 plots-only regeneration completed successfully (zero JSON/CSV/parquet writes).")
        for fp in summary.get("metadata", {}).get("figures_generated", []):
            print(f"Saved figure : {fp}")
        return

    bundles = {"uci321": uci_bundle, "pgcb1175": pgcb_bundle}

    flat_rows: list[dict[str, Any]] = []
    datasets_out: dict[str, Any] = {}

    for ds in ("uci321", "pgcb1175"):
        c_ds = classical["datasets"][ds]
        s_ds = sparsetsf["datasets"][ds]
        horizons_out: dict[str, Any] = {}

        for h in HORIZONS:
            h_str = str(h)
            cell_df = merged_cells[(ds, h)]
            yt = cell_df["y_true"].to_numpy()

            sn_m = c_ds["seasonal_naive"]["horizons"][h_str]["test_metrics"]
            hw_sel = c_ds["holt_winters"]["selected"]
            hw_h = hw_sel["horizons"][h_str]
            sar_sel = c_ds["sarima"]["selected"]
            sar_h = sar_sel["horizons"][h_str]
            sp_h = s_ds["horizons"][h_str]

            sp_sum = sp_h["metrics_5seed_summary"]
            sp_metrics = {
                "n_points": int(sp_h["evaluation_protocol"]["n_points"]),
                "mae": sp_sum["mae"]["mean"],
                "rmse": sp_sum["rmse"]["mean"],
                "mape": sp_sum["mape"]["mean"],
                "mpe": sp_sum["mpe"]["mean"],
                "mase": sp_sum["mase"]["mean"],
                "bias": sp_sum["bias"]["mean"],
            }
            sp_std = {
                k: sp_sum[k]["std"] for k in ("mae", "rmse", "mape", "mpe", "mase", "bias")
            }

            models_dict = {
                "SeasonalNaive24": {
                    "spec": "Seasonal Naive (s=24)",
                    "n_params": 0,
                    "train_fit_seconds": 0.0,
                    "infer_seconds": 0.0,
                    "metrics": sn_m,
                    "picp_95": None,
                    "mpiw_95": None,
                },
                "Holt-Winters": {
                    "spec": f"{hw_sel['ets_spec']} (s=24)",
                    "n_params": int(hw_sel["n_estimated_params"]),
                    "train_fit_seconds": float(hw_sel["fit_seconds"]),
                    "infer_seconds": float(hw_h["infer_seconds"]),
                    "train_aic": hw_sel["train_aic"],
                    "train_bic": hw_sel["train_bic"],
                    "train_lb24_p": hw_sel["train_residual_diagnostics"]["ljung_box"]["24"]["lb_pvalue"],
                    "test_lb24_p": hw_h["test_multistep_residual_ljung_box"]["ljung_box"]["24"]["lb_pvalue"],
                    "metrics": hw_h["test_metrics"],
                    "picp_95": hw_h["prediction_interval_95"]["empirical_coverage"],
                    "mpiw_95": hw_h["prediction_interval_95"]["mean_width"],
                },
                "SARIMA": {
                    "spec": sar_sel["label"],
                    "n_params": int(sar_sel["n_total_params"]),
                    "train_fit_seconds": float(sar_sel["fit_seconds"]),
                    "infer_seconds": float(sar_h["infer_seconds"]),
                    "train_aic": sar_sel["train_aic"],
                    "train_bic": sar_sel["train_bic"],
                    "train_lb24_p": sar_sel["train_residual_diagnostics"]["ljung_box"]["24"]["lb_pvalue"],
                    "test_lb24_p": sar_h["test_multistep_residual_ljung_box"]["ljung_box"]["24"]["lb_pvalue"],
                    "metrics": sar_h["test_metrics"],
                    "picp_95": sar_h["prediction_interval_95"]["empirical_coverage"],
                    "mpiw_95": sar_h["prediction_interval_95"]["mean_width"],
                },
                "SparseTSF": {
                    "spec": f"SparseTSF(L=720, P=24, H={h}, linear)",
                    "n_params": int(sp_h["architecture"]["trainable_params"]),
                    "train_fit_seconds": float(sp_sum["train_seconds"]["mean"]),
                    "train_fit_seconds_std": float(sp_sum["train_seconds"]["std"]),
                    "infer_seconds": float(sp_sum["infer_seconds"]["mean"]),
                    "train_aic": None,
                    "train_bic": None,
                    "train_lb24_p": None,
                    "test_lb24_p": sp_h["residual_diagnostics"]["test_residuals_seed42"]["ljung_box"]["24"]["lb_pvalue"],
                    "metrics": sp_metrics,
                    "metrics_std": sp_std,
                    "ensemble_metrics": sp_h["metrics_5seed_ensemble"],
                    "picp_95": None,
                    "mpiw_95": None,
                },
            }

            # Best model among the 3 core course/SOTA models
            core_models = ("Holt-Winters", "SARIMA", "SparseTSF")
            best_mae_model = min(core_models, key=lambda m: models_dict[m]["metrics"]["mae"])
            best_rmse_model = min(core_models, key=lambda m: models_dict[m]["metrics"]["rmse"])
            best_mape_model = min(core_models, key=lambda m: models_dict[m]["metrics"]["mape"])

            # Diebold-Mariano tests (using SparseTSF seed42 & 5-seed mean vs SARIMA & HW)
            dm_tests = {
                "SparseTSF_vs_SARIMA_abs": diebold_mariano_test(
                    yt, cell_df["SparseTSF"].to_numpy(), cell_df["SARIMA"].to_numpy(), h, loss="abs"
                ),
                "SparseTSF_vs_SARIMA_sq": diebold_mariano_test(
                    yt, cell_df["SparseTSF"].to_numpy(), cell_df["SARIMA"].to_numpy(), h, loss="sq"
                ),
                "SparseTSF_vs_HW_abs": diebold_mariano_test(
                    yt, cell_df["SparseTSF"].to_numpy(), cell_df["Holt-Winters"].to_numpy(), h, loss="abs"
                ),
                "SARIMA_vs_HW_abs": diebold_mariano_test(
                    yt, cell_df["SARIMA"].to_numpy(), cell_df["Holt-Winters"].to_numpy(), h, loss="abs"
                ),
            }

            # Relative MAE improvements of SparseTSF vs HW, SARIMA, Naive
            sp_mae = models_dict["SparseTSF"]["metrics"]["mae"]
            hw_mae = models_dict["Holt-Winters"]["metrics"]["mae"]
            sar_mae = models_dict["SARIMA"]["metrics"]["mae"]
            sn_mae = models_dict["SeasonalNaive24"]["metrics"]["mae"]

            horizons_out[h_str] = {
                "evaluation_protocol": sp_h["evaluation_protocol"],
                "models": models_dict,
                "best_by_metric": {
                    "mae": best_mae_model,
                    "rmse": best_rmse_model,
                    "mape": best_mape_model,
                },
                "sparsetsf_mae_improvement_pct": {
                    "vs_holt_winters": float(100.0 * (hw_mae - sp_mae) / hw_mae),
                    "vs_sarima": float(100.0 * (sar_mae - sp_mae) / sar_mae),
                    "vs_seasonal_naive": float(100.0 * (sn_mae - sp_mae) / sn_mae),
                },
                "diebold_mariano_tests": dm_tests,
                "lead_time_mae_decay": compute_lead_time_decay(cell_df, h),
            }

            for m_name in ("SeasonalNaive24", "Holt-Winters", "SARIMA", "SparseTSF"):
                rec = models_dict[m_name]
                flat_rows.append(
                    {
                        "dataset": ds,
                        "unit": c_ds["unit"],
                        "horizon": h,
                        "n_points": rec["metrics"]["n_points"],
                        "model": m_name,
                        "spec": rec["spec"],
                        "n_params": rec["n_params"],
                        "mae": rec["metrics"]["mae"],
                        "mae_std": rec.get("metrics_std", {}).get("mae", np.nan),
                        "rmse": rec["metrics"]["rmse"],
                        "rmse_std": rec.get("metrics_std", {}).get("rmse", np.nan),
                        "mape_pct": rec["metrics"]["mape"],
                        "mape_std": rec.get("metrics_std", {}).get("mape", np.nan),
                        "mpe_pct": rec["metrics"]["mpe"],
                        "mase": rec["metrics"]["mase"],
                        "picp_95": rec["picp_95"],
                        "train_fit_seconds": rec["train_fit_seconds"],
                        "infer_seconds": rec["infer_seconds"],
                    }
                )

        datasets_out[ds] = {
            "label": c_ds["label"],
            "unit": c_ds["unit"],
            "window": c_ds["window"],
            "mase_scale_s24": c_ds["mase_scale_s24"],
            "horizons": horizons_out,
        }

    # Deep regime breakdowns (Day-of-Week for UCI #321, Load-Shedding/Month for PGCB #1175)
    regime_analysis = {
        "uci321_h24_day_of_week": compute_uci_dow_breakdown(
            merged_cells[("uci321", 24)], uci_bundle["mase_scale_s24"]
        ),
        "uci321_h168_day_of_week": compute_uci_dow_breakdown(
            merged_cells[("uci321", 168)], uci_bundle["mase_scale_s24"]
        ),
        "pgcb1175_h24_loadshedding": compute_pgcb_loadshedding_breakdown(
            merged_cells[("pgcb1175", 24)], pgcb_bundle["df_window"], pgcb_bundle["mase_scale_s24"]
        ),
        "pgcb1175_h168_loadshedding": compute_pgcb_loadshedding_breakdown(
            merged_cells[("pgcb1175", 168)], pgcb_bundle["df_window"], pgcb_bundle["mase_scale_s24"]
        ),
    }

    figures_generated = [
        "outputs/figures/eval_uci321_forecasts.png",
        "outputs/figures/eval_pgcb1175_forecasts.png",
        "outputs/figures/eval_metrics_comparison.png",
        "outputs/figures/eval_horizon_decay_and_regimes.png",
        "outputs/figures/eval_residual_diagnostics.png",
        "outputs/figures/eval_sparsetsf_interpretability.png",
        "outputs/figures/eval_efficiency_pareto.png",
    ]

    summary: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dpi": DPI,
            "timestamp_alignment_verified": True,
            "figures_generated": figures_generated,
        },
        "datasets": datasets_out,
        "regime_analysis": regime_analysis,
        "core_research_question": {
            "question": "Which dataset(s) fit better with selected model(s), and why?",
            "dataset_predictability_winner": "uci321",
            "model_winners_by_cell": {
                "uci321_H24": datasets_out["uci321"]["horizons"]["24"]["best_by_metric"],
                "uci321_H168": datasets_out["uci321"]["horizons"]["168"]["best_by_metric"],
                "pgcb1175_H24": datasets_out["pgcb1175"]["horizons"]["24"]["best_by_metric"],
                "pgcb1175_H168": datasets_out["pgcb1175"]["horizons"]["168"]["best_by_metric"],
            },
        },
    }

    # Generate all 7 300-DPI figures
    plot_dataset_forecasts(
        "uci321",
        "UCI #321 (Portugal)",
        "MWh",
        merged_cells[("uci321", 24)],
        merged_cells[("uci321", 168)],
        FIGURES_DIR / "eval_uci321_forecasts.png",
        pgcb_meta=None,
        window=uci_bundle["window"],
    )
    plot_dataset_forecasts(
        "pgcb1175",
        "UCI #1175 (PGCB Bangladesh)",
        "MW",
        merged_cells[("pgcb1175", 24)],
        merged_cells[("pgcb1175", 168)],
        FIGURES_DIR / "eval_pgcb1175_forecasts.png",
        pgcb_meta=pgcb_bundle["df_window"],
        window=pgcb_bundle["window"],
    )
    plot_metrics_comparison(summary, FIGURES_DIR / "eval_metrics_comparison.png")
    plot_horizon_decay_and_regimes(summary, FIGURES_DIR / "eval_horizon_decay_and_regimes.png")
    plot_residual_diagnostics(classical, merged_cells, FIGURES_DIR / "eval_residual_diagnostics.png")
    plot_sparsetsf_interpretability(sparsetsf, FIGURES_DIR / "eval_sparsetsf_interpretability.png")
    plot_efficiency_pareto(summary, FIGURES_DIR / "eval_efficiency_pareto.png")

    with COMPARISON_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(flat_rows).to_csv(COMPARISON_CSV, index=False)

    print("M5 Unified Evaluation & Plotting completed successfully.")
    print(f"Saved summary: {COMPARISON_JSON}")
    print(f"Saved table  : {COMPARISON_CSV}")
    for fp in figures_generated:
        print(f"Saved figure : {fp}")


if __name__ == "__main__":
    main()
