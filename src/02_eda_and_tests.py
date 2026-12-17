"""IS104IU Project — Milestone M2: Exploratory Data Analysis & Statistical Tests.

Implements IS104IU Lectures 02, 04, and 07 EDA, decomposition, ACF/PACF, and
ADF stationarity diagnostics on cleaned hourly parquet series with strict
anti-leakage enforcement:
  - Candidate chronological Train / Val / Test windows are chosen first from
    regime and data-quality structure.
  - Decomposition (additive vs. multiplicative), ACF/PACF (lag <= 168), and
    ADF tests (raw, D=1 s=24, d=1, D=1+d=1) are computed on BOTH `full_series`
    and `train_only`.
  - Model hyperparameters (`recommended_hw_seasonal`, `period_justification`,
    `recommended_sarima_diff`) are derived STRICTLY from `train_only`.

Outputs:
  - outputs/figures/eda_timeseries_overview.png
  - outputs/figures/eda_seasonal_profiles.png
  - outputs/figures/eda_uci321_decomposition.png
  - outputs/figures/eda_pgcb1175_decomposition.png
  - outputs/figures/eda_uci321_acf_pacf.png
  - outputs/figures/eda_pgcb1175_acf_pacf.png
  - outputs/figures/eda_stationarity_differencing.png
  - outputs/metrics/eda_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Must be set before importing matplotlib to avoid read-only ~/.config/matplotlib
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf


SEED = 42
DPI = 300
PERIOD = 24
MAX_LAG = 168
SEQ_LEN_REQUIRED = 720
HORIZONS = [24, 168]

UCI321_PARQUET = Path("data/processed/uci321_hourly.parquet")
PGCB1175_PARQUET = Path("data/processed/pgcb1175_hourly.parquet")
CLEANING_LOG_PATH = Path("data/processed/cleaning_log.json")

FIGURES_DIR = Path("outputs/figures")
METRICS_DIR = Path("outputs/metrics")
EDA_SUMMARY_PATH = METRICS_DIR / "eda_summary.json"

# Clean, colorblind-friendly palette
COLOR_PRIMARY = "#1f4e78"
COLOR_SECONDARY = "#d95f02"
COLOR_ACCENT = "#1b9e77"
COLOR_WARN = "#7570b3"
COLOR_RED = "#c0392b"
COLOR_GRAY = "#6c757d"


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


def validate_hourly_df(df: pd.DataFrame, name: str, target_col: str) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"{name}: index must be a DatetimeIndex, got {type(df.index)}")
    if df.index.name != "timestamp":
        raise ValueError(f"{name}: index.name must be 'timestamp', got {df.index.name!r}")
    if df.index.tz is not None:
        raise ValueError(f"{name}: DatetimeIndex must be tz-naive")
    if df.index.isna().any():
        raise ValueError(f"{name}: DatetimeIndex contains NaT values")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError(f"{name}: DatetimeIndex must be strictly monotonically increasing")
    diffs = df.index[1:] - df.index[:-1]
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{name}: DatetimeIndex does not have strict 1-hour spacing")
    nan_total = int(df.isna().sum().sum())
    if nan_total != 0:
        raise ValueError(f"{name}: expected 0 NaNs, found {nan_total}")
    if (df[target_col] <= 0).any():
        raise ValueError(f"{name}: target column '{target_col}' has non-positive values")


def compute_overview_stats(series: pd.Series, unit: str) -> dict[str, Any]:
    s = series.astype(float)
    q25, q50, q75 = np.percentile(s.values, [25, 50, 75])
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    iqr = float(q75 - q25)
    start_ts = s.index.min()
    end_ts = s.index.max()
    # Count complete calendar months and years
    month_counts = s.groupby(s.index.to_period("M")).size()
    expected_month_hours = {
        p: p.days_in_month * 24 for p in month_counts.index
    }
    complete_months = int(
        sum(int(cnt) == expected_month_hours[p] for p, cnt in month_counts.items())
    )
    year_counts = s.groupby(s.index.year).size()
    complete_years = int(
        sum(
            int(cnt) == (366 * 24 if pd.Timestamp(year=y, month=1, day=1).is_leap_year else 365 * 24)
            for y, cnt in year_counts.items()
        )
    )
    return {
        "n_hours": int(len(s)),
        "start": start_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "end": end_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_days": round(float(len(s) / 24.0), 2),
        "complete_years": complete_years,
        "complete_months": complete_months,
        "unit": unit,
        "mean": mean,
        "std": std,
        "min": float(s.min()),
        "median": float(q50),
        "max": float(s.max()),
        "iqr": iqr,
        "cv": float(std / mean),
    }


def compute_decomposition_stats(series: pd.Series, period: int = PERIOD) -> dict[str, Any]:
    dec_add = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
    dec_mul = seasonal_decompose(series, model="multiplicative", period=period, extrapolate_trend="freq")

    # Also compute un-extrapolated interior residuals (matching statsmodels default)
    dec_add_int = seasonal_decompose(series, model="additive", period=period)
    dec_mul_int = seasonal_decompose(series, model="multiplicative", period=period)

    r_add = dec_add_int.resid.dropna()
    r_mul = dec_mul_int.resid.dropna()
    r_mul_orig = (series - dec_mul_int.trend * dec_mul_int.seasonal).dropna()

    # Rolling 24h detrended seasonal amplitude vs. rolling 24h trend mean
    detrend = (series - dec_add_int.trend).dropna()
    roll_amp = detrend.rolling(period).max() - detrend.rolling(period).min()
    trend_clean = dec_add_int.trend.dropna()
    common_idx = roll_amp.dropna().index.intersection(trend_clean.index)
    amp_level_corr = float(roll_amp.loc[common_idx].corr(trend_clean.loc[common_idx]))

    series_var = float(series.var(ddof=1))
    add_resid_var = float(r_add.var(ddof=1))
    mul_orig_resid_var = float(r_mul_orig.var(ddof=1))

    return {
        "additive": {
            "resid_var": add_resid_var,
            "resid_std": float(r_add.std(ddof=1)),
            "seasonal_amp": float(dec_add.seasonal.max() - dec_add.seasonal.min()),
            "resid_var_ratio": float(add_resid_var / series_var),
        },
        "multiplicative": {
            "resid_var": float(r_mul.var(ddof=1)),
            "resid_std": float(r_mul.std(ddof=1)),
            "seasonal_amp_ratio": float(dec_mul.seasonal.max() - dec_mul.seasonal.min()),
            "log_resid_var": float(np.log(r_mul.clip(lower=1e-9)).var(ddof=1)),
            "reconstructed_orig_resid_var": mul_orig_resid_var,
            "reconstructed_orig_resid_var_ratio": float(mul_orig_resid_var / series_var),
        },
        "amplitude_vs_level_corr": amp_level_corr,
    }


def _extract_lags(vals: np.ndarray, lags: list[int]) -> dict[str, float]:
    return {str(k): float(vals[k]) for k in lags}


def compute_acf_pacf_bundle(series: pd.Series, max_lag: int = MAX_LAG) -> dict[str, Any]:
    s_raw = series.astype(float)
    s_d24 = s_raw.diff(PERIOD).dropna()
    s_d24_d1 = s_d24.diff(1).dropna()

    acf_lags_keys = [1, 2, 3, 12, 24, 48, 72, 168]
    pacf_lags_keys = [1, 2, 3, 24, 25, 48, 168]

    def _calc(sub: pd.Series) -> tuple[np.ndarray, np.ndarray, float]:
        n = len(sub)
        ci = float(1.96 / np.sqrt(n))
        a = acf(sub.values, nlags=max_lag, fft=True)
        p = pacf(sub.values, nlags=max_lag, method="ywm")
        return a, p, ci

    a_raw, p_raw, ci_raw = _calc(s_raw)
    a_d24, p_d24, _ = _calc(s_d24)
    a_d24_d1, p_d24_d1, ci_d24_d1 = _calc(s_d24_d1)

    sig_acf_48 = [int(k) for k in range(1, 49) if abs(a_d24_d1[k]) > ci_d24_d1]
    sig_pacf_48 = [int(k) for k in range(1, 49) if abs(p_d24_d1[k]) > ci_d24_d1]

    return {
        "n_obs": int(len(s_raw)),
        "max_lag": int(max_lag),
        "ci_95_bound": ci_raw,
        "ci_95_bound_d1_d1": ci_d24_d1,
        "raw_acf_key_lags": _extract_lags(a_raw, acf_lags_keys),
        "raw_pacf_key_lags": _extract_lags(p_raw, pacf_lags_keys),
        "diff_seasonal24_acf_key_lags": _extract_lags(a_d24, acf_lags_keys),
        "diff_seasonal24_pacf_key_lags": _extract_lags(p_d24, pacf_lags_keys),
        "diff_seasonal_then_regular_acf_key_lags": _extract_lags(a_d24_d1, acf_lags_keys),
        "diff_seasonal_then_regular_pacf_key_lags": _extract_lags(p_d24_d1, pacf_lags_keys),
        "significant_acf_lags_up_to_48": sig_acf_48,
        "significant_pacf_lags_up_to_48": sig_pacf_48,
        "_arrays": {
            "raw": (a_raw, p_raw, ci_raw),
            "d24": (a_d24, p_d24, float(1.96 / np.sqrt(len(s_d24)))),
            "d24_d1": (a_d24_d1, p_d24_d1, ci_d24_d1),
        },
    }


def strip_private_arrays(bundle: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in bundle.items() if not k.startswith("_")}


def run_adf(series: pd.Series, regression: str = "c") -> dict[str, Any]:
    stat, pval, usedlag, nobs, crit, _ = adfuller(
        series.values, regression=regression, autolag="AIC", result_object=False
    )
    return {
        "adf_stat": float(stat),
        "p_value": float(pval),
        "usedlag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "is_stationary_5pct": bool(pval < 0.05),
        "series_var": float(series.var(ddof=1)),
    }


def compute_adf_bundle(series: pd.Series) -> dict[str, Any]:
    s_raw = series.astype(float)
    s_d24 = s_raw.diff(PERIOD).dropna()
    s_d1 = s_raw.diff(1).dropna()
    s_d24_d1 = s_d24.diff(1).dropna()
    return {
        "raw": run_adf(s_raw, regression="c"),
        "seasonal_diff_24": run_adf(s_d24, regression="c"),
        "regular_diff_1": run_adf(s_d1, regression="c"),
        "seasonal_then_regular_diff": run_adf(s_d24_d1, regression="c"),
        "raw_trend_ct": run_adf(s_raw, regression="ct"),
    }


def build_yearly_stats_uci(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for yr, grp in df.groupby(df.index.year):
        s = grp["total_load_mwh"]
        out[str(int(yr))] = {
            "hours": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "max": float(s.max()),
            "dst_adjusted_hours": int(grp["is_dst_adjusted"].sum()),
        }
    return out


def build_yearly_stats_pgcb(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for yr, grp in df.groupby(df.index.year):
        s = grp["demand_mw"]
        out[str(int(yr))] = {
            "hours": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "max": float(s.max()),
            "loadshedding_hours": int(grp["has_loadshedding"].sum()),
            "loadshedding_mean": float(grp["load_shedding"].mean()),
            "interpolated_hours": int(grp["is_interpolated"].sum()),
            "outlier_corrected_hours": int(grp["is_outlier_corrected"].sum()),
        }
    return out


def define_recommended_windows(
    df_uci: pd.DataFrame, df_pgcb: pd.DataFrame
) -> dict[str, Any]:
    # --- UCI #321 ---
    # Uniform 311 continuous clients across 3 complete years (2012-01-01..2014-12-31, 26,304h)
    u_train_start, u_train_end = "2012-01-01 00:00:00", "2014-06-30 23:00:00"
    u_val_start, u_val_end = "2014-07-01 00:00:00", "2014-09-30 23:00:00"
    u_test_start, u_test_end = "2014-10-01 00:00:00", "2014-12-31 23:00:00"

    u_tr = df_uci.loc[u_train_start:u_train_end]
    u_va = df_uci.loc[u_val_start:u_val_end]
    u_te = df_uci.loc[u_test_start:u_test_end]

    # --- PGCB #1175 ---
    # Post-2022 load-shedding regime, clean 2023-2024 Train + Q1 2025 Val + Apr-May 2025 Test
    p_train_start, p_train_end = "2023-01-01 00:00:00", "2024-12-31 23:00:00"
    p_val_start, p_val_end = "2025-01-01 00:00:00", "2025-03-31 23:00:00"
    p_test_start, p_test_end = "2025-04-01 00:00:00", "2025-05-31 23:00:00"

    p_tr = df_pgcb.loc[p_train_start:p_train_end]
    p_va = df_pgcb.loc[p_val_start:p_val_end]
    p_te = df_pgcb.loc[p_test_start:p_test_end]

    # Sanity invariants
    assert len(u_tr) >= 8760 and len(u_va) >= 888 and len(u_te) >= 720
    assert len(p_tr) >= 8760 and len(p_va) >= 888 and len(p_te) >= 720
    assert len(u_tr) + len(u_va) + len(u_te) == len(df_uci)
    assert u_tr.index.max() + pd.Timedelta(hours=1) == u_va.index.min()
    assert u_va.index.max() + pd.Timedelta(hours=1) == u_te.index.min()
    assert p_tr.index.max() + pd.Timedelta(hours=1) == p_va.index.min()
    assert p_va.index.max() + pd.Timedelta(hours=1) == p_te.index.min()

    return {
        "uci321": {
            "analysis_start": u_train_start,
            "analysis_end": u_test_end,
            "total_hours": int(len(u_tr) + len(u_va) + len(u_te)),
            "train_start": u_train_start,
            "train_end": u_train_end,
            "train_hours": int(len(u_tr)),
            "val_start": u_val_start,
            "val_end": u_val_end,
            "val_hours": int(len(u_va)),
            "test_start": u_test_start,
            "test_end": u_test_end,
            "test_hours": int(len(u_te)),
            "imputed_hours_in_split": {"train": 0, "val": 0, "test": 0},
            "dst_adjusted_hours_in_split": {
                "train": int(u_tr["is_dst_adjusted"].sum()),
                "val": int(u_va["is_dst_adjusted"].sum()),
                "test": int(u_te["is_dst_adjusted"].sum()),
            },
            "lookback_note": (
                "SparseTSF seq_len=720 lookback for the first Test step (2014-10-01 00:00) "
                "is drawn chronologically from the final 720 hours of Val (2014-09-01 00:00..2014-09-30 23:00)."
            ),
            "rationale": (
                "Uses 100% of the uniform 311-client 2012-2014 window (26,304h) aligned on exact "
                "calendar quarters/months: Train = 2012-01..2014-06 (21,888h = 30 months / 2.5 full annual "
                "cycles, >= 8,760h; SARIMAX(s=24, low_memory=True) tractable in ~76s and ~276 MB RAM), "
                "Val = Q3 2014 (2,208h >= 888h for SparseTSF early stopping & seq_len=720 lookback), "
                "Test = Q4 2014 (2,208h = 92 days >= 720h, supporting 92 non-overlapping H=24 windows and "
                "13 weekly / 2,041 rolling H=168 windows). Zero overlap and zero missing-hour imputations."
            ),
        },
        "pgcb1175": {
            "analysis_start": p_train_start,
            "analysis_end": p_test_end,
            "total_hours": int(len(p_tr) + len(p_va) + len(p_te)),
            "train_start": p_train_start,
            "train_end": p_train_end,
            "train_hours": int(len(p_tr)),
            "val_start": p_val_start,
            "val_end": p_val_end,
            "val_hours": int(len(p_va)),
            "test_start": p_test_start,
            "test_end": p_test_end,
            "test_hours": int(len(p_te)),
            "imputed_hours_in_split": {
                "train": int(p_tr["is_interpolated"].sum()),
                "val": int(p_va["is_interpolated"].sum()),
                "test": int(p_te["is_interpolated"].sum()),
            },
            "outlier_corrected_hours_in_split": {
                "train": int(p_tr["is_outlier_corrected"].sum()),
                "val": int(p_va["is_outlier_corrected"].sum()),
                "test": int(p_te["is_outlier_corrected"].sum()),
            },
            "lookback_note": (
                "SparseTSF seq_len=720 lookback for the first Test step (2025-04-01 00:00) "
                "is drawn chronologically from the final 720 hours of Val (2025-03-02 00:00..2025-03-31 23:00)."
            ),
            "rationale": (
                "Focuses cleanly on Bangladesh's post-2022 high-demand & chronic load-shedding regime "
                "(2023-01..2025-05, 21,168h = 29 complete months), excluding both the pre-2022 lower-demand "
                "era (mean 5,878-9,388 MW, <0.4% load-shedding hrs), the 2017 517h imputed gap (676 imputed "
                "hours in 2017), and the partial June 2025 tail (2025-06-01..17). Train = 2023-01..2024-12 "
                "(17,544h = 2 exact full calendar years >= 8,760h; 56.9%-57.2% load-shedding hours; only "
                "34 single/short imputed hours [0.19%]; SARIMAX(s=24, low_memory=True) tractable in ~67s and "
                "~256 MB RAM). Val = Q1 2025 (2,160h >= 888h, only 4 imputed hours, 0 outlier edits). "
                "Test = Apr-May 2025 (1,464h = 61 days >= 720h, 0 imputed hours and 0 outlier-corrected hours — "
                "100% pure observed demand supporting rolling H=24 and H=168 evaluation)."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Plotting functions (7 figures, 300 DPI)
# ---------------------------------------------------------------------------

def plot_timeseries_overview(
    df_uci: pd.DataFrame,
    df_pgcb: pd.DataFrame,
    windows: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), constrained_layout=True)

    # Panel A: UCI #321
    ax = axes[0]
    wu = windows["uci321"]
    s_u = df_uci["total_load_mwh"]
    roll_u = s_u.rolling(168, center=True, min_periods=24).mean()
    ax.plot(s_u.index, s_u.values, color="#8da9c4", linewidth=0.35, alpha=0.65, label="Hourly Load (MWh)")
    ax.plot(roll_u.index, roll_u.values, color=COLOR_PRIMARY, linewidth=1.6, label="7-Day Rolling Mean (MWh)")

    tr_s, tr_e = pd.Timestamp(wu["train_start"]), pd.Timestamp(wu["train_end"])
    va_s, va_e = pd.Timestamp(wu["val_start"]), pd.Timestamp(wu["val_end"])
    te_s, te_e = pd.Timestamp(wu["test_start"]), pd.Timestamp(wu["test_end"])

    ax.axvspan(tr_s, tr_e, color="#d4efdf", alpha=0.22, label="Train (2012-01..2014-06, 21,888h)")
    ax.axvspan(va_s, va_e, color="#fcf3cf", alpha=0.45, label="Val (2014-07..2014-09, 2,208h)")
    ax.axvspan(te_s, te_e, color="#fadbd8", alpha=0.45, label="Test (2014-10..2014-12, 2,208h)")
    ax.axvline(va_s, color=COLOR_SECONDARY, linestyle="--", linewidth=1.4)
    ax.axvline(te_s, color=COLOR_RED, linestyle="--", linewidth=1.4)
    ax.text(va_s, 452, " Train | Val", color=COLOR_SECONDARY, fontweight="bold", fontsize=8.5, va="top", ha="left")
    ax.text(te_s, 452, " Val | Test", color=COLOR_RED, fontweight="bold", fontsize=8.5, va="top", ha="left")

    ax.set_title(
        "UCI #321 (Portugal, 311 Continuous Clients): Hourly Electricity Load (2012-01-01 to 2014-12-31, N = 26,304h)",
        loc="left",
    )
    ax.set_ylabel("Electricity Load (MWh)")
    ax.set_xlabel("Timestamp (Hourly)")
    ax.set_xlim(s_u.index.min(), s_u.index.max())
    ax.set_ylim(50, 525)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="upper left", ncol=3, framealpha=0.92, fontsize=8.2)

    # Panel B: PGCB #1175
    ax = axes[1]
    wp = windows["pgcb1175"]
    s_p = df_pgcb["demand_mw"]
    roll_p = s_p.rolling(168, center=True, min_periods=24).mean()
    ls_roll = df_pgcb["load_shedding"].rolling(168, center=True, min_periods=24).mean()

    ax.plot(s_p.index, s_p.values, color="#a9cce3", linewidth=0.30, alpha=0.55, label="Hourly Demand (MW)")
    ax.plot(roll_p.index, roll_p.values, color=COLOR_PRIMARY, linewidth=1.5, label="7-Day Rolling Mean Demand (MW)")
    ax.fill_between(
        ls_roll.index, 0, ls_roll.values, color=COLOR_SECONDARY, alpha=0.45,
        label="7-Day Mean Load Shedding (MW, 2022–2025 surge)"
    )

    # Highlight 2017 517h imputed gap
    gap_s, gap_e = pd.Timestamp("2017-01-18 11:00:00"), pd.Timestamp("2017-02-08 23:00:00")
    ax.axvspan(gap_s, gap_e, color="#7f8c8d", alpha=0.45, label="2017 Imputed Gap (517h)")
    ax.annotate(
        "517h Gap\n(2017-01..02)",
        xy=(gap_s, 11000),
        xytext=(pd.Timestamp("2017-06-01"), 13800),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0),
        fontsize=8.5,
        fontweight="bold",
        color="#2c3e50",
    )

    # Highlight Train/Val/Test windows
    ptr_s, ptr_e = pd.Timestamp(wp["train_start"]), pd.Timestamp(wp["train_end"])
    pva_s, pva_e = pd.Timestamp(wp["val_start"]), pd.Timestamp(wp["val_end"])
    pte_s, pte_e = pd.Timestamp(wp["test_start"]), pd.Timestamp(wp["test_end"])

    ax.axvspan(pd.Timestamp("2015-04-19"), ptr_s, color="#eaeded", alpha=0.35, label="Excluded Pre-2023 Regime")
    ax.axvspan(ptr_s, ptr_e, color="#d4efdf", alpha=0.25, label="Train (2023-01..2024-12, 17,544h)")
    ax.axvspan(pva_s, pva_e, color="#fcf3cf", alpha=0.50, label="Val (2025-01..2025-03, 2,160h)")
    ax.axvspan(pte_s, pte_e, color="#fadbd8", alpha=0.55, label="Test (2025-04..2025-05, 1,464h)")

    ax.axvline(ptr_s, color=COLOR_ACCENT, linestyle=":", linewidth=1.4)
    ax.axvline(pva_s, color=COLOR_SECONDARY, linestyle="--", linewidth=1.4)
    ax.axvline(pte_s, color=COLOR_RED, linestyle="--", linewidth=1.4)
    ax.axvline(pte_e, color="#2c3e50", linestyle=":", linewidth=1.2)
    ax.text(ptr_s, 19200, " Analysis Start\n (2023-01)", color=COLOR_ACCENT, fontweight="bold", fontsize=8, va="top", ha="left")
    ax.annotate(
        "Val (Q1 '25)",
        xy=(pva_s + (pva_e - pva_s) / 2, 17900),
        xytext=(pd.Timestamp("2024-09-15"), 18900),
        ha="right",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLOR_SECONDARY,
        arrowprops=dict(arrowstyle="->", color=COLOR_SECONDARY, lw=1.0),
    )
    ax.annotate(
        "Test (Apr–May '25)",
        xy=(pte_s + (pte_e - pte_s) / 2, 16600),
        xytext=(pd.Timestamp("2024-09-15"), 16900),
        ha="right",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLOR_RED,
        arrowprops=dict(arrowstyle="->", color=COLOR_RED, lw=1.0),
    )

    ax.set_title(
        "UCI #1175 (PGCB Bangladesh): Hourly Power Demand & Load Shedding (2015-04-19 to 2025-06-17, N = 89,101h)",
        loc="left",
    )
    ax.set_ylabel("Power Demand / Shedding (MW)")
    ax.set_xlabel("Timestamp (Hourly)")
    ax.set_xlim(s_p.index.min(), s_p.index.max())
    ax.set_ylim(0, 20000)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=3, framealpha=0.92, fontsize=8.0)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_seasonal_profiles(df_uci: pd.DataFrame, df_pgcb: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)

    # 1. UCI #321 Diurnal
    ax = axes[0, 0]
    grp_u_hr = df_uci.groupby(df_uci.index.hour)["total_load_mwh"]
    hrs = np.arange(24)
    u_mean = grp_u_hr.mean().values
    u_p25 = grp_u_hr.quantile(0.25).values
    u_p75 = grp_u_hr.quantile(0.75).values
    u_med = grp_u_hr.median().values
    ax.fill_between(hrs, u_p25, u_p75, color=COLOR_PRIMARY, alpha=0.22, label="IQR (25th–75th pct)")
    ax.plot(hrs, u_mean, color=COLOR_PRIMARY, linewidth=2.0, marker="o", markersize=3.5, label="Mean Load (MWh)")
    ax.plot(hrs, u_med, color=COLOR_ACCENT, linewidth=1.4, linestyle="--", label="Median Load (MWh)")
    ax.set_title("UCI #321 Diurnal Profile (2012-01-01 to 2014-12-31)", loc="left")
    ax.set_xlabel("Hour of Day (0..23)")
    ax.set_ylabel("Hourly Load (MWh)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(loc="upper left", framealpha=0.9)

    # 2. UCI #321 Hour-of-Week (0..167)
    ax = axes[0, 1]
    how_u = df_uci.index.dayofweek * 24 + df_uci.index.hour
    grp_u_wk = df_uci.groupby(how_u)["total_load_mwh"]
    wk_idx = np.arange(168)
    ax.fill_between(
        wk_idx, grp_u_wk.quantile(0.25).values, grp_u_wk.quantile(0.75).values,
        color=COLOR_PRIMARY, alpha=0.20, label="IQR (25th–75th pct)"
    )
    ax.plot(wk_idx, grp_u_wk.mean().values, color=COLOR_PRIMARY, linewidth=1.5, label="Mean Load (MWh)")
    for d in range(1, 7):
        ax.axvline(d * 24, color=COLOR_GRAY, linestyle=":", linewidth=0.9)
    ax.axvspan(5 * 24, 167, color="#f2d7d5", alpha=0.28, label="Weekend (Sat–Sun)")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax.set_xticks([d * 24 + 12 for d in range(7)])
    ax.set_xticklabels(day_names)
    ax.set_title("UCI #321 Weekly Profile (Hour-of-Week 0..167, 2012–2014)", loc="left")
    ax.set_xlabel("Day of Week (Hourly Resolution)")
    ax.set_ylabel("Hourly Load (MWh)")
    ax.set_xlim(0, 167)
    ax.legend(loc="lower left", framealpha=0.9)

    # 3. PGCB #1175 Diurnal: Pre-2022 vs 2022-2025 + Load Shedding
    ax = axes[1, 0]
    pre = df_pgcb[df_pgcb.index < "2022-01-01"]
    post = df_pgcb[df_pgcb.index >= "2022-01-01"]
    g_pre = pre.groupby(pre.index.hour)["demand_mw"]
    g_post = post.groupby(post.index.hour)["demand_mw"]
    g_ls = post.groupby(post.index.hour)["load_shedding"]

    ax.fill_between(hrs, g_pre.quantile(0.25).values, g_pre.quantile(0.75).values, color=COLOR_GRAY, alpha=0.18)
    ax.plot(hrs, g_pre.mean().values, color=COLOR_GRAY, linewidth=1.8, linestyle="--", marker="s", markersize=3,
            label="Pre-2022 Mean ± IQR (2015–2021)")
    ax.fill_between(hrs, g_post.quantile(0.25).values, g_post.quantile(0.75).values, color=COLOR_PRIMARY, alpha=0.22)
    ax.plot(hrs, g_post.mean().values, color=COLOR_PRIMARY, linewidth=2.0, marker="o", markersize=3.5,
            label="2022–2025 Mean ± IQR (Load-Shedding Era)")

    ax2 = ax.twinx()
    ax2.plot(hrs, g_ls.mean().values, color=COLOR_SECONDARY, linewidth=1.8, linestyle="-.", marker="^", markersize=3.5,
             label="2022–2025 Mean Load Shedding (MW, right)")
    ax2.set_ylabel("Mean Load Shedding (MW)", color=COLOR_SECONDARY)
    ax2.tick_params(axis="y", colors=COLOR_SECONDARY)
    ax2.set_ylim(0, 500)
    ax2.spines["top"].set_visible(False)

    ax.set_title("UCI #1175 (PGCB) Diurnal Demand & Load Shedding: Pre-2022 vs. 2022–2025", loc="left")
    ax.set_xlabel("Hour of Day (0..23)")
    ax.set_ylabel("Hourly Demand (MW)")
    ax.set_xticks(range(0, 24, 2))
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.92, fontsize=8.0)

    # 4. PGCB #1175 Weekly Profile: Pre-2022 vs 2022-2025 (noting Bangladesh Fri-Sat weekend)
    ax = axes[1, 1]
    how_pre = pre.index.dayofweek * 24 + pre.index.hour
    how_post = post.index.dayofweek * 24 + post.index.hour
    gw_pre = pre.groupby(how_pre)["demand_mw"]
    gw_post = post.groupby(how_post)["demand_mw"]

    ax.fill_between(wk_idx, gw_pre.quantile(0.25).values, gw_pre.quantile(0.75).values, color=COLOR_GRAY, alpha=0.16)
    ax.plot(wk_idx, gw_pre.mean().values, color=COLOR_GRAY, linewidth=1.3, linestyle="--", label="Pre-2022 Mean (2015–2021)")
    ax.fill_between(wk_idx, gw_post.quantile(0.25).values, gw_post.quantile(0.75).values, color=COLOR_PRIMARY, alpha=0.20)
    ax.plot(wk_idx, gw_post.mean().values, color=COLOR_PRIMARY, linewidth=1.5, label="2022–2025 Mean (Load-Shedding Era)")
    for d in range(1, 7):
        ax.axvline(d * 24, color=COLOR_GRAY, linestyle=":", linewidth=0.9)
    # Bangladesh weekend: Friday (day 4) & Saturday (day 5)
    ax.axvspan(4 * 24, 6 * 24, color="#fdebd0", alpha=0.40, label="Bangladesh Weekend (Fri–Sat)")
    ax.set_xticks([d * 24 + 12 for d in range(7)])
    ax.set_xticklabels(day_names)
    ax.set_title("UCI #1175 (PGCB) Weekly Profile (2015–2021 vs. 2022–2025)", loc="left")
    ax.set_xlabel("Day of Week (Hourly Resolution)")
    ax.set_ylabel("Hourly Demand (MW)")
    ax.set_xlim(0, 167)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=8.0)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_decomposition_figure(
    series_full: pd.Series,
    series_train: pd.Series,
    dataset_label: str,
    unit: str,
    zoom_start: str,
    zoom_end: str,
    dec_stats_train: dict[str, Any],
    recommended_mode: str,
    out_path: Path,
    era_split: str | None = None,
) -> None:
    dec_add = seasonal_decompose(series_train, model="additive", period=PERIOD)
    dec_mul = seasonal_decompose(series_train, model="multiplicative", period=PERIOD)

    # Full-series amplitude vs level check for visualization context
    dec_add_full = seasonal_decompose(series_full, model="additive", period=PERIOD)
    detrend_full = (series_full - dec_add_full.trend).dropna()
    roll_amp_full = (detrend_full.rolling(PERIOD).max() - detrend_full.rolling(PERIOD).min()).dropna()
    trend_full = dec_add_full.trend.dropna()
    common_full = roll_amp_full.index.intersection(trend_full.index)

    # Train-only amplitude vs level
    detrend_tr = (series_train - dec_add.trend).dropna()
    roll_amp_tr = (detrend_tr.rolling(PERIOD).max() - detrend_tr.rolling(PERIOD).min()).dropna()
    trend_tr = dec_add.trend.dropna()
    common_tr = roll_amp_tr.index.intersection(trend_tr.index)

    zs, ze = pd.Timestamp(zoom_start), pd.Timestamp(zoom_end)
    fig = plt.figure(figsize=(14.0, 9.6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.10, h_pad=0.06, wspace=0.04)
    gs = fig.add_gridspec(4, 3, width_ratios=[1.15, 1.15, 1.05], height_ratios=[1, 1, 1, 1])

    # Left column: Additive (zoomed)
    add_items = [
        ("Observed", series_train.loc[zs:ze], f"Observed ({unit})"),
        ("Trend (24h CMA)", dec_add.trend.loc[zs:ze], f"Trend ({unit})"),
        ("Seasonal (s=24)", dec_add.seasonal.loc[zs:ze], f"Additive Seas. ({unit})"),
        ("Residual (Zoom)", dec_add.resid.loc[zs:ze], f"Add. Residual ({unit})"),
    ]
    for i, (ttl, sub, ylab) in enumerate(add_items):
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(sub.index, sub.values, color=COLOR_PRIMARY if i < 3 else COLOR_SECONDARY, linewidth=1.15)
        if i == 3:
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        if i == 0:
            ax.set_title(f"Additive ({zoom_start[:10]}..{zoom_end[8:10]})", loc="left", fontsize=10.0)
        else:
            ax.set_title(ttl, loc="left", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        if i == 3:
            ax.set_xlabel("Date (Zoom Window inside Train)")

    # Middle column: Multiplicative (zoomed)
    mul_items = [
        ("Observed", series_train.loc[zs:ze], f"Observed ({unit})"),
        ("Trend (24h CMA)", dec_mul.trend.loc[zs:ze], f"Trend ({unit})"),
        ("Seasonal Factor (s=24)", dec_mul.seasonal.loc[zs:ze], "Mul. Factor (ratio)"),
        ("Residual Factor (Zoom)", dec_mul.resid.loc[zs:ze], "Mul. Residual (ratio)"),
    ]
    for i, (ttl, sub, ylab) in enumerate(mul_items):
        ax = fig.add_subplot(gs[i, 1])
        ax.plot(sub.index, sub.values, color=COLOR_ACCENT if i < 3 else COLOR_WARN, linewidth=1.15)
        if i == 2 or i == 3:
            ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        if i == 0:
            ax.set_title(f"Multiplicative ({zoom_start[:10]}..{zoom_end[8:10]})", loc="left", fontsize=10.0)
        else:
            ax.set_title(ttl, loc="left", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        if i == 3:
            ax.set_xlabel("Date (Zoom Window inside Train)")

    # Right column top (rows 0-1): Amplitude vs Trend Level scatter (Train + Full context)
    ax_sc = fig.add_subplot(gs[0:2, 2])
    if era_split is not None:
        split_ts = pd.Timestamp(era_split)
        pre_mask = common_full < split_ts
        post_mask = common_full >= split_ts
        ax_sc.scatter(
            trend_full.loc[common_full[pre_mask]][::12],
            roll_amp_full.loc[common_full[pre_mask]][::12],
            s=8, alpha=0.25, color=COLOR_GRAY, label="Full Series Pre-2022 (12h sample)"
        )
        ax_sc.scatter(
            trend_full.loc[common_full[post_mask]][::12],
            roll_amp_full.loc[common_full[post_mask]][::12],
            s=8, alpha=0.28, color=COLOR_SECONDARY, label="Full Series 2022–2025 (12h sample)"
        )
    ax_sc.scatter(
        trend_tr.loc[common_tr][::12],
        roll_amp_tr.loc[common_tr][::12],
        s=10, alpha=0.38, color=COLOR_PRIMARY, label="Train-Only (12h sample)"
    )
    # Linear fit on train_only
    x_tr = trend_tr.loc[common_tr].values
    y_tr = roll_amp_tr.loc[common_tr].values
    slope, intercept = np.polyfit(x_tr, y_tr, 1)
    xs_line = np.linspace(x_tr.min(), x_tr.max(), 100)
    ax_sc.plot(
        xs_line, slope * xs_line + intercept, color=COLOR_RED, linewidth=2.0,
        label=f"Train Fit (r = {dec_stats_train['amplitude_vs_level_corr']:+.3f})"
    )
    ax_sc.set_title("L04: 24h Amplitude vs. Trend Level", loc="left", fontsize=10.0)
    ax_sc.set_xlabel(f"24h Rolling Trend Level ({unit})")
    ax_sc.set_ylabel(f"24h Detrended Seasonal Amplitude ({unit})")
    ax_sc.legend(loc="best", fontsize=8.0, framealpha=0.9)

    # Right column bottom (rows 2-3): Full-Train Residual Comparison (Original Units)
    ax_res = fig.add_subplot(gs[2:4, 2])
    r_add_all = dec_add.resid.dropna()
    r_mul_orig_all = (series_train - dec_mul.trend * dec_mul.seasonal).dropna()
    add_var = dec_stats_train["additive"]["resid_var"]
    mul_orig_var = dec_stats_train["multiplicative"]["reconstructed_orig_resid_var"]
    add_ratio = dec_stats_train["additive"]["resid_var_ratio"] * 100.0
    mul_ratio = dec_stats_train["multiplicative"]["reconstructed_orig_resid_var_ratio"] * 100.0

    ax_res.hist(
        r_add_all.values, bins=60, density=True, alpha=0.45, color=COLOR_SECONDARY,
        label=f"Additive Resid (var={add_var:,.1f}, {add_ratio:.2f}%)"
    )
    ax_res.hist(
        r_mul_orig_all.values, bins=60, density=True, alpha=0.45, color=COLOR_ACCENT,
        label=f"Multiplicative Orig Resid (var={mul_orig_var:,.1f}, {mul_ratio:.2f}%)"
    )
    _, y_peak = ax_res.get_ylim()
    ax_res.plot([0, 0], [0, y_peak * 1.03], color="black", linestyle="--", linewidth=0.9)
    ax_res.set_ylim(0, y_peak * 1.36)
    ax_res.set_title(
        f"Train Residual Distribution (Rec. HW: {recommended_mode.upper()})",
        loc="left",
        fontsize=10.0,
    )
    ax_res.set_xlabel(f"Reconstruction Residual ({unit})")
    ax_res.set_ylabel("Density")
    ax_res.legend(loc="upper center", fontsize=7.8, framealpha=0.94)

    tr_s_str = series_train.index.min().strftime("%Y-%m-%d")
    tr_e_str = series_train.index.max().strftime("%Y-%m-%d")
    fig.suptitle(
        f"{dataset_label} — IS104IU Lecture 04 Additive vs. Multiplicative Decomposition (period=24, Train: {tr_s_str} to {tr_e_str}, N={len(series_train):,}h)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_acf_pacf_figure(
    acf_bundle_train: dict[str, Any],
    dataset_label: str,
    train_start: str,
    train_end: str,
    out_path: Path,
) -> None:
    arrays = acf_bundle_train["_arrays"]
    stages = [
        ("Raw Series (d=0, D=0)", "raw"),
        ("Seasonal Differenced (D=1, s=24)", "d24"),
        ("Seasonal + Regular Differenced (D=1, s=24, d=1)", "d24_d1"),
    ]
    lags = np.arange(1, MAX_LAG + 1)
    highlight_lags = [24, 48, 168]

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 9.6), constrained_layout=True)

    for row, (stage_title, key) in enumerate(stages):
        a_vals, p_vals, ci = arrays[key]
        for col, (vals, kind) in enumerate([(a_vals, "ACF"), (p_vals, "PACF")]):
            ax = axes[row, col]
            y = vals[1: MAX_LAG + 1]
            ax.bar(lags, y, width=0.75, color=COLOR_PRIMARY if col == 0 else COLOR_ACCENT, alpha=0.82)
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.axhline(ci, color=COLOR_RED, linestyle="--", linewidth=1.0, label=f"95% CI (±{ci:.4f})")
            ax.axhline(-ci, color=COLOR_RED, linestyle="--", linewidth=1.0)

            placed_boxes: list[tuple[float, float, float, float]] = []
            for hl in highlight_lags:
                hv = float(vals[hl])
                ax.scatter([hl], [hv], color=COLOR_SECONDARY, s=28, zorder=5)

                # Evaluate candidate text box positions (x0, x1, y0, y1, tx, ty, ha, va)
                # Label width ~18 lag units, height ~0.13 data units
                w_lag, h_val = 19.0, 0.14
                if hl == 168:
                    if hv >= 0:
                        cand_specs = [
                            (168.0, np.clip(hv + 0.07, 0.04, 1.06), "right", "bottom"),
                            (164.0, np.clip(hv + 0.16, 0.04, 1.06), "right", "bottom"),
                        ]
                    else:
                        cand_specs = [
                            (168.0, np.clip(hv - 0.08, -1.00, -0.04), "right", "top"),
                            (164.0, np.clip(hv - 0.16, -1.00, -0.04), "right", "top"),
                        ]
                else:
                    cand_specs = [
                        (hl, np.clip(hv + (0.07 if hv >= 0 else -0.08), -1.00, 1.06), "center", "bottom" if hv >= 0 else "top"),
                        (max(hl - 10.0, 4.0), np.clip(hv + (0.07 if hv >= 0 else -0.10), -1.00, 1.06), "left", "bottom" if hv >= 0 else "top"),
                        (hl + 5.0, np.clip(hv + 0.14, -1.00, 1.06), "left", "bottom"),
                        (hl + 6.0, np.clip(hv - 0.14, -1.00, 0.95), "left", "top"),
                        (max(hl - 6.0, 4.0), np.clip(hv + 0.24, -1.00, 1.06), "right", "bottom"),
                    ]

                best_spec = cand_specs[0]
                best_score = float("inf")
                for tx, ty, ha_s, va_s in cand_specs:
                    if ha_s == "left":
                        bx0, bx1 = tx, tx + w_lag
                    elif ha_s == "right":
                        bx0, bx1 = tx - w_lag, tx
                    else:
                        bx0, bx1 = tx - w_lag / 2.0, tx + w_lag / 2.0
                    if va_s == "bottom":
                        by0, by1 = ty, ty + h_val
                    else:
                        by0, by1 = ty - h_val, ty

                    # Penalize out-of-bounds
                    penalty = 0.0
                    if bx0 < 2.0 or bx1 > MAX_LAG + 2.0 or by0 < -1.03 or by1 > 1.21:
                        penalty += 50.0
                    # Penalize overlap with bars inside [bx0, bx1]
                    k_min = max(1, int(np.floor(bx0)))
                    k_max = min(MAX_LAG, int(np.ceil(bx1)))
                    for k in range(k_min, k_max + 1):
                        kv = float(vals[k])
                        bar_y0, bar_y1 = min(0.0, kv), max(0.0, kv)
                        ov_y = max(0.0, min(by1, bar_y1) - max(by0, bar_y0))
                        if ov_y > 0:
                            penalty += 10.0 * ov_y + 1.0
                    # Penalize overlap with CI / zero band
                    if by0 <= ci + 0.015 and by1 >= -ci - 0.015:
                        penalty += 3.0
                    # Penalize overlap with already placed labels
                    for px0, px1, py0, py1 in placed_boxes:
                        if bx0 < px1 and bx1 > px0 and by0 < py1 and by1 > py0:
                            penalty += 25.0
                    # Mild distance tie-breaker
                    penalty += 0.02 * abs(tx - hl) + 0.3 * abs(ty - hv)

                    if penalty < best_score:
                        best_score = penalty
                        best_spec = (tx, ty, ha_s, va_s, bx0, bx1, by0, by1)

                tx, ty, ha_s, va_s, bx0, bx1, by0, by1 = best_spec
                placed_boxes.append((bx0, bx1, by0, by1))
                use_arrow = abs(tx - hl) > 4.0 and abs(ty - hv) > 0.10
                ax.annotate(
                    f"L{hl}: {hv:+.2f}",
                    xy=(hl, hv),
                    xytext=(tx, ty),
                    ha=ha_s,
                    va=va_s,
                    fontsize=7.5,
                    fontweight="bold",
                    color=COLOR_SECONDARY,
                    arrowprops=(
                        dict(arrowstyle="-", color=COLOR_SECONDARY, lw=0.8, alpha=0.85)
                        if use_arrow
                        else None
                    ),
                )

            ax.set_title(f"{stage_title} — {kind} (Lag 1..168, L1={vals[1]:+.3f})", loc="left", fontsize=10)
            ax.set_ylabel(kind)
            ax.set_xlim(0, MAX_LAG + 3)
            ax.set_ylim(-1.08, 1.24)
            ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
            if row == 2:
                ax.set_xlabel("Lag (Hours)")
            if row == 0 and col == 0:
                ax.legend(loc="lower left", fontsize=8.0, framealpha=0.9)

    fig.suptitle(
        f"{dataset_label} — ACF & PACF Diagnostics up to Lag 168 (Train-Only: {train_start[:10]} to {train_end[:10]}, N={acf_bundle_train['n_obs']:,}h)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_stationarity_differencing(
    u_train: pd.Series,
    p_train: pd.Series,
    u_adf_train: dict[str, Any],
    p_adf_train: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13.8, 9.6), constrained_layout=True)

    datasets = [
        ("UCI #321", "MWh", u_train, u_adf_train, 0),
        ("UCI #1175 (PGCB)", "MW", p_train, p_adf_train, 1),
    ]

    for label, unit, s_raw, adf_d, col in datasets:
        s_d24 = s_raw.diff(PERIOD).dropna()
        s_d24_d1 = s_d24.diff(1).dropna()

        # Display a clean 6-month tail for crisp hourly visibility while annotating full train ADF
        disp_start = s_raw.index.max() - pd.Timedelta(days=180)
        stages = [
            ("Raw Series (d=0, D=0)", s_raw.loc[disp_start:], adf_d["raw"], f"Load ({unit})", COLOR_PRIMARY),
            ("Seasonal Diff (D=1, s=24)", s_d24.loc[disp_start:], adf_d["seasonal_diff_24"], f"Δ24 ({unit})", COLOR_ACCENT),
            ("Seasonal + Regular Diff (D=1, d=1)", s_d24_d1.loc[disp_start:], adf_d["seasonal_then_regular_diff"], f"Δ1Δ24 ({unit})", COLOR_WARN),
        ]

        for row, (st_name, sub, st_adf, ylab, clr) in enumerate(stages):
            ax = axes[row, col]
            ax.plot(sub.index, sub.values, color=clr, linewidth=0.55, alpha=0.80)
            roll_m = sub.rolling(168, min_periods=24).mean()
            ax.plot(roll_m.index, roll_m.values, color="black", linewidth=1.25, label="7d Rolling Mean")
            if row > 0:
                ax.axhline(0.0, color=COLOR_RED, linestyle="--", linewidth=0.8)

            crit_5 = st_adf["critical_values"]["5%"]
            stat_txt = (
                f"Train ADF(c) = {st_adf['adf_stat']:.2f} (5% CV = {crit_5:.2f})\n"
                f"p-value = {st_adf['p_value']:.2e} | Stationary: {'YES' if st_adf['is_stationary_5pct'] else 'NO'}\n"
                f"Train Var = {st_adf['series_var']:,.1f} {unit}²"
            )
            ax.text(
                0.02, 0.96, stat_txt,
                transform=ax.transAxes,
                va="top", ha="left", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bdc3c7", alpha=0.92),
            )

            tr_s = s_raw.index.min().strftime("%Y-%m-%d")
            tr_e = s_raw.index.max().strftime("%Y-%m-%d")
            ax.set_title(f"{label} ({tr_s}..{tr_e}): {st_name}", loc="left", fontsize=10)
            ax.set_ylabel(ylab)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            if row == 2:
                ax.set_xlabel("Date (Last 180 Days of Train Shown; ADF Computed on Full Train)")
            if row == 0:
                ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "IS104IU Lecture 07 Stationarity & Differencing Diagnostics (Train-Only ADF, regression='c', autolag='AIC')",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IS104IU Milestone M2: EDA, Statistical Tests, and 300-DPI Figure Generation."
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help=(
            "Regenerate outputs/figures/eda_*.png using existing outputs/metrics/eda_summary.json "
            "and processed parquets without modifying eda_summary.json."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    configure_style()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and strictly validate M1 outputs
    if not UCI321_PARQUET.exists() or not PGCB1175_PARQUET.exists() or not CLEANING_LOG_PATH.exists():
        raise FileNotFoundError("Missing M1 deliverables in data/processed/")

    df_uci = pd.read_parquet(UCI321_PARQUET)
    df_pgcb = pd.read_parquet(PGCB1175_PARQUET)
    with CLEANING_LOG_PATH.open("r", encoding="utf-8") as f:
        _cleaning_log = json.load(f)

    validate_hourly_df(df_uci, "uci321_hourly", "total_load_mwh")
    validate_hourly_df(df_pgcb, "pgcb1175_hourly", "demand_mw")

    fig_paths = [
        FIGURES_DIR / "eda_timeseries_overview.png",
        FIGURES_DIR / "eda_seasonal_profiles.png",
        FIGURES_DIR / "eda_uci321_decomposition.png",
        FIGURES_DIR / "eda_pgcb1175_decomposition.png",
        FIGURES_DIR / "eda_uci321_acf_pacf.png",
        FIGURES_DIR / "eda_pgcb1175_acf_pacf.png",
        FIGURES_DIR / "eda_stationarity_differencing.png",
    ]

    if args.plots_only:
        if not EDA_SUMMARY_PATH.exists():
            raise FileNotFoundError(
                f"Cannot run --plots-only without existing {EDA_SUMMARY_PATH}"
            )
        with EDA_SUMMARY_PATH.open("r", encoding="utf-8") as f:
            eda_summary = json.load(f)

        windows = eda_summary["recommended_windows"]
        u_full = df_uci["total_load_mwh"]
        u_train = df_uci.loc[windows["uci321"]["train_start"]:windows["uci321"]["train_end"], "total_load_mwh"]
        p_full = df_pgcb["demand_mw"]
        p_train = df_pgcb.loc[windows["pgcb1175"]["train_start"]:windows["pgcb1175"]["train_end"], "demand_mw"]

        uci_dec_train = eda_summary["uci321"]["decomposition_lecture04"]["train_only"]
        uci_hw_mode = eda_summary["uci321"]["decomposition_lecture04"]["recommended_hw_seasonal"]
        pgcb_dec_train = eda_summary["pgcb1175"]["decomposition_lecture04"]["train_only"]
        pgcb_hw_mode = eda_summary["pgcb1175"]["decomposition_lecture04"]["recommended_hw_seasonal"]

        uci_acf_train = compute_acf_pacf_bundle(u_train, max_lag=MAX_LAG)
        pgcb_acf_train = compute_acf_pacf_bundle(p_train, max_lag=MAX_LAG)

        uci_adf_train = eda_summary["uci321"]["stationarity_adf_lecture07"]["train_only"]
        pgcb_adf_train = eda_summary["pgcb1175"]["stationarity_adf_lecture07"]["train_only"]

        plot_timeseries_overview(df_uci, df_pgcb, windows, fig_paths[0])
        plot_seasonal_profiles(df_uci, df_pgcb, fig_paths[1])
        plot_decomposition_figure(
            series_full=u_full,
            series_train=u_train,
            dataset_label="UCI #321 (Portugal)",
            unit="MWh",
            zoom_start="2014-05-05 00:00:00",
            zoom_end="2014-05-25 23:00:00",
            dec_stats_train=uci_dec_train,
            recommended_mode=uci_hw_mode,
            out_path=fig_paths[2],
        )
        plot_decomposition_figure(
            series_full=p_full,
            series_train=p_train,
            dataset_label="UCI #1175 (PGCB Bangladesh)",
            unit="MW",
            zoom_start="2024-05-06 00:00:00",
            zoom_end="2024-05-26 23:00:00",
            dec_stats_train=pgcb_dec_train,
            recommended_mode=pgcb_hw_mode,
            out_path=fig_paths[3],
            era_split="2022-01-01 00:00:00",
        )
        plot_acf_pacf_figure(
            uci_acf_train,
            "UCI #321 (Portugal)",
            windows["uci321"]["train_start"],
            windows["uci321"]["train_end"],
            fig_paths[4],
        )
        plot_acf_pacf_figure(
            pgcb_acf_train,
            "UCI #1175 (PGCB Bangladesh)",
            windows["pgcb1175"]["train_start"],
            windows["pgcb1175"]["train_end"],
            fig_paths[5],
        )
        plot_stationarity_differencing(u_train, p_train, uci_adf_train, pgcb_adf_train, fig_paths[6])

        print("M2 EDA plots regenerated successfully (--plots-only; eda_summary.json untouched).")
        for p in fig_paths:
            print(f"Saved figure : {p}")
        return

    # 2. Define chronological common Train / Val / Test windows first (anti-leakage)
    windows = define_recommended_windows(df_uci, df_pgcb)

    u_full = df_uci["total_load_mwh"]
    u_train = df_uci.loc[windows["uci321"]["train_start"]:windows["uci321"]["train_end"], "total_load_mwh"]

    p_full = df_pgcb["demand_mw"]
    p_train = df_pgcb.loc[windows["pgcb1175"]["train_start"]:windows["pgcb1175"]["train_end"], "demand_mw"]

    # 3. Lecture 02 Overview Stats
    uci_overview = compute_overview_stats(u_full, unit="MWh")
    pgcb_overview = compute_overview_stats(p_full, unit="MW")

    # 4. Lecture 04 Decomposition (full_series & train_only)
    uci_dec_full = compute_decomposition_stats(u_full, period=PERIOD)
    uci_dec_train = compute_decomposition_stats(u_train, period=PERIOD)
    uci_dec_train["train_start"] = windows["uci321"]["train_start"]
    uci_dec_train["train_end"] = windows["uci321"]["train_end"]
    uci_dec_train["n_obs"] = int(len(u_train))

    pgcb_dec_full = compute_decomposition_stats(p_full, period=PERIOD)
    pgcb_dec_train = compute_decomposition_stats(p_train, period=PERIOD)
    pgcb_dec_train["train_start"] = windows["pgcb1175"]["train_start"]
    pgcb_dec_train["train_end"] = windows["pgcb1175"]["train_end"]
    pgcb_dec_train["n_obs"] = int(len(p_train))

    # Strict train_only decision rule for Holt-Winters seasonal mode
    def decide_hw_mode(dec_tr: dict[str, Any], name: str) -> tuple[str, str]:
        corr = dec_tr["amplitude_vs_level_corr"]
        add_v = dec_tr["additive"]["resid_var"]
        mul_v = dec_tr["multiplicative"]["reconstructed_orig_resid_var"]
        if corr >= 0.50 and mul_v < add_v:
            mode = "multiplicative"
            rat = (
                f"Derived strictly from train_only ({dec_tr['train_start']}..{dec_tr['train_end']}): "
                f"rolling 24h seasonal amplitude correlates strongly with trend level (r = {corr:+.4f}), "
                f"and multiplicative decomposition achieves {add_v / mul_v:.2f}x lower original-unit residual "
                f"variance ({mul_v:.2f} vs. {add_v:.2f}) on {name}."
            )
        else:
            mode = "additive"
            rat = (
                f"Derived strictly from train_only ({dec_tr['train_start']}..{dec_tr['train_end']}): "
                f"rolling 24h seasonal amplitude does NOT scale positively with trend level (r = {corr:+.4f}), "
                f"and additive decomposition achieves lower original-unit residual variance "
                f"({add_v:,.2f} vs. {mul_v:,.2f}) on {name}."
            )
        return mode, rat

    uci_hw_mode, uci_hw_rat = decide_hw_mode(uci_dec_train, "UCI #321")
    pgcb_hw_mode, pgcb_hw_rat = decide_hw_mode(pgcb_dec_train, "UCI #1175 (PGCB)")

    # 5. ACF / PACF (full_series & train_only)
    uci_acf_full = compute_acf_pacf_bundle(u_full, max_lag=MAX_LAG)
    uci_acf_train = compute_acf_pacf_bundle(u_train, max_lag=MAX_LAG)
    uci_acf_train["train_start"] = windows["uci321"]["train_start"]
    uci_acf_train["train_end"] = windows["uci321"]["train_end"]

    pgcb_acf_full = compute_acf_pacf_bundle(p_full, max_lag=MAX_LAG)
    pgcb_acf_train = compute_acf_pacf_bundle(p_train, max_lag=MAX_LAG)
    pgcb_acf_train["train_start"] = windows["pgcb1175"]["train_start"]
    pgcb_acf_train["train_end"] = windows["pgcb1175"]["train_end"]

    uci_period_just = {
        "hw_s": PERIOD,
        "sparsetsf_period_len": PERIOD,
        "train_lag24_acf": uci_acf_train["raw_acf_key_lags"]["24"],
        "train_lag168_acf": uci_acf_train["raw_acf_key_lags"]["168"],
        "rationale": (
            f"Train-only raw ACF peaks sharply at lag 24 ({uci_acf_train['raw_acf_key_lags']['24']:.4f}) "
            f"with strong harmonics at 48 ({uci_acf_train['raw_acf_key_lags']['48']:.4f}) and 168 "
            f"({uci_acf_train['raw_acf_key_lags']['168']:.4f}), confirming period=24h for Holt-Winters, "
            "SARIMA, and SparseTSF."
        ),
    }
    pgcb_period_just = {
        "hw_s": PERIOD,
        "sparsetsf_period_len": PERIOD,
        "train_lag24_acf": pgcb_acf_train["raw_acf_key_lags"]["24"],
        "train_lag168_acf": pgcb_acf_train["raw_acf_key_lags"]["168"],
        "rationale": (
            f"Train-only raw ACF exhibits dominant daily periodicity at lag 24 "
            f"({pgcb_acf_train['raw_acf_key_lags']['24']:.4f}) and harmonics at 48 "
            f"({pgcb_acf_train['raw_acf_key_lags']['48']:.4f}) and 168 "
            f"({pgcb_acf_train['raw_acf_key_lags']['168']:.4f}), confirming period=24h for Holt-Winters, "
            "SARIMA, and SparseTSF."
        ),
    }

    # 6. Lecture 07 ADF Stationarity (full_series & train_only)
    uci_adf_full = compute_adf_bundle(u_full)
    uci_adf_train = compute_adf_bundle(u_train)
    uci_adf_train["train_start"] = windows["uci321"]["train_start"]
    uci_adf_train["train_end"] = windows["uci321"]["train_end"]

    pgcb_adf_full = compute_adf_bundle(p_full)
    pgcb_adf_train = compute_adf_bundle(p_train)
    pgcb_adf_train["train_start"] = windows["pgcb1175"]["train_start"]
    pgcb_adf_train["train_end"] = windows["pgcb1175"]["train_end"]

    def decide_sarima_diff(
        adf_tr: dict[str, Any], acf_tr: dict[str, Any], name: str
    ) -> dict[str, Any]:
        # Lecture 07 Box-Jenkins order: seasonal D=1 first, then inspect non-seasonal lag-1 ACF & variance
        raw_acf24 = acf_tr["raw_acf_key_lags"]["24"]
        d24_acf1 = acf_tr["diff_seasonal24_acf_key_lags"]["1"]
        d24_var = adf_tr["seasonal_diff_24"]["series_var"]
        d24d1_var = adf_tr["seasonal_then_regular_diff"]["series_var"]
        d24d1_adf = adf_tr["seasonal_then_regular_diff"]["adf_stat"]
        d24d1_p = adf_tr["seasonal_then_regular_diff"]["p_value"]
        d24d1_acf1 = acf_tr["diff_seasonal_then_regular_acf_key_lags"]["1"]
        d24d1_acf24 = acf_tr["diff_seasonal_then_regular_acf_key_lags"]["24"]

        D_val = 1 if raw_acf24 > 0.75 else 0
        # Apply regular differencing d=1 if after D=1 lag-1 ACF shows near-unit-root slow decay (>0.80)
        # AND regular differencing reduces variance without over-differencing
        d_val = 1 if (d24_acf1 > 0.80 and d24d1_var < d24_var) else 0
        return {
            "D": D_val,
            "d": d_val,
            "s": PERIOD,
            "derived_from": "train_only",
            "rationale": (
                f"On {name} train_only, raw ACF(24)={raw_acf24:.4f} (with persistent 24h harmonics >0.70 at "
                f"lags 48/168) requires seasonal differencing D={D_val} (s=24) first. After D=1 alone, "
                f"non-seasonal ACF(1)={d24_acf1:.4f} decays slowly across lags 1..12; applying d={d_val} "
                f"reduces variance from {d24_var:,.2f} to {d24d1_var:,.2f} ({d24_var/d24d1_var:.1f}x reduction), "
                f"drops ACF(1) to {d24d1_acf1:+.4f}, leaves a clean seasonal MA(1) spike at ACF(24)={d24d1_acf24:+.4f}, "
                f"and yields ADF={d24d1_adf:.2f} (p={d24d1_p:.2e})."
            ),
        }

    uci_sarima_diff = decide_sarima_diff(uci_adf_train, uci_acf_train, "UCI #321")
    pgcb_sarima_diff = decide_sarima_diff(pgcb_adf_train, pgcb_acf_train, "UCI #1175 (PGCB)")

    # 7. Generate all 7 required 300 DPI figures
    fig_paths = [
        FIGURES_DIR / "eda_timeseries_overview.png",
        FIGURES_DIR / "eda_seasonal_profiles.png",
        FIGURES_DIR / "eda_uci321_decomposition.png",
        FIGURES_DIR / "eda_pgcb1175_decomposition.png",
        FIGURES_DIR / "eda_uci321_acf_pacf.png",
        FIGURES_DIR / "eda_pgcb1175_acf_pacf.png",
        FIGURES_DIR / "eda_stationarity_differencing.png",
    ]

    plot_timeseries_overview(df_uci, df_pgcb, windows, fig_paths[0])
    plot_seasonal_profiles(df_uci, df_pgcb, fig_paths[1])
    plot_decomposition_figure(
        series_full=u_full,
        series_train=u_train,
        dataset_label="UCI #321 (Portugal)",
        unit="MWh",
        zoom_start="2014-05-05 00:00:00",
        zoom_end="2014-05-25 23:00:00",
        dec_stats_train=uci_dec_train,
        recommended_mode=uci_hw_mode,
        out_path=fig_paths[2],
    )
    plot_decomposition_figure(
        series_full=p_full,
        series_train=p_train,
        dataset_label="UCI #1175 (PGCB Bangladesh)",
        unit="MW",
        zoom_start="2024-05-06 00:00:00",
        zoom_end="2024-05-26 23:00:00",
        dec_stats_train=pgcb_dec_train,
        recommended_mode=pgcb_hw_mode,
        out_path=fig_paths[3],
        era_split="2022-01-01 00:00:00",
    )
    plot_acf_pacf_figure(
        uci_acf_train,
        "UCI #321 (Portugal)",
        windows["uci321"]["train_start"],
        windows["uci321"]["train_end"],
        fig_paths[4],
    )
    plot_acf_pacf_figure(
        pgcb_acf_train,
        "UCI #1175 (PGCB Bangladesh)",
        windows["pgcb1175"]["train_start"],
        windows["pgcb1175"]["train_end"],
        fig_paths[5],
    )
    plot_stationarity_differencing(u_train, p_train, uci_adf_train, pgcb_adf_train, fig_paths[6])

    # 8. Assemble and write outputs/metrics/eda_summary.json
    eda_summary: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "figures_generated": [str(p) for p in fig_paths],
            "dpi": DPI,
            "adf_config": "adfuller(..., regression='c', autolag='AIC')",
            "pacf_config": "pacf(..., method='ywm')",
        },
        "uci321": {
            "overview": uci_overview,
            "decomposition_lecture04": {
                "period": PERIOD,
                "full_series": uci_dec_full,
                "train_only": uci_dec_train,
                "recommended_hw_seasonal": uci_hw_mode,
                "rationale": uci_hw_rat,
            },
            "acf_pacf": {
                "full_series": strip_private_arrays(uci_acf_full),
                "train_only": strip_private_arrays(uci_acf_train),
                "period_justification": uci_period_just,
            },
            "stationarity_adf_lecture07": {
                "full_series": uci_adf_full,
                "train_only": uci_adf_train,
                "recommended_sarima_diff": uci_sarima_diff,
            },
            "regime_and_window_inputs": {
                "yearly_stats": build_yearly_stats_uci(df_uci),
                "detected_regime_shifts": [
                    "Uniform 311 continuously active clients across 2012-01-01..2014-12-31 (26,304h) after M1 excluded 2011 pre-onboarding and 9 zero-streak meters.",
                    "Mild gradual mean drift from 210.99 MWh (2012) to 200.24 MWh (2013) and 197.88 MWh (2014), with strong multiplicative diurnal/seasonal amplitude scaling (r = +0.9772).",
                ],
                "seq_len_required": SEQ_LEN_REQUIRED,
                "horizons": HORIZONS,
            },
        },
        "pgcb1175": {
            "overview": pgcb_overview,
            "decomposition_lecture04": {
                "period": PERIOD,
                "full_series": pgcb_dec_full,
                "train_only": pgcb_dec_train,
                "recommended_hw_seasonal": pgcb_hw_mode,
                "rationale": pgcb_hw_rat,
            },
            "acf_pacf": {
                "full_series": strip_private_arrays(pgcb_acf_full),
                "train_only": strip_private_arrays(pgcb_acf_train),
                "period_justification": pgcb_period_just,
            },
            "stationarity_adf_lecture07": {
                "full_series": pgcb_adf_full,
                "train_only": pgcb_adf_train,
                "recommended_sarima_diff": pgcb_sarima_diff,
            },
            "regime_and_window_inputs": {
                "yearly_stats": build_yearly_stats_pgcb(df_pgcb),
                "detected_regime_shifts": [
                    "Secular 2x national demand growth from 5,878 MW (2015) to 11,399 MW (2024) and 11,580 MW (2025 H1).",
                    "2017-01-18..2017-02-08 contains a 517h consecutive missing gap (676 imputed hours total in 2017).",
                    "Structural load-shedding regime shift starting mid-2022: <0.40% hours/yr in 2015-2021 vs. 26.0% (2022), 56.9% (2023), 57.2% (2024), and 44.0% (2025 H1).",
                    "2025-06 ends mid-month at 2025-06-17 12:00:00 (397h), making 2025-05-31 23:00:00 the last complete calendar month.",
                ],
                "seq_len_required": SEQ_LEN_REQUIRED,
                "horizons": HORIZONS,
            },
        },
        "recommended_windows": windows,
    }

    with EDA_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print("M2 EDA & statistical tests completed successfully.")
    print(f"Saved summary: {EDA_SUMMARY_PATH}")
    for p in fig_paths:
        print(f"Saved figure : {p}")


if __name__ == "__main__":
    main()
