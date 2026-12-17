"""Shared evaluation, split alignment, and IS104IU Lecture 02/07 metrics utilities.

Guarantees identical chronological Train/Val/Test windows, identical non-overlapping
rolling-origin test timestamps, zero data leakage, and unified metric definitions
across M3 (Holt-Winters, SARIMA), M4 (SparseTSF), and M5 (Evaluation & Reporting).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

SEED = 42
PERIOD = 24
SEQ_LEN = 720
HORIZONS = (24, 168)

REPO_ROOT = Path(__file__).resolve().parents[1]
EDA_SUMMARY_PATH = REPO_ROOT / "outputs" / "metrics" / "eda_summary.json"
UCI321_PARQUET = REPO_ROOT / "data" / "processed" / "uci321_hourly.parquet"
PGCB1175_PARQUET = REPO_ROOT / "data" / "processed" / "pgcb1175_hourly.parquet"

DATASET_CONFIG: dict[str, dict[str, Any]] = {
    "uci321": {
        "label": "UCI #321 (Portugal)",
        "parquet_path": UCI321_PARQUET,
        "target_col": "total_load_mwh",
        "unit": "MWh",
    },
    "pgcb1175": {
        "label": "UCI #1175 (PGCB Bangladesh)",
        "parquet_path": PGCB1175_PARQUET,
        "target_col": "demand_mw",
        "unit": "MW",
    },
}


def load_eda_summary() -> dict[str, Any]:
    with EDA_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_hourly_series(series: pd.Series, name: str) -> None:
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"{name}: index must be DatetimeIndex")
    if series.index.tz is not None:
        raise ValueError(f"{name}: DatetimeIndex must be tz-naive")
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError(f"{name}: DatetimeIndex must be strictly monotonically increasing")
    diffs = series.index[1:] - series.index[:-1]
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{name}: DatetimeIndex does not have strict 1-hour spacing")
    if int(series.isna().sum()) != 0:
        raise ValueError(f"{name}: contains NaN values")
    if (series <= 0).any():
        raise ValueError(f"{name}: target contains non-positive values")


def load_dataset_splits(dataset_name: str) -> dict[str, Any]:
    """Load dataset parquet and exact chronological Train/Val/Test slices from M2."""
    cfg = DATASET_CONFIG[dataset_name]
    eda = load_eda_summary()
    win = eda["recommended_windows"][dataset_name]

    df_raw = pd.read_parquet(cfg["parquet_path"])
    target_col = cfg["target_col"]
    validate_hourly_series(df_raw[target_col], dataset_name)

    df_window = df_raw.loc[win["analysis_start"] : win["analysis_end"]].copy()
    train_df = df_window.loc[win["train_start"] : win["train_end"]]
    val_df = df_window.loc[win["val_start"] : win["val_end"]]
    test_df = df_window.loc[win["test_start"] : win["test_end"]]

    # Verify strict chronological contiguity (zero overlap, 1-hour step)
    assert len(train_df) == win["train_hours"], f"{dataset_name}: train_hours mismatch"
    assert len(val_df) == win["val_hours"], f"{dataset_name}: val_hours mismatch"
    assert len(test_df) == win["test_hours"], f"{dataset_name}: test_hours mismatch"
    assert len(df_window) == win["total_hours"], f"{dataset_name}: total_hours mismatch"
    assert val_df.index[0] == train_df.index[-1] + pd.Timedelta(hours=1)
    assert test_df.index[0] == val_df.index[-1] + pd.Timedelta(hours=1)

    train_vals = train_df[target_col].to_numpy(dtype=np.float64)
    # Seasonal naive (s=24) in-sample MAE computed STRICTLY on Train (zero leakage)
    mase_scale_s24 = float(np.mean(np.abs(train_vals[PERIOD:] - train_vals[:-PERIOD])))

    return {
        "dataset": dataset_name,
        "label": cfg["label"],
        "target_col": target_col,
        "unit": cfg["unit"],
        "window": win,
        "df_window": df_window,
        "series_window": df_window[target_col].astype(np.float64),
        "train_series": train_df[target_col].astype(np.float64),
        "val_series": val_df[target_col].astype(np.float64),
        "test_series": test_df[target_col].astype(np.float64),
        "train_len": len(train_df),
        "val_len": len(val_df),
        "test_len": len(test_df),
        "mase_scale_s24": mase_scale_s24,
        "eda_dataset": eda[dataset_name],
    }


def get_non_overlapping_blocks(
    split_index: pd.DatetimeIndex,
    window_index: pd.DatetimeIndex,
    horizon: int,
) -> dict[str, Any]:
    """Return exact non-overlapping rolling-origin blocks within a split.

    For each block k = 0..n_blocks-1:
      - Forecast origin timestamp is split_index[k * horizon] (first predicted hour).
      - Strictly causal history ends at origin - 1h.
      - Forecast targets cover [k * horizon, (k + 1) * horizon - 1].
    """
    n_blocks = len(split_index) // horizon
    if n_blocks < 1:
        raise ValueError(f"Split length {len(split_index)} < horizon {horizon}")

    origin_timestamps = [split_index[k * horizon] for k in range(n_blocks)]
    origin_positions = [int(window_index.get_loc(ts)) for ts in origin_timestamps]
    eval_timestamps = split_index[: n_blocks * horizon]

    return {
        "horizon": int(horizon),
        "n_blocks": int(n_blocks),
        "n_points": int(n_blocks * horizon),
        "origin_timestamps": origin_timestamps,
        "origin_positions": origin_positions,
        "eval_timestamps": eval_timestamps,
        "eval_start": eval_timestamps[0].strftime("%Y-%m-%d %H:%M:%S"),
        "eval_end": eval_timestamps[-1].strftime("%Y-%m-%d %H:%M:%S"),
    }


def compute_lecture02_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mase_scale: float,
) -> dict[str, float | int]:
    """Compute IS104IU Lecture 02 forecasting accuracy metrics.

    Error convention: e_t = y_t - y_hat_t.
      - MAE (MAD) = mean(|e_t|)
      - RMSE      = sqrt(mean(e_t^2))
      - MAPE (%)  = 100 * mean(|e_t / y_t|)
      - MPE  (%)  = 100 * mean(e_t / y_t)  (>0 under-forecasting, <0 over-forecasting)
      - MASE      = MAE / mase_scale_s24   (train-only s=24 seasonal naive denominator)
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("Non-finite values encountered in metric calculation")

    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    pct_err = err / yt
    mape = float(100.0 * np.mean(np.abs(pct_err)))
    mpe = float(100.0 * np.mean(pct_err))
    mase = float(mae / mase_scale)
    bias = float(np.mean(err))

    return {
        "n_points": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "mpe": mpe,
        "mase": mase,
        "bias": bias,
    }


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute empirical coverage (PICP), mean width (MPIW), and Winkler score."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    inside = (yt >= lo) & (yt <= hi)
    width = hi - lo
    winkler = (
        width
        + (2.0 / alpha) * np.maximum(lo - yt, 0.0)
        + (2.0 / alpha) * np.maximum(yt - hi, 0.0)
    )
    return {
        "nominal_coverage": float(1.0 - alpha),
        "empirical_coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(width)),
        "winkler_score": float(np.mean(winkler)),
    }


def compute_ljung_box_diagnostics(
    residuals: np.ndarray,
    lags: tuple[int, ...] = (12, 24, 48),
    model_df: int = 0,
) -> dict[str, Any]:
    """Compute Ljung-Box Q tests and residual autocorrelation summary."""
    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    valid_lags = [int(k) for k in lags if k > model_df and k < len(r) // 2]
    lb_df = acorr_ljungbox(r, lags=valid_lags, model_df=model_df, return_df=True)

    tests: dict[str, dict[str, Any]] = {}
    for k in valid_lags:
        stat = float(lb_df.loc[k, "lb_stat"])
        pval = float(lb_df.loc[k, "lb_pvalue"])
        tests[str(k)] = {
            "lag": int(k),
            "df": int(k - model_df),
            "lb_stat": stat,
            "lb_pvalue": pval,
            "passes_white_noise_0_05": bool(pval > 0.05),
        }

    max_acf_lag = min(168, len(r) - 2)
    acf_vals = acf(r, nlags=max_acf_lag, fft=True)
    key_acf = {
        str(k): float(acf_vals[k])
        for k in (1, 2, 12, 24, 48, 168)
        if k <= max_acf_lag
    }

    return {
        "n_obs": int(len(r)),
        "model_df": int(model_df),
        "resid_mean": float(np.mean(r)),
        "resid_std": float(np.std(r, ddof=1)),
        "ci_95_bound": float(1.96 / np.sqrt(len(r))),
        "key_acf": key_acf,
        "ljung_box": tests,
    }


def compute_seasonal_naive_predictions(
    window_values: np.ndarray,
    origin_positions: list[int],
    horizon: int,
    period: int = PERIOD,
) -> np.ndarray:
    """Seasonal naive (s=24) benchmark: repeat last observed 24h cycle before origin."""
    blocks = []
    for pos in origin_positions:
        last_cycle = window_values[pos - period : pos]
        reps = int(np.ceil(horizon / period))
        blocks.append(np.tile(last_cycle, reps)[:horizon])
    return np.concatenate(blocks)
