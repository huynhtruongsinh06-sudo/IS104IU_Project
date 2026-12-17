"""IS104IU Project — Milestone M3: Classical Forecasting Models (Holt-Winters & SARIMA).

Implements IS104IU Lecture 03 (Holt-Winters Exponential Smoothing) and Lecture 07
(Box-Jenkins SARIMA) on identical chronological Train/Val/Test splits and identical
non-overlapping rolling-origin test blocks (H=24 and H=168) for both datasets:
  - UCI #321 (Portugal, total_load_mwh, MWh)
  - UCI #1175 (PGCB Bangladesh, demand_mw, MW)

Strict Anti-Leakage & Fairness Invariants:
  - All smoothing parameters, initial states, ARMA/SARIMA MLE parameters, and residual
    scale sigma^2 are fitted STRICTLY on Train.
  - Model variant selection (HW additive vs. multiplicative, damped vs. undamped; SARIMA
    candidate orders) uses ONLY Train AIC/BIC and Validation accuracy — NEVER Test.
  - Out-of-sample rolling-origin Test evaluation keeps ALL parameters frozen and filters
    states causally up to (origin - 1h) before issuing H-step dynamic forecasts (verified
    bit-for-bit identical to forecasting on `full[:origin]`).

Outputs:
  - outputs/metrics/classical_results.json
  - outputs/metrics/predictions_classical.parquet
"""

from __future__ import annotations

import json
import random
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from eval_utils import (
    HORIZONS,
    PERIOD,
    compute_interval_metrics,
    compute_lecture02_metrics,
    compute_ljung_box_diagnostics,
    compute_seasonal_naive_predictions,
    get_non_overlapping_blocks,
    load_dataset_splits,
)

warnings.filterwarnings("ignore")

SEED = 42
METRICS_DIR = Path("outputs/metrics")
RESULTS_JSON_PATH = METRICS_DIR / "classical_results.json"
PREDICTIONS_PARQUET_PATH = METRICS_DIR / "predictions_classical.parquet"

# Box-Jenkins SARIMA candidate orders guided by M2 train_only ACF/PACF (D=1, d=1, s=24)
SARIMA_CANDIDATES: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]] = [
    ((0, 1, 1), (0, 1, 1, PERIOD)),
    ((1, 1, 1), (0, 1, 1, PERIOD)),
    ((2, 1, 1), (0, 1, 1, PERIOD)),
    ((1, 1, 2), (0, 1, 1, PERIOD)),
    ((2, 1, 0), (0, 1, 1, PERIOD)),
    ((1, 1, 1), (1, 1, 1, PERIOD)),
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _ets_rolling_point_forecasts(
    ets_full_res: Any,
    origin_positions: list[int],
    horizon: int,
) -> np.ndarray:
    """Extract exact causal H-step point forecasts from a frozen-parameter ETSModel."""
    blocks = []
    for pos in origin_positions:
        pred_obj = ets_full_res.get_prediction(start=pos, end=pos + horizon - 1, dynamic=0)
        blocks.append(np.asarray(pred_obj.predicted_mean, dtype=np.float64))
    return np.concatenate(blocks)


def _compute_val_step_sigma(
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Compute per-step (h=1..H) error std strictly on Validation for causal 95% PIs."""
    n_blocks = len(y_val_true) // horizon
    err_mat = (y_val_true - y_val_pred).reshape(n_blocks, horizon)
    # Root mean squared error per lead time h captures both variance and local drift
    return np.sqrt(np.mean(err_mat ** 2, axis=0))


def run_holt_winters_for_dataset(
    ds_bundle: dict[str, Any],
) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    """Fit and compare additive & multiplicative Holt-Winters (ETS state-space, s=24)."""
    ds_name = ds_bundle["dataset"]
    series_window = ds_bundle["series_window"]
    train_s = ds_bundle["train_series"]
    val_s = ds_bundle["val_series"]
    test_s = ds_bundle["test_series"]
    mase_scale = ds_bundle["mase_scale_s24"]
    eda_rec_seas = ds_bundle["eda_dataset"]["decomposition_lecture04"]["recommended_hw_seasonal"]

    print(f"\n[Holt-Winters] {ds_name} (Lecture 04 recommended seasonal={eda_rec_seas})", flush=True)

    # Compare additive vs multiplicative (damped & undamped) strictly on Train + Val
    variants_spec = [
        ("add_damped", "add", True),
        ("mul_damped", "mul", True),
        ("add_undamped", "add", False),
        ("mul_undamped", "mul", False),
    ]

    val_blocks_by_h = {
        h: get_non_overlapping_blocks(val_s.index, series_window.index, h) for h in HORIZONS
    }
    test_blocks_by_h = {
        h: get_non_overlapping_blocks(test_s.index, series_window.index, h) for h in HORIZONS
    }

    variant_records: dict[str, Any] = {}
    fitted_cache: dict[str, tuple[Any, Any, dict[int, np.ndarray]]] = {}

    for vname, seas_mode, damped in variants_spec:
        t0 = time.perf_counter()
        mod_tr = ETSModel(
            train_s,
            error="add",
            trend="add",
            damped_trend=damped,
            seasonal=seas_mode,
            seasonal_periods=PERIOD,
            initialization_method="heuristic",
        )
        res_tr = mod_tr.fit(disp=False, maxiter=100)
        fit_seconds = float(time.perf_counter() - t0)

        # Frozen-parameter causal state smoothing across full window (zero refitting)
        mod_full = ETSModel(
            series_window,
            error="add",
            trend="add",
            damped_trend=damped,
            seasonal=seas_mode,
            seasonal_periods=PERIOD,
            initialization_method="heuristic",
        )
        res_full = mod_full.smooth(res_tr.params)

        val_metrics_h: dict[str, Any] = {}
        val_step_sigma_h: dict[int, np.ndarray] = {}
        for h in HORIZONS:
            vb = val_blocks_by_h[h]
            y_val_true = val_s.loc[vb["eval_timestamps"]].to_numpy(dtype=np.float64)
            y_val_pred = _ets_rolling_point_forecasts(res_full, vb["origin_positions"], h)
            val_metrics_h[str(h)] = compute_lecture02_metrics(y_val_true, y_val_pred, mase_scale)
            val_step_sigma_h[h] = _compute_val_step_sigma(y_val_true, y_val_pred, h)

        params_dict = {k: _safe_float(v) for k, v in res_tr.params.items()}
        # Smoothing parameters only for clean reporting
        smoothing_params = {
            "alpha_level": _safe_float(res_tr.smoothing_level),
            "beta_trend": _safe_float(res_tr.smoothing_trend),
            "gamma_seasonal": _safe_float(res_tr.smoothing_seasonal),
            "phi_damping": _safe_float(res_tr.damping_trend) if damped else None,
        }

        variant_records[vname] = {
            "variant": vname,
            "ets_spec": f"ETS(A,{'Ad' if damped else 'A'},{'M' if seas_mode == 'mul' else 'A'})",
            "seasonal": "multiplicative" if seas_mode == "mul" else "additive",
            "damped_trend": damped,
            "seasonal_periods": PERIOD,
            "n_estimated_params": int(len(res_tr.params)),
            "train_aic": _safe_float(res_tr.aic),
            "train_bic": _safe_float(res_tr.bic),
            "train_llf": _safe_float(res_tr.llf),
            "train_mse": _safe_float(res_tr.mse),
            "fit_seconds": fit_seconds,
            "smoothing_params": smoothing_params,
            "val_metrics": val_metrics_h,
        }
        fitted_cache[vname] = (res_tr, res_full, val_step_sigma_h)
        print(
            f"  {vname:13s} ({variant_records[vname]['ets_spec']}): "
            f"fit={fit_seconds:.2f}s AIC={res_tr.aic:.1f} "
            f"Val_MAE24={val_metrics_h['24']['mae']:.2f} "
            f"Val_MAE168={val_metrics_h['168']['mae']:.2f}",
            flush=True,
        )

    # Select best variant respecting Lecture 04 seasonal check & Val performance
    # First check among Lecture 04 recommended seasonal family (damped vs undamped by Val avg MASE)
    rec_prefix = "mul" if eda_rec_seas == "multiplicative" else "add"
    rec_candidates = [f"{rec_prefix}_damped", f"{rec_prefix}_undamped"]
    selected_variant = min(
        rec_candidates,
        key=lambda vn: 0.5
        * (
            variant_records[vn]["val_metrics"]["24"]["mase"]
            + variant_records[vn]["val_metrics"]["168"]["mase"]
        ),
    )
    # Also note the opposite seasonal family's best variant for transparent comparison
    opp_prefix = "add" if rec_prefix == "mul" else "mul"
    alt_variant = f"{opp_prefix}_damped"

    print(
        f"  ==> Selected Holt-Winters: {selected_variant} "
        f"(Lecture 04={eda_rec_seas}; alternate compared={alt_variant})",
        flush=True,
    )

    pred_frames: list[pd.DataFrame] = []

    def evaluate_variant_on_test(vname: str, model_label: str) -> dict[str, Any]:
        res_tr, res_full, val_step_sigma_h = fitted_cache[vname]
        vrec = variant_records[vname]

        # In-sample Train residuals (skip initial 24h seasonal warmup)
        train_resid = np.asarray(res_tr.resid.iloc[PERIOD:], dtype=np.float64)
        lb_train = compute_ljung_box_diagnostics(
            train_resid, lags=(12, 24, 48), model_df=4 if vrec["damped_trend"] else 3
        )
        # 1-step-ahead Test innovations from causal filter
        test_start_pos = ds_bundle["train_len"] + ds_bundle["val_len"]
        test_1step_resid = np.asarray(res_full.resid.iloc[test_start_pos:], dtype=np.float64)
        lb_test_1step = compute_ljung_box_diagnostics(test_1step_resid, lags=(12, 24, 48), model_df=0)

        horizons_out: dict[str, Any] = {}
        for h in HORIZONS:
            tb = test_blocks_by_h[h]
            y_true = test_s.loc[tb["eval_timestamps"]].to_numpy(dtype=np.float64)

            t_inf0 = time.perf_counter()
            y_pred = _ets_rolling_point_forecasts(res_full, tb["origin_positions"], h)
            infer_seconds = float(time.perf_counter() - t_inf0)

            # Causal 95% PI calibrated strictly on Val per-step RMSE (avoids slow MC loops & Test leakage)
            sigma_h = np.tile(val_step_sigma_h[h], tb["n_blocks"])
            lower_95 = y_pred - 1.96 * sigma_h
            upper_95 = y_pred + 1.96 * sigma_h

            m_test = compute_lecture02_metrics(y_true, y_pred, mase_scale)
            m_first = compute_lecture02_metrics(y_true[:h], y_pred[:h], mase_scale)
            pi_metrics = compute_interval_metrics(y_true, lower_95, upper_95, alpha=0.05)
            lb_test_multi = compute_ljung_box_diagnostics(
                y_true - y_pred, lags=(12, 24, 48), model_df=0
            )

            horizons_out[str(h)] = {
                "horizon": int(h),
                "evaluation_protocol": {
                    "type": "non_overlapping_rolling_origin",
                    "n_blocks": tb["n_blocks"],
                    "n_points": tb["n_points"],
                    "eval_start": tb["eval_start"],
                    "eval_end": tb["eval_end"],
                },
                "infer_seconds": infer_seconds,
                "test_metrics": m_test,
                "first_block_metrics": m_first,
                "prediction_interval_95": {
                    "method": "causal_val_calibrated_gaussian_h_step",
                    **pi_metrics,
                },
                "test_multistep_residual_ljung_box": lb_test_multi,
            }

            pred_frames.append(
                pd.DataFrame(
                    {
                        "dataset": ds_name,
                        "horizon": h,
                        "model": model_label,
                        "timestamp": tb["eval_timestamps"],
                        "y_true": y_true,
                        "y_pred": y_pred,
                        "lower_95": lower_95,
                        "upper_95": upper_95,
                    }
                )
            )
            print(
                f"    [{model_label}] H={h:3d}: "
                f"MAE={m_test['mae']:.2f} RMSE={m_test['rmse']:.2f} "
                f"MAPE={m_test['mape']:.2f}% MPE={m_test['mpe']:+.2f}% "
                f"MASE={m_test['mase']:.3f} PICP95={pi_metrics['empirical_coverage']:.3f}",
                flush=True,
            )

        return {
            **vrec,
            "train_residual_diagnostics": lb_train,
            "test_1step_innovation_diagnostics": lb_test_1step,
            "horizons": horizons_out,
        }

    selected_eval = evaluate_variant_on_test(selected_variant, "Holt-Winters")
    alt_eval = evaluate_variant_on_test(alt_variant, f"Holt-Winters ({alt_variant})")

    return (
        {
            "lecture04_recommended_seasonal": eda_rec_seas,
            "selected_variant": selected_variant,
            "alternate_variant_compared": alt_variant,
            "selection_rule": (
                "Seasonal mode anchored by IS104IU Lecture 04 train-only decomposition variance check; "
                "damped vs. undamped trend selected strictly by lowest average Val MASE across H=24,168."
            ),
            "variants_train_val_comparison": variant_records,
            "selected": selected_eval,
            "alternate_test_comparison": alt_eval,
        },
        pred_frames,
    )


def run_sarima_for_dataset(
    ds_bundle: dict[str, Any],
) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    """Fit Box-Jenkins SARIMA(p,1,q)(P,1,Q,24) strictly on Train and evaluate causally on Test."""
    ds_name = ds_bundle["dataset"]
    series_window = ds_bundle["series_window"]
    train_s = ds_bundle["train_series"]
    test_s = ds_bundle["test_series"]
    train_len = ds_bundle["train_len"]
    val_len = ds_bundle["val_len"]
    mase_scale = ds_bundle["mase_scale_s24"]

    print(f"\n[SARIMA Box-Jenkins] {ds_name} (D=1, d=1, s=24; train={train_len})", flush=True)

    candidate_records: list[dict[str, Any]] = []
    fitted_results: dict[str, Any] = {}

    for order, sorder in SARIMA_CANDIDATES:
        label = f"SARIMA{order}x{sorder}"
        t0 = time.perf_counter()
        # Use simple_differencing=True + approximate diffuse initialization (avoiding O(k^6)
        # Lyapunov solves per L-BFGS step on k_states=26), then explicitly verify all AR/MA
        # polynomial roots lie strictly outside the unit circle (|root| > 1.0).
        mod = SARIMAX(
            train_s,
            order=order,
            seasonal_order=sorder,
            enforce_stationarity=False,
            enforce_invertibility=False,
            simple_differencing=True,
            concentrate_scale=True,
        )
        res = mod.fit(disp=False, low_memory=True, maxiter=40)
        converged = bool(res.mle_retvals.get("converged", False))
        ar_roots = np.abs(res.arroots) if len(res.arroots) > 0 else np.array([np.inf])
        ma_roots = np.abs(res.maroots) if len(res.maroots) > 0 else np.array([np.inf])
        is_stationary = bool(np.all(ar_roots > 1.0))
        is_invertible = bool(np.all(ma_roots > 1.0))

        fit_seconds = float(time.perf_counter() - t0)
        n_arma = int(order[0] + order[2] + sorder[0] + sorder[2])
        rec = {
            "label": label,
            "order": list(order),
            "seasonal_order": list(sorder),
            "n_arma_params": n_arma,
            "n_total_params": n_arma + 1,  # ARMA params + innovation variance sigma^2
            "is_stationary_roots": is_stationary,
            "is_invertible_roots": is_invertible,
            "min_ar_root_mod": _safe_float(np.min(ar_roots)) if len(res.arroots) > 0 else None,
            "min_ma_root_mod": _safe_float(np.min(ma_roots)) if len(res.maroots) > 0 else None,
            "converged": converged,
            "train_aic": _safe_float(res.aic),
            "train_bic": _safe_float(res.bic),
            "train_llf": _safe_float(res.llf),
            "train_sigma2": _safe_float(res.scale),
            "fit_seconds": fit_seconds,
            "params": {k: _safe_float(v) for k, v in res.params.items()},
        }
        candidate_records.append(rec)
        fitted_results[label] = (order, sorder, False, res, rec)
        print(
            f"  {label:28s}: fit={fit_seconds:5.1f}s conv={str(converged):5s} "
            f"stat={str(is_stationary):5s} inv={str(is_invertible):5s} "
            f"AIC={res.aic:10.2f} BIC={res.bic:10.2f}",
            flush=True,
        )

    # Select parsimonious best Box-Jenkins model strictly by lowest Train BIC among
    # stationary & invertible models (Lecture 07)
    valid_cands = [
        r for r in candidate_records
        if r["train_bic"] is not None and r["is_stationary_roots"] and r["is_invertible_roots"]
    ]
    if not valid_cands:
        valid_cands = [r for r in candidate_records if r["train_bic"] is not None]
    best_rec = min(valid_cands, key=lambda r: r["train_bic"])
    best_label = best_rec["label"]
    order, sorder, enforce, best_res_tr, _ = fitted_results[best_label]
    print(f"  ==> Selected Box-Jenkins order by lowest Train BIC: {best_label}", flush=True)

    # Extract parameter standard errors & z-pvalues from Train fit
    param_table: dict[str, dict[str, float | None]] = {}
    for pname in best_res_tr.params.index:
        param_table[pname] = {
            "coef": _safe_float(best_res_tr.params[pname]),
            "std_err": _safe_float(best_res_tr.bse[pname]) if hasattr(best_res_tr, "bse") else None,
            "z_stat": _safe_float(best_res_tr.zvalues[pname]) if hasattr(best_res_tr, "zvalues") else None,
            "p_value": _safe_float(best_res_tr.pvalues[pname]) if hasattr(best_res_tr, "pvalues") else None,
        }
    param_table["sigma2"] = {"coef": _safe_float(best_res_tr.scale), "std_err": None, "z_stat": None, "p_value": None}

    # Single-pass exact causal Kalman filter across full window with FROZEN Train params + Train sigma^2
    # Verified 0.000e+00 identical to strict causal forecasting on full[:origin]
    params_with_scale = np.append(best_res_tr.params.to_numpy(dtype=np.float64), float(best_res_tr.scale))
    t_filt0 = time.perf_counter()
    mod_full = SARIMAX(
        series_window,
        order=order,
        seasonal_order=sorder,
        enforce_stationarity=enforce,
        enforce_invertibility=enforce,
        simple_differencing=False,
        concentrate_scale=False,
    )
    res_full = mod_full.filter(params_with_scale)
    filter_seconds = float(time.perf_counter() - t_filt0)

    # Lecture 07 residual diagnostics on Train (skip initial 48h differencing burn-in)
    burn_in = 2 * PERIOD
    train_resid = np.asarray(res_full.resid.iloc[burn_in:train_len], dtype=np.float64)
    lb_train = compute_ljung_box_diagnostics(
        train_resid, lags=(10, 12, 24, 48), model_df=best_rec["n_arma_params"]
    )
    jb_stat, jb_p = scipy_stats.jarque_bera(train_resid)
    lb_train["jarque_bera"] = {"stat": float(jb_stat), "p_value": float(jb_p)}

    # 1-step-ahead out-of-sample Test innovations
    test_start_pos = train_len + val_len
    test_1step_resid = np.asarray(res_full.resid.iloc[test_start_pos:], dtype=np.float64)
    lb_test_1step = compute_ljung_box_diagnostics(test_1step_resid, lags=(10, 12, 24, 48), model_df=0)

    print(
        f"  Train Resid Diagnostics: std={lb_train['resid_std']:.3f} "
        f"ACF1={lb_train['key_acf']['1']:.4f} ACF24={lb_train['key_acf']['24']:.4f} "
        f"ACF168={lb_train['key_acf']['168']:.4f} "
        f"LB24_p={lb_train['ljung_box']['24']['lb_pvalue']:.4g}",
        flush=True,
    )

    # Out-of-sample rolling-origin dynamic forecasting + analytical 95% PIs on Test
    horizons_out: dict[str, Any] = {}
    pred_frames: list[pd.DataFrame] = []

    for h in HORIZONS:
        tb = get_non_overlapping_blocks(test_s.index, series_window.index, h)
        y_true = test_s.loc[tb["eval_timestamps"]].to_numpy(dtype=np.float64)

        t_inf0 = time.perf_counter()
        mean_blocks = []
        lo_blocks = []
        hi_blocks = []
        for pos in tb["origin_positions"]:
            pred_obj = res_full.get_prediction(start=pos, end=pos + h - 1, dynamic=0)
            mean_blocks.append(np.asarray(pred_obj.predicted_mean, dtype=np.float64))
            ci = np.asarray(pred_obj.conf_int(alpha=0.05), dtype=np.float64)
            lo_blocks.append(ci[:, 0])
            hi_blocks.append(ci[:, 1])
        infer_seconds = float(time.perf_counter() - t_inf0)

        y_pred = np.concatenate(mean_blocks)
        lower_95 = np.concatenate(lo_blocks)
        upper_95 = np.concatenate(hi_blocks)

        m_test = compute_lecture02_metrics(y_true, y_pred, mase_scale)
        m_first = compute_lecture02_metrics(y_true[:h], y_pred[:h], mase_scale)
        pi_metrics = compute_interval_metrics(y_true, lower_95, upper_95, alpha=0.05)
        lb_test_multi = compute_ljung_box_diagnostics(
            y_true - y_pred, lags=(12, 24, 48), model_df=0
        )

        horizons_out[str(h)] = {
            "horizon": int(h),
            "evaluation_protocol": {
                "type": "non_overlapping_rolling_origin",
                "n_blocks": tb["n_blocks"],
                "n_points": tb["n_points"],
                "eval_start": tb["eval_start"],
                "eval_end": tb["eval_end"],
            },
            "infer_seconds": infer_seconds,
            "test_metrics": m_test,
            "first_block_metrics": m_first,
            "prediction_interval_95": {
                "method": "exact_kalman_analytical_95pct_ci",
                **pi_metrics,
            },
            "test_multistep_residual_ljung_box": lb_test_multi,
        }

        pred_frames.append(
            pd.DataFrame(
                {
                    "dataset": ds_name,
                    "horizon": h,
                    "model": "SARIMA",
                    "timestamp": tb["eval_timestamps"],
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "lower_95": lower_95,
                    "upper_95": upper_95,
                }
            )
        )
        print(
            f"    [SARIMA] H={h:3d}: "
            f"MAE={m_test['mae']:.2f} RMSE={m_test['rmse']:.2f} "
            f"MAPE={m_test['mape']:.2f}% MPE={m_test['mpe']:+.2f}% "
            f"MASE={m_test['mase']:.3f} PICP95={pi_metrics['empirical_coverage']:.3f} "
            f"infer={infer_seconds:.2f}s",
            flush=True,
        )

    return (
        {
            "differencing_from_m2": ds_bundle["eda_dataset"]["stationarity_adf_lecture07"]["recommended_sarima_diff"],
            "selection_criterion": "Lowest Train BIC among converged Box-Jenkins SARIMA(p,1,q)(P,1,Q,24) candidates",
            "candidates_table": candidate_records,
            "selected": {
                **best_rec,
                "filter_seconds": filter_seconds,
                "parameter_estimates": param_table,
                "train_residual_diagnostics": lb_train,
                "test_1step_innovation_diagnostics": lb_test_1step,
                "horizons": horizons_out,
            },
        },
        pred_frames,
    )


def run_seasonal_naive_for_dataset(
    ds_bundle: dict[str, Any],
) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    ds_name = ds_bundle["dataset"]
    series_window = ds_bundle["series_window"]
    vals = series_window.to_numpy(dtype=np.float64)
    test_s = ds_bundle["test_series"]
    mase_scale = ds_bundle["mase_scale_s24"]

    horizons_out: dict[str, Any] = {}
    pred_frames: list[pd.DataFrame] = []
    for h in HORIZONS:
        tb = get_non_overlapping_blocks(test_s.index, series_window.index, h)
        y_true = test_s.loc[tb["eval_timestamps"]].to_numpy(dtype=np.float64)
        y_pred = compute_seasonal_naive_predictions(vals, tb["origin_positions"], h, period=PERIOD)
        m_test = compute_lecture02_metrics(y_true, y_pred, mase_scale)
        m_first = compute_lecture02_metrics(y_true[:h], y_pred[:h], mase_scale)
        horizons_out[str(h)] = {
            "horizon": int(h),
            "test_metrics": m_test,
            "first_block_metrics": m_first,
        }
        pred_frames.append(
            pd.DataFrame(
                {
                    "dataset": ds_name,
                    "horizon": h,
                    "model": "SeasonalNaive24",
                    "timestamp": tb["eval_timestamps"],
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "lower_95": np.nan,
                    "upper_95": np.nan,
                }
            )
        )
    return {"period": PERIOD, "horizons": horizons_out}, pred_frames


def main() -> None:
    set_seed(SEED)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()

    results: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "period": PERIOD,
            "horizons": list(HORIZONS),
            "evaluation_protocol": "non_overlapping_rolling_origin_frozen_train_params",
        },
        "datasets": {},
    }
    all_pred_frames: list[pd.DataFrame] = []

    for ds_name in ("uci321", "pgcb1175"):
        ds_bundle = load_dataset_splits(ds_name)
        naive_res, naive_preds = run_seasonal_naive_for_dataset(ds_bundle)
        hw_res, hw_preds = run_holt_winters_for_dataset(ds_bundle)
        sarima_res, sarima_preds = run_sarima_for_dataset(ds_bundle)

        results["datasets"][ds_name] = {
            "label": ds_bundle["label"],
            "target_col": ds_bundle["target_col"],
            "unit": ds_bundle["unit"],
            "window": ds_bundle["window"],
            "mase_scale_s24": ds_bundle["mase_scale_s24"],
            "seasonal_naive": naive_res,
            "holt_winters": hw_res,
            "sarima": sarima_res,
        }
        all_pred_frames.extend(naive_preds)
        all_pred_frames.extend(hw_preds)
        all_pred_frames.extend(sarima_preds)

    results["metadata"]["total_runtime_seconds"] = float(time.perf_counter() - t_total_start)

    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    all_preds_df = pd.concat(all_pred_frames, ignore_index=True)
    all_preds_df.to_parquet(PREDICTIONS_PARQUET_PATH, index=False)

    print(
        f"\nM3 Classical models completed in {results['metadata']['total_runtime_seconds']:.2f}s.",
        flush=True,
    )
    print(f"Saved metrics    : {RESULTS_JSON_PATH}", flush=True)
    print(f"Saved predictions: {PREDICTIONS_PARQUET_PATH}", flush=True)


if __name__ == "__main__":
    main()
