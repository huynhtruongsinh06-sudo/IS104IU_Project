"""IS104IU Project — Milestone M4: SOTA AI Model (SparseTSF, ICML 2024 Oral / TPAMI 2026).

Trains and evaluates PyTorch SparseTSF (`period_len=24`, `seq_len=720`, `<1k` trainable
parameters) across 5 deterministic random seeds (`42, 43, 44, 45, 46`) on both electricity
datasets (UCI #321 Portugal, UCI #1175 PGCB Bangladesh) for horizons H=24 and H=168.

Strict Anti-Leakage & Fairness Invariants:
  - StandardScaler (mean, std) fitted STRICTLY on Train.
  - Training sliding windows lie 100% inside Train.
  - Early stopping & checkpoint selection use ONLY Validation loss.
  - Test evaluation uses the EXACT same non-overlapping rolling-origin timestamps as
    M3 classical models (`eval_utils.get_non_overlapping_blocks`).
  - For the first test origin, the 720-hour lookback comes chronologically from the final
    720 hours of Val (matching M2 `eda_summary.json` lookback_note).

Outputs:
  - outputs/metrics/sparsetsf_results.json
  - outputs/metrics/predictions_sparsetsf.parquet
"""

from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from eval_utils import (
    HORIZONS,
    PERIOD,
    SEQ_LEN,
    compute_lecture02_metrics,
    compute_ljung_box_diagnostics,
    get_non_overlapping_blocks,
    load_dataset_splits,
)
from sparsetsf import SparseTSF, count_parameters

SEED = 42
SEEDS = [42, 43, 44, 45, 46]

BATCH_SIZE = 256
LEARNING_RATE = 0.02
WEIGHT_DECAY = 0.0
MAX_EPOCHS = 40
PATIENCE = 7

METRICS_DIR = Path("outputs/metrics")
RESULTS_JSON_PATH = METRICS_DIR / "sparsetsf_results.json"
PREDICTIONS_PARQUET_PATH = METRICS_DIR / "predictions_sparsetsf.parquet"


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def build_sliding_windows(
    scaled_values: np.ndarray,
    start_target_idx: int,
    end_target_idx: int,
    seq_len: int,
    pred_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal sliding windows whose targets lie strictly in [start_target_idx, end_target_idx)."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    first_origin = max(start_target_idx, seq_len)
    last_origin = end_target_idx - pred_len
    if last_origin < first_origin:
        raise ValueError(
            f"Not enough points for windows: first_origin={first_origin}, last_origin={last_origin}"
        )
    for t0 in range(first_origin, last_origin + 1):
        xs.append(scaled_values[t0 - seq_len : t0])
        ys.append(scaled_values[t0 : t0 + pred_len])
    x_arr = np.asarray(xs, dtype=np.float32)[:, :, np.newaxis]  # [N, seq_len, 1]
    y_arr = np.asarray(ys, dtype=np.float32)[:, :, np.newaxis]  # [N, pred_len, 1]
    return x_arr, y_arr


def build_origin_inputs(
    scaled_values: np.ndarray,
    origin_positions: list[int],
    seq_len: int,
) -> np.ndarray:
    """Extract causal lookback windows [pos - seq_len : pos] for exact test origins."""
    xs = []
    for pos in origin_positions:
        if pos < seq_len:
            raise ValueError(f"Origin position {pos} < seq_len {seq_len}")
        xs.append(scaled_values[pos - seq_len : pos])
    return np.asarray(xs, dtype=np.float32)[:, :, np.newaxis]


def train_single_seed(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    horizon: int,
    seed: int,
    mean_train: float,
    std_train: float,
) -> dict[str, Any]:
    """Train SparseTSF for a single deterministic seed and return test predictions + metadata."""
    set_deterministic_seed(seed)
    device = torch.device("cpu")

    model = SparseTSF(
        seq_len=SEQ_LEN,
        pred_len=horizon,
        enc_in=1,
        period_len=PERIOD,
        model_type="linear",
    ).to(device)
    param_info = count_parameters(model)
    assert param_info["trainable_params"] < 1000, (
        f"SparseTSF exceeded 1k param budget: {param_info['trainable_params']}"
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen,
        drop_last=False,
    )

    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_test_t = torch.from_numpy(x_test).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-4
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.shape[0]
            n_seen += bx.shape[0]
        scheduler.step()

        train_loss = running_loss / max(n_seen, 1)
        train_losses.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val_t)
            val_loss = float(criterion(val_pred, y_val_t).item())
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break
    train_seconds = float(time.perf_counter() - t_train_start)

    model.load_state_dict(best_state)
    model.eval()

    t_inf_start = time.perf_counter()
    with torch.no_grad():
        y_test_scaled = model(x_test_t).cpu().numpy()  # [n_blocks, H, 1]
    infer_seconds = float(time.perf_counter() - t_inf_start)

    y_test_pred = (y_test_scaled[:, :, 0] * std_train + mean_train).reshape(-1).astype(np.float64)

    conv_weights = model.conv1d.weight.detach().cpu().numpy().reshape(-1).astype(float).tolist()
    linear_weights = model.linear.weight.detach().cpu().numpy().astype(float).tolist()

    return {
        "seed": int(seed),
        "param_info": param_info,
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(train_losses)),
        "best_val_mse_scaled": float(best_val_loss),
        "final_train_mse_scaled": float(train_losses[best_epoch - 1]),
        "train_seconds": train_seconds,
        "infer_seconds": infer_seconds,
        "y_test_pred": y_test_pred,
        "conv1d_weights": conv_weights,
        "linear_weights": linear_weights,
    }


def aggregate_seed_metrics(seed_metrics: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(m[k]) for m in seed_metrics], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return agg


def run_dataset_horizon(ds_bundle: dict[str, Any], horizon: int) -> tuple[dict[str, Any], pd.DataFrame]:
    ds_name = ds_bundle["dataset"]
    series_window = ds_bundle["series_window"]
    vals = series_window.to_numpy(dtype=np.float64)
    train_len = ds_bundle["train_len"]
    val_len = ds_bundle["val_len"]
    mase_scale = ds_bundle["mase_scale_s24"]

    # Fit StandardScaler STRICTLY on Train
    train_vals = vals[:train_len]
    mean_train = float(np.mean(train_vals))
    std_train = float(np.std(train_vals, ddof=0))
    scaled_vals = (vals - mean_train) / std_train

    # Build strict chronological Train and Val sliding windows
    x_train, y_train = build_sliding_windows(
        scaled_vals, start_target_idx=SEQ_LEN, end_target_idx=train_len, seq_len=SEQ_LEN, pred_len=horizon
    )
    x_val, y_val = build_sliding_windows(
        scaled_vals,
        start_target_idx=train_len,
        end_target_idx=train_len + val_len,
        seq_len=SEQ_LEN,
        pred_len=horizon,
    )

    # Identical non-overlapping Test blocks shared with M3 classical models
    test_blocks = get_non_overlapping_blocks(
        ds_bundle["test_series"].index, series_window.index, horizon
    )
    x_test = build_origin_inputs(scaled_vals, test_blocks["origin_positions"], SEQ_LEN)
    y_test_true = ds_bundle["test_series"].loc[test_blocks["eval_timestamps"]].to_numpy(dtype=np.float64)

    print(
        f"\n[SparseTSF] {ds_name} | H={horizon} | "
        f"train_win={len(x_train)}, val_win={len(x_val)}, test_blocks={test_blocks['n_blocks']} "
        f"({test_blocks['n_points']} pts)"
    )

    seed_runs: list[dict[str, Any]] = []
    all_seed_preds: list[np.ndarray] = []
    all_conv_w: list[np.ndarray] = []
    all_lin_w: list[np.ndarray] = []

    for seed in SEEDS:
        run = train_single_seed(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            horizon=horizon,
            seed=seed,
            mean_train=mean_train,
            std_train=std_train,
        )
        m_test = compute_lecture02_metrics(y_test_true, run["y_test_pred"], mase_scale)
        m_first = compute_lecture02_metrics(
            y_test_true[:horizon], run["y_test_pred"][:horizon], mase_scale
        )
        all_seed_preds.append(run["y_test_pred"])
        all_conv_w.append(np.asarray(run["conv1d_weights"], dtype=np.float64))
        all_lin_w.append(np.asarray(run["linear_weights"], dtype=np.float64))

        seed_record = {
            "seed": run["seed"],
            "best_epoch": run["best_epoch"],
            "epochs_ran": run["epochs_ran"],
            "best_val_mse_scaled": run["best_val_mse_scaled"],
            "final_train_mse_scaled": run["final_train_mse_scaled"],
            "train_seconds": run["train_seconds"],
            "infer_seconds": run["infer_seconds"],
            "test_metrics": m_test,
            "first_block_metrics": m_first,
        }
        seed_runs.append(seed_record)
        print(
            f"  seed={seed}: ep={run['best_epoch']:2d}/{run['epochs_ran']:2d} "
            f"t={run['train_seconds']:.2f}s | "
            f"MAE={m_test['mae']:.2f} RMSE={m_test['rmse']:.2f} "
            f"MAPE={m_test['mape']:.2f}% MPE={m_test['mpe']:+.2f}% MASE={m_test['mase']:.3f}"
        )

    pred_matrix = np.vstack(all_seed_preds)  # [5, n_points]
    pred_mean = np.mean(pred_matrix, axis=0)
    pred_std = np.std(pred_matrix, axis=0, ddof=1)
    pred_seed42 = pred_matrix[0]

    # Seed-level mean ± std across the 5 independent runs (primary ICML 2024 reporting)
    flat_seed_metrics = [
        {
            **r["test_metrics"],
            "train_seconds": r["train_seconds"],
            "infer_seconds": r["infer_seconds"],
        }
        for r in seed_runs
    ]
    summary_5seed = aggregate_seed_metrics(
        flat_seed_metrics,
        ("mae", "rmse", "mape", "mpe", "mase", "bias", "train_seconds", "infer_seconds"),
    )

    # Also evaluate 5-seed ensemble average prediction and Ljung-Box on test residuals
    ensemble_metrics = compute_lecture02_metrics(y_test_true, pred_mean, mase_scale)
    ensemble_first_block = compute_lecture02_metrics(
        y_test_true[:horizon], pred_mean[:horizon], mase_scale
    )
    lb_seed42 = compute_ljung_box_diagnostics(y_test_true - pred_seed42, lags=(12, 24, 48), model_df=0)
    lb_ensemble = compute_ljung_box_diagnostics(y_test_true - pred_mean, lags=(12, 24, 48), model_df=0)

    # Compute exact parameter count from a fresh instance
    ref_model = SparseTSF(seq_len=SEQ_LEN, pred_len=horizon, enc_in=1, period_len=PERIOD, model_type="linear")
    param_info = count_parameters(ref_model)

    print(
        f"  ==> 5-Seed Mean ± Std: "
        f"MAE={summary_5seed['mae']['mean']:.2f} ± {summary_5seed['mae']['std']:.2f}, "
        f"RMSE={summary_5seed['rmse']['mean']:.2f} ± {summary_5seed['rmse']['std']:.2f}, "
        f"MAPE={summary_5seed['mape']['mean']:.2f}% ± {summary_5seed['mape']['std']:.2f}%, "
        f"MASE={summary_5seed['mase']['mean']:.3f} ± {summary_5seed['mase']['std']:.3f} "
        f"(params={param_info['trainable_params']})"
    )

    # Prediction DataFrame for M5 plots & unified audit
    pred_df = pd.DataFrame(
        {
            "dataset": ds_name,
            "horizon": horizon,
            "model": "SparseTSF",
            "timestamp": test_blocks["eval_timestamps"],
            "y_true": y_test_true,
            "y_pred": pred_mean,
            "y_pred_seed42": pred_seed42,
            "y_pred_seed_std": pred_std,
            "lower_95": pred_mean - 1.96 * pred_std,
            "upper_95": pred_mean + 1.96 * pred_std,
        }
    )

    result_block: dict[str, Any] = {
        "horizon": int(horizon),
        "architecture": {
            "model_name": "SparseTSF (ICML 2024 Oral / TPAMI 2026)",
            "model_type": "linear",
            "seq_len": SEQ_LEN,
            "pred_len": int(horizon),
            "period_len": PERIOD,
            "seg_num_x": SEQ_LEN // PERIOD,
            "seg_num_y": int(horizon) // PERIOD,
            "enc_in": 1,
            **param_info,
        },
        "training_config": {
            "seeds": SEEDS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR(eta_min=1e-4)",
            "loss": "MSELoss",
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "scaler_train_only": {"mean": mean_train, "std": std_train},
            "n_train_windows": int(len(x_train)),
            "n_val_windows": int(len(x_val)),
        },
        "evaluation_protocol": {
            "type": "non_overlapping_rolling_origin",
            "n_blocks": test_blocks["n_blocks"],
            "n_points": test_blocks["n_points"],
            "eval_start": test_blocks["eval_start"],
            "eval_end": test_blocks["eval_end"],
            "first_origin_lookback_start": series_window.index[
                test_blocks["origin_positions"][0] - SEQ_LEN
            ].strftime("%Y-%m-%d %H:%M:%S"),
            "first_origin_lookback_end": series_window.index[
                test_blocks["origin_positions"][0] - 1
            ].strftime("%Y-%m-%d %H:%M:%S"),
        },
        "metrics_5seed_summary": summary_5seed,
        "metrics_5seed_ensemble": ensemble_metrics,
        "first_block_ensemble_metrics": ensemble_first_block,
        "residual_diagnostics": {
            "test_residuals_seed42": lb_seed42,
            "test_residuals_5seed_mean": lb_ensemble,
            "note": (
                "Multi-step H>1 out-of-sample forecast errors naturally follow an MA(H-1) "
                "correlation structure; Ljung-Box Q on test residuals is reported alongside "
                "all models for consistent comparison."
            ),
        },
        "per_seed_runs": seed_runs,
        "interpretability_mean_weights": {
            "conv1d_kernel_25": np.mean(np.vstack(all_conv_w), axis=0).tolist(),
            "linear_cross_period_30_to_seg_y": np.mean(np.stack(all_lin_w, axis=0), axis=0).tolist(),
        },
    }
    return result_block, pred_df


def main() -> None:
    set_deterministic_seed(SEED)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()

    results: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "seeds": SEEDS,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "torch_version": torch.__version__,
            "device": "cpu",
            "seq_len": SEQ_LEN,
            "period_len": PERIOD,
            "horizons": list(HORIZONS),
        },
        "datasets": {},
    }
    pred_frames: list[pd.DataFrame] = []

    for ds_name in ("uci321", "pgcb1175"):
        ds_bundle = load_dataset_splits(ds_name)
        ds_entry: dict[str, Any] = {
            "label": ds_bundle["label"],
            "target_col": ds_bundle["target_col"],
            "unit": ds_bundle["unit"],
            "window": ds_bundle["window"],
            "mase_scale_s24": ds_bundle["mase_scale_s24"],
            "horizons": {},
        }
        for h in HORIZONS:
            res_h, pred_df_h = run_dataset_horizon(ds_bundle, h)
            ds_entry["horizons"][str(h)] = res_h
            pred_frames.append(pred_df_h)
        results["datasets"][ds_name] = ds_entry

    results["metadata"]["total_runtime_seconds"] = float(time.perf_counter() - t_total_start)

    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    all_preds = pd.concat(pred_frames, ignore_index=True)
    all_preds.to_parquet(PREDICTIONS_PARQUET_PATH, index=False)

    print(f"\nM4 SparseTSF pipeline completed in {results['metadata']['total_runtime_seconds']:.2f}s.")
    print(f"Saved metrics    : {RESULTS_JSON_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PARQUET_PATH}")


if __name__ == "__main__":
    main()
