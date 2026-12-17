"""Milestone M1: Clean, align, and validate UCI #321 and UCI #1175 electricity datasets.

Usage:
    .venv/bin/python src/01_clean_and_align.py

Outputs:
    data/processed/uci321_hourly.parquet
    data/processed/pgcb1175_hourly.parquet
    data/processed/cleaning_log.json
"""

from __future__ import annotations

import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
RAW_UCI321_PATH = Path("data/raw/LD2011_2014.txt")
RAW_PGCB_PATH = Path("data/raw/PGCB_date_power_demand.xlsx")
OUT_DIR = Path("data/processed")
OUT_UCI321_PARQUET = OUT_DIR / "uci321_hourly.parquet"
OUT_PGCB_PARQUET = OUT_DIR / "pgcb1175_hourly.parquet"
OUT_CLEANING_LOG = OUT_DIR / "cleaning_log.json"


def set_deterministic_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def verify_raw_files() -> dict[str, dict[str, Any]]:
    """Fail immediately with FileNotFoundError if any required raw file is absent."""
    missing = [p for p in (RAW_UCI321_PATH, RAW_PGCB_PATH) if not p.is_file()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required raw data file(s): {missing_str}. "
            "Do not download externally; verify data/raw/ before running."
        )
    return {
        "uci321": {
            "path": str(RAW_UCI321_PATH),
            "bytes": int(RAW_UCI321_PATH.stat().st_size),
        },
        "pgcb1175": {
            "path": str(RAW_PGCB_PATH),
            "bytes": int(RAW_PGCB_PATH.stat().st_size),
        },
    }


def compute_full_stats(series: pd.Series) -> dict[str, float | int]:
    """Compute distribution summary statistics for Report Tables 7-8."""
    s = series.dropna().astype("float64")
    p25 = float(s.quantile(0.25))
    median = float(s.quantile(0.50))
    p75 = float(s.quantile(0.75))
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    iqr = float(p75 - p25)
    cv = float(std / mean) if mean != 0.0 else float("nan")
    return {
        "mean": mean,
        "std": std,
        "min": float(s.min()),
        "p25": p25,
        "median": median,
        "p75": p75,
        "max": float(s.max()),
        "skewness": float(s.skew()),
        "kurtosis": float(s.kurt()),
        "iqr": iqr,
        "cv": cv,
        "zero_count": int((s == 0).sum()),
    }


def compute_loadshedding_stats(series: pd.Series) -> dict[str, float | int]:
    s = series.dropna().astype("float64")
    return {
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "min": float(s.min()),
        "median": float(s.quantile(0.50)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "zero_count": int((s == 0).sum()),
    }


def max_consecutive_zeros(series: pd.Series) -> int:
    z = (series == 0).to_numpy(dtype=bool)
    if not z.any():
        return 0
    padded = np.concatenate(([False], z, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    return int((ends - starts).max())


def last_sunday_of_month(year: int, month: int) -> pd.Timestamp:
    if month == 12:
        last_day = pd.Timestamp(year=year, month=12, day=31)
    else:
        last_day = pd.Timestamp(year=year, month=month + 1, day=1) - pd.Timedelta(days=1)
    offset = (last_day.day_of_week - 6) % 7
    return last_day - pd.Timedelta(days=offset)


def clean_uci321() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and align UCI #321 (Portugal 15-min kW -> Hourly MWh)."""
    print("[UCI #321] Loading LD2011_2014.txt ...")
    df_raw = pd.read_csv(
        RAW_UCI321_PATH,
        sep=";",
        decimal=",",
        index_col=0,
        parse_dates=True,
        low_memory=False,
    )
    df_raw.index = pd.to_datetime(df_raw.index)
    df_raw.index.name = "timestamp"
    raw_rows, raw_cols = df_raw.shape
    raw_start = df_raw.index.min()
    raw_end = df_raw.index.max()

    # Verify exact 15-min monotonic grid in raw file
    expected_raw_idx = pd.date_range(raw_start, raw_end, freq="15min")
    if not df_raw.index.equals(expected_raw_idx):
        raise ValueError("UCI #321 raw index is not an exact 15-min grid.")
    if int(df_raw.isna().sum().sum()) != 0:
        raise ValueError("UCI #321 raw data contains unexpected NaNs.")

    # Window selection: 2012-01-01 00:00:00 .. 2014-12-31 23:00:00 (26,304 hours)
    # In interval-ending 15-min timestamps: 2012-01-01 00:15:00 .. 2015-01-01 00:00:00
    hourly_win_start = pd.Timestamp("2012-01-01 00:00:00")
    hourly_win_end = pd.Timestamp("2014-12-31 23:00:00")
    slot_win_start = pd.Timestamp("2012-01-01 00:15:00")
    slot_win_end = pd.Timestamp("2015-01-01 00:00:00")

    first_nonzero = df_raw.apply(lambda col: col[col > 0].index.min())
    active_at_start_cols = first_nonzero[first_nonzero <= slot_win_start].index.tolist()

    df_win = df_raw.loc[slot_win_start:slot_win_end, active_at_start_cols].astype("float64")
    max_zero_fraction_threshold = 0.05
    max_consecutive_zero_slots_threshold = 96  # 24 hours * 4 slots/hour

    zero_fractions = (df_win == 0).mean(axis=0)
    max_zero_streaks = df_win.apply(max_consecutive_zeros, axis=0)

    keep_mask = (zero_fractions <= max_zero_fraction_threshold) & (
        max_zero_streaks <= max_consecutive_zero_slots_threshold
    )
    selected_cols = keep_mask[keep_mask].index.tolist()
    excluded_streak_cols = keep_mask[~keep_mask].index.tolist()

    df_sel_15m = df_win[selected_cols].copy()
    agg_kw_raw_15m = df_sel_15m.sum(axis=1)

    # Pre-DST hourly aggregate (for raw_summary_stats comparison in Report Tables 7-8)
    raw_hourly_mwh = (agg_kw_raw_15m / 4.0 / 1000.0).resample(
        "h", closed="right", label="left"
    ).sum()
    raw_summary_stats = compute_full_stats(raw_hourly_mwh)

    # Portugal DST detection & correction at 15-min level BEFORE hourly resampling
    # Target slots: {01:00:00, 01:15:00, 01:30:00, 01:45:00} on last Sundays of March & October
    agg_kw_clean_15m = agg_kw_raw_15m.copy()
    dst_slot_modified = pd.Series(False, index=agg_kw_clean_15m.index)
    target_times = ["01:00:00", "01:15:00", "01:30:00", "01:45:00"]

    march_dates_adjusted: list[str] = []
    october_dates_adjusted: list[str] = []

    for year in sorted(df_win.index.year.unique()):
        if year > 2014:
            continue
        mar_sun = last_sunday_of_month(int(year), 3)
        oct_sun = last_sunday_of_month(int(year), 10)

        # March spring-forward check
        mar_slots = [pd.Timestamp(f"{mar_sun.strftime('%Y-%m-%d')} {t}") for t in target_times]
        if all(ts in agg_kw_clean_15m.index for ts in mar_slots):
            pre_val = float(agg_kw_clean_15m.loc[mar_sun + pd.Timedelta(minutes=45)])  # 00:45
            post_val = float(agg_kw_clean_15m.loc[mar_sun + pd.Timedelta(hours=2)])     # 02:00
            neighbor_mean = 0.5 * (pre_val + post_val)
            slot_mean = float(agg_kw_clean_15m.loc[mar_slots].mean())
            if neighbor_mean > 0 and (slot_mean / neighbor_mean) < 0.25:
                # Linearly interpolate 01:00..01:45 across 5 equal 15-min steps between 00:45 and 02:00
                interp_vals = np.linspace(pre_val, post_val, 6)[1:5]
                agg_kw_clean_15m.loc[mar_slots] = interp_vals
                dst_slot_modified.loc[mar_slots] = True
                march_dates_adjusted.append(mar_sun.strftime("%Y-%m-%d"))

        # October fall-back check
        oct_slots = [pd.Timestamp(f"{oct_sun.strftime('%Y-%m-%d')} {t}") for t in target_times]
        if all(ts in agg_kw_clean_15m.index for ts in oct_slots):
            pre_val = float(agg_kw_clean_15m.loc[oct_sun + pd.Timedelta(minutes=45)])  # 00:45
            post_val = float(agg_kw_clean_15m.loc[oct_sun + pd.Timedelta(hours=2)])     # 02:00
            neighbor_mean = 0.5 * (pre_val + post_val)
            slot_mean = float(agg_kw_clean_15m.loc[oct_slots].mean())
            if neighbor_mean > 0 and (slot_mean / neighbor_mean) > 1.60:
                agg_kw_clean_15m.loc[oct_slots] = agg_kw_clean_15m.loc[oct_slots] / 2.0
                dst_slot_modified.loc[oct_slots] = True
                october_dates_adjusted.append(oct_sun.strftime("%Y-%m-%d"))

    # Convert kW (15-min average power) -> kWh (/4) -> MWh (/1000) and sum into hourly buckets
    energy_mwh_15m = agg_kw_clean_15m / 4.0 / 1000.0
    hourly_load_mwh = energy_mwh_15m.resample("h", closed="right", label="left").sum()
    hourly_dst_flag = (
        dst_slot_modified.astype("int8").resample("h", closed="right", label="left").max() > 0
    )

    out_df = pd.DataFrame(
        {
            "total_load_mwh": hourly_load_mwh.astype("float64"),
            "active_clients": np.int64(len(selected_cols)),
            "is_dst_adjusted": hourly_dst_flag.astype("bool"),
        },
        index=hourly_load_mwh.index,
    )
    out_df.index = pd.DatetimeIndex(out_df.index).tz_localize(None)
    out_df.index.name = "timestamp"

    # Strict invariants check
    if out_df.index.min() != hourly_win_start or out_df.index.max() != hourly_win_end:
        raise AssertionError("UCI #321 hourly window mismatch.")
    diffs = (out_df.index[1:] - out_df.index[:-1]).unique()
    if list(diffs) != [pd.Timedelta(hours=1)]:
        raise AssertionError(f"UCI #321 non-hourly steps detected: {diffs}")
    if int(out_df.isna().sum().sum()) != 0:
        raise AssertionError("UCI #321 output contains NaNs.")
    if not (out_df["total_load_mwh"] > 0).all():
        raise AssertionError("UCI #321 contains non-positive load values.")

    log_info = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "raw_start": raw_start.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_end": raw_end.strftime("%Y-%m-%d %H:%M:%S"),
        "decimal_separator": ",",
        "unit_conversion": "kW (15-min mean power) / 4.0 -> kWh / 1000.0 -> MWh",
        "interval_labeling": "interval-ending 15-min slots resampled via resample('h', closed='right', label='left')",
        "raw_summary_stats": raw_summary_stats,
        "client_filtering": {
            "window_start": hourly_win_start.strftime("%Y-%m-%d %H:%M:%S"),
            "window_end": hourly_win_end.strftime("%Y-%m-%d %H:%M:%S"),
            "selection_rule": (
                "first_nonzero <= 2012-01-01 00:15:00 AND "
                "zero_fraction <= 0.05 AND max_consecutive_zero_slots <= 96"
            ),
            "max_zero_fraction_threshold": max_zero_fraction_threshold,
            "max_consecutive_zero_slots_threshold": max_consecutive_zero_slots_threshold,
            "raw_clients": int(raw_cols),
            "active_at_start_clients": int(len(active_at_start_cols)),
            "excluded_zero_streak_clients": int(len(excluded_streak_cols)),
            "selected_clients": int(len(selected_cols)),
            "excluded_clients": int(raw_cols - len(selected_cols)),
            "excluded_streak_client_ids": excluded_streak_cols,
            "rationale": (
                "2011 contains only 158-160 active meters before the 2012-01-01 bulk onboarding of 160 meters "
                "(320 active at window start). Excluding 50 late entrants after 2012-01-01 and 9 clients with "
                ">5% zero readings or >24h (96-slot) zero streaks (MT_001, MT_066, MT_130, MT_131, MT_132, "
                "MT_223, MT_288, MT_347, MT_348) yields 311 continuously active clients over 3 full years "
                "(2012-2014, 26,304 hours) with zero structural onboarding steps."
            ),
        },
        "dst_handling": {
            "applied_at_15min_pre_resample": True,
            "target_15min_slots": target_times,
            "march_rule": (
                "On last Sunday of March, if mean(01:00..01:45) / mean(00:45, 02:00) < 0.25, "
                "linearly interpolate the 4 slots across 5 equal 15-min steps between 00:45 and 02:00."
            ),
            "october_rule": (
                "On last Sunday of October, if mean(01:00..01:45) / mean(00:45, 02:00) > 1.60, "
                "divide the doubled 01:00..01:45 aggregate values by 2.0."
            ),
            "march_dates": march_dates_adjusted,
            "october_dates": october_dates_adjusted,
            "dst_15min_slots_adjusted": int(dst_slot_modified.sum()),
            "dst_hours_adjusted": int(out_df["is_dst_adjusted"].sum()),
        },
        "output": {
            "rows": int(len(out_df)),
            "start": out_df.index.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end": out_df.index.max().strftime("%Y-%m-%d %H:%M:%S"),
            "nan_count": int(out_df.isna().sum().sum()),
            "is_monotonic_increasing": bool(out_df.index.is_monotonic_increasing),
            "is_strict_hourly": bool(list((out_df.index[1:] - out_df.index[:-1]).unique()) == [pd.Timedelta(hours=1)]),
            "parquet_path": str(OUT_UCI321_PARQUET),
        },
        "summary_stats": compute_full_stats(out_df["total_load_mwh"]),
    }

    print(
        f"[UCI #321] Done: {len(out_df)} hours, {len(selected_cols)} clients, "
        f"{int(out_df['is_dst_adjusted'].sum())} DST hours adjusted, 0 NaNs."
    )
    return out_df, log_info


def _resolve_pgcb_duplicates(df_hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically resolve duplicate :00 timestamps in PGCB hourly rows."""
    raw_dup_ts_count = int(df_hourly["dt"].value_counts().gt(1).sum())
    exact_dups = int(df_hourly.duplicated().sum())
    df_step1 = df_hourly.drop_duplicates().copy()

    # Build clean local median reference from unique timestamps only
    uniq_mask = ~df_step1["dt"].duplicated(keep=False)
    uniq_df = df_step1.loc[uniq_mask, ["dt", "demand_mw", "generation_mw", "load_shedding"]].copy()
    uniq_df = uniq_df.set_index("dt").sort_index()
    # Filter gross typos from local reference before smoothing
    valid_dem_ref = uniq_df["demand_mw"].where(
        (uniq_df["demand_mw"] >= 1000.0) & (uniq_df["demand_mw"] <= 20000.0)
    )
    full_idx = pd.date_range(df_step1["dt"].min(), df_step1["dt"].max(), freq="h")
    local_ref = (
        valid_dem_ref.reindex(full_idx)
        .rolling(168, center=True, min_periods=12)
        .median()
        .interpolate(method="linear")
        .bfill()
        .ffill()
    )

    misstamped_peak_dropped = 0
    resolved_rows = []
    # Deterministic sort before grouping
    df_sorted = df_step1.sort_values(
        ["dt", "demand_mw", "generation_mw", "load_shedding", "remarks"],
        na_position="last",
    )

    for ts, grp in df_sorted.groupby("dt", sort=True):
        if len(grp) == 1:
            row = grp.iloc[0]
            resolved_rows.append(row)
            continue

        cand = grp.copy()
        # (b) Drop mis-stamped Evening_Peak / Day_Peak rows at 00:00:00 if non-peak rows remain
        if ts.hour == 0:
            mis_mask = cand["remarks"].isin(["Evening_Peak", "Day_Peak"])
            if mis_mask.any() and (~mis_mask).any():
                misstamped_peak_dropped += int(mis_mask.sum())
                cand = cand.loc[~mis_mask].copy()

        # Filter physically invalid / extreme typo candidate rows if valid candidates remain
        valid_mask = (
            (cand["demand_mw"] >= 500.0)
            & (cand["demand_mw"] <= 20000.0)
            & (cand["generation_mw"] >= 500.0)
            & (cand["generation_mw"] <= 20000.0)
            & (cand["load_shedding"] >= 0.0)
            & (cand["load_shedding"] <= 15000.0)
        )
        if valid_mask.any():
            cand = cand.loc[valid_mask].copy()

        if len(cand) == 1:
            resolved_rows.append(cand.iloc[0])
            continue

        # Collapse identical (generation_mw, demand_mw, load_shedding), preferring non-null remarks
        cand = cand.sort_values(
            ["generation_mw", "demand_mw", "load_shedding", "remarks"],
            na_position="last",
        )
        cand = cand.drop_duplicates(subset=["generation_mw", "demand_mw", "load_shedding"], keep="first")
        if len(cand) == 1:
            resolved_rows.append(cand.iloc[0])
            continue

        # Score remaining conflicting duplicates by consistency with (gen + ls) and local reference
        ref_val = float(local_ref.loc[ts])
        gen_plus_ls = cand["generation_mw"] + cand["load_shedding"]
        balance_err = (cand["demand_mw"] - gen_plus_ls).abs()
        local_err = (cand["demand_mw"] - ref_val).abs()
        cand = cand.assign(_score=balance_err + 0.5 * local_err, _local_err=local_err)
        cand = cand.sort_values(["_score", "_local_err", "demand_mw", "generation_mw"], ascending=True)
        resolved_rows.append(cand.iloc[0].drop(labels=["_score", "_local_err"]))

    dedup_df = pd.DataFrame(resolved_rows).set_index("dt").sort_index()
    dedup_df.index.name = "timestamp"
    meta = {
        "exact_duplicates_dropped": exact_dups,
        "misstamped_peak_rows_dropped": int(misstamped_peak_dropped),
        "duplicate_timestamps_found": raw_dup_ts_count,
        "duplicate_rows_removed": int(len(df_hourly) - len(dedup_df)),
    }
    return dedup_df, meta


def _impute_series_gap_aware(
    series: pd.Series,
    is_additive_nonneg: bool = False,
) -> pd.Series:
    """Impute NaNs: <= 6h via linear interpolation, > 6h via scaled (dow, hour) donor profile."""
    s = series.copy().astype("float64")
    if not s.isna().any():
        return s

    # Identify contiguous NaN runs
    is_na = s.isna().to_numpy()
    padded = np.concatenate(([False], is_na, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    short_gap_mask = pd.Series(False, index=s.index)
    multiday_runs: list[tuple[int, int]] = []
    for st, en in zip(starts, ends):
        if (en - st) <= 6:
            short_gap_mask.iloc[st:en] = True
        else:
            multiday_runs.append((int(st), int(en)))

    # 1) Linear interpolation for short gaps <= 6h (without crossing multi-day NaN blocks)
    if short_gap_mask.any():
        # Temporarily fill multiday gaps with sentinel? No, pandas linear interp only touches short runs
        # if we fill only positions where short_gap_mask is True.
        lin = s.interpolate(method="linear", limit_area="inside")
        s.loc[short_gap_mask] = lin.loc[short_gap_mask]

    # 2) Seasonal (day_of_week, hour) donor profile scaled by adjacent-week level for > 6h gaps
    for st, en in multiday_runs:
        t_start = s.index[st]
        t_end = s.index[en - 1]
        # Donor window: +/- 14 days (expand to +/- 28 days if sparse)
        donor = pd.concat(
            [
                s.loc[t_start - pd.Timedelta(days=14) : t_start - pd.Timedelta(hours=1)],
                s.loc[t_end + pd.Timedelta(hours=1) : t_end + pd.Timedelta(days=14)],
            ]
        ).dropna()
        if len(donor) < 168:
            donor = pd.concat(
                [
                    s.loc[t_start - pd.Timedelta(days=28) : t_start - pd.Timedelta(hours=1)],
                    s.loc[t_end + pd.Timedelta(hours=1) : t_end + pd.Timedelta(days=28)],
                ]
            ).dropna()

        if is_additive_nonneg:
            # For load_shedding: use donor (dow, hour) median directly (preserves 0.0 regimes cleanly)
            dow_hr_med = donor.groupby([donor.index.day_of_week, donor.index.hour]).median()
            hr_med = donor.groupby(donor.index.hour).median()
            fallback_val = float(donor.median()) if len(donor) else 0.0
            for idx_pos in range(st, en):
                ts = s.index[idx_pos]
                key = (ts.day_of_week, ts.hour)
                if key in dow_hr_med.index:
                    val = float(dow_hr_med.loc[key])
                elif ts.hour in hr_med.index:
                    val = float(hr_med.loc[ts.hour])
                else:
                    val = fallback_val
                s.iloc[idx_pos] = max(0.0, val)
        else:
            pre_week = s.loc[t_start - pd.Timedelta(days=7) : t_start - pd.Timedelta(hours=1)].dropna()
            post_week = s.loc[t_end + pd.Timedelta(hours=1) : t_end + pd.Timedelta(days=7)].dropna()
            donor_mean = float(donor.mean())
            level_pre = float(pre_week.mean()) if len(pre_week) >= 24 else donor_mean
            level_post = float(post_week.mean()) if len(post_week) >= 24 else donor_mean
            dow_hr_mean = donor.groupby([donor.index.day_of_week, donor.index.hour]).mean()
            hr_mean = donor.groupby(donor.index.hour).mean()
            gap_len = en - st
            for k, idx_pos in enumerate(range(st, en), start=1):
                ts = s.index[idx_pos]
                key = (ts.day_of_week, ts.hour)
                if key in dow_hr_mean.index:
                    base = float(dow_hr_mean.loc[key])
                elif ts.hour in hr_mean.index:
                    base = float(hr_mean.loc[ts.hour])
                else:
                    base = donor_mean
                shape = base / donor_mean if donor_mean > 0 else 1.0
                alpha = k / (gap_len + 1)
                local_level = (1.0 - alpha) * level_pre + alpha * level_post
                s.iloc[idx_pos] = max(1.0, local_level * shape)

    # Edge-case fallback if any boundary NaN remains
    if s.isna().any():
        s = s.bfill().ffill()
    return s


def clean_pgcb1175() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and align UCI #1175 (PGCB Bangladesh hourly dataset)."""
    print("[PGCB #1175] Loading PGCB_date_power_demand.xlsx ...")
    df_raw = pd.read_excel(RAW_PGCB_PATH)
    raw_rows, raw_cols = df_raw.shape
    df_raw["dt"] = pd.to_datetime(df_raw["datetime"])
    raw_start = df_raw["dt"].min()
    raw_end = df_raw["dt"].max()
    raw_was_monotonic = bool(df_raw["dt"].is_monotonic_increasing)

    raw_summary_stats = {
        "demand_mw": compute_full_stats(df_raw["demand_mw"]),
        "generation_mw": compute_full_stats(df_raw["generation_mw"]),
        "load_shedding": compute_full_stats(df_raw["load_shedding"]),
    }

    # Drop :30 non-hourly rows
    is_hourly = df_raw["dt"].dt.minute == 0
    non_hourly_dropped = int((~is_hourly).sum())
    df_hourly = df_raw.loc[is_hourly].copy()

    # Deterministic duplicate resolution
    dedup_df, dedup_meta = _resolve_pgcb_duplicates(df_hourly)

    # Strict hourly reindexing across full span (2015-04-19 00:00 .. 2025-06-17 12:00 = 89,101 hours)
    full_index = pd.date_range(raw_start, raw_end, freq="h")
    aligned = dedup_df[["demand_mw", "generation_mw", "load_shedding"]].reindex(full_index).astype("float64")
    aligned.index = pd.DatetimeIndex(aligned.index).tz_localize(None)
    aligned.index.name = "timestamp"

    is_missing_orig = aligned["demand_mw"].isna()
    missing_hours_before = int(is_missing_orig.sum())

    # Gap interval statistics before imputation
    miss_arr = is_missing_orig.to_numpy()
    padded = np.concatenate(([False], miss_arr, [False]))
    g_starts = np.where(~padded[:-1] & padded[1:])[0]
    g_ends = np.where(padded[:-1] & ~padded[1:])[0]
    gap_lengths = g_ends - g_starts
    max_gap_idx = int(np.argmax(gap_lengths))
    max_gap_hours = int(gap_lengths[max_gap_idx])
    max_gap_range = (
        f"{aligned.index[g_starts[max_gap_idx]].strftime('%Y-%m-%d %H:%M:%S')} .. "
        f"{aligned.index[g_ends[max_gap_idx] - 1].strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ------------------------------------------------------------------
    # Step A: Independent generation_mw outlier detection & correction
    # ------------------------------------------------------------------
    gen_raw = aligned["generation_mw"].copy()
    gen_roll_med = gen_raw.rolling(168, center=True, min_periods=24).median().bfill().ffill()
    gen_roll_mad = (
        (gen_raw - gen_roll_med)
        .abs()
        .rolling(168, center=True, min_periods=24)
        .median()
        .clip(lower=250.0)
        .bfill()
        .ffill()
    )
    gen_z_mad = (gen_raw - gen_roll_med) / (1.4826 * gen_roll_mad)
    gen_ratio = gen_raw / gen_roll_med

    # Distinguish real multi-hour grid blackouts (e.g. 2022-10-04 where ls > 2000 & >= 3h event)
    ls_raw = aligned["load_shedding"].copy()
    is_blackout_support = (ls_raw > 2000.0) & (
        ((ls_raw.shift(1).fillna(0) > 2000.0) | (ls_raw.shift(-1).fillna(0) > 2000.0))
    )
    # Also check multi-hour coherent gen drop (e.g. cyclone/grid trip where neighboring hours also < 0.55*med)
    coherent_drop = (gen_ratio.shift(1).fillna(1.0) < 0.55) | (gen_ratio.shift(-1).fillna(1.0) < 0.55)

    gen_outlier_mask = (
        (gen_raw <= 0.0)
        | (gen_raw > 20000.0)
        | (gen_raw < 1000.0)
        | (
            (gen_ratio < 0.35)
            & (gen_z_mad < -6.0)
            & (~is_blackout_support)
            & (~coherent_drop)
        )
    )
    gen_outlier_mask = gen_outlier_mask & gen_raw.notna()
    gen_work = gen_raw.mask(gen_outlier_mask, np.nan)
    gen_clean = _impute_series_gap_aware(gen_work, is_additive_nonneg=False)

    # ------------------------------------------------------------------
    # Step B: Independent load_shedding outlier detection (preserve blackouts!)
    # ------------------------------------------------------------------
    # Real national blackouts (like 2022-10-04 14:00..20:00) satisfy gen_clean + ls <= 1.35 * gen_roll_med
    # and ls <= 15,000 MW. Data-entry typos (60k-65k, 45k, 11.6k-13.8k on top of full gen) violate this.
    ls_excess_ratio = (gen_clean + ls_raw) / gen_roll_med
    # Also detect isolated 1-hour spikes where ls > 3500, neighbors are near 0 (< 500), and gen+ls > 1.35*med
    ls_neighbor_max = pd.concat([ls_raw.shift(1).fillna(0), ls_raw.shift(-1).fillna(0)], axis=1).max(axis=1)
    ls_outlier_mask = (
        (ls_raw < 0.0)
        | (ls_raw > 15000.0)
        | ((ls_raw > 3500.0) & (ls_excess_ratio > 1.35))
        | ((ls_raw > 3500.0) & (ls_neighbor_max < 500.0) & (ls_excess_ratio > 1.25))
    )
    ls_outlier_mask = ls_outlier_mask & ls_raw.notna()

    # Count preserved real high load-shedding blackout hours (> 3500 MW not flagged as outlier)
    blackouts_preserved_mask = (ls_raw > 3500.0) & (~ls_outlier_mask) & ls_raw.notna()
    blackouts_preserved_count = int(blackouts_preserved_mask.sum())

    ls_work = ls_raw.mask(ls_outlier_mask, np.nan)
    ls_clean = _impute_series_gap_aware(ls_work, is_additive_nonneg=True)

    # ------------------------------------------------------------------
    # Step C: Combined physical + rolling-MAD + cross-check on demand_mw
    # ------------------------------------------------------------------
    dem_raw = aligned["demand_mw"].copy()
    # Mask gross physical violations before computing local MAD so outliers don't inflate MAD
    dem_pre = dem_raw.where((dem_raw >= 1000.0) & (dem_raw <= 20000.0))
    dem_roll_med = dem_pre.rolling(168, center=True, min_periods=24).median().bfill().ffill()
    dem_roll_mad = (
        (dem_pre - dem_roll_med)
        .abs()
        .rolling(168, center=True, min_periods=24)
        .median()
        .clip(lower=250.0)
        .bfill()
        .ffill()
    )
    dem_z_mad = (dem_raw - dem_roll_med) / (1.4826 * dem_roll_mad)
    dem_ratio = dem_raw / dem_roll_med
    same_hr_prev = dem_pre.shift(24)
    same_hr_next = dem_pre.shift(-24)
    same_hr_ref = pd.concat([same_hr_prev, same_hr_next], axis=1).median(axis=1).fillna(dem_roll_med)
    balance_target = gen_clean + ls_clean
    balance_diff = (dem_raw - balance_target).abs()
    same_hr_diff = (dem_raw - same_hr_ref).abs()

    dem_outlier_mask = (
        (dem_raw <= 0.0)
        | (dem_raw > 20000.0)
        | (dem_raw < 1000.0)
        | (
            (dem_z_mad.abs() > 4.0)
            & ((dem_ratio < 0.65) | (dem_ratio > 1.75))
            & (balance_diff > 0.25 * dem_roll_med)
            & (same_hr_diff > 0.25 * dem_roll_med)
        )
    )
    dem_outlier_mask = dem_outlier_mask & dem_raw.notna()

    # Collect sample corrections for transparency in cleaning_log.json
    sample_corrections: list[dict[str, Any]] = []
    # Prioritize key canonical examples + first few others
    priority_dates = [
        "2017-05-17 12:00:00",
        "2022-10-07 01:00:00",
        "2023-01-15 04:00:00",
        "2023-04-16 02:00:00",
        "2023-05-13 22:00:00",
        "2023-10-11 03:00:00",
        "2024-07-25 10:00:00",
    ]
    dem_work = dem_raw.mask(dem_outlier_mask, np.nan)
    dem_clean = _impute_series_gap_aware(dem_work, is_additive_nonneg=False)

    for ts_str in priority_dates:
        ts = pd.Timestamp(ts_str)
        if ts in aligned.index:
            sample_corrections.append(
                {
                    "timestamp": ts_str,
                    "raw": {
                        "demand_mw": float(dem_raw.loc[ts]),
                        "generation_mw": float(gen_raw.loc[ts]),
                        "load_shedding": float(ls_raw.loc[ts]),
                    },
                    "cleaned": {
                        "demand_mw": float(dem_clean.loc[ts]),
                        "generation_mw": float(gen_clean.loc[ts]),
                        "load_shedding": float(ls_clean.loc[ts]),
                    },
                    "flagged": {
                        "demand_mw": bool(dem_outlier_mask.loc[ts]),
                        "generation_mw": bool(gen_outlier_mask.loc[ts]),
                        "load_shedding": bool(ls_outlier_mask.loc[ts]),
                    },
                }
            )

    out_df = pd.DataFrame(
        {
            "demand_mw": dem_clean.astype("float64"),
            "generation_mw": gen_clean.astype("float64"),
            "load_shedding": ls_clean.astype("float64"),
            "is_interpolated": is_missing_orig.astype("bool"),
            "is_outlier_corrected": dem_outlier_mask.astype("bool"),
            "has_loadshedding": (ls_clean > 0.0).astype("bool"),
        },
        index=aligned.index,
    )
    out_df.index = pd.DatetimeIndex(out_df.index).tz_localize(None)
    out_df.index.name = "timestamp"

    # Strict invariants check
    if len(out_df) != 89101:
        raise AssertionError(f"Expected 89101 hourly rows for PGCB, got {len(out_df)}")
    diffs = (out_df.index[1:] - out_df.index[:-1]).unique()
    if list(diffs) != [pd.Timedelta(hours=1)]:
        raise AssertionError(f"PGCB non-hourly steps detected: {diffs}")
    if int(out_df.isna().sum().sum()) != 0:
        raise AssertionError("PGCB output contains NaNs.")
    if not (out_df["demand_mw"] > 0).all():
        raise AssertionError("PGCB contains non-positive demand_mw.")
    if not (out_df["generation_mw"] > 0).all():
        raise AssertionError("PGCB contains non-positive generation_mw.")
    if not (out_df["load_shedding"] >= 0).all():
        raise AssertionError("PGCB contains negative load_shedding.")

    # Yearly load-shedding metadata
    yearly_summary = {}
    for yr, grp in out_df.groupby(out_df.index.year):
        yearly_summary[str(yr)] = {
            "hours": int(len(grp)),
            "hours_with_loadshedding": int(grp["has_loadshedding"].sum()),
            "pct_hours_with_loadshedding": float(100.0 * grp["has_loadshedding"].mean()),
            "mean_loadshedding_mw": float(grp["load_shedding"].mean()),
            "max_loadshedding_mw": float(grp["load_shedding"].max()),
            "mean_demand_mw": float(grp["demand_mw"].mean()),
        }

    log_info = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "raw_start": raw_start.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_end": raw_end.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_was_monotonic": raw_was_monotonic,
        "raw_summary_stats": raw_summary_stats,
        "dedup_and_alignment": {
            "non_hourly_dropped": non_hourly_dropped,
            "exact_duplicates_dropped": dedup_meta["exact_duplicates_dropped"],
            "misstamped_peak_rows_dropped": dedup_meta["misstamped_peak_rows_dropped"],
            "duplicate_timestamps_found": dedup_meta["duplicate_timestamps_found"],
            "duplicate_rows_removed": dedup_meta["duplicate_rows_removed"],
            "duplicate_rule": (
                "Drop :30 rows and sort chronologically; drop exact full-row duplicates; "
                "drop mis-stamped 00:00 Evening_Peak/Day_Peak rows and invalid typo candidates; "
                "resolve remaining ties by minimum |demand - (gen + ls)| + 0.5 * |demand - local_168h_median|."
            ),
        },
        "missing_handling": {
            "missing_hours_before": missing_hours_before,
            "missing_intervals_count": int(len(gap_lengths)),
            "max_gap_hours": max_gap_hours,
            "max_gap_range": max_gap_range,
            "short_gap_rule": "Linear interpolation along hourly grid for gaps <= 6 hours.",
            "multiday_gap_rule": (
                "Seasonal (day_of_week, hour) donor profile from +/-14d (fallback +/-28d) scaled by "
                "linearly blended pre/post adjacent-week mean level for demand_mw & generation_mw; "
                "donor (day_of_week, hour) median for load_shedding."
            ),
            "imputed_hours_count": int(out_df["is_interpolated"].sum()),
        },
        "outlier_handling": {
            "demand_mw_rule": (
                "Physical bounds (demand_mw <= 0 or > 20,000 or < 1,000 MW) OR local 168h rolling MAD "
                "anomaly (|z_mad| > 4.0 and ratio not in [0.65, 1.75] and |demand - (gen_clean+ls_clean)| "
                "> 0.25*roll_med and |demand - same_hour_neighbor_median| > 0.25*roll_med). "
                "Preserves coherent multi-hour storms/cyclones where gen+ls matches demand."
            ),
            "generation_mw_rule": (
                "Independent physical bounds (<= 0, > 20,000, < 1,000 MW) OR isolated local 168h rolling "
                "MAD drop (ratio < 0.35 and z_mad < -6.0 and not part of multi-hour blackout/cyclone)."
            ),
            "load_shedding_rule": (
                "Independent physical bounds (< 0 or > 15,000 MW) OR impossible deficit spike "
                "(ls > 3,500 MW and (gen_clean + ls) / gen_roll_med > 1.35, or isolated 1h spike > 3,500 MW "
                "with neighbors < 500 MW and excess > 1.25x). Preserves real 2022-10-04 national blackout."
            ),
            "rolling_mad_window_hours": 168,
            "outliers_flagged_counts": {
                "demand_mw": int(dem_outlier_mask.sum()),
                "generation_mw": int(gen_outlier_mask.sum()),
                "load_shedding": int(ls_outlier_mask.sum()),
            },
            "outliers_corrected_counts": {
                "demand_mw": int(dem_outlier_mask.sum()),
                "generation_mw": int(gen_outlier_mask.sum()),
                "load_shedding": int(ls_outlier_mask.sum()),
            },
            "blackouts_preserved_count": blackouts_preserved_count,
            "sample_corrections": sample_corrections,
        },
        "loadshedding_metadata": {
            "hours_with_loadshedding": int(out_df["has_loadshedding"].sum()),
            "pct_hours_with_loadshedding": float(100.0 * out_df["has_loadshedding"].mean()),
            "mean_loadshedding_mw": float(out_df["load_shedding"].mean()),
            "max_loadshedding_mw": float(out_df["load_shedding"].max()),
            "yearly_summary": yearly_summary,
        },
        "output": {
            "rows": int(len(out_df)),
            "start": out_df.index.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end": out_df.index.max().strftime("%Y-%m-%d %H:%M:%S"),
            "nan_count": int(out_df.isna().sum().sum()),
            "is_monotonic_increasing": bool(out_df.index.is_monotonic_increasing),
            "is_strict_hourly": bool(list((out_df.index[1:] - out_df.index[:-1]).unique()) == [pd.Timedelta(hours=1)]),
            "parquet_path": str(OUT_PGCB_PARQUET),
        },
        "summary_stats": {
            "demand_mw": compute_full_stats(out_df["demand_mw"]),
            "generation_mw": compute_full_stats(out_df["generation_mw"]),
            "load_shedding": compute_loadshedding_stats(out_df["load_shedding"]),
        },
    }

    print(
        f"[PGCB #1175] Done: {len(out_df)} hours, "
        f"outliers fixed (dem={int(dem_outlier_mask.sum())}, gen={int(gen_outlier_mask.sum())}, ls={int(ls_outlier_mask.sum())}), "
        f"blackout_hrs_preserved={blackouts_preserved_count}, imputed={missing_hours_before}, 0 NaNs."
    )
    return out_df, log_info


def main() -> None:
    set_deterministic_seed(SEED)
    raw_files_meta = verify_raw_files()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    uci_df, uci_log = clean_uci321()
    pgcb_df, pgcb_log = clean_pgcb1175()

    uci_df.to_parquet(OUT_UCI321_PARQUET, index=True)
    pgcb_df.to_parquet(OUT_PGCB_PARQUET, index=True)

    cleaning_log = {
        "metadata": {
            "seed": SEED,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "raw_files": raw_files_meta,
        },
        "uci321": uci_log,
        "pgcb1175": pgcb_log,
    }

    with OUT_CLEANING_LOG.open("w", encoding="utf-8") as f:
        json.dump(cleaning_log, f, indent=2)

    print(f"[M1] Saved {OUT_UCI321_PARQUET}, {OUT_PGCB_PARQUET}, and {OUT_CLEANING_LOG}.")


if __name__ == "__main__":
    main()
