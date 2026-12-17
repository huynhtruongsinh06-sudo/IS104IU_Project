"""Black-box acceptance tests for IS104IU Milestones M1 and M2.

Grounded strictly in ORIGINAL_REQUEST.md and SPEC.md (§3, §4, §5.2).
Run all tests:
    .venv/bin/python -m unittest tests/test_m1_m2.py -v
Run M1 subset only:
    .venv/bin/python -m unittest tests.test_m1_m2.TestM1CleaningAndAlignment -v
"""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_UCI321_PATH = REPO_ROOT / "data" / "raw" / "LD2011_2014.txt"
RAW_PGCB_PATH = REPO_ROOT / "data" / "raw" / "PGCB_date_power_demand.xlsx"

M1_SCRIPT_PATH = REPO_ROOT / "src" / "01_clean_and_align.py"
UCI321_PARQUET_PATH = REPO_ROOT / "data" / "processed" / "uci321_hourly.parquet"
PGCB_PARQUET_PATH = REPO_ROOT / "data" / "processed" / "pgcb1175_hourly.parquet"
CLEANING_LOG_PATH = REPO_ROOT / "data" / "processed" / "cleaning_log.json"

M2_SCRIPT_PATH = REPO_ROOT / "src" / "02_eda_and_tests.py"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
EDA_SUMMARY_PATH = REPO_ROOT / "outputs" / "metrics" / "eda_summary.json"

REQUIRED_EDA_FIGURES = [
    "eda_timeseries_overview.png",
    "eda_seasonal_profiles.png",
    "eda_uci321_decomposition.png",
    "eda_pgcb1175_decomposition.png",
    "eda_uci321_acf_pacf.png",
    "eda_pgcb1175_acf_pacf.png",
    "eda_stationarity_differencing.png",
]

REQUIRED_STATS_KEYS = {
    "mean",
    "std",
    "min",
    "p25",
    "median",
    "p75",
    "max",
    "skewness",
    "kurtosis",
    "iqr",
    "cv",
    "zero_count",
}


def _compute_series_stats(series: pd.Series, include_quantiles: bool = True) -> dict[str, float | int]:
    """Compute summary statistics matching SPEC.md §3.3 definitions."""
    mean_val = float(series.mean())
    std_val = float(series.std())
    stats: dict[str, float | int] = {
        "mean": mean_val,
        "std": std_val,
        "min": float(series.min()),
        "median": float(series.median()),
        "max": float(series.max()),
        "zero_count": int((series == 0).sum()),
    }
    if include_quantiles:
        p25 = float(series.quantile(0.25))
        p75 = float(series.quantile(0.75))
        stats.update(
            {
                "p25": p25,
                "p75": p75,
                "skewness": float(series.skew()),
                "kurtosis": float(series.kurt()),
                "iqr": p75 - p25,
                "cv": std_val / mean_val if mean_val != 0 else float("nan"),
            }
        )
    else:
        stats["p95"] = float(series.quantile(0.95))
    return stats


def _assert_hourly_datetime_index(test_case: unittest.TestCase, df: pd.DataFrame, label: str) -> None:
    """Assert tz-naive DatetimeIndex named 'timestamp', strict 1h monotonic step, no NaTs/dups."""
    idx = df.index
    test_case.assertIsInstance(idx, pd.DatetimeIndex, f"{label}: index must be DatetimeIndex")
    test_case.assertIsNone(idx.tz, f"{label}: DatetimeIndex must be tz-naive")
    test_case.assertEqual(idx.name, "timestamp", f"{label}: index.name must be 'timestamp'")
    test_case.assertEqual(int(idx.isna().sum()), 0, f"{label}: index has NaT entries")
    test_case.assertTrue(idx.is_unique, f"{label}: index has duplicate timestamps")
    test_case.assertTrue(idx.is_monotonic_increasing, f"{label}: index is not monotonically increasing")
    diffs = (idx[1:] - idx[:-1]).unique().tolist()
    test_case.assertEqual(diffs, [pd.Timedelta(hours=1)], f"{label}: non-hourly steps found: {diffs}")
    test_case.assertEqual(int(df.isna().sum().sum()), 0, f"{label}: parquet contains NaN values")


class TestM1CleaningAndAlignment(unittest.TestCase):
    """M1 Data & Cleaning Gate verification (SPEC.md §3 & §5.2.1)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.uci_df = pd.read_parquet(UCI321_PARQUET_PATH) if UCI321_PARQUET_PATH.exists() else None
        cls.pgcb_df = pd.read_parquet(PGCB_PARQUET_PATH) if PGCB_PARQUET_PATH.exists() else None
        cls.cleaning_log = (
            json.loads(CLEANING_LOG_PATH.read_text(encoding="utf-8"))
            if CLEANING_LOG_PATH.exists()
            else None
        )

    def test_raw_files_and_script_exist_with_seed_42(self) -> None:
        for path in (RAW_UCI321_PATH, RAW_PGCB_PATH, M1_SCRIPT_PATH):
            self.assertTrue(path.is_file(), f"Missing required file: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty file: {path}")

        script_text = M1_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertRegex(
            script_text,
            r"(?i)\bseed\b\s*=\s*42\b|random\.seed\(\s*(?:42|SEED)\s*\)|np\.random\.seed\(\s*(?:42|SEED)\s*\)",
            "src/01_clean_and_align.py must define deterministic seed = 42",
        )

    def test_uci321_parquet_schema_bounds_and_index(self) -> None:
        self.assertIsNotNone(self.uci_df, f"Missing {UCI321_PARQUET_PATH}")
        df = self.uci_df
        _assert_hourly_datetime_index(self, df, "uci321_hourly.parquet")

        expected_cols = {"total_load_mwh", "active_clients", "is_dst_adjusted"}
        self.assertTrue(expected_cols.issubset(df.columns), f"Missing columns: {expected_cols - set(df.columns)}")

        self.assertTrue(np.issubdtype(df["total_load_mwh"].dtype, np.floating))
        self.assertTrue((df["total_load_mwh"] > 0).all(), "total_load_mwh must be strictly > 0")

        self.assertTrue(np.issubdtype(df["active_clients"].dtype, np.integer))
        self.assertEqual(df["active_clients"].nunique(), 1, "active_clients must be constant across window")
        self.assertGreater(int(df["active_clients"].iloc[0]), 0)

        self.assertTrue(pd.api.types.is_bool_dtype(df["is_dst_adjusted"].dtype))

    def test_pgcb1175_parquet_schema_bounds_and_full_span(self) -> None:
        self.assertIsNotNone(self.pgcb_df, f"Missing {PGCB_PARQUET_PATH}")
        df = self.pgcb_df
        _assert_hourly_datetime_index(self, df, "pgcb1175_hourly.parquet")

        expected_cols = {
            "demand_mw",
            "generation_mw",
            "load_shedding",
            "is_interpolated",
            "is_outlier_corrected",
            "has_loadshedding",
        }
        self.assertTrue(expected_cols.issubset(df.columns), f"Missing columns: {expected_cols - set(df.columns)}")

        self.assertEqual(df.index[0], pd.Timestamp("2015-04-19 00:00:00"))
        self.assertEqual(df.index[-1], pd.Timestamp("2025-06-17 12:00:00"))
        self.assertEqual(len(df), 89101)

        for col in ("demand_mw", "generation_mw", "load_shedding"):
            self.assertTrue(np.issubdtype(df[col].dtype, np.floating), f"{col} must be float")
        self.assertTrue((df["demand_mw"] > 0).all(), "demand_mw must be strictly > 0")
        self.assertTrue((df["generation_mw"] > 0).all(), "generation_mw must be strictly > 0")
        self.assertTrue((df["load_shedding"] >= 0).all(), "load_shedding must be >= 0")

        for col in ("is_interpolated", "is_outlier_corrected", "has_loadshedding"):
            self.assertTrue(pd.api.types.is_bool_dtype(df[col].dtype), f"{col} must be bool")
        self.assertTrue(
            (df["has_loadshedding"] == (df["load_shedding"] > 0)).all(),
            "has_loadshedding must match load_shedding > 0",
        )

    def test_uci321_dst_transitions_cleaned_and_flagged(self) -> None:
        self.assertIsNotNone(self.uci_df)
        df = self.uci_df

        march_dates = ["2012-03-25", "2013-03-31", "2014-03-30"]
        oct_dates = ["2012-10-28", "2013-10-27", "2014-10-26"]

        for date_str in march_dates:
            ts0 = pd.Timestamp(f"{date_str} 00:00:00")
            ts1 = pd.Timestamp(f"{date_str} 01:00:00")
            ts2 = pd.Timestamp(f"{date_str} 02:00:00")
            self.assertTrue(bool(df.loc[ts0, "is_dst_adjusted"]), f"{ts0} must be DST-adjusted")
            self.assertTrue(bool(df.loc[ts1, "is_dst_adjusted"]), f"{ts1} must be DST-adjusted")
            ratio = float(df.loc[ts1, "total_load_mwh"]) / float(df.loc[ts0, "total_load_mwh"])
            self.assertGreater(ratio, 0.65, f"March DST drop remains on {date_str}: ratio={ratio:.3f}")
            self.assertLess(ratio, 1.35, f"Unexpected March DST spike on {date_str}: ratio={ratio:.3f}")
            self.assertGreater(float(df.loc[ts1, "total_load_mwh"]), float(df.loc[ts2, "total_load_mwh"]) * 0.85)

        for date_str in oct_dates:
            ts0 = pd.Timestamp(f"{date_str} 00:00:00")
            ts1 = pd.Timestamp(f"{date_str} 01:00:00")
            ts2 = pd.Timestamp(f"{date_str} 02:00:00")
            self.assertTrue(bool(df.loc[ts0, "is_dst_adjusted"]), f"{ts0} must be DST-adjusted")
            self.assertTrue(bool(df.loc[ts1, "is_dst_adjusted"]), f"{ts1} must be DST-adjusted")
            neighbor_mean = 0.5 * (float(df.loc[ts0, "total_load_mwh"]) + float(df.loc[ts2, "total_load_mwh"]))
            ratio = float(df.loc[ts1, "total_load_mwh"]) / neighbor_mean
            self.assertGreater(ratio, 0.65, f"Unexpected October DST dip on {date_str}: ratio={ratio:.3f}")
            self.assertLess(ratio, 1.35, f"October DST 2x spike remains on {date_str}: ratio={ratio:.3f}")

        self.assertEqual(int(df["is_dst_adjusted"].sum()), 12)

    def test_pgcb1175_cleaning_spot_checks(self) -> None:
        self.assertIsNotNone(self.pgcb_df)
        df = self.pgcb_df

        # 1. generation_mw 64.5M typo fixed
        row_gen = df.loc[pd.Timestamp("2023-01-15 04:00:00")]
        self.assertLess(float(row_gen["generation_mw"]), 20000.0)
        self.assertGreater(float(row_gen["demand_mw"]), 4000.0)

        # 2. demand_mw missing-leading-digit typo (1400 vs gen=12187) fixed and flagged
        row_dem = df.loc[pd.Timestamp("2023-04-16 02:00:00")]
        self.assertGreater(float(row_dem["demand_mw"]), 5000.0)
        self.assertTrue(bool(row_dem["is_outlier_corrected"]))

        # 3. 2022-10-04 national blackout preserved
        blackout = df.loc["2022-10-04 14:00:00":"2022-10-04 19:00:00"]
        self.assertEqual(len(blackout), 6)
        self.assertTrue((blackout["load_shedding"] > 4000.0).all(), "Real 2022-10-04 blackout load_shedding lost")
        self.assertTrue(blackout["has_loadshedding"].all())

        # 4. 2017 517h gap marked is_interpolated=True with non-flat diurnal profile
        gap = df.loc["2017-01-18 11:00:00":"2017-02-08 23:00:00"]
        self.assertEqual(len(gap), 517)
        self.assertTrue(gap["is_interpolated"].all(), "All 517h gap timestamps must be marked is_interpolated=True")
        self.assertGreater(float(gap["demand_mw"].std()), 100.0, "517h gap must have non-flat diurnal profile")

    def test_cleaning_log_schema_and_parquet_consistency(self) -> None:
        self.assertIsNotNone(self.cleaning_log, f"Missing {CLEANING_LOG_PATH}")
        self.assertIsNotNone(self.uci_df)
        self.assertIsNotNone(self.pgcb_df)
        log = self.cleaning_log

        for top_key in ("metadata", "uci321", "pgcb1175"):
            self.assertIn(top_key, log)

        meta = log["metadata"]
        self.assertEqual(meta["seed"], 42)
        self.assertEqual(meta["raw_files"]["uci321"]["bytes"], RAW_UCI321_PATH.stat().st_size)
        self.assertEqual(meta["raw_files"]["pgcb1175"]["bytes"], RAW_PGCB_PATH.stat().st_size)

        # --- UCI #321 log consistency ---
        uci_log = log["uci321"]
        for key in (
            "raw_rows",
            "raw_cols",
            "raw_start",
            "raw_end",
            "decimal_separator",
            "unit_conversion",
            "interval_labeling",
            "raw_summary_stats",
            "client_filtering",
            "dst_handling",
            "output",
            "summary_stats",
        ):
            self.assertIn(key, uci_log, f"Missing uci321.{key}")

        self.assertTrue(uci_log["dst_handling"]["applied_at_15min_pre_resample"])
        self.assertEqual(
            uci_log["dst_handling"]["target_15min_slots"],
            ["01:00:00", "01:15:00", "01:30:00", "01:45:00"],
        )
        self.assertEqual(uci_log["dst_handling"]["dst_hours_adjusted"], int(self.uci_df["is_dst_adjusted"].sum()))
        self.assertEqual(uci_log["client_filtering"]["selected_clients"], int(self.uci_df["active_clients"].iloc[0]))

        uci_out = uci_log["output"]
        self.assertEqual(uci_out["rows"], len(self.uci_df))
        self.assertEqual(uci_out["start"], str(self.uci_df.index[0]))
        self.assertEqual(uci_out["end"], str(self.uci_df.index[-1]))
        self.assertEqual(uci_out["nan_count"], 0)
        self.assertTrue(uci_out["is_monotonic_increasing"])
        self.assertTrue(uci_out["is_strict_hourly"])

        self.assertTrue(REQUIRED_STATS_KEYS.issubset(uci_log["raw_summary_stats"].keys()))
        self.assertTrue(REQUIRED_STATS_KEYS.issubset(uci_log["summary_stats"].keys()))
        expected_uci_stats = _compute_series_stats(self.uci_df["total_load_mwh"], include_quantiles=True)
        for k, expected_v in expected_uci_stats.items():
            if isinstance(expected_v, int):
                self.assertEqual(uci_log["summary_stats"][k], expected_v, f"uci321.summary_stats.{k}")
            else:
                self.assertAlmostEqual(
                    uci_log["summary_stats"][k], expected_v, places=6, msg=f"uci321.summary_stats.{k}"
                )

        # --- PGCB #1175 log consistency ---
        pgcb_log = log["pgcb1175"]
        for key in (
            "raw_rows",
            "raw_cols",
            "raw_start",
            "raw_end",
            "raw_was_monotonic",
            "raw_summary_stats",
            "dedup_and_alignment",
            "missing_handling",
            "outlier_handling",
            "loadshedding_metadata",
            "output",
            "summary_stats",
        ):
            self.assertIn(key, pgcb_log, f"Missing pgcb1175.{key}")

        self.assertEqual(
            pgcb_log["missing_handling"]["imputed_hours_count"],
            int(self.pgcb_df["is_interpolated"].sum()),
        )
        self.assertEqual(
            pgcb_log["outlier_handling"]["outliers_corrected_counts"]["demand_mw"],
            int(self.pgcb_df["is_outlier_corrected"].sum()),
        )
        self.assertEqual(
            pgcb_log["loadshedding_metadata"]["hours_with_loadshedding"],
            int(self.pgcb_df["has_loadshedding"].sum()),
        )

        pgcb_out = pgcb_log["output"]
        self.assertEqual(pgcb_out["rows"], len(self.pgcb_df))
        self.assertEqual(pgcb_out["start"], str(self.pgcb_df.index[0]))
        self.assertEqual(pgcb_out["end"], str(self.pgcb_df.index[-1]))
        self.assertEqual(pgcb_out["nan_count"], 0)
        self.assertTrue(pgcb_out["is_monotonic_increasing"])
        self.assertTrue(pgcb_out["is_strict_hourly"])

        for col, include_q in (("demand_mw", True), ("generation_mw", True), ("load_shedding", False)):
            expected_stats = _compute_series_stats(self.pgcb_df[col], include_quantiles=include_q)
            for k, expected_v in expected_stats.items():
                if isinstance(expected_v, int):
                    self.assertEqual(pgcb_log["summary_stats"][col][k], expected_v, f"pgcb.summary_stats.{col}.{k}")
                else:
                    self.assertAlmostEqual(
                        pgcb_log["summary_stats"][col][k],
                        expected_v,
                        places=6,
                        msg=f"pgcb.summary_stats.{col}.{k}",
                    )


class TestM2EdaAndStatisticalTests(unittest.TestCase):
    """M2 EDA & Statistical Testing Gate verification (SPEC.md §4 & §5.2.2)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.uci_df = pd.read_parquet(UCI321_PARQUET_PATH) if UCI321_PARQUET_PATH.exists() else None
        cls.pgcb_df = pd.read_parquet(PGCB_PARQUET_PATH) if PGCB_PARQUET_PATH.exists() else None
        cls.eda_summary = (
            json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
            if EDA_SUMMARY_PATH.exists()
            else None
        )

    def test_m2_script_exists_with_seed_42(self) -> None:
        self.assertTrue(M2_SCRIPT_PATH.is_file(), f"Missing {M2_SCRIPT_PATH}")
        script_text = M2_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertRegex(
            script_text,
            r"(?i)\bseed\b\s*=\s*42\b|random\.seed\(\s*(?:42|SEED)\s*\)|np\.random\.seed\(\s*(?:42|SEED)\s*\)",
            "src/02_eda_and_tests.py must define deterministic seed = 42",
        )

    def test_all_seven_eda_figures_exist_valid_png_300dpi(self) -> None:
        for fname in REQUIRED_EDA_FIGURES:
            fpath = FIGURES_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing required figure: {fpath}")
            self.assertGreater(fpath.stat().st_size, 10_000, f"Figure suspiciously small: {fpath}")

            with Image.open(fpath) as img:
                self.assertEqual(img.format, "PNG", f"{fname} is not a valid PNG")
                dpi = img.info.get("dpi")
                self.assertIsNotNone(dpi, f"{fname} is missing PNG DPI metadata")
                self.assertEqual(len(dpi), 2, f"{fname} unexpected DPI tuple: {dpi}")
                self.assertAlmostEqual(float(dpi[0]), 300.0, delta=1.0, msg=f"{fname} x-DPI != 300: {dpi}")
                self.assertAlmostEqual(float(dpi[1]), 300.0, delta=1.0, msg=f"{fname} y-DPI != 300: {dpi}")
                img.verify()

    def test_eda_summary_metadata_and_top_level_schema(self) -> None:
        self.assertIsNotNone(self.eda_summary, f"Missing {EDA_SUMMARY_PATH}")
        summary = self.eda_summary

        for key in ("metadata", "uci321", "pgcb1175", "recommended_windows"):
            self.assertIn(key, summary, f"Missing top-level key '{key}' in eda_summary.json")

        meta = summary["metadata"]
        self.assertEqual(meta.get("seed"), 42)
        self.assertEqual(meta.get("dpi"), 300)
        self.assertIn("regression='c'", str(meta.get("adf_config", "")))
        self.assertIn("AIC", str(meta.get("adf_config", "")))
        self.assertIn("ywm", str(meta.get("pacf_config", "")))
        figs_logged = " ".join(str(x) for x in meta.get("figures_generated", []))
        for fname in REQUIRED_EDA_FIGURES:
            self.assertIn(fname, figs_logged, f"{fname} missing from metadata.figures_generated")

    def test_recommended_windows_contiguity_bounds_and_imputed_counts(self) -> None:
        self.assertIsNotNone(self.eda_summary)
        self.assertIsNotNone(self.uci_df)
        self.assertIsNotNone(self.pgcb_df)

        windows = self.eda_summary["recommended_windows"]
        datasets = {"uci321": (self.uci_df, None), "pgcb1175": (self.pgcb_df, "is_interpolated")}

        for ds_name, (df, interp_col) in datasets.items():
            self.assertIn(ds_name, windows, f"Missing recommended_windows.{ds_name}")
            w = windows[ds_name]
            for key in (
                "analysis_start",
                "analysis_end",
                "total_hours",
                "train_start",
                "train_end",
                "train_hours",
                "val_start",
                "val_end",
                "val_hours",
                "test_start",
                "test_end",
                "test_hours",
                "imputed_hours_in_split",
                "rationale",
            ):
                self.assertIn(key, w, f"Missing recommended_windows.{ds_name}.{key}")

            self.assertIsInstance(w["rationale"], str)
            self.assertGreater(len(w["rationale"].strip()), 20)

            t_a0 = pd.Timestamp(w["analysis_start"])
            t_a1 = pd.Timestamp(w["analysis_end"])
            t_tr0, t_tr1 = pd.Timestamp(w["train_start"]), pd.Timestamp(w["train_end"])
            t_va0, t_va1 = pd.Timestamp(w["val_start"]), pd.Timestamp(w["val_end"])
            t_te0, t_te1 = pd.Timestamp(w["test_start"]), pd.Timestamp(w["test_end"])

            # Within parquet range
            self.assertGreaterEqual(t_a0, df.index[0])
            self.assertLessEqual(t_a1, df.index[-1])

            # Strict chronological contiguity (0 overlap, exact 1h step between splits)
            self.assertEqual(t_a0, t_tr0)
            self.assertEqual(t_a1, t_te1)
            self.assertEqual(t_va0, t_tr1 + pd.Timedelta(hours=1), f"{ds_name}: val_start != train_end + 1h")
            self.assertEqual(t_te0, t_va1 + pd.Timedelta(hours=1), f"{ds_name}: test_start != val_end + 1h")

            calc_tr = int((t_tr1 - t_tr0) / pd.Timedelta(hours=1)) + 1
            calc_va = int((t_va1 - t_va0) / pd.Timedelta(hours=1)) + 1
            calc_te = int((t_te1 - t_te0) / pd.Timedelta(hours=1)) + 1
            self.assertEqual(w["train_hours"], calc_tr)
            self.assertEqual(w["val_hours"], calc_va)
            self.assertEqual(w["test_hours"], calc_te)
            self.assertEqual(w["total_hours"], calc_tr + calc_va + calc_te)

            # Minimum size invariants from SPEC.md §4.3
            self.assertGreaterEqual(w["train_hours"], 8760, f"{ds_name}: train_hours < 8760")
            self.assertGreaterEqual(w["val_hours"], 888, f"{ds_name}: val_hours < 888 (seq_len+168)")
            self.assertGreaterEqual(w["test_hours"], 720, f"{ds_name}: test_hours < 720")

            # Verify imputed_hours_in_split matches parquet is_interpolated counts
            imp = w["imputed_hours_in_split"]
            for split_name, s0, s1 in (("train", t_tr0, t_tr1), ("val", t_va0, t_va1), ("test", t_te0, t_te1)):
                self.assertIn(split_name, imp)
                if interp_col is not None:
                    actual_imp = int(df.loc[s0:s1, interp_col].sum())
                    self.assertEqual(
                        imp[split_name],
                        actual_imp,
                        f"{ds_name}: imputed_hours_in_split[{split_name}] mismatch",
                    )
                else:
                    self.assertEqual(imp[split_name], 0)

    def test_dataset_diagnostics_dual_scope_and_anti_leakage(self) -> None:
        self.assertIsNotNone(self.eda_summary)
        self.assertIsNotNone(self.uci_df)
        self.assertIsNotNone(self.pgcb_df)

        dataset_specs = [
            ("uci321", self.uci_df, "total_load_mwh"),
            ("pgcb1175", self.pgcb_df, "demand_mw"),
        ]

        for ds_name, df, target_col in dataset_specs:
            ds = self.eda_summary[ds_name]
            win = self.eda_summary["recommended_windows"][ds_name]

            for section in (
                "overview",
                "decomposition_lecture04",
                "acf_pacf",
                "stationarity_adf_lecture07",
                "regime_and_window_inputs",
            ):
                self.assertIn(section, ds, f"Missing {ds_name}.{section}")

            # 1. Overview matches parquet
            ov = ds["overview"]
            self.assertEqual(ov["n_hours"], len(df))
            self.assertEqual(ov["start"], str(df.index[0]))
            self.assertEqual(ov["end"], str(df.index[-1]))
            self.assertAlmostEqual(ov["mean"], float(df[target_col].mean()), places=4)
            self.assertAlmostEqual(ov["std"], float(df[target_col].std()), places=4)

            # 2. Lecture 04 decomposition (full_series & train_only)
            decomp = ds["decomposition_lecture04"]
            self.assertEqual(decomp["period"], 24)
            self.assertIn(decomp["recommended_hw_seasonal"], ("additive", "multiplicative"))
            self.assertTrue(len(str(decomp.get("rationale", "")).strip()) > 10)

            for scope in ("full_series", "train_only"):
                self.assertIn(scope, decomp, f"Missing {ds_name}.decomposition_lecture04.{scope}")
                sc = decomp[scope]
                for mode in ("additive", "multiplicative"):
                    self.assertIn(mode, sc)
                    self.assertIn("resid_var", sc[mode])
                    self.assertIn("resid_std", sc[mode])
                    self.assertGreater(sc[mode]["resid_var"], 0)
                self.assertIn("amplitude_vs_level_corr", sc)
                self.assertGreaterEqual(sc["amplitude_vs_level_corr"], -1.0 - 1e-9)
                self.assertLessEqual(sc["amplitude_vs_level_corr"], 1.0 + 1e-9)

            self.assertEqual(decomp["train_only"]["train_start"], win["train_start"])
            self.assertEqual(decomp["train_only"]["train_end"], win["train_end"])
            self.assertEqual(decomp["train_only"]["n_obs"], win["train_hours"])

            # 3. ACF / PACF (full_series & train_only)
            ap = ds["acf_pacf"]
            for scope, expected_n in (("full_series", len(df)), ("train_only", win["train_hours"])):
                self.assertIn(scope, ap, f"Missing {ds_name}.acf_pacf.{scope}")
                sc = ap[scope]
                self.assertEqual(sc["n_obs"], expected_n)
                self.assertGreaterEqual(sc["max_lag"], 168)
                self.assertAlmostEqual(sc["ci_95_bound"], 1.96 / math.sqrt(expected_n), places=6)

                for lag_dict_name in (
                    "raw_acf_key_lags",
                    "raw_pacf_key_lags",
                    "diff_seasonal24_acf_key_lags",
                    "diff_seasonal24_pacf_key_lags",
                    "diff_seasonal_then_regular_acf_key_lags",
                    "diff_seasonal_then_regular_pacf_key_lags",
                ):
                    self.assertIn(lag_dict_name, sc)
                    for req_lag in ("1", "24", "48", "168"):
                        self.assertIn(req_lag, sc[lag_dict_name], f"{ds_name}.{scope}.{lag_dict_name}[{req_lag}]")
                        val = float(sc[lag_dict_name][req_lag])
                        self.assertGreaterEqual(val, -1.0 - 1e-6)
                        self.assertLessEqual(val, 1.0 + 1e-6)

                self.assertIn("significant_acf_lags_up_to_48", sc)
                self.assertIn("significant_pacf_lags_up_to_48", sc)

            pj = ap["period_justification"]
            self.assertEqual(pj["hw_s"], 24)
            self.assertEqual(pj["sparsetsf_period_len"], 24)
            self.assertAlmostEqual(pj["train_lag24_acf"], ap["train_only"]["raw_acf_key_lags"]["24"], places=6)
            self.assertAlmostEqual(pj["train_lag168_acf"], ap["train_only"]["raw_acf_key_lags"]["168"], places=6)
            self.assertGreater(len(str(pj.get("rationale", "")).strip()), 10)

            # 4. Lecture 07 ADF stationarity (full_series & train_only, derived_from == "train_only")
            adf = ds["stationarity_adf_lecture07"]
            for scope in ("full_series", "train_only"):
                self.assertIn(scope, adf, f"Missing {ds_name}.stationarity_adf_lecture07.{scope}")
                sc = adf[scope]
                for stage in ("raw", "seasonal_diff_24", "regular_diff_1", "seasonal_then_regular_diff"):
                    self.assertIn(stage, sc, f"Missing {ds_name}.stationarity_adf_lecture07.{scope}.{stage}")
                    st = sc[stage]
                    for field in ("adf_stat", "p_value", "usedlag", "nobs", "critical_values", "is_stationary_5pct"):
                        self.assertIn(field, st)
                    for cv_key in ("1%", "5%", "10%"):
                        self.assertIn(cv_key, st["critical_values"])
                    self.assertIsInstance(st["is_stationary_5pct"], bool)
                    self.assertEqual(st["is_stationary_5pct"], bool(st["p_value"] < 0.05))

            rec_diff = adf["recommended_sarima_diff"]
            self.assertEqual(rec_diff["derived_from"], "train_only")
            self.assertEqual(rec_diff["s"], 24)
            self.assertIn(rec_diff["D"], (0, 1, 2))
            self.assertIn(rec_diff["d"], (0, 1, 2))
            self.assertGreater(len(str(rec_diff.get("rationale", "")).strip()), 10)

            # 5. Regime & window inputs
            reg = ds["regime_and_window_inputs"]
            self.assertEqual(reg["seq_len_required"], 720)
            self.assertEqual(reg["horizons"], [24, 168])
            self.assertTrue(bool(reg["yearly_stats"]))
            self.assertTrue(bool(reg["detected_regime_shifts"]))


if __name__ == "__main__":
    unittest.main()
