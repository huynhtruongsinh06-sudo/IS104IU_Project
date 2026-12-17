# IS104IU Project Specification & Invariants

## 1. Course & Submission Context
- Course: IS104IU – Time Series & Forecasting Techniques (HCMIU, Sem I 2026–2027)
- Instructor: Ms. Huynh Thi Khanh Chi
- Track: Advanced Path (2 Datasets x 3 Models, targeting >80 base + 10 bonus points)
- Deadline: 2026-12-27 23:59 (ZIP: slides, report, cleaned dataset, code + Google Drive 15–20 min video)

## 2. Datasets (Electricity Domain — Aligned to Hourly Frequency)
1. **UCI #321 — ElectricityLoadDiagrams20112014 (Portugal)**
   - Raw: `data/raw/LD2011_2014.txt` (15-min kW, 370 clients, `;`-delimited).
   - Cleaning rules: convert decimal `,` -> `.` if needed; divide kW by 4 for kWh; filter clients active continuously over the chosen analysis window (avoid zero-padded late entrants); fix Portugal DST shifts (March 1:00–2:00 zero, October 1:00–2:00 doubled); aggregate to total load and resample to **Hourly (MWh)** -> `data/processed/uci321_hourly.parquet`.
2. **UCI #1175 — PGCB Hourly Generation Dataset (Bangladesh)**
   - Raw: `data/raw/PGCB_date_power_demand.xlsx` (92,650 hourly rows, 14 features).
   - Cleaning rules: enforce strict 1-hour monotonic index, log missing/duplicate timestamps and outliers, select primary target **Hourly Demand (MW)** and retain `loadshedding` metadata for comparative analysis -> `data/processed/pgcb1175_hourly.parquet`.

## 3. Models (Course Theory + SOTA AI)
1. **Holt-Winters Exponential Smoothing** (IS104IU Lecture 03): seasonal period `s = 24`, compare additive vs. multiplicative based on Lecture 04 variance check.
2. **SARIMA** (IS104IU Lecture 07 — Box-Jenkins): ADF stationarity test, seasonal diff `D` first then regular diff `d`, ACF/PACF identification, MLE estimation (AIC/BIC), residual Ljung-Box Q test (`p > 0.05`), 95% prediction intervals.
3. **SparseTSF** (ICML 2024 Oral / TPAMI 2026): Cross-Period Sparse Forecasting (`<1k` params), PyTorch implementation in `src/sparsetsf/`, `period_len = 24` (justified by ACF), `seq_len = 720`, 5 random seeds (`mean ± std`), log parameter count & runtime.

## 4. Strict Evaluation & Anti-Leakage Invariants
- Chronological split only (Train / Val / Test) — NEVER shuffle time series.
- Fit all scalers, smoothing parameters, differencing orders, and neural weights strictly on Train/Val.
- Identical test window across all 3 models per dataset for fair comparison at horizons `H = 24` (1 day) and `H = 168` (7 days).
- Required metrics (Lecture 02): **MAE (MAD), RMSE, MAPE, MPE, MASE** + residual **Ljung-Box Q**.
- **Single Source of Truth**: Every number in `report/` and `slides/` MUST be pulled directly from `outputs/metrics/*.json`. Never fabricate or manually guess figures.
- All plots saved to `outputs/figures/` at 300 DPI with clear axis labels, units, date ranges, and evaluation boundary markers.

## 5. Self-Verification Gate (Required After Every Milestone)
- Scripts run end-to-end with exit code 0 and deterministic seed (`seed = 42`).
- Zero NaNs in processed parquet files; monotonic hourly index verified.
- Pause and ask the user only on spec conflicts or after 3 failed retries.
