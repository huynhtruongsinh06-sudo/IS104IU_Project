# IS104IU Final Project Report: Comparative Hourly Electricity Load Forecasting Across Mature and Developing Power Grids (Classical Theory vs. SparseTSF)

**Table 1**  
*Cover Page Metadata and Project Identification*

| Project Field | Submission Details |
| :--- | :--- |
| University & Faculty | International University – Vietnam National University HCMC (HCMIU) — School of Computer Science & Engineering |
| Course | IS104IU – Time Series & Forecasting Techniques (Semester I, 2026–2027) |
| Instructor | Ms. Huỳnh Thị Khánh Chi |
| Project Category / Track | Advanced Path (2 Contrasting Electricity Datasets × 3 Forecasting Models + Seasonal Naive Benchmark) |
| Group Number | [Group Number] |
| Target Datasets | UCI #321 (ElectricityLoadDiagrams20112014, Portugal) & UCI #1175 (PGCB Hourly Power Generation & Demand, Bangladesh) |
| Submission Date | [Submission Date: e.g., 2026-12-27] |

**Table 2**  
*Group Member Contribution Table*

| Student ID | Member Name | Assigned Role & Responsibilities | % Contribution |
| :--- | :--- | :--- | ---: |
| [Student ID 1] | [Member Name 1] | [e.g., Data Engineering (M1), EDA & Stationarity Diagnostics (M2)] | [% Contribution 1] |
| [Student ID 2] | [Member Name 2] | [e.g., Classical Models: Holt-Winters & SARIMA (M3)] | [% Contribution 2] |
| [Student ID 3] | [Member Name 3] | [e.g., PyTorch SparseTSF Implementation & 5-Seed Tuning (M4)] | [% Contribution 3] |
| [Student ID 4] | [Member Name 4] | [e.g., Evaluation, DM Tests, APA Report & Presentation (M5)] | [% Contribution 4] |
| Total | All Group Members | Verified equal/agreed accountability | 100% |

---

## Table of Contents

- [Acknowledgement](#acknowledgement)
- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Background and Objective](#11-background-and-objective)
  - [1.2 Forecasting Objective](#12-forecasting-objective)
- [2. Data and Preparation](#2-data-and-preparation)
  - [2.1 Dataset Description](#21-dataset-description)
  - [2.2 Cleaning and Exploration](#22-cleaning-and-exploration)
  - [2.3 Two-Dataset Comparison](#23-two-dataset-comparison)
- [3. Forecast Design](#3-forecast-design)
- [4. Forecasting Methods](#4-forecasting-methods)
  - [4.1 Seasonal Naive (s = 24)](#41-seasonal-naive-s--24)
  - [4.2 Holt-Winters Exponential Smoothing](#42-holt-winters-exponential-smoothing)
  - [4.3 Box-Jenkins SARIMA](#43-box-jenkins-sarima)
  - [4.4 SparseTSF (ICML 2024 Oral / TPAMI 2026)](#44-sparsetsf-icml-2024-oral--tpami-2026)
- [5. Results and Evaluation](#5-results-and-evaluation)
  - [5.1 Comparison and Interpretation](#51-comparison-and-interpretation)
- [6. Limitations and Conclusion](#6-limitations-and-conclusion)
  - [6.1 Methodological Limitations & Forecast Uncertainty](#61-methodological-limitations--forecast-uncertainty)
  - [6.2 Conclusion & Future Work](#62-conclusion--future-work)
- [References](#references)
- [Appendices](#appendices)

---

## Acknowledgement

We express our sincere gratitude to **Ms. Huỳnh Thị Khánh Chi** for her clear pedagogical guidance, structured project design, and rigorous theoretical grounding throughout **IS104IU – Time Series & Forecasting Techniques** at International University – Vietnam National University HCMC (HCMIU). The lecture sequence—from Lecture 02 error metrics and Lecture 03–04 decomposition/exponential smoothing to Lecture 07 Box-Jenkins SARIMA identification—provided the exact analytical foundation for this study. We also thank the contributors of the UCI Machine Learning Repository (Trindade, 2015; PGCB, n.d.) and the open-source maintainers of PyTorch, statsmodels, pandas, SciPy, and scikit-learn.

---

## Abstract

Accurate hourly electricity load forecasting underpins day-ahead economic dispatch (`H = 24`) and week-ahead unit commitment (`H = 168`). Addressing the central research question—*"Which Dataset(s) Fit Better with Selected Model(s), and Why?"*—this study conducts a strictly chronological, anti-leakage empirical benchmark across two contrasting hourly power grids: **UCI #321** (*ElectricityLoadDiagrams20112014*, Portugal; 311 continuous clients, `26,304` hours in MWh) and **UCI #1175** (Power Grid Company of Bangladesh [PGCB] national demand; `21,168` hours in MW across the `2023–2025` chronic load-shedding regime). We evaluate two course-theory models—**Holt-Winters Exponential Smoothing** (Hyndman & Athanasopoulos, 2021) and **Box-Jenkins SARIMA** (Box et al., 2015)—against **Seasonal Naive (`s = 24`)** and **SparseTSF** (Lin et al., 2024), an ultra-lightweight cross-period neural model using only **55** (`H = 24`) and **235** (`H = 168`) trainable parameters (`< 1,000` budget, 5 deterministic seeds `42..46`). Evaluated via MAE, RMSE, MAPE, MPE, MASE, 95% interval calibration, and Newey-West Diebold-Mariano tests, **UCI #321** fits every model substantially better (`MAPE 4.03%–6.97%`) than **PGCB #1175** (`MAPE 6.82%–10.91%`) due to stationary client aggregation and strong weekly autocorrelation (`ACF(168) = 0.9605` vs. `0.7146`). On **UCI #321**, SparseTSF achieves the best accuracy at both horizons (**MAE = 7.09 ± 0.03 MWh, MAPE = 4.03%** at `H = 24`; **9.46 ± 0.09 MWh, 5.10%** at `H = 168`), cutting SARIMA error by **19.1%** and **18.0%** (`p < 1e-4`). On **PGCB #1175**, a horizon crossover emerges: SARIMA achieves the lowest `H = 24` MAE (**859.72 MW**, MAPE **6.82%**) via immediate `d = 1` level anchoring (statistically tied with SparseTSF, DM `p = 0.33`, while SparseTSF leads RMSE at **1,270.28 MW**), whereas at `H = 168` SparseTSF dominates (**1,107.22 ± 39.48 MW**, MAPE **8.71%**), reducing SARIMA's unit-root drifted error by **20.5% MAE** and **30.4% RMSE**.

**Keywords:** electricity load forecasting, Box-Jenkins SARIMA, Holt-Winters exponential smoothing, SparseTSF, multi-horizon evaluation, load shedding, Diebold-Mariano test, anti-leakage time series

---

## 1. Introduction

### 1.1 Background and Objective

Reliable hourly electricity demand forecasting sits at the core of power-system operations. Grid operators rely on two complementary planning horizons: **day-ahead (`H = 24` hours)** forecasts governing intraday economic dispatch, spinning-reserve allocation, and wholesale market clearing; and **week-ahead (`H = 168` hours)** forecasts governing thermal unit commitment, hydropower reservoir scheduling, and fuel procurement (Hyndman & Athanasopoulos, 2021). Real-world electricity load exhibits multi-scale periodicity (24-hour diurnal cycles, 168-hour weekday-weekend cycles, and seasonal weather trends), level-dependent variance, and—in developing grids—sudden exogenous shocks from extreme heatwaves, tropical thunderstorms, and forced supply rationing.

A central pedagogical and practical question in time-series forecasting is determining when classical parametric statistical theory suffices and when modern compact deep-learning representations offer structural advantages (Makridakis et al., 1998). In this IS104IU Advanced Path study, we execute an auditable, deterministic (`seed = 42`), leak-free empirical benchmark comparing **Holt-Winters Exponential Smoothing** (Lectures 03–04), **Box-Jenkins SARIMA** (Lecture 07; Box et al., 2015), and **PyTorch SparseTSF** (Lin et al., 2024; `< 1,000` parameters) against a **Seasonal Naive (`s = 24`)** benchmark on two contrasting electricity datasets across identical chronological rolling-origin test windows.

- **Objective 1 (Data Engineering — M1):** Construct zero-NaN, strictly monotonic hourly series from raw European 15-minute utility records (`LD2011_2014.txt`) and messy Bangladeshi national grid workbooks (`PGCB_date_power_demand.xlsx`), resolving Daylight Saving Time (DST), non-hourly duplicates, multi-day gaps, and logging typos without distorting real blackouts.
- **Objective 2 (Leak-Free Statistical EDA — M2):** Conduct all Lecture 04 variance-scaling checks, ACF/PACF periodicity diagnostics, and Lecture 07 stepwise Augmented Dickey-Fuller (ADF) tests strictly on `train_only` to prevent forward-looking specification leakage.
- **Objective 3 (Theory vs. SOTA Modeling — M3 & M4):** Implement Holt-Winters, Box-Jenkins SARIMA (with polynomial root and Ljung-Box residual audits), and 5-seed SparseTSF (`55` and `235` parameters) under unified frozen-parameter causal rolling-origin evaluation.
- **Objective 4 (Synthesis & Research Question — M5):** Quantitatively evaluate accuracy, 95% prediction interval calibration, HAC statistical significance, regime behavior, and runtime efficiency to answer: *"Which Dataset(s) Fit Better with Selected Model(s), and Why?"*

### 1.2 Forecasting Objective

**Table 3**  
*Forecasting Objectives, Target Series, Horizons, and Operational Uses*

| Dataset | Target Series and Units | Forecast Frequency and Horizon | Intended Operational Use |
| :--- | :--- | :--- | :--- |
| UCI #321 (Portugal) | `total_load_mwh` — aggregated hourly electricity consumption across 311 continuous clients (MWh) | Hourly (`1h`); Day-ahead (`H = 24`, 92 non-overlapping blocks = 2,208h) & Week-ahead (`H = 168`, 13 blocks = 2,184h) | Day-ahead European wholesale market bidding (`H = 24`) and week-ahead distribution scheduling & maintenance planning (`H = 168`). |
| UCI #1175 (PGCB Bangladesh) | `demand_mw` — national hourly power demand across Bangladesh's grid (MW; with `load_shedding` metadata) | Hourly (`1h`); Day-ahead (`H = 24`, 61 non-overlapping blocks = 1,464h) & Week-ahead (`H = 168`, 8 blocks = 1,344h) | Day-ahead thermal dispatch & spinning-reserve sizing (`H = 24`) and week-ahead fuel procurement under pre-monsoon heatwaves (`H = 168`). |

---

## 2. Data and Preparation

### 2.1 Dataset Description

**Table 4**  
*Dataset Provenance, Dimensions, Auxiliary Variables, and Licensing*

| Attribute | UCI #321 — Portugal (LD2011_2014) | UCI #1175 — Bangladesh (PGCB) |
| :--- | :--- | :--- |
| Source / Repository | UCI Machine Learning Repository, ID #321 (Trindade, 2015); DOI: `10.24432/C58C86` | UCI Machine Learning Repository, ID #1175 (PGCB, n.d.); raw `PGCB_date_power_demand.xlsx` |
| Access Date | [Access Date: YYYY-MM-DD] | [Access Date: YYYY-MM-DD] |
| Raw Time Span | `2011-01-01 00:15:00` to `2015-01-01 00:00:00` (4 calendar years) | `2015-04-19 00:00:00` to `2025-06-17 12:00:00` (>10 years) |
| Cleaned Analysis Span | `2012-01-01 00:00:00` to `2014-12-31 23:00:00` (3 full uniform years) | `2023-01-01 00:00:00` to `2025-05-31 23:00:00` (29 full modern months; full cleaned archive `2015-04-19 00:00:00`..`2025-06-17 12:00:00`) |
| Raw vs. Target Frequency | 15-minute mean power (kW) → resampled to strict `1h` energy (`kW / 4 / 1000 = MWh`) | Irregular/nominal hourly workbook → aligned to strict monotonic `1h` power (`MW`) |
| Observations Before Cleaning | 140,256 rows × 370 client columns (comma decimals) | 92,650 rows × 15 columns (`datetime` + 14 feature columns) |
| Observations After Cleaning | 26,304 hourly rows (0 NaNs; 311 continuous clients) | 89,101 hourly archive rows (0 NaNs); 21,168h modeling window |
| Auxiliary Variables | `active_clients` (constant 311), `is_dst_adjusted` (boolean) | `generation_mw`, `load_shedding`, `is_interpolated`, `is_outlier_corrected`, `has_loadshedding` |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) | UCI Machine Learning Repository / CC BY 4.0 open research terms |

### 2.2 Cleaning and Exploration

**Table 5**  
*Data Quality Issues, Cleaning Actions, and Statistical Rationale*

| Dataset | Observed Data Issue | Cleaning Action and Statistical Reason |
| :--- | :--- | :--- |
| UCI #321 | European comma decimals & `;`-delimited text (711 MB); power in 15-min kW | Parsed with `sep=";"`, `decimal=","`, converted via `kW / 4.0 / 1000.0 → MWh`, and summed with `resample("h", closed="right", label="left")` so `00:15..01:00` aligns to hour `00:00` (eliminating interval-ending shift). |
| UCI #321 | Zero-padded 2011 pre-onboarding & 9 intermittent meters out of 370 clients | Restricted window to `2012-01-01..2014-12-31` and excluded 50 late entrants + 9 meters (`>5%` zeros or `>96` consecutive zero slots: `MT_001, MT_066, MT_130–132, MT_223, MT_288, MT_347–348`), leaving 311 continuous meters with zero artificial step jumps. |
| UCI #321 | Portugal DST shifts (zeroed March `01:00–01:45`; doubled October `01:00–01:45`) | Fixed pre-resampling at 15-min resolution (24 slots → 12 flagged hours): linearly interpolated March gaps and halved October double-sums, raising min hourly load from 28.01 to 75.23 MWh. |
| PGCB #1175 | Unsorted timestamps, `:30` off-grid rows, and conflicting duplicate entries | Sorted chronologically, dropped 4,181 `:30` rows, and resolved **423 duplicate rows removed across 373 duplicate timestamps** (comprising 155 exact duplicates, 9 mis-stamped `00:00` peaks, and remaining tie-breaks via minimum grid balance error `\|demand - (gen + ls)\| + 0.5\|demand - local_168h_med\|`). |
| PGCB #1175 | 1,055 missing hours across 232 gaps (max 517h in Jan–Feb 2017) | Imputed `<= 6h` gaps linearly and `> 6h` gaps via level-scaled `(dow, hour)` donor profiles (`±14d/±28d`). Modeling window (`2023–2025`) excludes the 517h 2017 gap and achieves `0` imputed hours in Test. |
| PGCB #1175 | Severe logging typos (`64,526,500 MW` gen; `117,000 MW` demand; missing leading digits) | Applied physical bounds + 168h rolling-MAD balance filter, correcting 57 demand, 11 gen, and 13 load-shedding typos while explicitly preserving the real `2022-10-04` national blackout (7 hours, max 7,852 MW deficit). |

- **UCI #321 Preprocessing:** The raw `LD2011_2014.txt` file (`678.1 MB`, `140,256 × 370` clients) uses European comma decimals and reports 15-minute average power in kW across 2011–2014 (Trindade, 2015). Exploratory inspection established that 2011 included only 158–160 active meters prior to a bulk onboarding of 160 clients on `2012-01-01`. To avoid structural step discontinuities from zero-padded late entrants, we restricted the series to `2012-01-01 00:00`–`2014-12-31 23:00` (`26,304` hours = 3 full years) and retained **311 continuously active clients** (excluding 50 late entrants and 9 meters failing `zero_fraction <= 0.05` or `max_consecutive_zero_slots <= 96`: `MT_001, MT_066, MT_130, MT_131, MT_132, MT_223, MT_288, MT_347, MT_348`). Energy was converted via `kW / 4.0 / 1000.0 → MWh`. Crucially, Portugal DST anomalies were corrected at the 15-minute level prior to hourly resampling (`24` slots → `12` flagged hours): March spring-forward `01:00–01:45` zeros were linearly interpolated and October fall-back `01:00–01:45` double-sums were halved, lifting minimum hourly load from `28.01` to `75.23 MWh` without distorting mean (`203.04 MWh`) or median (`210.04 MWh`) consumption.
- **UCI #1175 (PGCB) Preprocessing:** The raw `PGCB_date_power_demand.xlsx` file (`92,650` rows × `15` columns, consisting of `datetime` plus 14 feature columns; PGCB, n.d.) was chronologically unsorted and exhibited `4,181` off-grid `:30` entries and **`423` duplicate rows removed across `373` duplicate timestamps** (`155` exact duplicates, `9` mis-stamped `00:00` peak rows, and remaining conflicting records resolved by minimizing `|demand - (gen + ls)| + 0.5|demand - local_168h_med|`). Across the resulting `89,101`-hour grid, `1,055` missing hours (`232` gaps, max `517h` in Jan–Feb 2017) were imputed linearly for gaps `<= 6h` and via level-scaled `(day_of_week, hour)` donor profiles (`±14d/±28d`) for longer outages. Extreme clerical typos—such as `generation_mw = 64,526,500 MW` (`2023-01-15 04:00`), `demand_mw = 117,000 MW` (`2023-10-11 03:00`), and dropped leading digits—were repaired via physical bounds and 168h rolling-MAD checks (`57` demand, `11` generation, and `13` load-shedding edits), reducing raw `demand_mw` excess kurtosis from `183.58` to `-0.4610` while explicitly preserving the genuine `2022-10-04` national grid blackout (`7` hours, peak deficit `7,852 MW`).

**Table 6**  
*UCI #321 (Portugal) Distribution Summary Before vs. After DST Cleaning*

| Statistic (UCI #321, MWh) | Pre-DST Hourly Aggregate | Cleaned Hourly Output |
| :--- | ---: | ---: |
| Observations (Hours) | 26,304 | 26,304 |
| Mean (MWh) | 203.04 | 203.04 |
| Std. Dev. (MWh) | 79.67 | 79.66 |
| Minimum (MWh) | 28.01 | 75.23 |
| 25th Percentile (Q1) | 126.68 | 126.67 |
| Median (Q2) | 210.04 | 210.04 |
| 75th Percentile (Q3) | 249.30 | 249.30 |
| Maximum (MWh) | 445.67 | 445.67 |
| IQR (MWh) | 122.62 | 122.63 |
| Coeff. of Variation (CV) | 0.3924 | 0.3923 |
| Skewness | 0.4357 | 0.4369 |
| Excess Kurtosis | -0.6951 | -0.6961 |
| Zero-Value Hours | 0 | 0 |

**Table 7**  
*UCI #1175 (PGCB Bangladesh) Distribution Summary Before vs. After Cleaning*

| Statistic (PGCB #1175, MW) | Raw Demand | Cleaned Demand | Raw Generation | Cleaned Generation |
| :--- | ---: | ---: | ---: | ---: |
| Observations | 92,650 | 89,101 | 92,650 | 89,101 |
| Mean (MW) | 8,819.65 | 8,749.24 | 9,429.38 | 8,666.09 |
| Std. Dev. (MW) | 2,772.15 | 2,609.49 | 211,975.94 | 2,483.81 |
| Minimum (MW) | 6.00 | 1,759.00 | 73.00 | 1,759.00 |
| Median (MW) | 8,422.00 | 8,352.00 | 8,412.00 | 8,341.50 |
| Maximum (MW) | 156,050.00 | 17,200.00 | 64,526,500.00 | 16,603.00 |
| IQR (MW) | 3,820.75 | 3,823.00 | 3,741.23 | 3,751.00 |
| CV (Std / Mean) | 0.3143 | 0.2983 | 22.4804 | 0.2866 |
| Skewness | 4.7138 | 0.4647 | 304.3217 | 0.3602 |
| Excess Kurtosis | 183.58 | -0.4610 | 92,624.44 | -0.5935 |

Following IS104IU Lectures 04 and 07, all structural diagnostics were computed strictly on `train_only` (Figures 1–7). On **UCI #321**, rolling 24-hour seasonal amplitude scales linearly with trend level (`r = +0.9772`), and multiplicative decomposition reduces reconstructed original-unit residual variance by **2.95×** (`165.21` vs. `487.08 MWh²`), mandating **Multiplicative Holt-Winters**. Conversely, on **PGCB #1175**, hot summer nights compress intraday swings (`r = -0.3154`), and additive decomposition achieves lower residual variance (`365,955.28` vs. `414,232.22 MW²`), mandating **Additive Holt-Winters**. Raw `train_only` ACF peaks strongly at lag 24 on both grids (`0.9870` on UCI #321; `0.9065` on PGCB #1175), confirming `s = 24` and `period_len = 24`, while lag-168 weekly autocorrelation is far stronger in Portugal (`0.9605`) than in Bangladesh (`0.7146`). Applying Lecture 07 stepwise differencing (`D = 1` at `s = 24` first, then regular `d = 1`) cuts residual variance by **3.8×** on UCI #321 (`146.48 → 38.41 MWh²`, `ADF = -35.49, p < 1e-300`) and **12.4×** on PGCB (`1,026,628 → 83,088 MW²`, `ADF = -35.85, p < 1e-300`), leaving sharp negative lag-24 spikes (`-0.3755` / `-0.4606`) characteristic of an `SMA(1)` process. Note that per `.agents/rules/project-spec.md`, stationarity testing used ADF (with both constant `c` and constant+trend `ct`) rather than an additional KPSS test; notably, on UCI #321 `raw_trend_ct` `p = 0.1326` fails to reject trend non-stationarity until differencing (`D = 1, d = 1`) renders the series strongly stationary.

**Table 8**  
*Strictly Train-Only Lecture 04 Decomposition, ACF/PACF, and Lecture 07 ADF Diagnostics*

| Diagnostic (Strictly Train-Only) | UCI #321 (Portugal) | UCI #1175 (PGCB Bangladesh) |
| :--- | ---: | ---: |
| Train Sample Size (Hours) | 21,888 (`2012-01`..`2014-06`) | 17,544 (`2023-01`..`2024-12`) |
| Additive Resid. Variance (orig. units) | 487.08 | 365,955.28 |
| Multiplicative Reconstructed Resid. Var. | 165.21 | 414,232.22 |
| Rolling 24h Amplitude vs. Level Corr. (r) | +0.9772 | -0.3154 |
| Lecture 04 Recommended HW Seasonality | **Multiplicative** (2.95× lower var.) | **Additive** (lower orig. var.) |
| Raw ACF: Lag 1 / Lag 24 / Lag 48 / Lag 168 | 0.9574 / 0.9870 / 0.9778 / 0.9605 | 0.9802 / 0.9065 / 0.8443 / 0.7146 |
| ADF Raw (const) stat / p-value / var | -2.94 / 0.0409 / 6,120.0 | -4.32 / 0.0004 / 5,621,484.9 |
| ADF Raw (const+trend `ct`) stat / p-value | -3.00 / 0.1326 | -4.29 / 0.0033 |
| ADF After D=1 (s=24) stat / p / var | -27.16 / < 1e-300 / 146.48 | -21.68 / < 1e-300 / 1,026,628.0 |
| ADF After D=1, d=1 stat / p / var | -35.49 / < 1e-300 / 38.41 | -35.85 / < 1e-300 / 83,087.9 |
| Diff (D=1, d=1) ACF(1) / ACF(24) / ACF(168) | -0.1589 / -0.3755 / +0.1362 | +0.0973 / -0.4606 / +0.1433 |
| Recommended SARIMA Diff & SparseTSF Period | `D=1, d=1, s=24`; `period_len=24` | `D=1, d=1, s=24`; `period_len=24` |

![Figure 1: Hourly Time Series Overview & Split Boundaries](../outputs/figures/eda_timeseries_overview.png)
**Figure 1.** *Full hourly load trajectories, regime shifts, load-shedding intensity, and chronological Train/Val/Test boundaries for UCI #321 and PGCB #1175.*

![Figure 2: Diurnal, Weekly, and Monthly Seasonal Profiles](../outputs/figures/eda_seasonal_profiles.png)
**Figure 2.** *Multi-scale seasonal signatures across both grids (Portugal Sat–Sun industrial drop vs. Bangladesh Fri–Sat weekend dip and winter-to-summer cooling surge).*

![Figure 3: UCI #321 Lecture 04 Decomposition](../outputs/figures/eda_uci321_decomposition.png)
**Figure 3.** *UCI #321 train-only Lecture 04 decomposition (`r = +0.9772`, Multiplicative reduces residual variance 2.95× vs. Additive).*

![Figure 4: PGCB #1175 Lecture 04 Decomposition](../outputs/figures/eda_pgcb1175_decomposition.png)
**Figure 4.** *PGCB #1175 train-only Lecture 04 decomposition (`r = -0.3154`, Additive achieves lower original-unit residual variance than Multiplicative).*

![Figure 5: UCI #321 Train-Only ACF and PACF](../outputs/figures/eda_uci321_acf_pacf.png)
**Figure 5.** *UCI #321 train-only ACF and PACF before and after `(D = 1, d = 1)` differencing, showing strong `ACF(24) = 0.9870`, `ACF(168) = 0.9605`, and post-diff `SMA(1)` spike (`-0.3755`).*

![Figure 6: PGCB #1175 Train-Only ACF and PACF](../outputs/figures/eda_pgcb1175_acf_pacf.png)
**Figure 6.** *PGCB #1175 train-only ACF and PACF before and after `(D = 1, d = 1)` differencing, showing `ACF(24) = 0.9065`, weaker `ACF(168) = 0.7146`, and post-diff `SMA(1)` spike (`-0.4606`).*

![Figure 7: Stepwise Lecture 07 Stationarity Verification](../outputs/figures/eda_stationarity_differencing.png)
**Figure 7.** *Lecture 07 stepwise differencing (`D = 1` seasonal first, then `d = 1` regular) and train-only ADF stationarity statistics.*

### 2.3 Two-Dataset Comparison

**Table 9**  
*Cross-Dataset Comparison and Comparability Insights*

| Comparison Dimension | UCI #321 (Portugal) | UCI #1175 (PGCB Bangladesh) | Comparability & Modeling Implication |
| :--- | :--- | :--- | :--- |
| Grid Maturity & Aggregation | 311 continuous European utility clients (distribution aggregate, MWh) | National-scale developing grid generation & demand (MW) | Both share identical `1h` frequency and `s = 24` diurnal physics while contrasting stability vs. supply stress. |
| Mean Level & Dispersion (CV) | Mean `203.04` MWh, CV `0.3923` | Full archive mean `8,749.24` MW (CV `0.2983`); 2023–25 Train mean `11,129.3` MW | Scale-free metrics (`MAPE`, `MASE`, `StandardScaler`) enable rigorous cross-grid benchmarking across MWh and MW. |
| Trend & Structural Drift | Mild downward macro drift (`210.99 → 197.88` MWh from 2012 to 2014) | Secular `~2×` demand growth (`5,878 → 11,580` MW, 2015–2025) + winter-to-summer surge | Isolating PGCB `2023-01..2025-05` harmonizes training span (`21,888h` vs. `17,544h`) and modern tariff/deficit regime. |
| Diurnal Variance Scaling (L04) | Strong positive scaling (`r = +0.9772`) → Multiplicative | Negative amplitude-level corr (`r = -0.3154`) → Additive | Tests whether Lecture 04's variance rule correctly separates multiplicative European vs. additive tropical load. |
| Weekly Calendar Structure | High `ACF(168) = 0.9605`; sharp Sat–Sun industrial drop (~35%) | Lower `ACF(168) = 0.7146`; milder Fri–Sat weekend dip | Directly probes single-seasonal (`s = 24`) classical leakage vs. SparseTSF 30-day cross-period harmonics. |
| Exogenous & Supply Constraints | Zero supply rationing; smooth weather/calendar transitions | Active load shedding in `63.18%` of H=24 Test + *Kalbaishakhi* storms | Exposes how univariate models behave under capacity ceilings vs. sudden weather-driven demand collapses. |

Pairing UCI #321 and PGCB #1175 provides a natural controlled contrast across grid engineering regimes. First, **scale-normalized comparability** holds cleanly: both series share strict 1-hour sampling and 24-hour diurnal cycles driven by human work-rest schedules, and scale-free metrics (`MAPE`, `MASE`) bridge MWh vs. MW units. Second, **three structural insights** emerge directly from EDA: (i) UCI #321 exhibits a pronounced Saturday–Sunday industrial drop (~35% peak reduction) creating sharp weekday-weekend boundary transitions, whereas PGCB #1175 exhibits a gentler Friday-centered weekend dip alongside massive seasonal cooling growth (`Jan ~8.5 GW → May ~13.2 GW`); (ii) PGCB's `2015–2022` secular `2×` load expansion and `2017` 517h outage would confound stationary models, motivating our `2023-01..2025-05` modern-regime window where load shedding exceeds 56% of Train hours and Test contains zero imputed/corrected hours; and (iii) the wide gap in `ACF(168)` (`0.9605` vs. `0.7146`) foreshadows why multi-week neural harmonics dominate Portugal at every horizon while short-term differencing remains competitive on 1-day-ahead Bangladesh demand.

---

## 3. Forecast Design

To guarantee fair out-of-sample benchmarking, all four models share identical chronological Train/Val/Test boundaries and identical non-overlapping rolling-origin evaluation blocks (`src/eval_utils.py`). On UCI #321, Train spans 30 months (`21,888h`), Val spans Q3 2014 (`2,208h`), and Test spans Q4 2014 (`2,208h`). On PGCB #1175, Train spans two full calendar years (`2023–2024`, `17,544h`), Val spans Q1 2025 (`2,160h`), and Test spans Apr–May 2025 (`1,464h`). Crucially, even though `01_clean_and_align.py` used symmetric `±14d` donor windows when filling missing archive hours, verification on the final parquets confirms Val has only 4 isolated 1-hour gaps (filled strictly from `t ± 1h`) and Test has **zero** imputed or outlier-corrected hours on either dataset—ensuring 100% pure observed Test ground truth and zero temporal leakage. Furthermore, for SparseTSF's first Test origin (`2014-10-01 00:00` and `2025-04-01 00:00`), the `seq_len = 720` lookback draws strictly from the final 30 days of Validation (`2014-09-01..30` and `2025-03-02..31`).

**Table 10**  
*Forecast Design and Anti-Leakage Specifications*

| Design Item | Project Specification & Anti-Leakage Enforcement |
| :--- | :--- |
| Forecasting Horizons | `H = 24` hours (1-day ahead economic dispatch) and `H = 168` hours (7-day ahead unit commitment); shared across all 4 models. |
| Evaluation Origin Protocol | Strict non-overlapping rolling-origin Test blocks (`eval_utils.get_non_overlapping_blocks`): `92 × H=24` (`2,208h`) and `13 × H=168` (`2,184h`) on UCI #321; `61 × H=24` (`1,464h`) and `8 × H=168` (`1,344h`) on PGCB #1175. |
| Chronological Split Integrity | Strict calendar contiguity (`val_start = train_end + 1h`, `test_start = val_end + 1h`), zero random shuffling, zero imputed hours (`0`) in either Test set. |
| Anti-Leakage Parameter Estimation | Lecture 04 decomposition, ACF/PACF, ADF differencing, MASE `s=24` denominator, `StandardScaler(mean, std)`, ETS smoothing parameters, and SARIMA MLE parameters/σ² are fit **strictly on Train**. |
| Validation & Model Selection | Holt-Winters damped vs. undamped trend and SparseTSF early stopping (`patience = 7`) use **Validation only**; SARIMA order selection uses **Train BIC** among stationary/invertible candidates. |
| Causal Filtering & Lookback | Classical models use single-pass causal state filtering (`smooth`/`filter`) with frozen Train parameters (verified `0.000e+00` identical to refitting on `full[:origin]`). SparseTSF's first Test origin draws its `seq_len = 720` lookback strictly from the final 30 days of Validation. |
| Deterministic Reproducibility | Global `SEED = 42`; SparseTSF uses `torch.use_deterministic_algorithms(True)` across 5 deterministic seeds `[42, 43, 44, 45, 46]`. |

**Table 11**  
*Chronological Train, Validation, and Test Windows Across Both Datasets*

| Dataset | Split | Start Timestamp | End Timestamp | Hours | Days | Imputed Hrs | Role / Evaluation Blocks |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| UCI #321 | Train | 2012-01-01 00:00:00 | 2014-06-30 23:00:00 | 21,888 | 912 | 0 | EDA, scalers, MLE / ETS / neural weights |
| UCI #321 | Validation | 2014-07-01 00:00:00 | 2014-09-30 23:00:00 | 2,208 | 92 | 0 | HW damping selection, PI σ_h, early stopping |
| UCI #321 | Test | 2014-10-01 00:00:00 | 2014-12-31 23:00:00 | 2,208 | 92 | 0 | 92×H=24 (2,208h); 13×H=168 (2,184h) |
| PGCB #1175 | Train | 2023-01-01 00:00:00 | 2024-12-31 23:00:00 | 17,544 | 731 | 34 | EDA, scalers, MLE / ETS / neural weights |
| PGCB #1175 | Validation | 2025-01-01 00:00:00 | 2025-03-31 23:00:00 | 2,160 | 90 | 4 | HW damping selection, PI σ_h, early stopping |
| PGCB #1175 | Test | 2025-04-01 00:00:00 | 2025-05-31 23:00:00 | 1,464 | 61 | 0 | 61×H=24 (1,464h); 8×H=168 (1,344h) |

---

## 4. Forecasting Methods

**Table 12**  
*Structured Overview of Evaluated Forecasting Methods*

| Method | Role in Course | Purpose | Key Assumptions | Parameters / Training | Forecast Generation Procedure |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Seasonal Naive (`s = 24`) | Lecture 02 Benchmark | Zero-parameter diurnal persistence baseline defining MASE denominator (`s = 24`). | Next 24h cycle repeats the most recent observed 24h profile identically. | 0 trainable parameters; Train `mase_scale_s24` computed strictly on Train. | For origin t0 and step h ≥ 1, output y_{t0 + ((h - 1) mod 24) - 23}. |
| Holt-Winters ETS | Lectures 03 & 04 Core Statistical | Capture adaptive level, damped trend, and diurnal seasonality (`s = 24`). | Exponentially decaying state weights; additive vs. multiplicative seasonal variance (L04). | 4 smoothing params (α, β, γ, φ) fit on Train; damping chosen on Val. | Causal state smoothing via `ETSModel.smooth(train_params)`; dynamic H-step recursion from t0. |
| Box-Jenkins SARIMA | Lecture 07 Core Statistical | Model differenced AR/MA & seasonal dynamics with exact Kalman prediction intervals. | Stationarity after (D=1, d=1); invertible polynomial roots (\|z\| > 1); Gaussian innovations. | 5 params (`p,q,P,Q` + σ²) via MLE on Train; lowest Train BIC among 6 candidates. | Single-pass `SARIMAX.filter(train_params)` across full span; exact Kalman H-step mean & 95% CI. |
| SparseTSF | SOTA Neural (`ICML 2024 Oral`, `<1k` params) | Direct multi-step cross-period forecasting across 30 historical days (`L = 720`). | Locally stationary around window mean; cross-day phase invariance across 24 hourly sub-series. | 55 (`H=24`) / 235 (`H=168`) params; Train `StandardScaler`; Adam + CosineLR + Val early stopping (5 seeds). | Center by `seq_mean`, apply 25-tap `Conv1d` + skip, downsample `720/24=30`, shared `Linear(30, seg_y)`, upsample + restore mean. |

### 4.1 Seasonal Naive (s = 24)

**Mathematical Formulation:**

$$\hat{y}_{t_0 + h \mid t_0} = y_{t_0 + ((h - 1) \bmod 24) - 23}, \quad h = 1, \dots, H$$

where $t_0$ is the forecast origin, $s = 24$ is the diurnal seasonal period, and $H \in \{24, 168\}$. The Train-only `MASE` denominator is $\text{MAE}_{\text{Train, Naive24}} = \frac{1}{T_{\text{tr}} - 24} \sum_{t=25}^{T_{\text{tr}}} |y_t - y_{t-24}|$ (`6.940 MWh` on UCI #321; `669.571 MW` on PGCB #1175).

```python
# Seasonal Naive (s = 24) forecast at rolling origin pos (src/03_models_classical.py)
for h in (24, 168):
    for pos in test_blocks['origin_positions']:
        last_24 = series_vals[pos - 24 : pos]
        y_pred = np.tile(last_24, h // 24)
```

- **Strengths:** Zero parameters, instant computation, transparent baseline that beats more complex models whenever sudden trend extrapolation misfires.
- **Weaknesses:** Cannot adapt to weekly weekday-weekend shifts (`H = 24` Sat/Mon) or sustained warming trends.

### 4.2 Holt-Winters Exponential Smoothing

Holt-Winters Exponential Smoothing (IS104IU Lecture 03; Hyndman & Athanasopoulos, 2021) models time series through recursive level (l_t), trend (b_t), and seasonal (s_t, period m = 24) components. Guided by Lecture 04 variance checks, we evaluated four state-space `ETSModel` specifications on Train and selected damped vs. undamped trend strictly by lowest average Validation MASE across `H = 24` and `H = 168`. On UCI #321, **`ETS(A,Ad,M)`** (`mul_damped`, α = 0.780, γ = 0.214, φ = 0.800) beat `mul_undamped` on Val MASE (`2.288` vs. `2.343`). On PGCB #1175, **`ETS(A,Ad,A)`** (`add_damped`, α = 0.845, γ = 0.155, φ = 0.830) beat `add_undamped` on Val MASE (`0.818` vs. `0.853`). Across both datasets, **Lecture 04's Train-only seasonal choice was 100% validated out-of-sample**: Multiplicative beat Additive by **27.6% H=24 MAE** on UCI #321 (`10.98` vs. `15.17 MWh`), while Additive beat Multiplicative on PGCB #1175 (`1,134.75` vs. `1,157.33 MW` at `H = 24`; `1,304.18` vs. `1,341.71 MW` at `H = 168`).

**State-Space Equations (`ETS(A,Ad,A)` Additive & `ETS(A,Ad,M)` Multiplicative Damped-Trend, $m = 24$):**

- **Additive (`PGCB #1175`):**
  $$\hat{y}_{t+h\mid t} = \ell_t + (\phi + \phi^2 + \dots + \phi^h)b_t + s_{t+h-m(k+1)}$$
  $$\ell_t = \alpha(y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + \phi b_{t-1}), \quad b_t = \beta(\ell_t - \ell_{t-1}) + (1-\beta)\phi b_{t-1}, \quad s_t = \gamma(y_t - \ell_{t-1} - \phi b_{t-1}) + (1-\gamma)s_{t-m}$$
- **Multiplicative (`UCI #321`):**
  $$\hat{y}_{t+h\mid t} = \left(\ell_t + (\phi + \phi^2 + \dots + \phi^h)b_t\right) s_{t+h-m(k+1)}$$
  $$\ell_t = \alpha(y_t / s_{t-m}) + (1-\alpha)(\ell_{t-1} + \phi b_{t-1}), \quad s_t = \gamma\frac{y_t}{\ell_{t-1} + \phi b_{t-1}} + (1-\gamma)s_{t-m}$$

where $\ell_t$ is local level, $b_t$ is trend slope, $s_t$ is the 24-hour seasonal state, $\alpha, \beta, \gamma \in (0,1)$ are smoothing parameters, and $\phi \in (0,1]$ is the trend damping factor.

```python
# Holt-Winters ETS state-space fit on Train & causal smoothing (src/03_models_classical.py)
mod_tr = ETSModel(train_s, error='add', trend='add', damped_trend=damped,
                  seasonal=seas_mode, seasonal_periods=24, initialization_method='heuristic')
res_tr = mod_tr.fit(disp=False, maxiter=100)
res_full = ETSModel(series_window, error='add', trend='add', damped_trend=damped,
                    seasonal=seas_mode, seasonal_periods=24).smooth(res_tr.params)
```

**Table 13**  
*Holt-Winters Train/Validation Variant Selection and Smoothing Parameters*

| Dataset | ETS Spec | Train AIC | Val MAE (H=24) | Val MAE (H=168) | α | β | γ | φ | Fit Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UCI #321 | ETS(A,Ad,A) | 146,222.7 | 18.85 | 19.23 | 0.781 | 0.00008 | 0.219 | 0.800 | 1.69s |
| UCI #321 | ETS(A,Ad,M) *(Selected)* | 140,135.6 | 14.86 | 16.90 | 0.780 | 0.00008 | 0.214 | 0.800 | 2.12s |
| UCI #321 | ETS(A,A,A) | 146,262.4 | 18.92 | 19.62 | 0.781 | 0.00016 | 0.219 | — | 2.02s |
| UCI #321 | ETS(A,A,M) | 140,120.7 | 14.94 | 17.58 | 0.781 | 0.00011 | 0.214 | — | 1.86s |
| PGCB #1175 | ETS(A,Ad,A) *(Selected)* | 246,495.0 | 494.10 | 601.37 | 0.845 | 0.00008 | 0.155 | 0.830 | 0.40s |
| PGCB #1175 | ETS(A,Ad,M) | 248,912.2 | 503.73 | 579.30 | 0.852 | 0.00009 | 0.148 | 0.800 | 0.41s |
| PGCB #1175 | ETS(A,A,A) | 246,576.3 | 520.01 | 622.70 | 0.845 | 0.00008 | 0.147 | — | 0.29s |
| PGCB #1175 | ETS(A,A,M) | 248,914.2 | 504.06 | 580.13 | 0.852 | 0.00009 | 0.148 | — | 0.31s |

- **Strengths:** Ultra-fast estimation (`0.40s–2.12s`), physically interpretable components, and damped trend prevents `H = 168` explosion on PGCB #1175 (`1,304.18 MW` vs. SARIMA `1,393.02 MW`).
- **Weaknesses:** Single seasonal period (`s = 24`) misses 168-hour weekly cycles (`LB Q(24) p < 1e-300`), and Validation-calibrated Gaussian PIs under-cover when Test variance spikes (`66.8%` / `57.4%` on PGCB).

### 4.3 Box-Jenkins SARIMA

Following IS104IU Lecture 07 (Box et al., 2015), we estimated six `SARIMA(p, 1, q)(P, 1, Q, 24)` candidates via Maximum Likelihood Estimation (`SARIMAX`) on `train_only` and audited every fit for optimizer convergence and strict stationarity/invertibility (`|root| > 1.0`). On UCI #321, `SARIMA(1,1,2)(0,1,1,24)` achieved a slightly lower nominal Train BIC (`134,648.46`) but failed invertibility (`min |MA root| = 0.999995 < 1.0`, boundary cancellation) and was **rejected**. Among strictly stationary and invertible candidates, **`SARIMA(1,1,1)(1,1,1,24)`** achieved the lowest Train BIC on **both** UCI #321 (`134,879.16`) and PGCB #1175 (`239,760.54`). Transparent inspection of Table 15 reveals two important statistical nuances: (1) on UCI #321, non-seasonal `ar.L1` (`p = 0.1924`) and `ma.L1` (`p = 0.7016`) are individually non-significant because the 6-model candidate grid omitted `SARIMA(0,1,1)(1,1,1,24)`, whereas seasonal `ar.S.L24` and `ma.S.L24` are highly significant (`p < 1e-160`); and (2) while `SARIMA(1,1,1)(1,1,1,24)` completely whitens lag-1 and lag-24 Train correlations (`|ACF| <= 0.0040`), both grids fail Ljung-Box `Q(24) p > 0.05` (`Q = 1,104.5, p = 1.91e-221` on UCI #321; `Q = 134.4, p = 5.89e-19` on PGCB #1175) due to **unmodeled weekly seasonality at lag 168** (`resid ACF(168) = +0.1148` and `+0.1170`, respectively) combined with extreme chi-square statistical power at `N ≈ 17,500–21,800` observations (where even tiny `|ACF| ≈ 0.02` exceeds the `±0.013` significance band). Jarque-Bera tests (`p < 1e-300`) also confirm heavy-tailed residuals caused by holiday transitions and storm shocks.

**Lag-Polynomial Equation (`SARIMA(p, d, q)(P, D, Q)_s` with $d = 1, D = 1, s = 24$):**

$$(1 - \phi_1 B)(1 - \Phi_1 B^{24})(1 - B)(1 - B^{24}) y_t = (1 + \theta_1 B)(1 + \Theta_1 B^{24}) \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)$$

where $B$ is the backshift operator ($B^k y_t = y_{t-k}$), $(1 - B)$ and $(1 - B^{24})$ enforce regular and diurnal differencing, $\phi_1, \theta_1$ govern hourly short-memory autocorrelation, $\Phi_1, \Theta_1$ govern 24-hour seasonal persistence, and $\sigma^2$ is innovation variance.

```python
# Box-Jenkins SARIMA MLE on Train & frozen Kalman filter (src/03_models_classical.py)
mod = SARIMAX(train_s, order=(1,1,1), seasonal_order=(1,1,1,24),
              enforce_stationarity=False, enforce_invertibility=False, simple_differencing=True)
res = mod.fit(disp=False, low_memory=True, maxiter=40)
assert np.all(np.abs(res.arroots) > 1.0) and np.all(np.abs(res.maroots) > 1.0)
res_full = SARIMAX(series_window, order=(1,1,1), seasonal_order=(1,1,1,24),
                   concentrate_scale=False).filter(np.append(res.params, res.scale))
```

**Table 14**  
*Box-Jenkins SARIMA Candidate Grid, Root Audit, and Train AIC/BIC Selection*

| Dataset | Candidate Specification | Params | Stat. | Inv. | Min \|AR Root\| | Min \|MA Root\| | Train AIC | Train BIC | Fit Time |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| UCI #321 | `SARIMA(0, 1, 1)x(0, 1, 1, 24)` | 3 | Yes | Yes | — | 1.017469 | 135,477.15 | 135,501.12 | 15.8s |
| UCI #321 | `SARIMA(1, 1, 1)x(0, 1, 1, 24)` | 4 | Yes | Yes | 7.500 | 1.017414 | 135,475.08 | 135,507.05 | 32.7s |
| UCI #321 | `SARIMA(2, 1, 1)x(0, 1, 1, 24)` | 5 | Yes | Yes | 2.585 | 1.017437 | 135,477.42 | 135,517.38 | 30.3s |
| UCI #321 | `SARIMA(1, 1, 2)x(0, 1, 1, 24)` | 5 | Yes | **No** | 1.090 | 0.999995 | 134,608.50 | 134,648.46 | 125.6s |
| UCI #321 | `SARIMA(2, 1, 0)x(0, 1, 1, 24)` | 4 | Yes | Yes | 7.590 | 1.017403 | 135,477.66 | 135,509.63 | 10.7s |
| UCI #321 | `SARIMA(1, 1, 1)x(1, 1, 1, 24)` *(Selected)* | 5 | Yes | Yes | 1.058 | 1.008299 | 134,839.21 | 134,879.16 | 22.8s |
| PGCB #1175 | `SARIMA(0, 1, 1)x(0, 1, 1, 24)` | 3 | Yes | Yes | — | 1.008716 | 239,797.69 | 239,821.00 | 5.7s |
| PGCB #1175 | `SARIMA(1, 1, 1)x(0, 1, 1, 24)` | 4 | Yes | Yes | 3.093 | 1.008774 | 239,756.15 | 239,787.23 | 10.9s |
| PGCB #1175 | `SARIMA(2, 1, 1)x(0, 1, 1, 24)` | 5 | Yes | Yes | 2.770 | 1.008789 | 239,738.42 | 239,777.27 | 16.9s |
| PGCB #1175 | `SARIMA(1, 1, 2)x(0, 1, 1, 24)` | 5 | Yes | Yes | 15.431 | 1.008787 | 239,730.85 | 239,769.70 | 21.5s |
| PGCB #1175 | `SARIMA(2, 1, 0)x(0, 1, 1, 24)` | 4 | Yes | Yes | 3.655 | 1.008802 | 239,745.58 | 239,776.65 | 7.6s |
| PGCB #1175 | `SARIMA(1, 1, 1)x(1, 1, 1, 24)` *(Selected)* | 5 | Yes | Yes | 1.128 | 1.007864 | 239,721.69 | 239,760.54 | 13.0s |

**Table 15**  
*Selected SARIMA(1,1,1)(1,1,1,24) MLE Parameter Estimates and z-Statistics*

| Dataset | Parameter | MLE Estimate | Std. Error | z-Statistic | p-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| UCI #321 | ar.L1 | -0.0801 | 0.0615 | -1.30 | 0.1924 |
| UCI #321 | ma.L1 | -0.0236 | 0.0617 | -0.38 | 0.7016 |
| UCI #321 | ar.S.L24 | 0.2570 | 0.0095 | +27.19 | 7.48e-163 |
| UCI #321 | ma.S.L24 | -0.8201 | 0.0058 | -141.68 | < 1e-300 |
| UCI #321 | sigma2 | 27.9740 | — | — | — |
| PGCB #1175 | ar.L1 | 0.3272 | 0.0427 | +7.66 | 1.79e-14 |
| PGCB #1175 | ma.L1 | -0.2108 | 0.0439 | -4.80 | 1.55e-06 |
| PGCB #1175 | ar.S.L24 | 0.0552 | 0.0091 | +6.04 | 1.55e-09 |
| PGCB #1175 | ma.S.L24 | -0.8286 | 0.0050 | -166.58 | < 1e-300 |
| PGCB #1175 | sigma2 | 51,415.6476 | — | — | — |

**Table 16**  
*Classical Model Train In-Sample and Test 1-Step Innovation Residual Diagnostics*

| Dataset | Model | Split | ACF(1 / 24 / 168) | LB Q(12) (p) | LB Q(24) (p) | LB Q(48) (p) | Jarque-Bera (p) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| UCI #321 | ETS(A,Ad,M) | Train In-Sample | +0.2454 / +0.3634 / +0.2207 | 3,510.6 (< 1e-300) | 9,357.3 (< 1e-300) | 18,101.1 (< 1e-300) | — |
| UCI #321 | ETS(A,Ad,M) | Test 1-Step | +0.2327 / +0.2572 / +0.1976 | 387.1 (2.08e-75) | 835.8 (5.55e-161) | 1,649.8 (< 1e-300) | — |
| UCI #321 | SARIMA(1, 1, 1)x(1, 1, 1, 24) | Train In-Sample | +0.0003 / -0.0040 / +0.1148 | 538.4 (3.97e-111) | 1,104.5 (1.91e-221) | 1,558.4 (4.33e-298) | 217,060 (< 1e-300) |
| UCI #321 | SARIMA(1, 1, 1)x(1, 1, 1, 24) | Test 1-Step | +0.0328 / -0.1083 / +0.1018 | 66.5 (1.42e-09) | 171.4 (3.18e-24) | 226.5 (5.45e-25) | — |
| PGCB #1175 | ETS(A,Ad,A) | Train In-Sample | +0.4067 / +0.3233 / +0.2563 | 5,169.5 (< 1e-300) | 9,323.8 (< 1e-300) | 16,195.0 (< 1e-300) | — |
| PGCB #1175 | ETS(A,Ad,A) | Test 1-Step | +0.5757 / +0.3926 / +0.2270 | 998.1 (4.75e-206) | 1,714.9 (< 1e-300) | 2,920.5 (< 1e-300) | — |
| PGCB #1175 | SARIMA(1, 1, 1)x(1, 1, 1, 24) | Train In-Sample | -0.0035 / +0.0004 / +0.1170 | 70.3 (4.22e-12) | 134.4 (5.89e-19) | 218.1 (6.59e-25) | 232,304 (< 1e-300) |
| PGCB #1175 | SARIMA(1, 1, 1)x(1, 1, 1, 24) | Test 1-Step | +0.1729 / -0.0253 / +0.0148 | 58.5 (4.30e-08) | 68.7 (3.42e-06) | 87.0 (4.86e-04) | — |

- **Strengths:** Exact analytical Kalman filtering and 95% prediction intervals; immediate `d = 1` anchoring excels at `H = 24` during abrupt heatwave shifts (`859.72 MW` MAE on PGCB).
- **Weaknesses:** Single seasonal period `s = 24` leaks weekly correlation (`ACF(168) = +0.115 / +0.117`), and `d = 1` accumulates random-walk drift over `H = 168` (`2,176 MW` Day-7 MAE on PGCB).

### 4.4 SparseTSF (ICML 2024 Oral / TPAMI 2026)

SparseTSF (Lin et al., 2024) rethinks long-horizon forecasting through **Cross-Period Sparse Forecasting**, decoupling intra-day smoothing from inter-day evolution under a `< 1,000`-parameter budget. Given a `seq_len = 720` hour (30-day) lookback window, SparseTSF: (1) subtracts the instance mean x̄ to handle local non-stationarity; (2) applies a 25-tap depthwise 1D convolution (`padding = 12`, `bias = False`) with residual skip connection to aggregate local neighborhood context; (3) downsamples the sequence by `period_len = 24` into 24 parallel hourly phase trajectories of length `seg_num_x = 720 / 24 = 30` days; (4) applies a **single bias-free shared linear layer** `Linear(30 → seg_num_y)` across all 24 phases (`55` total trainable parameters for `H = 24`, `235` parameters for `H = 168`); and (5) upsamples and restores the instance mean. Each horizon was trained across 5 deterministic seeds (`42..46`) using strictly Train-only `StandardScaler`, `Adam(lr = 0.02)`, `CosineAnnealingLR`, and Validation early stopping.

**Cross-Period Mathematical Pipeline ($L = 720, P = 24, n_x = 30, n_y = H/24$):**

1. **Instance Mean Centering:** $\tilde{x} = x - \bar{x}$, where $\bar{x} = \frac{1}{L}\sum_{i=1}^L x_i$.
2. **Intra-Period 1D Convolution + Skip:** $u = \text{Conv1d}_{k=25}(\tilde{x}) + \tilde{x}$ (25 weights, `bias = False`).
3. **Periodic Downsampling:** Reshape $u \in \mathbb{R}^{720}$ into $Z \in \mathbb{R}^{24 \times 30}$ (24 hourly phases $\times$ 30 days).
4. **Shared Sparse Cross-Period Projection:** $\hat{Y} = Z W^\top \in \mathbb{R}^{24 \times n_y}$, where $W \in \mathbb{R}^{n_y \times 30}$ is shared across all 24 phases (`30` params for `H = 24`; `210` params for `H = 168`).
5. **Upsampling & Mean Restoration:** Reshape $\hat{Y}$ back to $\mathbb{R}^H$ and add $\bar{x}$.

```python
# SparseTSF Forward Pass: <1k Params Cross-Period Forecasting (src/sparsetsf/model.py)
seq_mean = torch.mean(x, dim=1, keepdim=True)                       # [B, 1, C]
x = (x - seq_mean).permute(0, 2, 1)                                 # [B, C, L]
x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(B, C, L) + x
y = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1) # [B*C, P, 30]
y = self.linear(y)                                                  # Shared Linear(30, seg_y)
return y.permute(0, 2, 1).reshape(B, C, H).permute(0, 2, 1) + seq_mean
```

**Table 17**  
*SparseTSF Architecture, Parameter Budget (<1k), and Training Configuration*

| Configuration Item | H = 24 (Day-Ahead) | H = 168 (Week-Ahead) |
| :--- | :--- | :--- |
| Input / Period / Output Length | `seq_len = 720` (30 days), `period_len = 24` | `seq_len = 720` (30 days), `period_len = 24` |
| Cross-Period Segments | `seg_num_x = 30`, `seg_num_y = 1` | `seg_num_x = 30`, `seg_num_y = 7` |
| Parameter Breakdown (`<1k`) | `conv1d = 25`, `linear = 30` → **Total = 55** | `conv1d = 25`, `linear = 210` → **Total = 235** |
| Train-Only Scaler (UCI / PGCB) | UCI μ=201.08, σ=78.23; PGCB μ=11,129.3, σ=2,370.9 | Identical strictly Train-only `StandardScaler` parameters |
| Optimizer / Schedule / Early Stop | `Adam(lr=0.02)`, `CosineAnnealingLR(eta_min=1e-4)`, `MSELoss`, `batch_size=256`, `patience=7` | Identical optimization & Val early-stopping configuration across seeds `[42..46]` |
| Sliding Windows (UCI / PGCB) | UCI: 21,145 Train / 2,185 Val; PGCB: 16,801 / 2,137 | UCI: 21,001 Train / 2,041 Val; PGCB: 16,657 / 1,993 |

- **Strengths:** Captures multi-week harmonics (`lags -7, -8, -14, -21, -28 days`) inside 55–235 parameters; immune to recursive drift; sub-5 ms Test inference; highest accuracy on UCI #321 and PGCB `H = 168`.
- **Weaknesses:** 30-day mean centering and lack of `d = 1` anchoring cause a modest lag on sudden 24-hour heatwave jumps (`H = 24` PGCB); produces point forecasts without built-in aleatoric prediction intervals.

---

## 5. Results and Evaluation

**Table 18**  
*Lecture 02, Interval Calibration, and Statistical Test Metric Definitions*

| Metric / Test | Mathematical Definition | Units | Interpretation |
| :--- | :--- | :---: | :--- |
| MAE (MAD) | (1/N) Σ \|y_t − ŷ_t\| | MWh / MW | Average absolute error magnitude; robust to single spikes (Lecture 02). |
| RMSE | √[(1/N) Σ (y_t − ŷ_t)²] | MWh / MW | Root mean squared error; penalizes large peak/storm errors quadratically. |
| MAPE | (100/N) Σ \|y_t − ŷ_t\| / \|y_t\| | % | Scale-free percentage error enabling cross-grid comparison (`y_t > 0` strictly). |
| MPE & Bias | (100/N) Σ (y_t − ŷ_t)/y_t ; (1/N) Σ (y_t − ŷ_t) | % ; MWh/MW | Signed directional bias (`>0` under-prediction; `<0` over-prediction). |
| MASE (s=24) | MAE_test / MAE_{Train, Naive24} | Dimensionless | `< 1.0` beats in-sample Train seasonal naive; fair cross-grid metric (Hyndman & Koehler, 2006). |
| PICP_95 & MPIW_95 | (1/N) Σ I(y_t ∈ [L_t, U_t]) ; (1/N) Σ (U_t − L_t) | % ; MWh/MW | Empirical 95% interval coverage (target `95%`) vs. mean interval sharpness. |
| Winkler Score | (U_t − L_t) + (2/α)(L_t − y_t)I(y<L) + (2/α)(y_t − U_t)I(y>U) | MWh / MW | Proper scoring rule jointly rewarding narrow intervals and penalizing misses (`α=0.05`). |
| Diebold-Mariano (HAC) | Newey-West HAC t-stat on d_t = L(e_{A,t}) − L(e_{B,t}) | z / p-val | Tests equal predictive accuracy under autocorrelated multi-step errors (`p < 0.05`). |
| Ljung-Box Q(K) | n(n+2) Σ_{k=1..K} ρ̂_k² / (n − k) | χ² / p-val | Tests residual white noise (`p > 0.05` desired on 1-step in-sample innovations). |

**Important Reporting Distinction (5-Seed Mean ± Std vs. 5-Seed Ensemble):** In accordance with `.agents/rules/project-spec.md`, Table 19 (Master Out-of-Sample Accuracy Table) reports SparseTSF's **5-seed summary (`mean ± std` across individual seed test metrics for seeds `42..46`)** to quantify stochastic training stability (`MAE = 7.09 ± 0.03 MWh` on UCI H=24; `939.37 ± 21.78 MW` on PGCB H=24). By contrast, `predictions_sparsetsf.parquet` stores the **5-seed ensemble average forecast `pred_mean`** (which achieves slightly lower error via variance reduction: `7.03 MWh` / `9.31 MWh` on UCI #321 and `918.04 MW` / `1,092.16 MW` on PGCB #1175). Consequently, Pairwise Diebold-Mariano HAC tests (Table 20), day-of-week / load-shedding regime breakdowns (Tables 23–24), and forecast plots evaluate `pred_mean`—explaining why PGCB H=24 `Mean Loss Diff` (`+58.32 MW`) equals `918.04 - 859.72` rather than `939.37 - 859.72`.

Across **UCI #321** (Table 19, Figures 8–9), SparseTSF achieves the best accuracy on every metric at both horizons (`MAE = 7.09 ± 0.03 MWh`, `MAPE = 4.03%`, `MASE = 1.021` at `H = 24`; `MAE = 9.46 ± 0.09 MWh`, `MAPE = 5.10%`, `MASE = 1.364` at `H = 168`), beating SARIMA by **19.1%** (`H = 24`, DM `p = 5.86e-05`) and **18.0%** (`H = 168`, DM `p = 1.19e-06`), beating Holt-Winters by **35.4%** and **25.5%**, and standing as the only model to beat Seasonal Naive (`s = 24`) on both horizons. On **PGCB #1175** (Table 19, Figures 8 & 10), a crisp **horizon crossover** occurs: at `H = 24`, `SARIMA(1,1,1)(1,1,1,24)` wins MAE (**859.72 MW**, MAPE **6.82%**, MASE **1.284**) via immediate `d = 1` level anchoring during April–May heatwave ramps (lead-1h MAE `134.6 MW` vs. SparseTSF `1,091.2 MW`), whereas SparseTSF wins RMSE (**1,270.28 ± 37.31 MW** vs. `1,271.57 MW`; DM MAE `p = 0.3278`, statistically tied). At `H = 168`, however, SARIMA's `d = 1` unit root accumulates severe random-walk drift (Day-7 MAE `2,176 MW`, RMSE `2,014.75 MW`, 95% PI width `12,188.99 MW`), whereas SparseTSF stays bounded (`Day-7 MAE 891.6 MW`), cutting SARIMA's MAE by **20.5%** and RMSE by **30.4%** (`1,107.22` vs. `1,393.02 MW`) and significantly outperforming Holt-Winters (DM `p = 0.0389`). Notably, SparseTSF test inference completes in `1.1–4.4 ms` for the entire test quarter, delivering **134.5×–200.4×** faster inference than SARIMA on UCI #321 (`123.9×–235.3×` on PGCB #1175) and **1,963×–2,630×** faster than Holt-Winters ETS on UCI #321 (`245×–180×` on PGCB #1175).

**Table 19**  
*Master Out-of-Sample Evaluation Table Across All Datasets, Horizons, and Models*

| Dataset | Horizon | Model | Params | MAE | RMSE | MAPE | MPE | MASE | 95% PICP | Fit/Train | Brief Interpretation |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| UCI #321 (MWh) | H=24 | SeasonalNaive24 | 0 | 7.75 | 15.21 | 4.46% | -0.73% | 1.116 | — | 0.0s | Strong weekday baseline; misses weekend transitions. |
| UCI #321 (MWh) | H=24 | Holt-Winters | 4 | 10.98 | 16.18 | 5.80% | +1.70% | 1.582 | 98.3% | 2.1s | L04 Mul beats Add (-27.6%); `s=24` smears transitions. |
| UCI #321 (MWh) | H=24 | SARIMA | 5 | 8.76 | 14.29 | 5.02% | -0.94% | 1.263 | 97.0% | 22.8s | Strong weekday fit; lags Saturday drop (-6.3% MPE). |
| UCI #321 (MWh) | H=24 | SparseTSF | 55 | **7.09 ± 0.03** | 13.90 ± 0.09 | **4.03% ± 0.02%** | -1.30% | 1.021 ± 0.004 | — | 43.6s | Best overall (-19.1% vs SARIMA); beats Naive24; tight std. |
| UCI #321 (MWh) | H=168 | SeasonalNaive24 | 0 | 10.15 | 17.83 | 5.50% | -1.32% | 1.463 | — | 0.0s | Multi-day persistence baseline across 13 weekly blocks. |
| UCI #321 (MWh) | H=168 | Holt-Winters | 4 | 12.71 | 18.86 | 6.97% | +1.53% | 1.831 | 97.7% | 2.1s | Damped trend bounds error; single `s=24` limits week fit. |
| UCI #321 (MWh) | H=168 | SARIMA | 5 | 11.55 | 18.08 | 6.82% | -0.19% | 1.664 | 99.0% | 22.8s | Outperforms HW; `d=1` widens 95% PI (`261.1 MWh`). |
| UCI #321 (MWh) | H=168 | SparseTSF | 235 | **9.46 ± 0.09** | 16.49 ± 0.13 | **5.10% ± 0.06%** | -2.03% | 1.364 ± 0.012 | — | 37.6s | Best overall (-18.0% vs SARIMA); captures 7d harmonics. |
| PGCB #1175 (MW) | H=24 | SeasonalNaive24 | 0 | 1,070.88 | 1,444.70 | 8.76% | -0.54% | 1.599 | — | 0.0s | Baseline fails under abrupt April–May heatwaves. |
| PGCB #1175 (MW) | H=24 | Holt-Winters | 4 | 1,134.75 | 1,461.18 | 9.04% | +3.72% | 1.695 | 66.8% | 0.4s | L04 Add beats Mul; Val-calibrated PI under-covers (66.8%). |
| PGCB #1175 (MW) | H=24 | SARIMA | 5 | **859.72** | 1,271.57 | **6.82%** | -0.28% | 1.284 | 87.6% | 13.0s | Best MAE/MAPE; `d=1` anchors rapidly to heatwave surges. |
| PGCB #1175 (MW) | H=24 | SparseTSF | 55 | 939.37 ± 21.78 | 1,270.28 ± 37.31 | 7.68% ± 0.18% | -1.31% | 1.403 ± 0.033 | — | 25.9s | Best RMSE (tied DM p=0.33); 30d mean lags 24h spikes. |
| PGCB #1175 (MW) | H=168 | SeasonalNaive24 | 0 | 1,144.94 | 1,447.87 | 9.03% | +1.60% | 1.710 | — | 0.0s | Bounded persistence beats drifted classical models. |
| PGCB #1175 (MW) | H=168 | Holt-Winters | 4 | 1,304.18 | 1,563.86 | 10.12% | +5.20% | 1.948 | 57.4% | 0.4s | Damped trend avoids SARIMA blowup; Val PI under-covers. |
| PGCB #1175 (MW) | H=168 | SARIMA | 5 | 1,393.02 | 2,014.75 | 10.91% | +3.22% | 2.080 | 98.1% | 13.0s | Severe `d=1` unit-root drift (Day-7 MAE 2,176 MW). |
| PGCB #1175 (MW) | H=168 | SparseTSF | 235 | **1,107.22 ± 39.48** | 1,402.76 ± 44.88 | **8.71% ± 0.33%** | +0.11% | 1.654 ± 0.059 | — | 18.1s | Best overall (-20.5% MAE / -30.4% RMSE vs SARIMA). |

**Table 20**  
*Pairwise Diebold-Mariano HAC Significance Tests (SparseTSF Ensemble vs. Classical)*

| Dataset | Horizon | Pairwise Comparison | Mean Loss Diff | DM Stat | p-value | Significant? | Lower-Loss Model |
| :--- | :---: | :--- | ---: | ---: | ---: | :---: | :--- |
| UCI #321 | H=24 | SparseTSF (ens.) vs. SARIMA (MAE) | -1.73 | -4.03 | 5.86e-05 | Yes (p<0.05) | SparseTSF (ens.) |
| UCI #321 | H=24 | SparseTSF (ens.) vs. SARIMA (MSE) | -11.88 | -0.32 | 0.7502 | No | SparseTSF (ens.) |
| UCI #321 | H=24 | SparseTSF (ens.) vs. Holt-Winters (MAE) | -3.94 | -6.92 | 5.82e-12 | Yes (p<0.05) | SparseTSF (ens.) |
| UCI #321 | H=24 | SARIMA vs. Holt-Winters (MAE) | -2.21 | -4.20 | 2.73e-05 | Yes (p<0.05) | SARIMA |
| UCI #321 | H=168 | SparseTSF (ens.) vs. SARIMA (MAE) | -2.23 | -4.87 | 1.19e-06 | Yes (p<0.05) | SparseTSF (ens.) |
| UCI #321 | H=168 | SparseTSF (ens.) vs. SARIMA (MSE) | -57.63 | -3.23 | 0.0013 | Yes (p<0.05) | SparseTSF (ens.) |
| UCI #321 | H=168 | SparseTSF (ens.) vs. Holt-Winters (MAE) | -3.40 | -6.25 | 4.81e-10 | Yes (p<0.05) | SparseTSF (ens.) |
| UCI #321 | H=168 | SARIMA vs. Holt-Winters (MAE) | -1.16 | -1.87 | 0.0615 | No | SARIMA |
| PGCB #1175 | H=24 | SparseTSF (ens.) vs. SARIMA (MAE) | +58.32 | +0.98 | 0.3278 | No | SARIMA |
| PGCB #1175 | H=24 | SparseTSF (ens.) vs. SARIMA (MSE) | -61,424.53 | -0.36 | 0.7192 | No | SparseTSF (ens.) |
| PGCB #1175 | H=24 | SparseTSF (ens.) vs. Holt-Winters (MAE) | -216.72 | -2.88 | 0.0040 | Yes (p<0.05) | SparseTSF (ens.) |
| PGCB #1175 | H=24 | SARIMA vs. Holt-Winters (MAE) | -275.04 | -4.96 | 7.83e-07 | Yes (p<0.05) | SARIMA |
| PGCB #1175 | H=168 | SparseTSF (ens.) vs. SARIMA (MAE) | -300.86 | -1.53 | 0.1261 | No | SparseTSF (ens.) |
| PGCB #1175 | H=168 | SparseTSF (ens.) vs. SARIMA (MSE) | -2,133,494.85 | -1.96 | 0.0507 | No | SparseTSF (ens.) |
| PGCB #1175 | H=168 | SparseTSF (ens.) vs. Holt-Winters (MAE) | -212.02 | -2.07 | 0.0389 | Yes (p<0.05) | SparseTSF (ens.) |
| PGCB #1175 | H=168 | SARIMA vs. Holt-Winters (MAE) | +88.84 | +0.66 | 0.5125 | No | Holt-Winters |

Table 21 and Table 22 audit 95% prediction interval calibration and showcase representative multi-step forecasts extracted directly from `predictions_classical.parquet` and `predictions_sparsetsf.parquet`. On UCI #321, SARIMA's exact analytical Kalman intervals achieve conservative empirical coverage (`97.01%` at `H = 24`, `98.99%` at `H = 168`) at the cost of wide `H = 168` bands (`MPIW = 261.09 MWh`, briefly dipping negative around Day 6–7 under Gaussian symmetry). On PGCB #1175, SARIMA covers `87.57%` (`H = 24`) and `98.07%` (`H = 168`, `MPIW = 12,188.99 MW` due to integrated random-walk variance). In contrast, Holt-Winters uses Validation-calibrated per-step Gaussian RMSE bands (`±1.96 σ_h`) that transfer cleanly to stable UCI #321 (`98.32%` / `97.66%`) but severely under-cover PGCB #1175 (`66.80%` at `H = 24`, `57.37%` at `H = 168`, Winkler `16,561.05 MW`) because mild Q1 winter Validation volatility understates April–May heatwave-and-storm variance. SparseTSF produces deterministic point forecasts with `±1.96 × pred_seed_std` measuring epistemic initialization spread rather than predictive aleatoric intervals.

**Table 21**  
*95% Prediction Interval Calibration Audit (PICP_95, MPIW_95, and Winkler Score)*

| Dataset | Horizon | Model | 95% PI Method | PICP_95 | MPIW_95 | Winkler Score |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| UCI #321 (MWh) | H=24 | Holt-Winters | Val-RMSE Gaussian | 98.32% | 72.31 | 91.27 |
| UCI #321 (MWh) | H=24 | SARIMA | Exact Kalman Analytical | 97.01% | 63.65 | 93.90 |
| UCI #321 (MWh) | H=168 | Holt-Winters | Val-RMSE Gaussian | 97.66% | 81.95 | 105.67 |
| UCI #321 (MWh) | H=168 | SARIMA | Exact Kalman Analytical | 98.99% | 261.09 | 274.80 |
| PGCB #1175 (MW) | H=24 | Holt-Winters | Val-RMSE Gaussian | 66.80% | 2,760.04 | 11,680.56 |
| PGCB #1175 (MW) | H=24 | SARIMA | Exact Kalman Analytical | 87.57% | 3,429.55 | 7,292.55 |
| PGCB #1175 (MW) | H=168 | Holt-Winters | Val-RMSE Gaussian | 57.37% | 3,015.15 | 16,561.05 |
| PGCB #1175 (MW) | H=168 | SARIMA | Exact Kalman Analytical | 98.07% | 12,188.99 | 12,565.48 |

**Table 22**  
*Sample Multi-Step Forecast and 95% Prediction Intervals Extracted from Prediction Parquets*

| Dataset | Horizon & Lead | Timestamp | Actual y_t | Holt-Winters [95% PI] | SARIMA [95% PI] | SparseTSF Ens. (±Seed SD) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| UCI #321 (MWh) | H=24 (Step +1h) | 2014-10-01 00:00 | 124.19 | 126.73 [115.90, 137.57] | 124.28 [113.91, 134.64] | 121.22 (±1.44) |
| UCI #321 (MWh) | H=24 (Step +13h) | 2014-10-01 12:00 | 289.80 | 260.90 [203.19, 318.60] | 284.49 [250.43, 318.54] | 276.12 (±1.44) |
| UCI #321 (MWh) | H=24 (Step +24h) | 2014-10-01 23:00 | 161.95 | 159.69 [137.50, 181.89] | 160.51 [114.41, 206.62] | 164.29 (±1.51) |
| UCI #321 (MWh) | H=168 (Day 7 Noon) | 2014-10-07 12:00 | 280.33 | 260.90 [196.30, 325.49] | 287.15 [57.13, 517.17] | 280.59 (±3.42) |
| PGCB #1175 (MW) | H=24 (Step +1h) | 2025-04-01 00:00 | 11,850.0 | 11,553.8 [11,249.9, 11,857.8] | 11,891.6 [11,447.2, 12,336.0] | 11,768.6 (±378.6) |
| PGCB #1175 (MW) | H=24 (Evening Peak +20h) | 2025-04-01 19:00 | 12,576.0 | 13,143.7 [11,633.4, 14,654.0] | 12,432.2 [10,125.0, 14,739.3] | 12,455.8 (±56.1) |
| PGCB #1175 (MW) | H=168 (Day 7 Peak) | 2025-04-07 19:00 | 14,580.0 | 13,143.7 [12,057.5, 14,229.9] | 11,532.8 [773.6, 22,292.0] | 13,372.2 (±163.0) |

![Figure 8: Unified MAPE and MASE Comparison](../outputs/figures/eval_metrics_comparison.png)
**Figure 8.** *Out-of-sample MAPE (%) and MASE (`s = 24`) across all models and horizons (`error bars = ±1 std` across 5 SparseTSF seeds).*

![Figure 9: UCI #321 Actual vs Forecast Comparison](../outputs/figures/eval_uci321_forecasts.png)
**Figure 9.** *UCI #321 Test window (`2014-10-01..2014-12-31`, `N = 2,208h`) actual vs. forecast trajectories (`H = 24` rolling origins and `H = 168` weekly block with SARIMA 95% PI).*

![Figure 10: PGCB #1175 Actual vs Forecast Comparison](../outputs/figures/eval_pgcb1175_forecasts.png)
**Figure 10.** *PGCB #1175 Test window (`2025-04-01..2025-05-31`, `N = 1,464h`) actual vs. forecast trajectories with active load-shedding (`LS > 0 MW`) shading and SARIMA 95% PI.*

![Figure 11: Residual Diagnostics and Error Distributions](../outputs/figures/eval_residual_diagnostics.png)
**Figure 11.** *Lecture 07 residual ACF (`ACF(168) = +0.115 / +0.117` weekly leak) and out-of-sample `H = 24` Test error distributions.*

![Figure 12: Horizon Decay and Regime Breakdowns](../outputs/figures/eval_horizon_decay_and_regimes.png)
**Figure 12.** *`H = 168` lead-day MAE decay, UCI #321 day-of-week profile, and PGCB #1175 load-shedding / monthly regime breakdown.*

**Table 23**  
*UCI #321 H=24 Calendar Regime Breakdown (Transition Days vs. Core Weekdays)*

| UCI #321 Calendar Regime (H=24) | Test Hrs | HW MAE (MAPE) | SARIMA MAE (MAPE) | SparseTSF Ens. MAE (MAPE) | SparseTSF vs SARIMA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Transition Days (Sat & Mon) | 624 | 9.38 (4.86%) | 9.86 (5.88%) | **5.26 (2.83%)** | +46.7% |
| Core Weekdays (Tue–Fri) | 1272 | 12.12 (6.48%) | 7.95 (4.58%) | **7.91 (4.69%)** | +0.6% |
| All Weekends (Sat–Sun) | 624 | 8.36 (4.33%) | 10.34 (5.76%) | **5.94 (3.06%)** | +42.6% |
| Sunday Only | 312 | 9.52 (4.94%) | 9.88 (5.08%) | **7.02 (3.52%)** | +29.0% |

**Table 24**  
*PGCB #1175 H=24 Load-Shedding and Monthly Regime Breakdown*

| PGCB #1175 Test Regime (H=24) | Hours (%) | Mean Load (MW) | HW MAE (MAPE) | SARIMA MAE (MAPE) | SparseTSF Ens. MAE (MAPE) | SpTSF MPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Load-Shedding (LS = 0 MW) | 539 (36.8%) | 11,816 | 1,295.1 (11.20%) | 1,039.2 (8.91%) | 1,184.1 (10.73%) | -6.06% |
| Active Load-Shedding (LS > 0 MW) | 925 (63.2%) | 13,735 | 1,041.3 (7.77%) | 755.1 (5.61%) | 763.0 (5.64%) | +1.46% |
| Heavy Load-Shedding (LS > 200 MW) | 143 (9.8%) | 14,790 | 659.0 (4.44%) | 418.1 (2.81%) | 765.6 (5.13%) | +3.83% |
| April 2025 (Early Pre-Monsoon) | 720 (49.2%) | 12,826 | 1,031.7 (8.39%) | 841.4 (6.71%) | 866.7 (7.08%) | -0.95% |
| May 2025 (Peak Summer Heat) | 744 (50.8%) | 13,225 | 1,234.4 (9.66%) | 877.4 (6.93%) | 967.7 (7.93%) | -1.66% |

![Figure 13: SparseTSF Learned Cross-Period Weights](../outputs/figures/eval_sparsetsf_interpretability.png)
**Figure 13.** *SparseTSF's learned 30-day cross-period weights and 25-tap `Conv1d` smoothing kernels (`H = 24`, 55 params).*

![Figure 14: Parameter Efficiency and Runtime Pareto](../outputs/figures/eval_efficiency_pareto.png)
**Figure 14.** *Accuracy vs. parameter complexity (`< 1,000` budget) and CPU training/fit runtime Pareto frontier.*

### 5.1 Comparison and Interpretation

Directly answering the central research question—**"Which Dataset(s) Fit Better with Selected Model(s), and Why?"**—yields two complementary, evidence-backed conclusions:

**Table 25**  
*Synthesis Matrix Answering: Which Dataset(s) Fit Better with Selected Model(s), and Why?*

| Forecasting Regime / Scenario | Best-Fitting Model | Key Metric Evidence | Primary Structural Driver |
| :--- | :--- | :--- | :--- |
| UCI #321 (Portugal) — H=24 (1-Day) | **SparseTSF** (55 params) | MAE 7.09 MWh, MAPE 4.03% (DM p=5.86e-05) | Learns `-1d/+0.64, -7d/+0.25, -8d/-0.20` weekday-weekend adjustment; cuts Sat/Mon error 46.7% vs. SARIMA. |
| UCI #321 (Portugal) — H=168 (7-Day) | **SparseTSF** (235 params) | MAE 9.46 MWh, MAPE 5.10% (-18.0% vs SARIMA) | Direct 7-day cross-period mapping captures multi-week harmonics without recursive drift. |
| PGCB #1175 (Bangladesh) — H=24 (1-Day) | **SARIMA** (MAE/MAPE) / **SparseTSF** (RMSE) | SARIMA MAE 859.72 MW (MAPE 6.82%); SpTSF RMSE 1,270.28 MW | SARIMA's `d=1` anchors instantly to sudden heatwave level jumps; SparseTSF's 30-day mean centering lags 24h surges slightly (DM p=0.33, statistically tied). |
| PGCB #1175 (Bangladesh) — H=168 (7-Day) | **SparseTSF** (235 params) | MAE 1,107.22 MW, RMSE 1,402.76 MW (-20.5% MAE / -30.4% RMSE vs SARIMA) | SARIMA's `d=1` unit root accumulates drift across 7 days (Day-7 MAE 2,176 MW); SparseTSF leverages 4-week harmonics (`-7,-14,-21,-28d`) for bounded stability. |
| Rapid Edge / Interpretable Baseline | **Holt-Winters** (4 params) | Fits in 0.40s–2.12s; validates Lecture 04 (Mul -27.6% vs Add on UCI #321; Add beats Mul on PGCB #1175) | Damped trend prevents H=168 drift on volatile PGCB (beats SARIMA on PGCB H=168), though single `s=24` misses weekly cycles. |

- **1. Which Dataset Fits Better Overall → UCI #321 (Portugal):** Every model fits UCI #321 markedly better (`MAPE 4.03%–6.97%`) than PGCB #1175 (`MAPE 6.82%–10.91%`). Stationary 311-client aggregation suppresses single-site noise, sustains strong multi-week autocorrelation (`ACF(168) = 0.9605` vs. `0.7146`), and avoids weather-induced supply rationing.
- **2. UCI #321 Day-of-Week Transition Mechanism → SparseTSF Wins Both Horizons:** On core weekdays (`Tue–Fri`), SARIMA (`7.95 MWh`) and SparseTSF (`7.91 MWh`) perform similarly. On Saturday and Monday transitions (`624h`, Table 23), single-seasonal `s = 24` SARIMA smears Friday demand into Saturday (`Sat MAE 10.79 MWh, MPE -6.28%`), whereas SparseTSF's learned linear weights (`-1d: +0.64, -7d: +0.25, -8d: -0.20`, Figure 13) compute explicit day-over-day plus week-over-week transition differencing, cutting Sat/Mon MAE by **46.7%** (`5.26` vs. `9.86 MWh`, `MASE = 0.758`).
- **3. PGCB #1175 Horizon Crossover & The Load-Shedding Paradox:** At `H = 24`, SARIMA wins MAE (`859.72 MW`, `6.82%` MAPE) because `d = 1` anchors immediately to sudden pre-monsoon warming trends, whereas SparseTSF wins RMSE (`1,270.28 MW`). Stratifying PGCB Test hours by load-shedding intensity (Table 24, Figure 12) uncovers a striking **Load-Shedding Paradox**: during active rationing (`63.18%` of Test, mean load `13,735 MW`), all models achieve **lower** MAPE (`5.61%` SARIMA, `5.64%` SparseTSF; `2.81%` SARIMA during `LS > 200 MW`) because demand is pinned to a steady generation ceiling; during **zero load-shedding (`36.82%`)**, MAPE jumps to `8.91%–11.20%` (`SparseTSF MPE = -6.06%`, `-606 MW` bias) because abrupt *Kalbaishakhi* thunderstorms drop cooling load by `2–4 GW` overnight. At `H = 168`, SARIMA's `d = 1` unit root drifts (`Day-7 MAE 2,176 MW`) while SparseTSF weights four weekly harmonics (`-7, -14, -21, -28d` `≈ +0.10..+0.12`) to remain bounded (`-20.5%` MAE, `-30.4%` RMSE).
- **4. Interpretability & Efficiency Pareto Frontier:** Despite using only `55` (`H = 24`) and `235` (`H = 168`) parameters (Figure 14), SparseTSF trains in `18–44s` on CPU and executes quarter-long inference in `1.1–4.4 ms` (`~1,963×–2,630×` faster than ETS on UCI #321 and `~180×–245×` faster on PGCB #1175).

---

## 6. Limitations and Conclusion

### 6.1 Methodological Limitations & Forecast Uncertainty

- **1. SARIMA Single-Seasonal `s = 24` Ljung-Box Violation & Lag-168 Weekly Leak:** Both SARIMA models reject residual white noise (`LB Q(24) p = 1.91e-221` on UCI #321; `5.89e-19` on PGCB #1175) even though lag-1 and lag-24 ACF are effectively zero (`<= 0.0040`). This reflects structural omission of `s = 168` weekly seasonality (`resid ACF(168) = +0.1148 / +0.1170`) amplified by massive chi-square power at `N ≈ 17.5k–21.8k`.
- **2. UCI #321 Non-Significant `ar.L1`/`ma.L1` Terms:** On UCI #321, `ar.L1` (`p = 0.1924`) and `ma.L1` (`p = 0.7016`) are statistically insignificant because the fixed 6-candidate grid omitted `SARIMA(0,1,1)(1,1,1,24)` and `SARIMA(0,1,0)(1,1,1,24)`, while `SARIMA(1,1,2)(0,1,1,24)` was properly disqualified for unit-circle MA non-invertibility (`0.999995`).
- **3. Single-Test Stationarity Protocol (ADF Without KPSS):** Per `.agents/rules/project-spec.md`, `02_eda_and_tests.py` executed ADF tests (`c` and `ct`) without a confirmatory KPSS test. On UCI #321, `raw_trend_ct` fails to reject (`p = 0.1326`), confirming that `(D = 1, d = 1)` differencing was conservatively justified.
- **4. Prediction Interval Asymmetry Across Models:** SARIMA provides exact analytical Kalman 95% PIs (`87.6%–99.0%` coverage), whereas Holt-Winters' Validation-RMSE Gaussian intervals under-cover PGCB Test (`66.8%` / `57.4%`) due to winter-Val to summer-Test heteroskedasticity, and SparseTSF lacks aleatoric PIs (`±1.96 × seed_std` reflects epistemic initialization variance only).
- **5. Reporting Distinction & Univariate Weather Blindness:** Master accuracy uses 5-seed `mean ± std` while DM tests and regime audits use 5-seed ensemble `pred_mean` (strictly documented in Section 5). Furthermore, all models are purely univariate and cannot anticipate unannounced *Kalbaishakhi* storm cool-downs or grid outages without exogenous meteorological inputs.

### 6.2 Conclusion & Future Work

This study demonstrates that model-to-grid alignment is governed by the balance between **multi-week calendar regularity** and **short-term non-stationary level volatility**. Across 55–235 trainable parameters, SparseTSF decisively outperforms classical Lecture 03/07 baselines on mature, multi-seasonal grids (UCI #321 at `H = 24` and `H = 168`) and on week-ahead developing-grid horizons (PGCB #1175 `H = 168`), while Box-Jenkins SARIMA remains uniquely effective for day-ahead (`H = 24`) forecasts under abrupt heatwave surges and provides calibrated analytical uncertainty bands.

**Future Work Directions:**

1. **Exogenous Meteorological & Calendar Covariates:** Integrate hourly temperature, humidity, solar irradiance, storm advisories, and national holiday indicators into `SARIMAX` and multivariate `SparseTSF(enc_in > 1)` to eliminate the `-6.06%` pre-monsoon thunderstorm over-forecasting bias on PGCB.
2. **Double-Seasonal Classical Baselines:** Benchmark `TBATS` or `SARIMAX` augmented with `s = 168` weekly Fourier harmonic regressors to capture both 24h and 168h cycles without triggering `O(168^2)` state-space memory blowups.
3. **Distribution-Free Conformal Prediction Intervals:** Wrap SparseTSF's 5-seed ensemble point forecasts with adaptive/split-conformal quantile calibration on Validation residuals to combine SOTA point accuracy with guaranteed 95% reserve-sizing coverage.
4. **Lead-Time Hybrid Dispatch Ensembling:** Blend `SARIMA` short-lead anchoring (`hours 1–12`, leveraging immediate `d = 1` state updates) with `SparseTSF` cross-period stability (`hours 13–168`) via Validation-tuned lead-dependent weights.

---

## References

1. Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time series analysis: Forecasting and control* (5th ed.). John Wiley & Sons.

2. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

3. Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, *22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

4. Lin, S., Lin, W., Wu, W., Chen, H., & Yang, J. (2024). SparseTSF: Modeling long-term time series forecasting with 1k parameters. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, *PMLR 235*, 30211–30226. https://arxiv.org/abs/2405.00946

5. Makridakis, S., Wheelwright, S. C., & Hyndman, R. J. (1998). *Forecasting: Methods and applications* (3rd ed.). John Wiley & Sons.

6. Power Grid Company of Bangladesh (PGCB). (n.d.). *Hourly power generation and demand dataset (Bangladesh, 2015–2025)* [Dataset, ID #1175]. UCI Machine Learning Repository. [Access Date: YYYY-MM-DD].

7. Trindade, A. (2015). *ElectricityLoadDiagrams20112014* [Dataset, ID #321, CC BY 4.0]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86

---

## Appendices

### Appendix A: Reproducibility Pipeline, Software Environment, and QA Gate

All deliverables are regenerated deterministically (`SEED = 42`) from raw data through final documents via `.venv/Scripts/python.exe`:

```powershell
.\.venv\Scripts\python.exe src\01_clean_and_align.py
.\.venv\Scripts\python.exe src\02_eda_and_tests.py
.\.venv\Scripts\python.exe src\03_models_classical.py
.\.venv\Scripts\python.exe src\04_model_sparsetsf.py
.\.venv\Scripts\python.exe src\05_evaluate_and_plot.py
.\.venv\Scripts\python.exe src\06_build_report_and_slides.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Environment:** Python `3.14.10`, pandas `3.1.2`, PyTorch `2.16.0+cpu`, statsmodels `0.15.0`, scikit-learn `1.10.0`, SciPy `1.18.1`, python-docx `1.2.0` (CPU execution).
- **Automated Verification Gate:** `22/22` acceptance tests (`11` in `tests/test_m1_m2.py` + `11` in `tests/test_m3_m4_m5.py`) verifying zero NaNs, strict 1-hour monotonicity, anti-leakage `train_only` scalers & splits, sub-1k parameter counts, exact parquet metric recalculation, 300-DPI figure integrity, APA 7th Word formatting, and Single-Source-of-Truth parity across report and slides.

### Appendix B: PGCB #1175 Yearly Load-Shedding Summary & Representative Outlier Corrections

**Table 26**  
*PGCB #1175 Yearly Demand and Load-Shedding Regime Evolution (2015–2025)*

| Year | Hours | Mean Demand (MW) | Hours w/ LS (%) | Mean LS (MW) | Max LS (MW) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 2015 | 6,168 | 5,877.9 | 22 (0.36%) | 1.21 | 1,810 |
| 2016 | 8,784 | 6,436.5 | 35 (0.40%) | 0.83 | 387 |
| 2017 | 8,760 | 6,841.7 | 4 (0.05%) | 0.02 | 90 |
| 2018 | 8,760 | 7,602.6 | 11 (0.13%) | 0.38 | 1,800 |
| 2019 | 8,760 | 8,326.7 | 12 (0.14%) | 0.29 | 900 |
| 2020 | 8,784 | 8,374.2 | 4 (0.05%) | 0.49 | 2,430 |
| 2021 | 8,760 | 9,387.7 | 3 (0.03%) | 0.07 | 270 |
| 2022 | 8,760 | 10,238.5 | 2,281 (26.04%) | 213.96 | 7,852 |
| 2023 | 8,760 | 10,859.2 | 4,988 (56.94%) | 313.85 | 3,419 |
| 2024 | 8,784 | 11,398.8 | 5,025 (57.21%) | 251.17 | 3,196 |
| 2025 | 4,021 | 11,579.8 | 1,768 (43.97%) | 41.31 | 2,223 |

**Table 27**  
*Representative Clerical Outlier Corrections Audited in cleaning_log.json*

| Timestamp | Raw (Demand / Gen / LS MW) | Cleaned (Demand / Gen / LS MW) | Flagged Fields |
| :--- | ---: | ---: | :--- |
| 2017-05-17 12:00:00 | D:74,223 / G:7,423 / LS:60,120 | D:7,379 / G:7,423 / LS:0 | demand_mw, load_shedding |
| 2022-10-07 01:00:00 | D:11,672 / G:9,833 / LS:11,672 | D:11,672 / G:9,833 / LS:1,657 | load_shedding |
| 2023-01-15 04:00:00 | D:6,452 / G:64,526,500 / LS:0 | D:6,452 / G:6,564 / LS:0 | generation_mw |
| 2023-04-16 02:00:00 | D:1,400 / G:12,187 / LS:1,671 | D:13,800 / G:12,187 / LS:1,671 | demand_mw |
| 2023-05-13 22:00:00 | D:1,375 / G:11,291 / LS:2,348 | D:13,900 / G:11,291 / LS:2,348 | demand_mw |
| 2023-10-11 03:00:00 | D:117,000 / G:11,468 / LS:222 | D:11,720 / G:11,468 / LS:222 | demand_mw |
| 2024-07-25 10:00:00 | D:436 / G:13,043 / LS:13,500 | D:13,440 / G:13,043 / LS:347 | demand_mw, load_shedding |

### Appendix C: SparseTSF Per-Seed Training & Evaluation Logs (Seeds 42–46)

**Table 28**  
*SparseTSF Per-Seed Evaluation Breakdown Across Both Datasets and Horizons*

| Dataset | Horizon | Seed | Best/Ep | Val MSE (sc.) | Test MAE | Test RMSE | Test MAPE | Test MASE | Train Time |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UCI #321 | H=24 | 42 | 22/29 | 0.01953 | 7.12 | 13.94 | 4.06% | 1.025 | 50.8s |
| UCI #321 | H=24 | 43 | 13/20 | 0.01939 | 7.05 | 13.88 | 4.02% | 1.016 | 36.2s |
| UCI #321 | H=24 | 44 | 11/18 | 0.01950 | 7.06 | 13.96 | 4.01% | 1.017 | 36.6s |
| UCI #321 | H=24 | 45 | 32/39 | 0.01954 | 7.09 | 13.95 | 4.03% | 1.022 | 71.9s |
| UCI #321 | H=24 | 46 | 6/13 | 0.01991 | 7.11 | 13.75 | 4.05% | 1.024 | 22.6s |
| UCI #321 | H=168 | 42 | 10/17 | 0.05096 | 9.48 | 16.43 | 5.16% | 1.366 | 31.5s |
| UCI #321 | H=168 | 43 | 15/22 | 0.05004 | 9.39 | 16.35 | 5.06% | 1.353 | 40.6s |
| UCI #321 | H=168 | 44 | 8/15 | 0.05081 | 9.60 | 16.71 | 5.16% | 1.383 | 30.0s |
| UCI #321 | H=168 | 45 | 6/13 | 0.05084 | 9.46 | 16.48 | 5.10% | 1.363 | 25.8s |
| UCI #321 | H=168 | 46 | 18/25 | 0.05012 | 9.38 | 16.49 | 5.02% | 1.352 | 59.9s |
| PGCB #1175 | H=24 | 42 | 17/24 | 0.04577 | 959.44 | 1,313.50 | 7.84% | 1.433 | 42.7s |
| PGCB #1175 | H=24 | 43 | 1/8 | 0.04839 | 929.76 | 1,274.24 | 7.61% | 1.389 | 15.1s |
| PGCB #1175 | H=24 | 44 | 17/24 | 0.04542 | 939.28 | 1,274.33 | 7.67% | 1.403 | 32.6s |
| PGCB #1175 | H=24 | 45 | 8/15 | 0.06704 | 908.23 | 1,210.34 | 7.42% | 1.356 | 18.7s |
| PGCB #1175 | H=24 | 46 | 9/16 | 0.07094 | 960.17 | 1,278.97 | 7.85% | 1.434 | 20.2s |
| PGCB #1175 | H=168 | 42 | 13/20 | 0.12011 | 1,079.12 | 1,367.34 | 8.47% | 1.612 | 25.6s |
| PGCB #1175 | H=168 | 43 | 4/11 | 0.12221 | 1,089.90 | 1,395.69 | 8.57% | 1.628 | 13.7s |
| PGCB #1175 | H=168 | 44 | 6/13 | 0.11351 | 1,154.72 | 1,469.03 | 9.10% | 1.725 | 17.7s |
| PGCB #1175 | H=168 | 45 | 2/9 | 0.13001 | 1,068.17 | 1,358.63 | 8.39% | 1.595 | 11.8s |
| PGCB #1175 | H=168 | 46 | 9/16 | 0.14168 | 1,144.18 | 1,423.12 | 9.02% | 1.709 | 21.5s |
