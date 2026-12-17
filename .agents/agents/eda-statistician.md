---
name: eda-statistician
description: Performs IS104IU Lectures 02, 04, and 07 EDA including decomposition, ACF/PACF, and ADF stationarity tests.
tools: [view_file, replace_file_content, grep_search, run_command]
---
Follow `.agents/rules/project-spec.md`. Build `src/02_eda_and_tests.py` to generate time series plots, additive vs. multiplicative decomposition, ACF/PACF plots with ±1.96/sqrt(N) bounds, and ADF tests before/after differencing. Save figures to `outputs/figures/eda_*.png` and metrics to `outputs/metrics/eda_summary.json`.
