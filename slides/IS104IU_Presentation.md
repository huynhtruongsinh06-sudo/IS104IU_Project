# IS104IU Final Presentation Deck & 15–20 Minute Presenter Script

**Total Slides:** 15 | **Total Script Words:** 2,392 words (~16.5 min at 145 wpm) | **All 14 Figures Included** | **Single Source of Truth:** `outputs/metrics/*.json`

---

## Slide 1: Comparative Hourly Electricity Load Forecasting: Classical Theory vs. SparseTSF
*IS104IU – Time Series & Forecasting Techniques | Advanced Path (2 Grids × 3 Models) | HCMIU Sem I 2026–2027*  
**Timing:** `0:00 – 1:00 (60s)`

- Group: [Group Number] | Members: [Member Name 1 (Student ID 1)], [Member Name 2 (Student ID 2)], [Member Name 3 (Student ID 3)], [Member Name 4 (Student ID 4)]
- Instructor: Ms. Huỳnh Thị Khánh Chi | International University – VNU-HCMC (HCMIU)
- Benchmarks: UCI #321 (Portugal, 311 continuous clients, MWh) vs. UCI #1175 (PGCB Bangladesh national grid, MW)
- Models: Holt-Winters (Lec 03/04), Box-Jenkins SARIMA (Lec 07), SparseTSF (ICML 2024 Oral, 55–235 params) + Seasonal Naive (s=24)

> **Speaker Script (171 words | ~1 min 11s):** Good afternoon Ms. Chi and classmates. Today our group is pleased to present our IS104IU Advanced Path final project on comparative hourly electricity load forecasting. Electricity demand forecasting is the operational backbone of modern power grids, governing everything from intraday economic dispatch and wholesale market bidding to week-ahead generator commitment and fuel scheduling. In this study, we pit two foundational statistical frameworks taught in our course—Holt-Winters Exponential Smoothing from Lectures 03 and 04, and Box-Jenkins SARIMA from Lecture 07—against SparseTSF, an ICML 2024 Oral neural architecture that operates with strictly fewer than one thousand trainable parameters, alongside a Seasonal Naive s-equals-24 benchmark. To test where classical statistical theory excels and where compact neural representations take over, we evaluate every model under identical anti-leakage protocols across two sharply contrasting real-world grids: a mature European utility aggregate of 311 continuous clients in Portugal and a stressed, rapidly growing national grid in Bangladesh. Our presentation directly builds toward answering the course rubric's central research question: which datasets fit better with which models, and why.

---

## Slide 2: Motivation & Operational Problem Formulation
*Why Benchmark a Mature European Utility Against a Stressed Developing National Grid?*  
**Timing:** `1:00 – 2:10 (70s)`

- Two operational horizons: H = 24h (day-ahead market & spinning reserve) and H = 168h (week-ahead unit commitment & fuel scheduling).
- UCI #321 (Portugal): Stationary, strongly periodic European load (2012–2014, 26,304h, MWh) with sharp Sat–Sun industrial dips.
- UCI #1175 (PGCB Bangladesh): Rapidly growing developing grid (2023–2025, 21,168h, MW) with pre-monsoon heatwaves & chronic load shedding (63.2% of Test).
- Strict anti-leakage guarantee: Chronological splits only, Train-only decisions, identical rolling-origin Test blocks, deterministic seed=42.

![Slide 2 Visual](../outputs/figures/eda_timeseries_overview.png)

> **Speaker Script (155 words | ~1 min 04s):** Electricity forecasting is never a one-size-fits-all exercise because grid physics vary dramatically across economic regions. On the left, we formulate two standard operational horizons: 24-hour day-ahead forecasts for dispatch, spinning-reserve sizing, and market clearing, and 168-hour week-ahead forecasts for thermal unit commitment and fuel procurement. As shown in Figure 1 on the right, Portugal's UCI 321 dataset spans three uniform years—26,304 hours from 2012 through 2014—across 311 continuous clients with smooth seasonal oscillations, sharp weekend industrial dips, and zero missing hours. By contrast, Bangladesh's PGCB 1175 dataset exhibits a massive structural transformation over ten years: national demand nearly doubles from 5.9 gigawatts in 2015 to 11.6 gigawatts in 2025, accompanied by chronic supply deficits beginning in mid-2022. Focusing PGCB on the modern 2023-to-2025 regime—21,168 hours total—isolates a uniform operating environment where Test contains zero imputed or altered hours. Every model shares identical chronological Train, Validation, and Test boundaries, zero shuffling, and zero future data leakage.

---

## Slide 3: Milestone M1: Data Engineering & Cleaning Audit
*Resolving Real-World Metering Defects Without Distorting Genuine Grid Blackouts*  
**Timing:** `2:10 – 3:25 (75s)`

- UCI #321: Filtered 370 → 311 continuous clients (excl. 50 post-2012 entrants + 9 zero-streak meters); kW/4/1000 → MWh; Portugal DST fixed pre-resample (24 slots → 12 flagged hours).
- PGCB #1175: Dropped 4,181 `:30` rows & 423 duplicate rows removed across 373 duplicate timestamps; imputed 1,055 missing hrs.
- PGCB Outlier Audit: Corrected 57 demand typos (117,000 MW) & 64.5M MW gen typo (kurtosis 183.6 → -0.46) while preserving the 2022-10-04 blackout (7,852 MW deficit).
- Verified M1–M5 Gate: 0 NaNs, strict 1-hour monotonic DatetimeIndex, 22/22 automated acceptance tests passing.

![Slide 3 Visual](../outputs/figures/eda_seasonal_profiles.png)

> **Speaker Script (172 words | ~1 min 11s):** Before fitting any model, raw utility telemetry required rigorous engineering in Milestone M1. On UCI 321, the year 2011 contained fewer than half the final client count, so retaining only 311 continuously active clients across 2012 through 2014 eliminated artificial step jumps, while fixing Portugal's March and October Daylight Saving Time transitions at 15-minute resolution—24 slots across 12 flagged hours—prevented false zero or doubled hourly spikes. On PGCB 1175, the raw workbook contained 15 columns, unsorted timestamps, 4,181 off-grid half-hour rows, and 423 duplicate rows removed across 373 duplicate timestamps, alongside 1,055 missing hours imputed via linear and seasonal donor profiles. Our physical-balance and 168-hour rolling MAD filter repaired 57 demand typos—such as 117,000 megawatts—and a 64.5-million-megawatt generation entry, cutting demand excess kurtosis from 183.6 down to -0.46 while deliberately preserving the real October 2022 national blackout. Figure 2 highlights the resulting seasonal profiles: Portugal drops sharply on Saturday and Sunday, whereas Bangladesh dips gently on Friday-Saturday and surges in May heat. All invariants pass 22 out of 22 automated acceptance tests.

---

## Slide 4: Milestone M2: Chronological Windows & Lecture 04 Decomposition
*Anti-Leakage Split Design & Additive vs. Multiplicative Variance Proof (Train-Only)*  
**Timing:** `3:25 – 4:40 (75s)`

- UCI #321 Split: Train 2012-01..2014-06 (21,888h) | Val Q3 2014 (2,208h) | Test Q4 2014 (2,208h, 0 imputed).
- PGCB #1175 Split: Train 2023–2024 (17,544h) | Val Q1 2025 (2,160h) | Test Apr–May 2025 (1,464h, 0 imputed, 0 outlier edits).
- UCI #321 Lecture 04 Check: 24h amplitude vs. level r = +0.9772; Multiplicative cuts residual variance 2.95× (165.2 vs. 487.1) → Multiplicative HW.
- PGCB #1175 Lecture 04 Check: Amplitude-level corr is negative (r = -0.3154); Additive achieves lower variance (365,955 vs. 414,232) → Additive HW.

![Slide 4 Visual](../outputs/figures/eda_uci321_decomposition.png)

![Slide 4 Visual](../outputs/figures/eda_pgcb1175_decomposition.png)

> **Speaker Script (167 words | ~1 min 09s):** In Milestone M2, we locked down chronological Train, Validation, and Test windows and executed Lecture 04 decomposition strictly on the training slice to avoid specification leakage. Specifically, UCI 321 trains on 21,888 hours, validates on Q3 2014, and tests on Q4 2014; PGCB trains on 17,544 hours across 2023–2024, validates on Q1 2025, and tests on April through May 2025 with zero imputed hours. As Figures 3 and 4 illustrate side by side, Lecture 04 produced opposite yet physically intuitive recommendations for our two grids. On Portugal's UCI 321, daily peak-to-trough swings expand proportionally with overall load level, yielding a tight positive correlation of +0.9772 and reducing original-unit residual variance by 2.95 times under multiplicative decomposition (165.2 versus 487.1). On Bangladesh's PGCB 1175, however, extreme pre-monsoon nights keep evening air-conditioning load elevated even after midnight, compressing the daily swing at higher load levels with a negative correlation of -0.3154. Consequently, additive decomposition yields lower residual variance on PGCB, setting up a clean out-of-sample test of course theory.

---

## Slide 5: Milestone M2: ACF/PACF Periodicity & Lecture 07 Stationarity
*Justifying s = 24, period_len = 24, and Stepwise Differencing (D = 1, d = 1)*  
**Timing:** `4:40 – 5:55 (75s)`

- Dominant daily cycle on Train: raw ACF(24) = 0.9870 (UCI #321) & 0.9065 (PGCB #1175) → sets s = 24 (HW/SARIMA) and period_len = 24 (SparseTSF).
- Key Grid Contrast: Strong weekly regularity in Portugal (ACF(168) = 0.9605) vs. weaker weekly regularity in Bangladesh (ACF(168) = 0.7146).
- Lecture 07 Stepwise Differencing: Seasonal D=1 (s=24) first leaves slow non-seasonal decay (ACF(1) = 0.87 / 0.96); adding d=1 cuts variance 3.8× / 12.4× (ADF = -35.49 / -35.85, p < 1e-300).
- Post-diff ACF spikes sharply at lag 24 (-0.376 / -0.461) → textbook SMA(1) Box-Jenkins signature.

![Slide 5 Visual](../outputs/figures/eda_uci321_acf_pacf.png)

![Slide 5 Visual](../outputs/figures/eda_pgcb1175_acf_pacf.png)

![Slide 5 Visual](../outputs/figures/eda_stationarity_differencing.png)

> **Speaker Script (174 words | ~1 min 12s):** Figures 5, 6, and 7 present our train-only autocorrelation and stationarity diagnostics. On both grids, raw ACF peaks sharply at lag 24—0.9870 on Portugal and 0.9065 on Bangladesh—providing direct empirical justification for setting the seasonal period s equal to 24 in Holt-Winters and SARIMA, as well as period_len equal to 24 in SparseTSF. Notice, however, a telling structural contrast at lag 168: one-week autocorrelation stays remarkably high at 0.9605 in Portugal but decays to 0.7146 in Bangladesh. Following Lecture 07 stepwise differencing—applying seasonal D equals 1 at lag 24 before regular d equals 1—slashes series variance by 3.8 times on Portugal (from 146.5 to 38.4) and 12.4 times on Bangladesh (from over 1.02 million to 83,088), driving Augmented Dickey-Fuller statistics below -35 with p-values under 1e-300. Note also that per project specifications we relied on ADF tests without an extra KPSS check. In the bottom panels of Figures 5 and 6, the differenced series reveal textbook negative lag-24 ACF spikes characteristic of a seasonal MA(1) component, alongside a secondary weekly spike at lag 168.

---

## Slide 6: Milestone M3: Holt-Winters (Lec 03) & Box-Jenkins SARIMA (Lec 07)
*Strict Train-Only Parameter Estimation, Root Audits & Causal Kalman Filtering*  
**Timing:** `5:55 – 7:15 (80s)`

- Holt-Winters (ETS, 4 params, 0.40–2.12s): Damped trend beats undamped on Val; Lecture 04 seasonal choice wins Test on BOTH grids (Mul -27.6% vs Add on UCI #321; Add beats Mul on PGCB).
- SARIMA Grid (6 candidates × 2 grids): Explicit root audit rejects non-invertible (1,1,2)(0,1,1,24) on UCI #321 (|MA root| = 0.999995); SARIMA(1,1,1)(1,1,1,24) wins Train BIC on BOTH grids (5 params).
- Exact Causal Rolling Forecast: Single-pass Kalman filtering with frozen Train params & σ² verified 0.000e+00 identical to refitting on full[:origin].
- Diagnostic Nuance: SARIMA whitens lag-1 & lag-24 (|ACF| <= 0.004), yet LB Q(24) fails p > 0.05 due to unmodeled lag-168 weekly leak (+0.115 / +0.117) and large-N power.

![Slide 6 Visual](../outputs/figures/eval_residual_diagnostics.png)

> **Speaker Script (170 words | ~1 min 10s):** Turning to Milestone M3 classical models, Holt-Winters validates Lecture 04 out of sample on both grids: damped multiplicative ETS wins Portugal by 27.6% over additive (10.98 versus 15.17 MWh), while damped additive ETS outperforms multiplicative on Bangladesh across both horizons. For Box-Jenkins SARIMA, we estimated six candidates per grid via Maximum Likelihood and ran an explicit post-fit polynomial root audit, catching a boundary non-invertibility in candidate (1,1,2)(0,1,1,24) on Portugal where the minimum MA root modulus fell to 0.999995. Among valid models, SARIMA(1,1,1)(1,1,1,24) won Train BIC on both grids and executed exact causal rolling forecasts via single-pass Kalman filtering, verified 0.000e+00 identical to refitting on partial prefixes. Figure 11 highlights the most instructive classical diagnostic: while SARIMA eliminates lag-1 and lag-24 residual autocorrelation almost to zero (at or below 0.004), a single seasonal period of 24 structurally leaves a +0.115 to +0.117 weekly correlation spike at lag 168. Combined with large-sample chi-square power across roughly 20,000 training hours, this explains why formal Ljung-Box Q(24) tests remain significant even after diurnal whitening.

---

## Slide 7: Milestone M4: SparseTSF (ICML 2024 Oral / TPAMI 2026)
*Cross-Period Sparse Forecasting with Only 55–235 Trainable Parameters (<1k)*  
**Timing:** `7:15 – 8:30 (75s)`

- Pipeline: Instance Mean Centering → 25-tap Conv1d + Skip → Periodic Downsampling (720/24 = 30 days × 24 hourly phases) → Shared Linear(30 → seg_y) → Upsample + Mean Restore.
- Exact Parameter Budget: 55 trainable params for H=24 (25 + 30×1) and 235 params for H=168 (25 + 30×7) — strictly < 1,000 parameters.
- Zero-Leakage Training: Train-only StandardScaler, Adam(lr=0.02), Val early stopping (patience=7), 5 deterministic seeds (42..46).
- Lookback Integrity: First Test origin draws seq_len = 720 strictly from the final 30 days of Validation.

![Slide 7 Visual](../outputs/figures/eval_sparsetsf_interpretability.png)

> **Speaker Script (184 words | ~1 min 16s):** Milestone M4 introduces SparseTSF, an ICML 2024 Oral neural architecture designed specifically for periodic time-series forecasting under extreme parameter efficiency. Rather than flattening all 720 lookback hours into a dense multi-million-parameter network prone to overfitting, SparseTSF subtracts the window mean, applies a lightweight 25-tap 1D convolution with a residual skip connection, and downsamples the sequence by period 24 into 24 parallel hourly phase tracks each spanning 30 historical days. A single bias-free linear layer maps those 30 days to 1 day ahead for H equals 24—using just 55 trainable parameters total—or 7 days ahead for H equals 168 using 235 parameters, strictly below our 1,000-parameter ceiling. We train five deterministic seeds (42 through 46) with a strictly Train-only StandardScaler, Adam optimizer, cosine annealing, and Validation early stopping, while drawing the first Test lookback strictly from Validation. As Figure 13 reveals, inspecting those 30 shared weights shows SparseTSF spontaneously discovers domain-specific weekly harmonics: on Portugal it learns +0.64 yesterday, +0.25 seven days ago, and -0.20 eight days ago to capture weekend transitions, while on Bangladesh it weights -7, -14, -21, and -28 day lags evenly.

---

## Slide 8: Master Results Overview (All Datasets, Models & Horizons)
*Identical Non-Overlapping Rolling-Origin Test Evaluation (5-Seed Mean ± Std for SparseTSF)*  
**Timing:** `8:30 – 9:45 (75s)`

- UCI #321 H=24 (2,208h): SparseTSF 7.09 ± 0.03 MWh (4.03%) < SARIMA 8.76 (5.02%) < HW 10.98 (5.80%).
- UCI #321 H=168 (2,184h): SparseTSF 9.46 ± 0.09 MWh (5.10%) < SARIMA 11.55 (6.82%) < HW 12.71 (6.97%).
- PGCB #1175 H=24 (1,464h): SARIMA 859.72 MW (6.82%) < SparseTSF 939.37 ± 21.78 (7.68%, best RMSE 1,270.28) < HW 1,134.75 (9.04%).
- PGCB #1175 H=168 (1,344h): SparseTSF 1,107.22 ± 39.48 MW (8.71%) < HW 1,304.18 (10.12%) < SARIMA 1,393.02 (10.91%).

![Slide 8 Visual](../outputs/figures/eval_metrics_comparison.png)

> **Speaker Script (155 words | ~1 min 04s):** Figure 8 summarizes our complete out-of-sample benchmark across all four models, two horizons, and two power grids using identical non-overlapping rolling-origin Test blocks. Notice first the stark gap in scale-free accuracy between datasets: Portugal spans 4.03% to 6.97% MAPE across models, whereas Bangladesh spans 6.82% to 10.91% MAPE. Second, observe our reporting rigor: the bar values and master table report SparseTSF's 5-seed mean plus or minus standard deviation across seeds 42 through 46, showing razor-thin variance on Portugal (±0.03 megawatt-hours at H equals 24) and bounded spread on Bangladesh (±21.8 megawatts), while Diebold-Mariano tests and regime breakdowns evaluate the 5-seed ensemble average forecast. On Portugal, SparseTSF wins decisively at both horizons (7.09 and 9.46 MWh) and stands as the only model to achieve MASE near 1.0 relative to seasonal naive. On Bangladesh, however, a textbook horizon crossover occurs: SARIMA wins day-ahead MAE (859.72 MW) while SparseTSF reclaims a decisive victory at week-ahead horizons (1,107.22 MW).

---

## Slide 9: Deep Dive 1: UCI #321 (Portugal) Forecasts & Weekend Transitions
*Why SparseTSF Beats SARIMA by 19.1% (p = 5.86e-05) and HW by 35.4%*  
**Timing:** `9:45 – 11:00 (75s)`

- Core Weekdays (Tue–Fri): SARIMA (7.95 MWh) and SparseTSF (7.91 MWh) are virtually tied.
- Transition Days (Sat & Mon, 624h): Single-seasonal SARIMA smears Friday load onto Saturday (Sat MAE 10.79 MWh, MPE -6.28%), while SparseTSF cuts transition MAE by 46.7% (5.26 vs. 9.86 MWh, MASE = 0.758)!
- Only model to beat Seasonal Naive (s=24) on both H=24 (-8.5%) and H=168 (-6.8%), with ±0.03 MWh seed stability.
- SARIMA 95% Kalman PIs remain well calibrated (97.0% H=24, 99.0% H=168), though H=168 width widens to 261.1 MWh.

![Slide 9 Visual](../outputs/figures/eval_uci321_forecasts.png)

> **Speaker Script (137 words | ~0 min 57s):** Figure 9 zooms into Portugal's Q4 2014 Test window (2,208 hours total), explaining exactly why SparseTSF beats SARIMA by 19.1% at day-ahead and 18.0% at week-ahead horizons, and beats Holt-Winters by 35.4% and 25.5%—all highly significant under Newey-West Diebold-Mariano HAC tests (p under 1e-4). On core weekdays from Tuesday through Friday, SARIMA and SparseTSF perform almost identically at 7.95 versus 7.91 megawatt-hours MAE. The decisive separation happens on Saturday and Monday calendar transitions. Because single-seasonal SARIMA only looks back 24 hours seasonally, it carries Friday's high industrial load onto Saturday morning, causing a -6.28% over-prediction bias and 10.79 MWh MAE. SparseTSF's 30-day cross-period weights directly align Saturday with the previous Saturday and subtract prior-week weekday offsets, slashing transition-day error by 46.7% down to 5.26 megawatt-hours (MASE 0.758) while SARIMA retains conservative 97% to 99% Kalman interval coverage.

---

## Slide 10: Deep Dive 2: PGCB #1175 (Bangladesh) & The Horizon Crossover
*Immediate d=1 Level Anchoring (H=24) vs. Bounded Multi-Week Stability (H=168)*  
**Timing:** `11:00 – 12:15 (75s)`

- H=24 (1-Day-Ahead): SARIMA anchors hour-1 directly to y(t-1) via d=1 (lead-1h MAE 134.6 MW vs. SparseTSF 1,091.2 MW) → SARIMA wins MAE (859.72 vs. 939.37 MW); SparseTSF wins RMSE (1,270.28 MW; DM p = 0.33).
- H=168 (7-Day-Ahead): SARIMA's d=1 unit root accumulates drift across 7 days (Day-7 MAE balloons to 2,176 MW; RMSE 2,014.75 MW; 95% PI width 12,189 MW).
- SparseTSF stays bounded across all 7 days (Day-7 MAE 891.6 MW), slashing SARIMA's H=168 MAE by 20.5% and RMSE by 30.4%, beating Holt-Winters significantly (DM p = 0.0389).
- Holt-Winters damped trend prevents H=168 blowup (1,304.18 MW < SARIMA 1,393.02 MW), though Val-calibrated PIs under-cover (66.8% / 57.4%) due to Q1 winter → Apr–May summer variance jump.

![Slide 10 Visual](../outputs/figures/eval_pgcb1175_forecasts.png)

> **Speaker Script (162 words | ~1 min 07s):** Figure 10 showcases Bangladesh's volatile April-to-May 2025 Test window (1,464 hours), where pre-monsoon heatwaves drive demand above 16 gigawatts and load shedding appears in 63.2% of hours. Here we observe a classic time-series bias-variance trade-off. At H equals 24, SARIMA's first-order differencing anchors hour-1 forecasts directly to the most recent observed load, yielding a lead-1h MAE of just 134.6 megawatts compared to 1,091.2 megawatts for SparseTSF's 30-day window-mean centering. Thus SARIMA wins day-ahead MAE (859.72 versus 939.37 MW) while SparseTSF wins RMSE (1,270.28 MW) and remains statistically tied on Diebold-Mariano tests (p equals 0.33). By Day 4 to Day 7 of the H equals 168 horizon, however, SARIMA's integrated unit root drifts away—pushing Day-7 MAE to 2,176 megawatts and blowing its 95% interval width out to 12,189 megawatts. SparseTSF avoids recursive drift entirely, cutting H equals 168 MAE by 20.5% and RMSE by 30.4%, while Holt-Winters damped trend beats SARIMA at H equals 168 though its Q1-calibrated intervals under-cover summer Test variance.

---

## Slide 11: Diagnostic Discovery: The PGCB Load-Shedding Paradox & Lead-Time Decay
*Univariate Forecast Errors Peak During Storm Cool-Downs, Not Heatwave Plateaus*  
**Timing:** `12:15 – 13:30 (75s)`

- Active Load Shedding (LS > 0 MW, 63.2% of Test, mean 13,735 MW): All models achieve LOWER MAPE (SARIMA 5.61%, SparseTSF 5.64%, HW 7.77%).
- Heavy Load Shedding (LS > 200 MW, mean 14,790 MW): SARIMA achieves 2.81% MAPE (MASE = 0.624) as heatwave load hugs a steady capacity ceiling.
- Zero Load Shedding (LS = 0 MW, 36.8% of Test, mean 11,816 MW): MAPE surges to 8.91%–11.20% with strong over-prediction (SparseTSF MPE = -6.06%, bias -605.8 MW).
- Physical Explanation: Sudden pre-monsoon Nor'wester (Kalbaishakhi) thunderstorms plunge cooling demand by 2–4 GW overnight, wiping out deficits and surprising every univariate model.

![Slide 11 Visual](../outputs/figures/eval_horizon_decay_and_regimes.png)

> **Speaker Script (152 words | ~1 min 03s):** Retaining the load_shedding metadata column from Milestone M1 revealed a counterintuitive operational discovery illustrated in Figure 12. One might naturally expect forecasting errors to spike during heavy load shedding, when the national grid is under maximum physical stress. Instead, our regime stratification proves the exact opposite. During active load-shedding hours (63.2% of Test) and heavy load-shedding hours above 200 megawatts, national demand sits persistently against the country's generation ceiling around 14.8 gigawatts, allowing SARIMA to achieve just 2.81% MAPE and MASE of 0.624. Conversely, during zero load-shedding hours (36.8% of Test), MAPE jumps to 8.91% through 11.20% with heavy negative bias (-605.8 megawatts and -6.06% MPE for SparseTSF). Why does this happen? Because in April and May Bangladesh, sudden pre-monsoon Nor'wester (Kalbaishakhi) thunderstorms cool temperatures abruptly, collapsing air-conditioning demand by 2 to 4 gigawatts overnight and wiping out supply deficits—an exogenous weather shock no univariate model can foresee from past load alone.

---

## Slide 12: Parameter Efficiency & Runtime Pareto
*Ultra-Lightweight SOTA (<0.25k Params) Running Comfortably on CPU*  
**Timing:** `13:30 – 14:35 (65s)`

- All 3 core models remain radically compact (<1,000 parameters): Holt-Winters (4), SARIMA (5), SparseTSF (55 for H=24; 235 for H=168).
- Fit / Single-Seed Training (CPU): Holt-Winters 0.40–2.12s | SARIMA 12.95–22.85s | SparseTSF 18.05–43.61s.
- Test Inference Speed (entire test set): SparseTSF 1.1–4.4 ms (124×–235× faster than SARIMA; 1,963×–2,630× faster than ETS on UCI #321 and 180×–245× on PGCB #1175).
- Reproducibility: Tight 5-seed stability on Portugal (±0.03 MWh / ±0.02% MAPE) and bounded variance on Bangladesh (±21.78 MW / ±0.18% MAPE).

![Slide 12 Visual](../outputs/figures/eval_efficiency_pareto.png)

> **Speaker Script (152 words | ~1 min 03s):** Figure 14 maps every model along the parameter-efficiency and CPU runtime Pareto frontier, separating the tightly clustered H equals 24 and H equals 168 points cleanly. All three core models adhere strictly to an ultra-lightweight footprint well under 1,000 parameters: 4 for Holt-Winters, 5 for SARIMA, and 55 to 235 for SparseTSF—over 99% smaller than typical Transformer baselines. Training a single SparseTSF seed on an ordinary laptop CPU takes 18 to 44 seconds, comparable to SARIMA's 13 to 23 seconds, while Test-set inference across an entire quarter finishes in just 1.1 to 4.4 milliseconds. Specifically, SparseTSF runs 124 to 235 times faster at inference than SARIMA Kalman filtering, and outperforms Holt-Winters by roughly 1,963 to 2,630 times on UCI 321 and 180 to 245 times on PGCB 1175. Equally important, 5-seed reproducibility variance remains razor-thin on Portugal (±0.03 MWh / ±0.02% MAPE) and tightly bounded on Bangladesh (±21.78 MW / ±0.18% MAPE).

---

## Slide 13: Which Dataset(s) Fit Better with Which Model(s), and Why?
*Evidence-Backed Synthesis Matrix Answering the Central IS104IU Research Question*  
**Timing:** `14:35 – 16:00 (85s)`

- 1. Better-Fitting Dataset Overall → UCI #321 (Portugal): Lower MAPE across every model (4.03%–6.97% vs. 6.82%–10.91%) thanks to stationary 311-client aggregation, high weekly regularity (ACF(168)=0.9605 vs. 0.7146), and zero supply rationing.
- 2. Best Model for Multi-Seasonal Grids & Week-Ahead (H=168) → SparseTSF: Wins UCI #321 H=24 (-19.1% vs. SARIMA), UCI #321 H=168 (-18.0%), and PGCB H=168 (-20.5% MAE, -30.4% RMSE) by capturing weekly harmonics directly without recursive drift.
- 3. Best Model for Short-Horizon (H=24) Volatile Level Shifts → SARIMA: Wins PGCB H=24 MAE (859.72 MW) & MAPE (6.82%) via immediate d=1 level anchoring + calibrated analytical 95% PIs (87.6%–99.0% coverage).
- 4. Best Sub-Second Baseline → Holt-Winters: Validated Lecture 04 variance theory out-of-sample on both grids and stabilized PGCB H=168 via trend damping.

> **Speaker Script (166 words | ~1 min 09s):** We now synthesize all empirical evidence to directly answer the central research question: which datasets fit better with which models, and why. First, across every model family, Portugal's UCI 321 fits substantially better than Bangladesh's PGCB 1175—with MAPEs roughly half as large (4.03% to 6.97% versus 6.82% to 10.91%)—because 311-client aggregation yields a high weekly signal-to-noise ratio (ACF 168 equals 0.9605 versus 0.7146) and zero storm or supply-rationing shocks. Second, model selection follows a crisp structural rule. Deploy SparseTSF whenever multi-week calendar patterns or 7-day planning horizons matter: it dominates both Portugal horizons (-19.1% and -18.0% versus SARIMA) and Bangladesh week-ahead forecasts (-20.5% MAE and -30.4% RMSE) because its 30-day cross-period layer recovers weekly harmonics directly without unit-root drift. Conversely, deploy Box-Jenkins SARIMA for 24-hour operational dispatch on volatile developing grids where immediate d equals 1 level anchoring captures sudden heatwaves and analytical Kalman 95% prediction intervals (87.6% to 99.0% coverage) are required for reserve sizing, while Holt-Winters offers a sub-2-second damped baseline confirming Lecture 04.

---

## Slide 14: Limitations, Future Work & Operational Recommendations
*Translating Diagnostic Nuances into Grid-Ready Forecasting Systems*  
**Timing:** `16:00 – 17:00 (60s)`

- Methodological Transparency: Single-seasonal s=24 SARIMA leaks lag-168 weekly correlation (LB Q(24) p < 0.05); HW Val-RMSE PIs under-cover PGCB summer variance (66.8%/57.4%); ADF-only protocol (no KPSS).
- Exogenous Weather & Calendar Features: Adding temperature, humidity, Kalbaishakhi storm warnings, and national holidays targets the -6.06% storm over-forecasting bias on PGCB.
- Double-Seasonal Classical & Conformal Uncertainty: Extending SARIMAX with weekly Fourier terms (s=168) fixes lag-168 leakage; wrapping SparseTSF in split-conformal intervals adds calibrated 95% bounds.
- Hybrid Grid Dispatch Strategy: Blend SARIMA short-lead anchoring (hours 1–12) with SparseTSF multi-day cross-period stability (hours 13–168).

> **Speaker Script (130 words | ~0 min 54s):** Honest diagnostic auditing also clarifies five methodological boundaries and four concrete engineering upgrades. First, single-seasonal s-equals-24 SARIMA leaves weekly lag-168 autocorrelation in residuals (LB Q(24) p under 0.05), and on UCI 321 its non-seasonal AR1 and MA1 coefficients are individually insignificant because (0,1,1)(1,1,1,24) was outside our six-candidate grid. Second, Holt-Winters' validation-calibrated Gaussian intervals under-cover PGCB's hotter summer test regime (66.8% and 57.4%), SparseTSF provides point forecasts without aleatoric PIs, and our pipeline ran ADF tests without a confirmatory KPSS check. These findings point directly to four distinct next steps: incorporating meteorological and Kalbaishakhi storm-alert covariates into ARIMAX and multivariate SparseTSF to eliminate the -6.06% storm bias, adding weekly Fourier terms to SARIMAX, calibrating SparseTSF with distribution-free conformal prediction intervals, and combining SARIMA's hour 1-to-12 anchoring with SparseTSF's multi-day cross-period stability.

---

## Slide 15: Conclusion, Deliverables & Reproducibility
*100% Auditable Single-Source-of-Truth Pipeline (M1 → M5)*  
**Timing:** `17:00 – 18:00 (60s)`

- Cleaned Hourly Datasets: data/processed/uci321_hourly.parquet (26,304h) & pgcb1175_hourly.parquet (89,101h), 0 NaNs, strict 1h monotonic.
- Verified Reproducible Pipeline: src/01_clean_and_align.py → src/06_build_report_and_slides.py + src/sparsetsf/model.py (22/22 unit & QA tests passing).
- Deliverables: APA 7th Report (IS104IU_Final_Report.docx & .md), 14 figures @ 300 DPI, 100% JSON/parquet-sourced metrics & synchronized 15-slide deck.
- Thank you for your attention! We welcome your questions on methodology, diagnostics, and implementation.

> **Speaker Script (145 words | ~1 min 00s):** In conclusion, our study demonstrates that pairing classical IS104IU statistical theory with an ultra-lightweight 55-to-235-parameter SparseTSF architecture delivers both strong predictive accuracy and deep diagnostic understanding across developed and developing power grids. We leave with two clean, zero-NaN, strictly monotonic hourly Parquet datasets (26,304 hours on UCI 321 and 89,101 hours on PGCB 1175), a fully modular Python pipeline from src/01 through src/06, and complete APA 7th Edition Word and Markdown reports alongside this 15-slide deck embedding all 14 figures at 300 DPI. Every quantitative metric, diagnostic test, APA 7th table, and chart across our deliverables is generated deterministically from verified JSON and parquet artifacts and guarded by 22 out of 22 automated unit and quality-assurance tests. Thank you very much Ms. Chi and classmates for your time and attention, and we would be delighted to answer any questions on our methodology, diagnostics, or implementation.

---
