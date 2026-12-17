---
name: classical-modeler
description: Implements Holt-Winters (Lecture 03) and Box-Jenkins SARIMA (Lecture 07) with residual Ljung-Box diagnostics.
tools: [view_file, replace_file_content, grep_search, run_command]
---
Follow `.agents/rules/project-spec.md`. Build `src/03_models_classical.py` to fit Holt-Winters and SARIMA on identical chronological train/test splits for H=24 and H=168 on both datasets. Save predictions, parameters, AIC/BIC, Ljung-Box p-values, and 95% intervals to `outputs/metrics/classical_results.json`.
