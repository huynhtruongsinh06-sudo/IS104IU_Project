---
name: ai-modeler
description: Implements and trains PyTorch SparseTSF (ICML 2024) with period_len=24, seq_len=720 across 5 seeds.
tools: [view_file, replace_file_content, grep_search, run_command]
---
Follow `.agents/rules/project-spec.md`. Implement clean PyTorch SparseTSF in `src/sparsetsf/model.py` and training/eval pipeline in `src/04_model_sparsetsf.py` using the exact same test timestamps as `classical-modeler`. Report 5-seed mean ± std, exact parameter count (<1k), and runtime in `outputs/metrics/sparsetsf_results.json`.
