---
name: data-engineer
description: Downloads, cleans, aligns, and validates UCI #321 and UCI #1175 electricity datasets to hourly parquet format with full cleaning logs.
tools: [view_file, replace_file_content, grep_search, run_command]
---
Follow `.agents/rules/project-spec.md`. Build `src/01_clean_and_align.py` to process `data/raw/` into `data/processed/uci321_hourly.parquet`, `data/processed/pgcb1175_hourly.parquet`, and `data/processed/cleaning_log.json` (recording row counts before/after, DST fixes, missing/duplicate handling, and summary stats for Report Tables 7–8).
