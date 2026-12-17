"""Black-box QA acceptance tests for IS104IU Milestones M3, M4, and M5.

Verifies every invariant in `.agents/rules/project-spec.md`:
  - M3 Classical models (Holt-Winters Lecture 03 + Box-Jenkins SARIMA Lecture 07)
  - M4 PyTorch SparseTSF (ICML 2024 Oral, <1k params, 5 seeds, zero leakage)
  - Strict cross-model timestamp alignment & exact Lecture 02 metric recalculation
  - M5 300-DPI figures, unified comparison tables, and 100% numeric Single-Source-of-Truth
    audit across Report (.md & .docx) and Slides (.md & .html).

Run all project tests:
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from docx import Document
from docx.oxml.ns import qn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_utils import compute_lecture02_metrics, load_dataset_splits  # noqa: E402
from sparsetsf import SparseTSF, count_parameters  # noqa: E402

METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
REPORT_DIR = REPO_ROOT / "report"
SLIDES_DIR = REPO_ROOT / "slides"

CLASSICAL_JSON = METRICS_DIR / "classical_results.json"
SPARSETSF_JSON = METRICS_DIR / "sparsetsf_results.json"
COMPARISON_JSON = METRICS_DIR / "comparison_summary.json"
COMPARISON_CSV = METRICS_DIR / "comparison_table.csv"
CLASSICAL_PREDS = METRICS_DIR / "predictions_classical.parquet"
SPARSETSF_PREDS = METRICS_DIR / "predictions_sparsetsf.parquet"

REPORT_MD = REPORT_DIR / "IS104IU_Final_Report.md"
REPORT_DOCX = REPORT_DIR / "IS104IU_Final_Report.docx"
SLIDES_MD = SLIDES_DIR / "IS104IU_Presentation.md"
SLIDES_HTML = SLIDES_DIR / "IS104IU_Presentation.html"

REQUIRED_EDA_FIGURES = [
    "eda_timeseries_overview.png",
    "eda_seasonal_profiles.png",
    "eda_uci321_decomposition.png",
    "eda_pgcb1175_decomposition.png",
    "eda_uci321_acf_pacf.png",
    "eda_pgcb1175_acf_pacf.png",
    "eda_stationarity_differencing.png",
]

REQUIRED_M5_FIGURES = [
    "eval_uci321_forecasts.png",
    "eval_pgcb1175_forecasts.png",
    "eval_metrics_comparison.png",
    "eval_horizon_decay_and_regimes.png",
    "eval_residual_diagnostics.png",
    "eval_sparsetsf_interpretability.png",
    "eval_efficiency_pareto.png",
]

ALL_14_FIGURES = REQUIRED_EDA_FIGURES + REQUIRED_M5_FIGURES


class TestM3ClassicalModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classical = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))
        cls.eda = json.loads((METRICS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
        cls.df_preds = pd.read_parquet(CLASSICAL_PREDS)

    def test_m3_script_and_seed_42(self) -> None:
        script = REPO_ROOT / "src" / "03_models_classical.py"
        self.assertTrue(script.is_file())
        txt = script.read_text(encoding="utf-8")
        self.assertRegex(txt, r"(?i)\bseed\b\s*=\s*42\b")
        self.assertEqual(self.classical["metadata"]["seed"], 42)

    def test_holt_winters_matches_lecture04_and_has_variants(self) -> None:
        for ds in ("uci321", "pgcb1175"):
            hw = self.classical["datasets"][ds]["holt_winters"]
            rec_l4 = self.eda[ds]["decomposition_lecture04"]["recommended_hw_seasonal"]
            self.assertEqual(hw["lecture04_recommended_seasonal"], rec_l4)
            self.assertEqual(hw["selected"]["seasonal"], rec_l4)
            self.assertGreaterEqual(len(hw["variants_train_val_comparison"]), 4)
            self.assertIn("24", hw["selected"]["horizons"])
            self.assertIn("168", hw["selected"]["horizons"])
            for h in ("24", "168"):
                hobj = hw["selected"]["horizons"][h]
                for k in ("mae", "rmse", "mape", "mpe", "mase"):
                    self.assertIn(k, hobj["test_metrics"])
                self.assertIn("empirical_coverage", hobj["prediction_interval_95"])

    def test_sarima_box_jenkins_roots_diagnostics_and_intervals(self) -> None:
        for ds in ("uci321", "pgcb1175"):
            sar = self.classical["datasets"][ds]["sarima"]
            self.assertGreaterEqual(len(sar["candidates_table"]), 5)
            sel = sar["selected"]
            self.assertEqual(sel["order"][1], 1)
            self.assertEqual(sel["seasonal_order"][1], 1)
            self.assertEqual(sel["seasonal_order"][3], 24)
            self.assertTrue(sel["is_stationary_roots"], f"{ds}: SARIMA AR roots not stationary")
            self.assertTrue(sel["is_invertible_roots"], f"{ds}: SARIMA MA roots not invertible")
            self.assertIn("24", sel["train_residual_diagnostics"]["ljung_box"])
            self.assertIn("48", sel["train_residual_diagnostics"]["ljung_box"])
            for h in ("24", "168"):
                pi = sel["horizons"][h]["prediction_interval_95"]
                self.assertEqual(pi["method"], "exact_kalman_analytical_95pct_ci")
                self.assertGreater(pi["empirical_coverage"], 0.5)
                self.assertLessEqual(pi["empirical_coverage"], 1.0)


class TestM4SparseTSF(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sparse = json.loads(SPARSETSF_JSON.read_text(encoding="utf-8"))
        cls.df_preds = pd.read_parquet(SPARSETSF_PREDS)

    def test_pytorch_sparsetsf_forward_and_sub_1k_params(self) -> None:
        for h, expected_params in ((24, 55), (168, 235)):
            m = SparseTSF(seq_len=720, pred_len=h, enc_in=1, period_len=24, model_type="linear")
            pinfo = count_parameters(m)
            self.assertEqual(pinfo["trainable_params"], expected_params)
            self.assertLess(pinfo["trainable_params"], 1000)
            x = torch.randn(4, 720, 1)
            y = m(x)
            self.assertEqual(tuple(y.shape), (4, h, 1))
            self.assertTrue(torch.isfinite(y).all())

    def test_five_seeds_anti_leakage_scaler_and_summary_recalculation(self) -> None:
        self.assertEqual(self.sparse["metadata"]["seeds"], [42, 43, 44, 45, 46])
        for ds in ("uci321", "pgcb1175"):
            bundle = load_dataset_splits(ds)
            train_vals = bundle["train_series"].to_numpy(dtype=np.float64)
            expected_mean = float(np.mean(train_vals))
            expected_std = float(np.std(train_vals, ddof=0))
            val_start = pd.Timestamp(bundle["window"]["val_start"])
            val_end = pd.Timestamp(bundle["window"]["val_end"])

            for h in ("24", "168"):
                hobj = self.sparse["datasets"][ds]["horizons"][h]
                self.assertLess(hobj["architecture"]["trainable_params"], 1000)
                self.assertEqual(len(hobj["per_seed_runs"]), 5)

                # Anti-leakage scaler check (strictly Train)
                sc = hobj["training_config"]["scaler_train_only"]
                self.assertAlmostEqual(sc["mean"], expected_mean, places=6)
                self.assertAlmostEqual(sc["std"], expected_std, places=6)

                # Anti-leakage lookback check (first test origin draws strictly from Val)
                lb0 = pd.Timestamp(hobj["evaluation_protocol"]["first_origin_lookback_start"])
                lb1 = pd.Timestamp(hobj["evaluation_protocol"]["first_origin_lookback_end"])
                self.assertGreaterEqual(lb0, val_start)
                self.assertEqual(lb1, val_end)

                # Verify 5-seed mean & std exactly match per_seed_runs
                for mk in ("mae", "rmse", "mape", "mpe", "mase"):
                    vals = np.array([r["test_metrics"][mk] for r in hobj["per_seed_runs"]], dtype=float)
                    self.assertAlmostEqual(hobj["metrics_5seed_summary"][mk]["mean"], float(np.mean(vals)), places=6)
                    self.assertAlmostEqual(hobj["metrics_5seed_summary"][mk]["std"], float(np.std(vals, ddof=1)), places=6)


class TestM5AlignmentPlotsAndReportAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classical = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))
        cls.sparse = json.loads(SPARSETSF_JSON.read_text(encoding="utf-8"))
        cls.comp = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
        cls.df_c = pd.read_parquet(CLASSICAL_PREDS)
        cls.df_s = pd.read_parquet(SPARSETSF_PREDS)

    def test_identical_test_timestamps_and_recalculated_metrics(self) -> None:
        for ds in ("uci321", "pgcb1175"):
            bundle = load_dataset_splits(ds)
            mase_scale = bundle["mase_scale_s24"]
            for h in (24, 168):
                sp_sub = self.df_s[(self.df_s["dataset"] == ds) & (self.df_s["horizon"] == h)].sort_values("timestamp")
                self.assertEqual(int(sp_sub[["y_true", "y_pred"]].isna().sum().sum()), 0)

                # Check SparseTSF ensemble metrics match parquet exactly
                sp_recalc = compute_lecture02_metrics(
                    sp_sub["y_true"].to_numpy(), sp_sub["y_pred"].to_numpy(), mase_scale
                )
                sp_logged = self.comp["datasets"][ds]["horizons"][str(h)]["models"]["SparseTSF"]["ensemble_metrics"]
                for k in ("mae", "rmse", "mape", "mpe", "mase"):
                    self.assertAlmostEqual(sp_recalc[k], sp_logged[k], places=6)

                for m_name in ("SeasonalNaive24", "Holt-Winters", "SARIMA"):
                    c_sub = self.df_c[
                        (self.df_c["dataset"] == ds)
                        & (self.df_c["horizon"] == h)
                        & (self.df_c["model"] == m_name)
                    ].sort_values("timestamp")
                    self.assertEqual(len(c_sub), len(sp_sub))
                    self.assertTrue((c_sub["timestamp"].values == sp_sub["timestamp"].values).all())
                    self.assertTrue(np.allclose(c_sub["y_true"].to_numpy(), sp_sub["y_true"].to_numpy(), atol=1e-9))
                    self.assertEqual(int(c_sub[["y_true", "y_pred"]].isna().sum().sum()), 0)

                    recalc = compute_lecture02_metrics(
                        c_sub["y_true"].to_numpy(), c_sub["y_pred"].to_numpy(), mase_scale
                    )
                    logged = self.comp["datasets"][ds]["horizons"][str(h)]["models"][m_name]["metrics"]
                    for k in ("mae", "rmse", "mape", "mpe", "mase"):
                        self.assertAlmostEqual(recalc[k], logged[k], places=6, msg=f"{ds} H={h} {m_name} {k}")

    def test_all_seven_m5_figures_valid_png_300dpi(self) -> None:
        for fname in REQUIRED_M5_FIGURES:
            fpath = FIGURES_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing M5 figure: {fpath}")
            self.assertGreater(fpath.stat().st_size, 20_000)
            with Image.open(fpath) as img:
                self.assertEqual(img.format, "PNG")
                dpi = img.info.get("dpi")
                self.assertIsNotNone(dpi)
                self.assertAlmostEqual(float(dpi[0]), 300.0, delta=1.0)
                self.assertAlmostEqual(float(dpi[1]), 300.0, delta=1.0)
                img.verify()

    def test_report_and_slides_single_source_of_truth_audit(self) -> None:
        self.assertTrue(COMPARISON_CSV.is_file())
        self.assertGreater(COMPARISON_CSV.stat().st_size, 1_500)
        for path in (REPORT_MD, REPORT_DOCX, SLIDES_MD, SLIDES_HTML):
            self.assertTrue(path.is_file(), f"Missing deliverable: {path}")
            self.assertGreater(path.stat().st_size, 10_000, f"Deliverable unexpectedly small: {path}")

        report_txt = REPORT_MD.read_text(encoding="utf-8")
        slides_txt = SLIDES_MD.read_text(encoding="utf-8")
        html_txt = SLIDES_HTML.read_text(encoding="utf-8")

        # Core rubric question directly answered in both report & slides
        self.assertIn("Which Dataset(s) Fit Better with Selected Model(s), and Why?", report_txt)
        self.assertIn("Which Dataset(s) Fit Better with Which Model(s), and Why?", slides_txt)

        # Verify every core metric from comparison_summary.json appears verbatim in Report MD
        for ds in ("uci321", "pgcb1175"):
            for h in ("24", "168"):
                for m_name in ("Holt-Winters", "SARIMA", "SparseTSF"):
                    rec = self.comp["datasets"][ds]["horizons"][h]["models"][m_name]
                    mae_str = f"{rec['metrics']['mae']:,.2f}"
                    mape_str = f"{rec['metrics']['mape']:.2f}%"
                    mase_str = f"{rec['metrics']['mase']:.3f}"
                    self.assertIn(mae_str, report_txt, f"Missing MAE {mae_str} ({ds} H={h} {m_name}) in report")
                    self.assertIn(mape_str, report_txt, f"Missing MAPE {mape_str} ({ds} H={h} {m_name}) in report")
                    self.assertIn(mase_str, report_txt, f"Missing MASE {mase_str} ({ds} H={h} {m_name}) in report")

        # Verify key SparseTSF parameter counts (<1k) appear in Report & Slides
        for token in ("55", "235", "19.1%", "20.5%", "30.4%"):
            self.assertIn(token, report_txt)
            self.assertIn(token, slides_txt)

        # Verify HTML slide deck has 15 slides and embedded PNGs
        self.assertEqual(len(re.findall(r'<section class="slide', html_txt)), 15)
        self.assertGreaterEqual(html_txt.count("data:image/png;base64,"), 10)

        # Verify DOCX opens cleanly and contains structured tables + inline figures
        doc = Document(str(REPORT_DOCX))
        self.assertGreaterEqual(len(doc.tables), 10)
        self.assertGreaterEqual(len(doc.inline_shapes), 14)

    def test_docx_apa7_formatting_and_structure(self) -> None:
        doc = Document(str(REPORT_DOCX))
        report_txt = REPORT_MD.read_text(encoding="utf-8")

        # Normal style: Times New Roman 12.0 pt
        normal = doc.styles["Normal"]
        self.assertEqual(normal.font.name, "Times New Roman")
        self.assertIsNotNone(normal.font.size)
        self.assertAlmostEqual(float(normal.font.size.pt), 12.0, delta=0.1)

        # All 4 section margins == 1.0 in (delta=0.05)
        self.assertGreaterEqual(len(doc.sections), 1)
        for sec in doc.sections:
            for margin in (sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin):
                self.assertAlmostEqual(float(margin.inches), 1.0, delta=0.05)

        # All APA tables: zero vertical borders and zero <w:shd> cell shading
        self.assertGreaterEqual(len(doc.tables), 10)
        for tbl in doc.tables:
            tbl_pr = tbl._tbl.tblPr
            borders = tbl_pr.find(qn("w:tblBorders")) if tbl_pr is not None else None
            if borders is not None:
                for bname in ("left", "right", "insideV"):
                    el = borders.find(qn(f"w:{bname}"))
                    if el is not None:
                        self.assertIn(el.get(qn("w:val")), (None, "none", "nil"))
            for row in tbl.rows:
                for cell in row.cells:
                    tc_pr = cell._tc.tcPr
                    if tc_pr is not None:
                        self.assertIsNone(tc_pr.find(qn("w:shd")), "APA table cell must not contain <w:shd> shading")
                        tc_borders = tc_pr.find(qn("w:tcBorders"))
                        if tc_borders is not None:
                            for bname in ("left", "right"):
                                el = tc_borders.find(qn(f"w:{bname}"))
                                if el is not None:
                                    self.assertIn(el.get(qn("w:val")), (None, "none", "nil"))

        # Word TOC field XML exists
        body_xml = doc.element.body.xml
        self.assertIn("TOC ", body_xml)
        self.assertTrue("instrText" in body_xml or "fldSimple" in body_xml)

        # Zero raw ** or ` tokens in any paragraph or table cell
        for p in doc.paragraphs:
            self.assertNotIn("**", p.text, f"Raw '**' found in paragraph: {p.text[:80]}")
            self.assertNotIn("`", p.text, f"Raw '`' found in paragraph: {p.text[:80]}")
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    self.assertNotIn("**", cell.text, f"Raw '**' found in table cell: {cell.text[:80]}")
                    self.assertNotIn("`", cell.text, f"Raw '`' found in table cell: {cell.text[:80]}")

        # All Markdown tables have uniform unescaped | column counts matching .docx table count (28)
        md_tables: list[list[str]] = []
        cur_tbl: list[str] = []
        in_fence = False
        for ln in report_txt.splitlines():
            stripped = ln.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                cur_tbl.append(stripped)
            elif cur_tbl:
                md_tables.append(cur_tbl)
                cur_tbl = []
        if cur_tbl:
            md_tables.append(cur_tbl)
        self.assertEqual(len(md_tables), len(doc.tables))
        self.assertEqual(len(md_tables), 28)
        for ti, tlines in enumerate(md_tables):
            col_counts = {len(re.split(r"(?<!\\)\|", row_line)) - 2 for row_line in tlines}
            self.assertEqual(len(col_counts), 1, f"Markdown table {ti + 1} has uneven unescaped '|' counts: {col_counts}")

        # No blank page break immediately after the Abstract heading
        abs_idx = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Abstract"), None)
        self.assertIsNotNone(abs_idx, "Missing 'Abstract' heading in DOCX")
        self.assertNotRegex(doc.paragraphs[abs_idx]._p.xml, r'<w:br[^>]*w:type="page"')
        next_para = doc.paragraphs[abs_idx + 1]
        self.assertTrue(next_para.text.strip(), "Paragraph immediately after Abstract heading must not be blank")
        self.assertNotRegex(next_para._p.xml, r'<w:br[^>]*w:type="page"')

        # Cover Page placeholders across .md and .docx
        all_docx_txt = "\n".join(
            [p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells]
        )
        for placeholder in ("[Group Number]", "[Student ID 1]"):
            self.assertIn(placeholder, report_txt, f"Missing {placeholder} in report MD")
            self.assertIn(placeholder, all_docx_txt, f"Missing {placeholder} in report DOCX")

        # References: 7 matching entries across .md and .docx, with -0.5 in hanging indent in .docx
        ref_match = re.search(r"## References\s*\n(.*?)\n---", report_txt, flags=re.S)
        self.assertIsNotNone(ref_match, "Missing References section in report MD")
        md_refs = [
            re.sub(r"^\d+\.\s*", "", ln).replace("*", "").strip()
            for ln in ref_match.group(1).splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(md_refs), 7)

        ref_idx = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "References"), None)
        self.assertIsNotNone(ref_idx, "Missing 'References' heading in DOCX")
        doc_refs: list[str] = []
        for p in doc.paragraphs[ref_idx + 1 :]:
            if p.style.name.startswith("Heading"):
                break
            if p.text.strip():
                fli = p.paragraph_format.first_line_indent
                self.assertIsNotNone(fli, "Reference paragraph missing first_line_indent")
                self.assertLess(float(fli.inches), 0.0)
                self.assertAlmostEqual(float(fli.inches), -0.5, delta=0.05)
                doc_refs.append(p.text.strip())
        self.assertEqual(len(doc_refs), 7)
        self.assertEqual(md_refs, doc_refs)

    def test_slides_sync_and_speaker_pacing(self) -> None:
        slides_txt = SLIDES_MD.read_text(encoding="utf-8")
        html_txt = SLIDES_HTML.read_text(encoding="utf-8")

        self.assertNotIn("11/11", slides_txt)
        self.assertNotIn("423 duplicate timestamps", slides_txt)
        self.assertIn("22/22", slides_txt)
        self.assertIn("373 duplicate timestamps", slides_txt)

        for fname in ALL_14_FIGURES:
            self.assertIn(fname, slides_txt, f"Slide MD missing figure reference: {fname}")

        self.assertEqual(len(re.findall(r'<section class="slide', html_txt)), 15)
        self.assertGreaterEqual(html_txt.count("data:image/png;base64,"), 14)

        speaker_lines = [ln for ln in slides_txt.splitlines() if ln.startswith("> **Speaker Script")]
        self.assertEqual(len(speaker_lines), 15)
        total_words = 0
        for ln in speaker_lines:
            speech = re.sub(r"^>\s*\*\*Speaker Script\s*\([^)]*\):\*\*\s*", "", ln).strip()
            self.assertGreater(len(speech), 0)
            total_words += len(speech.split())
        self.assertGreaterEqual(total_words, 2100, f"Speaker script too short: {total_words} words")
        self.assertLessEqual(total_words, 2800, f"Speaker script too long: {total_words} words")

    def test_all_14_figures_300dpi_integrity(self) -> None:
        self.assertEqual(len(ALL_14_FIGURES), 14)
        for fname in ALL_14_FIGURES:
            fpath = FIGURES_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing figure: {fpath}")
            self.assertGreater(fpath.stat().st_size, 10_000)
            with Image.open(fpath) as img:
                self.assertEqual(img.format, "PNG", f"{fname} is not PNG")
                dpi = img.info.get("dpi")
                self.assertIsNotNone(dpi, f"{fname} missing DPI metadata")
                self.assertEqual(len(dpi), 2)
                self.assertLess(abs(float(dpi[0]) - 300.0), 0.1, f"{fname} x-DPI={dpi[0]}")
                self.assertLess(abs(float(dpi[1]) - 300.0), 0.1, f"{fname} y-DPI={dpi[1]}")
                img.verify()


if __name__ == "__main__":
    unittest.main()
