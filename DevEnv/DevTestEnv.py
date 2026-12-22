#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re
import sys
import json
import time
import threading
from functools import wraps
from importlib import import_module
from datetime import datetime
from pathlib import Path

# ---------- PATH SETUP ----------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# ---------- IMPORTS ----------
_PERF_IMPORT_START = time.perf_counter()

from PageFilter.PageFilterV5 import PageFilter
from VisualDetectionToolLibrary.PanelSearchToolV27 import PanelBoardSearch
from MLTableDetection.TableDetectorML import TableDetectorML
from OcrLibrary.BreakerTableParserAPIv18 import BreakerTablePipeline, API_VERSION

_PERF_IMPORT_TIME = time.perf_counter() - _PERF_IMPORT_START

# ---------- PERFORMANCE TIMING (TEST ENV ONLY) ----------

class PerformanceTracker:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()
        self.panel = None
        self.active_stage = "STARTUP"
        self.report_path = None

    def wrap(self, cls, method, label, *, live=False, kind="stage"):
        original = getattr(cls, method, None)

        if not callable(original):
            return

        @wraps(original)
        def timed(*args, **kwargs):
            parent = self.active_stage
            panel = self.panel

            if kind == "stage":
                self.active_stage = label

            started = time.perf_counter()

            if live:
                print(
                    f"[PERF START] {label} | {panel or 'GLOBAL'}",
                    flush=True
                )

            try:
                return original(*args, **kwargs)

            finally:
                elapsed = time.perf_counter() - started

                if kind == "stage":
                    self.active_stage = parent

                with self.lock:
                    self.events.append({
                        "panel": panel,
                        "stage": label,
                        "parent_stage": parent,
                        "kind": kind,
                        "seconds": round(elapsed, 6),
                    })

                if live:
                    print(
                        f"[PERF END]   {label}: {elapsed:.3f}s",
                        flush=True
                    )

        setattr(cls, method, timed)

    def report(self):
        with self.lock:
            events = list(self.events)

        groups = {}

        for entry in events:
            scope = entry["panel"] or "GLOBAL"
            key = (scope, entry["stage"])

            if key not in groups:
                groups[key] = {
                    "calls": 0,
                    "total_seconds": 0.0,
                    "max_seconds": 0.0,
                }

            group = groups[key]
            group["calls"] += 1
            group["total_seconds"] += entry["seconds"]
            group["max_seconds"] = max(
                group["max_seconds"],
                entry["seconds"]
            )

        print("\n" + "=" * 75)
        print("ARGUS PERFORMANCE REPORT (nested timings overlap)")
        print("=" * 75)

        for scope in dict.fromkeys(key[0] for key in groups):
            print(f"\n--- {scope} ---")

            for (group_scope, stage), group in groups.items():
                if group_scope != scope:
                    continue

                avg = group["total_seconds"] / group["calls"]

                print(
                    f"{stage:39s}  "
                    f"calls={group['calls']:4d}  "
                    f"total={group['total_seconds']:8.3f}s  "
                    f"avg={avg:7.3f}s  "
                    f"max={group['max_seconds']:7.3f}s"
                )

            slow_ocr = sorted(
                (
                    event for event in events
                    if event["kind"] == "ocr"
                    and (event["panel"] or "GLOBAL") == scope
                ),
                key=lambda event: event["seconds"],
                reverse=True
            )[:3]

            for event in slow_ocr:
                print(
                    f"  Slow OCR: {event['seconds']:.3f}s "
                    f"in {event['parent_stage']}"
                )

        print(
            "\nNOTE: Parent stages include child time. "
            "Do not add them together."
        )

        if self.report_path:
            payload = {
                "events": events,
                "summary": [
                    {
                        "panel": scope,
                        "stage": stage,
                        **data,
                    }
                    for (scope, stage), data in groups.items()
                ],
            }

            try:
                with open(
                    self.report_path,
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(payload, file, indent=2)

                print(f"[PERF SAVED] {self.report_path}")

            except Exception as exc:
                print(
                    f"[PERF WARNING] Unable to save report: {exc}"
                )


PERF = PerformanceTracker()

PERF.events.append({
    "panel": None,
    "stage": "DEPENDENCY_IMPORTS",
    "parent_stage": "STARTUP",
    "kind": "stage",
    "seconds": round(_PERF_IMPORT_TIME, 6),
})


# ---------- HIGH-LEVEL TIMING ----------

for cls, method, name, live in [
    (PageFilter, "__init__", "PAGE_FILTER.INIT", True),
    (PageFilter, "readPdf", "PAGE_FILTER.READ_PDF", True),
    (TableDetectorML, "__init__", "PANEL_FINDER.INIT", True),
    (TableDetectorML, "readPdf", "PANEL_FINDER.READ_PDF", True),
    (PanelBoardSearch, "__init__", "PANEL_FINDER.INIT", True),
    (PanelBoardSearch, "readPdf", "PANEL_FINDER.READ_PDF", True),
    (BreakerTablePipeline, "__init__", "PIPELINE.INIT", True),
    (BreakerTablePipeline, "_ensure_analyzer", "PIPELINE.ENSURE_ANALYZER", False),
    (BreakerTablePipeline, "_ensure_header_parser", "PIPELINE.ENSURE_HEADER", False),
    (BreakerTablePipeline, "run", "PANEL.PIPELINE_TOTAL", True),
    (BreakerTablePipeline, "_build_review_overlay", "PANEL.REVIEW_OVERLAY", True),
]:
    PERF.wrap(cls, method, name, live=live)


# ---------- INDIVIDUAL PANEL STAGES ----------

api = import_module(BreakerTablePipeline.__module__)

parser_module = import_module(
    api.BreakerTableParser.__module__
)

analyzer_module = import_module(
    api.BreakerTableAnalyzer.__module__
)

for cls, method, name, live in [
    (api.BreakerTableAnalyzer, "analyze", "PANEL.ANALYZER", True),
    (api.BreakerTableAnalyzer, "_prep", "PANEL.ANALYZER_PREP", False),
    (api.PanelHeaderParser, "parse_panel", "PANEL.HEADER_PARSER", True),
    (api.PanelHeaderParser, "_prep_for_ocr", "PANEL.HEADER_PREP", False),
    (api.BreakerTableParser, "__init__", "PANEL.TABLE_INIT", False),
    (api.BreakerTableParser, "parse_from_analyzer", "PANEL.TABLE_PARSER", True),
    (analyzer_module.BreakerHeaderFinder, "analyze_rows", "PANEL.FIND_HEADER", True),
    (analyzer_module.BreakerFooterFinder, "find_footer", "PANEL.FIND_FOOTER", True),
]:
    PERF.wrap(cls, method, name, live=live)


# ---------- TABLE AND CELL TIMING ----------

for class_name, method, name in [
    ("HeaderBandScanner", "scan", "TABLE.HEADER_SCAN"),
    ("SeparatedLayoutParser", "parse", "TABLE.SEPARATED_LAYOUT"),
    ("CombinedLayoutParser", "parse", "TABLE.COMBINED_LAYOUT"),
    ("SeparatedLayoutParser", "_ocr_body_column_by_rows", "TABLE.SEPARATED_COLUMN_OCR"),
    ("CombinedLayoutParser", "_ocr_body_column_by_rows", "TABLE.COMBINED_COLUMN_OCR"),
    ("SeparatedLayoutParser", "_ocr_row_band_tokens", "TABLE.SEPARATED_CELL_OCR"),
    ("CombinedLayoutParser", "_ocr_row_band_tokens", "TABLE.COMBINED_CELL_OCR"),
    ("BreakerTableParser", "_analyze_description_columns", "TABLE.DESCRIPTIONS"),
]:
    cls = getattr(parser_module, class_name, None)

    if cls is not None:
        PERF.wrap(cls, method, name)


# ---------- IMAGE PREPROCESSING AND VISUAL CHECKS ----------

for function_name, name in [
    ("_prep_cell_for_ocr", "TABLE.CELL_IMAGE_PREP"),
    ("_cell_has_visual_content", "TABLE.VISUAL_CONTENT_CHECK"),
    ("_detect_visual_blank_placeholder", "TABLE.PLACEHOLDER_DETECT"),
    ("_save_cell_prep_comparison", "TABLE.DEBUG_IMAGE_WRITE"),
]:
    PERF.wrap(parser_module, function_name, name)


# ---------- EASYOCR MODEL AND CALL TIMING ----------

try:
    import easyocr

    PERF.wrap(
        easyocr.Reader,
        "__init__",
        "EASYOCR.MODEL_INIT",
        live=True,
        kind="model"
    )

    PERF.wrap(
        easyocr.Reader,
        "readtext",
        "EASYOCR.READTEXT",
        kind="ocr"
    )

except ImportError:
    print(
        "[PERF WARNING] EasyOCR unavailable; "
        "OCR call timing disabled"
    )

# ---------- IO PATHS (fixed typos: PdfOutput / PanelSearchOutput) ----------
INPUT_PDF       = Path("~/ElectricalDiagramAnalyzer/DevEnv/SourcePdf/generic2.pdf").expanduser()
FILTER_OUT_DIR  = Path("~/ElectricalDiagramAnalyzer/DevEnv/PdfOutput").expanduser()
FINDER_OUT_DIR  = Path("~/ElectricalDiagramAnalyzer/DevEnv/PanelSearchOutput").expanduser()
PIPE_OUT_DIR    = Path("~/ElectricalDiagramAnalyzer/DevEnv/ParserOutput").expanduser()
SUMMARY_ROOT_DIR   = Path("~/ElectricalDiagramAnalyzer/DevEnv/JobSummaries").expanduser()
 
for d in (FILTER_OUT_DIR, FINDER_OUT_DIR, PIPE_OUT_DIR, SUMMARY_ROOT_DIR):
    d.mkdir(parents=True, exist_ok=True)

def ms_to_readable(ms: int | float | None) -> str:
    if ms is None:
        return "N/A"

    total_ms = int(ms)
    hours = total_ms // 3_600_000
    remainder = total_ms % 3_600_000
    minutes = remainder // 60_000
    remainder = remainder % 60_000
    seconds = remainder // 1_000
    milliseconds = remainder % 1_000

    return f"{hours:02}:{minutes:02}:{seconds:02}:{milliseconds:03}"


def now_ts_ms() -> int:
    return int(time.time() * 1000)


def build_job_id(pdf_path: Path) -> str:
    base = pdf_path.stem.upper()
    safe = re.sub(r"[^A-Z0-9]+", "_", base).strip("_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{safe}__{stamp}"


def ensure_json_safe(value):
    if isinstance(value, dict):
        return {str(k): ensure_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [ensure_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [ensure_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def normalize_header_attrs(attrs: dict | None) -> dict:
    attrs = attrs or {}
    return {
        "amperage": attrs.get("amperage", "NONE"),
        "spaces": attrs.get("spaces", "NONE"),
        "voltage": attrs.get("voltage", "NONE"),
        "intRating": attrs.get("intRating", "NONE"),
        "mainBreakerAmperage": attrs.get("mainBreakerAmperage", "NONE"),
        "detected_breakers": ensure_json_safe(attrs.get("detected_breakers", [])),
    }


def build_component_summary(
    img_path: str,
    result: dict,
    unnamed_counts: dict[str, int]
) -> dict:
    stages = result.get("results") or {}
    hdr_res = stages.get("header") or {}
    tbl_res = stages.get("parser") or {}

    raw_name = str(
        hdr_res.get("name") or ""
    ).strip()

    base_name = (
        raw_name
        if raw_name
        else "(unnamed)"
    )

    unnamed_counts[base_name] = (
        unnamed_counts.get(base_name, 0) + 1
    )

    occurrence = unnamed_counts[base_name]

    if occurrence == 1:
        final_name = base_name
    else:
        final_name = (
            f"{base_name} ({occurrence})"
        )

    attrs = normalize_header_attrs(
        hdr_res.get("attrs") or {}
    )

    panel_note = str(
        hdr_res.get("panelNote") or ""
    ).strip()

    # --- Existing breakers from description column ---
    existing_breaker_count = int(
        tbl_res.get("existingBreakerCount") or 0
    )

    existing_breaker_note = str(
        tbl_res.get("existingBreakerNote") or ""
    ).strip()

    if existing_breaker_note and existing_breaker_note not in panel_note:
        panel_note = (
            f"{panel_note} | {existing_breaker_note}"
            if panel_note
            else existing_breaker_note
        )

    special_header_type = hdr_res.get(
        "specialHeaderType"
    )

    panel_status = str(
        result.get("panelStatus") or ""
    ).strip()

    # -----------------------------------------
    # Existing-panel metadata
    # Mirror the production server behavior.
    # This does NOT skip or alter the panel.
    # -----------------------------------------
    suspected_existing = bool(
        hdr_res.get(
            "suspectedExisting",
            False,
        )
    )

    existing_reason = str(
        hdr_res.get(
            "existingReason"
        )
        or ""
    ).strip()

    existing_detection = str(
        hdr_res.get(
            "existingDetection"
        )
        or ""
    ).strip()

    return {
        "type": "panelboard",
        "name": final_name,
        "source": str(img_path),

        "panelStatus": panel_status,
        "panelNote": panel_note,

        "hasExistingBreakers": bool(existing_breaker_count),
        "existingBreakerCount": existing_breaker_count,
        "existingBreakerNote": existing_breaker_note,

        "specialHeaderType": (
            ensure_json_safe(
                special_header_type
            )
            if isinstance(
                special_header_type,
                dict,
            )
            else None
        ),

        # Existing-equipment metadata
        "suspectedExisting": (
            suspected_existing
        ),
        "existingReason": (
            existing_reason
        ),
        "existingDetection": (
            existing_detection
        ),

        "attrs": attrs,
    }

def build_default_ui_overrides() -> dict:
    return {
        "panelboards": {
            "bussing_material": "ALUMINUM",
            "allow_plug_on_breakers": True,
            "rating_type": "FULLY_RATED",
            "allow_feed_thru_lugs": True,
            "default_trim_style": "FLUSH",
            "enclosure": "NEMA1",
            "allow_square_d_spd": True,
        },
        "transformers": {
            "winding_material": "ALUMINUM",
            "temperature_rating": 150,
            "default_type": "3PHASESTANDARD",
            "weathershield": False,
            "mounting": "FLOOR",
            "resin_enclosure": "3R",
        },
        "disconnects": {
            "allow_littlefuse": True,
            "default_switch_type": "GENERAL_DUTY",
            "default_enclosure": "NEMA1",
            "default_fusible": True,
            "default_ground_required": True,
            "default_solid_neutral": True,
        },
    }


def build_rules_result_from_components(components: list[dict]) -> dict:
    rules_result = {}

    for component in components:
        name = component["name"]
        attrs = component["attrs"]

        missing = []
        if attrs.get("amperage") in (None, "", "NONE"):
            missing.append("amperage")
        if attrs.get("voltage") in (None, "", "NONE"):
            missing.append("voltage")

        spaces = attrs.get("spaces")
        if spaces in (None, "", "NONE"):
            missing.append("spaces")

        if missing:
            panel_note = str(component.get("panelNote") or "").strip()

            if panel_note:
                skipped_msg = panel_note
            else:
                skipped_msg = f"Missing required attributes: {', '.join(missing)}"

            rules_result[name] = {
                "Skipped": skipped_msg
            }
        else:
            rules_result[name] = {
                "ReadyForRules": True
            }

    return rules_result


PERF.wrap(
    sys.modules[__name__],
    "build_rules_result_from_components",
    "RULES_PLACEHOLDER",
    live=True
)


def main():
    run_start_ts_ms = now_ts_ms()
    run_start_perf = time.perf_counter()

    job_id = build_job_id(INPUT_PDF)
    job_dir = SUMMARY_ROOT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    PERF.report_path = job_dir / "timing_report.json"

    summary_json_path = job_dir / "summary.json"
    raw_dump_path = job_dir / "full_pipeline_breaker_dump.json"

    # Treat source PDF as the saved PDF in dev env
    saved_pdf = str(INPUT_PDF)

    print(f"\n[JOB] job_id={job_id}")
    print(f"[JOB] job_dir={job_dir}")

    # ---- 1) PageFilter ----
    print("\n[PageFilter] starting…")
    FILTER = PageFilter(
        output_dir=str(FILTER_OUT_DIR),
        dpi=400,
        longest_cap_px=9000,
        proc_scale=0.5,
        use_ocr=True,
        ocr_gpu=True,
        verbose=True,
        debug=False,
        rect_w_fr_range=(0.10, 0.55),
        rect_h_fr_range=(0.10, 0.60),
        min_rectangularity=0.70,
        min_rect_count=2,
    )
    kept_pages, dropped_pages, filtered_pdf, log_json = FILTER.readPdf(str(INPUT_PDF))
    print(f"[PageFilter] kept={len(kept_pages)} dropped={len(dropped_pages)} filtered_pdf={filtered_pdf}")

    pdf_for_finder = Path(filtered_pdf) if (filtered_pdf and len(kept_pages) > 0) else INPUT_PDF
    print(f"[PanelFinder] using PDF: {pdf_for_finder}")

    # ---- 2) PanelFinder (ML TableDetectorML default; set PANEL_FINDER_BACKEND=heuristic for V27) ----
    finder_backend = os.environ.get("PANEL_FINDER_BACKEND", "ml").strip().lower()
    print(f"\n[PanelFinder] starting (backend={finder_backend})…")
    if finder_backend == "heuristic":
        FINDER = PanelBoardSearch(
            output_dir=str(FINDER_OUT_DIR),
            dpi=400,
            render_dpi=1400,
            aa_level=8,
            render_colorspace="gray",
            min_void_area_fr=0.004,
            min_void_w_px=90,
            min_void_h_px=90,
            max_void_area_fr=0.30,
            void_w_fr_range=(0.20, 0.60),
            void_h_fr_range=(0.15, 0.55),
            min_whitespace_area_fr=0.01,
            margin_shave_px=6,
            pad=6,
            verbose=True,
        )
    else:
        FINDER = TableDetectorML(
            output_dir=str(FINDER_OUT_DIR),
            model_path=os.environ.get("PANEL_FINDER_MODEL_PATH", "").strip() or None,
            dpi=400,
            render_dpi=1400,
            render_colorspace="gray",
            conf_threshold=float(os.environ.get("PANEL_FINDER_CONF_THRESHOLD", "0.5")),
            min_area_fraction=0.004,
            max_area_fraction=0.30,
            pad=6,
            crop_pad_frac_x=0.045,
            crop_pad_frac_y=0.02,
            enforce_one_box=False,
            require_local_model=True,
            use_model_cache=True,
            verbose=True,
        )
    crops = FINDER.readPdf(str(pdf_for_finder))
    print(f"[PanelFinder] wrote {len(crops)} crop(s) to {FINDER_OUT_DIR}")

    # ---- 3) BreakerTableParser API ----
    print("\n[ParserAPI] starting…")

    # Experimental numeric OCR batching (DevEnv only).
    os.environ["ARGUS_BATCH_NUMERIC_OCR"] = "0" # 0 normal (no batching), 1 batch numeric cells
    os.environ["ARGUS_PROFILE_HEADER_FOOTER"] = "1"
    os.environ.setdefault("ARGUS_REUSE_CAPPED_HEADER_OCR", "1")

    print(
        "[ParserAPI] Numeric cell batching:",
        os.environ["ARGUS_BATCH_NUMERIC_OCR"]
    )

    pipe = BreakerTablePipeline(debug=True)
    print("[ParserAPI] API_VERSION:", API_VERSION)

    all_results = []
    components = []
    unnamed_counts: dict[str, int] = {}

    total_hdr_breakers = 0
    total_tbl_breakers = 0

    for panel_index, img_path in enumerate(crops, start=1):
        PERF.panel = f"PANEL_{panel_index}: {Path(img_path).name}"
        print(f"\n\n=========================")
        print(f"Analyzing crop: {img_path}")
        print(f"=========================")

        result = pipe.run(img_path)
        stages = result.get("results") or {}
        ana_res = stages.get("analyzer") or {}
        hdr_res = stages.get("header") or {}
        tbl_res = stages.get("parser") or {}

        print("\n=== ANALYZER ===")
        print("header_y        :", ana_res.get("header_y"))
        print("footer_y        :", ana_res.get("footer_y"))

        print("\n=== HEADER PARSER ===")
        print("name    :", hdr_res.get("name"))
        print("attrs   :", hdr_res.get("attrs"))
        print("panelNote :", hdr_res.get("panelNote"))
        print("specialHeaderType :", hdr_res.get("specialHeaderType"))
        print("panelStatus :", result.get("panelStatus"))
        print(
            "suspectedExisting :",
            hdr_res.get(
                "suspectedExisting",
                False,
            ),
        )

        print(
            "existingDetection :",
            hdr_res.get(
                "existingDetection",
            ),
        )

        print(
            "existingReason :",
            hdr_res.get(
                "existingReason",
            ),
        )
        hdr_breakers = ((hdr_res.get("attrs") or {}).get("detected_breakers") or [])

        print("\n=== TABLE PARSER (summary) ===")
        if tbl_res:
            spaces = tbl_res.get("spaces")
            detected_breakers = tbl_res.get("detected_breakers") or []
            breaker_counts = tbl_res.get("breakerCounts") or {}
            gfi_counts = tbl_res.get("gfiBreakerCounts") or {}

            print("spaces               :", spaces)
            print("detected breakers    :", len(detected_breakers))
            print("Breakers (tally):")

            if not breaker_counts:
                print("  (none detected)")
            else:
                def _sort_key(item):
                    key, _count = item
                    m = re.match(r"(\d+)P_(\d+)A", key)
                    if not m:
                        return (9999, 9999, key)
                    p = int(m.group(1))
                    a = int(m.group(2))
                    return (p, a, key)

                for key, count in sorted(breaker_counts.items(), key=_sort_key):
                    m = re.match(r"(\d+)P_(\d+)A", key)
                    if m:
                        poles = int(m.group(1))
                        amps = int(m.group(2))
                        print(f"  {poles} P, {amps} A, count - {count}")
                    else:
                        print(f"  {key}, count - {count}")

            if gfi_counts:
                print("GFI Breakers (tally):")
                for key, count in sorted(gfi_counts.items(), key=_sort_key):
                    m = re.match(r"(\d+)P_(\d+)A", key)
                    if m:
                        poles = int(m.group(1))
                        amps = int(m.group(2))
                        print(f"  {poles} P, {amps} A, GFI count - {count}")
                    else:
                        print(f"  {key}, GFI count - {count}")
        else:
            print("parser  : None")
            detected_breakers = []

        total_hdr_breakers += len(hdr_breakers)
        total_tbl_breakers += len(detected_breakers)

        component = build_component_summary(img_path, result, unnamed_counts)
        components.append(component)

        all_results.append({
            "image": str(img_path),
            "results": ensure_json_safe(result),
            "header_breakers": ensure_json_safe(hdr_breakers),
            "table_breakers": ensure_json_safe(detected_breakers),
        })

    PERF.panel = None
    parse_done_ts_ms = now_ts_ms()
    cycle_time_ms = int((time.perf_counter() - run_start_perf) * 1000)

    rules_result = build_rules_result_from_components(components)

    summary = {
        "ok": True,
        "job_id": job_id,
        "job_dir": str(job_dir),
        "saved_pdf": saved_pdf,
        "output_dir": str(job_dir),
        "images": [str(c) for c in crops],
        "image_count": len(crops),
        "components": components,
        "rules_result": rules_result,
        "ui_overrides": build_default_ui_overrides(),
        "cycle_time_ms": cycle_time_ms,
        "cycle_time_str": ms_to_readable(cycle_time_ms),
        "noticed_ts_ms": run_start_ts_ms,
        "parse_done_ts_ms": parse_done_ts_ms,
        "debug": {
            "kept_pages": ensure_json_safe(kept_pages),
            "dropped_pages": ensure_json_safe(dropped_pages),
            "filtered_pdf": str(filtered_pdf) if filtered_pdf else "",
            "pagefilter_log_json": str(log_json) if log_json else "",
            "api_version": API_VERSION,
            "header_breakers_total": total_hdr_breakers,
            "table_breakers_total": total_tbl_breakers,
        },
    }

    try:
        with open(raw_dump_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n[WROTE RAW DUMP] {raw_dump_path}")
    except Exception as e:
        print(f"[WARN] Could not write raw dump: {e}")

    try:
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        print(f"[WROTE SUMMARY] {summary_json_path}")
    except Exception as e:
        print(f"[ERROR] Could not write summary: {e}")
        raise

    print(f"\n[Pipeline] Done. crops={len(crops)} | header_breakers={total_hdr_breakers} | table_breakers={total_tbl_breakers}")
    print(f"[Pipeline] cycle_time={summary['cycle_time_str']}")

if __name__ == "__main__":
    try:
        main()
    finally:
        PERF.report()
