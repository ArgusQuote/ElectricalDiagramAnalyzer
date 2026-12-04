#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared runtime helpers for DevEnv test and comparison harnesses.

Keeps dev/eval scripts aligned with production (AnvilUplinkCode/uplink_server.py):
- Thread-pool capping and runtime determinism via WorkerSetup
- Production PageFilterV3 and PanelSearchToolV27 configuration
- Production component mapping (_merge_component_from_btp), RulesEngine input
  sanitization (_rules_safe_components), and real RulesEngine8 execution
- Isolated per-API crop staging so A/B runs never overwrite each other's
  review overlays or debug images
- MD5-based PDF deduplication so identical files are not double-counted
"""

from __future__ import annotations

import copy
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_UPLINK_MODULE = None


def init_determinism() -> None:
    """Apply production thread caps and torch/OpenCV determinism settings."""
    from WorkerSetup import cap_thread_pools, set_runtime_determinism

    cap_thread_pools()
    set_runtime_determinism()


def load_uplink_runtime():
    """
    Import AnvilUplinkCode.uplink_server in worker-subprocess mode.

    Setting _EDA_WORKER_SUBPROCESS=1 skips Anvil connection, OCR warmup, and
    worker-pool startup while exposing production's exact component mapping,
    sanitization, default overrides, and active RulesEngine module.
    """
    global _UPLINK_MODULE
    if _UPLINK_MODULE is not None:
        return _UPLINK_MODULE

    prev_flag = os.environ.get("_EDA_WORKER_SUBPROCESS")
    os.environ["_EDA_WORKER_SUBPROCESS"] = "1"
    try:
        import importlib

        _UPLINK_MODULE = importlib.import_module("AnvilUplinkCode.uplink_server")
    finally:
        if prev_flag is None:
            os.environ.pop("_EDA_WORKER_SUBPROCESS", None)
        else:
            os.environ["_EDA_WORKER_SUBPROCESS"] = prev_flag

    return _UPLINK_MODULE


def create_production_page_filter(
    output_dir: str | Path,
    *,
    ocr_gpu: bool = False,
    debug: bool = False,
    verbose: bool = True,
):
    """Instantiate production PageFilterV3 with uplink_server.py parameters."""
    from PageFilter.PageFilterV3 import PageFilter

    return PageFilter(
        output_dir=str(output_dir),
        dpi=400,
        longest_cap_px=9000,
        proc_scale=0.5,
        use_ocr=True,
        ocr_gpu=ocr_gpu,
        verbose=verbose,
        debug=debug,
        rect_w_fr_range=(0.20, 0.60),
        rect_h_fr_range=(0.20, 0.60),
        min_rectangularity=0.70,
        min_rect_count=2,
        min_whitespace_area_fr=0.004,
        use_ghostscript_letter=True,
        letter_orientation="landscape",
        gs_use_cropbox=True,
        gs_compat="1.7",
    )


def create_production_panel_finder(
    output_dir: str | Path,
    *,
    dpi: int = 400,
    verbose: Optional[bool] = None,
):
    """Instantiate production PanelSearchToolV27 with uplink_server defaults."""
    uplink = load_uplink_runtime()
    defaults = dict(uplink.PANEL_FINDER_DEFAULTS)
    if verbose is not None:
        defaults["verbose"] = verbose

    return uplink.PanelBoardSearch(
        output_dir=str(output_dir),
        dpi=dpi,
        render_dpi=defaults["render_dpi"],
        aa_level=defaults["aa_level"],
        render_colorspace=defaults["render_colorspace"],
        min_void_area_fr=defaults["min_void_area_fr"],
        min_void_w_px=defaults["min_void_w_px"],
        min_void_h_px=defaults["min_void_h_px"],
        max_void_area_fr=defaults["max_void_area_fr"],
        void_w_fr_range=defaults["void_w_fr_range"],
        void_h_fr_range=defaults["void_h_fr_range"],
        min_whitespace_area_fr=defaults["min_whitespace_area_fr"],
        margin_shave_px=defaults["margin_shave_px"],
        pad=defaults["pad"],
        verbose=defaults["verbose"],
    )


def merge_component_from_btp(result_dict: dict, src_img: str) -> dict:
    """Delegate directly to production's uplink_server._merge_component_from_btp."""
    uplink = load_uplink_runtime()
    return uplink._merge_component_from_btp(result_dict, src_img)


def get_production_default_overrides() -> dict:
    """Return a deep copy of production's _DEFAULT_OVERRIDES."""
    uplink = load_uplink_runtime()
    return copy.deepcopy(uplink._DEFAULT_OVERRIDES)


def run_production_rules(
    components: List[dict],
    ui_overrides: Optional[dict] = None,
) -> Tuple[dict, List[dict], dict, str]:
    """
    Run production's exact panel-default fill, _rules_safe_components() sanitizer,
    and active RulesEngine (RE2.process_job) on *components*.

    Returns (rules_result, safe_components, effective_overrides, rules_engine_name).
    Does not mutate the caller's raw *components* list.
    """
    uplink = load_uplink_runtime()
    ui_defaults = copy.deepcopy(ui_overrides or uplink._DEFAULT_OVERRIDES)
    working = copy.deepcopy(components)

    panel_defaults = ui_defaults.get("panelboards") or {}
    default_trim = str(panel_defaults.get("default_trim_style") or "").strip().upper()
    default_enclosure = str(panel_defaults.get("enclosure") or "").strip()

    for comp in working:
        if not isinstance(comp, dict):
            continue
        if str(comp.get("type") or "").strip().lower() != "panelboard":
            continue

        attrs = comp.get("attrs") or {}
        trim_style = str(attrs.get("trimStyle") or "").strip().upper()
        enclosure = str(attrs.get("enclosure") or "").strip().upper()

        if trim_style in ("", "NONE", "X", "-"):
            attrs["trimStyle"] = default_trim
        if enclosure in ("", "NONE", "X", "-"):
            attrs["enclosure"] = default_enclosure

        comp["attrs"] = attrs

    safe_components = uplink._rules_safe_components(working)
    rules_payload = uplink._build_rules_payload(ui_defaults, safe_components)
    rules_engine_name = getattr(uplink.RE2, "__name__", "RulesEngine")

    try:
        rules_result = uplink.RE2.process_job(rules_payload) or {}
    except Exception as exc:
        rules_result = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[RULES ERROR] ({rules_engine_name}): {rules_result['error']}")

    return rules_result, safe_components, ui_defaults, rules_engine_name


def stage_crops_for_run(crops: Sequence[str | Path], stage_dir: Path) -> List[str]:
    """
    Stage crop PNGs into *stage_dir* using hardlinks (copy fallback).

    BreakerTablePipeline derives review_overlays/ and debug/ from the parent
    directory of each crop image, so staging crops per API keeps A/B artifacts
    separate instead of overwriting them.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged: List[str] = []

    for crop in crops:
        src = Path(crop)
        dst = stage_dir / src.name
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        staged.append(str(dst))

    return staged


def file_md5(path: Path) -> str:
    """Compute MD5 hex digest of *path* in 1 MiB chunks."""
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dedupe_pdfs_by_md5(
    pdfs: Iterable[Path],
) -> Tuple[List[Path], List[Dict[str, str]]]:
    """
    Keep the first PDF for each MD5 hash and return skipped duplicates.

    Prevents exact copies (e.g., D.pdf identical to B.pdf) from silently
    double-counting panel and breaker metrics in batch reports.
    """
    seen: Dict[str, Path] = {}
    unique: List[Path] = []
    skipped: List[Dict[str, str]] = []

    for pdf in pdfs:
        digest = file_md5(pdf)
        if digest in seen:
            skipped.append(
                {
                    "duplicate": str(pdf),
                    "duplicate_name": pdf.name,
                    "duplicate_of": str(seen[digest]),
                    "duplicate_of_name": seen[digest].name,
                    "md5": digest,
                }
            )
            continue
        seen[digest] = pdf
        unique.append(pdf)

    return unique, skipped
