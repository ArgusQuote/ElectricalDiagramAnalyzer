#!/usr/bin/env python3
# MLTableDetection/harvest_table_pages.py
"""
Render electrical PDF pages and pre-fill Heuristic (PanelSearchToolV27) +
ML (TATR v8) table bounding-box suggestions for human review in
``MLTableDetection/label_tables_server.py``.

Usage:
    # Harvest all default electrical PDF folders (deduped by MD5)
    python MLTableDetection/harvest_table_pages.py

    # Add a new PDF or folder later (skips already-harvested pages)
    python MLTableDetection/harvest_table_pages.py --pdf /path/to/new_drawings.pdf
    python MLTableDetection/harvest_table_pages.py --pdf-dir /path/to/more_pdfs

    # Skip ML or heuristic if you just want fast blank-page rendering
    python MLTableDetection/harvest_table_pages.py --no-ml --no-heuristic
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

# Trusted local engineering sheets can exceed PIL's default pixel guard.
Image.MAX_IMAGE_PIXELS = None

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pypdfium2 as pdfium  # noqa: E402

from MLTableDetection.table_data import (  # noqa: E402
    IMAGES_DIRNAME,
    append_jsonl,
    data_root,
    images_dir,
    load_manifest,
    manifest_path,
    normalize_box,
)

DETECTION_DPI = 400
PT_PER_INCH = 72.0
DEFAULT_MAX_LONG_PX = 2600
DEFAULT_ML_CONF = 0.50
DEFAULT_ML_NMS_IOU = 0.30

DEFAULT_PDF_DIRS = (
    Path.home() / "Documents" / "pdfToScan",
    Path.home() / "Documents" / "Diagrams",
    Path.home() / "Documents" / "NewTest",
    Path.home() / "Documents" / "new panels",
)

PREFERRED_ML_MODEL_PATHS = (
    Path.home() / "Documents" / "TableAnnotations" / "models_v8" / "best",
    Path.home() / "Documents" / "TableAnnotations" / "models_v7" / "best",
)


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return cleaned or "doc"


def _render_scale(long_side_pt: float, max_long_px: int) -> float:
    dpi_cap = DETECTION_DPI / PT_PER_INCH
    size_cap = max_long_px / max(long_side_pt, 1.0)
    return min(dpi_cap, size_cap)


def discover_unique_pdfs(
    pdf_dirs: List[Path],
    single_pdfs: List[Path],
) -> Tuple[List[Tuple[Path, str]], List[dict]]:
    """
    Collect PDFs from the given files/directories and deduplicate exact byte copies.
    Skips ``*_electrical_filtered.pdf`` intermediates.
    """
    candidates: List[Path] = []
    for p in single_pdfs:
        resolved = p.expanduser()
        if resolved.is_file():
            candidates.append(resolved)
        else:
            print(f"[harvest] WARNING: PDF not found: {resolved}")

    for d in pdf_dirs:
        resolved = d.expanduser()
        if not resolved.is_dir():
            continue
        for p in sorted(resolved.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file() or p.suffix.lower() != ".pdf":
                continue
            if p.name.lower().endswith("_electrical_filtered.pdf"):
                continue
            candidates.append(p)

    seen_md5: Dict[str, Path] = {}
    unique: List[Tuple[Path, str]] = []
    duplicates: List[dict] = []

    for pdf in candidates:
        digest = _file_md5(pdf)
        if digest in seen_md5:
            duplicates.append({
                "duplicate": str(pdf),
                "duplicate_of": str(seen_md5[digest]),
                "md5": digest,
            })
            continue
        seen_md5[digest] = pdf
        unique.append((pdf, digest))

    return unique, duplicates


def _resolve_ml_model_path(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return os.path.expanduser(explicit)
    for candidate in PREFERRED_ML_MODEL_PATHS:
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return str(candidate)
    return None


def _run_ml_on_pil(detector, pil_img: Image.Image) -> List[dict]:
    """
    Run TATR detection directly on the rendered PIL page image using the exact
    area filter and NMS logic from ``TableDetectorML.readPdf()``.
    """
    img_w, img_h = pil_img.size
    page_area = max(float(img_w * img_h), 1.0)
    raw_dets = detector._detect_tables_tatr(pil_img)

    kept_boxes: List[Tuple[float, float, float, float]] = []
    kept_confs: List[float] = []
    for det in raw_dets:
        norm = normalize_box(det["bbox"], img_w, img_h)
        if norm is None:
            continue
        x0, y0, x1, y1 = norm
        area_fr = ((x1 - x0) * (y1 - y0)) / page_area
        if area_fr < detector.min_area_fraction or area_fr > detector.max_area_fraction:
            continue
        kept_boxes.append((x0, y0, x1, y1))
        kept_confs.append(round(float(det["confidence"]), 4))

    if not kept_boxes:
        return []

    _, kept_indices = detector._apply_nms_with_indices(kept_boxes, iou_threshold=DEFAULT_ML_NMS_IOU)
    out = []
    for idx in sorted(kept_indices):
        b = kept_boxes[idx]
        out.append({
            "bbox": [round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)],
            "conf": kept_confs[idx],
        })
    return out


def _run_heuristic_on_pdf(pdf_path: Path, scratch_root: Path) -> Dict[int, List[Tuple[float, float, float, float]]]:
    """Run production PanelSearchToolV27 at 400 DPI and return boxes in PDF point coords."""
    from VisualDetectionToolLibrary.PanelSearchToolV27 import PanelBoardSearch

    out_dir = scratch_root / f"heur_{_safe_stem(pdf_path.stem)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        finder = PanelBoardSearch(
            output_dir=str(out_dir),
            dpi=DETECTION_DPI,
            render_dpi=72,  # crops themselves are discarded; keep export tiny and fast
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
            verbose=False,
        )
        finder.readPdf(str(pdf_path))
        return dict(finder.last_detection_boxes)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Harvest PDF pages + Heuristic/ML box suggestions for table labeling."
    )
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Output dataset dir (default: ~/Documents/TableAnnotations/human_v1)")
    parser.add_argument("--pdf-dir", type=Path, action="append", default=None,
                        help="Directory of PDFs to scan (repeatable; defaults to standard Documents PDF dirs)")
    parser.add_argument("--pdf", type=Path, action="append", default=[],
                        help="Individual PDF file(s) to harvest (repeatable)")
    parser.add_argument("--max-long", type=int, default=DEFAULT_MAX_LONG_PX,
                        help=f"Max rendered page long side in px (default: {DEFAULT_MAX_LONG_PX})")
    parser.add_argument("--ml-model", type=str, default=None,
                        help="Path to TATR checkpoint (default: models_v8/best if present, else models_v7/best)")
    parser.add_argument("--ml-conf", type=float, default=DEFAULT_ML_CONF,
                        help=f"ML confidence threshold (default: {DEFAULT_ML_CONF})")
    parser.add_argument("--no-heuristic", action="store_true",
                        help="Do not run PanelSearchToolV27 heuristic pre-fill")
    parser.add_argument("--no-ml", action="store_true",
                        help="Do not run TableDetectorML overlay pre-fill")
    parser.add_argument("--force", action="store_true",
                        help="Re-harvest pages even if already in manifest.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = data_root(args.data_root)
    img_dir = images_dir(root)
    img_dir.mkdir(parents=True, exist_ok=True)

    if args.pdf_dir is not None:
        pdf_dirs = args.pdf_dir
    elif args.pdf:
        pdf_dirs = []
    else:
        pdf_dirs = list(DEFAULT_PDF_DIRS)

    unique_pdfs, duplicates = discover_unique_pdfs(pdf_dirs, args.pdf)
    if not unique_pdfs:
        print("[harvest] No PDFs found.")
        return 1

    existing = {} if args.force else load_manifest(root)
    print(f"[harvest] data_root={root}")
    print(f"[harvest] unique PDFs={len(unique_pdfs)} (skipped {len(duplicates)} exact byte duplicates)")
    print(f"[harvest] already in manifest={len(existing)} page(s)")

    scratch_root = Path(tempfile.mkdtemp(prefix="table_harvest_"))
    ml_detector = None
    ml_model_label = None

    try:
        if not args.no_ml:
            from MLTableDetection.TableDetectorML import TableDetectorML

            model_path = _resolve_ml_model_path(args.ml_model)
            ml_model_label = Path(model_path).parent.name if model_path else "default"
            print(f"[harvest] loading ML detector: {model_path or '(default)'} (conf={args.ml_conf})")
            ml_detector = TableDetectorML(
                output_dir=str(scratch_root / "ml_scratch"),
                model_path=model_path,
                conf_threshold=args.ml_conf,
                verbose=False,
            )

        total_added = 0
        total_skipped = 0
        started_all = time.perf_counter()

        for pdf_idx, (pdf_path, pdf_md5) in enumerate(unique_pdfs, 1):
            doc = pdfium.PdfDocument(str(pdf_path))
            page_count = len(doc)

            pending_indices = [
                pidx for pidx in range(page_count)
                if f"{pdf_md5[:10]}_p{pidx + 1:03d}" not in existing
            ]
            if not pending_indices:
                doc.close()
                total_skipped += page_count
                print(f"[{pdf_idx:2d}/{len(unique_pdfs)}] {pdf_path.name} ({page_count}p) — already harvested, skipping")
                continue

            t0 = time.perf_counter()
            heur_boxes_by_page: Dict[int, List[Tuple[float, float, float, float]]] = {}
            if not args.no_heuristic:
                try:
                    heur_boxes_by_page = _run_heuristic_on_pdf(pdf_path, scratch_root)
                except Exception as exc:
                    print(f"  [WARN] heuristic failed on {pdf_path.name}: {exc}")

            new_records: List[dict] = []
            safe_name = _safe_stem(pdf_path.stem)

            for pidx in pending_indices:
                page = doc[pidx]
                w_pt = float(page.get_width())
                h_pt = float(page.get_height())
                scale = _render_scale(max(w_pt, h_pt), args.max_long)

                bitmap = page.render(scale=scale)
                pil = bitmap.to_pil()
                if pil.mode == "RGBA":
                    bg = Image.new("RGB", pil.size, (255, 255, 255))
                    bg.paste(pil, mask=pil.split()[3])
                    pil = bg
                elif pil.mode != "RGB":
                    pil = pil.convert("RGB")

                img_w, img_h = pil.size
                file_name = f"{safe_name}__{pdf_md5[:8]}__page{pidx + 1:03d}.png"
                pil.save(img_dir / file_name, "PNG", optimize=True)

                heur_px: List[List[float]] = []
                for (x0, y0, x1, y1) in heur_boxes_by_page.get(pidx, []):
                    norm = normalize_box([x0 * scale, y0 * scale, x1 * scale, y1 * scale], img_w, img_h)
                    if norm is not None:
                        heur_px.append(norm)

                ml_px: List[dict] = []
                if ml_detector is not None:
                    try:
                        ml_px = _run_ml_on_pil(ml_detector, pil)
                    except Exception as exc:
                        print(f"  [WARN] ML failed on {pdf_path.name} p{pidx + 1}: {exc}")

                page_id = f"{pdf_md5[:10]}_p{pidx + 1:03d}"
                new_records.append({
                    "id": page_id,
                    "image": f"{IMAGES_DIRNAME}/{file_name}",
                    "width": img_w,
                    "height": img_h,
                    "page_index": pidx,
                    "page_count": page_count,
                    "source_pdf": str(pdf_path),
                    "source_pdf_name": pdf_path.name,
                    "source_pdf_md5": pdf_md5,
                    "heuristic_boxes": heur_px,
                    "ml_boxes": ml_px,
                    "ml_model": ml_model_label,
                })

            doc.close()
            append_jsonl(manifest_path(root), new_records)
            total_added += len(new_records)
            h_total = sum(len(r["heuristic_boxes"]) for r in new_records)
            m_total = sum(len(r["ml_boxes"]) for r in new_records)
            elapsed = time.perf_counter() - t0
            print(
                f"[{pdf_idx:2d}/{len(unique_pdfs)}] {pdf_path.name:40s} "
                f"pages={len(new_records):2d}/{page_count:<2d} "
                f"heur={h_total:3d} ml={m_total:3d} ({elapsed:.1f}s)",
                flush=True,
            )

        wall = time.perf_counter() - started_all
        print(
            f"\n[harvest] DONE in {wall:.1f}s | added={total_added} | skipped={total_skipped} "
            f"| manifest={manifest_path(root)}"
        )
        print(f"[harvest] Launch annotator: python MLTableDetection/label_tables_server.py --data-root {root}")
        return 0
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
