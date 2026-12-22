# MLTableDetection/table_data.py
"""
Shared paths, schemas, JSONL persistence, and COCO export for human-verified
table/panel bounding box annotations on full PDF pages.

Everything lives outside the git repo under ``~/Documents/TableAnnotations/human_v1``
by default (override with ``TABLE_ANNOTATIONS_DIR`` or ``--data-root``):

    <root>/
      images/<pdf_stem>__<md5_8>__page<NNN>.png
      manifest.jsonl      # one record per rendered page + heuristic / ML suggestions
      labels.jsonl        # append-only human labels (latest entry per page id wins)
      annotations.json    # COCO export of confirmed pages (ready for train_table_transformer.py)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

DEFAULT_DATA_ROOT = Path.home() / "Documents" / "TableAnnotations" / "human_v1"
DATA_ROOT_ENV = "TABLE_ANNOTATIONS_DIR"

IMAGES_DIRNAME = "images"
MANIFEST_FILENAME = "manifest.jsonl"
LABELS_FILENAME = "labels.jsonl"
COCO_FILENAME = "annotations.json"

CATEGORY_ID_TABLE = 0
CATEGORY_NAME_TABLE = "table"

STATE_LABELED = "labeled"      # 1+ confirmed table boxes
STATE_NO_TABLES = "no_tables"  # explicitly confirmed 0 tables (true negative)
STATE_SKIP = "skip"            # excluded from training export
LABEL_STATES = (STATE_LABELED, STATE_NO_TABLES, STATE_SKIP)

MIN_BOX_SIZE_PX = 4.0
DISAGREEMENT_IOU_THRESHOLD = 0.5


def data_root(override: Optional[Path] = None) -> Path:
    """Resolve the table-annotation dataset directory."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(DATA_ROOT_ENV)
    return Path(env).expanduser() if env else DEFAULT_DATA_ROOT


def images_dir(root: Path) -> Path:
    return root / IMAGES_DIRNAME


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def labels_path(root: Path) -> Path:
    return root / LABELS_FILENAME


def coco_path(root: Path) -> Path:
    return root / COCO_FILENAME


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield parsed JSON objects from a JSONL file; missing file yields nothing."""
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[table_data] Skipping corrupt line {line_number} in {path}: {exc}")


def append_jsonl(path: Path, records: Iterable[dict]) -> int:
    """Append JSON lines to ``path`` and return the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_manifest(root: Path) -> Dict[str, dict]:
    """Return manifest records keyed by page id (latest record for an id wins)."""
    records: Dict[str, dict] = {}
    for record in iter_jsonl(manifest_path(root)):
        page_id = record.get("id")
        if page_id:
            records[page_id] = record
    return records


def load_labels(root: Path) -> Dict[str, dict]:
    """Return the latest human label record per page id."""
    labels: Dict[str, dict] = {}
    for record in iter_jsonl(labels_path(root)):
        page_id = record.get("id")
        if page_id:
            labels[page_id] = record
    return labels


def normalize_box(
    box: Sequence[float],
    width: int,
    height: int,
) -> Optional[List[float]]:
    """
    Validate and clamp an ``[x0, y0, x1, y1]`` box to image bounds.
    Returns None if the box collapses below ``MIN_BOX_SIZE_PX``.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"Box must have 4 coordinates [x0, y0, x1, y1], got {box!r}")
    x0, y0, x1, y1 = (float(v) for v in box)
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    x0 = max(0.0, min(x0, float(width)))
    x1 = max(0.0, min(x1, float(width)))
    y0 = max(0.0, min(y0, float(height)))
    y1 = max(0.0, min(y1, float(height)))
    if (x1 - x0) < MIN_BOX_SIZE_PX or (y1 - y0) < MIN_BOX_SIZE_PX:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def make_label_record(
    page_id: str,
    state: str,
    boxes: Sequence[Sequence[float]],
    *,
    width: int,
    height: int,
    note: str = "",
) -> dict:
    """Build a validated page label record ready to append to labels.jsonl."""
    if state not in LABEL_STATES:
        raise ValueError(f"Unknown label state {state!r}; expected one of {LABEL_STATES}")

    cleaned_boxes: List[List[float]] = []
    if state == STATE_LABELED:
        for raw_box in boxes:
            norm = normalize_box(raw_box, width, height)
            if norm is not None:
                cleaned_boxes.append(norm)
        if not cleaned_boxes:
            state = STATE_NO_TABLES
    else:
        cleaned_boxes = []

    return {
        "id": page_id,
        "state": state,
        "boxes": cleaned_boxes,
        "note": str(note or "").strip(),
        "ts": int(time.time()),
    }


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two ``[x0, y0, x1, y1]`` boxes."""
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def heuristic_ml_disagree(
    record: dict,
    iou_threshold: float = DISAGREEMENT_IOU_THRESHOLD,
) -> bool:
    """
    Return True when heuristic and ML suggestions differ in count or cannot be
    1-to-1 matched at ``iou_threshold``. Useful for prioritizing review pages.
    """
    heur = record.get("heuristic_boxes") or []
    ml = [m["bbox"] if isinstance(m, dict) else m for m in (record.get("ml_boxes") or [])]
    if len(heur) != len(ml):
        return True
    if not heur:
        return False
    used = set()
    for hb in heur:
        best_j, best_iou = -1, 0.0
        for j, mb in enumerate(ml):
            if j in used:
                continue
            ov = box_iou(hb, mb)
            if ov > best_iou:
                best_j, best_iou = j, ov
        if best_j < 0 or best_iou < iou_threshold:
            return True
        used.add(best_j)
    return False


def export_coco(root: Path, out_path: Optional[Path] = None) -> dict:
    """
    Export confirmed human labels (``labeled`` and ``no_tables``) to COCO JSON
    compatible with ``MLTableDetection/train_table_transformer.py``.

    Unlabeled and ``skip`` pages are intentionally omitted so they can never
    pollute training as false negatives.
    """
    manifest = load_manifest(root)
    labels = load_labels(root)
    target_path = Path(out_path) if out_path is not None else coco_path(root)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": CATEGORY_ID_TABLE, "name": CATEGORY_NAME_TABLE}],
    }

    next_img_id = 0
    next_ann_id = 0
    labeled_pages = 0
    no_table_pages = 0
    unique_pdfs = set()

    for page_id in sorted(manifest):
        label = labels.get(page_id)
        if label is None:
            continue
        state = label.get("state")
        if state not in (STATE_LABELED, STATE_NO_TABLES):
            continue

        rec = manifest[page_id]
        img_w = int(rec["width"])
        img_h = int(rec["height"])
        file_name = Path(rec["image"]).name

        coco["images"].append({
            "id": next_img_id,
            "file_name": file_name,
            "width": img_w,
            "height": img_h,
            "page_id": page_id,
            "source_pdf_md5": rec.get("source_pdf_md5", ""),
            "source_pdf_name": rec.get("source_pdf_name", ""),
            "page_index": rec.get("page_index", 0),
        })
        if rec.get("source_pdf_md5"):
            unique_pdfs.add(rec["source_pdf_md5"])

        boxes = label.get("boxes") or []
        if state == STATE_NO_TABLES or not boxes:
            no_table_pages += 1
        else:
            labeled_pages += 1
            for box in boxes:
                norm = normalize_box(box, img_w, img_h)
                if norm is None:
                    continue
                x0, y0, x1, y1 = norm
                bw, bh = x1 - x0, y1 - y0
                coco["annotations"].append({
                    "id": next_ann_id,
                    "image_id": next_img_id,
                    "category_id": CATEGORY_ID_TABLE,
                    "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                next_ann_id += 1

        next_img_id += 1

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as handle:
        json.dump(coco, handle, indent=2)

    return {
        "output_path": str(target_path),
        "exported_images": next_img_id,
        "labeled_pages": labeled_pages,
        "no_table_pages": no_table_pages,
        "total_boxes": next_ann_id,
        "unique_pdfs": len(unique_pdfs),
    }
