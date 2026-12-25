#!/usr/bin/env python3
# MLTableDetection/label_tables_server.py
"""
Local web app for annotating table/panel bounding boxes on full PDF pages.

    python MLTableDetection/label_tables_server.py
    # then open http://127.0.0.1:8766

Pages are harvested with ``MLTableDetection/harvest_table_pages.py``.
Each unlabeled page opens pre-filled with Heuristic (PanelSearchToolV27) boxes,
with ML v8 detections available as a toggleable overlay and one-click preset.

Labels are appended to ``labels.jsonl`` (never overwritten or lost). Click
"Export COCO" at any time to write ``annotations.json`` ready for
``MLTableDetection/train_table_transformer.py``.

Binds to 127.0.0.1 only: rendered pages come from customer drawings.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MLTableDetection.table_data import (  # noqa: E402
    IMAGES_DIRNAME,
    MANIFEST_FILENAME,
    STATE_LABELED,
    STATE_NO_TABLES,
    STATE_SKIP,
    append_jsonl,
    data_root,
    export_coco,
    heuristic_ml_disagree,
    labels_path,
    load_labels,
    load_manifest,
    make_label_record,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766

VIEW_REVIEW = "review"
VIEW_DISAGREE = "disagree"
VIEW_LABELED = "labeled"
VIEW_NO_TABLES = "no_tables"
VIEW_SKIP = "skip"
VIEW_ALL = "all"
VIEWS = (VIEW_REVIEW, VIEW_DISAGREE, VIEW_LABELED, VIEW_NO_TABLES, VIEW_SKIP, VIEW_ALL)


class TableLabelStore:
    """Thread-safe in-memory view of manifest + append-only human labels."""

    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self.manifest: Dict[str, dict] = {}
        self.labels: Dict[str, dict] = {}
        self._manifest_mtime: Optional[float] = None
        with self._lock:
            self.labels = load_labels(self.root)
        self.refresh_manifest()

    def refresh_manifest(self) -> None:
        path = self.root / MANIFEST_FILENAME
        mtime = path.stat().st_mtime if path.exists() else None
        if mtime == self._manifest_mtime:
            return
        with self._lock:
            self.manifest = load_manifest(self.root)
            self._manifest_mtime = mtime

    def _ordered_records(self) -> List[dict]:
        return sorted(
            self.manifest.values(),
            key=lambda r: (
                (r.get("source_pdf_name") or "").lower(),
                r.get("source_pdf_md5") or "",
                int(r.get("page_index") or 0),
            ),
        )

    def _page_summary(self, rec: dict) -> dict:
        pid = rec["id"]
        lbl = self.labels.get(pid)
        state = lbl.get("state") if lbl else None
        confirmed_boxes = len(lbl.get("boxes") or []) if lbl else None
        return {
            "id": pid,
            "source_pdf_name": rec.get("source_pdf_name") or "",
            "source_pdf_md5": rec.get("source_pdf_md5") or "",
            "page_index": int(rec.get("page_index") or 0),
            "page_count": int(rec.get("page_count") or 1),
            "width": int(rec["width"]),
            "height": int(rec["height"]),
            "heuristic_count": len(rec.get("heuristic_boxes") or []),
            "ml_count": len(rec.get("ml_boxes") or []),
            "disagree": heuristic_ml_disagree(rec),
            "state": state,
            "confirmed_boxes": confirmed_boxes,
        }

    def summary(self) -> dict:
        with self._lock:
            records = self._ordered_records()
            total = len(records)
            labeled = 0
            no_tables = 0
            skipped = 0
            disagree_unlabeled = 0
            total_confirmed_boxes = 0
            for rec in records:
                lbl = self.labels.get(rec["id"])
                if lbl is None:
                    if heuristic_ml_disagree(rec):
                        disagree_unlabeled += 1
                    continue
                st = lbl.get("state")
                if st == STATE_LABELED:
                    labeled += 1
                    total_confirmed_boxes += len(lbl.get("boxes") or [])
                elif st == STATE_NO_TABLES:
                    no_tables += 1
                elif st == STATE_SKIP:
                    skipped += 1
            reviewed = labeled + no_tables + skipped
            return {
                "total": total,
                "review": total - reviewed,
                "disagree_unlabeled": disagree_unlabeled,
                "labeled": labeled,
                "no_tables": no_tables,
                "skipped": skipped,
                "total_confirmed_boxes": total_confirmed_boxes,
                "data_root": str(self.root),
            }

    def list_pages(self, view: str = VIEW_REVIEW) -> List[dict]:
        with self._lock:
            out = []
            for rec in self._ordered_records():
                item = self._page_summary(rec)
                st = item["state"]
                if view == VIEW_REVIEW and st is not None:
                    continue
                if view == VIEW_DISAGREE and (st is not None or not item["disagree"]):
                    continue
                if view == VIEW_LABELED and st != STATE_LABELED:
                    continue
                if view == VIEW_NO_TABLES and st != STATE_NO_TABLES:
                    continue
                if view == VIEW_SKIP and st != STATE_SKIP:
                    continue
                out.append(item)
            return out

    def get_page(self, page_id: str) -> Optional[dict]:
        with self._lock:
            rec = self.manifest.get(page_id)
            if rec is None:
                return None
            return {
                "id": rec["id"],
                "image_url": "/" + rec["image"].replace(os.sep, "/"),
                "width": int(rec["width"]),
                "height": int(rec["height"]),
                "page_index": int(rec.get("page_index") or 0),
                "page_count": int(rec.get("page_count") or 1),
                "source_pdf_name": rec.get("source_pdf_name") or "",
                "source_pdf": rec.get("source_pdf") or "",
                "source_pdf_md5": rec.get("source_pdf_md5") or "",
                "heuristic_boxes": rec.get("heuristic_boxes") or [],
                "ml_boxes": rec.get("ml_boxes") or [],
                "ml_model": rec.get("ml_model") or "ML",
                "disagree": heuristic_ml_disagree(rec),
                "label": self.labels.get(page_id),
            }

    def save_page(self, page_id: str, state: str, boxes: list, note: str = "") -> dict:
        with self._lock:
            rec = self.manifest.get(page_id)
            if rec is None:
                raise KeyError(f"Unknown page id: {page_id}")
            record = make_label_record(
                page_id,
                state,
                boxes,
                width=int(rec["width"]),
                height=int(rec["height"]),
                note=note,
            )
            append_jsonl(labels_path(self.root), [record])
            self.labels[page_id] = record
            return record

    def export(self) -> dict:
        with self._lock:
            return export_coco(self.root)


class TableLabelHandler(BaseHTTPRequestHandler):
    store: TableLabelStore = None  # set in main()

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload, status=HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, cache_control: str = "max-age=3600") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)

        if url.path == "/":
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8", cache_control="no-store")
        elif url.path == "/api/summary":
            self.store.refresh_manifest()
            self._send_json(self.store.summary())
        elif url.path == "/api/pages":
            view = query.get("view", [VIEW_REVIEW])[0]
            if view not in VIEWS:
                self._send_json({"error": f"bad view {view!r}"}, HTTPStatus.BAD_REQUEST)
                return
            self.store.refresh_manifest()
            self._send_json({"pages": self.store.list_pages(view)})
        elif url.path == "/api/page":
            page_id = query.get("id", [""])[0]
            self.store.refresh_manifest()
            data = self.store.get_page(page_id)
            if data is None:
                self._send_json({"error": "page not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(data)
        elif url.path.startswith(f"/{IMAGES_DIRNAME}/"):
            self._serve_image(unquote(url.path.lstrip("/")))
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/export":
            self.store.refresh_manifest()
            stats = self.store.export()
            self._send_json(stats)
            return

        if url.path != "/api/label":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            page_id = str(payload["id"])
            state = str(payload["state"])
            boxes = payload.get("boxes") or []
            note = str(payload.get("note") or "")
            if not isinstance(boxes, list):
                raise ValueError("'boxes' must be a list")
            saved = self.store.save_page(page_id, state, boxes, note=note)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"ok": True, "label": saved})

    def _serve_image(self, rel_path: str) -> None:
        img_root = (self.store.root / IMAGES_DIRNAME).resolve()
        target = (self.store.root / rel_path).resolve()
        if img_root not in target.parents or target.suffix.lower() != ".png" or not target.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_bytes(target.read_bytes(), "image/png")


INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Table / Panel Bounding Box Annotator</title>
<style>
  *{box-sizing:border-box}
  html,body{height:100%;margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;overflow:hidden}
  body{display:flex;flex-direction:column}
  header{background:#111827;border-bottom:1px solid #1f2937;padding:8px 14px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  header strong{font-size:15px;color:#fff;margin-right:4px}
  button,select,input{font-family:inherit;font-size:13px;border-radius:5px;border:1px solid #374151;background:#1f2937;color:#f3f4f6;padding:5px 10px}
  button{cursor:pointer}
  button:hover{background:#374151}
  button.primary{background:#16a34a;border-color:#15803d;color:#fff;font-weight:600}
  button.primary:hover{background:#15803d}
  button.warn{background:#b45309;border-color:#92400e;color:#fff}
  button.warn:hover{background:#92400e}
  button.blue{background:#2563eb;border-color:#1d4ed8;color:#fff}
  button.blue:hover{background:#1d4ed8}
  button.danger{background:#991b1b;border-color:#7f1d1d;color:#fff}
  button.danger:hover{background:#7f1d1d}
  #stats{font-size:12px;color:#9ca3af;margin-left:auto}
  #workspace{flex:1;display:flex;min-height:0}
  #sidebar{width:290px;background:#111827;border-right:1px solid #1f2937;display:flex;flex-direction:column;min-height:0}
  #sidebar-controls{padding:8px;border-bottom:1px solid #1f2937;display:flex;flex-direction:column;gap:6px}
  #search{width:100%;background:#0f172a}
  #page-list{flex:1;overflow-y:auto;padding:4px}
  .pitem{padding:7px 8px;border-radius:5px;cursor:pointer;display:flex;align-items:center;gap:6px;font-size:12px;border:1px solid transparent;margin-bottom:2px}
  .pitem:hover{background:#1f2937}
  .pitem.active{background:#1e3a8a;border-color:#3b82f6}
  .pitem .pname{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .badge{font-size:11px;padding:1px 6px;border-radius:999px;font-weight:600;white-space:nowrap}
  .b-unlabeled{background:#374151;color:#d1d5db}
  .b-labeled{background:#14532d;color:#86efac}
  .b-none{background:#1e293b;color:#94a3b8}
  .b-skip{background:#451a03;color:#fcd34d}
  .b-diff{color:#fbbf24;font-weight:700}
  .subcounts{font-size:10px;color:#94a3b8}
  #main{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
  #toolbar{background:#1e293b;border-bottom:1px solid #334155;padding:6px 12px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px}
  #toolbar label{display:inline-flex;align-items:center;gap:4px;cursor:pointer;user-select:none}
  .swatch{display:inline-block;width:10px;height:10px;border-radius:2px}
  #canvas-wrap{flex:1;position:relative;overflow:hidden;background:#020617;cursor:crosshair}
  #canvas{display:block;width:100%;height:100%}
  #empty-state{position:absolute;inset:0;display:none;align-items:center;justify-content:center;font-size:16px;color:#94a3b8;pointer-events:none}
  #statusbar{background:#111827;border-top:1px solid #1f2937;padding:6px 12px;display:flex;align-items:center;gap:14px;font-size:12px;color:#cbd5e1;flex-wrap:wrap}
  #msg{margin-left:auto;color:#86efac;font-weight:500}
  #help-pill{color:#94a3b8}
</style></head><body>

<header>
  <strong>Table Annotator</strong>
  <button id="btn-prev" title="Previous page ([)">&larr; Prev</button>
  <button id="btn-next" title="Next page (])">Next &rarr;</button>
  <button id="btn-save" class="primary" title="Save boxes & advance (Ctrl+Enter)">Save &amp; Next (Ctrl+Enter)</button>
  <button id="btn-notables" class="warn" title="Confirm page has 0 tables (0)">No Tables (0)</button>
  <button id="btn-skip" title="Skip / exclude page from training (S)">Skip (S)</button>
  <button id="btn-export" class="blue" title="Write COCO annotations.json">Export COCO</button>
  <span id="stats">Loading...</span>
</header>

<div id="workspace">
  <aside id="sidebar">
    <div id="sidebar-controls">
      <select id="view-select">
        <option value="review">Needs review</option>
        <option value="disagree">Disagreements (Heur vs ML)</option>
        <option value="labeled">Labeled (with tables)</option>
        <option value="no_tables">Confirmed no tables</option>
        <option value="skip">Skipped</option>
        <option value="all">All pages</option>
      </select>
      <input id="search" type="search" placeholder="Filter by PDF name...">
    </div>
    <div id="page-list"></div>
  </aside>

  <section id="main">
    <div id="toolbar">
      <label><input type="checkbox" id="chk-heur" checked><span class="swatch" style="background:#f59e0b"></span>Heuristic overlay</label>
      <label><input type="checkbox" id="chk-ml" checked><span class="swatch" style="background:#a855f7"></span>ML v8 overlay</label>
      <span style="color:#475569">|</span>
      <button id="btn-use-heur" title="Replace boxes with Heuristic (H)">Use Heuristic (H)</button>
      <button id="btn-use-ml" title="Replace boxes with ML v8 (M)">Use ML v8 (M)</button>
      <button id="btn-merge-ml" title="Add non-overlapping ML v8 boxes (B)">+ Merge ML (B)</button>
      <button id="btn-clear" class="danger" title="Clear all editable boxes (C)">Clear (C)</button>
      <span style="color:#475569">|</span>
      <button id="btn-undo" title="Undo (Ctrl+Z)">Undo</button>
      <button id="btn-redo" title="Redo (Ctrl+Shift+Z)">Redo</button>
      <button id="btn-del" title="Delete selected box (Delete)">Delete Box</button>
      <button id="btn-fit" title="Fit to screen (F)">Fit (F)</button>
      <button id="btn-100" title="100% zoom (1)">100% (1)</button>
    </div>

    <div id="canvas-wrap">
      <canvas id="canvas"></canvas>
      <div id="empty-state">No pages in this filter. Switch the view dropdown on the left.</div>
    </div>

    <div id="statusbar">
      <span id="page-info">No page loaded</span>
      <span id="box-info">Boxes: 0</span>
      <span id="zoom-info">Zoom: 100%</span>
      <span id="help-pill">Drag empty = draw · Click box = move/resize · Wheel = zoom · Space/Right-drag = pan · Del = remove</span>
      <span id="msg"></span>
    </div>
  </section>
</div>

<script>
const $ = s => document.querySelector(s);
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");
const wrap = $("#canvas-wrap");

let view = localStorage.getItem("tbl_view") || "review";
$("#view-select").value = view;

let pages = [];          // filtered sidebar list
let currentId = null;
let pageData = null;     // full /api/page payload
let img = null;
let boxes = [];          // editable [[x0,y0,x1,y1], ...]
let selectedIdx = -1;
let undoStack = [];
let redoStack = [];
let dirty = false;

// Viewport transform: screenX = offsetX + imgX * scale
let scale = 1.0, offsetX = 0, offsetY = 0;

// Interaction state
let spaceDown = false;
let mode = null; // "pan" | "draw" | "move" | "resize"
let dragStartScreen = null;
let dragStartImg = null;
let dragStartOffset = null;
let dragBoxOrig = null;
let resizeHandle = null; // "nw","n","ne","e","se","s","sw","w"
let draftBox = null;
let mouseImg = null;

const HANDLE_RADIUS = 6;
const MIN_BOX_PX = 6;

function setMsg(text, isError=false) {
  const el = $("#msg");
  el.textContent = text;
  el.style.color = isError ? "#fca5a5" : "#86efac";
}

function cloneBoxes(list) { return list.map(b => [b[0], b[1], b[2], b[3]]); }

function pushUndo() {
  undoStack.push(cloneBoxes(boxes));
  if (undoStack.length > 80) undoStack.shift();
  redoStack = [];
  dirty = true;
}

function doUndo() {
  if (!undoStack.length) return;
  redoStack.push(cloneBoxes(boxes));
  boxes = undoStack.pop();
  if (selectedIdx >= boxes.length) selectedIdx = boxes.length - 1;
  dirty = true;
  updateBoxInfo();
  draw();
}

function doRedo() {
  if (!redoStack.length) return;
  undoStack.push(cloneBoxes(boxes));
  boxes = redoStack.pop();
  if (selectedIdx >= boxes.length) selectedIdx = boxes.length - 1;
  dirty = true;
  updateBoxInfo();
  draw();
}

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const r = wrap.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(r.width * dpr));
  canvas.height = Math.max(1, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener("resize", resizeCanvas);

function fitToScreen() {
  if (!img) return;
  const r = wrap.getBoundingClientRect();
  const pad = 20;
  const sx = (r.width - pad * 2) / img.naturalWidth;
  const sy = (r.height - pad * 2) / img.naturalHeight;
  scale = Math.max(0.05, Math.min(sx, sy, 2.0));
  offsetX = (r.width - img.naturalWidth * scale) / 2;
  offsetY = (r.height - img.naturalHeight * scale) / 2;
  updateZoomInfo();
  draw();
}

function setZoom100() {
  if (!img) return;
  const r = wrap.getBoundingClientRect();
  scale = 1.0;
  offsetX = (r.width - img.naturalWidth) / 2;
  offsetY = (r.height - img.naturalHeight) / 2;
  updateZoomInfo();
  draw();
}

function screenToImg(sx, sy) {
  return [(sx - offsetX) / scale, (sy - offsetY) / scale];
}
function imgToScreen(ix, iy) {
  return [offsetX + ix * scale, offsetY + iy * scale];
}

function clampImgPt(ix, iy) {
  if (!img) return [ix, iy];
  return [
    Math.max(0, Math.min(img.naturalWidth, ix)),
    Math.max(0, Math.min(img.naturalHeight, iy)),
  ];
}

function boxHandles(b) {
  const [x0, y0, x1, y1] = b;
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  return {
    nw: [x0, y0], n: [mx, y0], ne: [x1, y0],
    e:  [x1, my], se:[x1, y1], s:  [mx, y1],
    sw: [x0, y1], w: [x0, my],
  };
}

function hitHandle(sx, sy, b) {
  const handles = boxHandles(b);
  const tol = HANDLE_RADIUS + 4;
  for (const [name, [hx, hy]] of Object.entries(handles)) {
    const [hsx, hsy] = imgToScreen(hx, hy);
    if (Math.abs(sx - hsx) <= tol && Math.abs(sy - hsy) <= tol) return name;
  }
  return null;
}

function hitBox(ix, iy) {
  // Prefer smallest box containing point so nested boxes remain selectable.
  let best = -1, bestArea = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (ix >= x0 && ix <= x1 && iy >= y0 && iy <= y1) {
      const area = (x1 - x0) * (y1 - y0);
      if (area < bestArea) { bestArea = area; best = i; }
    }
  }
  return best;
}

function boxIoU(a, b) {
  const ix0 = Math.max(a[0], b[0]), iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]), iy1 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
  if (inter <= 0) return 0;
  const aa = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const ab = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / (aa + ab - inter);
}

function draw() {
  const r = wrap.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  if (!img || !pageData) return;

  ctx.save();
  ctx.imageSmoothingEnabled = scale < 2.0;
  ctx.drawImage(img, offsetX, offsetY, img.naturalWidth * scale, img.naturalHeight * scale);

  // Reference Heuristic overlay (amber dashed)
  if ($("#chk-heur").checked) {
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 4]);
    for (const b of (pageData.heuristic_boxes || [])) {
      const [sx0, sy0] = imgToScreen(b[0], b[1]);
      const [sx1, sy1] = imgToScreen(b[2], b[3]);
      ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    }
  }

  // Reference ML v8 overlay (violet dashed + confidence badge)
  if ($("#chk-ml").checked) {
    ctx.strokeStyle = "#a855f7";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.font = "11px system-ui, sans-serif";
    for (const m of (pageData.ml_boxes || [])) {
      const b = m.bbox;
      const [sx0, sy0] = imgToScreen(b[0], b[1]);
      const [sx1, sy1] = imgToScreen(b[2], b[3]);
      ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      const tag = `ML ${(m.conf ?? 0).toFixed(2)}`;
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = "rgba(88, 28, 135, 0.85)";
      ctx.fillRect(sx0, Math.max(0, sy0 - 16), tw, 16);
      ctx.fillStyle = "#f3e8ff";
      ctx.fillText(tag, sx0 + 4, Math.max(12, sy0 - 4));
    }
  }

  // Editable boxes (green solid; selected = cyan + 8 handles)
  ctx.setLineDash([]);
  ctx.font = "bold 12px system-ui, sans-serif";
  boxes.forEach((b, i) => {
    const isSel = i === selectedIdx;
    const [sx0, sy0] = imgToScreen(b[0], b[1]);
    const [sx1, sy1] = imgToScreen(b[2], b[3]);
    ctx.fillStyle = isSel ? "rgba(34, 211, 238, 0.14)" : "rgba(22, 163, 74, 0.10)";
    ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    ctx.strokeStyle = isSel ? "#22d3ee" : "#22c55e";
    ctx.lineWidth = isSel ? 3 : 2.5;
    ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);

    const lbl = `#${i + 1}`;
    const lw = ctx.measureText(lbl).width + 8;
    ctx.fillStyle = isSel ? "#0891b2" : "#15803d";
    ctx.fillRect(sx0, sy0, lw, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(lbl, sx0 + 4, sy0 + 13);

    if (isSel) {
      for (const [hx, hy] of Object.values(boxHandles(b))) {
        const [hsx, hsy] = imgToScreen(hx, hy);
        ctx.fillStyle = "#0891b2";
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.5;
        ctx.fillRect(hsx - HANDLE_RADIUS, hsy - HANDLE_RADIUS, HANDLE_RADIUS * 2, HANDLE_RADIUS * 2);
        ctx.strokeRect(hsx - HANDLE_RADIUS, hsy - HANDLE_RADIUS, HANDLE_RADIUS * 2, HANDLE_RADIUS * 2);
      }
    }
  });

  // Live draft box while drawing
  if (draftBox) {
    const [sx0, sy0] = imgToScreen(Math.min(draftBox[0], draftBox[2]), Math.min(draftBox[1], draftBox[3]));
    const [sx1, sy1] = imgToScreen(Math.max(draftBox[0], draftBox[2]), Math.max(draftBox[1], draftBox[3]));
    ctx.fillStyle = "rgba(34, 211, 238, 0.16)";
    ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 3]);
    ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
  }

  // Subtle drawing crosshair
  if (mouseImg && !spaceDown && mode !== "pan") {
    const [mx, my] = imgToScreen(mouseImg[0], mouseImg[1]);
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mx, 0); ctx.lineTo(mx, r.height);
    ctx.moveTo(0, my); ctx.lineTo(r.width, my);
    ctx.stroke();
  }

  ctx.restore();
}

function updateZoomInfo() { $("#zoom-info").textContent = `Zoom: ${Math.round(scale * 100)}%`; }
function updateBoxInfo() {
  const status = pageData?.label ? `saved: ${pageData.label.state}` : "unlabeled (pre-filled from Heuristic)";
  $("#box-info").textContent = `Boxes: ${boxes.length}${dirty ? " *" : ""} (${status})`;
}

// Mouse / Wheel events
canvas.addEventListener("contextmenu", e => e.preventDefault());

canvas.addEventListener("wheel", e => {
  if (!img) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  const newScale = Math.max(0.05, Math.min(8.0, scale * factor));
  offsetX = sx - (sx - offsetX) * (newScale / scale);
  offsetY = sy - (sy - offsetY) * (newScale / scale);
  scale = newScale;
  updateZoomInfo();
  draw();
}, { passive: false });

canvas.addEventListener("mousedown", e => {
  if (!img || !pageData) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const [ix, iy] = screenToImg(sx, sy);

  if (e.button === 1 || e.button === 2 || spaceDown) {
    mode = "pan";
    dragStartScreen = [sx, sy];
    dragStartOffset = [offsetX, offsetY];
    wrap.style.cursor = "grabbing";
    return;
  }
  if (e.button !== 0) return;

  // 1) Check handles on currently selected box
  if (selectedIdx >= 0 && selectedIdx < boxes.length) {
    const h = hitHandle(sx, sy, boxes[selectedIdx]);
    if (h) {
      pushUndo();
      mode = "resize";
      resizeHandle = h;
      dragStartImg = [ix, iy];
      dragBoxOrig = [...boxes[selectedIdx]];
      return;
    }
  }

  // 2) Check clicking inside an existing box
  const hit = hitBox(ix, iy);
  if (hit >= 0) {
    selectedIdx = hit;
    pushUndo();
    mode = "move";
    dragStartImg = [ix, iy];
    dragBoxOrig = [...boxes[hit]];
    draw();
    return;
  }

  // 3) Otherwise start drawing a new box
  selectedIdx = -1;
  const [cx, cy] = clampImgPt(ix, iy);
  mode = "draw";
  draftBox = [cx, cy, cx, cy];
  draw();
});

window.addEventListener("mousemove", e => {
  if (!img) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const [ix, iy] = screenToImg(sx, sy);
  mouseImg = [ix, iy];

  if (mode === "pan") {
    offsetX = dragStartOffset[0] + (sx - dragStartScreen[0]);
    offsetY = dragStartOffset[1] + (sy - dragStartScreen[1]);
    draw();
    return;
  }
  if (mode === "draw" && draftBox) {
    const [cx, cy] = clampImgPt(ix, iy);
    draftBox[2] = cx;
    draftBox[3] = cy;
    draw();
    return;
  }
  if (mode === "move" && selectedIdx >= 0) {
    const dx = ix - dragStartImg[0];
    const dy = iy - dragStartImg[1];
    const w = dragBoxOrig[2] - dragBoxOrig[0];
    const h = dragBoxOrig[3] - dragBoxOrig[1];
    let x0 = Math.max(0, Math.min(img.naturalWidth - w, dragBoxOrig[0] + dx));
    let y0 = Math.max(0, Math.min(img.naturalHeight - h, dragBoxOrig[1] + dy));
    boxes[selectedIdx] = [round2(x0), round2(y0), round2(x0 + w), round2(y0 + h)];
    draw();
    return;
  }
  if (mode === "resize" && selectedIdx >= 0) {
    let [x0, y0, x1, y1] = dragBoxOrig;
    const [cx, cy] = clampImgPt(ix, iy);
    if (resizeHandle.includes("w")) x0 = cx;
    if (resizeHandle.includes("e")) x1 = cx;
    if (resizeHandle.includes("n")) y0 = cy;
    if (resizeHandle.includes("s")) y1 = cy;
    if (x0 > x1) [x0, x1] = [x1, x0];
    if (y0 > y1) [y0, y1] = [y1, y0];
    if ((x1 - x0) >= MIN_BOX_PX && (y1 - y0) >= MIN_BOX_PX) {
      boxes[selectedIdx] = [round2(x0), round2(y0), round2(x1), round2(y1)];
    }
    draw();
    return;
  }
  draw();
});

window.addEventListener("mouseup", () => {
  if (mode === "draw" && draftBox) {
    const x0 = Math.min(draftBox[0], draftBox[2]);
    const y0 = Math.min(draftBox[1], draftBox[3]);
    const x1 = Math.max(draftBox[0], draftBox[2]);
    const y1 = Math.max(draftBox[1], draftBox[3]);
    draftBox = null;
    if ((x1 - x0) >= MIN_BOX_PX && (y1 - y0) >= MIN_BOX_PX) {
      pushUndo();
      boxes.push([round2(x0), round2(y0), round2(x1), round2(y1)]);
      selectedIdx = boxes.length - 1;
      updateBoxInfo();
    }
  }
  if (mode === "pan") wrap.style.cursor = spaceDown ? "grab" : "crosshair";
  mode = null;
  resizeHandle = null;
  dragBoxOrig = null;
  draw();
});

function round2(v) { return Math.round(v * 100) / 100; }

// API calls & page management
async function loadSummary() {
  const s = await (await fetch("/api/summary")).json();
  $("#stats").textContent =
    `${s.labeled + s.no_tables}/${s.total} confirmed (${s.labeled} w/ tables, ${s.no_tables} no-tables, ${s.total_confirmed_boxes} boxes) · ${s.review} to review · ${s.disagree_unlabeled} disagreements`;
}

async function loadList(keepCurrent=true) {
  const data = await (await fetch(`/api/pages?view=${encodeURIComponent(view)}`)).json();
  pages = data.pages || [];
  renderSidebar();

  if (!pages.length) {
    currentId = null;
    pageData = null;
    img = null;
    $("#empty-state").style.display = "flex";
    $("#page-info").textContent = "No pages in current filter";
    updateBoxInfo();
    draw();
    return;
  }
  $("#empty-state").style.display = "none";

  if (keepCurrent && currentId && pages.some(p => p.id === currentId)) {
    renderSidebar();
  } else {
    await selectPage(pages[0].id);
  }
}

function renderSidebar() {
  const q = ($("#search").value || "").trim().toLowerCase();
  const list = $("#page-list");
  list.innerHTML = "";
  for (const p of pages) {
    if (q && !p.source_pdf_name.toLowerCase().includes(q)) continue;
    const div = document.createElement("div");
    div.className = "pitem" + (p.id === currentId ? " active" : "");
    let badgeClass = "b-unlabeled", badgeText = "•";
    if (p.state === "labeled") { badgeClass = "b-labeled"; badgeText = `✓ ${p.confirmed_boxes}`; }
    else if (p.state === "no_tables") { badgeClass = "b-none"; badgeText = "∅ 0"; }
    else if (p.state === "skip") { badgeClass = "b-skip"; badgeText = "skip"; }
    const diff = p.disagree ? `<span class="b-diff" title="Heuristic vs ML disagree">⚡</span>` : "";
    div.innerHTML =
      `<span class="pname" title="${esc(p.source_pdf_name)} p${p.page_index+1}/${p.page_count}">${esc(p.source_pdf_name)} <span class="subcounts">p${p.page_index+1}/${p.page_count}</span></span>` +
      diff +
      `<span class="subcounts" title="Heuristic / ML box counts">H:${p.heuristic_count} M:${p.ml_count}</span>` +
      `<span class="badge ${badgeClass}">${badgeText}</span>`;
    div.onclick = () => selectPage(p.id);
    list.appendChild(div);
  }
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

async function selectPage(id) {
  currentId = id;
  renderSidebar();
  setMsg("Loading page...");
  const resp = await fetch(`/api/page?id=${encodeURIComponent(id)}`);
  if (!resp.ok) { setMsg("Failed to load page", true); return; }
  pageData = await resp.json();

  undoStack = [];
  redoStack = [];
  selectedIdx = -1;
  dirty = false;

  if (pageData.label) {
    boxes = cloneBoxes(pageData.label.boxes || []);
  } else {
    // Pre-fill unlabeled pages with Heuristic boxes for rapid confirmation/tweaking.
    boxes = cloneBoxes(pageData.heuristic_boxes || []);
  }

  $("#page-info").textContent =
    `${pageData.source_pdf_name} — page ${pageData.page_index + 1}/${pageData.page_count} (${pageData.width}x${pageData.height})`;
  updateBoxInfo();

  const nextImg = new Image();
  nextImg.onload = () => {
    img = nextImg;
    fitToScreen();
    setMsg(pageData.disagree ? "Heuristic and ML v8 disagree on this page" : "Ready");
  };
  nextImg.src = pageData.image_url;
}

function adjacentId(delta) {
  const idx = pages.findIndex(p => p.id === currentId);
  if (idx < 0 || !pages.length) return null;
  const nextIdx = (idx + delta + pages.length) % pages.length;
  return pages[nextIdx].id;
}

async function saveCurrent(stateOverride=null, advance=true) {
  if (!pageData) return;
  const state = stateOverride || (boxes.length ? "labeled" : "no_tables");
  const payloadBoxes = state === "labeled" ? boxes : [];

  const nextCandidate = advance ? adjacentId(1) : currentId;
  const prevId = currentId;

  const resp = await fetch("/api/label", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: pageData.id, state, boxes: payloadBoxes }),
  });
  const body = await resp.json();
  if (!resp.ok) { setMsg("SAVE FAILED: " + (body.error || resp.status), true); return; }

  pageData.label = body.label;
  dirty = false;
  setMsg(`Saved ${pageData.source_pdf_name} p${pageData.page_index+1} as ${body.label.state} (${body.label.boxes.length} box${body.label.boxes.length===1?"":"es"})`);

  await loadSummary();
  const listData = await (await fetch(`/api/pages?view=${encodeURIComponent(view)}`)).json();
  pages = listData.pages || [];
  renderSidebar();

  if (!pages.length) {
    currentId = null; pageData = null; img = null;
    $("#empty-state").style.display = "flex";
    updateBoxInfo(); draw();
    return;
  }

  if (advance) {
    if (nextCandidate && nextCandidate !== prevId && pages.some(p => p.id === nextCandidate)) {
      await selectPage(nextCandidate);
    } else {
      await selectPage(pages[0].id);
    }
  } else {
    updateBoxInfo();
  }
}

// Button & keyboard wiring
$("#view-select").onchange = async e => {
  view = e.target.value;
  localStorage.setItem("tbl_view", view);
  await loadList(false);
};
$("#search").oninput = renderSidebar;
$("#chk-heur").onchange = draw;
$("#chk-ml").onchange = draw;

$("#btn-prev").onclick = () => { const id = adjacentId(-1); if (id) selectPage(id); };
$("#btn-next").onclick = () => { const id = adjacentId(1); if (id) selectPage(id); };
$("#btn-save").onclick = () => saveCurrent(null, true);
$("#btn-notables").onclick = () => { pushUndo(); boxes = []; selectedIdx = -1; saveCurrent("no_tables", true); };
$("#btn-skip").onclick = () => saveCurrent("skip", true);
$("#btn-fit").onclick = fitToScreen;
$("#btn-100").onclick = setZoom100;
$("#btn-undo").onclick = doUndo;
$("#btn-redo").onclick = doRedo;

$("#btn-del").onclick = () => {
  if (selectedIdx < 0 || selectedIdx >= boxes.length) return;
  pushUndo();
  boxes.splice(selectedIdx, 1);
  selectedIdx = Math.min(selectedIdx, boxes.length - 1);
  updateBoxInfo(); draw();
};

$("#btn-use-heur").onclick = () => {
  if (!pageData) return;
  pushUndo();
  boxes = cloneBoxes(pageData.heuristic_boxes || []);
  selectedIdx = -1;
  updateBoxInfo(); draw();
  setMsg(`Loaded ${boxes.length} Heuristic box(es)`);
};

$("#btn-use-ml").onclick = () => {
  if (!pageData) return;
  pushUndo();
  boxes = (pageData.ml_boxes || []).map(m => [...m.bbox]);
  selectedIdx = -1;
  updateBoxInfo(); draw();
  setMsg(`Loaded ${boxes.length} ML v8 box(es)`);
};

$("#btn-merge-ml").onclick = () => {
  if (!pageData) return;
  const ml = (pageData.ml_boxes || []).map(m => m.bbox);
  const toAdd = ml.filter(mb => !boxes.some(eb => boxIoU(eb, mb) >= 0.3));
  if (!toAdd.length) { setMsg("No new non-overlapping ML boxes to add"); return; }
  pushUndo();
  for (const b of toAdd) boxes.push([...b]);
  updateBoxInfo(); draw();
  setMsg(`Added ${toAdd.length} ML box(es)`);
};

$("#btn-clear").onclick = () => {
  if (!boxes.length) return;
  pushUndo();
  boxes = [];
  selectedIdx = -1;
  updateBoxInfo(); draw();
};

$("#btn-export").onclick = async () => {
  setMsg("Exporting COCO annotations.json...");
  const resp = await fetch("/api/export", { method: "POST" });
  const s = await resp.json();
  if (!resp.ok) { setMsg("EXPORT FAILED: " + (s.error || resp.status), true); return; }
  setMsg(`Exported ${s.exported_images} pages (${s.labeled_pages} w/ tables, ${s.no_table_pages} negatives, ${s.total_boxes} boxes, ${s.unique_pdfs} PDFs) -> annotations.json`);
};

window.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;

  if (e.code === "Space") {
    spaceDown = true;
    wrap.style.cursor = "grab";
    e.preventDefault();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); saveCurrent(null, true); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    if (e.shiftKey) doRedo(); else doUndo();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); doRedo(); return; }
  if (e.key === "Delete" || e.key === "Backspace") {
    if (selectedIdx >= 0) { e.preventDefault(); $("#btn-del").click(); }
    return;
  }
  if (e.key === "0") { e.preventDefault(); $("#btn-notables").click(); return; }
  if (e.key.toLowerCase() === "s" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); $("#btn-skip").click(); return; }
  if (e.key.toLowerCase() === "h") { e.preventDefault(); $("#btn-use-heur").click(); return; }
  if (e.key.toLowerCase() === "m") { e.preventDefault(); $("#btn-use-ml").click(); return; }
  if (e.key.toLowerCase() === "b") { e.preventDefault(); $("#btn-merge-ml").click(); return; }
  if (e.key.toLowerCase() === "c" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); $("#btn-clear").click(); return; }
  if (e.key.toLowerCase() === "f") { e.preventDefault(); fitToScreen(); return; }
  if (e.key === "1") { e.preventDefault(); setZoom100(); return; }
  if (e.key === "[") { e.preventDefault(); $("#btn-prev").click(); return; }
  if (e.key === "]") { e.preventDefault(); $("#btn-next").click(); return; }
});

window.addEventListener("keyup", e => {
  if (e.code === "Space") {
    spaceDown = false;
    wrap.style.cursor = "crosshair";
  }
});

// Boot
resizeCanvas();
(async () => {
  await loadSummary();
  await loadList(false);
})();
</script>
</body></html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local web server for table/panel bounding-box labeling.")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Dataset root (default: ~/Documents/TableAnnotations/human_v1)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--export-coco", action="store_true",
                        help="Export COCO annotations.json and exit without starting the server")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = data_root(args.data_root)
    if args.export_coco:
        stats = export_coco(root)
        print(f"[export] {json.dumps(stats, indent=2)}")
        return 0

    store = TableLabelStore(root)
    TableLabelHandler.store = store
    server = ThreadingHTTPServer((args.host, args.port), TableLabelHandler)
    print(f"[label_tables] data_root={root} ({len(store.manifest)} pages harvested)")
    print(f"[label_tables] open http://{args.host}:{args.port}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[label_tables] stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
