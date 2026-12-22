#!/usr/bin/env python3
"""
Synthesize new training images via cut-and-paste augmentation.

Takes the existing annotated panel-schedule images, white-masks the
original panel regions to create plausible "blank" engineering-drawing
backgrounds, and composites cropped panels (from any source image) onto
random non-overlapping locations with small affine and photometric
variations.

Authoritative basis:
  - Dwibedi et al., "Cut, Paste and Learn: Surprisingly Easy Synthesis
    for Instance Detection" (ICCV 2017), arXiv:1708.01642.

Why it suits this domain:
  - Panel schedules are visually self-contained rectangles on otherwise
    mostly-blank engineering drawings. The cut-and-paste assumption
    (object can be moved without context loss) holds well.

Output:
    <output-dir>/images/<base>_synth_<N>.png
    <output-dir>/annotations.json   (COCO format, single 'table' class)

Usage:
    python MLTableDetection/synthesize_panels.py \\
        --coco ~/Documents/TableAnnotations/annotations/annotations_coco.json \\
        --images-dir ~/Documents/TableAnnotations/images \\
        --output-dir ~/Documents/TableAnnotations/synthetic \\
        --count 250 \\
        --max-dim 2200
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Optional


def load_coco(coco_path: Path) -> dict:
    with open(coco_path) as f:
        return json.load(f)


def resolve_image_path(images_dir: Path, file_name: str) -> Optional[Path]:
    """Resolve a COCO file_name to a path on disk.

    Tries:
      1. ``images_dir / basename`` (strips any directory prefix from file_name)
      2. The literal file_name (resolved relative to images_dir)
    """
    candidate = images_dir / Path(file_name).name
    if candidate.exists():
        return candidate
    candidate = (images_dir / file_name).resolve()
    if candidate.exists():
        return candidate
    return None


def collect_panels(
    coco: dict, images_dir: Path
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build (panel_instances, panel_pages, blank_pages) from the COCO data.

    panel_instances: list of {source_path, bbox: [x, y, w, h]}
    panel_pages:     pages WITH annotations -- usable as masked backgrounds
    blank_pages:     pages WITHOUT annotations -- natural blank backgrounds
                     (no masking needed; better than masked variants because
                     they preserve realistic drawing context)
    """
    img_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_img: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    panel_instances: list[dict] = []
    panel_pages: list[dict] = []
    blank_pages: list[dict] = []

    for img_id, img in img_by_id.items():
        path = resolve_image_path(images_dir, img["file_name"])
        if path is None:
            print(f"[WARN] Skipping unresolvable image: {img['file_name']}")
            continue
        page_anns = anns_by_img.get(img_id, [])

        if not page_anns:
            blank_pages.append({
                "source_path": path,
                "panels": [],
                "width": img["width"],
                "height": img["height"],
            })
            continue

        page_panels = []
        for ann in page_anns:
            x, y, w, h = ann["bbox"]
            page_panels.append([x, y, w, h])
            panel_instances.append({"source_path": path,
                                     "bbox": [x, y, w, h]})

        panel_pages.append({
            "source_path": path,
            "panels": page_panels,
            "width": img["width"],
            "height": img["height"],
        })

    return panel_instances, panel_pages, blank_pages


def make_blank_background(page: dict, padding: int = 8):
    """Open the source image; white-mask any original panel regions.

    For pages with no annotations (natural blank pages) this is a no-op
    copy. For pages WITH annotations, the original panel bboxes are
    painted white so the cropped panels we paste later don't overlap
    visible duplicates of themselves.
    """
    from PIL import Image, ImageDraw

    img = Image.open(page["source_path"]).convert("RGB")
    if page["panels"]:
        draw = ImageDraw.Draw(img)
        for x, y, w, h in page["panels"]:
            draw.rectangle(
                [(x - padding, y - padding),
                 (x + w + padding, y + h + padding)],
                fill=(255, 255, 255),
            )
    return img


def crop_panel(panel: dict):
    """Return the cropped panel as a PIL Image."""
    from PIL import Image

    img = Image.open(panel["source_path"]).convert("RGB")
    x, y, w, h = panel["bbox"]
    crop = img.crop((int(x), int(y), int(x + w), int(y + h)))
    return crop


def transform_panel(panel_img, rotate_deg: float, scale: float,
                     brightness: float):
    """Apply small affine + photometric variations.

    Returns the transformed PIL image (RGB).
    """
    from PIL import Image, ImageEnhance

    if scale != 1.0:
        new_w = max(8, int(panel_img.width * scale))
        new_h = max(8, int(panel_img.height * scale))
        panel_img = panel_img.resize((new_w, new_h),
                                      Image.Resampling.LANCZOS)

    if rotate_deg != 0.0:
        panel_img = panel_img.rotate(
            rotate_deg, resample=Image.Resampling.BILINEAR,
            expand=True, fillcolor=(255, 255, 255),
        )

    if brightness != 1.0:
        enhancer = ImageEnhance.Brightness(panel_img)
        panel_img = enhancer.enhance(brightness)

    return panel_img


def boxes_overlap(a: tuple[int, int, int, int],
                  b: tuple[int, int, int, int]) -> bool:
    """True if two [x1, y1, x2, y2] boxes overlap by >= 1 px in both dims."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def rotate_page_and_boxes(
    img,
    boxes: list[tuple[float, float, float, float]],
    direction: str,
):
    """Losslessly rotate an image and its [x1, y1, x2, y2] boxes by 90 deg CW or CCW."""
    from PIL import Image

    w, h = img.size
    if direction == "cw":
        rot_img = img.transpose(Image.Transpose.ROTATE_270)
        rot_boxes = [(h - y2, x1, h - y1, x2) for (x1, y1, x2, y2) in boxes]
    elif direction == "ccw":
        rot_img = img.transpose(Image.Transpose.ROTATE_90)
        rot_boxes = [(y1, w - x2, y2, w - x1) for (x1, y1, x2, y2) in boxes]
    else:
        return img, boxes
    return rot_img, rot_boxes


def place_tight_grid(
    bg,
    crops: list,
    margin: int,
    rng: random.Random,
) -> list[tuple[int, int, int, int]]:
    """Place panels in a tightly adjacent row/column/2D grid with small gaps (12-48 px).

    Mirrors real multi-panel engineering sheets (e.g. side-by-side panels separated by
    a narrow gap) so the detector learns to keep adjacent tables as separate boxes.
    """
    bg_w, bg_h = bg.size
    n = len(crops)
    if n == 0:
        return []

    gap_x = rng.randint(12, 48)
    gap_y = rng.randint(12, 48)

    # Pick a grid shape (cols) appropriate for panel count
    if n <= 2:
        cols = rng.choice([1, 2])
    elif n <= 4:
        cols = rng.choice([2, min(n, 3)])
    else:
        cols = rng.choice([2, 3])
    rows = (n + cols - 1) // cols

    # Compute row heights and column widths for the grid cells
    grid_cells = [crops[r * cols:(r + 1) * cols] for r in range(rows)]
    col_widths = [0] * cols
    row_heights = [0] * rows
    for r, row_crops in enumerate(grid_cells):
        for c, cr in enumerate(row_crops):
            col_widths[c] = max(col_widths[c], cr.width)
            row_heights[r] = max(row_heights[r], cr.height)

    total_w = sum(col_widths) + gap_x * max(0, cols - 1)
    total_h = sum(row_heights) + gap_y * max(0, rows - 1)

    avail_w = bg_w - 2 * margin
    avail_h = bg_h - 2 * margin
    if avail_w <= 64 or avail_h <= 64:
        return []

    # Shrink grid uniformly if it exceeds available sheet space
    fit_scale = min(1.0, avail_w / max(1, total_w), avail_h / max(1, total_h))
    if fit_scale < 0.45:
        return []

    if fit_scale < 1.0:
        from PIL import Image
        scaled_cells = []
        for row_crops in grid_cells:
            scaled_cells.append([
                cr.resize(
                    (max(8, int(cr.width * fit_scale)), max(8, int(cr.height * fit_scale))),
                    Image.Resampling.LANCZOS,
                )
                for cr in row_crops
            ])
        grid_cells = scaled_cells
        gap_x = max(8, int(gap_x * fit_scale))
        gap_y = max(8, int(gap_y * fit_scale))
        col_widths = [0] * cols
        row_heights = [0] * rows
        for r, row_crops in enumerate(grid_cells):
            for c, cr in enumerate(row_crops):
                col_widths[c] = max(col_widths[c], cr.width)
                row_heights[r] = max(row_heights[r], cr.height)
        total_w = sum(col_widths) + gap_x * max(0, cols - 1)
        total_h = sum(row_heights) + gap_y * max(0, rows - 1)

    slack_x = max(0, bg_w - 2 * margin - total_w)
    slack_y = max(0, bg_h - 2 * margin - total_h)
    origin_x = margin + (rng.randint(0, slack_x) if slack_x > 0 else 0)
    origin_y = margin + (rng.randint(0, slack_y) if slack_y > 0 else 0)

    placed: list[tuple[int, int, int, int]] = []
    cur_y = origin_y
    for r, row_crops in enumerate(grid_cells):
        cur_x = origin_x
        for c, cr in enumerate(row_crops):
            x = cur_x
            y = cur_y
            if x + cr.width <= bg_w and y + cr.height <= bg_h:
                bg.paste(cr, (x, y))
                placed.append((x, y, x + cr.width, y + cr.height))
            cur_x += col_widths[c] + gap_x
        cur_y += row_heights[r] + gap_y

    return placed


def find_placement(
    bg_w: int, bg_h: int,
    panel_w: int, panel_h: int,
    forbidden: list[tuple[int, int, int, int]],
    margin: int, max_attempts: int, rng: random.Random,
) -> Optional[tuple[int, int]]:
    """Find a top-left (x, y) where the panel doesn't overlap any forbidden box.

    Forbidden = original-panel rectangles + already-placed synthetic panels.
    Returns None if no valid placement found within max_attempts.
    """
    if panel_w + 2 * margin >= bg_w or panel_h + 2 * margin >= bg_h:
        return None

    for _ in range(max_attempts):
        x = rng.randint(margin, bg_w - panel_w - margin)
        y = rng.randint(margin, bg_h - panel_h - margin)
        candidate = (x, y, x + panel_w, y + panel_h)
        if not any(boxes_overlap(candidate, f) for f in forbidden):
            return (x, y)
    return None


def downsample_if_needed(img, max_dim: int):
    """Downsample a PIL image so its longest side is <= max_dim.

    Returns (image, scale_factor). The scale_factor is what was applied
    to the image -- multiply pixel coords by it to convert original-space
    coords into the resized image's space.
    """
    from PIL import Image

    long_side = max(img.size)
    if long_side <= max_dim:
        return img, 1.0
    scale = max_dim / long_side
    new_size = (int(img.width * scale), int(img.height * scale))
    return img.resize(new_size, Image.Resampling.LANCZOS), scale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", required=True,
                        help="Existing COCO annotations file.")
    parser.add_argument("--images-dir", required=True,
                        help="Directory containing the source images "
                             "referenced by the COCO file.")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory; will contain images/ "
                             "and annotations.json.")
    parser.add_argument("--count", type=int, default=250,
                        help="Number of synthetic images to generate "
                             "(default 250).")
    parser.add_argument("--max-dim", type=int, default=2200,
                        help="Max long-side pixels for output images "
                             "(default 2200; reduces disk usage with "
                             "no training-quality impact).")
    parser.add_argument("--min-panels", type=int, default=1,
                        help="Min panels per synthetic image (default 1).")
    parser.add_argument("--max-panels", type=int, default=4,
                        help="Max panels per synthetic image (default 4).")
    parser.add_argument("--margin", type=int, default=40,
                        help="Min pixel margin from page edge (default 40).")
    parser.add_argument("--max-place-attempts", type=int, default=30,
                        help="Max placement attempts per panel (default 30).")
    parser.add_argument("--blank-bg-weight", type=float, default=0.7,
                        help="Probability of using a natural blank-page "
                             "background vs a masked panel-page background "
                             "(default 0.7 -- prefer natural).")
    parser.add_argument("--rotate-deg", type=float, default=2.0,
                        help="Max abs rotation in degrees; each panel is "
                             "rotated uniform(-r, r) (default 2.0).")
    parser.add_argument("--scale-min", type=float, default=0.9,
                        help="Min panel rescale factor (default 0.9).")
    parser.add_argument("--scale-max", type=float, default=1.1,
                        help="Max panel rescale factor (default 1.1).")
    parser.add_argument("--brightness", type=float, default=0.15,
                        help="Max brightness jitter; each panel is scaled by "
                             "uniform(1-b, 1+b) (default 0.15).")
    parser.add_argument("--grid-prob", type=float, default=0.0,
                        help="Probability of placing panels in a tightly "
                             "adjacent row/col grid instead of random scatter "
                             "(default 0.0).")
    parser.add_argument("--rot90-prob", type=float, default=0.0,
                        help="Probability of rotating a generated page (and "
                             "its boxes) 90 deg CW or CCW for sideways sheet "
                             "coverage (default 0.0).")
    parser.add_argument("--neg-count", type=int, default=0,
                        help="Number of additional true-negative (0-box) pages "
                             "to synthesize from natural blank pages and "
                             "white-masked panel pages (default 0).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    args = parser.parse_args()

    coco_path = Path(args.coco).expanduser()
    images_dir = Path(args.images_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    out_images = output_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    coco = load_coco(coco_path)
    panel_instances, panel_pages, blank_pages = collect_panels(
        coco, images_dir)

    print(f"[INFO] Loaded {len(coco['images'])} images, "
          f"{len(coco['annotations'])} annotations")
    print(f"[INFO] Panel pages (with annotations): {len(panel_pages)}")
    print(f"[INFO] Blank pages (natural backgrounds): {len(blank_pages)}")
    print(f"[INFO] Panel instances: {len(panel_instances)}")

    if not panel_instances:
        print("[ERROR] No panel instances found. Check --images-dir.")
        return 1
    if not panel_pages and not blank_pages:
        print("[ERROR] No usable backgrounds. Check --images-dir.")
        return 1

    out_coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "table"}],
    }
    next_img_id = 0
    next_ann_id = 0
    skipped = 0

    for synth_idx in range(args.count):
        if blank_pages and rng.random() < args.blank_bg_weight:
            page = rng.choice(blank_pages)
        else:
            page = rng.choice(panel_pages or blank_pages)
        try:
            bg = make_blank_background(page)
        except Exception as exc:
            print(f"[WARN] Failed to open page "
                  f"{page['source_path'].name}: {exc}")
            skipped += 1
            continue

        bg_w, bg_h = bg.size
        forbidden: list[tuple[int, int, int, int]] = []

        target_count = rng.randint(args.min_panels, args.max_panels)
        placed_panels: list[tuple[int, int, int, int]] = []

        use_grid = (target_count >= 2 and args.grid_prob > 0.0
                    and rng.random() < args.grid_prob)

        if use_grid:
            crops = []
            for _ in range(min(target_count, 6)):
                panel = rng.choice(panel_instances)
                try:
                    crop = crop_panel(panel)
                except Exception as exc:
                    print(f"[WARN] Failed to crop panel from "
                          f"{panel['source_path'].name}: {exc}")
                    continue
                crop = transform_panel(
                    crop,
                    rotate_deg=rng.uniform(-args.rotate_deg, args.rotate_deg),
                    scale=rng.uniform(args.scale_min, args.scale_max),
                    brightness=rng.uniform(1.0 - args.brightness,
                                           1.0 + args.brightness),
                )
                crops.append(crop)
            placed_panels = place_tight_grid(bg, crops, args.margin, rng)

        if not placed_panels:
            for _ in range(target_count):
                panel = rng.choice(panel_instances)
                try:
                    crop = crop_panel(panel)
                except Exception as exc:
                    print(f"[WARN] Failed to crop panel from "
                          f"{panel['source_path'].name}: {exc}")
                    continue

                crop = transform_panel(
                    crop,
                    rotate_deg=rng.uniform(-args.rotate_deg, args.rotate_deg),
                    scale=rng.uniform(args.scale_min, args.scale_max),
                    brightness=rng.uniform(1.0 - args.brightness,
                                           1.0 + args.brightness),
                )

                placement = find_placement(
                    bg_w, bg_h, crop.width, crop.height,
                    forbidden, args.margin,
                    args.max_place_attempts, rng,
                )
                if placement is None:
                    continue
                x, y = placement
                bg.paste(crop, (x, y))
                placed = (x, y, x + crop.width, y + crop.height)
                placed_panels.append(placed)
                forbidden.append(placed)

        if not placed_panels:
            skipped += 1
            continue

        rot_tag = ""
        if args.rot90_prob > 0.0 and rng.random() < args.rot90_prob:
            direction = rng.choice(["cw", "ccw"])
            bg, placed_panels = rotate_page_and_boxes(bg, placed_panels, direction)
            rot_tag = f"_rot{direction}"

        bg, scale = downsample_if_needed(bg, args.max_dim)
        out_w, out_h = bg.size
        out_name = (f"{page['source_path'].stem}_synth_"
                    f"{synth_idx:04d}{rot_tag}.png")
        out_path = out_images / out_name
        bg.save(out_path, "PNG", optimize=True)

        out_coco["images"].append({
            "id": next_img_id,
            "file_name": out_name,
            "width": out_w,
            "height": out_h,
        })
        for x1, y1, x2, y2 in placed_panels:
            sx1 = x1 * scale
            sy1 = y1 * scale
            sx2 = x2 * scale
            sy2 = y2 * scale
            sw = sx2 - sx1
            sh = sy2 - sy1
            out_coco["annotations"].append({
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": 0,
                "bbox": [sx1, sy1, sw, sh],
                "area": sw * sh,
                "iscrowd": 0,
                "synthetic": True,
            })
            next_ann_id += 1
        next_img_id += 1

        if (synth_idx + 1) % 25 == 0:
            print(f"  [PROG] {synth_idx + 1}/{args.count} synthesized "
                  f"({next_img_id} kept, {skipped} skipped)")

    # Optional true-negative (0-box) pages: mix of natural no-table sheets
    # and white-masked panel sheets (borders/notes/whitespace without tables).
    if args.neg_count > 0:
        from PIL import ImageEnhance
        neg_kept = 0
        for neg_idx in range(args.neg_count):
            if blank_pages and rng.random() < 0.60:
                page = rng.choice(blank_pages)
                neg_src = "blank"
            else:
                page = rng.choice(panel_pages or blank_pages)
                neg_src = "masked"
            try:
                bg = make_blank_background(page)
            except Exception as exc:
                print(f"[WARN] Failed to open neg page "
                      f"{page['source_path'].name}: {exc}")
                skipped += 1
                continue

            # Mild photometric + optional 90-deg rotation so negatives are varied
            b_fac = rng.uniform(1.0 - args.brightness, 1.0 + args.brightness)
            if b_fac != 1.0:
                bg = ImageEnhance.Brightness(bg).enhance(b_fac)
            rot_tag = ""
            if args.rot90_prob > 0.0 and rng.random() < args.rot90_prob:
                direction = rng.choice(["cw", "ccw"])
                bg, _ = rotate_page_and_boxes(bg, [], direction)
                rot_tag = f"_rot{direction}"

            bg, _ = downsample_if_needed(bg, args.max_dim)
            out_w, out_h = bg.size
            out_name = (f"{page['source_path'].stem}_synthneg_{neg_src}_"
                        f"{neg_idx:04d}{rot_tag}.png")
            out_path = out_images / out_name
            bg.save(out_path, "PNG", optimize=True)

            out_coco["images"].append({
                "id": next_img_id,
                "file_name": out_name,
                "width": out_w,
                "height": out_h,
            })
            next_img_id += 1
            neg_kept += 1
        print(f"  [PROG] Synthesized {neg_kept}/{args.neg_count} negative pages (0 boxes)")

    out_coco_path = output_dir / "annotations.json"
    with open(out_coco_path, "w") as f:
        json.dump(out_coco, f, indent=2)

    print()
    print(f"[DONE] Synthetic images: {next_img_id}  -> {out_images}")
    print(f"[DONE] Annotations:      {next_ann_id}")
    print(f"[DONE] Skipped:          {skipped}")
    print(f"[DONE] COCO:             {out_coco_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
