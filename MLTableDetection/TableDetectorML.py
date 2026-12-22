#!/usr/bin/env python3
"""
ML-based table detector using Table Transformer (TATR) or Detectron2.

Table Transformer is MIT licensed and pretrained on 1M+ table images,
making it ideal for table detection with minimal or no fine-tuning.

Detectron2 (Apache 2.0) is available as a fallback for custom training.

Usage:
    from MLTableDetection.TableDetectorML import TableDetectorML

    # Default: uses the local fine-tuned v10_prod checkpoint if available,
    # else falls back through v10/v7 and HuggingFace pretrained TATR. See
    # `_resolve_default_tatr_model_path()` for the search order.
    detector = TableDetectorML(output_dir="/path/to/output")

    # Explicit override
    detector = TableDetectorML(
        output_dir="/path/to/output",
        model_path="/path/to/fine-tuned/model"
    )

    panel_images = detector.readPdf("/path/to/electrical.pdf")
"""

import gc
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Literal

import numpy as np
import cv2
import pypdfium2 as pdfium
import pikepdf
from PIL import Image


# Process-level cache for loaded TATR (processor, model) keyed by
# (resolved_model_path, device). Persistent worker subprocesses instantiate a
# fresh TableDetectorML per job (different output_dir), so caching avoids
# reloading the 110 MB checkpoint and reallocating VRAM on every job.
_TATR_MODEL_CACHE: dict[tuple[str, str], tuple] = {}
_TATR_MODEL_CACHE_LOCK = threading.Lock()


class TableDetectorML:
    """
    ML-based table detector using Table Transformer (TATR).
    
    Table Transformer is pretrained on PubTables-1M dataset (1M+ table images)
    and works well zero-shot or with minimal fine-tuning.
    
    License: MIT (commercial-friendly)
    
    Provides the same `readPdf()` API as PanelBoardSearch for compatibility
    with the existing pipeline.
    """
    
    # Available backends
    BACKEND_TATR = "table-transformer"
    BACKEND_DETECTRON2 = "detectron2"

    # Hugging Face fallback (used when no local fine-tuned model is found)
    PRETRAINED_TATR_MODEL = "microsoft/table-transformer-detection"

    # Local fine-tuned checkpoints, tried in order. v10_prod is the current
    # production model (trained on all 77 unique human-labeled pages with the
    # v10 recipe validated at mAP@0.5 = 0.8466 / F1 = 0.865 on 5 strictly
    # held-out unseen PDFs). Falls back to v10 holdout, then v7, then HF
    # pretrained. Paths cover all three deployment hosts (Paperspace VM, AWS
    # dev box, Marco's laptop).
    DEFAULT_TATR_LOCAL_PATHS = (
        "~/Documents/TableAnnotations/models_v10_prod/best",
        "/home/paperspace/Documents/TableAnnotations/models_v10_prod/best",
        "/home/ubuntu/Documents/TableAnnotations/models_v10_prod/best",
        "/home/marco/Documents/TableAnnotations/models_v10_prod/best",
        "~/Documents/TableAnnotations/models_v10/best",
        "/home/paperspace/Documents/TableAnnotations/models_v10/best",
        "/home/ubuntu/Documents/TableAnnotations/models_v10/best",
        "/home/marco/Documents/TableAnnotations/models_v10/best",
        "~/Documents/TableAnnotations/models_v7/best",
        "/home/paperspace/Documents/TableAnnotations/models_v7/best",
        "/home/ubuntu/Documents/TableAnnotations/models_v7/best",
        "/home/marco/Documents/TableAnnotations/models_v7/best",
    )

    # Back-compat alias. The "default" used to be the HF pretrained model;
    # we keep the old name so external callers that reference it still work,
    # but the runtime resolution below prefers the local v10_prod checkpoint.
    DEFAULT_TATR_MODEL = PRETRAINED_TATR_MODEL

    @classmethod
    def resolve_local_model_path(cls, model_path: Optional[str] = None) -> Optional[str]:
        """
        Return the resolved local checkpoint directory if a valid ``config.json``
        exists, otherwise ``None``.
        """
        if model_path is not None:
            expanded = Path(os.path.expanduser(str(model_path)))
            if (expanded / "config.json").is_file():
                return str(expanded)
            return None

        for candidate in cls.DEFAULT_TATR_LOCAL_PATHS:
            expanded = Path(os.path.expanduser(candidate))
            if (expanded / "config.json").is_file():
                return str(expanded)
        return None

    @classmethod
    def _resolve_default_tatr_model_path(cls) -> str:
        """
        Pick the default TATR model path, preferring a local fine-tuned
        checkpoint over the upstream HF pretrained model.

        Tries `DEFAULT_TATR_LOCAL_PATHS` in order and returns the first one
        whose ``config.json`` exists. Falls back to `PRETRAINED_TATR_MODEL`
        if no local checkpoint is found.
        """
        local_path = cls.resolve_local_model_path(None)
        if local_path is not None:
            return local_path
        return cls.PRETRAINED_TATR_MODEL

    @classmethod
    def preload_tatr_model(
        cls,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        *,
        require_local_model: bool = True,
        verbose: bool = True,
    ) -> str:
        """
        Warm the process-level TATR model cache (e.g., at persistent worker
        startup) without creating an output directory. Returns the resolved
        model path.
        """
        import torch

        resolved_device = device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        resolved_path = cls._resolve_tatr_path_or_raise(
            model_path=model_path,
            require_local_model=require_local_model,
        )
        cls._get_or_load_tatr_pair(
            resolved_path,
            resolved_device,
            use_model_cache=True,
            verbose=verbose,
        )
        return resolved_path

    @classmethod
    def _resolve_tatr_path_or_raise(
        cls,
        model_path: Optional[str],
        require_local_model: bool,
    ) -> str:
        if model_path is None:
            local_path = cls.resolve_local_model_path(None)
            if local_path is not None:
                return local_path
            if require_local_model:
                raise FileNotFoundError(
                    "No local fine-tuned TATR checkpoint found in "
                    f"DEFAULT_TATR_LOCAL_PATHS={cls.DEFAULT_TATR_LOCAL_PATHS}"
                )
            return cls.PRETRAINED_TATR_MODEL

        expanded = os.path.expanduser(str(model_path))
        if Path(expanded).is_dir():
            if not (Path(expanded) / "config.json").is_file():
                raise FileNotFoundError(
                    f"TATR checkpoint directory is missing config.json: {expanded}"
                )
            return expanded

        if require_local_model:
            raise FileNotFoundError(
                f"Local TATR checkpoint directory not found: {expanded}"
            )
        return str(model_path)

    @staticmethod
    def _is_retryable_pdfium_render_error(exc: Exception) -> bool:
        """
        Retry only the known intermittent pypdfium2 bitmap-format failure:
            KeyError: 0
        """
        return isinstance(exc, KeyError) and str(exc) == "0"

    def _render_page_with_retry(self, page, scale: float, page_label: str = ""):
        """
        Render a PDF page with one retry for intermittent pdfium bitmap-format
        failures (mirrors PanelSearchToolV27).
        """
        last_exc = None
        for attempt in range(2):
            try:
                return page.render(scale=scale)
            except Exception as exc:
                last_exc = exc
                if self._is_retryable_pdfium_render_error(exc) and attempt == 0:
                    if self.verbose:
                        print(
                            f"[WARN] PDF render failed ({page_label}) with "
                            f"{type(exc).__name__}: {exc}. Retrying once..."
                        )
                    gc.collect()
                    time.sleep(0.35)
                    continue
                raise
        raise last_exc

    @classmethod
    def _get_or_load_tatr_pair(
        cls,
        model_path: str,
        device: str,
        *,
        use_model_cache: bool = True,
        verbose: bool = True,
    ) -> tuple:
        cache_key = (str(model_path), str(device))
        if use_model_cache:
            with _TATR_MODEL_CACHE_LOCK:
                cached = _TATR_MODEL_CACHE.get(cache_key)
                if cached is not None:
                    if verbose:
                        print(
                            f"[INFO] Reusing cached Table Transformer: "
                            f"{model_path} ({device})"
                        )
                    return cached

        from transformers import TableTransformerForObjectDetection, AutoImageProcessor

        is_local = Path(model_path).is_dir()
        if verbose:
            print(f"[INFO] Loading Table Transformer: {model_path}")
            print(f"[INFO] Device: {device}")

        processor = AutoImageProcessor.from_pretrained(
            model_path,
            local_files_only=is_local,
        )
        model = TableTransformerForObjectDetection.from_pretrained(
            model_path,
            local_files_only=is_local,
        )
        model.to(device)
        model.eval()

        if verbose:
            print("[INFO] Model loaded successfully (MIT License)")

        pair = (processor, model)
        if use_model_cache:
            with _TATR_MODEL_CACHE_LOCK:
                _TATR_MODEL_CACHE[cache_key] = pair
        return pair

    def __init__(
        self,
        output_dir: str,
        model_path: Optional[str] = None,
        backend: Literal["table-transformer", "detectron2"] = "table-transformer",
        # Detection settings
        dpi: int = 400,
        render_dpi: int = 1200,
        render_colorspace: str = "gray",
        downsample_max_w: Optional[int] = None,
        # ML model settings
        conf_threshold: float = 0.5,  # TATR is more confident, use higher threshold
        # Post-processing
        pad: int = 6,
        # Proportional export-crop margin (fraction of each kept box's W/H),
        # clamped at midpoints between neighboring boxes so outer labels like
        # "PANELBOARD:" and "CKT" aren't clipped without bleeding into neighbors.
        crop_pad_frac_x: float = 0.045,
        crop_pad_frac_y: float = 0.02,
        # Disabled by default: TATR is trained on full pages, so recursively
        # re-running it on zoomed-in single-panel crops splits valid panels.
        enforce_one_box: bool = False,
        min_area_fraction: float = 0.004,
        max_area_fraction: float = 0.30,
        # Behavior
        device: Optional[str] = None,  # "cuda", "cpu", or None for auto
        require_local_model: bool = False,
        use_model_cache: bool = True,
        debug: bool = False,
        verbose: bool = True,
        # API compatibility - accept but ignore legacy params
        **kwargs,
    ):
        """
        Initialize the ML table detector.
        
        Args:
            output_dir: Directory to save output files.
            model_path: Path to model. For TATR, can be a HuggingFace model
                        ID or a local path. If None, prefers the local
                        fine-tuned v10_prod checkpoint and falls back through
                        v10/v7 and HF pretrained TATR unless
                        `require_local_model=True`. See
                        `DEFAULT_TATR_LOCAL_PATHS` and
                        `_resolve_default_tatr_model_path()`.
            backend: Detection backend ("table-transformer" or "detectron2").
            dpi: Detection DPI (for rendering PDF pages).
            render_dpi: Output PNG DPI (higher quality for OCR).
            render_colorspace: Output colorspace ("gray" or "rgb").
            downsample_max_w: Max width for output PNGs (None for no limit).
            conf_threshold: Minimum confidence for detections.
            pad: Padding around detected regions (pixels at detection DPI).
            crop_pad_frac_x: Fractional horizontal export padding (neighbor-safe).
            crop_pad_frac_y: Fractional vertical export padding (neighbor-safe).
            enforce_one_box: Split crops containing multiple tables.
            min_area_fraction: Minimum detection area as fraction of page.
            max_area_fraction: Maximum detection area as fraction of page.
            device: Device for inference ("cuda", "cpu", or None for auto).
            require_local_model: If True, raise FileNotFoundError instead of
                                 falling back to HuggingFace Hub pretrained weights.
            use_model_cache: Reuse loaded TATR weights per (model_path, device)
                             within the current process.
            debug: Save debug visualizations.
            verbose: Print progress information.
        """
        self.output_dir = os.path.expanduser(output_dir)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Output subdirectories (matching PanelBoardSearch structure)
        self.magenta_dir = Path(self.output_dir) / "magenta_overlays"
        self.magenta_dir.mkdir(parents=True, exist_ok=True)
        self.vec_dir = Path(self.output_dir) / "cropped_tables_pdf"
        self.vec_dir.mkdir(parents=True, exist_ok=True)
        self.raster_dir = Path(self.output_dir) / "raster_images"
        self.raster_dir.mkdir(parents=True, exist_ok=True)
        
        # Settings
        self.backend = backend
        self.dpi = dpi
        self.render_dpi = render_dpi
        self.render_colorspace = render_colorspace.lower().strip()
        self.downsample_max_w = downsample_max_w
        self.conf_threshold = conf_threshold
        self.pad = pad
        self.crop_pad_frac_x = float(max(0.0, crop_pad_frac_x))
        self.crop_pad_frac_y = float(max(0.0, crop_pad_frac_y))
        self.enforce_one_box = enforce_one_box
        self.min_area_fraction = min_area_fraction
        self.max_area_fraction = max_area_fraction
        self.require_local_model = bool(require_local_model)
        self.use_model_cache = bool(use_model_cache)
        self.debug = debug
        self.verbose = verbose
        
        # Device selection
        if device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Model path. For TATR with no explicit override, prefer the local
        # fine-tuned v10_prod checkpoint and fall back through v10/v7 (and
        # HF pretrained unless require_local_model=True).
        self.model_path = model_path
        if backend == self.BACKEND_TATR:
            self.model_path = self._resolve_tatr_path_or_raise(
                model_path=model_path,
                require_local_model=self.require_local_model,
            )
            if self.verbose and model_path is None:
                using_pretrained = (
                    self.model_path == self.PRETRAINED_TATR_MODEL)
                source = (
                    "HuggingFace pretrained (no local checkpoint found)"
                    if using_pretrained else "local fine-tuned")
                print(f"[INFO] Default TATR model: {self.model_path} "
                      f"({source})")
        
        # Per-page detection boxes in PDF points, populated by readPdf().
        # Maps page index (0-based) -> list of (x0, y0, x1, y1) tuples.
        self.last_detection_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
        # Per-page confidence scores, parallel to last_detection_boxes.
        self.last_detection_confidences: dict[int, list[float]] = {}

        # Load model based on backend
        self.model = None
        self.processor = None
        self._load_model()
    
    def _load_model(self):
        """Load the detection model based on selected backend."""
        if self.backend == self.BACKEND_TATR:
            self._load_tatr_model()
        elif self.backend == self.BACKEND_DETECTRON2:
            self._load_detectron2_model()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")
    
    def _load_tatr_model(self):
        """Load Table Transformer model (reusing process cache when enabled)."""
        try:
            self.processor, self.model = self._get_or_load_tatr_pair(
                self.model_path,
                self.device,
                use_model_cache=self.use_model_cache,
                verbose=self.verbose,
            )
        except ImportError:
            print("[ERROR] transformers not installed. Run: pip install transformers")
            raise
        except Exception as e:
            print(f"[ERROR] Failed to load Table Transformer: {e}")
            raise
    
    def _load_detectron2_model(self):
        """Load Detectron2 model (Apache 2.0 license)."""
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
            
            if self.verbose:
                print(f"[INFO] Loading Detectron2 model")
            
            cfg = get_cfg()
            
            if self.model_path and Path(self.model_path).exists():
                # Load custom config/weights
                cfg.merge_from_file(self.model_path)
            else:
                # Use pretrained Faster R-CNN
                cfg.merge_from_file(model_zoo.get_config_file(
                    "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
                ))
                cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
                    "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
                )
            
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.conf_threshold
            cfg.MODEL.DEVICE = self.device
            
            self.model = DefaultPredictor(cfg)
            
            if self.verbose:
                print(f"[INFO] Detectron2 model loaded (Apache 2.0 License)")
                
        except ImportError:
            print("[ERROR] detectron2 not installed. See: https://detectron2.readthedocs.io/")
            raise
        except Exception as e:
            print(f"[ERROR] Failed to load Detectron2: {e}")
            raise
    
    def _detect_tables_tatr(self, image: Image.Image) -> list[dict]:
        """
        Run Table Transformer detection on an image.
        
        Args:
            image: PIL Image to detect tables in.
        
        Returns:
            List of detection dicts with 'bbox', 'confidence', 'label'.
        """
        import torch
        
        # Preprocess image
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process results
        target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, 
            threshold=self.conf_threshold,
            target_sizes=target_sizes
        )[0]
        
        detections = []
        for score, label, box in zip(
            results["scores"].cpu().numpy(),
            results["labels"].cpu().numpy(),
            results["boxes"].cpu().numpy()
        ):
            # TATR labels: 0=table, 1=table rotated
            # We want both
            detections.append({
                "bbox": box.tolist(),  # [x1, y1, x2, y2]
                "confidence": float(score),
                "label": self.model.config.id2label.get(int(label), "table"),
            })
        
        return detections
    
    def _detect_tables_detectron2(self, image: np.ndarray) -> list[dict]:
        """
        Run Detectron2 detection on an image.
        
        Args:
            image: BGR numpy array.
        
        Returns:
            List of detection dicts with 'bbox', 'confidence', 'label'.
        """
        outputs = self.model(image)
        instances = outputs["instances"].to("cpu")
        
        detections = []
        for i in range(len(instances)):
            box = instances.pred_boxes[i].tensor.numpy()[0]
            score = float(instances.scores[i])
            label = int(instances.pred_classes[i])
            
            detections.append({
                "bbox": box.tolist(),  # [x1, y1, x2, y2]
                "confidence": score,
                "label": f"class_{label}",
            })
        
        return detections
    
    def readPdf(
        self,
        pdf_path: str,
        candidate_callback: Optional[Callable[[str], bool]] = None,
    ) -> list[str]:
        """
        Detect tables in a PDF and extract high-quality image crops.
        
        This is the main entry point, matching the PanelBoardSearch API.
        
        Args:
            pdf_path: Path to the PDF file.
            candidate_callback: Optional incremental callback ``fn(png_path) -> bool``
                                matching ``PanelBoardSearch.readPdf()``. When provided,
                                each exported crop is passed one at a time; returning
                                ``True`` stops searching immediately and returns the
                                accepted crop path.
        
        Returns:
            List of paths to the generated PNG files (or the accepted crop path
            when ``candidate_callback`` returns ``True``).
        """
        if self.model is None:
            raise RuntimeError("No model loaded.")

        if candidate_callback is not None and not callable(candidate_callback):
            raise TypeError("candidate_callback must be callable or None.")
        
        pdf_path_str = os.path.expanduser(pdf_path)
        if not Path(pdf_path_str).is_file():
            raise FileNotFoundError(pdf_path_str)
        
        doc = pdfium.PdfDocument(pdf_path_str)
        base = Path(pdf_path_str).stem
        all_pngs: list[str] = []
        self.last_detection_boxes = {}
        self.last_detection_confidences = {}
        stop_requested = False

        if self.verbose:
            backend_name = "Table Transformer" if self.backend == self.BACKEND_TATR else "Detectron2"
            print(f"[INFO] ML Detection with {backend_name} @ {self.dpi} DPI")
            print(f"[INFO] Pages: {len(doc)}")
        
        det_scale = self.dpi / 72.0
        rend_scale = self.render_dpi / 72.0
        
        try:
            for pidx in range(len(doc)):
                page = doc[pidx]
                page_width_pt = page.get_width()
                page_height_pt = page.get_height()
                
                # Render page at detection DPI
                bitmap = self._render_page_with_retry(
                    page,
                    scale=det_scale,
                    page_label=f"{base} page {pidx+1} detect",
                )
                det_pil = bitmap.to_pil()
                
                # Convert to RGB for detection
                if det_pil.mode == 'RGBA':
                    background = Image.new('RGB', det_pil.size, (255, 255, 255))
                    background.paste(det_pil, mask=det_pil.split()[3])
                    det_pil = background
                elif det_pil.mode != 'RGB':
                    det_pil = det_pil.convert('RGB')
                
                det_bgr = cv2.cvtColor(np.array(det_pil), cv2.COLOR_RGB2BGR)
                H, W = det_bgr.shape[:2]
                page_area = H * W
                
                # Run detection based on backend
                if self.backend == self.BACKEND_TATR:
                    detections = self._detect_tables_tatr(det_pil)
                else:
                    detections = self._detect_tables_detectron2(det_bgr)

                det_pil = None
                bitmap = None
                
                # Create overlay image for visualization
                overlay_img = det_bgr.copy()
                
                # Process detections - collect all candidates with pixel coords for overlay
                candidates = []  # (x0, y0, x1, y1) in PDF points
                all_pixel_boxes = []  # Store pixel coords for overlay drawing later
                
                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    conf = det["confidence"]
                    label = det["label"]
                    
                    # Calculate area
                    w, h = x2 - x1, y2 - y1
                    area = w * h
                    
                    # Filter by area
                    area_frac = area / page_area
                    if area_frac < self.min_area_fraction:
                        if self.verbose:
                            print(f"  [SKIP] Detection too small: {w}x{h}")
                        continue
                    if area_frac > self.max_area_fraction:
                        if self.verbose:
                            print(f"  [SKIP] Detection too large: {w}x{h}")
                        continue
                    
                    # Store pixel coordinates for overlay (drawn after NMS)
                    all_pixel_boxes.append((x1, y1, x2, y2, conf, label))
                    
                    # Add padding
                    px0 = max(0, x1 - self.pad)
                    py0 = max(0, y1 - self.pad)
                    px1 = min(W, x2 + self.pad)
                    py1 = min(H, y2 + self.pad)
                    
                    # Convert to PDF coordinates
                    x0f, y0f = px0 / W, py0 / H
                    x1f, y1f = px1 / W, py1 / H
                    clip = (
                        page_width_pt * x0f,
                        page_height_pt * y0f,
                        page_width_pt * x1f,
                        page_height_pt * y1f,
                    )
                    candidates.append(clip)
                
                # Apply Non-Maximum Suppression to remove overlapping detections
                candidates, kept_indices = self._apply_nms_with_indices(candidates, iou_threshold=0.3)
                
                # Draw overlay AFTER NMS - show kept (blue) vs rejected (magenta)
                for i, (px1, py1, px2, py2, conf, label) in enumerate(all_pixel_boxes):
                    if i in kept_indices:
                        # KEPT - draw in BLUE (BGR: 255, 0, 0)
                        color = (255, 0, 0)
                        thickness = 8
                        text_prefix = "KEPT"
                    else:
                        # REJECTED by NMS - draw in MAGENTA (BGR: 255, 0, 255)
                        color = (255, 0, 255)
                        thickness = 4
                        text_prefix = "NMS"
                    
                    cv2.rectangle(overlay_img, (px1, py1), (px2, py2), color, thickness)
                    cv2.putText(
                        overlay_img,
                        f"{text_prefix} {label}: {conf:.2f}",
                        (px1, py1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2,
                    )
                
                # Store final detection boxes and confidences for this page
                # (kept un-expanded so box-level mAP/IoU metrics stay exact).
                self.last_detection_boxes[pidx] = list(candidates)
                self.last_detection_confidences[pidx] = [
                    all_pixel_boxes[i][4] for i in sorted(kept_indices)
                ] if kept_indices else []

                # Expand export crops by a small neighbor-safe margin so outer
                # text ("PANELBOARD:", "CKT") is preserved for downstream OCR.
                export_clips = self._expand_crop_boxes_neighbor_safe(
                    candidates,
                    page_width_pt,
                    page_height_pt,
                )

                # Render the page ONCE at high DPI for all crops (mirrors PanelSearchToolV27)
                render_bitmap = None
                render_pil = None
                if export_clips:
                    render_bitmap = self._render_page_with_retry(
                        page,
                        scale=rend_scale,
                        page_label=f"{base} page {pidx+1} export",
                    )
                    render_pil = render_bitmap.to_pil()
                    if self.render_colorspace == "gray":
                        render_pil = render_pil.convert("L")

                # Export crops
                saved_idx = 0
                for clip in export_clips:
                    saved_idx += 1
                    clip_x0, clip_y0, clip_x1, clip_y1 = clip
                    
                    # Vector crop PDF using pikepdf
                    pdf_path_out = self.vec_dir / f"{base}_page{pidx+1:03d}_panel{saved_idx:02d}.pdf"
                    try:
                        with pikepdf.open(pdf_path_str) as src_pdf:
                            dst_pdf = pikepdf.new()
                            src_page = src_pdf.pages[pidx]
                            # PDF coordinates: origin at bottom-left
                            src_page.mediabox = pikepdf.Array([
                                clip_x0,
                                page_height_pt - clip_y1,
                                clip_x1,
                                page_height_pt - clip_y0
                            ])
                            src_page.cropbox = pikepdf.Array([
                                clip_x0,
                                page_height_pt - clip_y1,
                                clip_x1,
                                page_height_pt - clip_y0
                            ])
                            dst_pdf.pages.append(src_page)
                            dst_pdf.save(str(pdf_path_out))
                    except Exception as e:
                        if self.verbose:
                            print(f"[WARN] Failed to create vector PDF: {e}")
                    
                    # Calculate clip coordinates in render pixels, clamped safely to page bounds
                    rend_w, rend_h = render_pil.size
                    rx0 = max(0, min(rend_w, int(clip_x0 * rend_scale)))
                    ry0 = max(0, min(rend_h, int(clip_y0 * rend_scale)))
                    rx1 = max(0, min(rend_w, int(clip_x1 * rend_scale)))
                    ry1 = max(0, min(rend_h, int(clip_y1 * rend_scale)))
                    if rx1 <= rx0 or ry1 <= ry0:
                        if self.verbose:
                            print(f"[WARN] Skipping empty crop on page {pidx+1} panel {saved_idx}")
                        continue
                    
                    # Crop from the single high-DPI rendered page
                    cropped_pil = render_pil.crop((rx0, ry0, rx1, ry1))
                    if cropped_pil.mode == "RGB":
                        png = cv2.cvtColor(np.array(cropped_pil), cv2.COLOR_RGB2BGR)
                    else:
                        png = cv2.cvtColor(np.array(cropped_pil), cv2.COLOR_GRAY2BGR)
                    
                    # Optional downsampling
                    if self.downsample_max_w and png.shape[1] > self.downsample_max_w:
                        scale_factor = self.downsample_max_w / float(png.shape[1])
                        new_wh = (
                            self.downsample_max_w,
                            max(1, int(round(png.shape[0] * scale_factor)))
                        )
                        png = cv2.resize(png, new_wh, interpolation=cv2.INTER_AREA)
                    
                    png_path = Path(self.output_dir) / f"{base}_page{pidx+1:03d}_panel{saved_idx:02d}.png"
                    write_ok = cv2.imwrite(str(png_path), png)
                    if not write_ok:
                        if self.verbose:
                            print(f"[WARN] Failed to write candidate crop: {png_path}")
                        continue

                    png_path_str = str(png_path)

                    if candidate_callback is None:
                        all_pngs.append(png_path_str)
                    else:
                        if self.verbose:
                            print(f"[INFO] Sending incremental candidate to callback: {png_path_str}")
                        should_stop = bool(candidate_callback(png_path_str))
                        if should_stop:
                            all_pngs.append(png_path_str)
                            stop_requested = True
                            if self.verbose:
                                print(
                                    f"[INFO] Candidate accepted by callback. "
                                    f"Stopping panel search: {png_path_str}"
                                )
                            break

                # Release high-resolution render before next page
                render_pil = None
                render_bitmap = None
                
                # Save overlay image
                ov_path = self.magenta_dir / f"{base}_page{pidx+1:03d}_void_perimeters.png"
                cv2.imwrite(str(ov_path), overlay_img)
                
                if self.verbose:
                    print(f"[INFO] Page {pidx+1}: saved {saved_idx} crop(s)")

                if stop_requested:
                    if self.verbose:
                        print(f"[INFO] Incremental panel search stopped after page {pidx+1}.")
                    break
        finally:
            doc.close()
        
        # Post-processing: enforce one table per PNG (normal mode only)
        if candidate_callback is None and self.enforce_one_box and all_pngs:
            all_pngs = self._enforce_one_box_on_paths(all_pngs)
        
        if self.verbose:
            print(f"[DONE] Outputs → {self.output_dir}")
            print(f"      Vector PDFs → {self.vec_dir}")
            print(f"      Overlays    → {self.magenta_dir}")
            if candidate_callback is not None:
                print(f"      Accepted candidate count → {len(all_pngs)}")
                print(f"      Search stopped early → {stop_requested}")
        
        return all_pngs
    
    def _apply_nms(self, candidates: list[tuple], iou_threshold: float = 0.3) -> list[tuple]:
        """
        Apply Non-Maximum Suppression to remove overlapping detections.
        
        Args:
            candidates: List of (x0, y0, x1, y1) tuples in PDF coordinates.
            iou_threshold: IoU threshold above which boxes are considered duplicates.
        
        Returns:
            Filtered list of candidates with overlaps removed.
        """
        filtered, _ = self._apply_nms_with_indices(candidates, iou_threshold)
        return filtered
    
    def _apply_nms_with_indices(self, candidates: list[tuple], iou_threshold: float = 0.3) -> tuple[list[tuple], set[int]]:
        """
        Apply Non-Maximum Suppression and return kept indices for visualization.
        
        Args:
            candidates: List of (x0, y0, x1, y1) tuples in PDF coordinates.
            iou_threshold: IoU threshold above which boxes are considered duplicates.
        
        Returns:
            Tuple of (filtered candidates, set of kept indices).
        """
        if len(candidates) <= 1:
            return candidates, set(range(len(candidates)))
        
        # Convert to numpy for easier computation
        boxes = np.array(candidates)
        
        # Calculate areas
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        
        # Sort by area (largest first - keep larger boxes)
        order = areas.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection)
            
            # Keep boxes with IoU below threshold
            remaining = np.where(iou <= iou_threshold)[0]
            order = order[remaining + 1]
        
        return [candidates[i] for i in keep], set(keep)

    def _expand_crop_boxes_neighbor_safe(
        self,
        boxes: list[tuple[float, float, float, float]],
        page_w: float,
        page_h: float,
    ) -> list[tuple[float, float, float, float]]:
        """
        Expand each kept box by crop_pad_frac_{x,y} while clamping at the
        midpoint of any neighboring box along the same row or column.
        """
        if not boxes or (self.crop_pad_frac_x <= 0.0 and self.crop_pad_frac_y <= 0.0):
            return list(boxes)

        expanded: list[tuple[float, float, float, float]] = []
        for idx, (x0, y0, x1, y1) in enumerate(boxes):
            dx = max(0.0, (x1 - x0) * self.crop_pad_frac_x)
            dy = max(0.0, (y1 - y0) * self.crop_pad_frac_y)
            nx0 = max(0.0, x0 - dx)
            nx1 = min(page_w, x1 + dx)
            ny0 = max(0.0, y0 - dy)
            ny1 = min(page_h, y1 + dy)

            for jdx, (ox0, oy0, ox1, oy1) in enumerate(boxes):
                if jdx == idx:
                    continue
                if oy1 > y0 and oy0 < y1:
                    if ox1 <= x0 + 1e-6:
                        nx0 = max(nx0, (ox1 + x0) * 0.5)
                    elif ox0 >= x1 - 1e-6:
                        nx1 = min(nx1, (x1 + ox0) * 0.5)
                if ox1 > x0 and ox0 < x1:
                    if oy1 <= y0 + 1e-6:
                        ny0 = max(ny0, (oy1 + y0) * 0.5)
                    elif oy0 >= y1 - 1e-6:
                        ny1 = min(ny1, (y1 + oy0) * 0.5)

            expanded.append((nx0, ny0, nx1, ny1))
        return expanded
    
    def _enforce_one_box_on_paths(self, image_paths: list[str]) -> list[str]:
        """
        Ensure each output PNG contains only one table.
        
        If a crop contains multiple tables, split it into separate files.
        """
        final_paths = []
        
        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            # Convert to PIL for TATR
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            # Run detection on the cropped image
            if self.backend == self.BACKEND_TATR:
                detections = self._detect_tables_tatr(img_pil)
            else:
                detections = self._detect_tables_detectron2(img)
            
            if len(detections) <= 1:
                # Single or no detection - keep as is
                final_paths.append(img_path)
            else:
                # Multiple detections - split into separate files
                base_path = Path(img_path)
                stem = base_path.stem
                suffix = base_path.suffix
                parent = base_path.parent
                
                if self.verbose:
                    print(f"[INFO] Splitting {base_path.name}: {len(detections)} tables")
                
                for i, det in enumerate(detections):
                    x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                    
                    # Add padding
                    h, w = img.shape[:2]
                    px1 = max(0, x1 - self.pad)
                    py1 = max(0, y1 - self.pad)
                    px2 = min(w, x2 + self.pad)
                    py2 = min(h, y2 + self.pad)
                    
                    crop = img[py1:py2, px1:px2]
                    new_path = parent / f"{stem}_split{i+1:02d}{suffix}"
                    cv2.imwrite(str(new_path), crop)
                    final_paths.append(str(new_path))
                
                # Remove original multi-table image
                Path(img_path).unlink(missing_ok=True)
        
        return final_paths


# Alias for API compatibility with existing code
PanelBoardSearch = TableDetectorML
