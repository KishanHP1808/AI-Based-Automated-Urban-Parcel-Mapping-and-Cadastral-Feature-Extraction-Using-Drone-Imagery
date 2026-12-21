"""Module 2a: Segment Anything Model (SAM ViT-B) & Honest Classical Fallback Segmentation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.segmentation import felzenszwalb, slic, watershed

from .config import PipelineConfig, detect_hardware
from .preprocessing import TileSpec, generate_tiles, stitch_tile_masks

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Output of tiled segmentation including honest execution-mode telemetry."""

    masks: List[Dict[str, Any]]
    execution_mode: str  # "sam_vit_b_cuda_fp16" | "sam_vit_b_cpu" | "sam_vit_b_mps" | "classical_watershed_fallback"
    sam_used: bool
    fallback_reason: Optional[str] = None
    tile_count: int = 0
    raw_mask_count: int = 0
    filtered_mask_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=2)
def _load_custom_detector(ckpt_path: str, device_str: str):
    """Load and cache custom Faster R-CNN drone building detector for fast repeated inference."""
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    resolved = str(Path(ckpt_path).resolve())
    device = torch.device(device_str)
    ckpt = torch.load(resolved, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "fasterrcnn_resnet50_fpn_v2")
    num_classes = int(ckpt.get("num_classes", 2))

    if arch == "fasterrcnn_mobilenet_v3_large_fpn":
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None, weights_backbone=None, box_detections_per_img=150
        )
    else:
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, box_detections_per_img=150
        )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, device


class Segmenter:
    """Unified segmenter supporting SAM ViT-B, trained custom detector, and honest fallback."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.hw = detect_hardware(config.sam_checkpoint_path, config.detector_checkpoint_path)
        self._sam_model = None
        self._auto_generator = None
        self._predictor = None
        self._detector_model = None
        self._detector_device = None
        self.execution_mode = "classical_watershed_fallback"
        self.sam_used = False
        self.detector_used = False
        self.fallback_reason: Optional[str] = None
        self._init_backend()

    def _try_init_custom_detector(self) -> bool:
        det_ckpt = self.config.detector_checkpoint_path
        if not det_ckpt or not Path(det_ckpt).is_file():
            return False
        try:
            model, device = _load_custom_detector(str(det_ckpt), self.hw.device)
            self._detector_model = model
            self._detector_device = device
            self.detector_used = True
            if device.type == "cuda":
                self.execution_mode = "custom_detector_cuda"
            elif device.type == "mps":
                self.execution_mode = "custom_detector_mps"
            else:
                self.execution_mode = "custom_detector_cpu"
            self.fallback_reason = None
            return True
        except Exception as exc:
            logger.warning("Failed to load custom building detector (%s); falling back.", exc)
            self.detector_used = False
            return False

    def _init_backend(self) -> None:
        if self.config.sam_model_type == "classical_fallback":
            self.fallback_reason = "Explicitly configured to classical_fallback mode."
            return

        if not self.hw.sam_package_installed:
            if self._try_init_custom_detector():
                return
            self.fallback_reason = (
                "segment_anything package not installed; using classical watershed+Felzenszwalb fallback."
            )
            logger.warning(self.fallback_reason)
            return

        ckpt = self.config.sam_checkpoint_path
        if not ckpt or not Path(ckpt).is_file():
            if self._try_init_custom_detector():
                return
            self.fallback_reason = (
                f"SAM checkpoint not found at '{ckpt}'; using classical watershed+Felzenszwalb fallback. "
                "Download sam_vit_b_01ec64.pth to enable SAM ViT-B."
            )
            logger.warning(self.fallback_reason)
            return

        try:
            import torch
            from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

            sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
            device = self.hw.device
            sam.to(device=device)
            sam.eval()

            self._sam_model = sam
            self._predictor = SamPredictor(sam)
            self._auto_generator = SamAutomaticMaskGenerator(
                model=sam,
                points_per_side=self.config.sam_points_per_side,
                pred_iou_thresh=self.config.sam_pred_iou_thresh,
                stability_score_thresh=self.config.sam_stability_score_thresh,
                min_mask_region_area=self.config.min_mask_area_px,
            )
            self.sam_used = True
            if device == "cuda" and self.config.use_fp16:
                self.execution_mode = "sam_vit_b_cuda_fp16"
            elif device == "cuda":
                self.execution_mode = "sam_vit_b_cuda_fp32"
            elif device == "mps":
                self.execution_mode = "sam_vit_b_mps"
            else:
                self.execution_mode = "sam_vit_b_cpu"
                self.fallback_reason = "No CUDA/MPS GPU detected; running SAM ViT-B on CPU."
        except Exception as exc:
            self.sam_used = False
            if self._try_init_custom_detector():
                return
            self.execution_mode = "classical_watershed_fallback"
            self.fallback_reason = f"Failed to initialize SAM ViT-B ({exc}); using classical fallback."
            logger.exception(self.fallback_reason)

    def _segment_tile_sam(self, tile_rgb: np.ndarray) -> List[Dict[str, Any]]:
        import torch

        if self.hw.device == "cuda" and self.config.use_fp16:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                raw = self._auto_generator.generate(tile_rgb)
        else:
            with torch.inference_mode():
                raw = self._auto_generator.generate(tile_rgb)

        results: List[Dict[str, Any]] = []
        for m in raw:
            seg = m["segmentation"].astype(bool)
            if int(seg.sum()) < self.config.min_mask_area_px:
                continue
            results.append(
                {
                    "mask": seg,
                    "score": float(m.get("predicted_iou", 0.85)),
                    "stability_score": float(m.get("stability_score", 0.85)),
                    "source": self.execution_mode,
                }
            )
        return results

    def _segment_tile_classical(self, tile_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """Multi-scale Felzenszwalb + Edge-Guided Watershed region segmentation fallback.

        Produces clean, non-overlapping parcel/roof/road/canopy candidate masks on CPU.
        """
        h, w = tile_rgb.shape[:2]
        # 1. Edge-preserving smoothing + gradient magnitude for watershed basins
        smoothed = cv2.bilateralFilter(tile_rgb, d=7, sigmaColor=40, sigmaSpace=40)
        gray = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)

        # 2. Primary graph-based segmentation (captures homogeneous rooftops, roads, plots)
        fz_labels = felzenszwalb(smoothed, scale=280, sigma=1.0, min_size=max(self.config.min_mask_area_px, 350))

        # 3. Secondary SLIC superpixel seeds -> watershed refinement along strong edges
        slic_labels = slic(
            smoothed,
            n_segments=max(16, (h * w) // 12000),
            compactness=22.0,
            sigma=1.2,
            start_label=1,
        )
        ws_labels = watershed(grad, markers=slic_labels)

        results: List[Dict[str, Any]] = []
        min_area = self.config.min_mask_area_px
        max_area = int(0.55 * h * w)

        for label_map, src_name, base_score in [
            (fz_labels, "classical_felzenszwalb", 0.64),
            (ws_labels, "classical_watershed", 0.56),
        ]:
            # Compute all 8-connected region boundary pixels once per label map in O(H*W).
            labels_i32 = label_map.astype(np.int32, copy=False)
            border_all = (
                (ndi.grey_dilation(labels_i32, size=(3, 3), mode="nearest") != labels_i32)
                | (ndi.grey_erosion(labels_i32, size=(3, 3), mode="nearest") != labels_i32)
            )
            # Shift valid non-negative labels by +1 because regionprops ignores label 0.
            shifted = np.where(labels_i32 >= 0, labels_i32 + 1, 0)
            for prop in regionprops(shifted):
                area = int(prop.area)
                if area < min_area or area > max_area:
                    continue
                y0, x0, y1, x1 = prop.bbox
                crop_mask = prop.image
                border_crop = border_all[y0:y1, x0:x1] & crop_mask
                edge_support = float(grad[y0:y1, x0:x1][border_crop].mean()) / 80.0 if border_crop.any() else 0.0
                score = float(np.clip(base_score + 0.25 * min(edge_support, 1.0), 0.35, 0.88))
                results.append(
                    {
                        "bbox_xyxy": (int(x0), int(y0), int(x1), int(y1)),
                        "crop_mask": crop_mask,
                        "area": area,
                        "score": score,
                        "source": src_name,
                    }
                )
        return results

    def _segment_image_detector(self, rgb: np.ndarray) -> List[Dict[str, Any]]:
        """Run fast single-pass inference using the trained Faster R-CNN drone building detector."""
        import torch
        from torchvision.ops import nms

        h, w = rgb.shape[:2]
        max_dim = max(h, w)
        scale = 1.0
        det_rgb = rgb
        if max_dim > 1500:
            scale = 1400.0 / float(max_dim)
            det_rgb = cv2.resize(
                rgb,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        img_t = torch.from_numpy(np.ascontiguousarray(det_rgb.transpose(2, 0, 1))).float().div(255.0).to(self._detector_device)
        with torch.inference_mode():
            if self._detector_device.type == "cuda" and self.config.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = self._detector_model([img_t])[0]
            else:
                pred = self._detector_model([img_t])[0]

        boxes = pred["boxes"]
        scores = pred["scores"]
        keep = scores >= float(self.config.detector_score_thresh)
        boxes = boxes[keep]
        scores = scores[keep]
        if len(boxes) == 0:
            return []

        nms_idx = nms(boxes, scores, float(self.config.detector_nms_iou))
        boxes_np = boxes[nms_idx].detach().cpu().numpy()
        if scale != 1.0:
            boxes_np = boxes_np / scale
        scores_np = scores[nms_idx].detach().cpu().numpy()

        results: List[Dict[str, Any]] = []
        min_area = self.config.min_mask_area_px
        max_area = int(0.90 * h * w)
        for box, sc in zip(boxes_np, scores_np):
            x0 = max(0, min(w - 1, int(round(box[0]))))
            y0 = max(0, min(h - 1, int(round(box[1]))))
            x1 = max(x0 + 1, min(w, int(round(box[2]))))
            y1 = max(y0 + 1, min(h, int(round(box[3]))))
            area = int((x1 - x0) * (y1 - y0))
            if area < min_area or area > max_area:
                continue
            crop_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
            results.append(
                {
                    "bbox_xyxy": (x0, y0, x1, y1),
                    "crop_mask": crop_mask,
                    "area": area,
                    "score": float(sc),
                    "source": self.execution_mode,
                }
            )
        return results

    def segment_image(
        self,
        rgb: np.ndarray,
        transform: Any,
        raw_rgb: Optional[np.ndarray] = None,
    ) -> SegmentationResult:
        """Run overlapping tiled segmentation (or fast trained detector) and stitch across seams."""
        h, w = rgb.shape[:2]

        if self.detector_used and self._detector_model is not None and not self.sam_used:
            det_input = raw_rgb if raw_rgb is not None else rgb
            det_masks = self._segment_image_detector(det_input)
            if det_masks:
                return SegmentationResult(
                    masks=det_masks,
                    execution_mode=self.execution_mode,
                    sam_used=False,
                    fallback_reason=None,
                    tile_count=1,
                    raw_mask_count=len(det_masks),
                    filtered_mask_count=len(det_masks),
                    metadata={
                        "hardware": self.hw.model_dump(),
                        "detector_checkpoint": self.config.detector_checkpoint_path,
                    },
                )
            # Graceful fallback if detector yields 0 buildings (e.g. out-of-distribution synthetic tile)
            self.execution_mode = "classical_watershed_fallback"
            self.fallback_reason = "Custom detector returned 0 buildings; fell back to classical segmentation."

        tiles: List[TileSpec] = generate_tiles(
            height=h,
            width=w,
            transform=transform,
            tile_size=self.config.tile_size,
            overlap=self.config.tile_overlap,
        )

        tile_masks: List[Dict[str, Any]] = []
        for tile in tiles:
            crop = rgb[tile.y_off : tile.y_off + tile.height, tile.x_off : tile.x_off + tile.width]
            if self.sam_used and self._auto_generator is not None:
                local_masks = self._segment_tile_sam(crop)
            else:
                local_masks = self._segment_tile_classical(crop)

            for item in local_masks:
                item["tile"] = tile
                tile_masks.append(item)

        raw_count = len(tile_masks)
        stitched = stitch_tile_masks(
            tile_masks=tile_masks,
            full_shape=(h, w),
            nms_iou_threshold=self.config.nms_iou_threshold,
        )

        # Filter excessively huge background masks (> 55% of full scene)
        max_global = int(0.55 * h * w)
        filtered = [m for m in stitched if self.config.min_mask_area_px <= m["area"] <= max_global]

        return SegmentationResult(
            masks=filtered,
            execution_mode=self.execution_mode,
            sam_used=self.sam_used,
            fallback_reason=self.fallback_reason,
            tile_count=len(tiles),
            raw_mask_count=raw_count,
            filtered_mask_count=len(filtered),
            metadata={
                "hardware": self.hw.model_dump(),
                "tile_size": self.config.tile_size,
                "tile_overlap": self.config.tile_overlap,
            },
        )

    def segment_interactive_prompt(
        self,
        rgb: np.ndarray,
        point_coords: Optional[List[Tuple[float, float]]] = None,
        point_labels: Optional[List[int]] = None,
        box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> Dict[str, Any]:
        """Interactive prompt-based segmentation (point/box) for HITL refinement."""
        if self.sam_used and self._predictor is not None:
            self._predictor.set_image(rgb)
            pts = np.array(point_coords, dtype=np.float32) if point_coords else None
            lbls = np.array(point_labels, dtype=np.int32) if point_labels else None
            box = np.array(box_xyxy, dtype=np.float32) if box_xyxy else None
            masks, scores, _ = self._predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                box=box,
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            return {
                "mask": masks[best_idx].astype(bool),
                "score": float(scores[best_idx]),
                "execution_mode": self.execution_mode,
                "sam_used": True,
            }

        # Classical interactive GrabCut fallback when SAM is unavailable
        h, w = rgb.shape[:2]
        gc_mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        if box_xyxy is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
            rect = (max(0, x0), max(0, y0), max(5, x1 - x0), max(5, y1 - y0))
            cv2.grabCut(rgb, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            mask = np.where((gc_mask == 1) | (gc_mask == 3), True, False)
        elif point_coords:
            # Seeded flood-fill / region around foreground point
            px, py = int(round(point_coords[0][0])), int(round(point_coords[0][1]))
            px = int(np.clip(px, 0, w - 1))
            py = int(np.clip(py, 0, h - 1))
            ff_mask = np.zeros((h + 2, w + 2), np.uint8)
            cv2.floodFill(rgb.copy(), ff_mask, (px, py), (255, 255, 255), (18, 18, 18), (18, 18, 18), 4)
            mask = ff_mask[1:-1, 1:-1] > 0
        else:
            raise ValueError("Provide either point_coords or box_xyxy for interactive prompting.")

        return {
            "mask": mask,
            "score": 0.65,
            "execution_mode": "classical_grabcut_fallback",
            "sam_used": False,
        }
