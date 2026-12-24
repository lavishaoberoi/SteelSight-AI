"""YOLOv8 steel surface defect detection engine with smart fallback Demo Mode."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
BEST_ONNX_PATH = MODELS_DIR / "best.onnx"

# NEU-DET Standard 6 Steel Surface Defect Classes
NEU_DEFECT_CLASSES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# High-contrast industrial color palette (BGR for OpenCV)
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "crazing": (11, 158, 245),         # #F59E0B Amber
    "inclusion": (68, 68, 239),        # #EF4444 Red
    "patches": (246, 130, 59),         # #3B82F6 Steel Blue
    "pitted_surface": (247, 85, 168),  # #A855F7 Purple
    "rolled-in_scale": (153, 72, 236), # #EC4899 Pink
    "scratches": (129, 185, 16),       # #10B981 Emerald
}

SEVERITY_RANK: dict[str, int] = {
    "NONE": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}

# Broad region-based defect classes eligible for same-class box merging
MERGE_CLASSES: set[str] = {"pitted_surface", "patches", "crazing"}


def compute_severity(
    class_name: str, confidence: float, area_ratio: float
) -> str:
    """Classify defect severity using class criticality, confidence, and relative area."""
    high_risk_classes = {"crazing", "inclusion", "pitted_surface"}
    if class_name in {"crazing", "inclusion"} and (
        confidence >= 0.78 or area_ratio >= 0.05
    ):
        return "CRITICAL"
    if class_name in high_risk_classes and (
        confidence >= 0.52 or area_ratio >= 0.025
    ):
        return "HIGH"
    if confidence >= 0.40 or area_ratio >= 0.015:
        return "MEDIUM"
    return "LOW"


class SteelDefectDetector:
    """Manages YOLOv8 ONNX weight loading, inference, OpenCV fallback, and box rendering."""

    def __init__(self) -> None:
        self.session: Any = None
        self.input_name: str = "images"
        self.output_name: str = "output0"
        self.input_size: tuple[int, int] = (640, 640)
        self.model_mode: str = "Demo Mode"
        self.is_custom_model: bool = False
        self.onnx_available: bool = False
        self.active_weights_path: Path | None = None
        self.model_classes: list[str] = []
        self.load_error: str | None = None
        self._load_model()

    def _find_onnx_weights(self) -> Path | None:
        """Locate best.onnx or any .onnx weight file in backend/models/."""
        if BEST_ONNX_PATH.exists():
            return BEST_ONNX_PATH
        if MODELS_DIR.exists():
            for onnx_file in sorted(MODELS_DIR.glob("*.onnx")):
                return onnx_file
        return None

    def _load_model(self) -> None:
        """Load custom YOLOv8 .onnx weights with onnxruntime; otherwise activate Demo Mode."""
        try:
            import onnxruntime as ort  # type: ignore

            self.onnx_available = True
            weights_path = self._find_onnx_weights()
            if weights_path is not None:
                self.session = ort.InferenceSession(
                    str(weights_path), providers=["CPUExecutionProvider"]
                )
                inp = self.session.get_inputs()[0]
                out = self.session.get_outputs()[0]
                self.input_name = inp.name
                self.output_name = out.name
                if (
                    len(inp.shape) == 4
                    and isinstance(inp.shape[2], int)
                    and isinstance(inp.shape[3], int)
                ):
                    self.input_size = (inp.shape[2], inp.shape[3])
                self.active_weights_path = weights_path
                self.model_classes = list(NEU_DEFECT_CLASSES)
                self.model_mode = "YOLOv8 (NEU-DET ONNX)"
                self.is_custom_model = True
                self.load_error = None
                return
        except Exception as exc:
            self.onnx_available = False
            self.session = None
            self.load_error = str(exc)

        self.active_weights_path = None
        self.model_classes = []
        self.model_mode = "Demo Mode"
        self.is_custom_model = False

    def get_status(self) -> dict[str, Any]:
        """Return current detector mode and model metadata."""
        return {
            "model_mode": self.model_mode,
            "is_custom_model": self.is_custom_model,
            "onnx_available": self.onnx_available,
            "weights_path": str(self.active_weights_path or BEST_ONNX_PATH),
            "weights_present": self.active_weights_path is not None,
            "model_classes": self.model_classes,
            "load_error": self.load_error,
            "classes": NEU_DEFECT_CLASSES,
        }

    @staticmethod
    def _letterbox(
        image_bgr: np.ndarray, new_shape: tuple[int, int] = (640, 640)
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Resize and pad image to target shape while preserving aspect ratio."""
        h, w = image_bgr.shape[:2]
        new_h, new_w = new_shape
        ratio = min(new_h / h, new_w / w)
        unpad_w = int(round(w * ratio))
        unpad_h = int(round(h * ratio))
        dw = (new_w - unpad_w) / 2.0
        dh = (new_h - unpad_h) / 2.0

        if (w, h) != (unpad_w, unpad_h):
            resized = cv2.resize(
                image_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized = image_bgr

        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, ratio, (left, top)

    def _run_onnx_single_pass(
        self, image_bgr: np.ndarray, conf_threshold: float
    ) -> list[dict[str, Any]]:
        """Run a single YOLOv8 ONNX pass on an image or tile."""
        orig_h, orig_w = image_bgr.shape[:2]
        img_area = float(max(orig_h * orig_w, 1))

        padded, ratio, (pad_x, pad_y) = self._letterbox(image_bgr, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(
            np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        )

        raw_out = self.session.run([self.output_name], {self.input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim == 2 and preds.shape[0] == 4 + len(NEU_DEFECT_CLASSES):
            preds = preds.T  # [10, 8400] -> [8400, 10]

        scores_matrix = preds[:, 4 : 4 + len(NEU_DEFECT_CLASSES)]
        class_ids = np.argmax(scores_matrix, axis=1)
        confidences = scores_matrix[np.arange(len(preds)), class_ids]

        valid_mask = confidences >= conf_threshold
        if not np.any(valid_mask):
            return []

        filtered_boxes = preds[valid_mask, :4]
        filtered_confs = confidences[valid_mask]
        filtered_cls = class_ids[valid_mask]

        cx = filtered_boxes[:, 0]
        cy = filtered_boxes[:, 1]
        bw = filtered_boxes[:, 2]
        bh = filtered_boxes[:, 3]

        x1 = np.clip((cx - bw / 2.0 - pad_x) / ratio, 0.0, float(orig_w))
        y1 = np.clip((cy - bh / 2.0 - pad_y) / ratio, 0.0, float(orig_h))
        x2 = np.clip((cx + bw / 2.0 - pad_x) / ratio, 0.0, float(orig_w))
        y2 = np.clip((cy + bh / 2.0 - pad_y) / ratio, 0.0, float(orig_h))

        nms_boxes = [
            [float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)]
            for bx1, by1, bx2, by2 in zip(x1, y1, x2, y2)
        ]
        nms_scores = [float(c) for c in filtered_confs]

        indices = cv2.dnn.NMSBoxesBatched(
            nms_boxes, nms_scores, filtered_cls.tolist(), conf_threshold, 0.35
        )
        if len(indices) == 0:
            return []

        detections: list[dict[str, Any]] = []
        for idx in np.array(indices).flatten().tolist():
            bx1 = float(x1[idx])
            by1 = float(y1[idx])
            bx2 = float(x2[idx])
            by2 = float(y2[idx])
            if bx2 <= bx1 or by2 <= by1:
                continue

            cls_idx = int(filtered_cls[idx])
            class_name = NEU_DEFECT_CLASSES[cls_idx]
            conf = float(filtered_confs[idx])
            area_ratio = max((bx2 - bx1) * (by2 - by1), 0.0) / img_area

            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(conf, 4),
                    "severity": compute_severity(class_name, conf, area_ratio),
                    "bbox": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    "norm_bbox": [
                        round(bx1 / orig_w, 4),
                        round(by1 / orig_h, 4),
                        round(bx2 / orig_w, 4),
                        round(by2 / orig_h, 4),
                    ],
                }
            )
        return self._deduplicate_same_class_boxes(
            detections, iou_threshold=0.35, ios_threshold=0.70
        )

    def _run_onnx_yolo(
        self, image_bgr: np.ndarray, conf_threshold: float
    ) -> tuple[list[dict[str, Any]], int]:
        """Run YOLOv8 ONNX inference with automatic tiling when width > 350 or height > 350."""
        orig_h, orig_w = image_bgr.shape[:2]
        if orig_w <= 350 and orig_h <= 350:
            return self._run_onnx_single_pass(image_bgr, conf_threshold), 1

        img_area = float(max(orig_h * orig_w, 1))
        tile_w = min(orig_w, max(280, orig_w // 2 + 40)) if orig_w > 350 else orig_w
        tile_h = min(orig_h, max(280, orig_h // 2 + 40)) if orig_h > 350 else orig_h
        stride_x = max(1, int(tile_w * 0.8))
        stride_y = max(1, int(tile_h * 0.8))

        xs = list(range(0, max(1, orig_w - tile_w + 1), stride_x))
        if not xs or xs[-1] + tile_w < orig_w:
            xs.append(max(0, orig_w - tile_w))
        ys = list(range(0, max(1, orig_h - tile_h + 1), stride_y))
        if not ys or ys[-1] + tile_h < orig_h:
            ys.append(max(0, orig_h - tile_h))

        all_dets: list[dict[str, Any]] = []
        tiles_seen: set[tuple[int, int, int, int]] = set()
        for y0 in ys:
            for x0 in xs:
                x1_t = min(orig_w, x0 + tile_w)
                y1_t = min(orig_h, y0 + tile_h)
                key = (x0, y0, x1_t, y1_t)
                if key in tiles_seen:
                    continue
                tiles_seen.add(key)
                crop = image_bgr[y0:y1_t, x0:x1_t]
                for det in self._run_onnx_single_pass(crop, conf_threshold):
                    bx1, by1, bx2, by2 = det["bbox"]
                    gx1 = round(bx1 + x0, 1)
                    gy1 = round(by1 + y0, 1)
                    gx2 = round(bx2 + x0, 1)
                    gy2 = round(by2 + y0, 1)
                    area_ratio = max((gx2 - gx1) * (gy2 - gy1), 0.0) / img_area
                    all_dets.append(
                        {
                            "class_name": det["class_name"],
                            "confidence": det["confidence"],
                            "severity": compute_severity(
                                det["class_name"], det["confidence"], area_ratio
                            ),
                            "bbox": [gx1, gy1, gx2, gy2],
                            "norm_bbox": [
                                round(gx1 / orig_w, 4),
                                round(gy1 / orig_h, 4),
                                round(gx2 / orig_w, 4),
                                round(gy2 / orig_h, 4),
                            ],
                        }
                    )

        # Global full-image pass to preserve broad context
        all_dets.extend(self._run_onnx_single_pass(image_bgr, conf_threshold))
        tiles_used = len(tiles_seen) + 1
        deduped = self._deduplicate_same_class_boxes(
            all_dets, iou_threshold=0.35, ios_threshold=0.70
        )
        return deduped, tiles_used

    @staticmethod
    def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
        """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter = inter_w * inter_h
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    @staticmethod
    def _rect_overlap_area(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> int:
        """Compute pixel overlap area between two integer rectangles."""
        ix1 = max(r1[0], r2[0])
        iy1 = max(r1[1], r2[1])
        ix2 = min(r1[2], r2[2])
        iy2 = min(r1[3], r2[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0
        return (ix2 - ix1) * (iy2 - iy1)

    def _deduplicate_same_class_boxes(
        self,
        detections: list[dict[str, Any]],
        iou_threshold: float = 0.35,
        ios_threshold: float = 0.70,
    ) -> list[dict[str, Any]]:
        """Suppress overlapping or nested same-class boxes using IoU and IoS."""
        ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            c_box = cand["bbox"]
            c_area = max(1.0, (c_box[2] - c_box[0]) * (c_box[3] - c_box[1]))
            suppressed = False
            for prev in kept:
                if prev["class_name"] != cand["class_name"]:
                    continue
                p_box = prev["bbox"]
                if self._compute_iou(c_box, p_box) >= iou_threshold:
                    suppressed = True
                    break
                p_area = max(1.0, (p_box[2] - p_box[0]) * (p_box[3] - p_box[1]))
                ix1 = max(c_box[0], p_box[0])
                iy1 = max(c_box[1], p_box[1])
                ix2 = min(c_box[2], p_box[2])
                iy2 = min(c_box[3], p_box[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / min(c_area, p_area) > ios_threshold:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)
        return kept

    def _apply_nms(
        self, detections: list[dict[str, Any]], iou_threshold: float = 0.30
    ) -> list[dict[str, Any]]:
        """Class-agnostic NMS + containment suppression to remove overlapping boxes."""
        ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            c_box = cand["bbox"]
            c_area = max(1.0, (c_box[2] - c_box[0]) * (c_box[3] - c_box[1]))
            suppressed = False
            for prev in kept:
                p_box = prev["bbox"]
                if self._compute_iou(c_box, p_box) >= iou_threshold:
                    suppressed = True
                    break
                # Suppress small box mostly contained inside a larger box
                ix1 = max(c_box[0], p_box[0])
                iy1 = max(c_box[1], p_box[1])
                ix2 = min(c_box[2], p_box[2])
                iy2 = min(c_box[3], p_box[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / c_area >= 0.65:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)
        return kept

    def _merge_adjacent_same_class_boxes(
        self,
        detections: list[dict[str, Any]],
        img_w: int,
        img_h: int,
    ) -> list[dict[str, Any]]:
        """Merge touching or closely adjacent boxes of the same region class."""
        mergeable_classes = {"patches", "rolled-in_scale", "pitted_surface", "crazing"}
        img_min = float(min(img_w, img_h))
        img_area = float(max(img_w * img_h, 1))

        merged = [dict(d) for d in detections]
        changed = True
        while changed:
            changed = False
            next_list: list[dict[str, Any]] = []
            used = [False] * len(merged)

            for i in range(len(merged)):
                if used[i]:
                    continue
                curr = merged[i]
                if curr["class_name"] not in mergeable_classes:
                    next_list.append(curr)
                    used[i] = True
                    continue

                cx1, cy1, cx2, cy2 = curr["bbox"]
                for j in range(i + 1, len(merged)):
                    if used[j] or merged[j]["class_name"] != curr["class_name"]:
                        continue
                    ox1, oy1, ox2, oy2 = merged[j]["bbox"]

                    gap_x = max(0.0, max(cx1, ox1) - min(cx2, ox2))
                    gap_y = max(0.0, max(cy1, oy1) - min(cy2, oy2))
                    overlap_x = max(0.0, min(cx2, ox2) - max(cx1, ox1))
                    overlap_y = max(0.0, min(cy2, oy2) - max(cy1, oy1))

                    min_w = max(1.0, min(cx2 - cx1, ox2 - ox1))
                    min_h = max(1.0, min(cy2 - cy1, oy2 - oy1))
                    tol_x = max(img_min * 0.04, min_w * 0.30)
                    tol_y = max(img_min * 0.04, min_h * 0.30)

                    # Merge if boxes overlap, or have a small gap with significant alignment on the other axis
                    close_x = gap_x <= tol_x and overlap_y >= 0.30 * min_h
                    close_y = gap_y <= tol_y and overlap_x >= 0.30 * min_w
                    close_diag = gap_x <= img_min * 0.025 and gap_y <= img_min * 0.025

                    if close_x or close_y or close_diag:
                        cx1 = min(cx1, ox1)
                        cy1 = min(cy1, oy1)
                        cx2 = max(cx2, ox2)
                        cy2 = max(cy2, oy2)
                        curr["confidence"] = round(
                            max(curr["confidence"], merged[j]["confidence"]), 4
                        )
                        used[j] = True
                        changed = True

                area_ratio = max((cx2 - cx1) * (cy2 - cy1), 0.0) / img_area
                curr["bbox"] = [round(cx1, 1), round(cy1, 1), round(cx2, 1), round(cy2, 1)]
                curr["norm_bbox"] = [
                    round(cx1 / img_w, 4),
                    round(cy1 / img_h, 4),
                    round(cx2 / img_w, 4),
                    round(cy2 / img_h, 4),
                ]
                curr["severity"] = compute_severity(
                    curr["class_name"], curr["confidence"], area_ratio
                )
                next_list.append(curr)
                used[i] = True
            merged = next_list
        return merged

    def _classify_contour_region(
        self,
        gray_roi: np.ndarray,
        bg_roi: np.ndarray,
        thresh_roi: np.ndarray,
        edges_roi: np.ndarray,
        cnt: np.ndarray,
        w_box: int,
        h_box: int,
        img_w: int,
        img_h: int,
    ) -> tuple[str, float]:
        """Classify a localized surface anomaly into NEU-DET classes (scale & rotation invariant)."""
        img_min = float(min(img_w, img_h))
        img_area = float(max(img_w * img_h, 1))
        box_area = float(max(w_box * h_box, 1))

        anomaly_mask = thresh_roi > 0
        anomaly_pixels = int(np.count_nonzero(anomaly_mask))
        fill_ratio = anomaly_pixels / box_area

        # Oriented bounding box via minAreaRect (rotation-invariant)
        (_, (rw, rh), _) = cv2.minAreaRect(cnt)
        min_dim = float(max(min(rw, rh), 1.0))
        max_dim = float(max(rw, rh))
        oriented_aspect = max_dim / min_dim

        hull = cv2.convexHull(cnt)
        hull_area = float(max(cv2.contourArea(hull), 1.0))
        cnt_area = float(max(cv2.contourArea(cnt), 1.0))
        solidity = cnt_area / hull_area

        edge_density = float(np.count_nonzero(edges_roi)) / box_area

        # Measure intensity and tight bounding box strictly on un-dilated anomaly pixels
        if anomaly_pixels > 0:
            anom_vals = gray_roi[anomaly_mask]
            bg_vals = bg_roi[anomaly_mask]
            anom_mean = float(np.mean(anom_vals))
            anom_std = float(np.std(anom_vals))
            bg_mean = float(np.mean(bg_vals))
            ys, xs = np.nonzero(anomaly_mask)
            tight_w = int(xs.max() - xs.min() + 1)
            tight_h = int(ys.max() - ys.min() + 1)
            tight_area = float(max(tight_w * tight_h, 1))
            tight_fill = anomaly_pixels / tight_area
        else:
            anom_mean = float(np.mean(gray_roi)) if gray_roi.size else 128.0
            anom_std = float(np.std(gray_roi)) if gray_roi.size else 10.0
            bg_mean = 140.0
            tight_area = box_area
            tight_fill = fill_ratio
        contrast_diff = anom_mean - bg_mean
        tight_area_ratio = tight_area / img_area

        # Analyze individual un-dilated connected components inside the ROI
        sub_cnts, _ = cv2.findContours(
            thresh_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        min_sub_px = max(6.0, img_area * 0.00003)
        valid_subs = [c for c in sub_cnts if cv2.contourArea(c) >= min_sub_px]
        num_subs = len(valid_subs)
        sub_areas = [cv2.contourArea(c) for c in valid_subs]
        avg_sub_area_ratio = (
            (float(np.mean(sub_areas)) / img_area)
            if sub_areas
            else (anomaly_pixels / img_area)
        )
        total_sub_area = float(sum(sub_areas)) if sub_areas else 1.0
        max_sub_area = float(max(sub_areas)) if sub_areas else 0.0
        max_sub_area_ratio = max_sub_area / img_area
        dominant_sub_ratio = max_sub_area / max(total_sub_area, 1.0)

        primary_sub_solidity = solidity
        if valid_subs:
            primary_sub = max(valid_subs, key=cv2.contourArea)
            p_hull = cv2.convexHull(primary_sub)
            p_hull_area = float(max(cv2.contourArea(p_hull), 1.0))
            primary_sub_solidity = float(cv2.contourArea(primary_sub)) / p_hull_area

        circularities: list[float] = []
        sub_aspects: list[float] = []
        dimless_pa_ratios: list[float] = []
        for sc in valid_subs:
            sa = max(cv2.contourArea(sc), 1.0)
            sp = max(cv2.arcLength(sc, True), 1.0)
            circularities.append((4.0 * np.pi * sa) / (sp * sp))
            dimless_pa_ratios.append(sp / np.sqrt(sa))
            (_, (srw, srh), _) = cv2.minAreaRect(sc)
            sub_aspects.append(max(srw, srh) / max(min(srw, srh), 1.0))

        mean_circ = float(np.mean(circularities)) if circularities else 0.5
        max_sub_aspect = max(sub_aspects) if sub_aspects else oriented_aspect
        mean_pa_dimless = float(np.mean(dimless_pa_ratios)) if dimless_pa_ratios else 4.0

        # 1. Scratches: elongated linear marks (rotation & scale invariant)
        if (oriented_aspect >= 3.2 or max_sub_aspect >= 4.0) and (min_dim / img_min) <= 0.09:
            ratio_score = max(oriented_aspect, max_sub_aspect)
            conf = min(0.95, 0.70 + min(ratio_score / 35.0, 0.20) + edge_density * 0.15)
            return "scratches", conf

        # 2. Inclusion: isolated, compact, dark, high-solidity blob/oval with no sibling cluster
        if (
            max_sub_area_ratio < 0.008
            and dominant_sub_ratio >= 0.60
            and num_subs <= 3
            and contrast_diff < -25.0
            and primary_sub_solidity >= 0.72
            and max_sub_aspect < 3.0
        ):
            conf = min(
                0.92,
                0.70 + min(abs(contrast_diff) / 140.0, 0.16) + primary_sub_solidity * 0.06,
            )
            return "inclusion", conf

        # 3. Pitted surface: multi-component cluster of small circular dark pits
        if num_subs >= 4 and avg_sub_area_ratio <= 0.00045 and mean_circ >= 0.58:
            conf = min(0.93, 0.68 + min(num_subs / 30.0, 0.15) + mean_circ * 0.10)
            return "pitted_surface", conf

        # 4. Crazing: branching/network thin dark cracks (low tight fill, high dimensionless P/sqrt(A))
        if (
            contrast_diff < -12.0
            and tight_fill < 0.35
            and (mean_pa_dimless >= 5.2 or edge_density >= 0.07)
            and tight_area_ratio >= 0.0045
        ):
            conf = min(0.92, 0.66 + min((mean_pa_dimless - 4.0) / 8.0, 0.22))
            return "crazing", conf

        # 5. Patches: large, smooth, low-edge-density discolored region
        if (
            tight_area_ratio >= 0.015
            and edge_density < 0.030
            and anom_std < 32.0
        ):
            conf = min(0.91, 0.70 + (0.030 - edge_density) * 6.0)
            return "patches", conf

        # 6. Rolled-in scale: multi-flake irregular cluster or rough fragmented dark region
        if num_subs >= 4:
            conf = min(0.91, 0.66 + min(num_subs / 35.0, 0.16) + min(anom_std / 60.0, 0.08))
            return "rolled-in_scale", conf

        if tight_area_ratio >= 0.008 and tight_fill >= 0.35 and num_subs <= 3:
            conf = min(0.91, 0.65 + tight_fill * 0.22)
            return "patches", conf

        # 7. Fallback for smaller isolated pits or rough scale
        if contrast_diff < -25.0 and mean_circ >= 0.62 and tight_area_ratio < 0.0075:
            return "pitted_surface", 0.72
        if contrast_diff < -18.0 and (primary_sub_solidity < 0.65 or anom_std >= 24.0):
            return "rolled-in_scale", 0.70

        return "patches", min(0.84, 0.58 + tight_fill * 0.25)

    def _run_demo_opencv(
        self, image_bgr: np.ndarray, conf_threshold: float
    ) -> list[dict[str, Any]]:
        """OpenCV surface anomaly detector that localizes defects on steel sheets."""
        h, w = image_bgr.shape[:2]
        img_min = float(min(h, w))
        img_area = float(max(h * w, 1))
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Scale background kernel to image size so broad patches don't self-cancel
        bg_k = max(31, int(round(img_min * 0.35)) | 1)
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        bg = cv2.GaussianBlur(gray, (bg_k, bg_k), 0)
        diff = cv2.absdiff(smooth, bg)

        # Threshold cleanly separates true surface anomalies from normal rolling grain
        _, thresh = cv2.threshold(diff, 21, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(smooth, 45, 130)

        # Scale-invariant elliptical clustering kernel
        cluster_k = max(5, int(round(img_min * 0.024)) | 1)
        cluster_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cluster_k, cluster_k)
        )
        mask = cv2.dilate(thresh, cluster_kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cluster_kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        raw_candidates: list[dict[str, Any]] = []
        min_area = img_area * 0.0004
        max_area = img_area * 0.55
        min_dim_px = max(6, int(round(img_min * 0.015)))
        pad = max(2, int(round(img_min * 0.008)))

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < min_dim_px or bh < min_dim_px:
                continue

            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            # Reject faint rolling-grain noise on small regions; allow broad low-contrast patches
            peak_diff = int(np.max(diff[y1:y2, x1:x2]))
            box_area_ratio = float((x2 - x1) * (y2 - y1)) / img_area
            if box_area_ratio < 0.008 and peak_diff < 30:
                continue

            gray_roi = gray[y1:y2, x1:x2]
            bg_roi = bg[y1:y2, x1:x2]
            thresh_roi = thresh[y1:y2, x1:x2]
            edges_roi = edges[y1:y2, x1:x2]

            class_name, conf = self._classify_contour_region(
                gray_roi, bg_roi, thresh_roi, edges_roi, cnt, bw, bh, w, h
            )

            if conf < conf_threshold:
                continue

            area_ratio = float((x2 - x1) * (y2 - y1)) / img_area
            raw_candidates.append(
                {
                    "class_name": class_name,
                    "confidence": round(float(conf), 4),
                    "severity": compute_severity(class_name, conf, area_ratio),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "norm_bbox": [
                        round(x1 / w, 4),
                        round(y1 / h, 4),
                        round(x2 / w, 4),
                        round(y2 / h, 4),
                    ],
                }
            )

        merged = self._merge_adjacent_same_class_boxes(raw_candidates, w, h)
        deduped = self._apply_nms(merged, iou_threshold=0.30)
        return deduped[:15]

    def _draw_annotations(
        self, image_bgr: np.ndarray, detections: list[dict[str, Any]]
    ) -> np.ndarray:
        """Render bounding boxes first, then collision-free, clamped label pills on top."""
        annotated = image_bgr.copy()
        h, w = annotated.shape[:2]
        min_side = min(w, h)
        is_small = min_side <= 300
        thickness = 1 if min_side < 260 else max(2, int(round(min_side / 340)))
        font_scale = 0.34 if is_small else max(0.40, min_side / 1350.0)
        pad_x = 3 if is_small else 4
        pad_y = 2 if is_small else 3

        # Pass 1: Draw all bounding boxes
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            color = CLASS_COLORS_BGR.get(det["class_name"], (11, 158, 245))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Pass 2: Draw compact numbered badges (#1, #2, ...) on top with collision avoidance
        placed_labels: list[tuple[int, int, int, int]] = []
        for idx, det in enumerate(detections, start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            cls_name = det["class_name"]
            color = CLASS_COLORS_BGR.get(cls_name, (11, 158, 245))

            label = f"#{idx}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            lw = min(w, tw + pad_x * 2)
            lh = min(h, th + baseline + pad_y * 2)

            # Candidate positions: top-left, top-right, bottom-left, bottom-right, inside
            raw_candidates: list[tuple[int, int]] = [
                (x1, y1 - lh - 1),
                (x2 - lw, y1 - lh - 1),
                (x1, y2 + 2),
                (x2 - lw, y2 + 2),
                (x1 + 2, y1 + 2),
                (x1 + 2, y2 - lh - 2),
            ]
            # Extra vertical shifts above/below any previously placed colliding pills
            for px1, py1, _px2, py2 in placed_labels:
                raw_candidates.append((x1, py1 - lh - 2))
                raw_candidates.append((x1, py2 + 2))
                raw_candidates.append((px1, py1 - lh - 2))
                raw_candidates.append((px1, py2 + 2))

            best_rect: tuple[int, int, int, int] | None = None
            best_overlap = 10**9
            for cx, cy in raw_candidates:
                lx1 = max(0, min(w - lw, cx))
                ly1 = max(0, min(h - lh, cy))
                rect = (lx1, ly1, lx1 + lw, ly1 + lh)
                overlap = sum(
                    self._rect_overlap_area(rect, prev) for prev in placed_labels
                )
                if overlap == 0:
                    best_rect = rect
                    break
                if overlap < best_overlap:
                    best_overlap = overlap
                    best_rect = rect

            assert best_rect is not None
            lx1, ly1, lx2, ly2 = best_rect
            placed_labels.append(best_rect)

            cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), color, -1)
            cv2.putText(
                annotated,
                label,
                (lx1 + pad_x, ly2 - baseline - pad_y + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (11, 15, 25),
                1,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _load_image_bgr(image_path: Path) -> np.ndarray | None:
        """Load an image as BGR NumPy array, using Pillow for .avif or unsupported formats."""
        if image_path.suffix.lower() != ".avif":
            img = cv2.imread(str(image_path))
            if img is not None:
                return img
        try:
            from PIL import Image

            with Image.open(image_path) as pil_img:
                rgb = np.array(pil_img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    @staticmethod
    def _assess_image_quality(
        image_bgr: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Compute mean HSV saturation, high-saturation ratio, blur score, and glare ratio."""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        mean_saturation = round(float(np.mean(sat)), 2)
        high_sat_ratio = round(float(np.mean(sat > 50)), 4)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        glare_ratio = round(float(np.mean(gray > 245)), 4)
        return mean_saturation, high_sat_ratio, blur_score, glare_ratio

    @staticmethod
    def _preprocess_neu_det(image_bgr: np.ndarray) -> np.ndarray:
        """Convert color/tinted input to grayscale with mild CLAHE, expanded to 3 channels."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
        norm_gray = clahe.apply(gray)
        return cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _detect_steel_surface_roi(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
        """Detect active non-uniform steel ROI by trimming solid outer margins."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        row_uniform = (
            (np.mean(gray > 240, axis=1) >= 0.85)
            | (np.mean(gray < 15, axis=1) >= 0.85)
            | (np.std(gray, axis=1) < 4.0)
        )
        col_uniform = (
            (np.mean(gray > 240, axis=0) >= 0.85)
            | (np.mean(gray < 15, axis=0) >= 0.85)
            | (np.std(gray, axis=0) < 4.0)
        )

        y1 = 0
        while y1 < h and row_uniform[y1]:
            y1 += 1
        y2 = h
        while y2 > y1 and row_uniform[y2 - 1]:
            y2 -= 1
        x1 = 0
        while x1 < w and col_uniform[x1]:
            x1 += 1
        x2 = w
        while x2 > x1 and col_uniform[x2 - 1]:
            x2 -= 1

        if x2 <= x1 or y2 <= y1 or ((x2 - x1) * (y2 - y1)) < 0.40 * (w * h):
            return (0, 0, w, h)
        return (x1, y1, x2, y2)

    @staticmethod
    def _filter_non_steel_detections(
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        roi: tuple[int, int, int, int],
    ) -> tuple[list[dict[str, Any]], int]:
        """Drop boxes outside the active steel ROI or sitting on uniform white/black margins."""
        if not detections:
            return detections, 0

        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        rx1, ry1, rx2, ry2 = roi

        kept: list[dict[str, Any]] = []
        filtered_count = 0
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            box_area = max(1.0, (x2 - x1) * (y2 - y1))
            ix1 = max(x1, float(rx1))
            iy1 = max(y1, float(ry1))
            ix2 = min(x2, float(rx2))
            iy2 = min(y2, float(ry2))
            inside_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if (inside_area / box_area) < 0.50:
                filtered_count += 1
                continue

            patch = gray[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))]
            if patch.size > 0:
                white_ratio = float(np.mean(patch > 240))
                black_ratio = float(np.mean(patch < 15))
                if white_ratio > 0.70 or black_ratio > 0.70:
                    filtered_count += 1
                    continue

            kept.append(det)
        return kept, filtered_count

    def _merge_region_boxes(
        self, detections: list[dict[str, Any]], img_w: int, img_h: int
    ) -> list[dict[str, Any]]:
        """Iteratively merge overlapping/touching same-class boxes for broad region defects."""
        if len(detections) <= 1:
            return detections

        img_area = float(max(img_w * img_h, 1))
        merged = [dict(d) for d in detections]
        changed = True
        while changed:
            changed = False
            next_list: list[dict[str, Any]] = []
            used = [False] * len(merged)

            for i in range(len(merged)):
                if used[i]:
                    continue
                curr = dict(merged[i])
                if curr["class_name"] not in MERGE_CLASSES:
                    next_list.append(curr)
                    used[i] = True
                    continue

                cx1, cy1, cx2, cy2 = curr["bbox"]
                conf = float(curr["confidence"])
                for j in range(i + 1, len(merged)):
                    if used[j] or merged[j]["class_name"] != curr["class_name"]:
                        continue
                    ox1, oy1, ox2, oy2 = merged[j]["bbox"]
                    box_a = [cx1, cy1, cx2, cy2]
                    box_b = [ox1, oy1, ox2, oy2]

                    iou = self._compute_iou(box_a, box_b)
                    inter_w = max(0.0, min(cx2, ox2) - max(cx1, ox1))
                    inter_h = max(0.0, min(cy2, oy2) - max(cy1, oy1))
                    inter = inter_w * inter_h
                    area_a = max(1.0, (cx2 - cx1) * (cy2 - cy1))
                    area_b = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                    ios = inter / min(area_a, area_b)
                    touches_or_overlaps = (
                        max(cx1, ox1) <= min(cx2, ox2)
                        and max(cy1, oy1) <= min(cy2, oy2)
                    )

                    if iou >= 0.08 or ios >= 0.15 or touches_or_overlaps:
                        cx1 = max(0.0, min(cx1, ox1))
                        cy1 = max(0.0, min(cy1, oy1))
                        cx2 = min(float(img_w), max(cx2, ox2))
                        cy2 = min(float(img_h), max(cy2, oy2))
                        conf = max(conf, float(merged[j]["confidence"]))
                        used[j] = True
                        changed = True

                area_ratio = max((cx2 - cx1) * (cy2 - cy1), 0.0) / img_area
                curr["confidence"] = round(conf, 4)
                curr["severity"] = compute_severity(curr["class_name"], conf, area_ratio)
                curr["bbox"] = [round(cx1, 1), round(cy1, 1), round(cx2, 1), round(cy2, 1)]
                curr["norm_bbox"] = [
                    round(cx1 / img_w, 4),
                    round(cy1 / img_h, 4),
                    round(cx2 / img_w, 4),
                    round(cy2 / img_h, 4),
                ]
                next_list.append(curr)
                used[i] = True
            merged = next_list

        merged.sort(key=lambda d: d["confidence"], reverse=True)
        return merged

    def inspect(
        self,
        image_path: Path,
        annotated_output_path: Path,
        conf_threshold: float = 0.18,
        normalize_grayscale: bool = True,
    ) -> dict[str, Any]:
        """Run steel surface defect detection and save the annotated image."""
        image_bgr = self._load_image_bgr(image_path)
        if image_bgr is None:
            raise ValueError(f"Unable to decode image file: {image_path}")

        mean_saturation, high_sat_ratio, blur_score, glare_ratio = (
            self._assess_image_quality(image_bgr)
        )
        roi = self._detect_steel_surface_roi(image_bgr)
        if normalize_grayscale:
            if mean_saturation < 5.0:
                model_input_bgr = image_bgr
                preprocessing_mode = "Raw (already grayscale — CLAHE skipped)"
            else:
                model_input_bgr = self._preprocess_neu_det(image_bgr)
                preprocessing_mode = "Grayscale Normalized (color input)"
        else:
            model_input_bgr = image_bgr
            preprocessing_mode = "Raw RGB"

        start_ns = time.perf_counter_ns()
        if self.is_custom_model and self.session is not None:
            detections, tiles_used = self._run_onnx_yolo(
                model_input_bgr, conf_threshold
            )
        else:
            detections = self._run_demo_opencv(model_input_bgr, conf_threshold)
            tiles_used = 1
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        detections, filtered_margin_boxes = self._filter_non_steel_detections(
            image_bgr, detections, roi
        )
        detections = self._merge_region_boxes(
            detections, image_bgr.shape[1], image_bgr.shape[0]
        )

        annotated_bgr = self._draw_annotations(image_bgr, detections)
        annotated_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_output_path), annotated_bgr)

        _, buffer = cv2.imencode(".png", annotated_bgr)
        annotated_b64 = base64.b64encode(buffer.tobytes()).decode("ascii")

        max_severity = "NONE"
        for det in detections:
            if SEVERITY_RANK.get(det["severity"], 0) > SEVERITY_RANK[max_severity]:
                max_severity = det["severity"]

        top_conf = max((float(d["confidence"]) for d in detections), default=0.0)
        has_confident_defect = bool(detections and top_conf >= max(0.35, conf_threshold))
        review_reason: str | None = None
        if mean_saturation >= 48.0 or high_sat_ratio > 0.08:
            status = "REVIEW REQUIRED"
            review_reason = (
                f"Localized color/rust detected ({high_sat_ratio * 100:.1f}% S>50, mean sat {mean_saturation:.1f}); manual QA check recommended."
            )
        elif blur_score < 20.0:
            status = "REVIEW REQUIRED"
            review_reason = (
                f"Low image sharpness (blur score {blur_score:.1f}) may obscure surface defects."
            )
        elif detections and not has_confident_defect:
            status = "REVIEW REQUIRED"
            review_reason = (
                f"Uncertain detection confidence (max {top_conf * 100:.1f}% < 35%); manual QA check recommended."
            )
        elif glare_ratio > 0.05 and not has_confident_defect:
            status = "REVIEW REQUIRED"
            review_reason = (
                f"Harsh glare/clipped lighting ({glare_ratio * 100:.1f}% pixels > 245); manual QA check recommended."
            )
        elif detections:
            status = "FAIL"
        else:
            status = "PASS"

        return {
            "status": status,
            "review_reason": review_reason,
            "quality_metrics": {
                "mean_saturation": mean_saturation,
                "high_sat_ratio": high_sat_ratio,
                "blur_score": blur_score,
                "glare_ratio": glare_ratio,
                "tiles_used": tiles_used,
                "preprocessing_mode": preprocessing_mode,
                "filtered_margin_boxes": filtered_margin_boxes,
            },
            "max_severity": max_severity,
            "defect_count": len(detections),
            "inference_time_ms": round(elapsed_ms, 2),
            "model_mode": self.model_mode,
            "detections": detections,
            "annotated_image_base64": f"data:image/png;base64,{annotated_b64}",
        }
