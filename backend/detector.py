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
BEST_WEIGHTS_PATH = MODELS_DIR / "best.pt"
FALLBACK_WEIGHTS_PATH = MODELS_DIR / "yolov8n.pt"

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
    """Manages YOLOv8 weight loading, inference, OpenCV fallback, and box rendering."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_mode: str = "Demo Mode"
        self.is_custom_model: bool = False
        self.ultralytics_available: bool = False
        self._load_model()

    def _load_model(self) -> None:
        """Load custom best.pt if present; otherwise activate Demo Mode."""
        try:
            from ultralytics import YOLO  # type: ignore

            self.ultralytics_available = True
            if BEST_WEIGHTS_PATH.exists():
                self.model = YOLO(str(BEST_WEIGHTS_PATH))
                self.model_mode = "Custom YOLOv8 (best.pt)"
                self.is_custom_model = True
                return

            if FALLBACK_WEIGHTS_PATH.exists():
                # Keep yolov8n.pt loaded for runtime readiness, but use NEU-DET
                # OpenCV localization in Demo Mode so steel classes are accurate.
                self.model = YOLO(str(FALLBACK_WEIGHTS_PATH))
        except Exception:
            self.ultralytics_available = False
            self.model = None

        self.model_mode = "Demo Mode"
        self.is_custom_model = False

    def get_status(self) -> dict[str, Any]:
        """Return current detector mode and model metadata."""
        return {
            "model_mode": self.model_mode,
            "is_custom_model": self.is_custom_model,
            "ultralytics_available": self.ultralytics_available,
            "weights_path": str(BEST_WEIGHTS_PATH),
            "weights_present": BEST_WEIGHTS_PATH.exists(),
            "classes": NEU_DEFECT_CLASSES,
        }

    def _map_yolo_class_name(self, raw_name: str, class_idx: int) -> str:
        """Map a YOLOv8 class label to one of the 6 NEU-DET defect classes."""
        normalized = raw_name.strip().lower().replace(" ", "_")
        if normalized in NEU_DEFECT_CLASSES:
            return normalized
        return NEU_DEFECT_CLASSES[class_idx % len(NEU_DEFECT_CLASSES)]

    def _run_custom_yolo(
        self, image_bgr: np.ndarray, conf_threshold: float
    ) -> list[dict[str, Any]]:
        """Run inference using the loaded custom YOLOv8 model."""
        h, w = image_bgr.shape[:2]
        img_area = float(max(h * w, 1))
        results = self.model.predict(
            source=image_bgr, conf=conf_threshold, verbose=False
        )
        detections: list[dict[str, Any]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        names = results[0].names or {}
        if boxes is None:
            return detections

        for box in boxes:
            xyxy = box.xyxy[0].tolist()
            conf = float(box.conf[0].item())
            cls_idx = int(box.cls[0].item())
            raw_name = str(names.get(cls_idx, NEU_DEFECT_CLASSES[cls_idx % 6]))
            class_name = self._map_yolo_class_name(raw_name, cls_idx)

            x1, y1, x2, y2 = [float(v) for v in xyxy]
            area_ratio = max((x2 - x1) * (y2 - y1), 0.0) / img_area
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(conf, 4),
                    "severity": compute_severity(class_name, conf, area_ratio),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "norm_bbox": [
                        round(x1 / w, 4),
                        round(y1 / h, 4),
                        round(x2 / w, 4),
                        round(y2 / h, 4),
                    ],
                }
            )
        return detections

    def _classify_contour_region(
        self,
        gray_roi: np.ndarray,
        edges_roi: np.ndarray,
        w_box: int,
        h_box: int,
        contour_area: float,
    ) -> tuple[str, float]:
        """Heuristically classify a localized surface anomaly into NEU-DET classes."""
        box_area = float(max(w_box * h_box, 1))
        aspect_ratio = max(w_box, h_box) / float(max(min(w_box, h_box), 1))
        solidity = contour_area / box_area
        edge_density = float(np.count_nonzero(edges_roi)) / box_area
        mean_val = float(np.mean(gray_roi)) if gray_roi.size else 128.0
        std_val = float(np.std(gray_roi)) if gray_roi.size else 15.0

        # Elongated linear marks -> scratches
        if aspect_ratio >= 3.2:
            conf = min(0.94, 0.62 + min(aspect_ratio / 20.0, 0.25) + edge_density * 0.2)
            return "scratches", conf

        # Fine crack-network with high edge density and lower solidity -> crazing
        if edge_density >= 0.18 and solidity < 0.55:
            conf = min(0.92, 0.58 + edge_density * 0.85)
            return "crazing", conf

        # Small dense dark/bright spots -> pitted_surface or inclusion
        if box_area < 2800:
            if mean_val < 95 or std_val > 36:
                conf = min(0.91, 0.60 + min(std_val / 90.0, 0.28))
                return "inclusion", conf
            conf = min(0.89, 0.56 + edge_density * 0.65)
            return "pitted_surface", conf

        # High-contrast textured scale -> rolled-in_scale
        if std_val >= 28.0 and edge_density >= 0.08:
            conf = min(0.90, 0.58 + min(std_val / 85.0, 0.28))
            return "rolled-in_scale", conf

        # Broad surface discoloration / oxidation -> patches
        conf = min(0.88, 0.55 + solidity * 0.28)
        return "patches", conf

    def _run_demo_opencv(
        self, image_bgr: np.ndarray, conf_threshold: float
    ) -> list[dict[str, Any]]:
        """OpenCV surface anomaly detector that localizes defects on steel sheets."""
        h, w = image_bgr.shape[:2]
        img_area = float(max(h * w, 1))
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Smooth fine grain slightly, then compare against local background illumination
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        bg = cv2.GaussianBlur(gray, (65, 65), 0)
        diff = cv2.absdiff(smooth, bg)

        # Threshold cleanly separates true surface anomalies from normal rolling grain
        _, thresh = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(smooth, 45, 130)

        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        mask = cv2.dilate(thresh, dilate_kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, dilate_kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        raw_candidates: list[dict[str, Any]] = []
        min_area = max(120.0, img_area * 0.0003)
        max_area = img_area * 0.55

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # Ignore thin border artifacts
            if bw < 10 or bh < 10:
                continue

            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            gray_roi = gray[y1:y2, x1:x2]
            edges_roi = edges[y1:y2, x1:x2]
            class_name, conf = self._classify_contour_region(
                gray_roi, edges_roi, bw, bh, area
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

        # Keep top detections sorted by confidence, limiting clutter
        raw_candidates.sort(key=lambda d: d["confidence"], reverse=True)
        return raw_candidates[:15]

    def _draw_annotations(
        self, image_bgr: np.ndarray, detections: list[dict[str, Any]]
    ) -> np.ndarray:
        """Render industrial bounding boxes and confidence labels onto a copy of the image."""
        annotated = image_bgr.copy()
        h, w = annotated.shape[:2]
        thickness = max(2, int(round(min(w, h) / 320)))
        font_scale = max(0.48, min(w, h) / 1100.0)

        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            cls_name = det["class_name"]
            conf_pct = det["confidence"] * 100.0
            color = CLASS_COLORS_BGR.get(cls_name, (11, 158, 245))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            label = f"{cls_name} {conf_pct:.1f}%"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            label_y1 = max(0, y1 - th - baseline - 8)
            label_y2 = max(th + baseline + 8, y1)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (min(w, x1 + tw + 10), label_y2),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 5, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (11, 15, 25),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def inspect(
        self,
        image_path: Path,
        annotated_output_path: Path,
        conf_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Run steel surface defect detection and save the annotated image."""
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Unable to decode image file: {image_path}")

        start_ns = time.perf_counter_ns()
        if self.is_custom_model and self.model is not None:
            detections = self._run_custom_yolo(image_bgr, conf_threshold)
        else:
            detections = self._run_demo_opencv(image_bgr, conf_threshold)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        annotated_bgr = self._draw_annotations(image_bgr, detections)
        annotated_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_output_path), annotated_bgr)

        _, buffer = cv2.imencode(".png", annotated_bgr)
        annotated_b64 = base64.b64encode(buffer.tobytes()).decode("ascii")

        max_severity = "NONE"
        for det in detections:
            if SEVERITY_RANK.get(det["severity"], 0) > SEVERITY_RANK[max_severity]:
                max_severity = det["severity"]

        status = "PASS" if len(detections) == 0 else "FAIL"

        return {
            "status": status,
            "max_severity": max_severity,
            "defect_count": len(detections),
            "inference_time_ms": round(elapsed_ms, 2),
            "model_mode": self.model_mode,
            "detections": detections,
            "annotated_image_base64": f"data:image/png;base64,{annotated_b64}",
        }
