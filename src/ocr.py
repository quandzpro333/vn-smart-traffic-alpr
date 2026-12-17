"""OCR backends for rectified Vietnamese license plates (YOLO-Char and Fast-Plate-OCR)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from src.char_sorter import CharDetection, sort_characters_vn
from src.vn_plate_rules import is_valid_vn_plate_format, normalize_vn_plate


@dataclass
class OCRResult:
    """Output of recognizing text from a cropped/warped license plate image."""

    raw_text: str
    clean_text: str
    formatted_text: str
    is_valid: bool
    category: str
    confidence: float
    top_line: str = ""
    bottom_line: str = ""
    char_detections: list[CharDetection] = field(default_factory=list)


class BasePlateOCR(ABC):
    """Abstract interface for license plate OCR backends."""

    @abstractmethod
    def read_plate(
        self,
        plate_img: np.ndarray,
        plate_type: str | None = None,
        vehicle_class: str | None = None,
        apply_vn_rules: bool = True,
    ) -> OCRResult:
        """Recognize license plate text from an image patch."""


class YOLOCharacterOCR(BasePlateOCR):
    """Two-stage YOLO character detector + spatial 2-line sorter + VN regex validator."""

    def __init__(self, model_path: str = "weights/char_det_best.pt", conf: float = 0.35) -> None:
        self.model_path = model_path
        self.conf = float(conf)
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Thư viện 'ultralytics' chưa được cài đặt. Hãy chạy: pip install -r requirements.txt"
            ) from exc
        self._model = YOLO(self.model_path)

    def read_plate(
        self,
        plate_img: np.ndarray,
        plate_type: str | None = None,
        vehicle_class: str | None = None,
        apply_vn_rules: bool = True,
    ) -> OCRResult:
        self._ensure_model()
        results = self._model.predict(plate_img, conf=self.conf, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return OCRResult("", "", "", False, "unknown", 0.0)

        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        names = getattr(res, "names", {}) or {}

        char_dets: list[CharDetection] = []
        for bbox_arr, conf, cid in zip(boxes, confs, cls_ids):
            label = str(names.get(int(cid), str(cid))).strip().upper()
            clean_lbl = re.sub(r"[^A-Z0-9]", "", label)
            if len(clean_lbl) != 1:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox_arr]
            char_dets.append(CharDetection(label=clean_lbl, confidence=float(conf), bbox=(x1, y1, x2, y2)))

        raw_text, top_line, bottom_line, mean_conf = sort_characters_vn(char_dets, plate_type=plate_type)

        if apply_vn_rules:
            norm = normalize_vn_plate(
                raw_text,
                plate_type=plate_type,
                top_line=top_line,
                bottom_line=bottom_line,
                vehicle_class=vehicle_class,
            )
            return OCRResult(
                raw_text=raw_text,
                clean_text=norm.clean_text,
                formatted_text=norm.formatted_text,
                is_valid=norm.is_valid,
                category=norm.category,
                confidence=mean_conf,
                top_line=top_line,
                bottom_line=bottom_line,
                char_detections=char_dets,
            )

        clean_raw = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        return OCRResult(
            raw_text=raw_text,
            clean_text=clean_raw,
            formatted_text=clean_raw,
            is_valid=is_valid_vn_plate_format(raw_text),
            category="raw",
            confidence=mean_conf,
            top_line=top_line,
            bottom_line=bottom_line,
            char_detections=char_dets,
        )


class FastPlateOCRBackend(BasePlateOCR):
    """Optional lightweight ONNX OCR backend using `fast-plate-ocr`."""

    def __init__(self, model_name: str = "cct-s-v2-global-model") -> None:
        self.model_name = model_name
        self._recognizer = None

    def _ensure_model(self) -> None:
        if self._recognizer is not None:
            return
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Thư viện 'fast-plate-ocr' chưa được cài đặt. Hãy chạy: pip install fast-plate-ocr onnxruntime"
            ) from exc
        self._recognizer = LicensePlateRecognizer(self.model_name)

    def read_plate(
        self,
        plate_img: np.ndarray,
        plate_type: str | None = None,
        vehicle_class: str | None = None,
        apply_vn_rules: bool = True,
    ) -> OCRResult:
        self._ensure_model()
        preds = self._recognizer.run(plate_img)
        if isinstance(preds, list):
            raw_text = str(preds[0]) if preds else ""
        else:
            raw_text = str(preds)
        raw_text = raw_text.replace("_", "").strip().upper()

        if apply_vn_rules:
            norm = normalize_vn_plate(raw_text, plate_type=plate_type, vehicle_class=vehicle_class)
            return OCRResult(
                raw_text=raw_text,
                clean_text=norm.clean_text,
                formatted_text=norm.formatted_text,
                is_valid=norm.is_valid,
                category=norm.category,
                confidence=0.85 if norm.is_valid else 0.5,
            )

        clean_raw = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        return OCRResult(
            raw_text=raw_text,
            clean_text=clean_raw,
            formatted_text=clean_raw,
            is_valid=is_valid_vn_plate_format(raw_text),
            category="raw",
            confidence=0.75 if raw_text else 0.0,
        )


def create_ocr_backend(backend_name: str, config: dict) -> BasePlateOCR:
    """Factory creating the configured OCR backend."""
    models_cfg = config.get("models", {})
    det_cfg = config.get("detection", {})

    if backend_name == "fast_plate_ocr":
        return FastPlateOCRBackend(
            model_name=models_cfg.get("fast_plate_ocr_model", "cct-s-v2-global-model")
        )
    if backend_name == "yolo_char":
        return YOLOCharacterOCR(
            model_path=models_cfg.get("char_det_model", "weights/char_det_best.pt"),
            conf=float(det_cfg.get("char_conf", 0.35)),
        )
    raise ValueError(f"Unknown OCR backend: {backend_name}")
