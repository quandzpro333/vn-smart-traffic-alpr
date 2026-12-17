"""4-corner license plate segmentation detector, perspective warper, and vehicle matcher."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.geometry import (
    crop_bbox,
    enhance_plate_image,
    extract_quad_from_polygon,
    infer_plate_layout,
    warp_plate_perspective,
)
from src.vehicle_tracker import TrackedVehicle


@dataclass
class DetectedPlate:
    """Detected Vietnamese license plate with polygon, 4 corners, and rectified patch."""

    bbox: tuple[float, float, float, float]
    polygon: np.ndarray
    corners_4pt: np.ndarray
    plate_type: str
    confidence: float
    warped_plate: np.ndarray
    raw_crop: np.ndarray
    enhanced_plate: np.ndarray
    vehicle_track_id: int | None = None
    vehicle_class: str | None = None


class PlateSegmentDetector:
    """Detects Vietnamese license plates via YOLO-seg, extracts 4 corners, and warps perspective."""

    def __init__(
        self,
        model_path: str = "weights/plate_seg_best.pt",
        conf: float = 0.35,
        plate_classes: dict[int, str] | None = None,
        warp_size_1line: tuple[int, int] = (320, 96),
        warp_size_2line: tuple[int, int] = (256, 192),
        aspect_ratio_threshold: float = 2.2,
        enable_warp: bool = True,
        enable_enhancement: bool = False,
        min_plate_area: float = 400.0,
        force_2line: bool = False,
        min_aspect_ratio: float = 0.7,
        max_aspect_ratio: float = 6.5,
    ) -> None:
        self.model_path = model_path
        self.conf = float(conf)
        self.plate_classes = dict(plate_classes) if plate_classes is not None else {0: "1line", 1: "2line"}
        self.warp_size_1line = tuple(warp_size_1line)
        self.warp_size_2line = tuple(warp_size_2line)
        self.aspect_ratio_threshold = float(aspect_ratio_threshold)
        self.enable_warp = bool(enable_warp)
        self.enable_enhancement = bool(enable_enhancement)
        self.min_plate_area = float(min_plate_area)
        self.force_2line = bool(force_2line)
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.max_aspect_ratio = float(max_aspect_ratio)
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

    def detect(
        self,
        frame_bgr: np.ndarray,
        enable_warp: bool | None = None,
        enable_enhancement: bool | None = None,
    ) -> list[DetectedPlate]:
        """Detect plates in a BGR image and compute 4-corner rectified crops."""
        self._ensure_model()
        use_warp = self.enable_warp if enable_warp is None else bool(enable_warp)
        use_enhance = self.enable_enhancement if enable_enhancement is None else bool(enable_enhancement)

        results = self._model.predict(frame_bgr, conf=self.conf, verbose=False)
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        masks_xy = res.masks.xy if (getattr(res, "masks", None) is not None and res.masks is not None) else None
        model_names = getattr(res, "names", {}) or {}

        detected: list[DetectedPlate] = []
        for idx, (bbox_arr, conf, cid) in enumerate(zip(boxes_xyxy, confs, cls_ids)):
            x1, y1, x2, y2 = [float(v) for v in bbox_arr]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area = bw * bh
            if area < self.min_plate_area:
                continue
            aspect_ratio = bw / max(bh, 1e-6)
            if not (self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio):
                continue

            bbox = (x1, y1, x2, y2)
            raw_poly = None
            if masks_xy is not None and idx < len(masks_xy) and len(masks_xy[idx]) >= 3:
                raw_poly = np.asarray(masks_xy[idx], dtype=np.float32)

            corners_4pt = extract_quad_from_polygon(raw_poly, bbox=bbox)
            polygon = raw_poly if raw_poly is not None else corners_4pt.copy()

            raw_model_name = str(model_names.get(int(cid), "")).strip()
            known_layout_hints = {"lpd", "lpv", "bsd", "bsv", "1line", "2line", "1-line", "2-line", "one_line", "two_line"}
            if raw_model_name.lower() in known_layout_hints:
                cls_hint: str | None = raw_model_name
            elif raw_model_name and not raw_model_name.isdigit():
                cls_hint = None
            else:
                cls_hint = self.plate_classes.get(int(cid))
            if self.force_2line:
                plate_type = "2line"
            else:
                plate_type = infer_plate_layout(
                    corners_4pt,
                    class_hint=cls_hint,
                    aspect_threshold=self.aspect_ratio_threshold,
                )

            raw_crop = crop_bbox(frame_bgr, bbox)
            if use_warp:
                warped = warp_plate_perspective(
                    frame_bgr,
                    corners_4pt,
                    plate_type=plate_type,
                    size_1line=self.warp_size_1line,
                    size_2line=self.warp_size_2line,
                )
            else:
                warped = raw_crop.copy()

            enhanced = enhance_plate_image(warped) if use_enhance else warped

            detected.append(
                DetectedPlate(
                    bbox=bbox,
                    polygon=polygon,
                    corners_4pt=corners_4pt,
                    plate_type=plate_type,
                    confidence=float(conf),
                    warped_plate=warped,
                    raw_crop=raw_crop,
                    enhanced_plate=enhanced,
                )
            )
        return detected

    @staticmethod
    def match_plates_to_vehicles(
        plates: list[DetectedPlate],
        vehicles: list[TrackedVehicle],
        min_ioa: float = 0.5,
        pad_ratio: float = 0.12,
    ) -> None:
        """Associate each detected plate with the best-matching tracked vehicle by IoA."""
        for plate in plates:
            px1, py1, px2, py2 = plate.bbox
            p_area = max(1e-6, (px2 - px1) * (py2 - py1))

            best_vehicle: TrackedVehicle | None = None
            best_score: tuple[float, float] = (-1.0, float("-inf"))

            for veh in vehicles:
                vx1, vy1, vx2, vy2 = veh.bbox
                ix1 = max(px1, vx1)
                iy1 = max(py1, vy1)
                ix2 = min(px2, vx2)
                iy2 = min(py2, vy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ioa = inter / p_area
                if ioa < min_ioa:
                    continue

                # Higher IoA wins; tie-breaker prefers smaller (tighter) vehicle box
                score = (round(ioa, 4), -veh.area)
                if score > best_score:
                    best_score = score
                    best_vehicle = veh

            if best_vehicle is None and pad_ratio > 0.0:
                for veh in vehicles:
                    vx1, vy1, vx2, vy2 = veh.bbox
                    vw = max(0.0, vx2 - vx1)
                    vh = max(0.0, vy2 - vy1)
                    pad_x = vw * pad_ratio
                    pad_y_top = vh * pad_ratio
                    pad_y_bot = vh * (pad_ratio * 1.5 if veh.class_name == "motorcycle" else pad_ratio)

                    ix1 = max(px1, vx1 - pad_x)
                    iy1 = max(py1, vy1 - pad_y_top)
                    ix2 = min(px2, vx2 + pad_x)
                    iy2 = min(py2, vy2 + pad_y_bot)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    ioa = inter / p_area
                    if ioa < min_ioa:
                        continue

                    score = (round(ioa, 4), -veh.area)
                    if score > best_score:
                        best_score = score
                        best_vehicle = veh

            if best_vehicle is not None:
                plate.vehicle_track_id = best_vehicle.track_id
                plate.vehicle_class = best_vehicle.class_name
