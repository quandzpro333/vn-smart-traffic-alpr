"""Vehicle detection and ByteTrack multi-object tracking wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class TrackedVehicle:
    """Single tracked vehicle bounding box and identity."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), float(y2))

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class VehicleTracker:
    """Tracks traffic vehicles across video frames using Ultralytics YOLO + ByteTrack."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf: float = 0.35,
        classes: dict[int, str] | None = None,
        tracker: str = "botsort.yaml",
        agnostic_nms: bool = True,
    ) -> None:
        self.model_path = model_path
        self.conf = float(conf)
        self.classes = dict(classes) if classes is not None else dict(DEFAULT_VEHICLE_CLASSES)
        self.tracker = tracker
        self.agnostic_nms = bool(agnostic_nms)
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

    def reset(self) -> None:
        """Reset internal ByteTrack tracker state between independent videos."""
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    def track_frame(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        """Run vehicle detection + ByteTrack tracking on a single BGR frame."""
        self._ensure_model()
        target_cls = sorted(self.classes.keys())
        results = self._model.track(
            frame_bgr,
            persist=True,
            conf=self.conf,
            classes=target_cls,
            tracker=self.tracker,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0 or res.boxes.id is None:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        track_ids = res.boxes.id.cpu().numpy().astype(int)

        tracked: list[TrackedVehicle] = []
        for bbox, conf, cid, tid in zip(boxes_xyxy, confs, cls_ids, track_ids):
            x1, y1, x2, y2 = [float(v) for v in bbox]
            tracked.append(
                TrackedVehicle(
                    track_id=int(tid),
                    class_id=int(cid),
                    class_name=self.classes.get(int(cid), f"class_{int(cid)}"),
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return tracked
