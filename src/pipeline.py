"""End-to-end Smart Traffic ALPR Pipeline (Option 4: 4-corner warp + Pack 3A: counting & voting)."""

from __future__ import annotations

import shutil
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.counter import LineCrossingCounter
from src.geometry import compute_sharpness
from src.ocr import BasePlateOCR, OCRResult, create_ocr_backend
from src.plate_detector import DetectedPlate, PlateSegmentDetector
from src.plate_registry import (
    PlateIdentityRegistry,
    compute_tracked_counts,
    consolidate_plate_records,
)
from src.vehicle_tracker import TrackedVehicle, VehicleTracker
from src.voting import PlateObservation, TrackPlateSummary, TrackPlateVoter

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class ImagePlateRecord:
    """Single detected plate result for static image inspection."""

    plate_type: str
    plate_conf: float
    corners_4pt: np.ndarray
    raw_crop: np.ndarray
    warped_plate: np.ndarray
    enhanced_plate: np.ndarray
    ocr: OCRResult
    sharpness: float


@dataclass
class ImageAnalysisResult:
    """Annotated image and per-plate records for static image testing."""

    annotated_bgr: np.ndarray
    plates: list[ImagePlateRecord]
    latency_ms: float


@dataclass
class VideoAnalysisResult:
    """Outputs and summary metrics produced by processing a traffic video."""

    output_video_path: str
    csv_path: str
    crops_dir: str
    total_frames: int
    fps: float
    processing_fps: float
    totals: dict[str, int]
    vehicle_records: list[dict]
    video_codec: str = "unknown"
    is_h264: bool = False
    recognized_records: list[dict] = field(default_factory=list)
    unrecognized_records: list[dict] = field(default_factory=list)
    frame_stride: int = 1
    tracked_counts: dict[str, int] = field(default_factory=dict)


def _transcode_to_h264(video_path: Path) -> bool:
    """Transcode an OpenCV output video to browser-compatible H.264 if ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    if not ffmpeg_bin:
        return False

    tmp_out = video_path.with_suffix(".h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        if tmp_out.exists() and tmp_out.stat().st_size > 0:
            tmp_out.replace(video_path)
            return True
    except Exception:
        pass
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
    return False


def _draw_image_annotations(
    image_bgr: np.ndarray,
    plates: list[DetectedPlate],
    ocr_results: list[OCRResult],
) -> np.ndarray:
    canvas = image_bgr.copy()
    if cv2 is None:
        return canvas

    for plate, ocr_res in zip(plates, ocr_results):
        pts = plate.corners_4pt.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
        for corner in plate.corners_4pt:
            cv2.circle(canvas, (int(round(corner[0])), int(round(corner[1]))), 4, (0, 140, 255), -1)

        label = ocr_res.formatted_text or ocr_res.raw_text or "?"
        text = f"{label} ({plate.plate_type}, {ocr_res.confidence:.2f})"
        x1, y1 = int(round(plate.bbox[0])), max(20, int(round(plate.bbox[1])) - 8)
        cv2.rectangle(canvas, (x1, y1 - 22), (x1 + max(140, len(text) * 10), y1 + 4), (0, 180, 0), -1)
        cv2.putText(canvas, text, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return canvas


def _draw_video_overlay(
    frame_bgr: np.ndarray,
    vehicles: list[TrackedVehicle],
    plates: list[DetectedPlate],
    voter: TrackPlateVoter,
    counter: LineCrossingCounter,
    registry: PlateIdentityRegistry | None = None,
    min_votes: int = 2,
    roi_y_range: tuple[float, float] = (0.0, 1.0),
    draw_hud: bool = False,
    draw_line: bool = True,
    display_id_map: dict[int, int] | None = None,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    if cv2 is None:
        return canvas

    h, w = canvas.shape[:2]
    roi_min, roi_max = float(roi_y_range[0]), float(roi_y_range[1])
    if roi_min > 0.02 or roi_max < 0.98:
        for y_ratio in (roi_min, roi_max):
            ry = int(round(max(0.0, min(1.0, y_ratio)) * h))
            for x_start in range(0, w, 24):
                x_end = min(w, x_start + 12)
                cv2.line(canvas, (x_start, ry), (x_end, ry), (255, 220, 0), 1)
        label_y = max(18, int(round(roi_min * h)) - 6)
        cv2.putText(canvas, "Vung doc bien (ROI)", (14, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 1)

    if draw_line:
        p1 = (int(round(counter.p1[0])), int(round(counter.p1[1])))
        p2 = (int(round(counter.p2[0])), int(round(counter.p2[1])))
        cv2.line(canvas, p1, p2, (0, 255, 255), 2)

    # Draw tracked vehicles & locked plates
    for veh in vehicles:
        x1, y1, x2, y2 = [int(round(v)) for v in veh.bbox]
        summary = voter.resolve(veh.track_id)
        is_confirmed = bool(
            summary is not None
            and summary.is_valid
            and summary.votes >= min_votes
        )
        if is_confirmed and summary is not None:
            uid = registry.assign(summary.clean_plate) if registry is not None else f"#{veh.track_id}"
            tag = f"{uid} | {summary.locked_plate}"
            color = (0, 220, 120)
        else:
            disp_id = (
                display_id_map.get(veh.track_id, veh.track_id)
                if display_id_map is not None
                else veh.track_id
            )
            tag = f"#{disp_id} {veh.class_name}"
            color = (255, 170, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(canvas, (x1, max(0, y1 - 22)), (x1 + max(140, len(tag) * 9), y1), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 2)

    # Draw 4-corner plate polygons
    for plate in plates:
        pts = plate.corners_4pt.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for corner in plate.corners_4pt:
            cv2.circle(canvas, (int(round(corner[0])), int(round(corner[1]))), 3, (0, 0, 255), -1)

    if draw_hud:
        totals = counter.get_totals()
        hud_lines = [
            f"Tong luot: {totals['total']} (IN:{totals['in']} / OUT:{totals['out']})",
            f"Xe may: {totals.get('motorcycle', 0)} | O to: {totals.get('car', 0)} | Bus: {totals.get('bus', 0)} | Tai: {totals.get('truck', 0)}",
        ]
        cv2.rectangle(canvas, (10, 10), (470, 68), (20, 20, 20), -1)
        cv2.putText(canvas, hud_lines[0], (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(canvas, hud_lines[1], (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return canvas


class SmartTrafficALPRPipeline:
    """Orchestrates vehicle tracking, 4-corner plate rectification, OCR, voting, and counting."""

    def __init__(self, config: dict, ocr_backend: str | None = None) -> None:
        self.config = config
        models_cfg = config.get("models", {})
        det_cfg = config.get("detection", {})
        geo_cfg = config.get("geometry", {})
        vote_cfg = config.get("voting", {})

        self.vehicle_tracker = VehicleTracker(
            model_path=models_cfg.get("vehicle_model", "yolo11n.pt"),
            conf=float(det_cfg.get("vehicle_conf", 0.35)),
            classes=det_cfg.get("vehicle_classes"),
            tracker=models_cfg.get("tracker", "botsort.yaml"),
        )
        self.plate_detector = PlateSegmentDetector(
            model_path=models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt"),
            conf=float(det_cfg.get("plate_conf", 0.35)),
            plate_classes=det_cfg.get("plate_classes"),
            warp_size_1line=tuple(geo_cfg.get("warp_size_1line", [320, 96])),
            warp_size_2line=tuple(geo_cfg.get("warp_size_2line", [256, 192])),
            aspect_ratio_threshold=float(geo_cfg.get("aspect_ratio_threshold", 2.2)),
            enable_warp=bool(geo_cfg.get("enable_perspective_warp", True)),
            enable_enhancement=bool(geo_cfg.get("enable_enhancement", False)),
            min_plate_area=float(vote_cfg.get("min_plate_area", 400)),
            force_2line=bool(geo_cfg.get("force_2line", False)),
        )
        selected_backend = ocr_backend or models_cfg.get("ocr_backend", "yolo_char")
        self.ocr: BasePlateOCR = create_ocr_backend(selected_backend, config)

    def update_runtime_params(
        self,
        vehicle_conf: float | None = None,
        plate_conf: float | None = None,
        char_conf: float | None = None,
        enable_warp: bool | None = None,
        enable_enhancement: bool | None = None,
        force_2line: bool | None = None,
    ) -> None:
        """Update inference thresholds and geometry flags without reloading model weights."""
        if vehicle_conf is not None:
            self.vehicle_tracker.conf = float(vehicle_conf)
        if plate_conf is not None:
            self.plate_detector.conf = float(plate_conf)
        if char_conf is not None and hasattr(self.ocr, "conf"):
            self.ocr.conf = float(char_conf)
        if enable_warp is not None:
            self.plate_detector.enable_warp = bool(enable_warp)
        if enable_enhancement is not None:
            self.plate_detector.enable_enhancement = bool(enable_enhancement)
        if force_2line is not None:
            self.plate_detector.force_2line = bool(force_2line)

    def process_image(
        self,
        image_bgr: np.ndarray,
        enable_warp: bool | None = None,
        enable_enhancement: bool | None = None,
        apply_vn_rules: bool = True,
    ) -> ImageAnalysisResult:
        """Analyze a single image with 4-corner perspective rectification and OCR."""
        t0 = time.perf_counter()
        plates = self.plate_detector.detect(
            image_bgr,
            enable_warp=enable_warp,
            enable_enhancement=enable_enhancement,
        )

        records: list[ImagePlateRecord] = []
        ocr_results: list[OCRResult] = []
        for plate in plates:
            ocr_res = self.ocr.read_plate(
                plate.enhanced_plate,
                plate_type=plate.plate_type,
                apply_vn_rules=apply_vn_rules,
            )
            ocr_results.append(ocr_res)
            records.append(
                ImagePlateRecord(
                    plate_type=plate.plate_type,
                    plate_conf=plate.confidence,
                    corners_4pt=plate.corners_4pt,
                    raw_crop=plate.raw_crop,
                    warped_plate=plate.warped_plate,
                    enhanced_plate=plate.enhanced_plate,
                    ocr=ocr_res,
                    sharpness=compute_sharpness(plate.warped_plate),
                )
            )

        annotated = _draw_image_annotations(image_bgr, plates, ocr_results)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ImageAnalysisResult(annotated_bgr=annotated, plates=records, latency_ms=latency_ms)

    def process_video(
        self,
        video_path: str,
        output_video_path: str,
        crops_dir: str,
        csv_path: str,
        line_y_ratio: float | None = None,
        max_frames: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        frame_stride: int | None = None,
        min_sharpness: float | None = None,
        min_ocr_conf: float | None = None,
        roi_y_range: tuple[float, float] | None = None,
        invert_direction: bool | None = None,
        draw_hud: bool = False,
        draw_line: bool = True,
        min_track_hits: int | None = None,
        min_vehicle_area_ratio: float | None = None,
    ) -> VideoAnalysisResult:
        """Process a traffic video: track vehicles, detect & rectify plates, and vote across frames."""
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required to process videos.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở file video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        cnt_cfg = self.config.get("counting", {})
        vote_cfg = self.config.get("voting", {})

        y_ratio = float(line_y_ratio if line_y_ratio is not None else cnt_cfg.get("line_y_ratio", 0.62))
        x1_ratio = float(cnt_cfg.get("line_x1_ratio", 0.05))
        x2_ratio = float(cnt_cfg.get("line_x2_ratio", 0.95))
        use_invert = bool(invert_direction if invert_direction is not None else cnt_cfg.get("invert_direction", False))
        stride = max(1, int(frame_stride if frame_stride is not None else cnt_cfg.get("frame_stride", 1)))
        raw_min_hits = int(min_track_hits if min_track_hits is not None else cnt_cfg.get("min_track_hits", 5))
        use_area_ratio = float(
            min_vehicle_area_ratio
            if min_vehicle_area_ratio is not None
            else cnt_cfg.get("min_vehicle_area_ratio", 0.006)
        )
        effective_min_hits = max(2, int(round(raw_min_hits / stride))) if raw_min_hits > 1 else 1
        min_veh_area = float(width * height) * max(0.0, use_area_ratio)
        use_min_sharp = float(min_sharpness if min_sharpness is not None else vote_cfg.get("min_sharpness", 0.0))
        use_min_ocr_conf = float(min_ocr_conf if min_ocr_conf is not None else vote_cfg.get("min_ocr_conf", 0.0))

        if roi_y_range is not None:
            roi_y_min = max(0.0, min(1.0, float(roi_y_range[0])))
            roi_y_max = max(roi_y_min, min(1.0, float(roi_y_range[1])))
        else:
            roi_y_min = max(0.0, min(1.0, float(cnt_cfg.get("roi_y_min", 0.0))))
            roi_y_max = max(roi_y_min, min(1.0, float(cnt_cfg.get("roi_y_max", 1.0))))

        min_votes = int(vote_cfg.get("min_votes", 2))
        counter = LineCrossingCounter(
            p1=(width * x1_ratio, height * y_ratio),
            p2=(width * x2_ratio, height * y_ratio),
            invert_direction=use_invert,
        )
        voter = TrackPlateVoter(
            min_votes=min_votes,
            valid_bonus=float(vote_cfg.get("valid_bonus", 1.5)),
            invalid_weight=float(vote_cfg.get("invalid_weight", 0.5)),
        )
        live_registry = PlateIdentityRegistry()
        display_id_map: dict[int, int] = {}
        lock_skip_votes = int(vote_cfg.get("lock_skip_votes", 5))
        lock_skip_conf = float(vote_cfg.get("lock_skip_conf", 0.80))

        effective_total = (
            min(total_frames_est, max_frames)
            if (max_frames is not None and max_frames > 0 and total_frames_est > 0)
            else (max_frames or total_frames_est)
        )

        out_path = Path(output_video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crops_path = Path(crops_dir)
        crops_path.mkdir(parents=True, exist_ok=True)
        csv_out = Path(csv_path)
        csv_out.parent.mkdir(parents=True, exist_ok=True)

        writer = None
        used_fourcc = "unknown"
        for fourcc_str in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            candidate = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if candidate.isOpened():
                writer = candidate
                used_fourcc = fourcc_str
                break
            candidate.release()
        if writer is None:
            cap.release()
            raise RuntimeError("Không thể khởi tạo VideoWriter để xuất video đầu ra.")

        tracker = VehicleTracker(
            model_path=self.vehicle_tracker.model_path,
            conf=self.vehicle_tracker.conf,
            classes=self.vehicle_tracker.classes,
            tracker=self.vehicle_tracker.tracker,
            agnostic_nms=self.vehicle_tracker.agnostic_nms,
        )
        vehicle_meta: dict[int, dict] = {}
        last_vehicles: list[TrackedVehicle] = []
        last_plates: list[DetectedPlate] = []
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                timestamp_sec = frame_idx / fps
                if frame_idx % stride == 0:
                    vehicles = tracker.track_frame(frame)
                    for veh in vehicles:
                        if veh.track_id not in display_id_map:
                            display_id_map[veh.track_id] = len(display_id_map) + 1
                        meta = vehicle_meta.setdefault(
                            veh.track_id,
                            {
                                "track_id": veh.track_id,
                                "class_name": veh.class_name,
                                "class_counts": Counter(),
                                "hits": 0,
                                "max_area": 0.0,
                                "direction": "-",
                                "crossed_at_sec": None,
                                "first_seen_sec": round(timestamp_sec, 2),
                            },
                        )
                        meta["hits"] += 1
                        meta["class_counts"][veh.class_name] += 1
                        meta["class_name"] = meta["class_counts"].most_common(1)[0][0]
                        meta["max_area"] = max(meta["max_area"], float(veh.area))
                        direction = counter.update(
                            track_id=veh.track_id,
                            class_name=meta["class_name"],
                            point=veh.bottom_center,
                            frame_idx=frame_idx,
                            timestamp_sec=timestamp_sec,
                        )
                        if direction is not None:
                            meta["direction"] = direction
                            meta["crossed_at_sec"] = round(timestamp_sec, 2)

                    if vehicles:
                        raw_plates = self.plate_detector.detect(frame)
                        roi_top = roi_y_min * height
                        roi_bot = roi_y_max * height
                        plates = [
                            p for p in raw_plates
                            if roi_top <= 0.5 * (p.bbox[1] + p.bbox[3]) <= roi_bot
                        ]
                        self.plate_detector.match_plates_to_vehicles(plates, vehicles)
                    else:
                        plates = []

                    for plate in plates:
                        if plate.vehicle_track_id is None:
                            continue
                        if voter.should_skip_ocr(
                            plate.vehicle_track_id,
                            lock_votes=lock_skip_votes,
                            min_conf=lock_skip_conf,
                        ):
                            continue
                        sharpness = compute_sharpness(plate.warped_plate)
                        if use_min_sharp > 0.0 and sharpness < use_min_sharp:
                            continue

                        ocr_res = self.ocr.read_plate(
                            plate.enhanced_plate,
                            plate_type=plate.plate_type,
                            vehicle_class=plate.vehicle_class,
                        )
                        if (
                            not ocr_res.clean_text
                            or len(ocr_res.clean_text) < 6
                            or ocr_res.confidence < use_min_ocr_conf
                        ):
                            continue

                        obs = PlateObservation(
                            clean_text=ocr_res.clean_text,
                            formatted_text=ocr_res.formatted_text,
                            confidence=ocr_res.confidence,
                            sharpness=sharpness,
                            is_valid=ocr_res.is_valid,
                            frame_idx=frame_idx,
                            plate_type=plate.plate_type,
                            vehicle_class=plate.vehicle_class,
                        )
                        voter.update(plate.vehicle_track_id, obs, warped_crop=plate.warped_plate)
                        summary = voter.resolve(plate.vehicle_track_id)
                        if (
                            summary is not None
                            and summary.is_valid
                            and summary.votes >= min_votes
                            and summary.confidence >= 0.65
                        ):
                            live_registry.assign(summary.clean_plate)

                    last_vehicles = vehicles
                    last_plates = plates
                else:
                    vehicles = last_vehicles
                    plates = last_plates

                annotated = _draw_video_overlay(
                    frame,
                    vehicles,
                    plates,
                    voter,
                    counter,
                    registry=live_registry,
                    min_votes=min_votes,
                    roi_y_range=(roi_y_min, roi_y_max),
                    draw_hud=draw_hud,
                    draw_line=draw_line,
                    display_id_map=display_id_map,
                )
                writer.write(annotated)

                frame_idx += 1
                if progress_callback is not None and effective_total > 0:
                    progress_callback(min(frame_idx, effective_total), effective_total)
        finally:
            cap.release()
            writer.release()

        is_h264 = used_fourcc == "avc1"
        final_codec = used_fourcc
        if not is_h264 and out_path.exists():
            if _transcode_to_h264(out_path):
                is_h264 = True
                final_codec = "h264"

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        summaries: dict[int, TrackPlateSummary] = voter.get_all_summaries()

        records: list[dict] = []
        for tid in sorted(vehicle_meta.keys()):
            meta = vehicle_meta[tid]
            summary = summaries.get(tid)
            crop_file = ""
            if summary is not None and summary.best_crop is not None:
                crop_target = crops_path / f"track_{tid}.jpg"
                cv2.imwrite(str(crop_target), summary.best_crop)
                crop_file = str(crop_target)

            records.append(
                {
                    "track_id": tid,
                    "vehicle_type": meta["class_name"],
                    "direction": meta["direction"],
                    "crossed_at_sec": meta["crossed_at_sec"],
                    "first_seen_sec": meta["first_seen_sec"],
                    "plate_text": summary.locked_plate if summary else "",
                    "clean_plate": summary.clean_plate if summary else "",
                    "is_valid_vn": summary.is_valid if summary else False,
                    "votes": summary.votes if summary else 0,
                    "confidence": round(summary.confidence, 3) if summary else 0.0,
                    "sharpness": round(summary.best_sharpness, 1) if summary else 0.0,
                    "hits": int(meta["hits"]),
                    "max_area": round(float(meta["max_area"]), 1),
                    "crop_path": crop_file,
                }
            )

        totals = counter.get_totals()
        final_registry = PlateIdentityRegistry()
        recognized_records, unrecognized_records = consolidate_plate_records(
            raw_records=records,
            registry=final_registry,
            min_votes=min_votes,
            min_track_hits=effective_min_hits,
            min_vehicle_area=min_veh_area,
        )

        tracked_counts = compute_tracked_counts(recognized_records, unrecognized_records)

        export_rows = recognized_records if recognized_records else records
        pd.DataFrame(export_rows).to_csv(csv_out, index=False, encoding="utf-8-sig")

        return VideoAnalysisResult(
            output_video_path=str(out_path),
            csv_path=str(csv_out),
            crops_dir=str(crops_path),
            total_frames=frame_idx,
            fps=fps,
            processing_fps=frame_idx / elapsed,
            totals=totals,
            vehicle_records=records,
            video_codec=final_codec,
            is_h264=is_h264,
            recognized_records=recognized_records,
            unrecognized_records=unrecognized_records,
            frame_stride=stride,
            tracked_counts=tracked_counts,
        )
