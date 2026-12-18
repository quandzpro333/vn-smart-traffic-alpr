"""Unit tests for core ALPR geometry, VN plate rules, sorting, voting, counting, and notebooks."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.char_sorter import CharDetection, sort_characters_vn
from src.counter import LineCrossingCounter
from src.geometry import (
    approximate_quad_numpy,
    compute_sharpness,
    extract_quad_from_polygon,
    infer_plate_layout,
    order_quad_points,
)
from src.metrics import compute_cer, evaluate_predictions, format_ablation_markdown, levenshtein_distance
from src.ocr import YOLOCharacterOCR
from src.plate_detector import DetectedPlate, PlateSegmentDetector
from src.plate_registry import (
    PlateIdentityRegistry,
    compute_tracked_counts,
    consolidate_plate_records,
)
from src.vehicle_tracker import TrackedVehicle, VehicleTracker
from src.vn_plate_rules import TO_LETTER, is_valid_vn_plate_format, is_valid_vn_province, normalize_vn_plate
from src.voting import PlateObservation, TrackPlateVoter


def test_order_quad_points_and_approximate_quad():
    # Shuffled trapezoidal quad
    pts = np.array([[220, 140], [20, 10], [30, 150], [210, 20]], dtype=np.float32)
    ordered = order_quad_points(pts)
    assert np.allclose(ordered[0], [20, 10])    # TL
    assert np.allclose(ordered[1], [210, 20])   # TR
    assert np.allclose(ordered[2], [220, 140])  # BR
    assert np.allclose(ordered[3], [30, 150])   # BL

    # 8-point polygon approximating a tilted plate
    poly = np.array(
        [[10, 20], [110, 15], [210, 10], [215, 65], [220, 120], [120, 125], [20, 130], [15, 75]],
        dtype=np.float32,
    )
    quad = approximate_quad_numpy(poly)
    assert quad.shape == (4, 2)
    assert np.allclose(quad[0], [10, 20])
    assert np.allclose(quad[1], [210, 10])
    assert np.allclose(quad[2], [220, 120])
    assert np.allclose(quad[3], [20, 130])

    fallback_quad = extract_quad_from_polygon(None, bbox=(10, 20, 110, 70))
    assert fallback_quad.shape == (4, 2)
    assert np.allclose(fallback_quad[0], [10, 20])
    assert np.allclose(fallback_quad[2], [110, 70])


def test_infer_plate_layout_and_sharpness():
    wide_quad = np.array([[0, 0], [300, 0], [300, 80], [0, 80]], dtype=np.float32)
    square_quad = np.array([[0, 0], [160, 0], [160, 120], [0, 120]], dtype=np.float32)

    assert infer_plate_layout(wide_quad) == "1line"
    assert infer_plate_layout(square_quad) == "2line"
    assert infer_plate_layout(square_quad, class_hint="LpD") == "1line"
    assert infer_plate_layout(wide_quad, class_hint="LpV") == "2line"
    assert infer_plate_layout(square_quad, class_hint="BSD") == "1line"
    assert infer_plate_layout(wide_quad, class_hint="BSV") == "2line"

    # Sharp checkerboard vs smooth constant image
    sharp_img = np.zeros((32, 32), dtype=np.uint8)
    sharp_img[::2, ::2] = 255
    sharp_img[1::2, 1::2] = 255
    blur_img = np.full((32, 32), 127, dtype=np.uint8)
    assert compute_sharpness(sharp_img) > compute_sharpness(blur_img)


def test_normalize_vn_plate_formats_and_repairs():
    assert is_valid_vn_province("29")
    assert is_valid_vn_province("51")
    assert not is_valid_vn_province("13")
    assert not is_valid_vn_province("05")

    # Car 5-digit with OCR confusion (3OA12345 -> 30A-123.45)
    car5 = normalize_vn_plate("3OA12345", plate_type="1line", vehicle_class="car")
    assert car5.is_valid
    assert car5.clean_text == "30A12345"
    assert car5.formatted_text == "30A-123.45"
    assert car5.category == "car_5digit"

    # Car 4-digit
    car4 = normalize_vn_plate("51G8B9O", plate_type="1line", vehicle_class="car")
    # 51 G 8->B? Wait pos 3..6 must be digits: 8->8, B->8, 9->9, O->0 => 51G8890
    assert car4.is_valid
    assert car4.clean_text == "51G8890"
    assert car4.formatted_text == "51G-8890"
    assert car4.category == "car_4digit"

    # Motorbike 5-digit with 1-letter + 1-digit series and OCR confusions
    moto5 = normalize_vn_plate("29B1I234S", plate_type="2line", top_line="29B1", bottom_line="I234S")
    assert moto5.is_valid
    assert moto5.clean_text == "29B112345"
    assert moto5.formatted_text == "29B1-123.45"
    assert moto5.category == "motorbike_5digit"

    # Motorbike 5-digit with 2-letter series (e.g. electric / new series 29AA)
    moto_aa = normalize_vn_plate("29AA12345", plate_type="2line", top_line="29AA", bottom_line="12345")
    assert moto_aa.is_valid
    assert moto_aa.formatted_text == "29AA-123.45"

    # Disambiguate 8-char Motorbike 4-digit vs Car 5-digit via top/bottom split & vehicle_class
    moto4 = normalize_vn_plate("29B11234", plate_type="2line", top_line="29B1", bottom_line="1234")
    assert moto4.is_valid
    assert moto4.formatted_text == "29B1-1234"
    assert moto4.category == "motorbike_4digit"

    moto4_cls = normalize_vn_plate("59P15678", vehicle_class="motorcycle")
    assert moto4_cls.is_valid
    assert moto4_cls.formatted_text == "59P1-5678"

    # Invalid length / province
    bad = normalize_vn_plate("13A12345")
    assert not bad.is_valid


def test_sort_characters_vn_1line_and_tilted_2line():
    # Slightly tilted 2-line plate: top '29B1', bottom '12345'
    dets = [
        CharDetection("3", 0.92, (95, 92, 125, 142)),
        CharDetection("B", 0.95, (110, 22, 140, 72)),
        CharDetection("1", 0.90, (25, 90, 55, 140)),
        CharDetection("2", 0.94, (20, 18, 50, 68)),
        CharDetection("5", 0.91, (165, 96, 195, 146)),
        CharDetection("1", 0.93, (155, 24, 185, 74)),
        CharDetection("9", 0.96, (65, 20, 95, 70)),
        CharDetection("2", 0.89, (60, 91, 90, 141)),
        CharDetection("4", 0.93, (130, 94, 160, 144)),
        # Overlapping duplicate detection with lower confidence should be suppressed
        CharDetection("8", 0.40, (111, 23, 139, 71)),
    ]
    full, top, bot, mean_conf = sort_characters_vn(dets, plate_type="2line")
    assert top == "29B1"
    assert bot == "12345"
    assert full == "29B112345"
    assert mean_conf > 0.85

    # 1-line plate shuffled order
    dets_1line = [
        CharDetection("A", 0.90, (90, 20, 115, 70)),
        CharDetection("0", 0.91, (55, 20, 80, 70)),
        CharDetection("3", 0.92, (20, 20, 45, 70)),
        CharDetection("1", 0.88, (130, 20, 155, 70)),
        CharDetection("2", 0.89, (165, 20, 190, 70)),
    ]
    full_1, top_1, bot_1, _ = sort_characters_vn(dets_1line, plate_type="1line")
    assert full_1 == "30A12"
    assert top_1 == "30A12"
    assert bot_1 == ""


def test_track_plate_voter_consensus_and_best_crop():
    voter = TrackPlateVoter(min_votes=2, valid_bonus=1.5, invalid_weight=0.5)
    blurry = np.full((24, 32, 3), 100, dtype=np.uint8)
    sharp = np.zeros((24, 32, 3), dtype=np.uint8)
    sharp[::2, ::2] = 255

    # Noisy invalid reading on frame 1
    voter.update(
        1,
        PlateObservation("29B1123", "29B1123", 0.80, 50.0, False, frame_idx=1),
        warped_crop=blurry,
    )
    # Valid consistent readings on frames 2 & 3
    voter.update(
        1,
        PlateObservation("29B112345", "29B1-123.45", 0.88, 220.0, True, frame_idx=2),
        warped_crop=sharp,
    )
    voter.update(
        1,
        PlateObservation("29B112345", "29B1-123.45", 0.91, 180.0, True, frame_idx=3),
        warped_crop=blurry,
    )

    summary = voter.resolve(1)
    assert summary is not None
    assert summary.locked_plate == "29B1-123.45"
    assert summary.is_valid
    assert summary.is_locked
    assert summary.votes == 2
    assert summary.total_observations == 3
    assert summary.best_crop is not None
    assert np.array_equal(summary.best_crop, sharp)


def test_line_crossing_counter_and_no_double_count():
    counter = LineCrossingCounter(p1=(10.0, 100.0), p2=(300.0, 100.0))

    # Vehicle 1 moves top -> bottom (IN), then oscillates back across line -> counted once
    assert counter.update(1, "car", (150.0, 80.0), frame_idx=0, timestamp_sec=0.0) is None
    assert counter.update(1, "car", (150.0, 120.0), frame_idx=1, timestamp_sec=0.04) == "IN"
    assert counter.update(1, "car", (150.0, 90.0), frame_idx=2, timestamp_sec=0.08) is None

    # Vehicle 2 moves bottom -> top (OUT)
    assert counter.update(2, "motorcycle", (100.0, 125.0), frame_idx=3, timestamp_sec=0.12) is None
    assert counter.update(2, "motorcycle", (100.0, 85.0), frame_idx=4, timestamp_sec=0.16) == "OUT"

    # Vehicle 3 crosses outside segment x-span -> ignored
    assert counter.update(3, "truck", (500.0, 80.0), frame_idx=5, timestamp_sec=0.20) is None
    assert counter.update(3, "truck", (500.0, 120.0), frame_idx=6, timestamp_sec=0.24) is None

    totals = counter.get_totals()
    assert totals["total"] == 2
    assert totals["in"] == 1
    assert totals["out"] == 1
    assert totals["car"] == 1
    assert totals["motorcycle"] == 1


def test_match_plates_to_vehicles_prefers_tighter_box():
    big_car = TrackedVehicle(track_id=10, class_id=2, class_name="car", confidence=0.9, bbox=(0, 0, 400, 400))
    small_moto = TrackedVehicle(track_id=20, class_id=3, class_name="motorcycle", confidence=0.88, bbox=(100, 100, 220, 300))

    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    quad = np.array([[130, 240], [190, 240], [190, 280], [130, 280]], dtype=np.float32)
    plate = DetectedPlate(
        bbox=(130, 240, 190, 280),
        polygon=quad,
        corners_4pt=quad,
        plate_type="2line",
        confidence=0.9,
        warped_plate=dummy,
        raw_crop=dummy,
        enhanced_plate=dummy,
    )

    PlateSegmentDetector.match_plates_to_vehicles([plate], [big_car, small_moto])
    assert plate.vehicle_track_id == 20
    assert plate.vehicle_class == "motorcycle"


def test_metrics_and_ablation_markdown():
    assert levenshtein_distance("30A12345", "30A12345") == 0
    assert levenshtein_distance("30A12345", "30A1234") == 1
    assert compute_cer(["30A-123.45", "29B1-123.46"], ["30A12345", "29B112345"]) == pytest.approx(1 / 17)

    eval_res = evaluate_predictions(
        ["30A-123.45", "29B1-123.46"],
        ["30A12345", "29B112345"],
        valid_flags=[True, True],
    )
    assert eval_res["exact_match_accuracy"] == pytest.approx(0.5)
    assert eval_res["valid_format_rate"] == pytest.approx(1.0)

    md = format_ablation_markdown([{"experiment": "Test Exp", **eval_res, "avg_latency_ms": 12.3}])
    assert "Test Exp" in md
    assert "50.00%" in md


def test_colab_notebooks_valid_json_and_python_syntax():
    nb_paths = [
        PROJECT_ROOT / "notebooks" / "01_train_plate_seg_colab.ipynb",
        PROJECT_ROOT / "notebooks" / "02_train_char_det_colab.ipynb",
    ]
    for nb_path in nb_paths:
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        assert len(nb.get("cells", [])) >= 5

        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            lines = [
                ln for ln in cell.get("source", [])
                if not ln.lstrip().startswith("!") and not ln.lstrip().startswith("%")
            ]
            code = "".join(lines)
            if code.strip():
                ast.parse(code)


def test_vn_plate_rules_strict_format_and_extended_cases():
    assert TO_LETTER["1"] == "L"
    assert is_valid_vn_plate_format("30A-123.45")
    assert not is_valid_vn_plate_format("3OA12345")
    assert not is_valid_vn_plate_format("30I12345")

    car_1line_8 = normalize_vn_plate("30112345", plate_type="1line")
    assert car_1line_8.is_valid
    assert car_1line_8.formatted_text == "30L-123.45"
    assert car_1line_8.category == "car_5digit"

    car_ld = normalize_vn_plate("30LD12345", plate_type="1line", vehicle_class="car")
    assert car_ld.is_valid
    assert car_ld.formatted_text == "30LD-123.45"
    assert car_ld.category == "car_special_5digit"

    moto_md = normalize_vn_plate("29MD112345", plate_type="2line", vehicle_class="motorcycle")
    assert moto_md.is_valid
    assert moto_md.formatted_text == "29MD1-123.45"
    assert moto_md.category == "motorbike_electric_5digit"


def test_line_crossing_on_line_fast_and_diagonal():
    counter = LineCrossingCounter(p1=(10.0, 100.0), p2=(300.0, 100.0), span_margin=20.0)
    # Vehicle lands exactly on y=100 on intermediate frame -> must still count crossing
    assert counter.update(1, "car", (150.0, 80.0), frame_idx=0) is None
    assert counter.update(1, "car", (150.0, 100.0), frame_idx=1) is None
    assert counter.update(1, "car", (150.0, 120.0), frame_idx=2) == "IN"

    # Fast vehicle jumping 200px in a single frame
    assert counter.update(2, "truck", (120.0, 20.0), frame_idx=3) is None
    assert counter.update(2, "truck", (120.0, 220.0), frame_idx=4) == "IN"

    # Diagonal line crossing inside vs outside segment span
    diag = LineCrossingCounter(p1=(0.0, 0.0), p2=(200.0, 200.0), span_margin=10.0)
    assert diag.update(10, "car", (50.0, 150.0), frame_idx=0) is None
    assert diag.update(10, "car", (150.0, 50.0), frame_idx=1) == "OUT"
    assert diag.update(11, "car", (300.0, 400.0), frame_idx=0) is None
    assert diag.update(11, "car", (400.0, 300.0), frame_idx=1) is None


def test_sort_characters_rescues_misclassified_2line():
    dets_2line = [
        CharDetection("2", 0.94, (20, 18, 50, 68)),
        CharDetection("9", 0.96, (65, 20, 95, 70)),
        CharDetection("B", 0.95, (110, 22, 140, 72)),
        CharDetection("1", 0.93, (155, 24, 185, 74)),
        CharDetection("1", 0.90, (25, 90, 55, 140)),
        CharDetection("2", 0.89, (60, 91, 90, 141)),
        CharDetection("3", 0.92, (95, 92, 125, 142)),
        CharDetection("4", 0.93, (130, 94, 160, 144)),
        CharDetection("5", 0.91, (165, 96, 195, 146)),
    ]
    full, top, bot, _ = sort_characters_vn(dets_2line, plate_type="1line")
    assert top == "29B1"
    assert bot == "12345"
    assert full == "29B112345"

    # True 1-line plate with slight vertical jitter stays 1-line
    dets_1line_jitter = [
        CharDetection("3", 0.92, (20, 20, 45, 70)),
        CharDetection("0", 0.91, (55, 24, 80, 74)),
        CharDetection("A", 0.90, (90, 19, 115, 69)),
        CharDetection("1", 0.88, (130, 25, 155, 75)),
        CharDetection("2", 0.89, (165, 22, 190, 72)),
    ]
    full_1, top_1, bot_1, _ = sort_characters_vn(dets_1line_jitter, plate_type="1line")
    assert full_1 == "30A12"
    assert bot_1 == ""


def test_track_plate_voter_position_wise_and_skip_ocr():
    voter = TrackPlateVoter(min_votes=2)
    crop = np.zeros((24, 32, 3), dtype=np.uint8)

    # 3 frames each with 1 different single-char error (each marked invalid or conflicting)
    voter.update(1, PlateObservation("30A12346", "30A-123.46", 0.90, 150.0, False, frame_idx=0, plate_type="1line"), crop)
    voter.update(1, PlateObservation("80A12345", "80A-123.45", 0.88, 140.0, False, frame_idx=1, plate_type="1line"), crop)
    voter.update(1, PlateObservation("30A12845", "30A-128.45", 0.89, 160.0, False, frame_idx=2, plate_type="1line"), crop)

    summary = voter.resolve(1)
    assert summary is not None
    assert summary.is_valid
    assert summary.clean_plate == "30A12345"
    assert summary.locked_plate == "30A-123.45"

    # should_skip_ocr triggers only once lock_votes & min_conf are met
    assert not voter.should_skip_ocr(1, lock_votes=4, min_conf=0.80)
    assert voter.should_skip_ocr(1, lock_votes=3, min_conf=0.80)


def test_match_plates_to_vehicles_padded_motorcycle_fallback():
    moto = TrackedVehicle(track_id=7, class_id=3, class_name="motorcycle", confidence=0.9, bbox=(100, 100, 200, 260))
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    quad = np.array([[125, 250], [175, 250], [175, 290], [125, 290]], dtype=np.float32)
    plate = DetectedPlate(
        bbox=(125, 250, 175, 290),
        polygon=quad,
        corners_4pt=quad,
        plate_type="2line",
        confidence=0.85,
        warped_plate=dummy,
        raw_crop=dummy,
        enhanced_plate=dummy,
    )

    PlateSegmentDetector.match_plates_to_vehicles([plate], [moto], min_ioa=0.5, pad_ratio=0.15)
    assert plate.vehicle_track_id == 7
    assert plate.vehicle_class == "motorcycle"


def test_ocr_raw_mode_valid_format_and_tracker_reset():
    class _DummyTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def cpu(self):
            return self
        def numpy(self):
            return self._arr

    class _DummyBoxes:
        def __init__(self, text_chars):
            self.xyxy = _DummyTensor([[i * 20, 10, i * 20 + 15, 50] for i in range(len(text_chars))])
            self.conf = _DummyTensor([0.95] * len(text_chars))
            self.cls = _DummyTensor(list(range(len(text_chars))))
        def __len__(self):
            return len(self.cls._arr)

    class _DummyModel:
        def __init__(self, chars):
            self.chars = chars
        def predict(self, img, conf=0.35, verbose=False):
            res = type("Res", (), {
                "boxes": _DummyBoxes(self.chars),
                "names": {i: ch for i, ch in enumerate(self.chars)},
            })()
            return [res]

    ocr = YOLOCharacterOCR()
    ocr._model = _DummyModel(["3", "0", "A", "-", "1", "2", "3", "4", "5"])
    raw_valid = ocr.read_plate(np.zeros((64, 200, 3), dtype=np.uint8), plate_type="1line", apply_vn_rules=False)
    assert raw_valid.clean_text == "30A12345"
    assert raw_valid.is_valid is True

    ocr._model = _DummyModel(["3", "O", "A", "1", "2", "3", "4", "5"])
    raw_invalid = ocr.read_plate(np.zeros((64, 200, 3), dtype=np.uint8), plate_type="1line", apply_vn_rules=False)
    assert raw_invalid.clean_text == "3OA12345"
    assert raw_invalid.is_valid is False

    tracker = VehicleTracker()
    tracker.reset()  # Safe when _model is None


def test_plate_identity_registry_same_plate_same_id():
    registry = PlateIdentityRegistry()
    id1 = registry.assign("59L2-760.74")
    id2 = registry.assign("59L276074")
    id3 = registry.assign("29C-272.23")

    assert id1 == "XE-01"
    assert id2 == "XE-01"
    assert id3 == "XE-02"
    assert registry.get("59l2 76074") == "XE-01"
    assert registry.get("99A-999.99") is None


def test_consolidate_plate_records_merges_tracks_and_filters_unrecognized():
    registry = PlateIdentityRegistry()
    raw_records = [
        {
            "track_id": 3,
            "vehicle_type": "motorcycle",
            "first_seen_sec": 1.0,
            "plate_text": "59P2-535.09",
            "clean_plate": "59P253509",
            "is_valid_vn": True,
            "votes": 4,
            "confidence": 0.85,
            "sharpness": 45.0,
            "crop_path": "crop3.jpg",
        },
        {
            "track_id": 11,
            "vehicle_type": "motorcycle",
            "first_seen_sec": 3.5,
            "plate_text": "59P2-535.09",
            "clean_plate": "59P253509",
            "is_valid_vn": True,
            "votes": 6,
            "confidence": 0.90,
            "sharpness": 90.0,
            "crop_path": "crop11.jpg",
        },
        {
            "track_id": 30,
            "vehicle_type": "car",
            "first_seen_sec": 14.0,
            "plate_text": "29C-272.23",
            "clean_plate": "29C27223",
            "is_valid_vn": True,
            "votes": 8,
            "confidence": 0.92,
            "sharpness": 60.0,
            "crop_path": "crop30.jpg",
        },
        {
            "track_id": 40,
            "vehicle_type": "motorcycle",
            "first_seen_sec": 25.0,
            "plate_text": "3605",
            "clean_plate": "3605",
            "is_valid_vn": False,
            "votes": 2,
            "confidence": 0.80,
            "sharpness": 18.0,
            "crop_path": "crop40.jpg",
        },
    ]

    recognized_records, unrecognized_records = consolidate_plate_records(
        raw_records=raw_records,
        registry=registry,
        min_votes=2,
    )

    assert len(unrecognized_records) == 1
    assert unrecognized_records[0]["track_id"] == 40
    assert unrecognized_records[0]["vehicle_id"] == "UNK-01"
    assert len(recognized_records) == 2

    moto_rec = [r for r in recognized_records if r["clean_plate"] == "59P253509"][0]
    assert moto_rec["vehicle_id"] == "XE-01"
    assert moto_rec["votes"] == 10
    assert moto_rec["track_ids"] == "3, 11"
    assert moto_rec["crop_path"] == "crop11.jpg"
    assert moto_rec["event_time_sec"] == pytest.approx(1.0)
    assert moto_rec["confidence"] == pytest.approx(0.90)

    car_rec = [r for r in recognized_records if r["clean_plate"] == "29C27223"][0]
    assert car_rec["vehicle_id"] == "XE-02"
    assert car_rec["vehicle_type_vi"] == "Ô tô"

    forbidden_keys = {"fee_vnd", "ticket_type", "barrier_open", "barrier_status"}
    for rec in recognized_records:
        assert forbidden_keys.isdisjoint(rec.keys())


def test_consolidate_sequential_ids_ghost_filter_and_tracked_counts():
    registry = PlateIdentityRegistry()
    raw_records = [
        # Ghost track: too few hits -> dropped
        {
            "track_id": 2,
            "vehicle_type": "car",
            "first_seen_sec": 0.5,
            "plate_text": "",
            "clean_plate": "",
            "is_valid_vn": False,
            "votes": 0,
            "confidence": 0.0,
            "sharpness": 0.0,
            "hits": 3,
            "max_area": 10000.0,
        },
        # Distant tiny noise: max_area < 2500 -> dropped
        {
            "track_id": 5,
            "vehicle_type": "car",
            "first_seen_sec": 1.0,
            "plate_text": "",
            "clean_plate": "",
            "is_valid_vn": False,
            "votes": 0,
            "confidence": 0.0,
            "sharpness": 0.0,
            "hits": 12,
            "max_area": 1500.0,
        },
        # Surviving unrecognized tracks (non-sequential raw track_ids 42, 7, 19)
        {
            "track_id": 42,
            "vehicle_type": "truck",
            "first_seen_sec": 8.0,
            "plate_text": "",
            "clean_plate": "",
            "is_valid_vn": False,
            "votes": 0,
            "confidence": 0.0,
            "sharpness": 0.0,
            "hits": 10,
            "max_area": 12000.0,
        },
        {
            "track_id": 7,
            "vehicle_type": "motorcycle",
            "first_seen_sec": 2.0,
            "plate_text": "",
            "clean_plate": "",
            "is_valid_vn": False,
            "votes": 0,
            "confidence": 0.0,
            "sharpness": 0.0,
            "hits": 8,
            "max_area": 8000.0,
        },
        {
            "track_id": 19,
            "vehicle_type": "car",
            "first_seen_sec": 5.0,
            "plate_text": "",
            "clean_plate": "",
            "is_valid_vn": False,
            "votes": 0,
            "confidence": 0.0,
            "sharpness": 0.0,
            "hits": 9,
            "max_area": 9000.0,
        },
        # Valid recognized plate with low hits=2 must still be kept!
        {
            "track_id": 31,
            "vehicle_type": "motorcycle",
            "first_seen_sec": 6.0,
            "plate_text": "29C-272.23",
            "clean_plate": "29C27223",
            "is_valid_vn": True,
            "votes": 2,
            "confidence": 0.88,
            "sharpness": 40.0,
            "hits": 2,
            "max_area": 2000.0,
            "crop_path": "crop31.jpg",
        },
        # Earlier valid plate split across two tracks -> merged as XE-01
        {
            "track_id": 14,
            "vehicle_type": "car",
            "first_seen_sec": 3.0,
            "plate_text": "30A-123.45",
            "clean_plate": "30A12345",
            "is_valid_vn": True,
            "votes": 3,
            "confidence": 0.90,
            "sharpness": 50.0,
            "hits": 15,
            "max_area": 20000.0,
            "crop_path": "crop14.jpg",
        },
        {
            "track_id": 22,
            "vehicle_type": "car",
            "first_seen_sec": 4.0,
            "plate_text": "30A-123.45",
            "clean_plate": "30A12345",
            "is_valid_vn": True,
            "votes": 4,
            "confidence": 0.92,
            "sharpness": 70.0,
            "hits": 18,
            "max_area": 22000.0,
            "crop_path": "crop22.jpg",
        },
    ]

    recognized, unrecognized = consolidate_plate_records(
        raw_records=raw_records,
        registry=registry,
        min_votes=2,
        min_track_hits=5,
        min_vehicle_area=2500.0,
    )

    assert [r["vehicle_id"] for r in recognized] == ["XE-01", "XE-02"]
    assert recognized[0]["clean_plate"] == "30A12345"
    assert recognized[0]["track_ids"] == "14, 22"
    assert recognized[1]["clean_plate"] == "29C27223"

    assert [r["vehicle_id"] for r in unrecognized] == ["UNK-01", "UNK-02", "UNK-03"]
    assert [r["track_id"] for r in unrecognized] == [7, 19, 42]

    counts = compute_tracked_counts(recognized, unrecognized)
    assert counts == {
        "total": len(recognized) + len(unrecognized),
        "motorcycle": 2,
        "car": 2,
        "bus": 0,
        "truck": 1,
    }


def test_line_crossing_counter_invert_direction_and_class_directions():
    counter = LineCrossingCounter(p1=(10.0, 100.0), p2=(300.0, 100.0), invert_direction=True)
    assert counter.update(1, "motorcycle", (150.0, 80.0), frame_idx=0) is None
    assert counter.update(1, "motorcycle", (150.0, 120.0), frame_idx=1) == "OUT"
    assert counter.update(2, "car", (150.0, 120.0), frame_idx=2) is None
    assert counter.update(2, "car", (150.0, 80.0), frame_idx=3) == "IN"

    dirs = counter.get_class_directions()
    assert dirs["motorcycle"] == {"in": 0, "out": 1, "total": 1}
    assert dirs["car"] == {"in": 1, "out": 0, "total": 1}


def test_plate_detector_force_2line_and_aspect_ratio_filter():
    class _DummyTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def cpu(self):
            return self
        def numpy(self):
            return self._arr

    class _DummyBoxes:
        def __init__(self, boxes, confs, cls_ids):
            self.xyxy = _DummyTensor(boxes)
            self.conf = _DummyTensor(confs)
            self.cls = _DummyTensor(cls_ids)
        def __len__(self):
            return len(self.cls._arr)

    class _DummyModel:
        def predict(self, img, conf=0.35, verbose=False):
            # Box 0: narrow vertical pole/artifact (30x100 => aspect=0.3 < 0.7) -> filtered out
            # Box 1: wide 1-line plate (240x60 => aspect=4.0) -> kept and forced to 2line when force_2line=True
            res = type("Res", (), {
                "boxes": _DummyBoxes([[10, 10, 40, 110], [100, 100, 340, 160]], [0.92, 0.90], [0, 0]),
                "masks": None,
                "names": {0: "BSD", 1: "BSV"},
            })()
            return [res]

    detector = PlateSegmentDetector(force_2line=True, enable_warp=False, min_plate_area=500.0)
    detector._model = _DummyModel()
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    detected = detector.detect(img)

    assert len(detected) == 1
    assert detected[0].bbox == (100.0, 100.0, 340.0, 160.0)
    assert detected[0].plate_type == "2line"
