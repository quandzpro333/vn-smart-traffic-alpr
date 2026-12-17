"""CLI evaluation & Ablation Study script for Vietnamese ALPR (Option 4)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import evaluate_predictions, format_ablation_markdown
from src.pipeline import SmartTrafficALPRPipeline
from src.voting import PlateObservation, TrackPlateVoter

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


ABLATION_EXPERIMENTS = [
    ("1. BBox Crop + Raw OCR", False, False, False),
    ("2. 4-Corner Warp + Raw OCR", True, False, False),
    ("3. 4-Corner Warp + VN Regex", True, False, True),
    ("4. 4-Corner Warp + CLAHE + VN Regex", True, True, True),
]


def _select_best_plate(plates):
    return max(
        plates,
        key=lambda p: (
            bool(p.ocr.is_valid),
            len(p.ocr.clean_text) >= 7,
            float(p.plate_conf) * max(float(p.ocr.confidence), 0.1),
        ),
    )


def run_single_config(
    pipeline: SmartTrafficALPRPipeline,
    df: pd.DataFrame,
    base_dir: Path,
    name: str,
    enable_warp: bool,
    enable_enhancement: bool,
    apply_vn_rules: bool,
) -> dict:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) chưa được cài đặt để đọc ảnh đánh giá.")

    preds: list[str] = []
    gts: list[str] = []
    valid_flags: list[bool] = []
    latencies_ms: list[float] = []
    missing_count = 0

    for _, row in df.iterrows():
        img_path = Path(str(row["image_path"]))
        if not img_path.is_absolute():
            img_path = base_dir / img_path
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            missing_count += 1
            continue

        t0 = time.perf_counter()
        result = pipeline.process_image(
            image_bgr,
            enable_warp=enable_warp,
            enable_enhancement=enable_enhancement,
            apply_vn_rules=apply_vn_rules,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if result.plates:
            best_plate = _select_best_plate(result.plates)
            preds.append(best_plate.ocr.clean_text)
            valid_flags.append(best_plate.ocr.is_valid)
        else:
            preds.append("")
            valid_flags.append(False)

        gts.append(str(row["ground_truth"]))

    if missing_count > 0:
        print(f"[Cảnh báo] Bỏ qua {missing_count} ảnh không đọc được trong cấu hình '{name}'.")

    metrics = evaluate_predictions(preds, gts, valid_flags=valid_flags)
    metrics["experiment"] = name
    metrics["avg_latency_ms"] = sum(latencies_ms) / max(len(latencies_ms), 1)
    return metrics


def run_voting_config(
    pipeline: SmartTrafficALPRPipeline,
    df: pd.DataFrame,
    base_dir: Path,
    name: str = "5. 4-Corner Warp + VN Regex + Multi-frame Voting",
) -> dict:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) chưa được cài đặt để đọc ảnh đánh giá.")

    vote_cfg = pipeline.config.get("voting", {})
    voter = TrackPlateVoter(
        min_votes=int(vote_cfg.get("min_votes", 2)),
        valid_bonus=float(vote_cfg.get("valid_bonus", 1.5)),
        invalid_weight=float(vote_cfg.get("invalid_weight", 0.5)),
    )

    track_gts: dict[str, str] = {}
    latencies_ms: list[float] = []
    missing_count = 0
    has_veh_col = "vehicle_class" in df.columns

    for frame_idx, (_, row) in enumerate(df.iterrows()):
        tid_raw = row["track_id"]
        if pd.isna(tid_raw):
            continue
        tid_key = str(tid_raw)
        track_gts.setdefault(tid_key, str(row["ground_truth"]))

        img_path = Path(str(row["image_path"]))
        if not img_path.is_absolute():
            img_path = base_dir / img_path
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            missing_count += 1
            continue

        t0 = time.perf_counter()
        result = pipeline.process_image(
            image_bgr,
            enable_warp=True,
            enable_enhancement=False,
            apply_vn_rules=True,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if result.plates:
            best_plate = _select_best_plate(result.plates)
            if best_plate.ocr.clean_text:
                veh_cls = str(row["vehicle_class"]) if has_veh_col and pd.notna(row["vehicle_class"]) else None
                obs = PlateObservation(
                    clean_text=best_plate.ocr.clean_text,
                    formatted_text=best_plate.ocr.formatted_text,
                    confidence=best_plate.ocr.confidence,
                    sharpness=best_plate.sharpness,
                    is_valid=best_plate.ocr.is_valid,
                    frame_idx=frame_idx,
                    plate_type=best_plate.plate_type,
                    vehicle_class=veh_cls,
                )
                voter.update(hash(tid_key), obs)

    if missing_count > 0:
        print(f"[Cảnh báo] Bỏ qua {missing_count} ảnh không đọc được trong cấu hình '{name}'.")

    preds: list[str] = []
    gts: list[str] = []
    valid_flags: list[bool] = []
    for tid_key, gt in track_gts.items():
        summary = voter.resolve(hash(tid_key))
        preds.append(summary.clean_plate if summary else "")
        valid_flags.append(summary.is_valid if summary else False)
        gts.append(gt)

    metrics = evaluate_predictions(preds, gts, valid_flags=valid_flags)
    metrics["experiment"] = name
    metrics["avg_latency_ms"] = sum(latencies_ms) / max(len(latencies_ms), 1)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá độ chính xác & chạy Ablation Study cho hệ thống nhận diện biển số VN."
    )
    parser.add_argument(
        "--labels-csv",
        required=True,
        help="Đường dẫn file CSV có các cột: image_path, ground_truth (tùy chọn: plate_type).",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="Đường dẫn file cấu hình YAML.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Chạy đủ 4 cấu hình Ablation Study để đưa vào bảng số liệu báo cáo.",
    )
    parser.add_argument(
        "--ocr-backend",
        default=None,
        choices=["yolo_char", "fast_plate_ocr"],
        help="Ghi đè backend OCR trong config.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs"),
        help="Thư mục lưu file ablation_report.csv và ablation_report.md.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    labels_path = Path(args.labels_csv).resolve()
    df = pd.read_csv(labels_path)
    if not {"image_path", "ground_truth"}.issubset(df.columns):
        raise ValueError("File CSV phải chứa 2 cột bắt buộc: 'image_path' và 'ground_truth'.")

    pipeline = SmartTrafficALPRPipeline(config=config, ocr_backend=args.ocr_backend)
    experiments = (
        ABLATION_EXPERIMENTS
        if args.ablation
        else [("Full Pipeline (4-Corner Warp + VN Regex)", True, False, True)]
    )

    rows = [
        run_single_config(
            pipeline=pipeline,
            df=df,
            base_dir=labels_path.parent,
            name=name,
            enable_warp=warp,
            enable_enhancement=enh,
            apply_vn_rules=rules,
        )
        for name, warp, enh, rules in experiments
    ]
    if args.ablation and "track_id" in df.columns:
        rows.append(
            run_voting_config(
                pipeline=pipeline,
                df=df,
                base_dir=labels_path.parent,
            )
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_csv = out_dir / "ablation_report.csv"
    report_md = out_dir / "ablation_report.md"

    pd.DataFrame(rows).to_csv(report_csv, index=False, encoding="utf-8-sig")
    md_text = format_ablation_markdown(rows)
    report_md.write_text(md_text, encoding="utf-8")

    print("\n=== KẾT QUẢ THỰC NGHIỆM ===")
    print(md_text)
    print(f"\nĐã lưu báo cáo tại:\n- {report_csv}\n- {report_md}")


if __name__ == "__main__":
    main()
