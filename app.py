"""Streamlit Web Demo for Vietnamese Smart Parking Lot & 4-Corner Plate Recognition."""

from __future__ import annotations

import base64
import html
import importlib
import inspect
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

try:
    import cv2
except ImportError:
    cv2 = None

from src.parking import (
    ParkingConfig,
    evaluate_plate_gate,
    normalize_plate_key,
    parse_plate_list,
    translate_plate_type,
    translate_vehicle_type,
)
from src.pipeline import SmartTrafficALPRPipeline
from src.vn_plate_rules import normalize_vn_plate

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"
PLATE_REPORT_DIR = OUTPUTS_DIR / "plate_seg_report"
CHAR_REPORT_DIR = OUTPUTS_DIR / "char_det_report"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img is None or img.ndim != 3:
        return img
    return img[:, :, ::-1]


def _resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _render_svg(svg_path: Path, caption: str = "") -> None:
    """Render an SVG file safely via base64 HTML (never pass SVG to st.image)."""
    if not svg_path.exists():
        return
    b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{b64}" alt="{html.escape(caption)}" '
        f'style="width:100%;height:auto;background:#ffffff;border-radius:8px;padding:8px;" />',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


def _load_training_csv(csv_path: Path) -> pd.DataFrame | None:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO/OCR vào bộ nhớ...")
def _load_pipeline(
    vehicle_model: str,
    plate_seg_model: str,
    char_det_model: str,
    ocr_backend: str,
    fast_plate_ocr_model: str,
    _base_config: dict,
    cache_version: str = "v2_smart_parking",
) -> SmartTrafficALPRPipeline:
    cfg = {
        **_base_config,
        "models": {
            **_base_config.get("models", {}),
            "vehicle_model": vehicle_model,
            "plate_seg_model": plate_seg_model,
            "char_det_model": char_det_model,
            "ocr_backend": ocr_backend,
            "fast_plate_ocr_model": fast_plate_ocr_model,
        },
    }
    pipeline_cls = _ensure_fresh_pipeline_class()
    return pipeline_cls(config=cfg, ocr_backend=ocr_backend)


PIPELINE_CACHE_VERSION = "v2_smart_parking"


def _ensure_fresh_pipeline_class():
    import src.counter as counter_mod
    import src.parking as parking_mod
    import src.plate_detector as plate_mod
    import src.pipeline as pipeline_mod

    cls = pipeline_mod.SmartTrafficALPRPipeline
    upd_params = inspect.signature(cls.update_runtime_params).parameters
    vid_params = inspect.signature(cls.process_video).parameters
    if "force_2line" not in upd_params or "parking_config" not in vid_params:
        importlib.reload(counter_mod)
        importlib.reload(plate_mod)
        importlib.reload(parking_mod)
        importlib.reload(pipeline_mod)
        cls = pipeline_mod.SmartTrafficALPRPipeline
    return cls


def _get_configured_pipeline(
    config: dict,
    ocr_choice: str,
    veh_conf: float,
    plate_conf: float,
    char_conf: float,
    enable_warp: bool,
    enable_enhancement: bool,
    force_2line: bool,
) -> SmartTrafficALPRPipeline:
    models_cfg = config.get("models", {})
    load_kwargs = dict(
        vehicle_model=str(models_cfg.get("vehicle_model", "yolo11n.pt")),
        plate_seg_model=str(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt")),
        char_det_model=str(models_cfg.get("char_det_model", "weights/char_det_best.pt")),
        ocr_backend=ocr_choice,
        fast_plate_ocr_model=str(models_cfg.get("fast_plate_ocr_model", "cct-s-v2-global-model")),
        _base_config=config,
        cache_version=PIPELINE_CACHE_VERSION,
    )
    pipeline = _load_pipeline(**load_kwargs)
    if "force_2line" not in inspect.signature(pipeline.update_runtime_params).parameters:
        _load_pipeline.clear()
        pipeline = _load_pipeline(**load_kwargs)
    pipeline.update_runtime_params(
        vehicle_conf=veh_conf,
        plate_conf=plate_conf,
        char_conf=char_conf,
        enable_warp=enable_warp,
        enable_enhancement=enable_enhancement,
        force_2line=force_2line,
    )
    return pipeline


def _render_training_dashboard() -> None:
    st.subheader("1. Kết quả huấn luyện thực tế (80 Epochs trên Google Colab GPU L4)")

    df_seg = _load_training_csv(PLATE_REPORT_DIR / "results.csv")
    df_char = _load_training_csv(CHAR_REPORT_DIR / "results.csv")

    if df_seg is None and df_char is None:
        st.info("Chưa có dữ liệu báo cáo trong `outputs/plate_seg_report` và `outputs/char_det_report`.")
        return

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Model 1 — Phân đoạn 4 góc biển số (`YOLO11n-seg`)**")
        if df_seg is not None and not df_seg.empty:
            last_seg = df_seg.iloc[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Box Precision", f"{float(last_seg.get('metrics/precision(B)', 0.0)) * 100:.2f}%")
            c2.metric("Box mAP@50", f"{float(last_seg.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%")
            c3.metric("Mask mAP@50", f"{float(last_seg.get('metrics/mAP50(M)', 0.0)) * 100:.2f}%")
            c4, c5, c6 = st.columns(3)
            c4.metric("Recall", f"{float(last_seg.get('metrics/recall(B)', 0.0)) * 100:.2f}%")
            c5.metric("Box mAP@50-95", f"{float(last_seg.get('metrics/mAP50-95(B)', 0.0)) * 100:.2f}%")
            c6.metric("Mask mAP@50-95", f"{float(last_seg.get('metrics/mAP50-95(M)', 0.0)) * 100:.2f}%")

    with col_m2:
        st.markdown("**Model 2 — Nhận diện 30 ký tự VN (`YOLO11n`)**")
        if df_char is not None and not df_char.empty:
            last_char = df_char.iloc[-1]
            peak_map50 = float(df_char["metrics/mAP50(B)"].max()) if "metrics/mAP50(B)" in df_char else 0.0
            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{float(last_char.get('metrics/precision(B)', 0.0)) * 100:.2f}%")
            c2.metric("mAP@50 (Cuối)", f"{float(last_char.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%")
            c3.metric("mAP@50 (Đỉnh)", f"{peak_map50 * 100:.2f}%")
            c4, c5, _ = st.columns(3)
            c4.metric("Recall", f"{float(last_char.get('metrics/recall(B)', 0.0)) * 100:.2f}%")
            c5.metric("mAP@50-95", f"{float(last_char.get('metrics/mAP50-95(B)', 0.0)) * 100:.2f}%")

    st.markdown("**Biểu đồ hội tụ qua 80 Epochs (mAP & Validation Box Loss)**")
    ch1, ch2 = st.columns(2)
    with ch1:
        if df_seg is not None and "epoch" in df_seg.columns:
            seg_plot = df_seg.set_index("epoch")[
                [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_seg.columns]
            ].rename(
                columns={
                    "metrics/mAP50(B)": "mAP@50 (Box)",
                    "metrics/mAP50-95(B)": "mAP@50-95 (Box)",
                    "val/box_loss": "Val Box Loss",
                }
            )
            st.caption("Model 1: Tách 4 góc biển số (YOLO11n-seg)")
            st.line_chart(seg_plot)
    with ch2:
        if df_char is not None and "epoch" in df_char.columns:
            char_plot = df_char.set_index("epoch")[
                [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_char.columns]
            ].rename(
                columns={
                    "metrics/mAP50(B)": "mAP@50 (Char)",
                    "metrics/mAP50-95(B)": "mAP@50-95 (Char)",
                    "val/box_loss": "Val Box Loss",
                }
            )
            st.caption("Model 2: Nhận diện 30 ký tự VN (YOLO11n)")
            st.line_chart(char_plot)

    with st.expander("🖼️ Biểu đồ chi tiết & Ảnh kiểm thử Validation (Confusion Matrix / PR Curve)", expanded=False):
        g1, g2 = st.columns(2)
        with g1:
            seg_val = PLATE_REPORT_DIR / "val_batch1_pred.jpg"
            if seg_val.exists():
                st.image(str(seg_val), caption="Dự đoán phân đoạn biển số (Validation)", use_container_width=True)
            _render_svg(PLATE_REPORT_DIR / "results.svg", "Đường cong huấn luyện Model 1 (YOLO11n-seg)")
            _render_svg(PLATE_REPORT_DIR / "BoxPR_curve.svg", "PR Curve Model 1")
            _render_svg(PLATE_REPORT_DIR / "confusion_matrix_normalized.svg", "Ma trận nhầm lẫn Model 1")
        with g2:
            char_val = CHAR_REPORT_DIR / "val_batch0_pred.jpg"
            if char_val.exists():
                st.image(str(char_val), caption="Dự đoán 30 ký tự VN (Validation)", use_container_width=True)
            _render_svg(CHAR_REPORT_DIR / "results.svg", "Đường cong huấn luyện Model 2 (YOLO11n)")
            _render_svg(CHAR_REPORT_DIR / "BoxPR_curve.svg", "PR Curve Model 2")
            _render_svg(CHAR_REPORT_DIR / "confusion_matrix_normalized.svg", "Ma trận nhầm lẫn Model 2")


def _render_quick_ablation(
    config: dict,
    ocr_choice: str,
    veh_conf: float,
    plate_conf: float,
    char_conf: float,
    force_2line: bool,
    plate_weight_path: Path,
    char_weight_path: Path,
) -> None:
    st.subheader("2. So sánh nhanh: Có vs Không kéo phẳng 4 góc (Perspective Warp)")
    sample_img_path = SAMPLES_DIR / "sample_frame.png"
    ab_upload = st.file_uploader(
        "Tải ảnh để thử nghiệm so sánh (để trống để dùng ảnh mẫu có sẵn)",
        type=["jpg", "jpeg", "png", "webp"],
        key="ablation_upload",
    )

    can_run = (ab_upload is not None) or sample_img_path.exists()
    if can_run and st.button("⚡ Chạy so sánh Có vs Không kéo phẳng 4 góc"):
        if cv2 is None:
            st.error("Thiếu `opencv-python-headless`.")
            return
        if not plate_weight_path.exists() or (ocr_choice == "yolo_char" and not char_weight_path.exists()):
            st.error("Thiếu file weights để chạy so sánh.")
            return

        if ab_upload is not None:
            file_bytes = np.asarray(bytearray(ab_upload.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        else:
            img_bgr = cv2.imread(str(sample_img_path))

        if img_bgr is None:
            st.warning("Không đọc được ảnh đầu vào.")
            return

        pipeline = _get_configured_pipeline(
            config=config,
            ocr_choice=ocr_choice,
            veh_conf=veh_conf,
            plate_conf=plate_conf,
            char_conf=char_conf,
            enable_warp=True,
            enable_enhancement=False,
            force_2line=force_2line,
        )
        res_no_warp = pipeline.process_image(img_bgr, enable_warp=False, enable_enhancement=False)
        res_warp = pipeline.process_image(img_bgr, enable_warp=True, enable_enhancement=False)

        rows = []
        max_n = max(len(res_no_warp.plates), len(res_warp.plates))
        for i in range(max_n):
            p_no = res_no_warp.plates[i] if i < len(res_no_warp.plates) else None
            p_yes = res_warp.plates[i] if i < len(res_warp.plates) else None
            rows.append(
                {
                    "Biển số #": i + 1,
                    "Không kéo phẳng (OCR)": p_no.ocr.formatted_text if p_no else "-",
                    "Conf (Thường)": round(p_no.ocr.confidence, 3) if p_no else 0.0,
                    "Độ nét (Thường)": round(p_no.sharpness, 1) if p_no else 0.0,
                    "Có kéo phẳng 4 góc (OCR)": p_yes.ocr.formatted_text if p_yes else "-",
                    "Conf (4 góc)": round(p_yes.ocr.confidence, 3) if p_yes else 0.0,
                    "Độ nét (4 góc)": round(p_yes.sharpness, 1) if p_yes else 0.0,
                    "Hợp lệ VN": "✅" if (p_yes and p_yes.ocr.is_valid) else "⚠️",
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Không phát hiện biển số nào trong ảnh.")


def main() -> None:
    st.set_page_config(
        page_title="Bãi đỗ xe Thông minh & Nhận diện Biển số VN",
        page_icon="🅿️",
        layout="wide",
    )

    st.title("🅿️ Hệ thống Bãi đỗ xe Thông minh & Nhận diện Biển số Xe Việt Nam")
    st.caption(
        "Camera cố định cổng bãi xe: Phương án 4 (YOLO11n-seg tách 4 góc + Kéo phẳng phối cảnh) "
        "& Gói 3A (ByteTrack + Vạch đếm Vào/Ra + Bỏ phiếu đa khung hình + Tự động tính phí mở barie)"
    )

    config = _load_config()
    models_cfg = config.get("models", {})
    det_cfg = config.get("detection", {})
    cnt_cfg = config.get("counting", {})
    vote_cfg = config.get("voting", {})
    park_cfg_raw = config.get("parking", {})

    plate_weight_path = _resolve_path(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt"))
    char_weight_path = _resolve_path(models_cfg.get("char_det_model", "weights/char_det_best.pt"))

    with st.sidebar:
        st.header("⚙️ Cấu hình Hệ thống")

        if plate_weight_path.exists() and char_weight_path.exists():
            st.success("✅ Mô hình AI đã sẵn sàng")
        else:
            st.warning("⚠️ Chưa đủ file weights (`plate_seg_best.pt` / `char_det_best.pt`) trong `weights/`.")

        st.subheader("Nhận diện & Tốc độ")
        force_2line = st.checkbox(
            "Chỉ nhận biển 2 dòng (Bãi xe máy)",
            value=bool(park_cfg_raw.get("force_2line", False)),
            help="Bật nếu bãi chỉ có xe máy hoặc biển vuông 2 dòng; tắt nếu có cả ô tô biển dài 1 dòng.",
        )
        enable_warp = st.checkbox("Kéo phẳng 4 góc (Perspective Warp)", value=True)
        enable_enhancement = st.checkbox("Tăng cường sáng CLAHE (Hầm tối/Mờ)", value=False)
        frame_stride = st.select_slider(
            "Tốc độ xử lý (Bước nhảy frame)",
            options=[1, 2, 3],
            value=int(cnt_cfg.get("frame_stride", 2)),
            format_func=lambda x: f"1x ({x} frame)" if x == 1 else f"Nhanh ~{x}x (mỗi {x} frame)",
            help="Nhảy mỗi 2–3 frame giúp tăng tốc độ gấp 2–3 lần trên CPU mà vẫn giữ độ chính xác tại cổng bãi xe.",
        )
        invert_direction = st.checkbox(
            "Đảo chiều Vào / Ra (IN ↔ OUT)",
            value=bool(cnt_cfg.get("invert_direction", False)),
            help="Bật nếu hướng camera ngược làm chiều VÀO và chiều RA bị đảo.",
        )

        with st.expander("🅿️ Sức chứa, Giá vé & Danh sách xe", expanded=True):
            c_cap1, c_cap2 = st.columns(2)
            cap_moto = c_cap1.number_input("Chỗ xe máy", min_value=1, max_value=5000, value=int(park_cfg_raw.get("capacity_motorcycle", 50)), step=5)
            cap_car = c_cap2.number_input("Chỗ ô tô", min_value=1, max_value=2000, value=int(park_cfg_raw.get("capacity_car", 20)), step=5)
            c_fee1, c_fee2 = st.columns(2)
            fee_moto = c_fee1.number_input("Vé xe máy (đ)", min_value=0, max_value=500000, value=int(park_cfg_raw.get("fee_motorcycle_vnd", 5000)), step=1000)
            fee_car = c_fee2.number_input("Vé ô tô (đ)", min_value=0, max_value=2000000, value=int(park_cfg_raw.get("fee_car_vnd", 30000)), step=5000)
            monthly_text = st.text_area(
                "Biển số Vé tháng (mỗi dòng 1 biển)",
                value="29C-272.23\n59L2-760.74",
                height=72,
            )
            blacklist_text = st.text_area(
                "Danh sách Cảnh báo / Khóa barie",
                value="",
                height=58,
                placeholder="VD: 51A-999.99",
            )

        with st.expander("🎛️ Lọc nhiễu, Vùng ROI & Ngưỡng", expanded=False):
            ocr_choice = st.selectbox(
                "Backend OCR",
                options=["yolo_char", "fast_plate_ocr"],
                format_func=lambda x: "YOLO Character Detection (Khuyên dùng)" if x == "yolo_char" else "Fast-Plate-OCR (ONNX)",
            )
            min_sharpness = st.slider(
                "Lọc độ nét tối thiểu (Laplacian)",
                min_value=0.0,
                max_value=50.0,
                value=float(vote_cfg.get("min_sharpness", 12.0)),
                step=2.0,
                help="Bỏ qua biển quá mờ (sharpness thấp) để tránh đọc sai ký tự.",
            )
            roi_y_range = st.slider(
                "Vùng đọc biển ROI theo chiều dọc (%)",
                min_value=0.0,
                max_value=1.0,
                value=(float(cnt_cfg.get("roi_y_min", 0.15)), float(cnt_cfg.get("roi_y_max", 0.98))),
                step=0.05,
                help="Giới hạn vùng camera cổng để bỏ qua nhiễu biển hiệu/xe ngoài đường ở mép xa.",
            )
            line_y_ratio = st.slider("Vị trí vạch đếm cổng (Y %)", 0.20, 0.90, float(cnt_cfg.get("line_y_ratio", 0.62)), 0.02)
            veh_conf = st.slider("Ngưỡng Vehicle Detection", 0.15, 0.85, float(det_cfg.get("vehicle_conf", 0.35)), 0.05)
            plate_conf = st.slider("Ngưỡng Plate Seg", 0.15, 0.85, float(det_cfg.get("plate_conf", 0.35)), 0.05)
            char_conf = st.slider("Ngưỡng OCR Ký tự", 0.15, 0.85, float(det_cfg.get("char_conf", 0.35)), 0.05)

    parking_cfg_obj = ParkingConfig(
        capacity_motorcycle=int(cap_moto),
        capacity_car=int(cap_car),
        fee_motorcycle_vnd=int(fee_moto),
        fee_car_vnd=int(fee_car),
        monthly_pass_plates=parse_plate_list(monthly_text),
        blacklist_plates=parse_plate_list(blacklist_text),
    )

    config["detection"]["vehicle_conf"] = veh_conf
    config["detection"]["plate_conf"] = plate_conf
    config["detection"]["char_conf"] = char_conf
    config["geometry"]["enable_perspective_warp"] = enable_warp
    config["geometry"]["enable_enhancement"] = enable_enhancement
    config["counting"]["line_y_ratio"] = line_y_ratio
    config["counting"]["invert_direction"] = invert_direction
    config["counting"]["roi_y_min"] = roi_y_range[0]
    config["counting"]["roi_y_max"] = roi_y_range[1]
    config["counting"]["frame_stride"] = frame_stride
    config["voting"]["min_sharpness"] = min_sharpness
    config["parking"]["force_2line"] = force_2line
    config["models"]["plate_seg_model"] = str(plate_weight_path)
    config["models"]["char_det_model"] = str(char_weight_path)

    tab_img, tab_vid, tab_eval = st.tabs(
        [
            "🖼️ Kiểm tra Ảnh Cổng (4 bước)",
            "🅿️ Camera Cổng Bãi đỗ xe (Video)",
            "📊 Kết quả Huấn luyện & Đánh giá",
        ]
    )

    with tab_img:
        st.subheader("Kiểm tra nhận diện & So sánh trước/sau kéo phẳng 4 góc")
        col_up, col_dir = st.columns([3, 1])
        with col_up:
            uploaded_imgs = st.file_uploader(
                "Tải lên 1 hoặc nhiều ảnh phương tiện / biển số xe (.jpg, .png)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
            )
        with col_dir:
            img_gate_dir = st.selectbox("Chiều kiểm tra Barie", options=["OUT", "IN"], format_func=lambda x: "Xe RA (Tính phí)" if x == "OUT" else "Xe VÀO bãi")

        sample_img_path = SAMPLES_DIR / "sample_frame.png"
        use_sample_img = False
        if sample_img_path.exists():
            use_sample_img = st.checkbox(
                "⚡ Dùng ảnh mẫu có sẵn (`samples/sample_frame.png`)",
                value=False,
            )

        if uploaded_imgs or use_sample_img:
            if cv2 is None:
                st.error("Thiếu `opencv-python-headless`. Hãy chạy `pip install -r requirements.txt`.")
            elif not plate_weight_path.exists():
                st.error(f"Không tìm thấy weights tại `{plate_weight_path}`.")
            elif ocr_choice == "yolo_char" and not char_weight_path.exists():
                st.error(f"Không tìm thấy weights ký tự tại `{char_weight_path}`.")
            else:
                try:
                    pipeline = _get_configured_pipeline(
                        config=config,
                        ocr_choice=ocr_choice,
                        veh_conf=veh_conf,
                        plate_conf=plate_conf,
                        char_conf=char_conf,
                        enable_warp=enable_warp,
                        enable_enhancement=enable_enhancement,
                        force_2line=force_2line,
                    )
                except Exception as exc:
                    st.error(f"Lỗi khởi tạo pipeline: {exc}")
                    pipeline = None

                if pipeline is not None:
                    img_items: list[tuple[str, np.ndarray | None]] = []
                    if use_sample_img:
                        img_items.append((sample_img_path.name, cv2.imread(str(sample_img_path))))
                    for file_obj in uploaded_imgs or []:
                        file_bytes = np.asarray(bytearray(file_obj.read()), dtype=np.uint8)
                        img_items.append((file_obj.name, cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)))

                    for img_name, img_bgr in img_items:
                        if img_bgr is None:
                            st.warning(f"Không đọc được ảnh `{img_name}`.")
                            continue

                        res = pipeline.process_image(
                            img_bgr,
                            enable_warp=enable_warp,
                            enable_enhancement=enable_enhancement,
                        )

                        st.markdown(f"#### 📄 `{img_name}` — Thời gian xử lý: `{res.latency_ms:.1f} ms`")
                        col_main, col_detail = st.columns([3, 2])
                        with col_main:
                            st.image(_bgr_to_rgb(res.annotated_bgr), caption="Ảnh gốc + Polygon 4 góc & Kết quả OCR", use_container_width=True)

                        with col_detail:
                            if not res.plates:
                                st.info("Không phát hiện biển số nào trong ảnh.")
                            for idx, plate in enumerate(res.plates, start=1):
                                status_badge = "✅ Hợp lệ VN" if plate.ocr.is_valid else "⚠️ Chưa khớp mẫu VN"
                                assumed_veh = "motorcycle" if plate.plate_type == "2line" else "car"
                                gate = evaluate_plate_gate(
                                    plate_text=plate.ocr.formatted_text or plate.ocr.clean_text,
                                    is_valid_vn=plate.ocr.is_valid,
                                    vehicle_type=assumed_veh,
                                    direction=img_gate_dir,
                                    config=parking_cfg_obj,
                                    sharpness=plate.sharpness,
                                    min_sharpness=min_sharpness,
                                )
                                st.markdown(f"**Biển #{idx}: `{plate.ocr.formatted_text or '?'}`** ({status_badge})")
                                st.caption(
                                    f"Kiểu biển: `{translate_plate_type(plate.plate_type)}` | "
                                    f"Conf: `{plate.ocr.confidence:.2f}` | Độ nét Laplacian: `{plate.sharpness:.1f}`"
                                )
                                if gate["barrier_open"]:
                                    st.success(f"{gate['barrier_status']} ({gate['ticket_type']})")
                                else:
                                    st.warning(gate["barrier_status"])

                                c1, c2 = st.columns(2)
                                with c1:
                                    st.image(_bgr_to_rgb(plate.raw_crop), caption="Crop chữ nhật thường", use_container_width=True)
                                with c2:
                                    st.image(_bgr_to_rgb(plate.enhanced_plate), caption="Sau kéo phẳng 4 góc", use_container_width=True)
                        st.divider()

    with tab_vid:
        st.subheader("Camera cố định Cổng Bãi đỗ xe (Theo dõi, Đếm chỗ, Chốt biển & Mở Barie)")
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            uploaded_vid = st.file_uploader(
                "Tải lên video camera cổng bãi xe / giao thông (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov", "mkv"],
            )
        with col_v2:
            max_frames_opt = st.number_input(
                "Giới hạn số khung hình (0 = toàn bộ)",
                min_value=0,
                max_value=20000,
                value=0,
                step=50,
                help="Trên Web Cloud CPU nên thử 150–300 frame trước để xem kết quả nhanh.",
            )

        sample_vid_path = SAMPLES_DIR / "test_1.mp4"
        use_sample_vid = False
        if sample_vid_path.exists():
            use_sample_vid = st.checkbox(
                "⚡ Dùng video mẫu có sẵn (`samples/test_1.mp4`)",
                value=False,
            )

        if (uploaded_vid is not None or use_sample_vid) and st.button("🚀 Bắt đầu giám sát cổng", type="primary"):
            if cv2 is None:
                st.error("Thiếu `opencv-python-headless`. Hãy chạy `pip install -r requirements.txt`.")
            elif not plate_weight_path.exists():
                st.error(f"Không tìm thấy weights tại `{plate_weight_path}`.")
            elif ocr_choice == "yolo_char" and not char_weight_path.exists():
                st.error(f"Không tìm thấy weights ký tự tại `{char_weight_path}`.")
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    if uploaded_vid is not None:
                        in_video = tmp_path / uploaded_vid.name
                        in_video.write_bytes(uploaded_vid.read())
                    else:
                        in_video = sample_vid_path

                    run_out_dir = OUTPUTS_DIR / "last_video_run"
                    run_out_dir.mkdir(parents=True, exist_ok=True)
                    out_video = run_out_dir / "annotated_traffic.mp4"
                    out_csv = run_out_dir / "traffic_plates.csv"
                    crops_dir = run_out_dir / "crops"

                    progress_bar = st.progress(0, text="Đang khởi tạo mô hình và phân tích camera cổng...")

                    def _on_progress(curr: int, total: int) -> None:
                        pct = min(100, int((curr / max(total, 1)) * 100))
                        progress_bar.progress(pct, text=f"Đang xử lý frame {curr}/{total}...")

                    try:
                        pipeline = _get_configured_pipeline(
                            config=config,
                            ocr_choice=ocr_choice,
                            veh_conf=veh_conf,
                            plate_conf=plate_conf,
                            char_conf=char_conf,
                            enable_warp=enable_warp,
                            enable_enhancement=enable_enhancement,
                            force_2line=force_2line,
                        )
                        vid_res = pipeline.process_video(
                            video_path=str(in_video),
                            output_video_path=str(out_video),
                            crops_dir=str(crops_dir),
                            csv_path=str(out_csv),
                            line_y_ratio=line_y_ratio,
                            max_frames=int(max_frames_opt) if max_frames_opt > 0 else None,
                            progress_callback=_on_progress,
                            frame_stride=int(frame_stride),
                            min_sharpness=float(min_sharpness),
                            roi_y_range=roi_y_range,
                            invert_direction=invert_direction,
                            draw_hud=False,
                            parking_config=parking_cfg_obj,
                        )
                        progress_bar.progress(100, text="Hoàn tất phân tích camera cổng!")
                        st.session_state["last_video_result"] = vid_res
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý video: {exc}")

        if "last_video_result" in st.session_state:
            vid_res = st.session_state["last_video_result"]
            totals = vid_res.totals
            stats = getattr(vid_res, "parking_stats", {}) or {}
            parking_records = getattr(vid_res, "parking_records", []) or []
            unrecognized_records = getattr(vid_res, "unrecognized_records", []) or []

            # Side-by-side layout: Video on the left, IN/OUT & Parking Status OUTSIDE beside the video
            col_vid, col_panel = st.columns([1.85, 1.0])
            with col_vid:
                vid_file = Path(vid_res.output_video_path)
                if vid_file.exists():
                    if not getattr(vid_res, "is_h264", True):
                        st.warning(
                            f"Video xuất ra dùng codec `{getattr(vid_res, 'video_codec', 'mp4v')}`. "
                            "Nếu trình duyệt không phát trực tiếp được, hãy bấm nút tải `.mp4` bên dưới."
                        )
                    st.video(str(vid_file))
                    c_info, c_dl = st.columns([2, 1])
                    c_info.caption(
                        f"Đã xử lý `{vid_res.total_frames}` frame (stride={getattr(vid_res, 'frame_stride', 1)}) | "
                        f"Tốc độ: `{vid_res.processing_fps:.1f} FPS`"
                    )
                    c_dl.download_button(
                        "⬇️ Tải video (.mp4)",
                        data=vid_file.read_bytes(),
                        file_name="parking_gate_annotated.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )

            with col_panel:
                st.markdown("#### 📊 Giám sát Cổng & Chỗ trống")
                k1, k2, k3 = st.columns(3)
                k1.metric("Tổng lượt", totals.get("total", 0))
                k2.metric("Xe VÀO (IN)", totals.get("in", 0))
                k3.metric("Xe RA (OUT)", totals.get("out", 0))

                free_m = int(stats.get("free_moto", cap_moto))
                cap_m = max(1, int(stats.get("capacity_motorcycle", cap_moto)))
                parked_m = int(stats.get("parked_moto", 0))
                st.caption(f"🏍️ Chỗ trống Xe máy: **{free_m} / {cap_m}** (đang gửi: {parked_m})")
                st.progress(min(1.0, parked_m / cap_m))

                free_c = int(stats.get("free_car", cap_car))
                cap_c = max(1, int(stats.get("capacity_car", cap_car)))
                parked_c = int(stats.get("parked_car", 0))
                st.caption(f"🚗 Chỗ trống Ô tô: **{free_c} / {cap_c}** (đang gửi: {parked_c})")
                st.progress(min(1.0, parked_c / cap_c))

                b1, b2 = st.columns(2)
                b1.metric("Biển hợp lệ", stats.get("recognized_unique_plates", 0))
                b2.metric("Doanh thu cổng", f"{int(stats.get('total_revenue_vnd', 0)):,} đ")

                st.caption(
                    f"Phân loại qua vạch — Xe máy: `{totals.get('motorcycle', 0)}` | "
                    f"Ô tô: `{totals.get('car', 0)}` | Bus/Tải: `{totals.get('bus', 0) + totals.get('truck', 0)}`"
                )

                if parking_records:
                    st.markdown("**Lượt xe nhận diện gần nhất:**")
                    for rec in reversed(parking_records[-4:]):
                        st.markdown(
                            f"- `{rec['vehicle_id']}` **{rec['plate_text']}** · {rec['barrier_status']}"
                        )

            st.divider()
            st.subheader("📋 Danh sách Xe & Trạng thái Barie")
            col_search, col_show_unk = st.columns([2, 1])
            with col_search:
                search_query = st.text_input(
                    "🔎 Tìm nhanh theo biển số hoặc Mã xe",
                    placeholder="VD: 29C, 59P2, XE-01...",
                )
            with col_show_unk:
                st.write("")
                show_unrecognized = st.checkbox(
                    f"Hiện xe chưa rõ biển ({len(unrecognized_records)})",
                    value=False,
                )

            if parking_records:
                df_disp = pd.DataFrame(parking_records)
                if search_query.strip():
                    q_norm = normalize_plate_key(search_query)
                    q_lower = search_query.strip().lower()
                    mask = (
                        df_disp["plate_text"].str.lower().str.contains(q_lower, na=False)
                        | df_disp["clean_plate"].str.contains(q_norm, na=False)
                        | df_disp["vehicle_id"].str.lower().str.contains(q_lower, na=False)
                    )
                    df_disp = df_disp[mask]

                clean_table = pd.DataFrame(
                    {
                        "Mã xe": df_disp["vehicle_id"],
                        "Biển số": df_disp["plate_text"],
                        "Loại xe": df_disp["vehicle_type_vi"],
                        "Lượt": df_disp["direction"].map({"IN": "Vào (IN)", "OUT": "Ra (OUT)"}).fillna("Đang di chuyển"),
                        "Thời điểm": df_disp["event_time_sec"].map(lambda s: f"{float(s):.1f}s"),
                        "Loại vé": df_disp["ticket_type"],
                        "Phí (VNĐ)": df_disp["fee_vnd"].map(lambda v: f"{int(v):,} đ" if int(v) > 0 else "0 đ"),
                        "Trạng thái Barie": df_disp["barrier_status"],
                    }
                )
                st.dataframe(clean_table, use_container_width=True, hide_index=True)

                plates_with_crops = [
                    r for r in df_disp.to_dict("records")
                    if r.get("crop_path") and Path(r["crop_path"]).exists()
                ]
                if plates_with_crops:
                    st.markdown("**Ảnh crop biển số sắc nét nhất theo Mã xe:**")
                    cols = st.columns(min(4, len(plates_with_crops)))
                    for i, rec in enumerate(plates_with_crops):
                        with cols[i % len(cols)]:
                            st.image(
                                rec["crop_path"],
                                caption=f"{rec['vehicle_id']} • {rec['plate_text']} ({rec['vehicle_type_vi']})",
                                use_container_width=True,
                            )
            else:
                st.info("Chưa có biển số nào đạt đủ tiêu chuẩn hợp lệ VN & độ nét ở lượt chạy này.")

            if show_unrecognized and unrecognized_records:
                st.markdown("**Xe chưa đọc rõ biển / Lỗi chất lượng ảnh:**")
                df_unk = pd.DataFrame(unrecognized_records)
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Mã tạm": df_unk["vehicle_id"],
                            "Loại xe": df_unk["vehicle_type_vi"],
                            "Chuỗi tạm": df_unk["plate_text"].replace("", "(Không thấy biển)"),
                            "Số phiếu": df_unk["votes"],
                            "Độ nét": df_unk["sharpness"],
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            st.divider()
            st.subheader("💳 Tính phí & Mở Barie nhanh theo Biển số")
            plate_options = sorted({r["plate_text"] for r in parking_records}) if parking_records else []
            s1, s2, s3, s4 = st.columns([2, 1.5, 1, 1])
            with s1:
                if plate_options:
                    selected_opt = st.selectbox("Chọn biển số vừa nhận diện (hoặc nhập mới)", options=["(Tự nhập biển số)"] + plate_options)
                else:
                    selected_opt = "(Tự nhập biển số)"
                if selected_opt == "(Tự nhập biển số)":
                    sim_plate_input = st.text_input("Nhập biển số kiểm tra", value="29C-272.23")
                else:
                    sim_plate_input = selected_opt
            with s2:
                default_veh = "motorcycle"
                if parking_records:
                    matched = [r for r in parking_records if r["plate_text"] == sim_plate_input]
                    if matched:
                        default_veh = matched[0]["vehicle_type"]
                sim_veh = st.selectbox(
                    "Loại xe",
                    options=["motorcycle", "car", "bus", "truck"],
                    index=["motorcycle", "car", "bus", "truck"].index(default_veh) if default_veh in ("motorcycle", "car", "bus", "truck") else 0,
                    format_func=translate_vehicle_type,
                )
            with s3:
                sim_hours = st.number_input("Số giờ gửi", min_value=1, max_value=72, value=1, step=1)
            with s4:
                sim_dir = st.selectbox("Hướng cổng", options=["OUT", "IN"], format_func=lambda x: "Xe RA" if x == "OUT" else "Xe VÀO")

            norm_sim = normalize_vn_plate(sim_plate_input, vehicle_class=sim_veh)
            sim_gate = evaluate_plate_gate(
                plate_text=norm_sim.formatted_text or sim_plate_input,
                is_valid_vn=norm_sim.is_valid,
                vehicle_type=sim_veh,
                direction=sim_dir,
                config=parking_cfg_obj,
                duration_sec=float(sim_hours) * 3600.0,
            )
            if sim_gate["barrier_open"]:
                st.success(
                    f"**Biển số `{norm_sim.formatted_text or sim_plate_input}`** | Loại vé: **{sim_gate['ticket_type']}** | "
                    f"Phí gửi: **{sim_gate['fee_vnd']:,} đ** → **{sim_gate['barrier_status']}**"
                )
            else:
                st.error(
                    f"**Biển số `{sim_plate_input}`** | Loại vé: **{sim_gate['ticket_type']}** → **{sim_gate['barrier_status']}**"
                )

            with st.expander("🔍 Chi tiết kỹ thuật & Tải báo cáo CSV", expanded=False):
                if parking_records:
                    df_tech = pd.DataFrame(parking_records)[
                        ["vehicle_id", "plate_text", "track_ids", "votes", "confidence", "sharpness"]
                    ]
                    st.dataframe(df_tech, use_container_width=True, hide_index=True)

                csv_file = Path(vid_res.csv_path)
                if csv_file.exists():
                    st.download_button(
                        "⬇️ Tải xuống báo cáo CSV",
                        data=csv_file.read_bytes(),
                        file_name="parking_gate_report.csv",
                        mime="text/csv",
                    )

    with tab_eval:
        _render_training_dashboard()
        st.divider()
        _render_quick_ablation(
            config=config,
            ocr_choice=ocr_choice,
            veh_conf=veh_conf,
            plate_conf=plate_conf,
            char_conf=char_conf,
            force_2line=force_2line,
            plate_weight_path=plate_weight_path,
            char_weight_path=char_weight_path,
        )

        report_md = OUTPUTS_DIR / "ablation_report.md"
        if report_md.exists():
            st.divider()
            st.subheader("3. Báo cáo Ablation trên tập Test đầy đủ")
            st.markdown(report_md.read_text(encoding="utf-8"))
        else:
            with st.expander("3. Chạy Ablation Study đầy đủ trên tập Test có nhãn (CLI tùy chọn)", expanded=False):
                st.markdown(
                    """
Nếu bạn có thư mục ảnh test kèm file đáp án `data/test_labels.csv` (`image_path,ground_truth`), chạy lệnh sau để xuất `outputs/ablation_report.md`:
```bash
python scripts/evaluate.py --labels-csv data/test_labels.csv --ablation
```
- **Model 1 (`YOLO11n-seg`)**: train 80 epoch trên bộ `duydieunguyen/licenseplates` (3.433 train / 1.145 val).
- **Model 2 (`YOLO11n`)**: train 80 epoch nhận diện 30 ký tự biển số VN (3.066 train / 767 val, tắt lật ảnh `fliplr=0.0`).
                    """
                )


if __name__ == "__main__":
    main()
