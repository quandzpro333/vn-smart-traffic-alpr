"""Streamlit Web Demo for SmartPark VN — Fixed-Camera Smart Parking & Plate Recognition."""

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

PIPELINE_CACHE_VERSION = "v2_smart_parking"


def _streamlit_stretch_kw() -> dict:
    nums: list[int] = []
    for part in str(st.__version__).split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    ver = tuple(nums[:2]) if len(nums) >= 2 else (1, 0)
    return {"width": "stretch"} if ver >= (1, 50) else {"use_container_width": True}


_STRETCH_KW = _streamlit_stretch_kw()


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
        f'style="width:100%;height:auto;background:#ffffff;border:1px solid #E2E8F0;border-radius:10px;padding:8px;" />',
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


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO/OCR vào bộ nhớ...")
def _load_pipeline(
    vehicle_model: str,
    plate_seg_model: str,
    char_det_model: str,
    ocr_backend: str,
    fast_plate_ocr_model: str,
    _base_config: dict,
    cache_version: str = PIPELINE_CACHE_VERSION,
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


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
            color: #64748B;
            padding: 10px 18px;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: #2563EB;
            border-bottom-color: #2563EB;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            border-bottom: 1px solid #E2E8F0;
            gap: 6px;
        }
        .sp-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 14px;
            border-bottom: 1px solid #E2E8F0;
        }
        .sp-brand-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .sp-brand-sub {
            font-size: 0.85rem;
            color: #64748B;
            margin-top: 3px;
        }
        .sp-header-pills {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .sp-section-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
            margin-bottom: 10px;
        }
        .sp-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1.4;
            border: 1px solid transparent;
            white-space: nowrap;
        }
        .sp-pill-ok {
            background: #ECFDF5;
            color: #047857;
            border-color: #A7F3D0;
        }
        .sp-pill-err {
            background: #FEF2F2;
            color: #B91C1C;
            border-color: #FECACA;
        }
        .sp-pill-warn {
            background: #FFFBEB;
            color: #B45309;
            border-color: #FDE68A;
        }
        .sp-pill-info {
            background: #EFF6FF;
            color: #1D4ED8;
            border-color: #BFDBFE;
        }
        .sp-pill-neutral {
            background: #F1F5F9;
            color: #334155;
            border-color: #CBD5E1;
        }
        .sp-plate {
            display: inline-block;
            background: #FFFFFF;
            color: #0F172A;
            border: 1.5px solid #0F172A;
            border-radius: 6px;
            padding: 2px 9px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-weight: 800;
            font-size: 0.86rem;
            letter-spacing: 0.06em;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
        }
        .sp-kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 12px;
        }
        .sp-kpi-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
            margin-top: 8px;
            margin-bottom: 10px;
        }
        .sp-kpi-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
        }
        @media (max-width: 768px) {
            .sp-kpi-grid-4 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .sp-kpi {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 12px;
        }
        .sp-kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 4px;
        }
        .sp-kpi-val {
            font-size: 1.32rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            color: #0F172A;
        }
        .sp-kpi-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 3px;
        }
        .sp-occ-row {
            margin-bottom: 10px;
        }
        .sp-occ-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.80rem;
            color: #334155;
            margin-bottom: 4px;
        }
        .sp-occ-track {
            width: 100%;
            height: 6px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .sp-occ-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.2s ease;
        }
        .sp-feed-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 8px 10px;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            background: #F8FAFC;
            margin-bottom: 6px;
            flex-wrap: wrap;
        }
        .sp-feed-left {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .sp-uid {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.76rem;
            font-weight: 700;
            color: #475569;
            background: #E2E8F0;
            padding: 2px 6px;
            border-radius: 4px;
        }
        .sp-decision-banner {
            border-radius: 10px;
            padding: 12px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 8px;
        }
        .sp-decision-ok {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
        }
        .sp-decision-err {
            background: #FEF2F2;
            border: 1px solid #FECACA;
        }
        .sp-empty {
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            background: #FFFFFF;
            padding: 28px 24px;
            text-align: center;
            margin-top: 8px;
        }
        .sp-empty-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 6px;
        }
        .sp-empty-desc {
            font-size: 0.88rem;
            color: #64748B;
            max-width: 680px;
            margin: 0 auto 16px auto;
        }
        .sp-steps {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .sp-step {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 0.82rem;
            color: #334155;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _clean_barrier_label(status_text: str) -> str:
    txt = str(status_text or "").strip()
    for prefix in ("🟢 ", "🔴 ", "🟡 ", "🟢", "🔴", "🟡"):
        if txt.startswith(prefix):
            txt = txt[len(prefix) :].strip()
    return txt


def _plate_badge_html(plate_text: str) -> str:
    safe = html.escape(plate_text or "?")
    return f'<span class="sp-plate">{safe}</span>'


def _status_pill_html(status_text: str, barrier_open: bool, is_waiting: bool = False) -> str:
    clean = _clean_barrier_label(status_text)
    if is_waiting or "Chờ qua vạch" in clean:
        cls = "sp-pill-warn"
    elif barrier_open:
        cls = "sp-pill-ok"
    else:
        cls = "sp-pill-err"
    return f'<span class="sp-pill {cls}">{html.escape(clean)}</span>'


def _kpi_card_html(label: str, value: str, sub: str = "", value_color: str = "#0F172A") -> str:
    sub_html = f'<div class="sp-kpi-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="sp-kpi">'
        f'<div class="sp-kpi-label">{html.escape(label)}</div>'
        f'<div class="sp-kpi-val" style="color:{html.escape(value_color)};">{html.escape(value)}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _occupancy_bar_html(label: str, parked: int, capacity: int) -> str:
    cap = max(1, int(capacity))
    pk = max(0, int(parked))
    free = max(0, cap - pk)
    pct = min(100.0, (pk / cap) * 100.0)
    if pct >= 90.0:
        fill = "#DC2626"
    elif pct >= 75.0:
        fill = "#D97706"
    else:
        fill = "#059669"
    return (
        f'<div class="sp-occ-row">'
        f'<div class="sp-occ-meta">'
        f'<span><strong>{html.escape(label)}</strong> · Còn trống <strong>{free}/{cap}</strong></span>'
        f'<span>Đang gửi: {pk}</span>'
        f'</div>'
        f'<div class="sp-occ-track"><div class="sp-occ-fill" style="width:{pct:.1f}%;background:{fill};"></div></div>'
        f'</div>'
    )


def _render_header(ai_ready: bool) -> None:
    ai_pill = (
        '<span class="sp-pill sp-pill-ok">● AI sẵn sàng</span>'
        if ai_ready
        else '<span class="sp-pill sp-pill-warn">● Thiếu weights</span>'
    )
    st.markdown(
        f"""
        <div class="sp-header">
            <div>
                <div class="sp-brand-title">SmartPark VN</div>
                <div class="sp-brand-sub">Hệ thống Quản lý Bãi đỗ xe Thông minh &amp; Nhận diện Biển số 4 góc (Camera cố định)</div>
            </div>
            <div class="sp-header-pills">
                {ai_pill}
                <span class="sp-pill sp-pill-neutral">YOLO11-Seg · ByteTrack · VN-ALPR</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_training_dashboard() -> None:
    df_seg = _load_training_csv(PLATE_REPORT_DIR / "results.csv")
    df_char = _load_training_csv(CHAR_REPORT_DIR / "results.csv")

    if df_seg is None and df_char is None:
        st.info("Chưa có dữ liệu báo cáo trong `outputs/plate_seg_report` và `outputs/char_det_report`.")
        return

    with st.container(border=True):
        st.markdown('<div class="sp-section-label">Tổng quan Huấn luyện 80 Epochs (Google Colab GPU L4)</div>', unsafe_allow_html=True)
        cards: list[str] = []
        if df_seg is not None and not df_seg.empty:
            last_seg = df_seg.iloc[-1]
            cards.append(
                _kpi_card_html(
                    "Model 1 · Box mAP@50",
                    f"{float(last_seg.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%",
                    f"Precision {float(last_seg.get('metrics/precision(B)', 0.0)) * 100:.2f}% · Recall {float(last_seg.get('metrics/recall(B)', 0.0)) * 100:.2f}%",
                    "#2563EB",
                )
            )
            cards.append(
                _kpi_card_html(
                    "Model 1 · Mask mAP@50",
                    f"{float(last_seg.get('metrics/mAP50(M)', 0.0)) * 100:.2f}%",
                    f"mAP@50-95: Box {float(last_seg.get('metrics/mAP50-95(B)', 0.0)) * 100:.1f}% / Mask {float(last_seg.get('metrics/mAP50-95(M)', 0.0)) * 100:.1f}%",
                    "#059669",
                )
            )
        if df_char is not None and not df_char.empty:
            last_char = df_char.iloc[-1]
            peak_map50 = float(df_char["metrics/mAP50(B)"].max()) if "metrics/mAP50(B)" in df_char else 0.0
            cards.append(
                _kpi_card_html(
                    "Model 2 · OCR mAP@50",
                    f"{float(last_char.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%",
                    f"Precision {float(last_char.get('metrics/precision(B)', 0.0)) * 100:.2f}% · Recall {float(last_char.get('metrics/recall(B)', 0.0)) * 100:.2f}%",
                    "#2563EB",
                )
            )
            cards.append(
                _kpi_card_html(
                    "Model 2 · Đỉnh mAP@50",
                    f"{peak_map50 * 100:.2f}%",
                    f"30 ký tự VN · mAP@50-95 {float(last_char.get('metrics/mAP50-95(B)', 0.0)) * 100:.2f}%",
                    "#059669",
                )
            )
        if cards:
            st.markdown(f'<div class="sp-kpi-grid-4">{"".join(cards)}</div>', unsafe_allow_html=True)

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown('<div class="sp-section-label">Model 1 · Tách 4 góc biển số (YOLO11n-seg)</div>', unsafe_allow_html=True)
            if df_seg is not None and "epoch" in df_seg.columns:
                seg_cols = [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_seg.columns]
                seg_plot = df_seg.set_index("epoch")[seg_cols].rename(
                    columns={
                        "metrics/mAP50(B)": "mAP@50 (Box)",
                        "metrics/mAP50-95(B)": "mAP@50-95 (Box)",
                        "val/box_loss": "Val Box Loss",
                    }
                )
                colors = ["#2563EB", "#10B981", "#94A3B8"][: len(seg_plot.columns)]
                st.line_chart(seg_plot, color=colors, **_STRETCH_KW)
    with ch2:
        with st.container(border=True):
            st.markdown('<div class="sp-section-label">Model 2 · Nhận diện 30 ký tự VN (YOLO11n)</div>', unsafe_allow_html=True)
            if df_char is not None and "epoch" in df_char.columns:
                char_cols = [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_char.columns]
                char_plot = df_char.set_index("epoch")[char_cols].rename(
                    columns={
                        "metrics/mAP50(B)": "mAP@50 (Char)",
                        "metrics/mAP50-95(B)": "mAP@50-95 (Char)",
                        "val/box_loss": "Val Box Loss",
                    }
                )
                colors = ["#2563EB", "#10B981", "#94A3B8"][: len(char_plot.columns)]
                st.line_chart(char_plot, color=colors, **_STRETCH_KW)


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
    st.markdown('<div class="sp-section-label">So sánh hiệu quả Kéo phẳng 4 góc (Perspective Warp)</div>', unsafe_allow_html=True)
    sample_img_path = SAMPLES_DIR / "sample_frame.png"
    c_up, c_btn = st.columns([2.6, 1.0])
    with c_up:
        ab_upload = st.file_uploader(
            "Ảnh thử nghiệm (bỏ trống để dùng ảnh mẫu có sẵn)",
            type=["jpg", "jpeg", "png", "webp"],
            key="ablation_upload",
        )
    with c_btn:
        st.write("")
        st.write("")
        run_ab = st.button("Chạy so sánh", type="primary", disabled=not ((ab_upload is not None) or sample_img_path.exists()), **_STRETCH_KW)

    if run_ab:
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
                    "Biển #": i + 1,
                    "OCR Thường": p_no.ocr.formatted_text if p_no else "-",
                    "Conf (Thường)": round(p_no.ocr.confidence, 3) if p_no else 0.0,
                    "Độ nét (Thường)": round(p_no.sharpness, 1) if p_no else 0.0,
                    "OCR Kéo phẳng 4 góc": p_yes.ocr.formatted_text if p_yes else "-",
                    "Conf (4 góc)": round(p_yes.ocr.confidence, 3) if p_yes else 0.0,
                    "Độ nét (4 góc)": round(p_yes.sharpness, 1) if p_yes else 0.0,
                    "Hợp lệ VN": "Đạt" if (p_yes and p_yes.ocr.is_valid) else "Chưa đạt",
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, **_STRETCH_KW)
        else:
            st.info("Không phát hiện biển số nào trong ảnh.")


def main() -> None:
    st.set_page_config(
        page_title="SmartPark VN · Bãi đỗ xe Thông minh",
        page_icon="🅿️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    config = _load_config()
    models_cfg = config.get("models", {})
    det_cfg = config.get("detection", {})
    cnt_cfg = config.get("counting", {})
    vote_cfg = config.get("voting", {})
    park_cfg_raw = config.get("parking", {})

    plate_weight_path = _resolve_path(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt"))
    char_weight_path = _resolve_path(models_cfg.get("char_det_model", "weights/char_det_best.pt"))
    ai_ready = plate_weight_path.exists() and char_weight_path.exists()

    with st.sidebar:
        st.markdown("### Cấu hình Hệ thống")
        sidebar_pill = (
            '<span class="sp-pill sp-pill-ok">● Mô hình AI sẵn sàng</span>'
            if ai_ready
            else '<span class="sp-pill sp-pill-warn">● Thiếu file weights</span>'
        )
        st.markdown(sidebar_pill, unsafe_allow_html=True)
        st.write("")

        st.markdown("**Sức chứa bãi xe**")
        c_cap1, c_cap2 = st.columns(2)
        cap_moto = c_cap1.number_input("Xe máy", min_value=1, max_value=5000, value=int(park_cfg_raw.get("capacity_motorcycle", 50)), step=5)
        cap_car = c_cap2.number_input("Ô tô", min_value=1, max_value=2000, value=int(park_cfg_raw.get("capacity_car", 20)), step=5)

        st.markdown("**Đơn giá vé lượt (VNĐ)**")
        c_fee1, c_fee2 = st.columns(2)
        fee_moto = c_fee1.number_input("Xe máy (đ)", min_value=0, max_value=500000, value=int(park_cfg_raw.get("fee_motorcycle_vnd", 5000)), step=1000)
        fee_car = c_fee2.number_input("Ô tô (đ)", min_value=0, max_value=2000000, value=int(park_cfg_raw.get("fee_car_vnd", 30000)), step=5000)

        frame_stride = st.radio(
            "Tốc độ xử lý",
            options=[1, 2, 3],
            index=1,
            horizontal=True,
            format_func=lambda x: f"{x}x",
            help="2x–3x nhảy khung hình để tăng tốc độ gấp 2–3 lần trên CPU mà vẫn giữ độ chính xác tại cổng bãi xe.",
        )

        with st.expander("Vé tháng & Cảnh báo", expanded=False):
            monthly_text = st.text_area(
                "Biển số Vé tháng (mỗi dòng 1 biển)",
                value="29C-272.23\n59L2-760.74",
                height=78,
            )
            blacklist_text = st.text_area(
                "Danh sách Cảnh báo / Khóa barie",
                value="",
                height=64,
                placeholder="VD: 51A-999.99",
            )

        with st.expander("Camera & AI nâng cao", expanded=False):
            force_2line = st.checkbox(
                "Chỉ nhận biển 2 dòng (Bãi xe máy)",
                value=bool(park_cfg_raw.get("force_2line", False)),
                help="Bật nếu bãi chỉ có xe máy; tắt nếu có cả ô tô biển dài 1 dòng.",
            )
            enable_warp = st.checkbox("Kéo phẳng 4 góc (Perspective Warp)", value=True)
            enable_enhancement = st.checkbox("Tăng cường sáng CLAHE (Hầm tối)", value=False)
            invert_direction = st.checkbox(
                "Đảo chiều Vào / Ra (IN ↔ OUT)",
                value=bool(cnt_cfg.get("invert_direction", False)),
            )
            ocr_choice = st.selectbox(
                "Backend OCR",
                options=["yolo_char", "fast_plate_ocr"],
                format_func=lambda x: "YOLO Char Det (Khuyên dùng)" if x == "yolo_char" else "Fast-Plate-OCR (ONNX)",
            )
            min_sharpness = st.slider(
                "Độ nét tối thiểu (Laplacian)",
                min_value=0.0,
                max_value=50.0,
                value=float(vote_cfg.get("min_sharpness", 12.0)),
                step=2.0,
            )
            roi_y_range = st.slider(
                "Vùng đọc biển ROI (%)",
                min_value=0.0,
                max_value=1.0,
                value=(float(cnt_cfg.get("roi_y_min", 0.15)), float(cnt_cfg.get("roi_y_max", 0.98))),
                step=0.05,
            )
            line_y_ratio = st.slider("Vị trí vạch cổng (Y %)", 0.20, 0.90, float(cnt_cfg.get("line_y_ratio", 0.62)), 0.02)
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

    _render_header(ai_ready=ai_ready)

    tab_vid, tab_img, tab_eval = st.tabs(
        [
            "Giám sát Cổng (Video)",
            "Kiểm tra Ảnh (4 bước)",
            "Hiệu năng & Đánh giá",
        ]
    )

    with tab_vid:
        sample_vid_path = SAMPLES_DIR / "test_1.mp4"
        with st.container(border=True):
            c_up, c_opt, c_btn = st.columns([2.3, 1.1, 0.9], gap="medium")
            with c_up:
                uploaded_vid = st.file_uploader(
                    "Video camera cổng (.mp4, .avi, .mov)",
                    type=["mp4", "avi", "mov", "mkv"],
                )
            with c_opt:
                max_frames_opt = st.number_input(
                    "Giới hạn khung hình (0 = hết)",
                    min_value=0,
                    max_value=20000,
                    value=0,
                    step=50,
                    help="Trên Web Cloud CPU nên thử 150–300 frame trước để xem nhanh.",
                )
                use_sample_vid = False
                if sample_vid_path.exists():
                    use_sample_vid = st.checkbox("Dùng video mẫu (test_1.mp4)", value=False)
            with c_btn:
                st.write("")
                st.write("")
                run_video_clicked = st.button(
                    "Phân tích Video",
                    type="primary",
                    disabled=not (uploaded_vid is not None or use_sample_vid),
                    **_STRETCH_KW,
                )

        if run_video_clicked:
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

        if "last_video_result" not in st.session_state:
            st.markdown(
                """
                <div class="sp-empty">
                    <div class="sp-empty-title">Sẵn sàng giám sát cổng bãi đỗ xe</div>
                    <div class="sp-empty-desc">
                        Tải lên video camera cố định hoặc tick <strong>Dùng video mẫu (test_1.mp4)</strong> ở thanh trên rồi bấm <strong>Phân tích Video</strong> để theo dõi lưu lượng Vào/Ra, đếm chỗ trống và tự động đóng mở barie theo biển số.
                    </div>
                    <div class="sp-steps">
                        <div class="sp-step">1 · Chọn video cổng</div>
                        <div class="sp-step">2 · Theo dõi IN/OUT &amp; Biển số</div>
                        <div class="sp-step">3 · Xuất biên bản &amp; Tính phí</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            vid_res = st.session_state["last_video_result"]
            totals = vid_res.totals
            stats = getattr(vid_res, "parking_stats", {}) or {}
            parking_records = getattr(vid_res, "parking_records", []) or []
            unrecognized_records = getattr(vid_res, "unrecognized_records", []) or []

            col_vid, col_panel = st.columns([1.85, 1.0], gap="medium")
            with col_vid:
                with st.container(border=True):
                    st.markdown('<div class="sp-section-label">Luồng Camera Cổng</div>', unsafe_allow_html=True)
                    vid_file = Path(vid_res.output_video_path)
                    if vid_file.exists():
                        if not getattr(vid_res, "is_h264", True):
                            st.warning(
                                f"Video xuất ra dùng codec `{getattr(vid_res, 'video_codec', 'mp4v')}`. "
                                "Nếu trình duyệt không phát trực tiếp được, hãy tải `.mp4` bên dưới."
                            )
                        st.video(str(vid_file))
                        c_info, c_dl = st.columns([2.2, 1.0])
                        c_info.caption(
                            f"Đã xử lý {vid_res.total_frames} khung hình · Stride {getattr(vid_res, 'frame_stride', 1)}x · {vid_res.processing_fps:.1f} FPS"
                        )
                        c_dl.download_button(
                            "Tải video (.mp4)",
                            data=vid_file.read_bytes(),
                            file_name="parking_gate_annotated.mp4",
                            mime="video/mp4",
                            **_STRETCH_KW,
                        )

            with col_panel:
                with st.container(border=True):
                    st.markdown('<div class="sp-section-label">Giám sát Trực tiếp</div>', unsafe_allow_html=True)
                    kpi_html = "".join(
                        [
                            _kpi_card_html("Tổng lượt", str(totals.get("total", 0))),
                            _kpi_card_html("Vào (IN)", str(totals.get("in", 0)), value_color="#059669"),
                            _kpi_card_html("Ra (OUT)", str(totals.get("out", 0)), value_color="#2563EB"),
                        ]
                    )
                    st.markdown(f'<div class="sp-kpi-grid">{kpi_html}</div>', unsafe_allow_html=True)

                    cap_m = int(stats.get("capacity_motorcycle", cap_moto))
                    parked_m = int(stats.get("parked_moto", 0))
                    cap_c = int(stats.get("capacity_car", cap_car))
                    parked_c = int(stats.get("parked_car", 0))
                    st.markdown(
                        _occupancy_bar_html("Xe máy", parked_m, cap_m)
                        + _occupancy_bar_html("Ô tô", parked_c, cap_c),
                        unsafe_allow_html=True,
                    )

                    summary_html = "".join(
                        [
                            _kpi_card_html("Biển hợp lệ", str(stats.get("recognized_unique_plates", 0))),
                            _kpi_card_html("Doanh thu cổng", f"{int(stats.get('total_revenue_vnd', 0)):,} đ", value_color="#0F172A"),
                        ]
                    )
                    st.markdown(f'<div class="sp-kpi-grid-2">{summary_html}</div>', unsafe_allow_html=True)
                    st.caption(
                        f"Qua vạch: Xe máy {totals.get('motorcycle', 0)} · Ô tô {totals.get('car', 0)} · Bus/Tải {totals.get('bus', 0) + totals.get('truck', 0)}"
                    )

                    if parking_records:
                        st.markdown('<div class="sp-section-label" style="margin-top:10px;">Lượt xe gần nhất</div>', unsafe_allow_html=True)
                        feed_items: list[str] = []
                        for rec in reversed(parking_records[-4:]):
                            pill = _status_pill_html(
                                rec["barrier_status"],
                                bool(rec["barrier_open"]),
                                is_waiting=(rec["direction"] == "-"),
                            )
                            feed_items.append(
                                f'<div class="sp-feed-item">'
                                f'<div class="sp-feed-left"><span class="sp-uid">{html.escape(rec["vehicle_id"])}</span>{_plate_badge_html(rec["plate_text"])}</div>'
                                f'{pill}'
                                f'</div>'
                            )
                        st.markdown("".join(feed_items), unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown('<div class="sp-section-label">Danh sách Phương tiện &amp; Trạng thái Barie</div>', unsafe_allow_html=True)
                csv_file = Path(vid_res.csv_path)
                t_col1, t_col2, t_col3 = st.columns([2.2, 1.1, 0.8])
                with t_col1:
                    search_query = st.text_input(
                        "Tìm biển số hoặc Mã xe",
                        placeholder="VD: 29C, 59P2, XE-01...",
                        label_visibility="collapsed",
                    )
                with t_col2:
                    show_unrecognized = st.checkbox(
                        f"Hiện xe chưa rõ ({len(unrecognized_records)})",
                        value=False,
                    )
                with t_col3:
                    if csv_file.exists():
                        st.download_button(
                            "Tải CSV",
                            data=csv_file.read_bytes(),
                            file_name="parking_gate_report.csv",
                            mime="text/csv",
                            **_STRETCH_KW,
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
                            "Lượt": df_disp["direction"].map({"IN": "Vào (IN)", "OUT": "Ra (OUT)"}).fillna("Chưa qua vạch"),
                            "Thời điểm": df_disp["event_time_sec"].map(lambda s: f"{float(s):.1f}s"),
                            "Loại vé": df_disp["ticket_type"],
                            "Phí (VNĐ)": df_disp["fee_vnd"].map(lambda v: f"{int(v):,} đ" if int(v) > 0 else "0 đ"),
                            "Trạng thái Barie": df_disp["barrier_status"].map(_clean_barrier_label),
                        }
                    )
                    st.dataframe(
                        clean_table,
                        hide_index=True,
                        column_config={
                            "Mã xe": st.column_config.TextColumn(width="small"),
                            "Biển số": st.column_config.TextColumn(width="small"),
                            "Loại xe": st.column_config.TextColumn(width="small"),
                            "Lượt": st.column_config.TextColumn(width="small"),
                            "Thời điểm": st.column_config.TextColumn(width="small"),
                            "Loại vé": st.column_config.TextColumn(width="small"),
                            "Phí (VNĐ)": st.column_config.TextColumn(width="small"),
                            "Trạng thái Barie": st.column_config.TextColumn(width="medium"),
                        },
                        **_STRETCH_KW,
                    )

                    plates_with_crops = [
                        r for r in df_disp.to_dict("records")
                        if r.get("crop_path") and Path(r["crop_path"]).exists()
                    ]
                    if plates_with_crops:
                        st.markdown('<div class="sp-section-label" style="margin-top:12px;">Ảnh biển số sắc nét theo Mã xe</div>', unsafe_allow_html=True)
                        cols = st.columns(min(4, len(plates_with_crops)))
                        for i, rec in enumerate(plates_with_crops):
                            with cols[i % len(cols)]:
                                st.image(
                                    rec["crop_path"],
                                    caption=f"{rec['vehicle_id']} · {rec['plate_text']} ({rec['vehicle_type_vi']})",
                                    **_STRETCH_KW,
                                )
                else:
                    st.info("Chưa có biển số nào đạt đủ tiêu chuẩn hợp lệ VN và độ nét ở lượt chạy này.")

                if show_unrecognized and unrecognized_records:
                    st.markdown('<div class="sp-section-label" style="margin-top:12px;">Xe chưa đọc rõ biển</div>', unsafe_allow_html=True)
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
                        hide_index=True,
                        **_STRETCH_KW,
                    )

                with st.expander("Thông số kỹ thuật (Track IDs, Votes, Confidence, Sharpness)", expanded=False):
                    if parking_records:
                        df_tech = pd.DataFrame(parking_records)[
                            ["vehicle_id", "plate_text", "track_ids", "votes", "confidence", "sharpness"]
                        ]
                        st.dataframe(df_tech, hide_index=True, **_STRETCH_KW)

            with st.container(border=True):
                st.markdown('<div class="sp-section-label">Tra cứu &amp; Tính phí Mở Barie nhanh</div>', unsafe_allow_html=True)
                plate_options = sorted({r["plate_text"] for r in parking_records}) if parking_records else []
                s1, s2, s3, s4 = st.columns([2.0, 1.4, 1.0, 1.0])
                with s1:
                    if plate_options:
                        selected_opt = st.selectbox("Chọn biển số vừa nhận diện", options=["(Tự nhập biển số)"] + plate_options)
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
                    veh_opts = ["motorcycle", "car", "bus", "truck"]
                    sim_veh = st.selectbox(
                        "Loại xe",
                        options=veh_opts,
                        index=veh_opts.index(default_veh) if default_veh in veh_opts else 0,
                        format_func=translate_vehicle_type,
                    )
                with s3:
                    sim_hours = st.number_input("Số giờ gửi", min_value=1, max_value=72, value=1, step=1)
                with s4:
                    sim_dir = st.selectbox("Hướng cổng", options=["OUT", "IN"], format_func=lambda x: "Xe RA" if x == "OUT" else "Xe VÀO")

                norm_sim = normalize_vn_plate(sim_plate_input, vehicle_class=sim_veh)
                display_plate = norm_sim.formatted_text or sim_plate_input
                sim_gate = evaluate_plate_gate(
                    plate_text=display_plate,
                    is_valid_vn=norm_sim.is_valid,
                    vehicle_type=sim_veh,
                    direction=sim_dir,
                    config=parking_cfg_obj,
                    duration_sec=float(sim_hours) * 3600.0,
                )
                banner_cls = "sp-decision-ok" if sim_gate["barrier_open"] else "sp-decision-err"
                pill_html = _status_pill_html(sim_gate["barrier_status"], bool(sim_gate["barrier_open"]))
                st.markdown(
                    f"""
                    <div class="sp-decision-banner {banner_cls}">
                        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                            {_plate_badge_html(display_plate)}
                            <span class="sp-pill sp-pill-neutral">{html.escape(sim_gate['ticket_type'])}</span>
                            <span style="font-size:0.9rem;color:#334155;">Phí gửi xe: <strong>{int(sim_gate['fee_vnd']):,} đ</strong></span>
                        </div>
                        {pill_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_img:
        sample_img_path = SAMPLES_DIR / "sample_frame.png"
        with st.container(border=True):
            col_up, col_dir, col_smp = st.columns([2.4, 1.1, 1.1], gap="medium")
            with col_up:
                uploaded_imgs = st.file_uploader(
                    "Tải lên 1 hoặc nhiều ảnh cổng (.jpg, .png, .webp)",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                )
            with col_dir:
                img_gate_dir = st.selectbox(
                    "Chiều kiểm tra Barie",
                    options=["OUT", "IN"],
                    format_func=lambda x: "Xe RA (Tính phí)" if x == "OUT" else "Xe VÀO bãi",
                )
            with col_smp:
                st.write("")
                st.write("")
                use_sample_img = False
                if sample_img_path.exists():
                    use_sample_img = st.checkbox("Dùng ảnh mẫu (sample_frame.png)", value=False)

        if not (uploaded_imgs or use_sample_img):
            st.markdown(
                """
                <div class="sp-empty">
                    <div class="sp-empty-title">Kiểm thử nhận diện biển số qua 4 bước hình học</div>
                    <div class="sp-empty-desc">
                        Tải ảnh phương tiện hoặc tick <strong>Dùng ảnh mẫu (sample_frame.png)</strong> để xem polygon 4 góc, so sánh ảnh crop thường vs kéo phẳng phối cảnh và kiểm tra trạng thái mở barie.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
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

                        with st.container(border=True):
                            st.markdown(
                                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
                                f'<strong>{html.escape(img_name)}</strong>'
                                f'<span class="sp-pill sp-pill-info">{res.latency_ms:.1f} ms</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            col_main, col_detail = st.columns([1.55, 1.15], gap="medium")
                            with col_main:
                                st.image(
                                    _bgr_to_rgb(res.annotated_bgr),
                                    caption="Ảnh gốc + Polygon 4 góc & Kết quả OCR",
                                    **_STRETCH_KW,
                                )

                            with col_detail:
                                if not res.plates:
                                    st.info("Không phát hiện biển số nào trong ảnh.")
                                for idx, plate in enumerate(res.plates, start=1):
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
                                    with st.container(border=True):
                                        valid_pill = (
                                            '<span class="sp-pill sp-pill-ok">Hợp lệ VN</span>'
                                            if plate.ocr.is_valid
                                            else '<span class="sp-pill sp-pill-warn">Chưa khớp mẫu VN</span>'
                                        )
                                        gate_pill = _status_pill_html(gate["barrier_status"], bool(gate["barrier_open"]))
                                        st.markdown(
                                            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:6px;">'
                                            f'<div style="display:flex;align-items:center;gap:8px;">'
                                            f'<span class="sp-uid">#{idx}</span>{_plate_badge_html(plate.ocr.formatted_text or "?")}{valid_pill}'
                                            f'</div>'
                                            f'{gate_pill}'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )
                                        st.caption(
                                            f"{translate_plate_type(plate.plate_type)} · {gate['ticket_type']} · Conf {plate.ocr.confidence:.2f} · Độ nét {plate.sharpness:.1f}"
                                        )
                                        c1, c2 = st.columns(2)
                                        with c1:
                                            st.image(_bgr_to_rgb(plate.raw_crop), caption="Crop gốc", **_STRETCH_KW)
                                        with c2:
                                            st.image(_bgr_to_rgb(plate.enhanced_plate), caption="Kéo phẳng 4 góc", **_STRETCH_KW)

    with tab_eval:
        _render_training_dashboard()

        sub_plots, sub_ab, sub_cli = st.tabs(
            [
                "Biểu đồ & Ảnh Validation",
                "So sánh Kéo phẳng 4 góc",
                "Báo cáo Ablation CLI",
            ]
        )

        with sub_plots:
            g1, g2 = st.columns(2, gap="medium")
            with g1:
                with st.container(border=True):
                    st.markdown('<div class="sp-section-label">Model 1 · YOLO11n-seg</div>', unsafe_allow_html=True)
                    seg_val = PLATE_REPORT_DIR / "val_batch1_pred.jpg"
                    if seg_val.exists():
                        st.image(str(seg_val), caption="Dự đoán phân đoạn biển số (Validation)", **_STRETCH_KW)
                    _render_svg(PLATE_REPORT_DIR / "results.svg", "Đường cong huấn luyện Model 1")
                    _render_svg(PLATE_REPORT_DIR / "BoxPR_curve.svg", "Precision-Recall Curve Model 1")
                    _render_svg(PLATE_REPORT_DIR / "confusion_matrix_normalized.svg", "Confusion Matrix Model 1")
            with g2:
                with st.container(border=True):
                    st.markdown('<div class="sp-section-label">Model 2 · YOLO11n OCR</div>', unsafe_allow_html=True)
                    char_val = CHAR_REPORT_DIR / "val_batch0_pred.jpg"
                    if char_val.exists():
                        st.image(str(char_val), caption="Dự đoán 30 ký tự VN (Validation)", **_STRETCH_KW)
                    _render_svg(CHAR_REPORT_DIR / "results.svg", "Đường cong huấn luyện Model 2")
                    _render_svg(CHAR_REPORT_DIR / "BoxPR_curve.svg", "Precision-Recall Curve Model 2")
                    _render_svg(CHAR_REPORT_DIR / "confusion_matrix_normalized.svg", "Confusion Matrix Model 2")

        with sub_ab:
            with st.container(border=True):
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

        with sub_cli:
            with st.container(border=True):
                report_md = OUTPUTS_DIR / "ablation_report.md"
                if report_md.exists():
                    st.markdown(report_md.read_text(encoding="utf-8"))
                else:
                    st.markdown(
                        """
**Chạy Ablation Study trên tập test có nhãn (CLI):**

Khi có bộ ảnh test kèm file đáp án `data/test_labels.csv` (`image_path,ground_truth`), chạy lệnh sau để xuất `outputs/ablation_report.md`:
```bash
python scripts/evaluate.py --labels-csv data/test_labels.csv --ablation
```
- **Model 1 (`YOLO11n-seg`)**: train 80 epochs trên `duydieunguyen/licenseplates` (3.433 train / 1.145 val).
- **Model 2 (`YOLO11n`)**: train 80 epochs nhận diện 30 ký tự biển số VN (3.066 train / 767 val, tắt lật ảnh `fliplr=0.0`).
                        """
                    )


if __name__ == "__main__":
    main()
