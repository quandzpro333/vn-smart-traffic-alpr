"""Streamlit Dark Operator Console for Vietnamese Vehicle Detection & License Plate Recognition."""

from __future__ import annotations

import html
import importlib
import inspect
import tempfile
import uuid
from pathlib import Path

import numpy as np
import streamlit as st
import yaml

try:
    import cv2
except ImportError:
    cv2 = None

from src.plate_registry import normalize_plate_key, translate_plate_type, translate_vehicle_type
from src.pipeline import SmartTrafficALPRPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"

PIPELINE_CACHE_VERSION = "v4_clean_alpr"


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


def _get_sample_videos() -> list[tuple[str, Path]]:
    """Return available built-in sample videos in prioritized label order."""
    labeled: list[tuple[str, Path]] = []
    preferred = [
        ("test_6.mp4", "Xe máy 2 chiều (test_6.mp4)"),
        ("test_1.mp4", "Ô tô & Xe máy 2 chiều (test_1.mp4)"),
        ("test_2.mp4", "Luồng xe hỗn hợp (test_2.mp4)"),
    ]
    seen: set[str] = set()
    for fname, label in preferred:
        path = SAMPLES_DIR / fname
        if path.exists():
            labeled.append((label, path))
            seen.add(fname)
    if SAMPLES_DIR.exists():
        for path in sorted(SAMPLES_DIR.glob("*.mp4")):
            if path.name not in seen:
                labeled.append((path.name, path))
    return labeled


def _ensure_fresh_pipeline_class():
    import src.counter as counter_mod
    import src.plate_detector as plate_mod
    import src.plate_registry as registry_mod
    import src.pipeline as pipeline_mod

    cls = pipeline_mod.SmartTrafficALPRPipeline
    upd_params = inspect.signature(cls.update_runtime_params).parameters
    vid_params = inspect.signature(cls.process_video).parameters
    if "force_2line" not in upd_params or "draw_line" not in vid_params or "parking_config" in vid_params:
        importlib.reload(counter_mod)
        importlib.reload(plate_mod)
        importlib.reload(registry_mod)
        importlib.reload(pipeline_mod)
        cls = pipeline_mod.SmartTrafficALPRPipeline
    return cls


@st.cache_resource(show_spinner="Đang nạp mô hình vào bộ nhớ...")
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
    if (
        "force_2line" not in inspect.signature(pipeline.update_runtime_params).parameters
        or "draw_line" not in inspect.signature(pipeline.process_video).parameters
        or "parking_config" in inspect.signature(pipeline.process_video).parameters
    ):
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


def _inject_dark_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');
        :root {
            --bg: #09090B;
            --surface: #111113;
            --surface-2: #18181B;
            --border: #27272A;
            --border-strong: #3F3F46;
            --fg: #FAFAFA;
            --muted: #A1A1AA;
            --subtle: #71717A;
            --btn-bg: #FAFAFA;
            --btn-fg: #09090B;
            --ok: #22C55E;
            --warn: #F59E0B;
            --hover: rgba(255, 255, 255, 0.03);
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: var(--bg);
            color: var(--fg);
        }
        .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button,
        .lp-topbar, .lp-heading, .lp-table,
        .lp-strip-lbl, .lp-status-inline, .lp-standby-msg, .lp-empty-box {
            font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        footer {
            visibility: hidden;
        }
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }
        section[data-testid="stSidebar"] {
            background-color: var(--surface);
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp span,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: var(--fg);
        }
        .stApp [data-testid="stCaptionContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: var(--muted);
            font-size: 0.82rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 6px !important;
            box-shadow: none !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            border-bottom: 1px solid var(--border);
            gap: 4px;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 500;
            padding: 8px 14px;
            border-bottom: 2px solid transparent;
            background: transparent;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--fg);
            font-weight: 600;
            border-bottom: 2px solid var(--fg);
        }
        .stButton button[kind="primary"] {
            background-color: var(--btn-bg);
            color: var(--btn-fg);
            border: 1px solid var(--btn-bg);
            border-radius: 6px;
            font-weight: 600;
            box-shadow: none;
        }
        .stButton button[kind="primary"] p,
        .stButton button[kind="primary"] span {
            color: var(--btn-fg);
        }
        .stButton button[kind="secondary"],
        .stDownloadButton button {
            background-color: var(--surface-2);
            color: var(--fg);
            border: 1px solid var(--border-strong);
            border-radius: 6px;
            font-weight: 500;
            box-shadow: none;
        }
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        div[data-baseweb="select"] > div {
            background-color: var(--bg) !important;
            color: var(--fg) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 6px !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--surface-2);
            border: 1px dashed var(--border-strong);
            border-radius: 6px;
        }
        [data-testid="stExpander"] {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 6px;
        }

        /* Flat dark operator components */
        .lp-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            min-height: 40px;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }
        .lp-title-row {
            display: flex;
            align-items: baseline;
            gap: 8px;
            flex-wrap: wrap;
        }
        .lp-title {
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--fg);
            letter-spacing: -0.015em;
        }
        .lp-crumb {
            font-size: 0.85rem;
            color: var(--subtle);
        }
        .lp-status-inline {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-size: 0.82rem;
            color: var(--muted);
            font-weight: 500;
        }
        .lp-dot {
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .lp-heading {
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--fg);
            margin-bottom: 10px;
        }
        .lp-strip {
            display: grid;
            grid-auto-flow: column;
            grid-auto-columns: minmax(0, 1fr);
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--bg);
            margin-bottom: 12px;
        }
        .lp-strip-cell {
            padding: 9px 12px;
            border-right: 1px solid var(--border);
        }
        .lp-strip-cell:last-child {
            border-right: none;
        }
        .lp-strip-lbl {
            font-size: 0.76rem;
            color: var(--muted);
            margin-bottom: 2px;
        }
        .lp-strip-val {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.2rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            color: var(--fg);
        }
        @media (max-width: 768px) {
            .lp-strip {
                grid-auto-flow: row;
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .lp-strip-cell {
                border-bottom: 1px solid var(--border);
            }
        }
        .lp-plate {
            display: inline-block;
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-weight: 700;
            font-size: 0.84rem;
            letter-spacing: 0.05em;
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid var(--border-strong);
            background: var(--surface-2);
            color: var(--fg);
            white-space: nowrap;
        }
        .lp-uid {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            color: var(--muted);
            font-weight: 600;
        }
        .lp-viewport {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            background: #000000;
            border: 1px solid var(--border);
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 24px;
            text-align: center;
        }
        .lp-cam-tag {
            position: absolute;
            top: 10px;
            left: 12px;
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.72rem;
            color: #A1A1AA;
            letter-spacing: 0.04em;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .lp-standby-msg {
            font-size: 0.86rem;
            color: #71717A;
            max-width: 440px;
            line-height: 1.5;
        }
        .lp-divider {
            height: 1px;
            background: var(--border);
            margin: 12px 0;
        }
        .lp-event-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 7px 0;
            border-bottom: 1px solid var(--border);
            font-size: 0.82rem;
            flex-wrap: wrap;
        }
        .lp-event-row:last-child {
            border-bottom: none;
        }
        .lp-table-wrap {
            width: 100%;
            overflow-x: auto;
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--bg);
        }
        .lp-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: var(--fg);
        }
        .lp-table th {
            text-align: left;
            font-size: 0.76rem;
            font-weight: 500;
            color: var(--muted);
            padding: 8px 12px;
            border-bottom: 1px solid var(--border);
            background: var(--surface);
            white-space: nowrap;
        }
        .lp-table td {
            padding: 9px 12px;
            border-bottom: 1px solid var(--border);
            color: var(--fg);
            font-variant-numeric: tabular-nums;
            vertical-align: middle;
            white-space: nowrap;
        }
        .lp-table tbody tr:last-child td {
            border-bottom: none;
        }
        .lp-table tbody tr:hover {
            background: var(--hover);
        }
        .lp-num {
            text-align: right !important;
        }
        .lp-empty-box {
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--surface);
            padding: 36px 24px;
            text-align: center;
            color: var(--muted);
            font-size: 0.86rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plate_code_html(plate_text: str) -> str:
    return f'<span class="lp-plate">{html.escape(plate_text or "?")}</span>'


def _valid_dot_html(is_valid: bool) -> str:
    color = "var(--ok)" if is_valid else "var(--warn)"
    label = "Hợp lệ VN" if is_valid else "Chưa khớp mẫu VN"
    return (
        f'<span class="lp-status-inline">'
        f'<span class="lp-dot" style="background:{color};"></span>'
        f'<span style="color:var(--fg);font-weight:500;">{label}</span>'
        f'</span>'
    )


def _render_top_bar(ai_ready: bool) -> None:
    dot_color = "var(--ok)" if ai_ready else "var(--warn)"
    status_label = "Sẵn sàng" if ai_ready else "Thiếu weights"
    st.markdown(
        f"""
        <div class="lp-topbar">
            <div class="lp-title-row">
                <span class="lp-title">Nhận diện phương tiện &amp; Biển số</span>
                <span class="lp-crumb">/ VN-ALPR</span>
            </div>
            <span class="lp-status-inline">
                <span class="lp-dot" style="background:{dot_color};"></span>
                <span>{html.escape(status_label)}</span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_strip(items: list[tuple[str, str, str]]) -> None:
    """Render a flat bordered horizontal strip of metrics: (label, value, color)."""
    cells: list[str] = []
    for label, value, color in items:
        style = f"color:{html.escape(color)};" if color else ""
        cells.append(
            f'<div class="lp-strip-cell">'
            f'<div class="lp-strip-lbl">{html.escape(label)}</div>'
            f'<div class="lp-strip-val" style="{style}">{html.escape(value)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="lp-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _render_html_table(
    headers: list[str],
    rows: list[list[str]],
    align_right_cols: set[int] | None = None,
) -> None:
    right_cols = align_right_cols or set()
    ths = "".join(
        f'<th class="{"lp-num" if idx in right_cols else ""}">{html.escape(h)}</th>'
        for idx, h in enumerate(headers)
    )
    trs: list[str] = []
    for row in rows:
        tds = "".join(
            f'<td class="{"lp-num" if idx in right_cols else ""}">{cell}</td>'
            for idx, cell in enumerate(row)
        )
        trs.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="lp-table-wrap"><table class="lp-table"><thead><tr>{ths}</tr></thead>'
        f'<tbody>{"".join(trs)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Nhận diện phương tiện & Biển số · VN-ALPR",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_dark_css()

    config = _load_config()
    models_cfg = config.get("models", {})
    det_cfg = config.get("detection", {})
    geo_cfg = config.get("geometry", {})
    cnt_cfg = config.get("counting", {})
    vote_cfg = config.get("voting", {})

    plate_weight_path = _resolve_path(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt"))
    char_weight_path = _resolve_path(models_cfg.get("char_det_model", "weights/char_det_best.pt"))
    ai_ready = plate_weight_path.exists() and char_weight_path.exists()

    with st.sidebar:
        st.markdown("### Cấu hình AI")
        dot_color = "#22C55E" if ai_ready else "#F59E0B"
        status_txt = "Sẵn sàng" if ai_ready else "Thiếu weights"
        st.markdown(
            f'<div class="lp-status-inline" style="margin:2px 0 12px 0;">'
            f'<span class="lp-dot" style="background:{dot_color};"></span>'
            f'<span>Mô hình AI: {html.escape(status_txt)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        frame_stride = st.radio(
            "Tốc độ xử lý",
            options=[1, 2, 3],
            index=1,
            horizontal=True,
            format_func=lambda x: f"{x}x",
            help="2x–3x nhảy khung hình để tăng tốc độ gấp 2–3 lần trên CPU.",
        )

        force_2line = st.checkbox(
            "Chỉ nhận biển 2 dòng",
            value=bool(geo_cfg.get("force_2line", False)),
            help="Bật khi chỉ xử lý biển 2 dòng; tắt để nhận cả biển ô tô 1 dòng.",
        )
        enable_warp = st.checkbox("Kéo phẳng 4 góc", value=True)
        enable_enhancement = st.checkbox("Tăng cường sáng CLAHE", value=False)

        with st.expander("Cài đặt nâng cao", expanded=False):
            ocr_choice = st.selectbox(
                "Backend OCR",
                options=["yolo_char", "fast_plate_ocr"],
                format_func=lambda x: "YOLO Char Det" if x == "yolo_char" else "Fast-Plate-OCR",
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
            veh_conf = st.slider("Ngưỡng phát hiện xe", 0.15, 0.85, float(det_cfg.get("vehicle_conf", 0.35)), 0.05)
            plate_conf = st.slider("Ngưỡng tách biển", 0.15, 0.85, float(det_cfg.get("plate_conf", 0.35)), 0.05)
            char_conf = st.slider("Ngưỡng đọc ký tự", 0.15, 0.85, float(det_cfg.get("char_conf", 0.35)), 0.05)

    config["detection"]["vehicle_conf"] = veh_conf
    config["detection"]["plate_conf"] = plate_conf
    config["detection"]["char_conf"] = char_conf
    config["geometry"]["enable_perspective_warp"] = enable_warp
    config["geometry"]["enable_enhancement"] = enable_enhancement
    config["geometry"]["force_2line"] = force_2line
    config["counting"]["roi_y_min"] = roi_y_range[0]
    config["counting"]["roi_y_max"] = roi_y_range[1]
    config["counting"]["frame_stride"] = frame_stride
    config["voting"]["min_sharpness"] = min_sharpness
    config["models"]["plate_seg_model"] = str(plate_weight_path)
    config["models"]["char_det_model"] = str(char_weight_path)

    _render_top_bar(ai_ready=ai_ready)

    tab_vid, tab_img = st.tabs(["Phân tích video", "Kiểm tra ảnh"])

    with tab_vid:
        sample_videos = _get_sample_videos()
        sample_map = {lbl: path for lbl, path in sample_videos}
        with st.container(border=True):
            c_up, c_opt, c_btn = st.columns([2.2, 1.4, 0.9], gap="medium")
            with c_up:
                uploaded_vid = st.file_uploader(
                    "Tải lên video (.mp4, .avi, .mov, .mkv)",
                    type=["mp4", "avi", "mov", "mkv"],
                )
            with c_opt:
                max_frames_opt = st.number_input(
                    "Giới hạn khung hình (0 = hết)",
                    min_value=0,
                    max_value=20000,
                    value=0,
                    step=50,
                )
                sample_choice = st.selectbox(
                    "Video mẫu có sẵn",
                    options=["Không dùng"] + list(sample_map.keys()),
                )
                selected_sample_path = sample_map.get(sample_choice)
            with c_btn:
                st.write("")
                st.write("")
                run_video_clicked = st.button(
                    "Bắt đầu phân tích",
                    type="primary",
                    disabled=not (uploaded_vid is not None or selected_sample_path is not None),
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
                    elif selected_sample_path is not None:
                        in_video = selected_sample_path
                    else:
                        in_video = None

                    if in_video is not None:
                        run_id = uuid.uuid4().hex[:10]
                        run_out_dir = OUTPUTS_DIR / "runs" / run_id
                        run_out_dir.mkdir(parents=True, exist_ok=True)
                        out_video = run_out_dir / "annotated.mp4"
                        out_csv = run_out_dir / "plates.csv"
                        crops_dir = run_out_dir / "crops"

                        progress_bar = st.progress(0, text="Đang phân tích luồng video...")

                        def _on_progress(curr: int, total: int) -> None:
                            pct = min(100, int((curr / max(total, 1)) * 100))
                            progress_bar.progress(pct, text=f"Đang xử lý khung hình {curr}/{total}...")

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
                                max_frames=int(max_frames_opt) if max_frames_opt > 0 else None,
                                progress_callback=_on_progress,
                                frame_stride=int(frame_stride),
                                min_sharpness=float(min_sharpness),
                                roi_y_range=roi_y_range,
                                draw_hud=False,
                                draw_line=False,
                            )
                            progress_bar.progress(100, text="Hoàn tất phân tích.")
                            st.session_state["last_video_result"] = vid_res
                        except Exception as exc:
                            st.error(f"Lỗi khi xử lý video: {exc}")

        vid_res = st.session_state.get("last_video_result")
        tracked_counts = (getattr(vid_res, "tracked_counts", {}) or {}) if vid_res is not None else {}
        recognized_records = (getattr(vid_res, "recognized_records", []) or []) if vid_res is not None else []
        unrecognized_records = (getattr(vid_res, "unrecognized_records", []) or []) if vid_res is not None else []

        col_vid, col_rail = st.columns([1.9, 1.0], gap="medium")
        with col_vid:
            with st.container(border=True):
                if vid_res is None:
                    st.markdown(
                        """
                        <div class="lp-viewport">
                            <div class="lp-cam-tag">
                                <span class="lp-dot" style="background:#71717A;"></span>
                                <span>VIDEO · STANDBY</span>
                            </div>
                            <div class="lp-standby-msg">
                                Chưa có luồng video. Tải lên video hoặc chọn một video mẫu có sẵn ở trên để bắt đầu nhận diện xe và biển số.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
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
                            f"{vid_res.total_frames} khung hình · {getattr(vid_res, 'frame_stride', 1)}x · {vid_res.processing_fps:.1f} FPS"
                        )
                        c_dl.download_button(
                            "Tải video (.mp4)",
                            data=vid_file.read_bytes(),
                            file_name="alpr_annotated.mp4",
                            mime="video/mp4",
                            **_STRETCH_KW,
                        )

        with col_rail:
            with st.container(border=True):
                st.markdown('<div class="lp-heading">Kết quả nhận diện</div>', unsafe_allow_html=True)
                _render_metric_strip(
                    [
                        ("Biển đã nhận", str(len(recognized_records)), "var(--ok)"),
                        ("Xe theo dõi", str(tracked_counts.get("total", len(vid_res.vehicle_records) if vid_res else 0)), ""),
                        ("Tốc độ (FPS)", f"{vid_res.processing_fps:.1f}" if vid_res else "0.0", ""),
                    ]
                )

                _render_metric_strip(
                    [
                        ("Xe máy", str(tracked_counts.get("motorcycle", 0)), ""),
                        ("Ô tô", str(tracked_counts.get("car", 0)), ""),
                        ("Xe buýt", str(tracked_counts.get("bus", 0)), ""),
                        ("Xe tải", str(tracked_counts.get("truck", 0)), ""),
                    ]
                )

                st.markdown('<div class="lp-divider"></div>', unsafe_allow_html=True)
                st.markdown('<div class="lp-heading">Biển số vừa nhận diện</div>', unsafe_allow_html=True)
                if recognized_records:
                    ev_rows: list[str] = []
                    for rec in reversed(recognized_records[-6:]):
                        conf_pct = int(round(float(rec["confidence"]) * 100))
                        ev_rows.append(
                            f'<div class="lp-event-row">'
                            f'<div style="display:flex;align-items:center;gap:8px;">'
                            f'<span class="lp-uid">{html.escape(rec["vehicle_id"])}</span>'
                            f'{_plate_code_html(rec["plate_text"])}'
                            f'</div>'
                            f'<span style="font-size:0.78rem;color:var(--muted);">'
                            f'{html.escape(rec["vehicle_type_vi"])} · {conf_pct}%'
                            f'</span>'
                            f'</div>'
                        )
                    st.markdown("".join(ev_rows), unsafe_allow_html=True)
                else:
                    st.caption("Chưa có biển số nào được nhận diện.")

        if vid_res is not None:
            sub_log, sub_crops = st.tabs(["Danh sách biển số", "Ảnh biển số sắc nét"])

            with sub_log:
                csv_file = Path(vid_res.csv_path)
                t_col1, t_col2, t_col3 = st.columns([2.2, 1.1, 0.8])
                with t_col1:
                    search_query = st.text_input(
                        "Tìm biển số hoặc mã xe",
                        placeholder="Tìm biển số hoặc mã xe (VD: 29C, XE-01)...",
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
                            "Xuất CSV",
                            data=csv_file.read_bytes(),
                            file_name="alpr_plates.csv",
                            mime="text/csv",
                            **_STRETCH_KW,
                        )

                filtered_records = list(recognized_records)
                if filtered_records and search_query.strip():
                    q_norm = normalize_plate_key(search_query)
                    q_lower = search_query.strip().lower()
                    filtered_records = [
                        r for r in filtered_records
                        if (q_lower in r["plate_text"].lower())
                        or (q_norm and q_norm in r["clean_plate"])
                        or (q_lower in r["vehicle_id"].lower())
                    ]

                if filtered_records:
                    table_rows = [
                        [
                            f'<span class="lp-uid">{html.escape(r["vehicle_id"])}</span>',
                            _plate_code_html(r["plate_text"]),
                            html.escape(r["vehicle_type_vi"]),
                            html.escape(f"{float(r['event_time_sec']):.1f}s"),
                            html.escape(str(r["votes"])),
                            html.escape(f"{float(r['confidence']):.2f}"),
                            html.escape(f"{float(r['sharpness']):.1f}"),
                        ]
                        for r in filtered_records
                    ]
                    _render_html_table(
                        headers=["Mã xe", "Biển số", "Loại xe", "Thời điểm", "Số phiếu", "Độ tin cậy", "Độ nét"],
                        rows=table_rows,
                        align_right_cols={3, 4, 5, 6},
                    )
                else:
                    st.info("Chưa có biển số nào đạt đủ tiêu chuẩn hợp lệ VN và độ nét ở lượt chạy này.")

                if show_unrecognized and unrecognized_records:
                    st.markdown('<div class="lp-heading" style="margin-top:14px;">Xe chưa đọc rõ biển</div>', unsafe_allow_html=True)
                    unk_rows = [
                        [
                            f'<span class="lp-uid">{html.escape(str(r["vehicle_id"]))}</span>',
                            html.escape(str(r["vehicle_type_vi"])),
                            html.escape(str(r["plate_text"] or "Không thấy biển")),
                            html.escape(str(r["votes"])),
                            html.escape(str(r["sharpness"])),
                        ]
                        for r in unrecognized_records
                    ]
                    _render_html_table(
                        headers=["Mã tạm", "Loại xe", "Chuỗi tạm", "Số phiếu", "Độ nét"],
                        rows=unk_rows,
                        align_right_cols={3, 4},
                    )

                with st.expander("Chi tiết kỹ thuật (Track IDs)", expanded=False):
                    if recognized_records:
                        tech_rows = [
                            [
                                f'<span class="lp-uid">{html.escape(r["vehicle_id"])}</span>',
                                _plate_code_html(r["plate_text"]),
                                html.escape(str(r["track_ids"])),
                                html.escape(str(r["votes"])),
                                html.escape(f"{float(r['confidence']):.3f}"),
                                html.escape(f"{float(r['sharpness']):.1f}"),
                            ]
                            for r in recognized_records
                        ]
                        _render_html_table(
                            headers=["Mã xe", "Biển số", "Track IDs", "Votes", "Confidence", "Sharpness"],
                            rows=tech_rows,
                            align_right_cols={3, 4, 5},
                        )

            with sub_crops:
                plates_with_crops = [
                    r for r in recognized_records
                    if r.get("crop_path") and Path(r["crop_path"]).exists()
                ]
                if plates_with_crops:
                    cols = st.columns(min(4, len(plates_with_crops)))
                    for i, rec in enumerate(plates_with_crops):
                        with cols[i % len(cols)]:
                            st.image(
                                rec["crop_path"],
                                caption=f"{rec['vehicle_id']} · {rec['plate_text']} · {rec['vehicle_type_vi']}",
                                **_STRETCH_KW,
                            )
                else:
                    st.info("Chưa có ảnh biển số sắc nét nào được lưu.")

    with tab_img:
        sample_img_path = SAMPLES_DIR / "sample_frame.png"
        with st.container(border=True):
            col_up, col_smp = st.columns([2.8, 1.2], gap="medium")
            with col_up:
                uploaded_imgs = st.file_uploader(
                    "Tải lên ảnh phương tiện (.jpg, .png, .webp)",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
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
                <div class="lp-empty-box">
                    Tải ảnh phương tiện hoặc tick <strong>Dùng ảnh mẫu (sample_frame.png)</strong> ở trên để kiểm tra tách 4 góc, kéo phẳng phối cảnh và đọc biển số.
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
                                f'<strong style="font-size:0.9rem;">{html.escape(img_name)}</strong>'
                                f'<span class="lp-uid">{res.latency_ms:.1f} ms</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            col_main, col_detail = st.columns([1.55, 1.15], gap="medium")
                            with col_main:
                                st.image(
                                    _bgr_to_rgb(res.annotated_bgr),
                                    caption="Ảnh gốc và kết quả polygon 4 góc",
                                    **_STRETCH_KW,
                                )

                            with col_detail:
                                if not res.plates:
                                    st.info("Không phát hiện biển số nào trong ảnh.")
                                for idx, plate in enumerate(res.plates, start=1):
                                    valid_dot = _valid_dot_html(plate.ocr.is_valid)
                                    st.markdown(
                                        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;padding-bottom:6px;border-bottom:1px solid var(--border);margin-bottom:6px;">'
                                        f'<div style="display:flex;align-items:center;gap:8px;">'
                                        f'<span class="lp-uid">#{idx}</span>'
                                        f'{_plate_code_html(plate.ocr.formatted_text or "?")}'
                                        f'</div>'
                                        f'{valid_dot}'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.caption(
                                        f"{translate_plate_type(plate.plate_type)} · Conf {plate.ocr.confidence:.2f} · Độ nét {plate.sharpness:.1f}"
                                    )
                                    c1, c2 = st.columns(2)
                                    with c1:
                                        st.image(_bgr_to_rgb(plate.raw_crop), caption="Ảnh gốc", **_STRETCH_KW)
                                    with c2:
                                        st.image(_bgr_to_rgb(plate.enhanced_plate), caption="Kéo phẳng 4 góc", **_STRETCH_KW)
                                    if idx < len(res.plates):
                                        st.markdown('<div class="lp-divider"></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
