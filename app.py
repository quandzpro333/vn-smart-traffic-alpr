"""Streamlit Operator Console for Fixed-Camera Smart Parking & Plate Recognition."""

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
    """Render an SVG file via base64 HTML on a clean light plot surface (never st.image)."""
    if not svg_path.exists():
        return
    b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{b64}" alt="{html.escape(caption)}" '
        f'style="width:100%;height:auto;background:#FAFAFA;border:1px solid var(--border);border-radius:6px;padding:8px;" />',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


def _get_sample_videos() -> list[tuple[str, Path]]:
    """Return available built-in sample videos in prioritized label order."""
    labeled: list[tuple[str, Path]] = []
    preferred = [
        ("test_6.mp4", "Xe máy Vào/Ra (test_6.mp4)"),
        ("test_1.mp4", "Ô tô & Xe máy 2 chiều (test_1.mp4)"),
        ("test_2.mp4", "Luồng xe cổng 2 chiều (test_2.mp4)"),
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


def _inject_theme_css(dark_mode: bool) -> None:
    if dark_mode:
        tokens = """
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
            --err: #EF4444;
            --warn: #F59E0B;
            --hover: rgba(255, 255, 255, 0.03);
        """
    else:
        tokens = """
            --bg: #FFFFFF;
            --surface: #FAFAFA;
            --surface-2: #F4F4F5;
            --border: #E4E4E7;
            --border-strong: #D4D4D8;
            --fg: #09090B;
            --muted: #52525B;
            --subtle: #71717A;
            --btn-bg: #18181B;
            --btn-fg: #FAFAFA;
            --ok: #16A34A;
            --err: #DC2626;
            --warn: #D97706;
            --hover: rgba(9, 9, 11, 0.03);
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');
        :root {{
            {tokens}
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--bg);
            color: var(--fg);
        }}
        .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button,
        .lp-topbar, .lp-heading, .lp-table, .lp-decision,
        .lp-bar-meta, .lp-strip-lbl, .lp-status-inline,
        .lp-standby-msg, .lp-empty-box {{
            font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        footer {{
            visibility: hidden;
        }}
        .block-container {{
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: var(--surface);
            border-right: 1px solid var(--border);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1rem;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp span,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: var(--fg);
        }}
        .stApp [data-testid="stCaptionContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: var(--muted);
            font-size: 0.82rem;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 6px !important;
            box-shadow: none !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            border-bottom: 1px solid var(--border);
            gap: 4px;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 500;
            padding: 8px 14px;
            border-bottom: 2px solid transparent;
            background: transparent;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--fg);
            font-weight: 600;
            border-bottom: 2px solid var(--fg);
        }}
        .stButton button[kind="primary"] {{
            background-color: var(--btn-bg);
            color: var(--btn-fg);
            border: 1px solid var(--btn-bg);
            border-radius: 6px;
            font-weight: 600;
            box-shadow: none;
        }}
        .stButton button[kind="primary"] p,
        .stButton button[kind="primary"] span {{
            color: var(--btn-fg);
        }}
        .stButton button[kind="secondary"],
        .stDownloadButton button {{
            background-color: var(--surface-2);
            color: var(--fg);
            border: 1px solid var(--border-strong);
            border-radius: 6px;
            font-weight: 500;
            box-shadow: none;
        }}
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        div[data-baseweb="select"] > div {{
            background-color: var(--bg) !important;
            color: var(--fg) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 6px !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--surface-2);
            border: 1px dashed var(--border-strong);
            border-radius: 6px;
        }}
        [data-testid="stExpander"] {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 6px;
        }}

        /* Utilitarian operator components */
        .lp-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            min-height: 40px;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }}
        .lp-title-row {{
            display: flex;
            align-items: baseline;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .lp-title {{
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--fg);
            letter-spacing: -0.015em;
        }}
        .lp-crumb {{
            font-size: 0.85rem;
            color: var(--subtle);
        }}
        .lp-status-inline {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-size: 0.82rem;
            color: var(--muted);
            font-weight: 500;
        }}
        .lp-dot {{
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .lp-heading {{
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--fg);
            margin-bottom: 10px;
        }}
        .lp-strip {{
            display: grid;
            grid-auto-flow: column;
            grid-auto-columns: minmax(0, 1fr);
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--bg);
            margin-bottom: 12px;
        }}
        .lp-strip-cell {{
            padding: 9px 12px;
            border-right: 1px solid var(--border);
        }}
        .lp-strip-cell:last-child {{
            border-right: none;
        }}
        .lp-strip-lbl {{
            font-size: 0.76rem;
            color: var(--muted);
            margin-bottom: 2px;
        }}
        .lp-strip-val {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.2rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            color: var(--fg);
        }}
        .lp-strip-sub {{
            font-size: 0.74rem;
            color: var(--subtle);
            margin-top: 2px;
        }}
        @media (max-width: 768px) {{
            .lp-strip {{
                grid-auto-flow: row;
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .lp-strip-cell {{
                border-bottom: 1px solid var(--border);
            }}
        }}
        .lp-bar-row {{
            margin-bottom: 10px;
        }}
        .lp-bar-meta {{
            display: flex;
            justify-content: space-between;
            font-size: 0.80rem;
            color: var(--muted);
            margin-bottom: 4px;
            font-variant-numeric: tabular-nums;
        }}
        .lp-bar-track {{
            width: 100%;
            height: 3px;
            background: var(--border);
            border-radius: 2px;
            overflow: hidden;
        }}
        .lp-bar-fill {{
            height: 100%;
            border-radius: 2px;
        }}
        .lp-plate {{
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
        }}
        .lp-uid {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            color: var(--muted);
            font-weight: 600;
        }}
        .lp-viewport {{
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
        }}
        .lp-cam-tag {{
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
        }}
        .lp-standby-msg {{
            font-size: 0.86rem;
            color: #71717A;
            max-width: 420px;
            line-height: 1.5;
        }}
        .lp-divider {{
            height: 1px;
            background: var(--border);
            margin: 12px 0;
        }}
        .lp-event-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 7px 0;
            border-bottom: 1px solid var(--border);
            font-size: 0.82rem;
            flex-wrap: wrap;
        }}
        .lp-event-row:last-child {{
            border-bottom: none;
        }}
        .lp-table-wrap {{
            width: 100%;
            overflow-x: auto;
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--bg);
        }}
        .lp-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: var(--fg);
        }}
        .lp-table th {{
            text-align: left;
            font-size: 0.76rem;
            font-weight: 500;
            color: var(--muted);
            padding: 8px 12px;
            border-bottom: 1px solid var(--border);
            background: var(--surface);
            white-space: nowrap;
        }}
        .lp-table td {{
            padding: 9px 12px;
            border-bottom: 1px solid var(--border);
            color: var(--fg);
            font-variant-numeric: tabular-nums;
            vertical-align: middle;
            white-space: nowrap;
        }}
        .lp-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .lp-table tbody tr:hover {{
            background: var(--hover);
        }}
        .lp-num {{
            text-align: right !important;
        }}
        .lp-decision {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 11px 14px;
            margin-top: 8px;
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--bg);
        }}
        .lp-empty-box {{
            border: 1px solid var(--border);
            border-radius: 6px;
            background: var(--surface);
            padding: 36px 24px;
            text-align: center;
            color: var(--muted);
            font-size: 0.86rem;
        }}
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


def _plate_code_html(plate_text: str) -> str:
    return f'<span class="lp-plate">{html.escape(plate_text or "?")}</span>'


def _status_dot_html(status_text: str, barrier_open: bool, is_waiting: bool = False) -> str:
    clean = _clean_barrier_label(status_text)
    if is_waiting or "Chờ qua vạch" in clean:
        dot_color = "var(--warn)"
    elif barrier_open:
        dot_color = "var(--ok)"
    else:
        dot_color = "var(--err)"
    return (
        f'<span class="lp-status-inline">'
        f'<span class="lp-dot" style="background:{dot_color};"></span>'
        f'<span style="color:var(--fg);font-weight:500;">{html.escape(clean)}</span>'
        f'</span>'
    )


def _render_top_bar(ai_ready: bool) -> None:
    dot_color = "var(--ok)" if ai_ready else "var(--warn)"
    status_label = "Sẵn sàng" if ai_ready else "Thiếu weights"
    st.markdown(
        f"""
        <div class="lp-topbar">
            <div class="lp-title-row">
                <span class="lp-title">Kiểm soát bãi đỗ xe</span>
                <span class="lp-crumb">/ Cổng 01</span>
            </div>
            <span class="lp-status-inline">
                <span class="lp-dot" style="background:{dot_color};"></span>
                <span>{html.escape(status_label)}</span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render a flat bordered horizontal strip of metrics: (label, value, sub, color)."""
    cells: list[str] = []
    for label, value, sub, color in items:
        sub_html = f'<div class="lp-strip-sub">{html.escape(sub)}</div>' if sub else ""
        style = f"color:{html.escape(color)};" if color else ""
        cells.append(
            f'<div class="lp-strip-cell">'
            f'<div class="lp-strip-lbl">{html.escape(label)}</div>'
            f'<div class="lp-strip-val" style="{style}">{html.escape(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="lp-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _render_capacity_bar(label: str, parked: int, capacity: int) -> str:
    cap = max(1, int(capacity))
    pk = max(0, int(parked))
    free = max(0, cap - pk)
    pct = min(100.0, (pk / cap) * 100.0)
    fill = "var(--err)" if pct >= 90.0 else ("var(--warn)" if pct >= 75.0 else "var(--ok)")
    return (
        f'<div class="lp-bar-row">'
        f'<div class="lp-bar-meta">'
        f'<span>{html.escape(label)} · Còn trống <strong style="color:var(--fg);">{free}/{cap}</strong></span>'
        f'<span>Đang gửi {pk}</span>'
        f'</div>'
        f'<div class="lp-bar-track"><div class="lp-bar-fill" style="width:{pct:.1f}%;background:{fill};"></div></div>'
        f'</div>'
    )


def _render_html_table(
    headers: list[str],
    rows: list[list[str]],
    align_right_cols: set[int] | None = None,
) -> None:
    """Render a hairline HTML table matching Linear/Vercel aesthetics in both Dark & Light modes."""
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


def _render_training_dashboard(dark_mode: bool) -> None:
    df_seg = _load_training_csv(PLATE_REPORT_DIR / "results.csv")
    df_char = _load_training_csv(CHAR_REPORT_DIR / "results.csv")

    if df_seg is None and df_char is None:
        st.info("Chưa có dữ liệu báo cáo trong `outputs/plate_seg_report` và `outputs/char_det_report`.")
        return

    with st.container(border=True):
        st.markdown('<div class="lp-heading">Tổng quan huấn luyện 80 epochs (Google Colab L4)</div>', unsafe_allow_html=True)
        items: list[tuple[str, str, str, str]] = []
        if df_seg is not None and not df_seg.empty:
            last_seg = df_seg.iloc[-1]
            items.append(
                (
                    "Model 1 · Box mAP@50",
                    f"{float(last_seg.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%",
                    f"P {float(last_seg.get('metrics/precision(B)', 0.0)) * 100:.2f}% · R {float(last_seg.get('metrics/recall(B)', 0.0)) * 100:.2f}%",
                    "",
                )
            )
            items.append(
                (
                    "Model 1 · Mask mAP@50",
                    f"{float(last_seg.get('metrics/mAP50(M)', 0.0)) * 100:.2f}%",
                    f"mAP@50-95: {float(last_seg.get('metrics/mAP50-95(B)', 0.0)) * 100:.1f}% / {float(last_seg.get('metrics/mAP50-95(M)', 0.0)) * 100:.1f}%",
                    "",
                )
            )
        if df_char is not None and not df_char.empty:
            last_char = df_char.iloc[-1]
            peak_map50 = float(df_char["metrics/mAP50(B)"].max()) if "metrics/mAP50(B)" in df_char else 0.0
            items.append(
                (
                    "Model 2 · OCR mAP@50",
                    f"{float(last_char.get('metrics/mAP50(B)', 0.0)) * 100:.2f}%",
                    f"P {float(last_char.get('metrics/precision(B)', 0.0)) * 100:.2f}% · R {float(last_char.get('metrics/recall(B)', 0.0)) * 100:.2f}%",
                    "",
                )
            )
            items.append(
                (
                    "Model 2 · Đỉnh mAP@50",
                    f"{peak_map50 * 100:.2f}%",
                    f"30 ký tự VN · mAP@50-95 {float(last_char.get('metrics/mAP50-95(B)', 0.0)) * 100:.2f}%",
                    "",
                )
            )
        if items:
            _render_metric_strip(items)

    palette = ["#60A5FA", "#34D399", "#71717A"] if dark_mode else ["#18181B", "#2563EB", "#A1A1AA"]
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown('<div class="lp-heading">Model 1 · Phân đoạn 4 góc (YOLO11n-seg)</div>', unsafe_allow_html=True)
            if df_seg is not None and "epoch" in df_seg.columns:
                seg_cols = [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_seg.columns]
                seg_plot = df_seg.set_index("epoch")[seg_cols].rename(
                    columns={
                        "metrics/mAP50(B)": "mAP@50 (Box)",
                        "metrics/mAP50-95(B)": "mAP@50-95 (Box)",
                        "val/box_loss": "Val Box Loss",
                    }
                )
                st.line_chart(seg_plot, color=palette[: len(seg_plot.columns)], **_STRETCH_KW)
    with ch2:
        with st.container(border=True):
            st.markdown('<div class="lp-heading">Model 2 · Nhận diện 30 ký tự (YOLO11n)</div>', unsafe_allow_html=True)
            if df_char is not None and "epoch" in df_char.columns:
                char_cols = [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss") if c in df_char.columns]
                char_plot = df_char.set_index("epoch")[char_cols].rename(
                    columns={
                        "metrics/mAP50(B)": "mAP@50 (Char)",
                        "metrics/mAP50-95(B)": "mAP@50-95 (Char)",
                        "val/box_loss": "Val Box Loss",
                    }
                )
                st.line_chart(char_plot, color=palette[: len(char_plot.columns)], **_STRETCH_KW)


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
    st.markdown('<div class="lp-heading">So sánh hiệu quả kéo phẳng 4 góc</div>', unsafe_allow_html=True)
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
        run_ab = st.button(
            "Chạy so sánh",
            type="primary",
            disabled=not ((ab_upload is not None) or sample_img_path.exists()),
            **_STRETCH_KW,
        )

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

        rows: list[list[str]] = []
        max_n = max(len(res_no_warp.plates), len(res_warp.plates))
        for i in range(max_n):
            p_no = res_no_warp.plates[i] if i < len(res_no_warp.plates) else None
            p_yes = res_warp.plates[i] if i < len(res_warp.plates) else None
            rows.append(
                [
                    html.escape(str(i + 1)),
                    _plate_code_html(p_no.ocr.formatted_text if p_no else "-"),
                    html.escape(f"{p_no.ocr.confidence:.3f}" if p_no else "0.000"),
                    html.escape(f"{p_no.sharpness:.1f}" if p_no else "0.0"),
                    _plate_code_html(p_yes.ocr.formatted_text if p_yes else "-"),
                    html.escape(f"{p_yes.ocr.confidence:.3f}" if p_yes else "0.000"),
                    html.escape(f"{p_yes.sharpness:.1f}" if p_yes else "0.0"),
                    _status_dot_html("Đạt chuẩn VN" if (p_yes and p_yes.ocr.is_valid) else "Chưa đạt", bool(p_yes and p_yes.ocr.is_valid)),
                ]
            )
        if rows:
            _render_html_table(
                headers=[
                    "Biển",
                    "OCR thường",
                    "Conf (thường)",
                    "Độ nét (thường)",
                    "OCR kéo phẳng",
                    "Conf (4 góc)",
                    "Độ nét (4 góc)",
                    "Đánh giá",
                ],
                rows=rows,
                align_right_cols={2, 3, 5, 6},
            )
        else:
            st.info("Không phát hiện biển số nào trong ảnh.")


def main() -> None:
    st.set_page_config(
        page_title="Kiểm soát bãi đỗ xe · Cổng 01",
        layout="wide",
        initial_sidebar_state="expanded",
    )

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
        theme_choice = st.radio(
            "Giao diện",
            options=["Tối", "Sáng"],
            index=0,
            horizontal=True,
        )
        dark_mode = theme_choice == "Tối"

        dot_color = "#22C55E" if ai_ready else "#F59E0B"
        status_txt = "Sẵn sàng" if ai_ready else "Thiếu weights"
        st.markdown(
            f'<div class="lp-status-inline" style="margin:2px 0 12px 0;">'
            f'<span class="lp-dot" style="background:{dot_color};"></span>'
            f'<span>Mô hình AI: {html.escape(status_txt)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Sức chứa**")
        c_cap1, c_cap2 = st.columns(2)
        cap_moto = c_cap1.number_input("Xe máy", min_value=1, max_value=5000, value=int(park_cfg_raw.get("capacity_motorcycle", 50)), step=5)
        cap_car = c_cap2.number_input("Ô tô", min_value=1, max_value=2000, value=int(park_cfg_raw.get("capacity_car", 20)), step=5)

        st.markdown("**Giá vé lượt (đ)**")
        c_fee1, c_fee2 = st.columns(2)
        fee_moto = c_fee1.number_input("Xe máy (đ)", min_value=0, max_value=500000, value=int(park_cfg_raw.get("fee_motorcycle_vnd", 5000)), step=1000)
        fee_car = c_fee2.number_input("Ô tô (đ)", min_value=0, max_value=2000000, value=int(park_cfg_raw.get("fee_car_vnd", 30000)), step=5000)

        frame_stride = st.radio(
            "Tốc độ xử lý",
            options=[1, 2, 3],
            index=1,
            horizontal=True,
            format_func=lambda x: f"{x}x",
            help="2x–3x nhảy khung hình để tăng tốc độ gấp 2–3 lần trên CPU.",
        )

        with st.expander("Vé tháng & Cảnh báo", expanded=False):
            monthly_text = st.text_area(
                "Biển số vé tháng (mỗi dòng 1 biển)",
                value="29C-272.23\n59L2-760.74",
                height=78,
            )
            blacklist_text = st.text_area(
                "Danh sách cảnh báo (khóa barie)",
                value="",
                height=64,
                placeholder="VD: 51A-999.99",
            )

        with st.expander("Cài đặt camera & AI", expanded=False):
            force_2line = st.checkbox(
                "Chỉ nhận biển 2 dòng (xe máy)",
                value=bool(park_cfg_raw.get("force_2line", False)),
            )
            enable_warp = st.checkbox("Kéo phẳng 4 góc", value=True)
            enable_enhancement = st.checkbox("Tăng cường sáng CLAHE", value=False)
            invert_direction = st.checkbox(
                "Đảo chiều Vào / Ra",
                value=bool(cnt_cfg.get("invert_direction", False)),
            )
            ocr_choice = st.selectbox(
                "Backend OCR",
                options=["yolo_char", "fast_plate_ocr"],
                format_func=lambda x: "YOLO Char Det" if x == "yolo_char" else "Fast-Plate-OCR",
            )
            min_sharpness = st.slider(
                "Độ nét tối thiểu",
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
            veh_conf = st.slider("Ngưỡng phát hiện xe", 0.15, 0.85, float(det_cfg.get("vehicle_conf", 0.35)), 0.05)
            plate_conf = st.slider("Ngưỡng tách biển", 0.15, 0.85, float(det_cfg.get("plate_conf", 0.35)), 0.05)
            char_conf = st.slider("Ngưỡng đọc ký tự", 0.15, 0.85, float(det_cfg.get("char_conf", 0.35)), 0.05)

    _inject_theme_css(dark_mode=dark_mode)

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

    _render_top_bar(ai_ready=ai_ready)

    tab_vid, tab_img, tab_eval = st.tabs(
        [
            "Giám sát cổng",
            "Kiểm tra ảnh",
            "Đánh giá mô hình",
        ]
    )

    with tab_vid:
        sample_videos = _get_sample_videos()
        sample_map = {lbl: path for lbl, path in sample_videos}
        with st.container(border=True):
            c_up, c_opt, c_btn = st.columns([2.2, 1.4, 0.9], gap="medium")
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

                    run_out_dir = OUTPUTS_DIR / "last_video_run"
                    run_out_dir.mkdir(parents=True, exist_ok=True)
                    out_video = run_out_dir / "annotated_traffic.mp4"
                    out_csv = run_out_dir / "traffic_plates.csv"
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
                        progress_bar.progress(100, text="Hoàn tất phân tích.")
                        st.session_state["last_video_result"] = vid_res
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý video: {exc}")

        vid_res = st.session_state.get("last_video_result")
        totals = vid_res.totals if vid_res is not None else {}
        stats = (getattr(vid_res, "parking_stats", {}) or {}) if vid_res is not None else {}
        parking_records = (getattr(vid_res, "parking_records", []) or []) if vid_res is not None else []
        unrecognized_records = (getattr(vid_res, "unrecognized_records", []) or []) if vid_res is not None else []

        col_cam, col_rail = st.columns([1.9, 1.0], gap="medium")
        with col_cam:
            with st.container(border=True):
                if vid_res is None:
                    st.markdown(
                        """
                        <div class="lp-viewport">
                            <div class="lp-cam-tag">
                                <span class="lp-dot" style="background:#71717A;"></span>
                                <span>CAM-01 · STANDBY</span>
                            </div>
                            <div class="lp-standby-msg">
                                Chưa có luồng video. Tải lên video cổng hoặc chọn một video mẫu (<strong>test_6.mp4</strong>, <strong>test_1.mp4</strong>, <strong>test_2.mp4</strong>) ở trên để bắt đầu.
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
                            file_name="parking_gate_annotated.mp4",
                            mime="video/mp4",
                            **_STRETCH_KW,
                        )

        with col_rail:
            with st.container(border=True):
                st.markdown('<div class="lp-heading">Thống kê cổng</div>', unsafe_allow_html=True)
                _render_metric_strip(
                    [
                        ("Tổng lượt", str(totals.get("total", 0)), "", ""),
                        ("Vào", str(totals.get("in", 0)), "", "var(--ok)"),
                        ("Ra", str(totals.get("out", 0)), "", ""),
                    ]
                )

                cap_m = int(stats.get("capacity_motorcycle", cap_moto))
                parked_m = int(stats.get("parked_moto", 0))
                cap_c = int(stats.get("capacity_car", cap_car))
                parked_c = int(stats.get("parked_car", 0))
                st.markdown(
                    _render_capacity_bar("Xe máy", parked_m, cap_m)
                    + _render_capacity_bar("Ô tô", parked_c, cap_c),
                    unsafe_allow_html=True,
                )

                _render_metric_strip(
                    [
                        ("Biển hợp lệ", str(stats.get("recognized_unique_plates", 0)), "", ""),
                        ("Doanh thu", f"{int(stats.get('total_revenue_vnd', 0)):,} đ", "", ""),
                    ]
                )
                st.caption(
                    f"Qua vạch: Xe máy {totals.get('motorcycle', 0)} · Ô tô {totals.get('car', 0)} · "
                    f"Bus/Tải {totals.get('bus', 0) + totals.get('truck', 0)}"
                )

                st.markdown('<div class="lp-divider"></div>', unsafe_allow_html=True)
                st.markdown('<div class="lp-heading">Sự kiện gần nhất</div>', unsafe_allow_html=True)
                if parking_records:
                    ev_rows: list[str] = []
                    for rec in reversed(parking_records[-4:]):
                        dot = _status_dot_html(
                            rec["barrier_status"],
                            bool(rec["barrier_open"]),
                            is_waiting=(rec["direction"] == "-"),
                        )
                        ev_rows.append(
                            f'<div class="lp-event-row">'
                            f'<div style="display:flex;align-items:center;gap:8px;">'
                            f'<span class="lp-uid">{html.escape(rec["vehicle_id"])}</span>'
                            f'{_plate_code_html(rec["plate_text"])}'
                            f'</div>'
                            f'{dot}'
                            f'</div>'
                        )
                    st.markdown("".join(ev_rows), unsafe_allow_html=True)
                else:
                    st.caption("Chưa có lượt xe nào.")

        if vid_res is not None:
            sub_log, sub_crops, sub_fee = st.tabs(["Lịch sử xe", "Ảnh biển số", "Tính phí nhanh"])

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
                            file_name="parking_gate_report.csv",
                            mime="text/csv",
                            **_STRETCH_KW,
                        )

                filtered_records = list(parking_records)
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
                    dir_map = {"IN": "Vào", "OUT": "Ra"}
                    table_rows = [
                        [
                            f'<span class="lp-uid">{html.escape(r["vehicle_id"])}</span>',
                            _plate_code_html(r["plate_text"]),
                            html.escape(r["vehicle_type_vi"]),
                            html.escape(dir_map.get(r["direction"], "Chưa qua vạch")),
                            html.escape(f"{float(r['event_time_sec']):.1f}s"),
                            html.escape(r["ticket_type"]),
                            html.escape(f"{int(r['fee_vnd']):,} đ" if int(r["fee_vnd"]) > 0 else "0 đ"),
                            _status_dot_html(
                                r["barrier_status"],
                                bool(r["barrier_open"]),
                                is_waiting=(r["direction"] == "-"),
                            ),
                        ]
                        for r in filtered_records
                    ]
                    _render_html_table(
                        headers=["Mã xe", "Biển số", "Loại xe", "Lượt", "Thời điểm", "Loại vé", "Phí", "Barie"],
                        rows=table_rows,
                        align_right_cols={4, 6},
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

                with st.expander("Chi tiết kỹ thuật (Track IDs, Votes, Confidence, Sharpness)", expanded=False):
                    if parking_records:
                        tech_rows = [
                            [
                                f'<span class="lp-uid">{html.escape(r["vehicle_id"])}</span>',
                                _plate_code_html(r["plate_text"]),
                                html.escape(str(r["track_ids"])),
                                html.escape(str(r["votes"])),
                                html.escape(f"{float(r['confidence']):.3f}"),
                                html.escape(f"{float(r['sharpness']):.1f}"),
                            ]
                            for r in parking_records
                        ]
                        _render_html_table(
                            headers=["Mã xe", "Biển số", "Track IDs", "Votes", "Confidence", "Sharpness"],
                            rows=tech_rows,
                            align_right_cols={3, 4, 5},
                        )

            with sub_crops:
                plates_with_crops = [
                    r for r in parking_records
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

            with sub_fee:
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
                    sim_dir = st.selectbox("Hướng cổng", options=["OUT", "IN"], format_func=lambda x: "Xe ra" if x == "OUT" else "Xe vào")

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
                dot_decision = _status_dot_html(sim_gate["barrier_status"], bool(sim_gate["barrier_open"]))
                st.markdown(
                    f"""
                    <div class="lp-decision">
                        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                            {_plate_code_html(display_plate)}
                            <span style="font-size:0.85rem;color:var(--muted);">{html.escape(sim_gate['ticket_type'])}</span>
                            <span style="font-size:0.86rem;color:var(--fg);">Phí gửi: <strong>{int(sim_gate['fee_vnd']):,} đ</strong></span>
                        </div>
                        {dot_decision}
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
                    "Tải lên ảnh cổng (.jpg, .png, .webp)",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                )
            with col_dir:
                img_gate_dir = st.selectbox(
                    "Chiều kiểm tra",
                    options=["OUT", "IN"],
                    format_func=lambda x: "Xe ra (tính phí)" if x == "OUT" else "Xe vào",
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
                                    gate_dot = _status_dot_html(gate["barrier_status"], bool(gate["barrier_open"]))
                                    valid_txt = "Hợp lệ VN" if plate.ocr.is_valid else "Chưa khớp mẫu VN"
                                    st.markdown(
                                        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;padding-bottom:6px;border-bottom:1px solid var(--border);margin-bottom:6px;">'
                                        f'<div style="display:flex;align-items:center;gap:8px;">'
                                        f'<span class="lp-uid">#{idx}</span>'
                                        f'{_plate_code_html(plate.ocr.formatted_text or "?")}'
                                        f'<span style="font-size:0.78rem;color:var(--muted);">{valid_txt}</span>'
                                        f'</div>'
                                        f'{gate_dot}'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.caption(
                                        f"{translate_plate_type(plate.plate_type)} · {gate['ticket_type']} · Conf {plate.ocr.confidence:.2f} · Độ nét {plate.sharpness:.1f}"
                                    )
                                    c1, c2 = st.columns(2)
                                    with c1:
                                        st.image(_bgr_to_rgb(plate.raw_crop), caption="Ảnh gốc", **_STRETCH_KW)
                                    with c2:
                                        st.image(_bgr_to_rgb(plate.enhanced_plate), caption="Kéo phẳng 4 góc", **_STRETCH_KW)
                                    if idx < len(res.plates):
                                        st.markdown('<div class="lp-divider"></div>', unsafe_allow_html=True)

    with tab_eval:
        _render_training_dashboard(dark_mode=dark_mode)

        sub_plots, sub_ab, sub_cli = st.tabs(
            [
                "Biểu đồ & Validation",
                "So sánh kéo phẳng 4 góc",
                "Ablation CLI",
            ]
        )

        with sub_plots:
            g1, g2 = st.columns(2, gap="medium")
            with g1:
                with st.container(border=True):
                    st.markdown('<div class="lp-heading">Model 1 · YOLO11n-seg</div>', unsafe_allow_html=True)
                    seg_val = PLATE_REPORT_DIR / "val_batch1_pred.jpg"
                    if seg_val.exists():
                        st.image(str(seg_val), caption="Dự đoán phân đoạn biển số (Validation)", **_STRETCH_KW)
                    _render_svg(PLATE_REPORT_DIR / "results.svg", "Đường cong huấn luyện Model 1")
                    _render_svg(PLATE_REPORT_DIR / "BoxPR_curve.svg", "Precision-Recall Curve Model 1")
                    _render_svg(PLATE_REPORT_DIR / "confusion_matrix_normalized.svg", "Confusion Matrix Model 1")
            with g2:
                with st.container(border=True):
                    st.markdown('<div class="lp-heading">Model 2 · YOLO11n OCR</div>', unsafe_allow_html=True)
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
