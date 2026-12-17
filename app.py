"""Streamlit Web Demo for Vietnamese Smart Traffic Analysis & 4-Corner Plate Recognition."""

from __future__ import annotations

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

from src.pipeline import SmartTrafficALPRPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"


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


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO/OCR vào bộ nhớ...")
def _load_pipeline(
    vehicle_model: str,
    plate_seg_model: str,
    char_det_model: str,
    ocr_backend: str,
    fast_plate_ocr_model: str,
    _base_config: dict,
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
    return SmartTrafficALPRPipeline(config=cfg, ocr_backend=ocr_backend)


def _get_configured_pipeline(
    config: dict,
    ocr_choice: str,
    veh_conf: float,
    plate_conf: float,
    char_conf: float,
    enable_warp: bool,
    enable_enhancement: bool,
) -> SmartTrafficALPRPipeline:
    models_cfg = config.get("models", {})
    pipeline = _load_pipeline(
        vehicle_model=str(models_cfg.get("vehicle_model", "yolo11n.pt")),
        plate_seg_model=str(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt")),
        char_det_model=str(models_cfg.get("char_det_model", "weights/char_det_best.pt")),
        ocr_backend=ocr_choice,
        fast_plate_ocr_model=str(models_cfg.get("fast_plate_ocr_model", "cct-s-v2-global-model")),
        _base_config=config,
    )
    pipeline.update_runtime_params(
        vehicle_conf=veh_conf,
        plate_conf=plate_conf,
        char_conf=char_conf,
        enable_warp=enable_warp,
        enable_enhancement=enable_enhancement,
    )
    return pipeline


def main() -> None:
    st.set_page_config(
        page_title="Hệ thống Phân tích Giao thông & Nhận diện Biển số VN",
        page_icon="🚦",
        layout="wide",
    )

    st.title("🚦 Hệ thống Phân tích Giao thông & Nhận diện Biển số Xe Việt Nam")
    st.caption(
        "Kiến trúc Phương án 4 (YOLO-Seg tách 4 góc + Kéo phẳng phối cảnh) "
        "& Gói 3A (ByteTrack + Đếm lưu lượng qua vạch ảo + Multi-frame Voting)"
    )

    config = _load_config()
    models_cfg = config.get("models", {})
    plate_weight_path = _resolve_path(models_cfg.get("plate_seg_model", "weights/plate_seg_best.pt"))
    char_weight_path = _resolve_path(models_cfg.get("char_det_model", "weights/char_det_best.pt"))

    with st.sidebar:
        st.header("⚙️ Cấu hình mô hình")

        st.subheader("Trạng thái Weights")
        if plate_weight_path.exists():
            st.success(f"Plate Seg: `{plate_weight_path.name}` (Sẵn sàng)")
        else:
            st.warning(f"Chưa thấy `{plate_weight_path.name}` — Hãy train trên Colab và chép vào `weights/`.")

        if char_weight_path.exists():
            st.success(f"Char Det: `{char_weight_path.name}` (Sẵn sàng)")
        else:
            st.info(f"Chưa thấy `{char_weight_path.name}` (hoặc chọn Fast-Plate-OCR).")

        ocr_choice = st.selectbox(
            "Backend OCR",
            options=["yolo_char", "fast_plate_ocr"],
            format_func=lambda x: "YOLO Character Detection (Khuyên dùng)" if x == "yolo_char" else "Fast-Plate-OCR (ONNX)",
        )

        st.divider()
        st.subheader("Tiền xử lý & Hình học")
        enable_warp = st.checkbox("Kéo phẳng 4 góc (Perspective Warp)", value=True)
        enable_enhancement = st.checkbox("Tăng cường sáng CLAHE (Ban đêm/Mờ)", value=False)

        st.divider()
        st.subheader("Ngưỡng tin cậy & Vạch đếm")
        veh_conf = st.slider("Ngưỡng Vehicle Detection", 0.15, 0.85, float(config["detection"]["vehicle_conf"]), 0.05)
        plate_conf = st.slider("Ngưỡng Plate Seg", 0.15, 0.85, float(config["detection"]["plate_conf"]), 0.05)
        char_conf = st.slider("Ngưỡng OCR Ký tự", 0.15, 0.85, float(config["detection"]["char_conf"]), 0.05)
        line_y_ratio = st.slider("Vị trí vạch đếm ảo (Y %)", 0.20, 0.90, float(config["counting"]["line_y_ratio"]), 0.02)

    config["detection"]["vehicle_conf"] = veh_conf
    config["detection"]["plate_conf"] = plate_conf
    config["detection"]["char_conf"] = char_conf
    config["geometry"]["enable_perspective_warp"] = enable_warp
    config["geometry"]["enable_enhancement"] = enable_enhancement
    config["counting"]["line_y_ratio"] = line_y_ratio
    config["models"]["plate_seg_model"] = str(plate_weight_path)
    config["models"]["char_det_model"] = str(char_weight_path)

    tab_img, tab_vid, tab_eval = st.tabs(
        [
            "🖼️ Kiểm thử Ảnh (Trực quan hóa 4 bước)",
            "🎥 Phân tích Video Giao thông (Gói 3A)",
            "📊 Thực nghiệm & Hướng dẫn Train Colab",
        ]
    )

    with tab_img:
        st.subheader("Kiểm thử nhận diện & So sánh trước/sau kéo phẳng 4 góc")
        uploaded_imgs = st.file_uploader(
            "Tải lên 1 hoặc nhiều ảnh phương tiện / biển số xe (.jpg, .png)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        sample_img_path = SAMPLES_DIR / "sample_frame.png"
        use_sample_img = False
        if sample_img_path.exists():
            use_sample_img = st.checkbox(
                "⚡ Dùng ảnh mẫu giao thông VN có sẵn (`samples/sample_frame.png`)",
                value=False,
            )

        if uploaded_imgs or use_sample_img:
            if cv2 is None:
                st.error("Thiếu `opencv-python-headless`. Hãy chạy `pip install -r requirements.txt` trong môi trường local.")
            elif not plate_weight_path.exists():
                st.error(f"Không tìm thấy weights tại `{plate_weight_path}`. Hãy train từ Colab trước.")
            elif ocr_choice == "yolo_char" and not char_weight_path.exists():
                st.error(
                    f"Không tìm thấy weights nhận diện ký tự tại `{char_weight_path}`. "
                    "Hãy train Notebook 2 trên Colab hoặc đổi Backend OCR sang `Fast-Plate-OCR (ONNX)` ở thanh bên."
                )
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
                                st.markdown(f"**Biển #{idx}: `{plate.ocr.formatted_text or '?'}`** ({status_badge})")
                                st.caption(
                                    f"Loại biển: `{plate.plate_type}` | Nhóm: `{plate.ocr.category}` | "
                                    f"Raw OCR: `{plate.ocr.raw_text}` | Conf: `{plate.ocr.confidence:.2f}` | "
                                    f"Độ nét: `{plate.sharpness:.1f}`"
                                )
                                c1, c2 = st.columns(2)
                                with c1:
                                    st.image(_bgr_to_rgb(plate.raw_crop), caption="Crop chữ nhật thường", use_container_width=True)
                                with c2:
                                    st.image(_bgr_to_rgb(plate.enhanced_plate), caption="Sau kéo phẳng 4 góc", use_container_width=True)
                        st.divider()

    with tab_vid:
        st.subheader("Theo dõi phương tiện (ByteTrack), Đếm lưu lượng & Bỏ phiếu biển số")
        uploaded_vid = st.file_uploader(
            "Tải lên video giao thông (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        sample_vid_path = SAMPLES_DIR / "test_1.mp4"
        use_sample_vid = False
        if sample_vid_path.exists():
            use_sample_vid = st.checkbox(
                "⚡ Dùng video mẫu giao thông VN có sẵn (`samples/test_1.mp4`)",
                value=False,
            )
        max_frames_opt = st.number_input(
            "Giới hạn số khung hình xử lý (0 = xử lý toàn bộ video)",
            min_value=0,
            max_value=20000,
            value=0,
            step=50,
        )

        if (uploaded_vid is not None or use_sample_vid) and st.button("🚀 Bắt đầu phân tích Video", type="primary"):
            if cv2 is None:
                st.error("Thiếu `opencv-python-headless`. Hãy chạy `pip install -r requirements.txt`.")
            elif not plate_weight_path.exists():
                st.error(f"Không tìm thấy weights tại `{plate_weight_path}`.")
            elif ocr_choice == "yolo_char" and not char_weight_path.exists():
                st.error(
                    f"Không tìm thấy weights nhận diện ký tự tại `{char_weight_path}`. "
                    "Hãy train Notebook 2 trên Colab hoặc chọn `Fast-Plate-OCR (ONNX)`."
                )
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

                    progress_bar = st.progress(0, text="Đang khởi tạo mô hình và phân tích video...")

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
                        )
                        vid_res = pipeline.process_video(
                            video_path=str(in_video),
                            output_video_path=str(out_video),
                            crops_dir=str(crops_dir),
                            csv_path=str(out_csv),
                            line_y_ratio=line_y_ratio,
                            max_frames=int(max_frames_opt) if max_frames_opt > 0 else None,
                            progress_callback=_on_progress,
                        )
                        progress_bar.progress(100, text="Hoàn tất phân tích video!")
                        st.session_state["last_video_result"] = vid_res
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý video: {exc}")

        if "last_video_result" in st.session_state:
            vid_res = st.session_state["last_video_result"]
            totals = vid_res.totals

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Tổng lượt qua vạch", totals.get("total", 0), f"IN {totals.get('in', 0)} / OUT {totals.get('out', 0)}")
            m2.metric("Xe máy", totals.get("motorcycle", 0))
            m3.metric("Ô tô", totals.get("car", 0))
            m4.metric("Xe buýt", totals.get("bus", 0))
            m5.metric("Xe tải", totals.get("truck", 0))

            st.caption(
                f"Đã xử lý `{vid_res.total_frames}` khung hình | Tốc độ xử lý: `{vid_res.processing_fps:.1f} FPS`"
            )

            vid_file = Path(vid_res.output_video_path)
            if vid_file.exists():
                if not getattr(vid_res, "is_h264", True):
                    st.warning(
                        f"Video xuất ra đang dùng codec `{getattr(vid_res, 'video_codec', 'mp4v')}` nên trình duyệt có thể không phát trực tiếp được. "
                        "Hãy cài `imageio-ffmpeg` (`pip install -r requirements.txt`) hoặc `ffmpeg` để tự động chuyển sang H.264; bạn vẫn có thể tải file `.mp4` về máy bằng nút bên dưới."
                    )
                st.video(str(vid_file))
                st.download_button(
                    "⬇️ Tải video kết quả (.mp4)",
                    data=vid_file.read_bytes(),
                    file_name="annotated_traffic.mp4",
                    mime="video/mp4",
                )

            st.subheader("📋 Bảng tra cứu phương tiện & Biển số đã chốt")
            records = vid_res.vehicle_records
            if records:
                df_rec = pd.DataFrame(records)
                st.dataframe(df_rec.drop(columns=["crop_path"], errors="ignore"), use_container_width=True)

                plates_with_crops = [r for r in records if r.get("crop_path") and Path(r["crop_path"]).exists()]
                if plates_with_crops:
                    st.markdown("**Ảnh crop biển số sắc nét nhất theo từng Track ID:**")
                    cols = st.columns(min(4, len(plates_with_crops)))
                    for i, rec in enumerate(plates_with_crops):
                        with cols[i % len(cols)]:
                            st.image(
                                rec["crop_path"],
                                caption=f"#{rec['track_id']} ({rec['vehicle_type']}) → {rec['plate_text'] or '?'}",
                                use_container_width=True,
                            )

                csv_file = Path(vid_res.csv_path)
                if csv_file.exists():
                    st.download_button(
                        "⬇️ Tải xuống báo cáo CSV",
                        data=csv_file.read_bytes(),
                        file_name="traffic_plates.csv",
                        mime="text/csv",
                    )

    with tab_eval:
        st.subheader("Kết quả Ablation Study & Quy trình Train trên Google Colab")
        report_md = OUTPUTS_DIR / "ablation_report.md"
        if report_md.exists():
            st.markdown(report_md.read_text(encoding="utf-8"))
        else:
            st.info(
                "Chưa có file `outputs/ablation_report.md`. Chạy lệnh sau để sinh bảng thực nghiệm:\n"
                "`python scripts/evaluate.py --labels-csv data/test_labels.csv --ablation`"
            )

        st.markdown(
            """
### Checklist triển khai nhanh (Train Colab -> Demo Local)
1. Mở **`notebooks/01_train_plate_seg_colab.ipynb`** trên Google Colab (chọn GPU **T4**), tải dataset *Vietnam License Plate Segment Datasets* (5.000 ảnh `LpD` / `LpV`) và train `yolo11n-seg`.
2. Mở **`notebooks/02_train_char_det_colab.ipynb`** trên Google Colab, train `yolo11n` nhận diện 36 ký tự (`0–9`, `A–Z`, **nhớ tắt lật ảnh `fliplr=0.0`**).
3. Tải 2 file weights từ Google Drive về thư mục `weights/`:
   - `weights/plate_seg_best.pt`
   - `weights/char_det_best.pt`
4. Cài đặt môi trường local (`pip install -r requirements.txt`) và chạy `streamlit run app.py`.
            """
        )


if __name__ == "__main__":
    main()
