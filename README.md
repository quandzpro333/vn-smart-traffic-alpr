# Hệ thống Phân tích Giao thông & Nhận diện Biển số Xe Việt Nam (ALPR)

Đồ án môn học Deep Learning kết hợp **Phương án 4** (Phân đoạn vùng biển số → Tách 4 góc → Kéo phẳng phối cảnh) và **Gói mở rộng 3A** (Theo dõi phương tiện ByteTrack + Đếm lưu lượng qua vạch ảo + Bỏ phiếu đa khung hình).

---

## 1. Kiến trúc hệ thống

```
Video / Ảnh giao thông
   │
   ▼
[1] Vehicle Detection & Tracking (YOLO11n COCO + ByteTrack)
    ├─ Gán track_id cố định cho car / motorcycle / bus / truck
    └─ Đếm lưu lượng vào/ra qua vạch ảo (LineCrossingCounter)
   │
   ▼
[2] 4-Corner Plate Segmentation (YOLO11n-seg tự train trên Colab)
    └─ Trích xuất polygon -> xấp xỉ 4 điểm góc -> kéo phẳng phối cảnh (Perspective Warp)
   │
   ▼
[3] OCR & Chuẩn hóa Luật Biển số VN
    ├─ YOLO11n phát hiện 36 ký tự (0-9, A-Z) + phân cụm 1 dòng / 2 dòng
    ├─ Hoặc tùy chọn Fast-Plate-OCR (ONNX)
    └─ Hậu xử lý sửa lỗi OCR kinh điển (0↔O, 8↔B, 1↔I, 5↔S) theo cấu trúc biển VN
   │
   ▼
[4] Multi-frame Temporal Voting (TrackPlateVoter)
    └─ Chấm điểm theo confidence + độ nét Laplacian + tính hợp lệ -> khóa biển số chuẩn nhất
```

---

## 2. Cấu trúc thư mục

```text
vn-smart-traffic-alpr/
├── app.py                              # Giao diện Demo Streamlit (Ảnh + Video + Ablation)
├── requirements.txt                    # Thư viện Python cần thiết
├── configs/config.yaml                 # Cấu hình model, ngưỡng tin cậy, kích thước warp, vạch đếm
├── notebooks/
│   ├── 01_train_plate_seg_colab.ipynb  # Colab train YOLO11n-seg (biển 1 dòng / 2 dòng)
│   └── 02_train_char_det_colab.ipynb   # Colab train YOLO11n nhận diện 36 ký tự
├── scripts/
│   └── evaluate.py                     # Script chạy Ablation Study & xuất bảng báo cáo Markdown/CSV
├── src/
│   ├── geometry.py                     # Xấp xỉ 4 góc, kéo phẳng phối cảnh, CLAHE, đo độ nét
│   ├── vn_plate_rules.py               # Chuẩn hóa & kiểm tra định dạng biển số Việt Nam
│   ├── char_sorter.py                  # NMS ký tự + phân tách 2 dòng biển vuông VN
│   ├── voting.py                       # Bỏ phiếu đa khung hình & chọn ảnh crop nét nhất
│   ├── counter.py                      # Bộ đếm lưu lượng qua vạch ảo (IN/OUT, từng loại xe)
│   ├── metrics.py                      # Exact Match Accuracy, CER, Valid Format Rate
│   ├── vehicle_tracker.py              # YOLO11n + ByteTrack
│   ├── plate_detector.py               # YOLO11n-seg + ghép biển số với track_id phương tiện
│   ├── ocr.py                          # Backend YOLO-Char & Fast-Plate-OCR
│   └── pipeline.py                     # Luồng xử lý ảnh & video hoàn chỉnh
├── tests/
│   └── test_core.py                    # Bộ Unit Test kiểm tra toàn bộ logic cốt lõi
├── weights/                            # Đặt plate_seg_best.pt & char_det_best.pt vào đây
└── outputs/                            # Lưu video kết quả, ảnh crop, CSV và báo cáo Ablation
```

---

## 3. Hướng dẫn huấn luyện trên Google Colab (GPU T4 / L4)

1. Mở [notebooks/01_train_plate_seg_colab.ipynb](notebooks/01_train_plate_seg_colab.ipynb) trên Google Colab (bật GPU **T4** hoặc **L4**):
   - Tự động tải bộ *Vietnam License Plate Segment Datasets* (`duydieunguyen/licenseplates`) qua `kagglehub` (hoặc dùng file zip trên Drive).
   - Huấn luyện `yolo11n-seg.pt` với augmentation `perspective=0.0005` trong 80 epochs.
   - Lấy file `plate_seg_best.pt` từ Google Drive (`MyDrive/vn-smart-traffic-alpr/`).
2. Mở [notebooks/02_train_char_det_colab.ipynb](notebooks/02_train_char_det_colab.ipynb) trên Google Colab:
   - Tự động tải bộ dữ liệu YOLO phát hiện 30 lớp ký tự biển số VN (3.833 ảnh, 3.066 train / 767 val) qua `vn-plate-chars.zip` trên Drive hoặc `gdown` (cũng hỗ trợ Roboflow API / Kaggle).
   - Huấn luyện `yolo11n.pt` trong 80 epochs (giữ nguyên `fliplr=0.0`, `flipud=0.0`).
   - Lấy file `char_det_best.pt` từ Google Drive.
3. Chép 2 file vừa tải vào thư mục `weights/`:
   - `weights/plate_seg_best.pt`
   - `weights/char_det_best.pt`

---

## 4. Kết quả huấn luyện thực tế (Colab L4 GPU — 80 epochs)

| Mô hình | Dữ liệu | Thời gian | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|---:|
| **Model 1 — Tách 4 góc biển số (`YOLO11n-seg`)** | `duydieunguyen/licenseplates` (3.433 train / 1.145 val) | ~31.7 phút | 99.05% | 98.70% | **98.92%** (Box & Mask) | **89.94%** (Box) / **85.87%** (Mask) |
| **Model 2 — Nhận diện 30 ký tự VN (`YOLO11n`)** | Vietnamese Plate OCR YOLO (3.066 train / 767 val) | ~7.9 phút | 98.09% | 97.33% | **98.31%** (đỉnh **98.55%**) | **74.58%** (đỉnh **75.17%**) |

### Minh họa kết quả trên tập Validation
| Phân đoạn 4 góc biển số (`BSD` / `BSV`) | Nhận diện ký tự trên biển đã cắt/kéo phẳng |
|---|---|
| ![Plate Seg Val](outputs/plate_seg_report/val_batch1_pred.jpg) | ![Char Det Val](outputs/char_det_report/val_batch0_pred.jpg) |

| Đường cong huấn luyện Model 1 (`YOLO11n-seg`) | Đường cong huấn luyện Model 2 (`YOLO11n`) |
|---|---|
| ![Plate Seg Results](outputs/plate_seg_report/results.svg) | ![Char Det Results](outputs/char_det_report/results.svg) |

---

## 5. Cài đặt & Chạy Demo tại máy cá nhân

```bash
pip install -r requirements.txt
streamlit run app.py
```

Chạy kiểm thử tự động (Unit Tests):
```bash
pytest -v tests/test_core.py
```

Chạy thực nghiệm **Ablation Study** để lấy bảng số liệu đưa vào báo cáo:
```bash
python scripts/evaluate.py --labels-csv data/test_labels.csv --ablation
```

---

## 6. Gợi ý bố cục Báo cáo Đồ án môn học (5 Chương)

1. **Chương 1 — Tổng quan & Đặt vấn đề:** Đặc thù biển số VN (1 dòng, 2 dòng, góc quay nghiêng của camera giao thông) và hạn chế của crop chữ nhật thông thường.
2. **Chương 2 — Cơ sở lý thuyết:** YOLO11n-seg (Instance Segmentation), Perspective Transform, ByteTrack, quy tắc phân dòng ký tự và Multi-frame Temporal Voting.
3. **Chương 3 — Thiết kế hệ thống & Dữ liệu:** Quy trình thu thập/chuẩn hóa dataset, cấu hình huấn luyện trên Colab, xử lý hậu kiểm Regex VN.
4. **Chương 4 — Thực nghiệm & Đánh giá:** Bảng mAP@50, Confusion Matrix, và **Bảng Ablation Study** (so sánh `BBox Crop` vs `4-Corner Warp` vs `4-Corner Warp + VN Regex` vs `Multi-frame Voting` trên video).
5. **Chương 5 — Kết luận & Hướng phát triển:** Tổng kết kết quả demo Streamlit, hạn chế (lóa đèn ban đêm, biển che khuất) và hướng mở rộng (bắt lỗi mũ bảo hiểm, đo tốc độ).
