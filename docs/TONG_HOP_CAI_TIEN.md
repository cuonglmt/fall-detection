# Tổng hợp các cải tiến của dự án so với bản gốc (`fall-detection-main.zip`)

Tài liệu này đối chiếu trực tiếp giữa **bản gốc trong `fall-detection-main.zip`** (38 file) và **phiên bản hiện tại của dự án** (đã đồng bộ lên GitHub `DaoBao1405/fall-detection`, 131 file).

---

## 1. Bảng tổng quan so sánh (Bản gốc vs Bản hiện tại)

| Hạng mục | Bản gốc (`fall-detection-main.zip`) | Bản hiện tại (Sau cải tiến) |
|---|---|---|
| **Quy mô mã nguồn** | 38 file (1 file test `test_pipeline.py`) | 131 file sạch (10 file lõi nâng cấp, 94 file mới thêm, 7 bộ test `pytest` + 12 test case toàn luồng) |
| **Dữ liệu huấn luyện** | Chỉ 1 bộ **URFD** (70 video, 610 cửa sổ, 66 `fall`, 1 góc máy ngang) | **4 bộ dữ liệu**: `URFD + GMDCSA24 + CAUCAFall + Le2i` (**2,444 cửa sổ độc lập**, **581 `fall`** — tăng ~8,8×; có tập val 295 mẫu & test độc lập theo người 378 mẫu) |
| **Chuẩn hóa & Đặc trưng** | `RP-normalization` theo khung `640×480` + 30 tọa độ (`use_conf=False`, chưa bất biến khoảng cách & tỷ lệ 16:9) | **`norm_mode="torso"`** bất biến khoảng cách/tỷ lệ + **`use_conf=True`** + 8 đặc trưng tương đối & phối cảnh (`hip_dy`, `hip_vy_norm`, `neck_vy_norm`, `aspect_iso`, `torso_iso`, `torso_ratio`, `torso_ratio_v`) → **`100 × 53` chiều** |
| **Độ tổng quát hóa (Test độc lập OmniFall 378 mẫu)** | Model train chỉ trên URFD tụt mạnh: `LSTM` **F1 = 56.78%** (Acc 73.02%), `TCN` **48.33%** | **`Group-1 LSTM`**: **F1 = 83.57%** *(+26.8%)*, **Recall = 91.75%**, **Accuracy = 90.74%** |
| **Độ bền khi đổi phòng (16:9, xa 0.65×, lệch +140y)** | Bản RP tụt **-11.9% đến -16.6% F1** (mất tới 31% Recall) | **0.00% suy giảm** (giữ nguyên **F1 = 83.57%**, **Recall = 91.75%**) |
| **Webcam thời gian thực** | `falldet/demo.py` cơ bản: đếm đủ 100 frame cố định, không kiểm tra chất lượng pose (dễ báo nhầm khi mất khớp), chạy PyTorch CPU (~10–13 FPS) | Bundle `webcam_ready/20261202_improved/`: **OpenVINO FP16 480 trên Intel iGPU (~45–53 FPS → khóa mượt 30 FPS)**, `ObservationGuard` + dung sai mờ `0.25s`, nội suy mượt `TimedPoseWindow`, **EMA + Hysteresis**, **còi cảnh báo 2 tông**, **tự động lưu ảnh sự cố `alerts/`** |

---

## 2. Cải tiến chi tiết theo từng mảng

### 2.1. Nâng cấp kiến trúc mô hình V2 (`falldet/models.py`)
So với bản gốc (149 dòng → 269 dòng), bổ sung toàn diện kiến trúc V2 cho cả 6 họ mô hình:
- **`TemporalPool`**: Hỗ trợ gộp đặc trưng theo thời gian `last`, `mean`, `meanmax`, `last_meanmax`, và `attention` học được (thay vì chỉ lấy bước cuối `last`).
- **RNN / LSTM / GRU (`RecurrentClassifier`)**: Thêm `LayerNorm`, `TemporalPool`, và khởi tạo trọng số chuẩn **`initialize_recurrent`** (Xavier cho input, trực giao cho recurrent gates, forget-gate bias = `1.0` cho LSTM).
- **TCN (`TemporalCNN`)**: Thêm `ResidualTemporalBlock` (2 lớp Conv1d + skip connection), `ChannelLayerNorm` độc lập từng khung hình và tùy chọn `causal=True`.
- **Transformer (`PoseTransformer`)**: Thêm `pooling: mean | meanmax` bên cạnh `cls`, cùng `independent_init` cho từng encoder layer.
- **Stacked LSTM (`PoseLSTM`)**: Thêm kết nối `residual` có projection, `LayerNorm` và `TemporalPool`.

### 2.2. Nâng cấp quy trình huấn luyện, đánh giá & chống rò rỉ dữ liệu
- **`falldet/train.py` (159 → 206 dòng)**:
  - Bổ sung `early_stopping_patience`, chọn checkpoint tốt nhất theo `selection_metric` (`fall_f1`, `balanced_accuracy`, `f1`, `accuracy`) kèm tie-break `selection_tiebreak="loss"`.
  - Hỗ trợ `optimizer="adamw"`, `decision_threshold`, và **`class_weights="sqrt"`** (trọng số căn bậc hai dịu hơn so với tuyến tính, giúp giảm báo nhầm trên dữ liệu mất cân bằng).
- **`falldet/dataset.py` (108 → 142 dòng)**: Thêm `cache_preprocess=True` để tăng tốc huấn luyện khi chỉ dùng augment nhiễu.
- **`falldet/metrics.py` & `falldet/evaluate.py`**: Thêm hàm `predicted_labels()` hỗ trợ đánh giá theo ngưỡng quyết định nhị phân (`--threshold`) thay vì chỉ `argmax`.
- **`falldet/extract_poses.py` (179 → 200 dòng)**: Ghi file nguyên tử (`.npz.part` → `.npz`) và kiểm tra tính toàn vẹn `valid_pose_file()` giúp resume an toàn nếu bị ngắt giữa chừng.
- **Hệ thống thí nghiệm & tối ưu tự động (`scripts/`)**: Bổ sung `optimize_models.py`, `optimize_lstm.py`, `optimize_temporal.py`, `compare_architectures.py` và 16 file cấu hình trong `configs/optimized/`, `configs/architecture_v2/`, `configs/*_tuned_20261119.yaml`.

### 2.3. Mở rộng dữ liệu đa bối cảnh qua Google Colab GPU T4 (`URFD + OmniFall`)
- Viết script tự động hóa [scripts/colab_extract_omnifall.py](file:///d:/fall-detection-main/scripts/colab_extract_omnifall.py) chạy trên **Google Colab Tesla T4** để tải và trích xuất khung xương 2D (`yolo11n-pose.pt`) cho 3 bộ dữ liệu đa góc máy, đa phòng, đa ánh sáng:
  - **`GMDCSA24`**: 502 mẫu
  - **`CAUCAFall`**: 304 mẫu
  - **`Le2i`**: 1,049 mẫu
- Gộp với URFD theo chuẩn **chống rò rỉ video và chống rò rỉ theo người (`cross-subject`)**:
  - **Train**: **1,645 cửa sổ độc lập** (`484 URFD + 1,161 OmniFall`), oversample URFD `2×` thành **2,129 mẫu/epoch** để cân bằng miền dữ liệu.
  - **Validation**: **295 cửa sổ** (`84 fall / 211 no_fall` — khắc phục hoàn toàn tình trạng overfit validation khi chỉ có ~10 mẫu fall của URFD).
  - **Test**: **378 cửa sổ OmniFall** (`97 fall / 281 no_fall`) + **126 cửa sổ URFD** (`13 fall / 113 no_fall`) = **504 cửa sổ test độc lập**.

### 2.4. Tiền xử lý bất biến phòng mới & Bộ đặc trưng Nhóm 1 (`falldet/preprocess.py`)
- **Chuẩn hóa bất biến khoảng cách & tỷ lệ ảnh (`norm_mode="torso"`)**:
  - Căn tâm từng khung về `mid_hip` và chia **đẳng hướng** cho `2.5 × median(torso_len)` (khoảng cách cổ–hông). Loại bỏ hoàn toàn hiện tượng méo dáng người giữa webcam 16:9 và dữ liệu 4:3, cũng như sai lệch khi người đứng gần/xa camera.
- **7 đặc trưng chuyển động & phối cảnh mới (`EXTRA_DIMS`)**:
  - `hip_dy`, `hip_vy_norm`, `neck_vy_norm`: độ sụt chiều cao tương đối và vận tốc rơi chuẩn hóa theo kích thước cơ thể (không phụ thuộc chiều cao đặt camera).
  - `aspect_iso`, `torso_iso`: tỷ lệ khung xương và góc nghiêng thân tính trong không gian đẳng hướng.
  - **`torso_ratio` & `torso_ratio_v`**: tỷ lệ co ngắn/phóng to của thân người theo thời gian — giúp phát hiện **ngã dọc trục camera** bằng hiệu ứng phối cảnh 2D mà không cần camera chiều sâu.
- **Bật `use_conf=True`** (`15 × 3 + 8 = 53` chiều): truyền trực tiếp độ tin cậy/trạng thái nhìn thấy của từng khớp để model phân biệt *"khớp đặt sát tâm hông `(0,0)`"* với *"khớp bị che khuất `(0,0,0)`"*.
- **Domain Randomization Augmentation**: Bổ sung `scale_range=[0.8, 1.25]` (giả lập đứng gần/xa), `joint_drop_prob=0.08` (giả lập che khuất/rớt khớp), kết hợp `flip_prob=0.5`, `crop_min=0.85`, `noise_std=0.015`.

### 2.5. Hệ thống Webcam thời gian thực 30 FPS, Chống báo nhầm & Cảnh báo (`webcam_ready/20261202_improved/`)
Bản gốc chỉ có `falldet/demo.py` đơn giản. Phiên bản hiện tại xây dựng trọn bộ runtime thực tế gồm:
1. **Thu hình không trễ & Resample mượt ([realtime.py](file:///d:/fall-detection-main/webcam_ready/20261202_improved/runtime/falldet/realtime.py))**:
   - `LatestCapture`: luồng nền đọc camera liên tục và chỉ giữ frame mới nhất, tránh dồn hàng đợi gây trễ.
   - `TimedPoseWindow`: gom lịch sử theo **thời gian thực (3,3 giây)** và **nội suy tuyến tính nhẹ** giữa 2 khung hợp lệ liền kề (`≤ 0.25s`), triệt tiêu hiện tượng vận tốc bị răng cưa ở FPS thấp mà không tự bịa khớp mất.
2. **Cổng kiểm tra chất lượng quan sát ([observation.py](file:///d:/fall-detection-main/webcam_ready/20261202_improved/runtime/falldet/observation.py))**:
   - `ObservationGuard`: kiểm tra chất lượng `BODY15` đo được (`min_visible=8`, `min_torso=3`, `min_leg=1`, `require_mid_hip=True`, `abrupt_drop=5`, `max_sample_gap=0.5s`, `min_valid_fraction=0.9`), phát hiện `track_changed` khi đổi người mơ hồ.
   - **Thời gian dung sai (`brief_loss_seconds=0.25s`)**: 1–2 frame mờ khi đang ngã nhanh **không xóa trắng cửa sổ 3,3s**; chỉ reset khi mất pose kéo dài `> 0.25s`, lag camera hoặc đổi track.
   - **9 trạng thái hiển thị rõ ràng**: phân biệt màu vàng cam (chưa đủ dữ liệu: `COLLECTING DATA`, `POSE LOST / INSUFFICIENT DATA`, `RECOVERING POSE`, `POSSIBLE FALL / POSE LOST`, `POSSIBLE FALL / POSE LOST (CHECK)`), chữ trắng (`ANALYZING`, `NO FALL`, `POSSIBLE FALL`), và viền/chữ đỏ (`FALL DETECTED`).
3. **Cơ chế chốt cảnh báo thông minh (`FallDecision`)**:
   - Làm mượt xác suất bằng **EMA (`ema_alpha=0.65`)** + **Hysteresis** (ngưỡng bật `0.50`, ngưỡng hạ streak `0.40`) + xác nhận `2` lần liên tiếp.
   - Giữ trạng thái **`POSSIBLE FALL / POSE LOST (CHECK)` trong 10 giây** nếu ngay trước lúc mất dấu có xác suất nghi ngã cao (`≥ 0.75`).
4. **Tăng tốc phần cứng lên tròn 30 FPS trên laptop phổ thông (không GPU rời)**:
   - Xuất `yolo11n-pose.pt` sang **OpenVINO FP16 (`imgsz=480`)** chạy trên card tích hợp **Intel UHD Graphics 620 (`intel:gpu`)** → tăng tốc từ ~10–13 FPS (PyTorch CPU) lên **~45–53 FPS** (dư tải giữ tròn **30 FPS** với camera DirectShow MJPG `640×480`, `CAP_PROP_BUFFERSIZE=1`).
5. **Âm thanh cảnh báo, Lưu ảnh sự cố & Ghi chẩn đoán ([demo.py](file:///d:/fall-detection-main/webcam_ready/20261202_improved/runtime/falldet/demo.py), [diagnostics.py](file:///d:/fall-detection-main/webcam_ready/20261202_improved/runtime/falldet/diagnostics.py))**:
   - **Còi cảnh báo 2 tông 3 hồi (`play_alarm_async`)** chạy luồng nền không chặn FPS (cooldown 5s, tắt bằng `--no-beep`).
   - **Tự động lưu ảnh sự cố (`save_alert_snapshot`)** có sẵn khung xương + viền đỏ `FALL DETECTED` vào thư mục `alerts/fall_YYYYMMDD_HHMMSS_pXX.jpg`.
   - Hỗ trợ chạy đơn model hoặc **Ensemble nhiều model** (`--runs`), hiển thị FPS trực tiếp, và chế độ `--diagnostic-dir` ghi song song `raw.mp4`, `annotated.mp4`, `frames.jsonl` kèm phím gắn mốc `0–6`.

### 2.6. Kiểm thử tự động & Đóng gói gọn gàng
- Bổ sung bộ kiểm thử toàn luồng **12 Test Cases** ([scripts/verify_improved_bundle.py](file:///d:/fall-detection-main/scripts/verify_improved_bundle.py) — **12/12 PASS**), bao phủ cả video URFD thật, OmniFall gốc, giả lập đổi phòng 16:9/0.65×/+140y, ngã mờ khung hình, mất khớp, lag camera, còi & lưu ảnh cảnh báo.
- Bổ sung 6 bộ unit test mới trong `tests/` (`test_improved_webcam.py`, `test_diagnostic_recorder.py`, `test_models_v2.py`, `test_dataset_cache.py`, `test_extraction_resume.py`, `test_training_selection.py`).
- Tạo bộ phím tắt 1-click cho Windows ([run_webcam.cmd](file:///d:/fall-detection-main/run_webcam.cmd), [run_webcam_improved.cmd](file:///d:/fall-detection-main/run_webcam_improved.cmd), [check_webcam_models.cmd](file:///d:/fall-detection-main/check_webcam_models.cmd)) và dọn sạch các file thử nghiệm cũ để repository GitHub chỉ còn **7.89 MB**.

---

## 3. Tiến trình kết quả đo được qua các mốc cải tiến

| Mốc phiên bản | Tập Test độc lập OmniFall (378 mẫu)<br>P / R / **F1** / Acc | Bài Stress-Test đổi phòng *(16:9, 0.65×, +140y)*<br>**F1** / Recall | Tốc độ Webcam (trên Intel i5-8265U) |
|---|---:|---:|---:|
| **Mốc 0 (Bản gốc `.zip`, chỉ URFD)** | 48.20 / 69.07 / **56.78%** / 73.02% *(LSTM)* | *(Không bền với đổi phòng)* | ~10–13 FPS *(PyTorch CPU)* |
| **Mốc 1 (+ 3 bộ OmniFall, RP 36 chiều)** | 74.78 / 88.66 / **81.13%** / 89.42% *(Ensemble)* | **69.01%** / 60.82% *(-12.1% F1)* | ~24–26 FPS *(OpenVINO FP32 640)* |
| **Mốc 2 (+ Bất biến phòng `torso` 36 chiều)** | 73.50 / 88.66 / **80.37%** / 88.89% *(Ensemble)* | **80.37%** / 88.66% *(0.00% suy giảm)* | ~41–42 FPS *(OpenVINO FP16 480)* |
| **Mốc 3 (Hiện tại: Nhóm 1 `53` chiều + `sqrt` weights)** | **76.72 / 91.75 / 83.57% / 90.74%** *(Group-1 LSTM)* | **83.57%** / **91.75%** *(0.00% suy giảm)* | **~45–53 FPS → khóa mượt 30 FPS** |
