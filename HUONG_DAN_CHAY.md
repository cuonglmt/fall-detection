# Hướng dẫn chạy dự án Phát hiện té ngã (Fall Detection)

## 1. Yêu cầu hệ thống
- Python **3.10** hoặc **3.11**
- Webcam (để chạy demo trực tiếp) hoặc file video `.mp4`

## 2. Cài đặt môi trường

### Trên Windows (PowerShell)
Mở PowerShell tại thư mục gốc của dự án và chạy lần lượt:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" openvino
```

### Trên Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" openvino
```
*(Nếu máy có GPU NVIDIA, có thể cài bản PyTorch CUDA tương ứng tại https://pytorch.org.)*

## 3. Kiểm tra model và chạy test
```powershell
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --check-all
.\.venv\Scripts\python.exe -m pytest tests\test_improved_webcam.py tests\test_diagnostic_recorder.py -q
```
Hoặc trên Windows có thể nhấn đúp file `check_webcam_models.cmd`.

## 4. Chạy Demo Webcam thời gian thực

### Cách 1: Nhấn đúp (Windows)
- Nhấn đúp `run_webcam.cmd` *(chạy mặc định LSTM-64 53 đặc trưng + OpenVINO FP16 30 FPS)*.

### Cách 2: Chạy bằng PowerShell
```powershell
# Chạy webcam mặc định (source 0, 30 FPS, có còi báo động và tự lưu ảnh vào alerts/)
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py

# Ghi lại video demo có khung xương và cảnh báo ra file .mp4
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --save demo_webcam.mp4

# Chạy trên một file video có sẵn
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --source path/to/video.mp4

# Đổi camera (nếu máy có nhiều webcam)
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --source 1

# Đổi model (lstm | transformer | tcn | ensemble)
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --model lstm

# Chạy pose trên CPU (nếu máy không có Intel iGPU)
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --pose-device cpu

# Tắt âm thanh còi báo động
.\.venv\Scripts\python.exe scripts\launch_improved_webcam.py --no-beep
```

### Lưu ý khi chạy webcam
- Lần đầu khởi động, OpenVINO cần khoảng **25–30 giây** để biên dịch model lên iGPU trước khi cửa sổ video hiện ra.
- Nhấn phím **`q`** hoặc **`Esc`** trên cửa sổ video để dừng chương trình (và lưu hoàn chỉnh file `.mp4` nếu có dùng `--save`).
- Ảnh chụp các lần phát hiện `FALL DETECTED` được tự động lưu trong thư mục `alerts/`.

## 5. Huấn luyện lại và kiểm thử tự động
```powershell
# Huấn luyện lại bộ model 53 đặc trưng (cần có dữ liệu pose trong thư mục data/)
.\.venv\Scripts\python.exe scripts\train_group1.py

# Chạy bộ kiểm thử tự động cho gói webcam
.\.venv\Scripts\python.exe scripts\verify_improved_bundle.py
```
