# Hướng Dẫn Chạy Dự Án Với GUI

## Danh Sách File Kiểm Tra

Các file cần thiết cho GUI:
```bash
✓ main.py                      # GUI launcher chính
✓ app_gui.py                   # Giao diện giám sát tích hợp (camera + dashboard)
✓ behavior_detector.py         # Core engine phát hiện hành vi
✓ blinkDetect.py               # Phát hiện ngủ gật đơn giản
✓ face-try.py                  # Phát hiện khuôn mặt Haar Cascade
✓ models/haarcascade_frontalface_default.xml
✓ models/shape_predictor_68_face_landmarks.dat
✓ yolov8n.pt
✓ alarm.wav
```

---

## Cách 1: Chạy GUI Launcher Chính (Khuyến Nghị)

### Bước 1: Mở Terminal

Trên macOS:
```bash
# Mở Terminal
Cmd + Space → gõ "terminal" → Enter
```

### Bước 2: Điều Hướng Đến Dự Án

```bash
cd "/Users/anhduc/Desktop/CAM/student-drowsiness-detection-system"
```

### Bước 3: Chạy Main GUI

```bash
python3 main.py
```

**Kết Quả**: Cửa sổ GUI sẽ mở với các nút:
- Phát hiện khuôn mặt
- Phát hiện ngủ gật
- Phát hiện hành vi (YOLO + Dlib)
- Mở giao diện giám sát (UI Dashboard)

---

## Cách 2: Chạy Giao Diện Giám Sát Tích Hợp (Tốt Nhất)

Đây là chế độ tốt nhất với camera + dashboard đầy đủ:

```bash
python3 app_gui.py
```

**Giao Diện Sẽ Có**:
- Video preview thời gian thực (bên trái)
- Dashboard cảnh báo + chi tiết học sinh (bên phải)
- Nút: Bắt đầu/Dừng, Chụp ảnh, Ghi video
- Dark/Light mode
- Hiển thị EAR, MAR, góc đầu từng học sinh

---

## Cách 3: Phát Hiện Ngủ Gật Đơn Giản

Chỉ dùng EAR (không cần YOLO):

```bash
python3 blinkDetect.py
```

**Tính Năng**:
- Theo dõi mắt thời gian thực
- Đếm số lần nhắm mắt
- Cảnh báo âm thanh khi ngủ gật
- Đơn giản, nhanh

---

## Cách 4: Phát Hiện Hành Vi Nâng Cao (Command Line)

### Với YOLO + Dlib (Đầy Đủ)

```bash
python3 behavior_detector.py
```

### Chỉ Dlib (Không YOLO)

```bash
python3 behavior_detector.py --no-yolo
```

### Tùy Chỉnh

```bash
python3 behavior_detector.py --camera 1 --sound alarm.wav --record
```

**Phím Tắt**:
- `q` = Thoát
- `r` = Reset trạng thái
- `s` = Chụp ảnh

---

## Cách 5: Web App (Streamlit)

```bash
streamlit run streamlit_app/streamlit_app.py
```

**Kết Quả**: Ứng dụng web mở tại `http://localhost:8501`

---

## Hướng Dẫn Chi Tiết: Chạy main.py

### Bước 1: Mở Terminal
```bash
# Trên macOS mở Terminal
open -a Terminal
```

### Bước 2: Chuyển Đến Thư Mục Dự Án
```bash
cd "/Users/anhduc/Desktop/CAM/student-drowsiness-detection-system"
```

### Bước 3: Chạy Chương Trình
```bash
python3 main.py
```

### Bước 4: Cửa Sổ GUI Xuất Hiện
Sẽ thấy cửa sổ với tiêu đề **"Hệ thống giám sát tập trung học sinh"**

### Bước 5: Chọn Chế Độ

| Nút | Chức Năng | Thời Gian |
|-----|-----------|----------|
| **Phát hiện khuôn mặt** | Xác định khuôn mặt trong camera | 1-2 phút |
| **Phát hiện ngủ gật** | Loại EAR đơn giản | 1-2 phút |
| **Phát hiện hành vi** | YOLO + Dlib (đầy đủ) | 2-3 phút |
| **Mở giao diện giám sát** | Camera + dashboard tích hợp | 1-2 phút |

---

## Hướng Dẫn Chi Tiết: Chạy app_gui.py (Tốt Nhất)

### Terminal Commands

```bash
# Bước 1: Điều hướng
cd "/Users/anhduc/Desktop/CAM/student-drowsiness-detection-system"

# Bước 2: Chạy
python3 app_gui.py
```

### Giao Diện
```
┌─────────────────────────────────────────────────────┐
│  Hệ thống giám sát tập trung học sinh              │
├──────────────────┬──────────────────────────────────┤
│                  │                                  │
│  Video Preview   │  Dashboard                       │
│  (trực tiếp)     │  - FPS: 25                       │
│  640x480         │  - Học sinh phát hiện: 1        │
│                  │  - Thời gian: 00:45              │
│                  │                                  │
│                  │  Chi tiết học sinh:              │
│                  │  - EAR: 0.23 (nhắm)             │
│                  │  - MAR: 0.45                     │
│                  │  - Pitch: 15° Yaw: 5°            │
│                  │                                  │
│                  │  Cảnh báo gần đây:               │
│                  │  [!!] 14:23:45 DROWSY            │
│                  │  [OK] 14:23:30 Normal            │
│                  │                                  │
│                  │  [Xóa Log] [Reset] [Dark Theme]  │
└──────────────────┴──────────────────────────────────┘

Nút trên cùng: [Bắt đầu] [YOLO] [Landmarks] [Chụp] [Ghi video] [Theme]
```

### Điều Khiển

**Thanh Công Cụ**:
- `Bắt đầu giám sát` = Bắt đầu/Dừng camera
- `YOLO` = Bật/Tắt phát hiện YOLO
- `Landmarks` = Hiển thị/Ẩn điểm mốc khuôn mặt
- `Chụp man hinh` = Lưu ảnh hiện tại
- `Ghi video` = Bắt đầu/Dừng ghi video
- `Theme` = Chuyển Dark/Light mode

**Dashboard**:
- Hiển thị FPS, số học sinh, thời gian session
- Chi tiết EAR, MAR, góc đầu cho từng học sinh
- Danh sách cảnh báo theo thứ tự thời gian

---

## Xử Lý Sự Cố

### Lỗi: "ModuleNotFoundError: No module named 'cv2'"

```bash
pip install opencv-python
pip install -r requirements.txt
```

### Lỗi: "Camera Not Found"

Kiểm tra:
```bash
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'Lỗi Camera')"
```

### Âm Thanh Không Phát

Kiểm tra file `alarm.wav` tồn tại:
```bash
ls -lh alarm.wav
```

### FPS Thấp (< 15 FPS)

Giải pháp:
- Đóng các ứng dụng khác
- Giảm độ phân giải camera
- Tắt YOLO: `python3 behavior_detector.py --no-yolo`

### Dlib Lỗi

```bash
pip install cmake
pip install dlib
```

---

## Tổng Kết: Lệnh Chạy Nhanh

| Mục Tiêu | Lệnh |
|----------|------|
| GUI Launcher chính | `python3 main.py` |
| Giám sát tích hợp (KHUYEN NGHI) | `python3 app_gui.py` |
| Phát hiện ngủ gật | `python3 blinkDetect.py` |
| Phát hiện hành vi | `python3 behavior_detector.py` |
| Web app | `streamlit run streamlit_app/streamlit_app.py` |

---

## Lưu Ý Quan Trọng

1. **Cần camera/webcam**: Dự án chạy với input từ camera
2. **Dlib 68 landmarks**: Đảm bảo file `shape_predictor_68_face_landmarks.dat` đã tải
3. **YOLO được tích hợp**: Sẽ tự tải `yolov8n.pt` lần đầu (có thể chậm)
4. **Âm thanh**: Cần file `alarm.wav` trong thư mục gốc
5. **FPS 15+**: Khuyến nghị để chạy trơn trượt

---

## Câu Hỏi Thường Gặp

**Q: Làm sao để dừng chương trình?**
A: Nhấn `q` hoặc đóng cửa sổ

**Q: Có thể lưu video không?**
A: Có, click "Ghi video" trong app_gui.py

**Q: Có thể chạy với nhiều camera?**
A: Có, thay đổi `--camera 1` trong command line

**Q: GPU có được dùng không?**
A: YOLO sẽ tự dùng GPU nếu có, không thì dùng CPU

**Q: Model ResNet có thể dùng được?**
A: Có, sau khi huấn luyện, đặt file trong `models/trained_models/`
