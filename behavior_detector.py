"""
=============================================================================
BEHAVIOR DETECTOR - Driver Monitoring System
=============================================================================
Phát hiện các hành vi ngủ gật và mất tập trung của người lái xe bằng cách
tích hợp nhiều thư viện:
  - YOLOv8 (ultralytics): Phát hiện nhiều người + điện thoại + vật thể
  - MediaPipe FaceMesh: Head pose estimation (góc đầu)
  - Dlib + EAR: Phát hiện nhắm mắt, nhấp nháy mắt
  - MAR (Mouth Aspect Ratio): Phát hiện ngáp
  - OpenCV: Xử lý ảnh, hiển thị

Hành vi phát hiện:
  1. DROWSY      - EAR thấp, mắt nhắm quá lâu
  2. MICROSLEEP  - Mắt nhắm liên tục > 1.5s
  3. YAWNING     - Miệng mở rộng (MAR)
  4. HEAD_DOWN   - Cúi đầu (pitch angle)
  5. HEAD_TURN   - Quay đầu sang ngang (yaw angle)
  6. PHONE_USE   - Dùng điện thoại (YOLO)
  7. DISTRACTED  - Mắt không nhìn thẳng (gaze)
  8. MULTI_PERSON- Nhiều người trong khung hình (YOLO)
  9. NO_FACE     - Không tìm thấy khuôn mặt (rời camera)
=============================================================================
"""

import cv2
import numpy as np
import time
import sys
import os
import math
from threading import Thread
from datetime import datetime
from collections import deque
import queue

# ─── Scipy ───────────────────────────────────────────────────────────────────
from scipy.spatial import distance as dist

# ─── Audio ────────────────────────────────────────────────────────────────────
try:
    import playsound as _playsound
    AUDIO_LIB = 'playsound'
except ImportError:
    try:
        import pygame
        pygame.mixer.init()
        AUDIO_LIB = 'pygame'
    except ImportError:
        AUDIO_LIB = None

# ─── Dlib ────────────────────────────────────────────────────────────────────
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("[WARN] dlib không khả dụng - tắt EAR detection")

# ─── MediaPipe ────────────────────────────────────────────────────────────────
try:
    # MediaPipe 0.10+ uses Tasks API — try legacy solutions first
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        mp_face_mesh   = mp.solutions.face_mesh
        mp_drawing     = mp.solutions.drawing_utils
        MP_AVAILABLE   = True
    else:
        # Try explicit import path for new versions
        try:
            from mediapipe.tasks import python as _mp_tasks  # noqa: F401
            MP_AVAILABLE = False  # Tasks API needs separate download, skip for now
            print("[WARN] mediapipe Tasks API detected - FaceMesh không dùng Tasks API")
        except Exception:
            MP_AVAILABLE = False
        mp_face_mesh = None
        mp_drawing   = None
except ImportError:
    MP_AVAILABLE = False
    mp_face_mesh = None
    mp_drawing   = None
    print("[WARN] mediapipe không khả dụng - dùng Dlib cho facial analysis")

# ─── YOLO (ultralytics) ───────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics (YOLOv8) không khả dụng - tắt object detection")


# =============================================================================
# CONSTANTS
# =============================================================================

# Ngưỡng EAR
EAR_THRESH          = 0.25
EAR_CONSEC_FRAMES   = 15       # số frame liên tiếp mắt nhắm = 1 lần cảnh báo

# Ngưỡng MAR (Mouth Aspect Ratio)
MAR_THRESH          = 0.65     # > threshold = ngáp
MAR_CONSEC_FRAMES   = 20

# Ngưỡng Head Pose (độ)
PITCH_DOWN_THRESH   = 20       # cúi đầu
PITCH_UP_THRESH     = -15      # ngẩng đầu
YAW_THRESH          = 30       # quay đầu ngang
HEAD_POSE_FRAMES    = 15       # frame liên tiếp mới cảnh báo

# No-face timeout
NO_FACE_SECONDS     = 3.0      # giây không thấy mặt = cảnh báo

# YOLO confidence
YOLO_CONFIDENCE     = 0.50

# MediaPipe landmarks cho mắt và miệng
# Left eye: 33, 160, 158, 133, 153, 144
# Right eye: 362, 385, 387, 263, 373, 380
MP_LEFT_EYE     = [33, 160, 158, 133, 153, 144]
MP_RIGHT_EYE    = [362, 385, 387, 263, 373, 380]
# Mouth outer: 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 402, 317, 14, 87, 178, 88, 95
MP_MOUTH        = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

# YOLO class IDs (COCO dataset)
YOLO_PERSON_ID  = 0
YOLO_PHONE_ID   = 67    # cell phone

# Severity levels
SEVERITY_LOW    = "LOW"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_HIGH   = "HIGH"
SEVERITY_CRITICAL = "CRITICAL"

# Colors (BGR)
COLOR_GREEN     = (0, 220, 50)
COLOR_YELLOW    = (0, 200, 255)
COLOR_ORANGE    = (0, 130, 255)
COLOR_RED       = (0, 0, 255)
COLOR_BLUE      = (255, 100, 0)
COLOR_WHITE     = (255, 255, 255)
COLOR_BLACK     = (0, 0, 0)
COLOR_CYAN      = (255, 200, 0)
COLOR_PURPLE    = (200, 0, 200)


# =============================================================================
# ALERT EVENT
# =============================================================================

class AlertEvent:
    """Đại diện cho một sự kiện cảnh báo"""
    def __init__(self, behavior_type, severity, message, person_id=0):
        self.behavior_type = behavior_type
        self.severity      = severity
        self.message       = message
        self.person_id     = person_id
        self.timestamp     = datetime.now()
        self.active        = True

    def to_dict(self):
        return {
            "type":       self.behavior_type,
            "severity":   self.severity,
            "message":    self.message,
            "person_id":  self.person_id,
            "timestamp":  self.timestamp.isoformat(),
        }

    def __repr__(self):
        return f"[{self.severity}] {self.behavior_type}: {self.message}"


# =============================================================================
# PERSON TRACKER – trạng thái riêng cho mỗi người
# =============================================================================

class PersonState:
    """Theo dõi trạng thái của một người"""
    def __init__(self, person_id: int):
        self.person_id = person_id

        # EAR
        self.ear_counter    = 0
        self.last_ear       = 1.0
        self.total_blinks   = 0
        self.drowsy_frames  = 0

        # MAR
        self.mar_counter    = 0
        self.last_mar       = 0.0
        self.yawn_count     = 0

        # Head pose
        self.head_down_cnt  = 0
        self.head_turn_cnt  = 0
        self.pitch          = 0.0
        self.yaw            = 0.0
        self.roll           = 0.0

        # No-face
        self.last_face_seen = time.time()
        self.face_visible   = False

        # Distraction eyes
        self.gaze_counter   = 0

        # Alerts
        self.active_alerts: list[str] = []
        self.alert_history: list[AlertEvent] = []


# =============================================================================
# AUDIO MANAGER
# =============================================================================

class AudioManager:
    """Quản lý phát âm thanh cảnh báo"""
    def __init__(self, sound_path: str = "alarm.wav"):
        self.sound_path   = sound_path
        self._alarm_on    = False
        self._thread      = None
        self._stop_queue  = queue.Queue()

    def play(self):
        if self._alarm_on:
            return
        if not os.path.exists(self.sound_path):
            print(f"[AUDIO] File không tồn tại: {self.sound_path}")
            return
        self._alarm_on = True
        self._thread = Thread(target=self._play_loop, daemon=True)
        self._thread.start()

    def stop(self):
        if self._alarm_on:
            self._alarm_on = False
            self._stop_queue.put(True)

    def _play_loop(self):
        if AUDIO_LIB == 'pygame':
            try:
                sound = pygame.mixer.Sound(self.sound_path)
                while self._alarm_on:
                    if not self._stop_queue.empty():
                        self._stop_queue.get()
                        break
                    sound.play()
                    while pygame.mixer.get_busy() and self._alarm_on:
                        pygame.time.Clock().tick(10)
            except Exception as e:
                print(f"[AUDIO] pygame error: {e}")
        elif AUDIO_LIB == 'playsound':
            while self._alarm_on:
                if not self._stop_queue.empty():
                    self._stop_queue.get()
                    break
                try:
                    _playsound.playsound(self.sound_path)
                except Exception as e:
                    print(f"[AUDIO] playsound error: {e}")
                    break


# =============================================================================
# YOLO DETECTOR – phát hiện người và điện thoại
# =============================================================================

class YOLODetector:
    """
    YOLOv8 detector cho:
      - Đếm số người trong khung hình
      - Phát hiện điện thoại
      - Phát hiện các vật thể gây mất tập trung khác
    """
    def __init__(self, model_name: str = "yolov8n.pt"):
        self.model      = None
        self.available  = YOLO_AVAILABLE
        if self.available:
            try:
                print(f"[YOLO] Đang tải model {model_name}...")
                self.model = YOLO(model_name)
                print("[YOLO] Model tải thành công")
            except Exception as e:
                print(f"[YOLO] Lỗi tải model: {e}")
                self.available = False

    def detect(self, frame: np.ndarray):
        """
        Trả về:
          - persons: list of (x1,y1,x2,y2, confidence)
          - phones:  list of (x1,y1,x2,y2, confidence)
          - all_detections: raw YOLO results
        """
        persons, phones = [], []
        if not self.available or self.model is None:
            return persons, phones, None

        results = self.model(frame, conf=YOLO_CONFIDENCE, verbose=False)
        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if cls == YOLO_PERSON_ID:
                    persons.append((x1, y1, x2, y2, conf))
                elif cls == YOLO_PHONE_ID:
                    phones.append((x1, y1, x2, y2, conf))
        return persons, phones, results

    def draw_detections(self, frame: np.ndarray,
                        persons: list, phones: list) -> np.ndarray:
        for (x1, y1, x2, y2, conf) in persons:
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BLUE, 2)
            cv2.putText(frame, f"Student {conf:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, COLOR_BLUE, 1, cv2.LINE_AA)
        for (x1, y1, x2, y2, conf) in phones:
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_PURPLE, 2)
            cv2.putText(frame, f"PHONE {conf:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, COLOR_PURPLE, 2, cv2.LINE_AA)
        return frame


# =============================================================================
# FACIAL ANALYZER – EAR, MAR, Head Pose dùng MediaPipe + Dlib
# =============================================================================

class FacialAnalyzer:
    """
    Phân tích khuôn mặt:
      - EAR (Eye Aspect Ratio) qua MediaPipe hoặc Dlib
      - MAR (Mouth Aspect Ratio) qua MediaPipe
      - Head pose estimation (pitch, yaw, roll)
    """

    # Camera matrix reference points
    MODEL_POINTS = np.array([
        (0.0,    0.0,    0.0),    # Nose tip
        (0.0,   -330.0, -65.0),   # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0,  170.0, -135.0),  # Right eye corner
        (-150.0,-150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ], dtype=np.float64)

    def __init__(self, use_dlib: bool = True):
        self.use_dlib    = use_dlib and DLIB_AVAILABLE
        self.use_mp      = MP_AVAILABLE
        self.dlib_detector  = None
        self.dlib_predictor = None
        self.face_mesh      = None

        if self.use_dlib:
            try:
                self.dlib_detector = dlib.get_frontal_face_detector()
                dat_path = "models/shape_predictor_68_face_landmarks.dat"
                if os.path.exists(dat_path):
                    self.dlib_predictor = dlib.shape_predictor(dat_path)
                else:
                    print("[Dlib] shape_predictor_68_face_landmarks.dat không tìm thấy")
                    self.use_dlib = False
            except Exception as e:
                print(f"[Dlib] Lỗi: {e}")
                self.use_dlib = False

        if self.use_mp:
            self.face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces  = 5,
                refine_landmarks = True,
                min_detection_confidence = 0.5,
                min_tracking_confidence  = 0.5,
            )

    # ── EAR ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _ear(pts):
        """Tính EAR từ 6 điểm landmark của mắt"""
        A = dist.euclidean(pts[1], pts[5])
        B = dist.euclidean(pts[2], pts[4])
        C = dist.euclidean(pts[0], pts[3])
        return (A + B) / (2.0 * max(C, 1e-6))

    # ── MAR ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _mar(pts):
        """Tính MAR từ 20 điểm landmark của miệng"""
        if len(pts) < 4:
            return 0.0
        top    = (pts[2][1] + pts[3][1]) / 2
        bottom = (pts[9][1] + pts[10][1]) / 2
        left   = pts[0][0]
        right  = pts[6][0]
        ver = abs(bottom - top)
        hor = abs(right  - left)
        return ver / max(hor, 1e-6)

    # ── Head pose từ MediaPipe ────────────────────────────────────────────────

    def _head_pose_mp(self, face_landmarks, image_shape):
        """Ước tính góc đầu từ MediaPipe face mesh"""
        h, w = image_shape[:2]
        focal = w
        cam_matrix = np.array([
            [focal, 0,     w / 2],
            [0,     focal, h / 2],
            [0,     0,     1   ]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        # Chọn 6 landmark: nose, chin, left/right eye corner, left/right mouth
        idx = [4, 152, 263, 33, 287, 57]  # nose, chin, R_eye, L_eye, R_mouth, L_mouth
        image_pts = []
        for i in idx:
            lm = face_landmarks.landmark[i]
            image_pts.append((lm.x * w, lm.y * h))
        image_pts = np.array(image_pts, dtype=np.float64)

        success, rot_vec, trs_vec = cv2.solvePnP(
            self.MODEL_POINTS, image_pts, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return 0, 0, 0

        rot_mat, _ = cv2.Rodrigues(rot_vec)
        proj_mat   = np.hstack((rot_mat, trs_vec))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_mat)
        pitch = float(euler[0])
        yaw   = float(euler[1])
        roll  = float(euler[2])
        return pitch, yaw, roll

    # ── Phân tích MediaPipe ───────────────────────────────────────────────────

    def analyze_mp(self, frame: np.ndarray):
        """
        Phân tích một frame với MediaPipe FaceMesh.
        Trả về list kết quả cho mỗi khuôn mặt tìm thấy:
          [{ 'ear': float, 'mar': float,
             'pitch': float, 'yaw': float, 'roll': float,
             'landmarks': ... }]
        """
        if not self.use_mp or self.face_mesh is None:
            return []

        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        faces  = []

        if not result.multi_face_landmarks:
            return faces

        h, w = frame.shape[:2]
        for face_landmarks in result.multi_face_landmarks:
            lms = face_landmarks.landmark

            # EAR
            def _pts(indices):
                return [(int(lms[i].x * w), int(lms[i].y * h)) for i in indices]

            left_pts  = _pts(MP_LEFT_EYE)
            right_pts = _pts(MP_RIGHT_EYE)
            ear = (self._ear(left_pts) + self._ear(right_pts)) / 2.0

            # MAR
            mouth_pts = _pts(MP_MOUTH[:20])
            mar = self._mar(mouth_pts) if len(mouth_pts) >= 12 else 0.0

            # Head pose
            pitch, yaw, roll = self._head_pose_mp(face_landmarks, frame.shape)

            faces.append({
                'ear'       : ear,
                'mar'       : mar,
                'pitch'     : pitch,
                'yaw'       : yaw,
                'roll'      : roll,
                'landmarks' : face_landmarks,
                'left_eye'  : left_pts,
                'right_eye' : right_pts,
                'mouth'     : mouth_pts,
            })
        return faces

    # ── Phân tích Dlib (backup) ───────────────────────────────────────────────

    def analyze_dlib(self, frame: np.ndarray):
        """Phân tích frame bằng Dlib: EAR, MAR, Head Pose từ 68 landmarks"""
        if not self.use_dlib:
            return []
        h, w = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.dlib_detector(gray, 0)
        faces = []
        for rect in rects:
            shape = self.dlib_predictor(gray, rect)
            pts   = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

            # EAR
            left   = pts[36:42]
            right  = pts[42:48]
            ear    = (self._ear(left) + self._ear(right)) / 2.0

            # MAR – dùng điểm miệng 48-67 (outer + inner lips)
            mouth_outer = pts[48:68]
            # vertical: điểm 51 (top) và 57 (bottom), horizontal: 48 (left) 54 (right)
            top_lip    = pts[51]
            bot_lip    = pts[57]
            left_mouth = pts[48]
            right_mouth= pts[54]
            mar_ver    = dist.euclidean(top_lip, bot_lip)
            mar_hor    = dist.euclidean(left_mouth, right_mouth)
            mar        = mar_ver / max(mar_hor, 1e-6)

            # Head pose từ 6 điểm Dlib chuẩn
            image_pts = np.array([
                pts[30],   # nose tip
                pts[8],    # chin
                pts[36],   # left eye corner
                pts[45],   # right eye corner
                pts[48],   # left mouth
                pts[54],   # right mouth
            ], dtype=np.float64)

            focal    = w
            cam_mat  = np.array([[focal, 0, w / 2],
                                 [0, focal, h / 2],
                                 [0, 0, 1]], dtype=np.float64)
            dist_c   = np.zeros((4, 1))

            pitch, yaw, roll = 0.0, 0.0, 0.0
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    self.MODEL_POINTS, image_pts, cam_mat, dist_c,
                    flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    rmat, _ = cv2.Rodrigues(rvec)
                    proj    = np.hstack((rmat, tvec))
                    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
                    pitch = float(euler[0])
                    yaw   = float(euler[1])
                    roll  = float(euler[2])
            except Exception:
                pass

            faces.append({
                'ear'       : ear,
                'mar'       : mar,
                'pitch'     : pitch,
                'yaw'       : yaw,
                'roll'      : roll,
                'landmarks' : pts,
                'left_eye'  : left,
                'right_eye' : right,
                'mouth'     : mouth_outer,
                'bbox'      : (rect.left(), rect.top(), rect.right(), rect.bottom()),
            })
        return faces

    def analyze(self, frame: np.ndarray):
        """Phân tích frame - ưu tiên MediaPipe, fallback Dlib"""
        faces = []
        if self.use_mp and mp_face_mesh is not None:
            faces = self.analyze_mp(frame)
        if not faces:
            faces = self.analyze_dlib(frame)
        return faces


# =============================================================================
# BEHAVIOR ANALYZER – logic cảnh báo cho từng người
# =============================================================================

class BehaviorAnalyzer:
    """Áp dụng logic phát hiện hành vi lên kết quả facial analysis"""

    def __init__(self):
        self.states: dict[int, PersonState] = {}

    def get_state(self, person_id: int) -> PersonState:
        if person_id not in self.states:
            self.states[person_id] = PersonState(person_id)
        return self.states[person_id]

    def analyze(self, person_id: int, face_data: dict, yolo_phones: list) -> list[AlertEvent]:
        """Trả về danh sách AlertEvent cho người này trong frame này"""
        alerts = []
        st     = self.get_state(person_id)
        st.face_visible   = True
        st.last_face_seen = time.time()

        ear   = face_data.get('ear', 1.0)
        mar   = face_data.get('mar', 0.0)
        pitch = face_data.get('pitch', 0.0)
        yaw   = face_data.get('yaw', 0.0)

        st.last_ear = ear
        st.last_mar = mar
        st.pitch    = pitch
        st.yaw      = yaw

        # 1. Drowsy / Microsleep: EAR
        if ear < EAR_THRESH:
            st.ear_counter += 1
        else:
            if st.ear_counter >= EAR_CONSEC_FRAMES:
                st.total_blinks += 1
            st.ear_counter = 0

        if st.ear_counter >= EAR_CONSEC_FRAMES:
            severity = SEVERITY_HIGH if st.ear_counter >= EAR_CONSEC_FRAMES * 2 else SEVERITY_MEDIUM
            label    = "MICROSLEEP" if st.ear_counter >= EAR_CONSEC_FRAMES * 2 else "DROWSY"
            alerts.append(AlertEvent(label, severity,
                f"Mắt nhắm {st.ear_counter} frame liên tiếp (EAR={ear:.3f})",
                person_id))

        # 2. Yawning: MAR
        if mar > MAR_THRESH:
            st.mar_counter += 1
        else:
            if st.mar_counter >= MAR_CONSEC_FRAMES:
                st.yawn_count += 1
            st.mar_counter = 0

        if st.mar_counter >= MAR_CONSEC_FRAMES:
            alerts.append(AlertEvent("YAWNING", SEVERITY_MEDIUM,
                f"Ngáp phát hiện (MAR={mar:.3f})", person_id))

        # 3. Head down
        if pitch > PITCH_DOWN_THRESH:
            st.head_down_cnt += 1
        else:
            st.head_down_cnt = max(0, st.head_down_cnt - 1)

        if st.head_down_cnt >= HEAD_POSE_FRAMES:
            alerts.append(AlertEvent("HEAD_DOWN", SEVERITY_MEDIUM,
                f"Cúi đầu (pitch={pitch:.1f}°)", person_id))

        # 4. Head turning
        if abs(yaw) > YAW_THRESH:
            st.head_turn_cnt += 1
        else:
            st.head_turn_cnt = max(0, st.head_turn_cnt - 1)

        if st.head_turn_cnt >= HEAD_POSE_FRAMES:
            direction = "trái" if yaw < 0 else "phải"
            alerts.append(AlertEvent("HEAD_TURN", SEVERITY_MEDIUM,
                f"Quay đầu {direction} (yaw={yaw:.1f}°)", person_id))

        # 5. Phone usage (YOLO) – bất kỳ phone nào trong frame
        if len(yolo_phones) > 0:
            alerts.append(AlertEvent("PHONE_USE", SEVERITY_HIGH,
                f"Phát hiện {len(yolo_phones)} điện thoại trong khung hình",
                person_id))

        # 6. Yawn + drowsy combo = CRITICAL
        if st.yawn_count >= 2 and st.ear_counter > 0:
            alerts.append(AlertEvent("FATIGUE_HIGH", SEVERITY_CRITICAL,
                f"Mệt mỏi nghiêm trọng: ngáp {st.yawn_count} lần + mắt nhắm",
                person_id))

        return alerts

    def check_no_face(self, all_face_ids_seen: list[int]) -> list[AlertEvent]:
        """Kiểm tra người nào không thấy mặt quá lâu"""
        alerts = []
        for pid, st in self.states.items():
            if pid not in all_face_ids_seen:
                st.face_visible = False
                elapsed = time.time() - st.last_face_seen
                if elapsed > NO_FACE_SECONDS:
                    alerts.append(AlertEvent("NO_FACE", SEVERITY_MEDIUM,
                        f"Không thấy khuôn mặt {elapsed:.1f}s", pid))
        return alerts


# =============================================================================
# OVERLAY RENDERER – vẽ thông tin lên frame
# =============================================================================

class OverlayRenderer:
    """Vẽ thông tin realtime lên frame video"""

    SEVERITY_COLORS = {
        SEVERITY_LOW     : COLOR_GREEN,
        SEVERITY_MEDIUM  : COLOR_YELLOW,
        SEVERITY_HIGH    : COLOR_ORANGE,
        SEVERITY_CRITICAL: COLOR_RED,
    }

    BEHAVIOR_EMOJIS = {
        "DROWSY"      : "😴",
        "MICROSLEEP"  : "💤",
        "YAWNING"     : "🥱",
        "HEAD_DOWN"   : "👇",
        "HEAD_TURN"   : "👀",
        "PHONE_USE"   : "📱",
        "DISTRACTED"  : "🔍",
        "NO_FACE"     : "❓",
        "MULTI_PERSON": "👥",
        "FATIGUE_HIGH": "⚠️",
        "NORMAL"      : "✅",
    }

    def draw_metrics_panel(self, frame: np.ndarray,
                           states: dict, alerts: list[AlertEvent]) -> np.ndarray:
        """Vẽ panel thông tin ở góc trên trái"""
        h, w = frame.shape[:2]
        panel_w = 320
        panel_h = min(40 + len(states) * 70 + 30, h)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        y = 20
        cv2.putText(frame, "STUDENT MONITOR",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    COLOR_CYAN, 1, cv2.LINE_AA)
        y += 8
        cv2.line(frame, (10, y), (panel_w - 10, y), COLOR_CYAN, 1)
        y += 18

        for pid, st in states.items():
            # Header
            face_color = COLOR_GREEN if st.face_visible else COLOR_RED
            cv2.putText(frame, f"Student #{pid + 1}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        face_color, 1, cv2.LINE_AA)
            y += 16

            # EAR bar
            ear_val = max(0.0, min(1.0, st.last_ear / 0.4))
            bar_w   = int(ear_val * 120)
            ear_clr = COLOR_GREEN if st.last_ear > EAR_THRESH else COLOR_RED
            cv2.rectangle(frame, (10, y), (130, y + 8), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, y), (10 + bar_w, y + 8), ear_clr, -1)
            cv2.putText(frame, f"EAR:{st.last_ear:.2f}",
                        (135, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        COLOR_WHITE, 1, cv2.LINE_AA)
            y += 14

            # MAR + head
            cv2.putText(frame,
                        f"MAR:{st.last_mar:.2f}  P:{st.pitch:.0f} Y:{st.yaw:.0f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        COLOR_WHITE, 1, cv2.LINE_AA)
            y += 14

            # Stats
            cv2.putText(frame,
                        f"Blinks:{st.total_blinks}  Yawns:{st.yawn_count}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        COLOR_WHITE, 1, cv2.LINE_AA)
            y += 16

        return frame

    def draw_alert_banner(self, frame: np.ndarray,
                          alerts: list[AlertEvent]) -> np.ndarray:
        """Vẽ banner cảnh báo nổi bật"""
        if not alerts:
            return frame
        h, w = frame.shape[:2]

        # Lấy alert nghiêm trọng nhất
        severity_order = {SEVERITY_LOW: 0, SEVERITY_MEDIUM: 1,
                          SEVERITY_HIGH: 2, SEVERITY_CRITICAL: 3}
        top_alert = max(alerts, key=lambda a: severity_order.get(a.severity, 0))
        color     = self.SEVERITY_COLORS.get(top_alert.severity, COLOR_RED)

        # Flash effect
        if top_alert.severity == SEVERITY_CRITICAL:
            t = time.time()
            if int(t * 4) % 2 == 0:
                color = COLOR_RED
            else:
                color = COLOR_ORANGE

        # Banner
        banner_h = 55
        overlay  = frame.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        label = top_alert.behavior_type.replace("_", " ")
        cv2.putText(frame, f"  ⚠  {label}  —  {top_alert.message}",
                    (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    color, 2, cv2.LINE_AA)

        # Severity badge
        badge_txt = top_alert.severity
        (tw, _), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (w - tw - 20, h - banner_h + 5),
                      (w - 5, h - banner_h + 28), color, -1)
        cv2.putText(frame, badge_txt,
                    (w - tw - 12, h - banner_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BLACK, 1, cv2.LINE_AA)

        # Đường viền màu theo severity
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)
        return frame

    def draw_face_landmarks(self, frame: np.ndarray, face_data: dict) -> np.ndarray:
        """Vẽ landmarks mắt, miệng và bounding box khuôn mặt"""
        for pt in face_data.get('left_eye', []):
            cv2.circle(frame, pt, 2, COLOR_GREEN, -1, cv2.LINE_AA)
        for pt in face_data.get('right_eye', []):
            cv2.circle(frame, pt, 2, COLOR_GREEN, -1, cv2.LINE_AA)
        for pt in face_data.get('mouth', []):
            cv2.circle(frame, pt, 1, COLOR_YELLOW, -1, cv2.LINE_AA)
        # Bounding box khuôn mặt (Dlib)
        bbox = face_data.get('bbox')
        if bbox:
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                          COLOR_CYAN, 1)
        return frame

    def draw_multi_person_warning(self, frame: np.ndarray,
                                  n_persons: int) -> np.ndarray:
        if n_persons > 1:
            h, w = frame.shape[:2]
            cv2.putText(frame,
                        f"STUDENTS: {n_persons} detected",
                        (w // 2 - 150, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_CYAN, 2, cv2.LINE_AA)
        return frame

    def draw_status_icon(self, frame: np.ndarray, alerts: list[AlertEvent]) -> np.ndarray:
        """Icon tròn trạng thái góc trên phải"""
        h, w = frame.shape[:2]
        cx, cy, r = w - 40, 40, 25
        if not alerts:
            cv2.circle(frame, (cx, cy), r, COLOR_GREEN, -1)
            cv2.putText(frame, "OK", (cx - 12, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BLACK, 2)
        else:
            severity_order = {SEVERITY_LOW: 0, SEVERITY_MEDIUM: 1,
                              SEVERITY_HIGH: 2, SEVERITY_CRITICAL: 3}
            top = max(alerts, key=lambda a: severity_order.get(a.severity, 0))
            color = self.SEVERITY_COLORS.get(top.severity, COLOR_RED)
            cv2.circle(frame, (cx, cy), r, color, -1)
            cv2.putText(frame, "!", (cx - 4, cy + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_BLACK, 3)
        return frame


# =============================================================================
# MAIN DETECTOR – orchestrates everything
# =============================================================================

class BehaviorDetector:
    """
    Bộ phát hiện hành vi chính.
    Sử dụng:
        detector = BehaviorDetector()
        detector.run()          # chạy từ webcam
        # hoặc xử lý từng frame:
        result = detector.process_frame(frame)
    """

    def __init__(self,
                 camera_id: int = 0,
                 sound_path: str = "alarm.wav",
                 use_yolo: bool = True,
                 yolo_model: str = "yolov8n.pt",
                 show_landmarks: bool = True,
                 show_metrics: bool = True,
                 record_output: bool = False,
                 output_path: str = "output_behavior.avi"):

        print("=" * 65)
        print("  BEHAVIOR DETECTOR – Classroom Attention Monitor (CAM)")
        print("=" * 65)

        self.camera_id       = camera_id
        self.show_landmarks  = show_landmarks
        self.show_metrics    = show_metrics
        self.record_output   = record_output
        self.output_path     = output_path

        self.yolo     = YOLODetector(yolo_model) if use_yolo else None
        self.analyzer = FacialAnalyzer()
        self.behavior = BehaviorAnalyzer()
        self.renderer = OverlayRenderer()
        self.audio    = AudioManager(sound_path)

        self.session_start   = datetime.now()
        self.frame_count     = 0
        self.all_alerts      = []

        # Alert cooldown (tránh spam)
        self._last_alert_time: dict[str, float] = {}
        self._alert_cooldown = 3.0  # giây

        print(f"  YOLO      : {'✅ YOLOv8' if (self.yolo and self.yolo.available) else '❌ Tắt'}")
        print(f"  MediaPipe : {'✅ FaceMesh' if MP_AVAILABLE else '❌ Tắt'}")
        print(f"  Dlib      : {'✅ Active' if DLIB_AVAILABLE else '❌ Tắt'}")
        print(f"  Audio     : {'✅ ' + AUDIO_LIB if AUDIO_LIB else '❌ Tắt'}")
        print("=" * 65)

    def _should_alert(self, alert_type: str) -> bool:
        now = time.time()
        last = self._last_alert_time.get(alert_type, 0)
        if now - last > self._alert_cooldown:
            self._last_alert_time[alert_type] = now
            return True
        return False

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Xử lý một frame, trả về dict chứa:
          - 'frame'   : frame đã vẽ overlay
          - 'alerts'  : list AlertEvent
          - 'persons' : số người YOLO phát hiện
          - 'phones'  : số điện thoại phát hiện
          - 'faces'   : số khuôn mặt phân tích
        """
        self.frame_count += 1
        all_alerts = []

        # ── YOLO detection ────────────────────────────────────────────────────
        persons, phones = [], []
        if self.yolo and self.yolo.available:
            persons, phones, _ = self.yolo.detect(frame)
            frame = self.yolo.draw_detections(frame, persons, phones)

        # Multi-person alert
        if len(persons) > 1:
            frame = self.renderer.draw_multi_person_warning(frame, len(persons))
            mp_alert = AlertEvent("MULTI_PERSON", SEVERITY_MEDIUM,
                                  f"{len(persons)} học sinh trong khung hình", -1)
            if self._should_alert("MULTI_PERSON"):
                all_alerts.append(mp_alert)

        # ── Facial analysis ───────────────────────────────────────────────────
        faces = self.analyzer.analyze(frame)

        face_ids_seen = list(range(len(faces)))
        for i, face_data in enumerate(faces):
            # Vẽ landmarks
            if self.show_landmarks:
                frame = self.renderer.draw_face_landmarks(frame, face_data)

            # Phân tích hành vi
            behavior_alerts = self.behavior.analyze(i, face_data, phones)

            for alert in behavior_alerts:
                if self._should_alert(f"{i}_{alert.behavior_type}"):
                    all_alerts.append(alert)
                    self.all_alerts.append(alert)

        # No-face check
        no_face_alerts = self.behavior.check_no_face(face_ids_seen)
        for alert in no_face_alerts:
            if self._should_alert(f"{alert.person_id}_NO_FACE"):
                all_alerts.append(alert)

        # ── Audio alarm ───────────────────────────────────────────────────────
        high_alerts = [a for a in all_alerts
                       if a.severity in (SEVERITY_HIGH, SEVERITY_CRITICAL)]
        if high_alerts:
            self.audio.play()
        else:
            self.audio.stop()

        # ── Overlay ───────────────────────────────────────────────────────────
        if self.show_metrics:
            frame = self.renderer.draw_metrics_panel(
                frame, self.behavior.states, all_alerts)

        frame = self.renderer.draw_alert_banner(frame, all_alerts)
        frame = self.renderer.draw_status_icon(frame, all_alerts)

        # FPS
        if self.frame_count % 30 == 0:
            self._fps_t = time.time()
        fps_display = ""
        h, w = frame.shape[:2]
        cv2.putText(frame, f"Faces: {len(faces)}  |  F:{self.frame_count}",
                    (10, h - 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        return {
            'frame'  : frame,
            'alerts' : all_alerts,
            'persons': len(persons),
            'phones' : len(phones),
            'faces'  : len(faces),
        }

    def run(self):
        """Vòng lặp chính – đọc từ webcam và xử lý real-time"""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[ERROR] Không mở được camera {self.camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        vid_writer = None
        if self.record_output:
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            vid_writer = cv2.VideoWriter(
                self.output_path, fourcc, 15, (actual_w, actual_h))
            print(f"[REC] Đang ghi vào {self.output_path}")

        print("\n▶  Đang chạy — nhấn 'q' để thoát, 'r' để reset, 's' để screenshot\n")

        fps_t = time.time()
        fps   = 0.0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Không đọc được frame")
                continue

            # Xử lý
            result = self.process_frame(frame)
            out    = result['frame']

            # FPS
            fps_t2 = time.time()
            elapsed = fps_t2 - fps_t
            if elapsed > 0:
                fps = 1.0 / elapsed
            fps_t = fps_t2
            cv2.putText(out, f"FPS: {fps:.1f}",
                        (out.shape[1] - 100, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

            cv2.imshow("Behavior Detector – Classroom Attention Monitor", out)

            if vid_writer:
                vid_writer.write(out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reset tất cả trạng thái
                self.behavior.states.clear()
                self._last_alert_time.clear()
                print("[RESET] Đã reset trạng thái")
            elif key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"screenshot_{ts}.jpg"
                cv2.imwrite(fname, out)
                print(f"[SCREENSHOT] Đã lưu: {fname}")

        cap.release()
        if vid_writer:
            vid_writer.release()
        cv2.destroyAllWindows()
        self.audio.stop()
        self._print_session_summary()

    def _print_session_summary(self):
        """In tóm tắt phiên"""
        duration = (datetime.now() - self.session_start).total_seconds() / 60
        print("\n" + "=" * 65)
        print("  SESSION SUMMARY")
        print("=" * 65)
        print(f"  Thời gian    : {duration:.2f} phút")
        print(f"  Tổng frames  : {self.frame_count}")

        # Thống kê theo loại
        from collections import Counter
        type_counts = Counter(a.behavior_type for a in self.all_alerts)
        if type_counts:
            print("  Cảnh báo:")
            for btype, count in type_counts.most_common():
                print(f"    {btype:20s}: {count}")
        else:
            print("  Không có cảnh báo trong phiên này ✅")
        print("=" * 65)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Behavior Detector – Classroom Attention Monitor")
    parser.add_argument("--camera",      type=int,  default=0,
                        help="Camera ID (mặc định: 0)")
    parser.add_argument("--no-yolo",     action="store_true",
                        help="Tắt YOLO detection")
    parser.add_argument("--yolo-model",  type=str,  default="yolov8n.pt",
                        help="YOLO model (yolov8n.pt, yolov8s.pt, ...)")
    parser.add_argument("--record",      action="store_true",
                        help="Ghi video output")
    parser.add_argument("--no-landmarks", action="store_true",
                        help="Ẩn facial landmarks")
    parser.add_argument("--sound",       type=str,  default="alarm.wav",
                        help="File âm thanh cảnh báo")
    args = parser.parse_args()

    detector = BehaviorDetector(
        camera_id      = args.camera,
        sound_path     = args.sound,
        use_yolo       = not args.no_yolo,
        yolo_model     = args.yolo_model,
        show_landmarks = not args.no_landmarks,
        record_output  = args.record,
    )
    detector.run()
