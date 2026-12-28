#!/usr/bin/env python3
"""
ALL-IN-ONE Intrusion Detector
Raspberry Pi 4B + OV5647 (rotate 180°) + YOLOv8n (person) + LBPH (face) + Vibration + GPIO Siren + Telegram
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.append("/home/piwa/sensor_seq")

from intrusion_controller import IntrusionController, OutboundAlert  # type: ignore

# ===================== CẤU HÌNH =====================
FACES_DB_DIR = Path(os.environ.get("FACES_DB_DIR", "/home/piwa/sensor_seq/data/known_faces"))
TMP_CAP_DIR = Path(os.environ.get("TMP_CAP_DIR", "/home/piwa/tmp_captures"))

YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "/home/piwa/yolov8n.pt").strip()
YOLO_CONF = float(os.environ.get("YOLO_CONF", "0.45"))

LBPH_MAX_DIST = float(os.environ.get("LBPH_MAX_DIST", "115.0"))
MIN_FACE_BLUR_VAR = float(os.environ.get("MIN_FACE_BLUR_VAR", "35.0"))
FACE_RECOG_HOLD_S = float(os.environ.get("FACE_RECOG_HOLD_S", "5.0"))
STRANGER_HOLD_S = float(os.environ.get("STRANGER_HOLD_S", "60.0"))
DOOR_HOLD_S = float(os.environ.get("DOOR_HOLD_S", "30.0"))
TICK_INTERVAL_S = float(os.environ.get("TICK_INTERVAL_S", "0.1"))

LEVEL3_LOCK_S = float(os.environ.get("LEVEL3_LOCK_S", "30.0"))
LEVEL3_PULSE_S = float(os.environ.get("LEVEL3_PULSE_S", "0.8"))
LEVEL3_MIN_GAP_S = float(os.environ.get("LEVEL3_MIN_GAP_S", "5.0"))
DEPARTURE_TIMEOUT_S = float(os.environ.get("DEPARTURE_TIMEOUT_S", "120.0"))

TOKEN = os.environ.get("TG_BOT_TOKEN", "8929567931:AAGyNFjMSPxpAE0ZhfZam4pGDaJD5CRBwkA").strip()
CHAT_ID = os.environ.get("TG_CHAT_ID", "8818213898").strip()

# ===================== ĐỒNG BỘ & TRẠNG THÁI =====================
ctrl_lock = threading.RLock()
stop_event = threading.Event()
alert_queue: "queue.Queue[Optional[OutboundAlert]]" = queue.Queue()
ctrl_holder: Dict[str, Optional[IntrusionController]] = {"ctrl": None}
_CTRL_REF: Optional[IntrusionController] = None

face_session: Dict[str, Any] = {
    "start_t": None,
    "last_seen_t": 0.0,
    "face_start_t": None,
    "face_last_seen_t": 0.0,
    "candidate_name": None,
    "candidate_since_t": None,
    "unknown_face_sent": False,
    "stranger_sent": False,
    "welcomed_name": None,
    "door_start_t": None,
    "door_sent": False,
    "last_frame": None,
    "level3_until": 0.0,
    "level3_latched": False,
    "level3_last_pulse_t": 0.0,
    "siren_mute_until": 0.0,
    "pending_add_chat_id": None,
    "pending_add_name": None,
    "pending_add_count": 0,
    "pending_conflict_name": None,
    "watch_active": False,
    "watch_level": 0,
    "watch_kind": "",
    "watch_reason": "",
    "watch_snap": None,
    "watch_last_seen_t": 0.0,
    "watch_left_sent": False,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def _rot180(img: Any) -> Any:
    try:
        if img is not None and getattr(img, "size", 0) > 0:
            return cv2.rotate(img, cv2.ROTATE_180)
    except Exception:
        pass
    return img


# ===================== TELEGRAM HELPERS =====================
def _api_post(method: str, payload_bytes: bytes, timeout_s: float = 25.0) -> Dict[str, Any]:
    url = f"https://api.telegram.org/bot{TOKEN}/{method}"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={"Connection": "close"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def send_message(chat_id: str, text: str, reply_markup: Optional[str] = None) -> None:
    if not TOKEN or not chat_id:
        return
    params: Dict[str, str] = {"chat_id": chat_id, "text": text}
    if reply_markup:
        params["reply_markup"] = reply_markup
    body = urllib.parse.urlencode(params).encode("utf-8")
    _api_post("sendMessage", body)


def answer_callback(callback_query_id: str, text: str = "") -> None:
    if not TOKEN or not callback_query_id:
        return
    body = urllib.parse.urlencode(
        {"callback_query_id": callback_query_id, "text": text}
    ).encode("utf-8")
    _api_post("answerCallbackQuery", body)


def build_inline_keyboard(rows: List[List[Tuple[str, str]]]) -> str:
    keyboard = [
        [{"text": label, "callback_data": data} for label, data in row]
        for row in rows
    ]
    return json.dumps({"inline_keyboard": keyboard}, ensure_ascii=False)


def send_photo(
    chat_id: str,
    caption: str,
    image_path: Optional[str],
    reply_markup: Optional[str] = None,
) -> None:
    if not TOKEN or not chat_id:
        return
    if not image_path or not os.path.exists(image_path):
        send_message(chat_id, caption, reply_markup=reply_markup)
        return

    boundary = f"----PiwaBoundary{uuid.uuid4().hex}"
    parts: List[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        parts.append(value.encode("utf-8"))
        parts.append(b"\r\n")

    add_field("chat_id", chat_id)
    add_field("caption", caption)
    if reply_markup:
        add_field("reply_markup", reply_markup)

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        f'Content-Disposition: form-data; name="photo"; filename="{os.path.basename(image_path)}"\r\n'.encode(
            "utf-8"
        )
    )
    parts.append(b"Content-Type: image/jpeg\r\n\r\n")
    parts.append(img_bytes)
    parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Connection": "close",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
    if last_err is not None:
        raise last_err


# ===================== ĐIỀU KHIỂN CÒI & LATCH MỨC 3 =====================
def _pulse_siren_once(ctrl: IntrusionController, dur_s: float = LEVEL3_PULSE_S) -> None:
    def _worker() -> None:
        try:
            with ctrl_lock:
                ctrl.set_siren(True, latch=False)
            time.sleep(dur_s)
        finally:
            try:
                with ctrl_lock:
                    ctrl.set_siren(False, latch=False)
            except Exception:
                pass

    threading.Thread(target=_worker, daemon=True).start()


def _arm_level3_once() -> bool:
    now = time.monotonic()
    with ctrl_lock:
        if now - float(face_session.get("level3_last_pulse_t", 0.0)) < LEVEL3_MIN_GAP_S:
            return False
        if bool(face_session.get("level3_latched", False)):
            return False
        face_session["level3_latched"] = True
        face_session["level3_last_pulse_t"] = now
        face_session["level3_until"] = now + LEVEL3_LOCK_S
        ctrl = _CTRL_REF or ctrl_holder.get("ctrl")
    if ctrl is not None:
        _pulse_siren_once(ctrl, dur_s=LEVEL3_PULSE_S)
    return True


def _reset_level3_latch() -> None:
    with ctrl_lock:
        face_session["level3_latched"] = False
        face_session["level3_until"] = 0.0
        face_session["siren_mute_until"] = 0.0
        face_session["door_sent"] = False
        ctrl = _CTRL_REF or ctrl_holder.get("ctrl")
        if ctrl is not None:
            try:
                ctrl.set_siren(False, latch=False)
                if hasattr(ctrl, "_siren_latched"):
                    ctrl._siren_latched = False
                if hasattr(ctrl, "_siren_on"):
                    ctrl._siren_on = False
            except Exception:
                pass


def _force_siren_on() -> None:
    with ctrl_lock:
        ctrl = _CTRL_REF or ctrl_holder.get("ctrl")
        if ctrl is not None:
            ctrl.set_siren(True, latch=True)


def _force_siren_off() -> None:
    _reset_level3_latch()


def _capture_level3_now() -> Optional[str]:
    TMP_CAP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_CAP_DIR / "level3_pulse.jpg"
    with ctrl_lock:
        frame = face_session.get("last_frame")
    frame = _rot180(frame)
    if frame is not None and getattr(frame, "size", 0) > 0:
        cv2.imwrite(str(out_path), frame)
        return str(out_path)
    return None


# ===================== YOLOV8N PERSON DETECTOR =====================
class YoloPersonDetector:
    def __init__(self) -> None:
        self.model: Optional[Any] = None
        self._load_model()

    def _find_weights(self) -> Optional[str]:
        candidates = [
            YOLO_MODEL_PATH,
            "/home/piwa/yolov8n.pt",
            "/home/piwa/sensor_seq/yolov8n_ncnn_model",
            "/home/piwa/yolov8n_ncnn_model",
            "/home/piwa/sensor_seq/yolov8n.pt",
            "/home/piwa/yolov8n.onnx",
        ]
        for c in candidates:
            if c and os.path.exists(c):
                return c
        return None

    def _load_model(self) -> None:
        weights = self._find_weights()
        if not weights:
            log("[YOLO] Không thấy weights yolov8n, dùng fallback motion/face.")
            return
        try:
            from ultralytics import YOLO  # type: ignore

            self.model = YOLO(weights, task="detect")
            log(f"[YOLO] Đã nạp: {weights}")
        except Exception as e:
            log(f"[YOLO err] {e} (dùng fallback)")
            self.model = None

    def detect_persons(self, frame_bgr: Any) -> List[Tuple[int, int, int, int]]:
        if self.model is None or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return []
        try:
            results = self.model.predict(
                frame_bgr, imgsz=320, conf=YOLO_CONF, classes=[0], verbose=False
            )
            boxes: List[Tuple[int, int, int, int]] = []
            for r in results:
                if r.boxes is None:
                    continue
                for b in r.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(v) for v in b[:4]]
                    if x2 > x1 and y2 > y1:
                        boxes.append((x1, y1, x2 - x1, y2 - y1))
            return boxes
        except Exception as e:
            log(f"[YOLO pred err] {e}")
            return []


# ===================== NHẬN DIỆN KHUÔN MẶT (LBPH + EQUALIZE) =====================
class FaceRecognizerLBPH:
    def __init__(self, db_dir: Path) -> None:
        self.db_dir = db_dir
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.recognizer: Optional[Any] = None
        self.names: List[str] = []
        self.reload()

    def _prep_roi(self, gray_roi: Any) -> Any:
        resized = cv2.resize(gray_roi, (200, 200))
        return cv2.equalizeHist(resized)

    def reload(self) -> None:
        self.db_dir.mkdir(parents=True, exist_ok=True)
        images: List[Any] = []
        labels: List[int] = []
        names: List[str] = []

        persons = sorted([p for p in self.db_dir.iterdir() if p.is_dir()])
        for person_dir in persons:
            sample_files = sorted(
                list(person_dir.glob("*.jpg"))
                + list(person_dir.glob("*.jpeg"))
                + list(person_dir.glob("*.png"))
            )
            if not sample_files:
                continue
            label_id = len(names)
            names.append(person_dir.name)
            for fp in sample_files:
                img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                faces = self.cascade.detectMultiScale(
                    img, scaleFactor=1.12, minNeighbors=4, minSize=(50, 50)
                )
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    roi = self._prep_roi(img[y : y + h, x : x + w])
                else:
                    roi = self._prep_roi(img)
                images.append(roi)
                labels.append(label_id)

        self.names = names
        if images and hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create"):
            rec = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
            rec.train(images, np.array(labels, dtype=np.int32))
            self.recognizer = rec
        else:
            self.recognizer = None

    def count_samples(self, name: str) -> int:
        p = self.db_dir / name
        if not p.is_dir():
            return 0
        return len(
            list(p.glob("*.jpg")) + list(p.glob("*.jpeg")) + list(p.glob("*.png"))
        )

    def validate_upload_bytes(self, raw_bytes: bytes) -> Tuple[bool, Optional[bytes]]:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or getattr(img, "size", 0) == 0:
            return False, None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=4, minSize=(55, 55)
        )
        if len(faces) == 0 or blur_var < MIN_FACE_BLUR_VAR:
            return False, None
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        if w < 55 or h < 55:
            return False, None
        crop = img[y : y + h, x : x + w]
        ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return False, None
        return True, enc.tobytes()

    def detect_and_identify(
        self, frame_bgr: Any, person_boxes: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> Tuple[bool, Optional[str], float]:
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return False, None, 999.0
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        search_gray = gray
        offset_x, offset_y = 0, 0
        if person_boxes:
            px, py, pw, ph = max(person_boxes, key=lambda b: b[2] * b[3])
            pad_x = int(pw * 0.1)
            pad_y = int(ph * 0.1)
            x1 = max(0, px - pad_x)
            y1 = max(0, py - pad_y)
            x2 = min(gray.shape[1], px + pw + pad_x)
            y2 = min(gray.shape[0], py + ph + pad_y)
            if x2 > x1 and y2 > y1:
                search_gray = gray[y1:y2, x1:x2]
                offset_x, offset_y = x1, y1

        faces = self.cascade.detectMultiScale(
            search_gray, scaleFactor=1.12, minNeighbors=4, minSize=(55, 55)
        )
        if len(faces) == 0 and search_gray is not gray:
            faces = self.cascade.detectMultiScale(
                gray, scaleFactor=1.12, minNeighbors=4, minSize=(55, 55)
            )
            offset_x, offset_y = 0, 0

        if len(faces) == 0:
            return False, None, 999.0

        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        roi = self._prep_roi(gray[offset_y + y : offset_y + y + h, offset_x + x : offset_x + x + w])

        if self.recognizer is None or not self.names:
            return True, None, 999.0

        pred_idx, dist = self.recognizer.predict(roi)
        pred_name = self.names[pred_idx] if 0 <= pred_idx < len(self.names) else "?"
        log(f"[LBPH] pred={pred_name} dist={dist:.1f}")
        if 0 <= pred_idx < len(self.names) and dist <= LBPH_MAX_DIST:
            return True, self.names[pred_idx], float(dist)
        return True, None, float(dist)


# ===================== THEO DÕI RỜI ĐI (2 PHÚT) =====================
def arm_departure_watch(level: int, kind: str, reason: str, snap_path: Optional[str]) -> None:
    now = time.monotonic()
    with ctrl_lock:
        face_session["watch_active"] = True
        face_session["watch_level"] = level
        face_session["watch_kind"] = kind
        face_session["watch_reason"] = reason
        face_session["watch_snap"] = snap_path
        face_session["watch_last_seen_t"] = now
        face_session["watch_left_sent"] = False


def update_departure_watch(now: float, person_present: bool) -> None:
    emit_alert: Optional[OutboundAlert] = None
    with ctrl_lock:
        if not face_session.get("watch_active", False):
            return
        if person_present:
            face_session["watch_last_seen_t"] = now
            return
        if face_session.get("watch_left_sent", False):
            return
        if (now - float(face_session.get("watch_last_seen_t", now))) >= DEPARTURE_TIMEOUT_S:
            face_session["watch_left_sent"] = True
            face_session["watch_active"] = False
            emit_alert = OutboundAlert(
                level=int(face_session.get("watch_level", 2)),
                kind="stranger_left",
                reason="Người lạ đã rời đi sau 2 phút",
                image_path=face_session.get("watch_snap"),
                buttons=[],
            )
    if emit_alert is not None:
        alert_queue.put(emit_alert)


# ===================== VISION PIPELINE =====================
class VisionPipeline:
    def __init__(self) -> None:
        self.yolo = YoloPersonDetector()
        self.lbph = FaceRecognizerLBPH(FACES_DB_DIR)
        self.cap: Optional[Tuple[str, Any]] = None
        self.prev_gray: Optional[Any] = None
        self._init_camera()

    def _init_camera(self) -> None:
        try:
            from picamera2 import Picamera2  # type: ignore

            picam = Picamera2()
            cfg = picam.create_preview_configuration(
                main={"size": (640, 480), "format": "RGB888"}
            )
            picam.configure(cfg)
            picam.start()
            self.cap = ("picam2", picam)
            return
        except Exception:
            pass

        cam = cv2.VideoCapture(0)
        if cam.isOpened():
            self.cap = ("cv2", cam)

    def _grab_frame(self) -> Optional[Any]:
        if self.cap is None:
            return None
        backend, handle = self.cap
        try:
            if backend == "picam2":
                rgb = handle.capture_array()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                return _rot180(bgr)
            ok, frame = handle.read()
            return _rot180(frame) if ok else None
        except Exception:
            return None

    def _detect_motion_person(self, frame_bgr: Any) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        if self.prev_gray is None:
            self.prev_gray = gray
            return False
        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return any(cv2.contourArea(c) > 3500 for c in contours)

    def step_vision_and_controller(self, ctrl: IntrusionController) -> Dict[str, Any]:
        now = time.monotonic()
        frame = self._grab_frame()
        if frame is None:
            update_departure_watch(now, False)
            return {
                "person_present": False,
                "has_person_box": False,
                "face_present": False,
                "frame": None,
                "door_handle_covered": False,
                "near_door": False,
            }

        with ctrl_lock:
            face_session["last_frame"] = frame.copy()

        person_boxes = self.yolo.detect_persons(frame)
        has_person_box = len(person_boxes) > 0
        face_present, person_name, _dist = self.lbph.detect_and_identify(frame, person_boxes)
        motion_present = self._detect_motion_person(frame)
        presence_ok = bool(has_person_box or face_present or motion_present)

        with ctrl_lock:
            if presence_ok:
                if face_session["start_t"] is None:
                    face_session["start_t"] = now
                    face_session["stranger_sent"] = False
                face_session["last_seen_t"] = now
            else:
                if (
                    face_session["start_t"] is not None
                    and (now - float(face_session["last_seen_t"])) > 8.0
                ):
                    face_session["start_t"] = None
                    face_session["stranger_sent"] = False
                    face_session["welcomed_name"] = None

            if face_present:
                if face_session["face_start_t"] is None:
                    face_session["face_start_t"] = now
                    face_session["unknown_face_sent"] = False
                face_session["face_last_seen_t"] = now
            else:
                if (
                    face_session["face_start_t"] is not None
                    and (now - float(face_session["face_last_seen_t"])) > 4.0
                ):
                    face_session["face_start_t"] = None
                    face_session["candidate_name"] = None
                    face_session["candidate_since_t"] = None
                    face_session["unknown_face_sent"] = False

            level3_locked = now < float(face_session.get("level3_until", 0.0))

            if face_present and person_name:
                if face_session["candidate_name"] != person_name:
                    face_session["candidate_name"] = person_name
                    face_session["candidate_since_t"] = now
                held_face = now - float(face_session["candidate_since_t"] or now)
                if (
                    held_face >= FACE_RECOG_HOLD_S
                    and face_session["welcomed_name"] != person_name
                ):
                    face_session["welcomed_name"] = person_name
                    face_session["stranger_sent"] = True
                    face_session["unknown_face_sent"] = True
                    TMP_CAP_DIR.mkdir(parents=True, exist_ok=True)
                    snap_welcome = str(TMP_CAP_DIR / "welcome.jpg")
                    cv2.imwrite(snap_welcome, frame)
                    alert_queue.put(
                        OutboundAlert(
                            level=1,
                            kind="welcome",
                            reason=f"Chào mừng ({person_name}) đã về",
                            image_path=snap_welcome,
                            buttons=[],
                        )
                    )
            else:
                face_session["candidate_name"] = None
                face_session["candidate_since_t"] = None

                held_unknown = (
                    face_present
                    and face_session["face_start_t"] is not None
                    and (now - float(face_session["face_start_t"])) >= FACE_RECOG_HOLD_S
                )
                if (
                    held_unknown
                    and not level3_locked
                    and face_session["welcomed_name"] is None
                    and not face_session["unknown_face_sent"]
                ):
                    face_session["unknown_face_sent"] = True
                    TMP_CAP_DIR.mkdir(parents=True, exist_ok=True)
                    snap_unk = str(TMP_CAP_DIR / "unknown_face.jpg")
                    cv2.imwrite(snap_unk, frame)
                    alert_queue.put(
                        OutboundAlert(
                            level=1,
                            kind="unknown_face",
                            reason="Có khuôn mặt lạ",
                            image_path=snap_unk,
                            buttons=[
                                ("Thêm dữ liệu", "add_dataset"),
                                ("Bỏ qua", "ignore"),
                            ],
                        )
                    )

            no_face_loiter_60s = (
                presence_ok
                and not face_present
                and face_session["welcomed_name"] is None
                and face_session["start_t"] is not None
                and (now - float(face_session["start_t"])) >= STRANGER_HOLD_S
            )

            if (
                not level3_locked
                and face_session["welcomed_name"] is None
                and not face_session["stranger_sent"]
                and no_face_loiter_60s
            ):
                face_session["stranger_sent"] = True
                TMP_CAP_DIR.mkdir(parents=True, exist_ok=True)
                snap_l2 = str(TMP_CAP_DIR / "level2_stranger.jpg")
                cv2.imwrite(snap_l2, frame)
                reason_l2 = "Có người lảng vảng quanh đây"
                arm_departure_watch(2, "level2_stranger", reason_l2, snap_l2)
                alert_queue.put(
                    OutboundAlert(
                        level=2,
                        kind="level2_stranger",
                        reason=reason_l2,
                        image_path=snap_l2,
                        buttons=[
                            ("Thêm dữ liệu", "add_dataset"),
                            ("Bỏ qua", "ignore"),
                            ("Bật còi", "siren_on"),
                            ("Tắt còi", "siren_off"),
                        ],
                    )
                )

        update_departure_watch(now, presence_ok)

        return {
            "person_present": presence_ok,
            "has_person_box": has_person_box,
            "face_present": face_present,
            "frame": frame,
            "door_handle_covered": False,
            "near_door": False,
        }


# ===================== CALLBACK & LUỒNG GỬI =====================
def on_controller_alert(alert: OutboundAlert) -> None:
    log(f"[ALERT] lv={alert.level} kind={alert.kind} reason={alert.reason}")
    if alert.level == 3 and alert.kind in ("level3_vib", "door_threat"):
        if not _arm_level3_once():
            return
    alert_queue.put(alert)


def sender_loop() -> None:
    last_sent_kind_t: Dict[str, float] = {}
    while not stop_event.is_set():
        try:
            alert = alert_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if alert is None:
            break

        now = time.monotonic()
        if alert.kind in ("level2_stranger", "unknown_face") and now < float(
            face_session.get("level3_until", 0.0)
        ):
            continue
        if alert.kind in ("level3_vib", "door_threat") and now < float(
            face_session.get("siren_mute_until", 0.0)
        ):
            continue

        min_gap = 15.0 if alert.kind in ("level3_vib", "door_threat") else 5.0
        if now - last_sent_kind_t.get(alert.kind, 0.0) < min_gap:
            continue
        last_sent_kind_t[alert.kind] = now

        if alert.kind == "welcome":
            title = alert.reason or "Chào mừng đã về"
        elif alert.kind == "unknown_face":
            title = "Có khuôn mặt lạ"
        elif alert.kind == "level2_stranger":
            title = "Có người lảng vảng quanh đây"
        elif alert.kind in ("level3_vib", "door_threat"):
            title = "🚨 Cảnh báo: Có người xâm nhập!"
        else:
            title = alert.reason or alert.kind

        img_path = alert.image_path
        if alert.kind in ("level3_vib", "door_threat"):
            cap = _capture_level3_now()
            if cap:
                img_path = cap

        btns = [(label, f"act:{key}") for label, key in (alert.buttons or [])]
        rows = [btns[i : i + 2] for i in range(0, len(btns), 2)]
        try:
            send_photo(
                CHAT_ID,
                title,
                img_path,
                build_inline_keyboard(rows) if rows else None,
            )
            log(f"[TG] sent {alert.kind}")
        except Exception as e:
            log(f"[TG err] {e}")


def telegram_loop(vision: VisionPipeline) -> None:
    if not TOKEN or not CHAT_ID:
        return
    offset = 0
    while not stop_event.is_set():
        try:
            body = urllib.parse.urlencode({"timeout": 15, "offset": offset}).encode(
                "utf-8"
            )
            data = _api_post("getUpdates", body, timeout_s=25.0)
            for upd in data.get("result", []):
                offset = int(upd["update_id"]) + 1

                cb = upd.get("callback_query")
                if cb:
                    cb_id = cb.get("id", "")
                    cb_data = cb.get("data", "")
                    chat_id = str(
                        cb.get("message", {}).get("chat", {}).get("id", CHAT_ID)
                    )
                    if cb_data == "act:siren_on":
                        _force_siren_on()
                        answer_callback(cb_id, "Đã bật còi")
                        send_message(chat_id, "Đã bật còi.")
                    elif cb_data == "act:siren_off":
                        _force_siren_off()
                        answer_callback(cb_id, "Đã tắt còi")
                        send_message(chat_id, "Đã tắt còi.")
                    elif cb_data == "act:ignore":
                        with ctrl_lock:
                            face_session["pending_add_chat_id"] = None
                            face_session["pending_add_name"] = None
                            face_session["pending_conflict_name"] = None
                        answer_callback(cb_id, "Đã bỏ qua")
                        send_message(chat_id, "Đã bỏ qua cảnh báo.")
                    elif cb_data == "act:add_dataset":
                        with ctrl_lock:
                            face_session["pending_add_chat_id"] = chat_id
                            face_session["pending_add_name"] = None
                            face_session["pending_add_count"] = 0
                            face_session["pending_conflict_name"] = None
                        answer_callback(cb_id, "Nhập tên người cần thêm")
                        send_message(chat_id, "Vui lòng nhập tên:")
                    elif cb_data == "act:add_more_data":
                        with ctrl_lock:
                            name = face_session.get("pending_conflict_name")
                            face_session["pending_add_name"] = name
                            face_session["pending_conflict_name"] = None
                        answer_callback(cb_id, "Tiếp tục thêm dữ liệu")
                        send_message(chat_id, f"Hãy gửi ảnh khuôn mặt cho {name}.")
                    elif cb_data == "act:rename_data":
                        with ctrl_lock:
                            face_session["pending_add_name"] = None
                            face_session["pending_conflict_name"] = None
                        answer_callback(cb_id, "Nhập tên mới")
                        send_message(chat_id, "Vui lòng nhập tên mới:")
                    continue

                msg = upd.get("message") or {}
                chat_id = str(msg.get("chat", {}).get("id", CHAT_ID))
                text = (msg.get("text") or "").strip()
                photos = msg.get("photo") or []

                with ctrl_lock:
                    pending_chat = face_session.get("pending_add_chat_id")
                    pending_name = face_session.get("pending_add_name")

                if pending_chat == chat_id and text and not pending_name:
                    safe_name = (
                        "".join(
                            c for c in text if c.isalnum() or c in (" ", "_", "-")
                        ).strip()
                        or "Người mới"
                    )
                    existing_cnt = vision.lbph.count_samples(safe_name)
                    if existing_cnt > 0:
                        with ctrl_lock:
                            face_session["pending_conflict_name"] = safe_name
                        kb = build_inline_keyboard(
                            [
                                [
                                    ("Thêm làm dữ liệu", "act:add_more_data"),
                                    ("Bỏ qua", "act:ignore"),
                                ],
                                [("Đổi tên", "act:rename_data")],
                            ]
                        )
                        send_message(
                            chat_id,
                            f"Đã có tên '{safe_name}' trong danh sách ({existing_cnt} ảnh). Bạn muốn làm gì?",
                            reply_markup=kb,
                        )
                        continue
                    with ctrl_lock:
                        face_session["pending_add_name"] = safe_name
                        face_session["pending_add_count"] = 0
                    send_message(chat_id, f"Hãy gửi ảnh khuôn mặt cho {safe_name}.")
                    continue

                if pending_chat == chat_id and pending_name and photos:
                    file_id = photos[-1].get("file_id")
                    if file_id:
                        info_url = (
                            f"https://api.telegram.org/bot{TOKEN}/getFile?file_id="
                            f"{urllib.parse.quote(file_id)}"
                        )
                        with urllib.request.urlopen(info_url, timeout=15) as r:
                            file_path = json.loads(r.read().decode("utf-8"))["result"][
                                "file_path"
                            ]
                        dl_url = f"https://api.telegram.org/file/bot{TOKEN}/{file_path}"
                        with urllib.request.urlopen(dl_url, timeout=20) as r:
                            raw_bytes = r.read()

                        valid, cropped_jpg = vision.lbph.validate_upload_bytes(raw_bytes)
                        if not valid or cropped_jpg is None:
                            send_message(
                                chat_id,
                                "Ảnh không đủ làm dữ liệu, vui lòng gửi ảnh khác",
                            )
                            continue

                        person_dir = FACES_DB_DIR / pending_name
                        person_dir.mkdir(parents=True, exist_ok=True)
                        with ctrl_lock:
                            cnt = int(face_session.get("pending_add_count", 0)) + 1
                            face_session["pending_add_count"] = cnt
                        out_img = person_dir / f"sample_{int(time.time())}_{cnt}.jpg"
                        out_img.write_bytes(cropped_jpg)
                        vision.lbph.reload()

                        done_msg = f"Đã thêm ảnh vào ({pending_name})"
                        log(done_msg)
                        send_message(chat_id, done_msg)
        except Exception as e:
            if not stop_event.is_set():
                log(f"[POLL err] {e}")
                time.sleep(2.0)


def main() -> None:
    global _CTRL_REF

    vision = VisionPipeline()

    def get_vision_cb() -> Tuple[bool, bool, bool, Optional[Any], bool, bool]:
        ctrl = _CTRL_REF or ctrl_holder.get("ctrl")
        if ctrl is None:
            return (False, False, False, None, False, False)
        info = vision.step_vision_and_controller(ctrl)
        return (
            bool(info.get("person_present", False)),
            bool(info.get("has_person_box", False)),
            bool(info.get("face_present", False)),
            info.get("frame"),
            bool(info.get("door_handle_covered", False)),
            bool(info.get("near_door", False)),
        )

    ctrl = IntrusionController(
        send_alert_cb=on_controller_alert,
        get_vision_cb=get_vision_cb,
        face_check_cb=None,
    )
    ctrl_holder["ctrl"] = ctrl
    _CTRL_REF = ctrl

    threading.Thread(target=sender_loop, daemon=True).start()
    threading.Thread(target=telegram_loop, args=(vision,), daemon=True).start()

    log("ALL-IN-ONE detector running...")
    try:
        while True:
            t0 = time.monotonic()
            try:
                with ctrl_lock:
                    ctrl.tick()
                    if getattr(ctrl, "_last_level3_t", 0.0) > 0:
                        log(
                            f"[DBG_L3_T] {time.monotonic() - ctrl._last_level3_t:.1f}s"
                        )
            except Exception as e:
                log(f"[TICK err] {e}")
            time.sleep(max(0.0, TICK_INTERVAL_S - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        log("\nĐã dừng.")
    finally:
        stop_event.set()
        alert_queue.put(None)
        _reset_level3_latch()


if __name__ == "__main__":
    main()
