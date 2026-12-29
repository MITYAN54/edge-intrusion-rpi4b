import asyncio
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

warnings.filterwarnings("ignore", category=UserWarning, module="telegram")

# ==================== CẤU HÌNH ====================
BOT_TOKEN = os.getenv(
    "TELEGRAM_BOT_TOKEN",
    "8929567931:AAGyNFjMSPxpAE0ZhfZam4pGDaJD5CRBwkA",
)
ALLOWED_CHAT_ID = int(os.getenv("TELEGRAM_CHAT_ID", "8818213898"))

BASE_DIR = Path("/home/piwa")
DB_DIR = BASE_DIR / "faces_db"
FACES_DIR = DB_DIR / "photos"
DB_FILE = DB_DIR / "embeddings.json"
ALERTS_LOG = BASE_DIR / "alerts_log.jsonl"
TMP_DIR = BASE_DIR / "tmp_events"

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
LOOP_DELAY = float(os.getenv("LOOP_DELAY", "0.20"))

# Thời gian luồng chính (có thể ghi đè qua env khi test)
STRANGER_ALERT_WINDOW_SEC = float(os.getenv("STRANGER_ALERT_WINDOW_SEC", "60.0"))  # 1 phút
DEPART_TIMEOUT_SEC = float(os.getenv("DEPART_TIMEOUT_SEC", "120.0"))              # 5 phút
ABSENCE_GRACE_SEC = float(os.getenv("ABSENCE_GRACE_SEC", "4.0"))

# Ràng buộc mặt rõ cho Mức 1
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "65"))
WELCOME_CONSECUTIVE_FRAMES = int(os.getenv("WELCOME_CONSECUTIVE_FRAMES", "3"))
MIN_FACE_SHARPNESS = float(os.getenv("MIN_FACE_SHARPNESS", "22.0"))
MIN_FACE_LUMA = float(os.getenv("MIN_FACE_LUMA", "35.0"))
MAX_FACE_LUMA = float(os.getenv("MAX_FACE_LUMA", "235.0"))

# Ngưỡng phát hiện bóng dáng
PRESENCE_DIFF_THRESHOLD = float(os.getenv("PRESENCE_DIFF_THRESHOLD", "14.0"))
PRESENCE_MIN_AREA_RATIO = float(os.getenv("PRESENCE_MIN_AREA_RATIO", "0.03"))

# Ngưỡng chất lượng đăng ký mẫu
MIN_SHARPNESS_WARN = 28.0
MIN_SHARPNESS_REJECT = 12.0
MIN_BRIGHTNESS_REJECT = 35.0
MAX_BRIGHTNESS_REJECT = 240.0

# Ngưỡng nhận diện
MATCH_THRESHOLD_HIGH = float(os.getenv("MATCH_THRESHOLD_HIGH", "0.88"))
MATCH_THRESHOLD_SUS = float(os.getenv("MATCH_THRESHOLD_SUS", "0.62"))

# Chống spam (giây)
COOLDOWN_WELCOME = float(os.getenv("COOLDOWN_WELCOME", "60.0"))
COOLDOWN_SUSPICIOUS = 60.0
COOLDOWN_ALARM = 60.0
COOLDOWN_VIB_ALARM = 15.0

INVALID_PHOTO_MSG = "⚠️ Ảnh không đủ dữ liệu dùng, vui lòng gửi ảnh khác."

# ==================== KHỞI TẠO CASCADE ====================
CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(str(CASCADE_PATH))
if FACE_CASCADE.empty():
    raise RuntimeError(f"❌ Không tải được Haar cascade tại: {CASCADE_PATH}")


# ==================== THIẾT BỊ PHỤ TRỢ ====================
class DummyBuzzer:
    def on(self) -> None:
        print("🔊 [BUZZER] BẬT", flush=True)

    def off(self) -> None:
        print("🔇 [BUZZER] TẮT", flush=True)

    def beep(self, times: int = 2) -> None:
        print(f"🔔 [BUZZER] BEEP x{times}", flush=True)


class CameraTamperDetector:
    def __init__(self, history_size: int = 8) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.motion_hist: deque = deque(maxlen=history_size)

    def update(self, frame: np.ndarray) -> Tuple[bool, str, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (160, 120))
        mean_luma = float(np.mean(gray_small))
        lap_var = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())

        motion = 0.0
        if self.prev_gray is not None:
            motion = float(np.mean(cv2.absdiff(self.prev_gray, gray_small)))
        self.prev_gray = gray_small
        self.motion_hist.append(motion)

        if mean_luma < 18.0 and lap_var < 15.0:
            return True, "Ống kính bị che tối", motion
        if mean_luma > 238.0 and lap_var < 10.0:
            return True, "Ống kính bị lóa/che sáng", motion
        return False, "", motion


class RpiCamReader:
    """Đọc MJPEG từ rpicam-vid qua pipe; tự khởi động lại nếu pipe đứt."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self.proc: Optional[subprocess.Popen] = None
        self.buf = bytearray()
        self.cap: Optional[cv2.VideoCapture] = None
        self.mode = "none"

    def open(self) -> bool:
        self.release()
        if shutil.which("rpicam-vid"):
            cmd = [
                "rpicam-vid",
                "-n",
                "-t",
                "0",
                "--inline",
                "--width",
                str(self.width),
                "--height",
                str(self.height),
                "--codec",
                "mjpeg",
                "-o",
                "-",
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self.buf.clear()
            self.mode = "rpicam"
            return True

        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.mode = "v4l2"
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.mode == "rpicam" and self.proc and self.proc.stdout:
            for _ in range(120):
                chunk = self.proc.stdout.read(4096)
                if not chunk:
                    self.open()
                    return False, None
                self.buf.extend(chunk)
                s = self.buf.find(b"\xff\xd8")
                e = self.buf.find(b"\xff\xd9", s + 2 if s != -1 else 0)
                if s != -1 and e != -1:
                    jpg = bytes(self.buf[s : e + 2])
                    del self.buf[: e + 2]
                    frame = cv2.imdecode(
                        np.frombuffer(jpg, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if frame is not None:
                        return True, frame
            return False, None

        if self.mode == "v4l2" and self.cap is not None:
            return self.cap.read()
        return False, None

    def release(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None


BUZZER = DummyBuzzer()
TAMPER = CameraTamperDetector()


# ==================== LƯU TRỮ & LOG ====================
def ensure_dirs() -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)


def load_db() -> Dict[str, List[List[float]]]:
    ensure_dirs()
    if not DB_FILE.exists():
        return {}
    try:
        data = json.loads(DB_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): list(v) for k, v in data.items() if isinstance(v, list)}
    except Exception as exc:
        print(f"⚠️ [CẢNH BÁO] Lỗi đọc {DB_FILE}: {exc}", flush=True)
    return {}


def save_db(db: Dict[str, List[List[float]]]) -> None:
    ensure_dirs()
    tmp = DB_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(DB_FILE)


if "/home/piwa/datn" not in sys.path:
    sys.path.append("/home/piwa/datn")

try:
    from level3_fusion import Level3Fusion as _Level3Fusion

    _L3_FUSION = _Level3Fusion(door_dwell_req_sec=30.0, seq_prob_thresh=0.65)
except Exception as _e:
    print(f"⚠️ [CẢNH BÁO] Lỗi khởi tạo Level3Fusion: {_e}", flush=True)
    _L3_FUSION = None

try:
    _VIB_BUNDLE = joblib.load("/home/piwa/vib_detector.joblib")
    _VIB_THRESH = (
        float(_VIB_BUNDLE.get("threshold", 0.45))
        if isinstance(_VIB_BUNDLE, dict)
        else 0.45
    )
except Exception:
    _VIB_BUNDLE = None
    _VIB_THRESH = 0.45


def _read_vib_csv_tail(path: str = "/home/piwa/vib_runtime_log.csv"):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            rows = [r for r in csv.reader(f) if r and len(r) >= 5]
        if not rows:
            return None
        r = rows[-1]
        ts = r[0].strip()
        proba = float(r[4])
        trig = (len(r) >= 6 and r[5].strip() in ("1", "True", "true")) or (proba >= 0.55)
        return {"ts": ts, "proba": proba, "triggered": trig, "active": trig, "fresh": True}
    except Exception:
        return None


def read_latest_vib_state(
    csv_path: str = "/home/piwa/vib_runtime_log.csv", max_age_sec: float = 180.0
):
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            rows = [r for r in csv.reader(f) if r and len(r) >= 7]
        if not rows:
            return {"active": False, "proba": 0.0, "triggered": False, "fresh": False}
        tail_rows = rows[-25:]
        last = rows[-1]
        for r in reversed(tail_rows):
            try:
                if int(float(r[5])) > 0 or int(float(r[6])) > 0:
                    last = r
                    break
            except Exception:
                pass
        fresh = False
        try:
            ts_dt = datetime.strptime(last[0].strip(), "%Y-%m-%d %H:%M:%S")
            fresh = (datetime.now() - ts_dt).total_seconds() <= max_age_sec
        except Exception:
            fresh = False
        proba = float(last[4])
        triggered = int(float(last[5])) > 0
        alert_fired = int(float(last[6])) > 0
        active = fresh and (triggered or alert_fired or proba >= _VIB_THRESH)
        return {
            "active": active,
            "proba": proba,
            "triggered": triggered,
            "alert_fired": alert_fired,
            "fresh": fresh,
            "ts": last[0].strip(),
        }
    except Exception:
        return {"active": False, "proba": 0.0, "triggered": False, "fresh": False}


def _capture_fresh_1s_photo(tag: str, fallback_frame=None, candidates=None):
    """Chụp/lấy ảnh tươi (~<=1s) ngay trước khi gửi Telegram."""
    out_path = f"/dev/shm/sync_{tag}.jpg"
    now = time.time()
    if fallback_frame is not None:
        try:
            cv2.imwrite(out_path, fallback_frame)
            return out_path
        except Exception:
            pass
    for c in candidates or ["/dev/shm/m3_alert_snap.jpg", "/dev/shm/latest.jpg"]:
        try:
            pth = Path(c)
            if pth.exists() and (now - pth.stat().st_mtime) <= 1.5:
                return str(pth)
        except Exception:
            pass
    return candidates[0] if candidates else out_path


def append_alert_log(level: str, label: str, score: float, extra: str = "") -> None:
    ensure_dirs()
    record = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "level": level,
        "label": label,
        "score": round(float(score), 4),
        "extra": extra,
    }
    with ALERTS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ==================== XỬ LÝ ẢNH & EMBEDDING ====================
def is_valid_face_bbox(bbox: Optional[Tuple[int, int, int, int]]) -> bool:
    if bbox is None:
        return False
    _, _, w, h = bbox
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False
    ratio = w / float(max(1, h))
    return 0.65 <= ratio <= 1.45


def detect_best_face(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    for scale, neighbors, min_size in [
        (1.15, 4, (MIN_FACE_SIZE, MIN_FACE_SIZE)),
        (1.08, 3, (50, 50)),
    ]:
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=scale,
            minNeighbors=neighbors,
            minSize=min_size,
        )
        valid = [tuple(map(int, b)) for b in faces if is_valid_face_bbox(tuple(map(int, b)))]
        if valid:
            return max(valid, key=lambda b: b[2] * b[3])
    return None


def compute_sharpness(gray_roi: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def is_clear_face_roi(frame: np.ndarray, bbox: Optional[Tuple[int, int, int, int]]) -> bool:
    if not is_valid_face_bbox(bbox) or bbox is None:
        return False
    x, y, w, h = bbox
    h_img, w_img = frame.shape[:2]
    roi = frame[max(0, y) : min(h_img, y + h), max(0, x) : min(w_img, x + w)]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    sharpness = compute_sharpness(gray)
    return (MIN_FACE_LUMA <= mean_luma <= MAX_FACE_LUMA) and (sharpness >= MIN_FACE_SHARPNESS)


def detect_presence(
    frame: np.ndarray,
    bg_gray: Optional[np.ndarray],
    bbox: Optional[Tuple[int, int, int, int]],
) -> Tuple[bool, np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.GaussianBlur(cv2.resize(gray, (160, 120)), (5, 5), 0)

    if is_valid_face_bbox(bbox):
        return True, gray_small if bg_gray is None else bg_gray

    if bg_gray is None:
        return False, gray_small

    diff = cv2.absdiff(bg_gray, gray_small)
    _, mask = cv2.threshold(diff, PRESENCE_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_area = float(gray_small.shape[0] * gray_small.shape[1])
    has_silhouette = any((cv2.contourArea(c) / total_area) >= PRESENCE_MIN_AREA_RATIO for c in contours)

    alpha = 0.02 if has_silhouette else 0.12
    updated_bg = cv2.addWeighted(
        bg_gray.astype(np.float32),
        1.0 - alpha,
        gray_small.astype(np.float32),
        alpha,
        0,
    )
    return has_silhouette, updated_bg.astype(np.uint8)


def check_photo_for_enroll(
    frame: Optional[np.ndarray],
    allow_crop_fallback: bool = False,
) -> Tuple[bool, List[str], Optional[Tuple[int, int, int, int]], List[str]]:
    if frame is None or frame.size == 0:
        return False, [INVALID_PHOTO_MSG], None, []

    h_img, w_img = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    warnings_list: List[str] = []

    if mean_luma < MIN_BRIGHTNESS_REJECT or mean_luma > MAX_BRIGHTNESS_REJECT:
        return False, [INVALID_PHOTO_MSG], None, warnings_list

    bbox = detect_best_face(frame)
    if bbox is None:
        if allow_crop_fallback and min(h_img, w_img) >= 48:
            bbox = (0, 0, w_img, h_img)
            warnings_list.append("dùng toàn ảnh")
        else:
            return False, [INVALID_PHOTO_MSG], None, warnings_list

    x, y, w, h = bbox
    roi = gray[max(0, y) : min(h_img, y + h), max(0, x) : min(w_img, x + w)]
    sharpness = compute_sharpness(roi if roi.size > 0 else gray)

    if sharpness < MIN_SHARPNESS_REJECT:
        return False, [INVALID_PHOTO_MSG], bbox, warnings_list
    if sharpness < MIN_SHARPNESS_WARN:
        warnings_list.append(f"ảnh hơi mờ ({sharpness:.1f})")
    return True, [], bbox, warnings_list


def extract_embedding(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> List[float]:
    h_img, w_img = frame.shape[:2]
    x, y, w, h = bbox
    pad_x = int(w * 0.12)
    pad_y = int(h * 0.12)
    crop = frame[
        max(0, y - pad_y) : min(h_img, y + h + pad_y),
        max(0, x - pad_x) : min(w_img, x + w + pad_x),
    ]
    if crop.size == 0:
        crop = frame

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    face_vec = cv2.resize(clahe.apply(gray), (64, 64)).astype(np.float32).flatten()
    hsv_vec = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (16, 16)).astype(np.float32).flatten() * 0.25

    vec = np.concatenate([face_vec, hsv_vec])
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec.tolist()


def match_face(emb: List[float], db: Dict[str, List[List[float]]]) -> Tuple[Optional[str], float]:
    if not db:
        return None, 0.0

    q = np.array(emb, dtype=np.float32)
    qn = float(np.linalg.norm(q))
    if qn > 1e-8:
        q = q / qn

    best_name: Optional[str] = None
    best_score = -1.0

    for name, samples in db.items():
        mats = []
        for s in samples:
            v = np.array(s, dtype=np.float32)
            if v.shape != q.shape:
                continue
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                mats.append(v / n)
        if not mats:
            continue
        mat = np.stack(mats, axis=0)
        sims = mat @ q
        mean_vec = np.mean(mat, axis=0)
        mn = float(np.linalg.norm(mean_vec))
        mean_sim = float((mean_vec / mn) @ q) if mn > 1e-8 else 0.0
        score = 0.65 * float(np.max(sims)) + 0.35 * mean_sim
        if score > best_score:
            best_score = score
            best_name = name

    return best_name, max(0.0, best_score)


# ==================== TELEGRAM BOT ====================
def is_authorized(update: Update) -> bool:
    if ALLOWED_CHAT_ID == 0:
        return True
    chat = update.effective_chat
    return chat is not None and chat.id == ALLOWED_CHAT_ID


def _m3_suppress_m2_check(window_sec: float = 25.0) -> bool:
    try:
        for fp in ("/tmp/m3_last_trigger.ts", "/tmp/m3_active_until.ts"):
            if os.path.exists(fp) and (time.time() - os.path.getmtime(fp)) < window_sec:
                return True
    except Exception:
        pass
    return False


def _m3_touch_activity() -> None:
    try:
        with open("/tmp/m3_active_until.ts", "w", encoding="utf-8") as f:
            f.write(str(time.time()))
    except Exception:
        pass


def build_action_keyboard(event_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("➕ Thêm dữ liệu", callback_data=f"enroll:{event_id}"),
                InlineKeyboardButton("⏭️ Bỏ qua", callback_data=f"ignore:{event_id}"),
            ],
            [
                InlineKeyboardButton("🔊 Bật còi", callback_data=f"siren_on:{event_id}"),
                InlineKeyboardButton("🔇 Tắt còi", callback_data=f"siren_off:{event_id}"),
            ],
        ]
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    await update.message.reply_text(
        "🛡️ Hệ thống giám sát đang chạy.\n"
        "• /ds : Danh sách khuôn mặt đã lưu\n"
        "• xoa <tên> : Xóa người khỏi hệ thống\n"
        "• Gửi ảnh kèm tên (VD: AN) để thêm mẫu."
    )


async def cmd_list(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    db = load_db()
    if not db:
        await update.message.reply_text("📂 Danh sách trống.")
        return
    lines = [f"• {k} ({len(v)} mẫu)" for k, v in sorted(db.items())]
    await update.message.reply_text("\n".join(lines))


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    text = (update.message.text or "").strip()
    if not text:
        return

    pending_path = context.user_data.get("pending_enroll_photo")
    if pending_path:
        img_path = Path(pending_path)
        frame = cv2.imread(str(img_path)) if img_path.exists() else None
        ok, _reasons, bbox, _ = check_photo_for_enroll(frame, allow_crop_fallback=False)
        if not ok or bbox is None or frame is None:
            await update.message.reply_text(INVALID_PHOTO_MSG)
            return

        db = load_db()
        db.setdefault(text, []).append(extract_embedding(frame, bbox))
        save_db(db)
        dst = FACES_DIR / text
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst / f"enroll_{datetime.now():%H%M%S}.jpg")
        context.user_data.pop("pending_enroll_photo", None)
        await update.message.reply_text(f"✅ Đã thêm '{text}' ({len(db[text])} mẫu).")
        return

    if text.lower().startswith("xoa "):
        target = text[4:].strip()
        db = load_db()
        key = next((k for k in db if k.lower() == target.lower()), None)
        if not key:
            await update.message.reply_text(f"⚠️ Không thấy '{target}'.")
            return
        del db[key]
        save_db(db)
        shutil.rmtree(FACES_DIR / key, ignore_errors=True)
        await update.message.reply_text(f"🗑️ Đã xóa '{key}'.")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    caption = (update.message.caption or "").strip()
    if not caption:
        await update.message.reply_text("📷 Vui lòng gửi ảnh kèm tên (VD: AN).")
        return

    photo = update.message.photo[-1]
    tg_file = await photo.get_file()
    tmp_path = TMP_DIR / f"upload_{datetime.now():%H%M%S_%f}.jpg"
    await tg_file.download_to_drive(custom_path=str(tmp_path))

    frame = cv2.imread(str(tmp_path))
    ok, _reasons, bbox, _ = check_photo_for_enroll(frame, allow_crop_fallback=False)
    if not ok or bbox is None or frame is None:
        await update.message.reply_text(INVALID_PHOTO_MSG)
        return

    db = load_db()
    db.setdefault(caption, []).append(extract_embedding(frame, bbox))
    save_db(db)
    dst = FACES_DIR / caption
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_path, dst / f"upload_{datetime.now():%H%M%S}.jpg")
    await update.message.reply_text(f"✅ Đã lưu '{caption}' ({len(db[caption])} mẫu).")


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global SIREN_CTRL
    if not is_authorized(update):
        return
    query = update.callback_query
    await query.answer()
    data = query.data or ""

    if data == "ds_back":
        people = _ds_all_people()
        rows = [
            [InlineKeyboardButton(f"👤 {n} ({_ds_count_samples(n)})", callback_data=f"ds_p:{n}")]
            for n in people
        ]
        await query.message.reply_text(
            "📂 Danh sách dữ liệu đã lưu:",
            reply_markup=InlineKeyboardMarkup(rows or [[]]),
        )
        return
    if data.startswith("ds_p:"):
        name = data.split(":", 1)[1]
        await _ds_send_photos(query, name)
        return
    if data.startswith("ds_d:"):
        _, name, idx_s = data.split(":", 2)
        idx = int(idx_s)
        photos = _ds_list_photos(name)
        if not (0 <= idx < len(photos)):
            await query.answer("⚠️ Ảnh không tồn tại hoặc đã xóa.", show_alert=True)
            return
        target = photos[idx]
        target.unlink(missing_ok=True)
        try:
            db_now = load_db()
            if isinstance(db_now, dict) and name in db_now and isinstance(db_now[name], list):
                if idx < len(db_now[name]):
                    db_now[name].pop(idx)
                if not db_now[name]:
                    db_now.pop(name, None)
                save_db(db_now)
        except Exception as e:
            print(f"⚠️ [CẢNH BÁO] Đồng bộ DB sau khi xóa lỗi: {e}", flush=True)
        rem = _ds_count_samples(name)
        await query.edit_message_caption(caption=f"🗑️ [Đã xóa] {name} - {target.name} (còn {rem})")
        return

    if data.startswith("ignore:"):
        event_id = data.split(":", 1)[1]
        context.bot_data.setdefault("ignored_events", set()).add(event_id)
        tracker = context.bot_data.get("stranger_tracker")
        if isinstance(tracker, dict) and tracker.get("event_id") == event_id:
            tracker["track_departure"] = False
            tracker["active"] = False
            tracker["accum_sec"] = 0.0
            tracker["alert_sent"] = False
        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text("⏭️ Đã bỏ qua cảnh báo (không báo rời đi).")
        return

    if data.startswith("siren_on:"):
        if ROUTER is not None:
            if SIREN_CTRL is None:
                SIREN_CTRL = SirenAutoController(ROUTER, off_delay_sec=300.0, manual_mute_sec=15.0)
            if getattr(ROUTER, "siren", None) is not None:
                ROUTER.siren.muted = False
            SIREN_CTRL.trigger_strong_vibration(time.time(), reason="TELEGRAM_ON", force=True)
        await query.answer("🔊 Đã bật còi cảnh báo.")
        return

    if data.startswith("siren_off:") or data == "SIREN_OFF":
        if ROUTER is not None:
            if SIREN_CTRL is not None:
                SIREN_CTRL.mute_by_user()
                _m3_reset_to_initial(globals().get("APP") or locals().get("context") and getattr(locals().get("context"), "application", None) or locals().get("app"), "siren_off_btn")
            else:
                ROUTER.siren.mute_by_user()
                _m3_reset_to_initial(globals().get("APP") or locals().get("context") and getattr(locals().get("context"), "application", None) or locals().get("app"), "siren_off_btn")
        await query.answer("🔇 Đã tắt còi.")
        return

    if data.startswith("enroll:"):
        event_id = data.split(":", 1)[1]
        img_path = context.bot_data.get("events", {}).get(event_id)
        if not img_path or not Path(img_path).exists():
            await query.message.reply_text("⌛ Ảnh đã hết hạn.")
            return
        frame = cv2.imread(str(img_path))
        ok, _reasons, bbox, _ = check_photo_for_enroll(frame, allow_crop_fallback=False)
        if not ok or bbox is None:
            await query.message.reply_text(INVALID_PHOTO_MSG)
            return
        context.user_data["pending_enroll_photo"] = img_path
        if ROUTER is not None:
            ROUTER.start_enroll(Path(img_path))
        await query.message.reply_text("✏️ Nhập tên người cần lưu:")



def _m3_snap_at_siren(frame, out_path: Path) -> str:
    import subprocess
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rpicam-still"):
        try:
            res = subprocess.run(
                [
                    "rpicam-still", "-n", "--immediate",
                    "--width", "640", "--height", "480",
                    "-o", str(out_path),
                ],
                capture_output=True,
                timeout=2.5,
            )
            if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 5000:
                return "rpicam-still"
        except Exception:
            pass
    if frame is not None and getattr(frame, "size", 0) > 0:
        cv2.imwrite(str(out_path), frame.copy())
        return "pipe_frame"
    lf = globals().get("_last_frame")
    if lf is not None and getattr(lf, "size", 0) > 0:
        cv2.imwrite(str(out_path), lf.copy())
        return "last_frame"
    return "none"


def _drain_rpicam_pipe_latest(cam_obj, max_drain: int = 6, budget_sec: float = 0.08):
    if cam_obj is None or not hasattr(cam_obj, "read"):
        return None
    t0 = time.time()
    latest = None
    for _ in range(max_drain):
        if (time.time() - t0) >= budget_sec:
            break
        try:
            ok, frm = cam_obj.read()
            if ok and frm is not None and getattr(frm, "size", 0) > 0:
                latest = frm.copy()
            else:
                break
        except Exception:
            break
    return latest


def _m3_reset_to_initial(app_obj, reason: str = "siren_off") -> None:
    """Mức 3 tắt còi: tắt hết theo dõi rời đi và trả về trạng thái ban đầu."""
    if app_obj is not None and hasattr(app_obj, "bot_data"):
        app_obj.bot_data["depart_watch"] = {
            "active": False,
            "sent": True,
            "depart_notified": True,
            "level": 0,
            "photo": None,
            "left_photo": None,
            "left_since": None,
        }
    for gname in ("stranger_active", "vib_m3_active", "m3_alarm_active"):
        if gname in globals() and isinstance(globals()[gname], bool):
            globals()[gname] = False
    print(f"🔄 [M3_RESET_ALL] reason={reason}", flush=True)

async def _trigger_level3_vibration(app: Application, frame: Optional[np.ndarray], events: Dict[str, str], last_sent: Dict[str, float], reason: str = "Cảnh báo có người xâm nhập!") -> None:
    t_siren = time.time()
    if t_siren - last_sent.get("VIB_M3", 0.0) < 25.0:
        return
    last_sent["VIB_M3"] = t_siren
    last_sent["ALARM"] = t_siren
    last_sent["SUSPICIOUS"] = t_siren

    ev_id = f"vib_{int(t_siren * 1000)}"
    snap_path = Path("/home/piwa/tmp") / f"m3_at_siren_{ev_id}.jpg"
    snap_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Bật còi NGAY lập tức
    try:
        BUZZER.on()
        if ROUTER is not None and getattr(ROUTER, "siren", None) is not None:
            ROUTER.siren.muted = False
            ROUTER.siren.trigger_level3()
    except Exception as e:
        print(f"⚠️ [VIB_SIREN_ERR] {e}", flush=True)

    # 2. Chụp NGAY cùng lúc còi vừa lên (ưu tiên frame/pipe hiện tại, không gọi rpicam-still làm trễ)
    cand = None
    if frame is not None and getattr(frame, "size", 0) > 0:
        cand = frame.copy()
        src_mode = "frame_now"
    else:
        lf = globals().get("_last_frame")
        if lf is not None and getattr(lf, "size", 0) > 0:
            cand = lf.copy()
            src_mode = "last_frame"
        else:
            shm = Path("/dev/shm/m3_live.jpg")
            img = cv2.imread(str(shm)) if shm.exists() else None
            if img is not None and getattr(img, "size", 0) > 0:
                cand = img
                src_mode = "shm_live"
            else:
                src_mode = "none"

    if cand is not None:
        cv2.imwrite(str(snap_path), cand)
    try:
        _cam = globals().get("CAM") or globals().get("camera")
        _drained = _drain_rpicam_pipe_latest(_cam)
        if _drained is not None:
            cand = _drained
            cv2.imwrite(str(snap_path), cand)
            src_mode = f"{src_mode}+drained"
        if snap_path.exists():
            Path("/dev/shm/m3_siren_latest.jpg").write_bytes(snap_path.read_bytes())
    except Exception:
        pass
    print(f"📸 [M3_SIREN0] t={t_siren:.3f} src={src_mode} ok={snap_path.exists()}", flush=True)

    app.bot_data["depart_watch"] = {
        "active": True,
        "level": 3,
        "photo": str(snap_path) if snap_path.exists() else None,
        "left_since": None,
        "sent": False,
        "event_id": ev_id,
    }

    # 3. Sau khi chụp cùng lúc còi lên, đợi 1.0s rồi mới gửi thông báo Telegram
    await asyncio.sleep(1.0)
    kb = InlineKeyboardMarkup([[InlineKeyboardButton("🔇 Tắt còi", callback_data=f"siren_off:{ev_id}")]])
    caption = "🚨 Cảnh báo có người xâm nhập!"
    if snap_path.exists() and snap_path.stat().st_size > 0:
        events[ev_id] = str(snap_path)
        append_alert_log("ALARM", "VIB_M3", 1.0, reason)
        with snap_path.open("rb") as fh:
            await app.bot.send_photo(chat_id=ALLOWED_CHAT_ID, photo=fh, caption=caption, reply_markup=kb)
    elif ALLOWED_CHAT_ID != 0:
        append_alert_log("ALARM", "VIB_M3", 1.0, reason)
        await app.bot.send_message(chat_id=ALLOWED_CHAT_ID, text=caption, reply_markup=kb)






# ==================== VÒNG LẶP CAMERA ====================
def _get_fresh_sync_photo(photo_path, max_age_sec=1.0):
    now = time.time()
    shm = Path("/dev/shm")
    shm.mkdir(parents=True, exist_ok=True)

    if photo_path:
        ep = Path(str(photo_path))
        try:
            if ep.exists() and ep.stat().st_size > 0 and (now - ep.stat().st_mtime) <= max(2.5, max_age_sec * 2.5):
                out = shm / f"sync_{int(now * 1000)}.jpg"
                shutil.copyfile(ep, out)
                return str(out)
        except Exception:
            pass

    candidates = []
    for cand in (photo_path, "/dev/shm/m3_live.jpg", "/dev/shm/m3_alert_snap.jpg"):
        if not cand:
            continue
        cp = Path(str(cand))
        try:
            if cp.exists() and cp.stat().st_size > 0:
                candidates.append((cp.stat().st_mtime, cp))
        except Exception:
            pass

    candidates.sort(key=lambda x: x[0], reverse=True)
    if candidates and (now - candidates[0][0]) <= max_age_sec:
        out = shm / f"sync_{int(now * 1000)}.jpg"
        try:
            shutil.copyfile(candidates[0][1], out)
            return str(out)
        except Exception:
            return str(candidates[0][1])

    snap_out = shm / f"sync_cap_{int(time.time() * 1000)}.jpg"
    for cmd in (
        ["rpicam-still", "-n", "-t", "250", "--width", "640", "--height", "480", "-o", str(snap_out)],
        ["libcamera-still", "-n", "-t", "250", "--width", "640", "--height", "480", "-o", str(snap_out)],
    ):
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.95)
            if res.returncode == 0 and snap_out.exists() and snap_out.stat().st_size > 0:
                return str(snap_out)
        except Exception:
            pass

    return str(candidates[0][1]) if candidates else str(photo_path or "")


async def send_photo_file(
    app: Application, path: Path, caption: str, event_id: Optional[str] = None
) -> None:
    if ALLOWED_CHAT_ID == 0:
        return
    _cap_low = (caption or "").lower()
    _ev_low = (event_id or "").lower()
    _is_m3 = (
        "xâm nhập" in _cap_low
        or "mức 3" in _cap_low
        or "rung" in _cap_low
        or _ev_low.startswith(("vib_", "m3_", "alarm"))
    )
    if _is_m3:
        _cb_id = event_id or "m3"
        caption = "🚨 Cảnh báo có người xâm nhập!"
        markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton("🔇 Tắt còi", callback_data=f"siren_off:{_cb_id}")]]
        )
    else:
        markup = build_action_keyboard(event_id) if event_id else None
    with path.open("rb") as fh:
        await app.bot.send_photo(
            chat_id=ALLOWED_CHAT_ID,
            photo=fh,
            caption=caption,
            reply_markup=markup,
        )



# === DS_SYNC_GALLERY ===
DS_ROOT_CANDIDATES = [
    FACES_DIR,
    Path("/home/piwa/faces"),
    Path("/home/piwa/enroll_faces"),
    Path("/home/piwa/data/faces"),
    Path("/home/piwa/snapshots/faces"),
]


def _ds_person_dir(name: str) -> Optional[Path]:
    for root in DS_ROOT_CANDIDATES:
        d = root / name
        if d.exists() and d.is_dir():
            return d
    return None


def _ds_list_photos(name: str) -> List[Path]:
    d = _ds_person_dir(name)
    if not d:
        return []
    files: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files.extend(d.glob(ext))
    return sorted(set(files))


def _ds_all_people() -> List[str]:
    names = set()
    try:
        db_now = load_db()
        if isinstance(db_now, dict):
            names.update(db_now.keys())
    except Exception:
        pass
    for root in DS_ROOT_CANDIDATES:
        if root.exists() and root.is_dir():
            for d in root.iterdir():
                if d.is_dir():
                    names.add(d.name)
    return sorted(names)


def _ds_count_samples(name: str) -> int:
    photos = _ds_list_photos(name)
    if photos:
        return len(photos)
    try:
        db_now = load_db()
        vecs = db_now.get(name, []) if isinstance(db_now, dict) else []
        return len(vecs)
    except Exception:
        return 0


async def cmd_ds(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    people = _ds_all_people()
    if not people:
        await update.message.reply_text("📂 Chưa có dữ liệu khuôn mặt nào.")
        return
    lines = ["📂 Danh sách dữ liệu đã lưu:"]
    rows = []
    for name in people:
        cnt = _ds_count_samples(name)
        lines.append(f"• {name}: {cnt} ảnh/mẫu")
        rows.append([InlineKeyboardButton(f"👤 {name} ({cnt})", callback_data=f"ds_p:{name}")])
    await update.message.reply_text("\n".join(lines), reply_markup=InlineKeyboardMarkup(rows))


async def _ds_send_photos(query, name: str) -> None:
    photos = _ds_list_photos(name)
    if not photos:
        cnt = _ds_count_samples(name)
        await query.message.reply_text(
            f"ℹ️ '{name}' có {cnt} mẫu vector nhưng không tìm thấy file ảnh rời trong thư mục."
        )
        return
    await query.message.reply_text(f"🖼️ Ảnh của '{name}' ({len(photos)} ảnh):")
    for i, path in enumerate(photos):
        btns = [InlineKeyboardButton(f"🗑️ Xóa ảnh #{i + 1}", callback_data=f"ds_d:{name}:{i}")]
        if i == len(photos) - 1:
            btns.append(InlineKeyboardButton("↩️ Về /ds", callback_data="ds_back"))
        kb = InlineKeyboardMarkup([btns])
        with path.open("rb") as fh:
            await query.message.reply_photo(
                photo=fh,
                caption=f"👤 {name} - ảnh #{i + 1} ({path.name})",
                reply_markup=kb,
            )


async def camera_loop(app: Application) -> None:
    global SIREN_CTRL
    cam = RpiCamReader(width=640, height=480)
    if not cam.open():
        print(f"❌ [LỖI] Không mở được camera {CAMERA_INDEX}.", flush=True)
        return

    last_sent: Dict[str, float] = {"WELCOME": 0.0, "SUSPICIOUS": 0.0, "ALARM": 0.0}
    events: Dict[str, str] = app.bot_data.setdefault("events", {})
    ignored_events: set = app.bot_data.setdefault("ignored_events", set())
    bg_gray: Optional[np.ndarray] = None
    db_cache: Dict[str, List[List[float]]] = load_db()
    db_last_load = time.time()

    match_streak_name: Optional[str] = None
    match_streak_count = 0

    tracker: Dict[str, object] = app.bot_data.setdefault(
        "stranger_tracker",
        {
            "active": False,
            "accum_sec": 0.0,
            "last_tick": 0.0,
            "last_seen": 0.0,
            "alert_sent": False,
            "track_departure": False,
            "departure_sent": False,
            "face_seen": False,
            "event_id": None,
            "best_name": None,
            "best_score": 0.0,
            "best_frame": None,
            "last_frame": None,
        },
    )

    print(
        f"📷 [INFO] Camera {CAMERA_INDEX} đang chạy (chế độ={cam.mode}, "
        f"Mức 2={STRANGER_ALERT_WINDOW_SEC:.0f}s, rời đi={DEPART_TIMEOUT_SEC:.0f}s)",
        flush=True,
    )
    try:
        while True:
            try:
                if not globals().get("_cam_hb_last") or time.time() - globals()["_cam_hb_last"] >= 5.0:
                    print("[CAM_HB] đang đọc khung hình...", flush=True)
                    globals()["_cam_hb_last"] = time.time()
                ret, frame = cam.read()
                if ret and frame is not None:
                    try:
                        ok_l, buf_l = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok_l:
                            with open("/dev/shm/m3_live.tmp.jpg", "wb") as fl:
                                fl.write(buf_l.tobytes())
                            os.replace("/dev/shm/m3_live.tmp.jpg", "/dev/shm/m3_live.jpg")
                    except Exception:
                        pass
            except Exception as ce:
                ret, frame = False, None
                if not globals().get("_cam_err_logged"):
                    print(f"⚠️ [CAM_READ_ERR] {ce}", flush=True)
                    globals()["_cam_err_logged"] = True

            if not ret or frame is None:
                frame = globals().get("_last_frame")
                await asyncio.sleep(max(LOOP_DELAY, 0.25))
            else:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
                globals()["_last_frame"] = frame

            now_ts = time.time()
            if now_ts - db_last_load >= 2.0:
                db_cache = load_db()
                db_last_load = now_ts

            # Mức 3: Che / lóa ống kính (tamper)
            tampered, tamper_reason, _ = TAMPER.update(frame) if frame is not None else (False, "", None)
            if tampered:
                if now_ts - last_sent["ALARM"] >= COOLDOWN_ALARM:
                    last_sent["ALARM"] = now_ts
                    last_sent["VIB_ALARM"] = now_ts
                    ev_id = str(int(now_ts * 1000))
                    snap = TMP_DIR / f"tamper_{datetime.now():%H%M%S_%f}.jpg"

                    if ROUTER is not None and getattr(ROUTER, "siren", None) is not None:
                        ROUTER.siren.muted = False
                        ROUTER.siren.trigger_level3()

                    snap_frame = frame.copy() if (frame is not None and getattr(frame, "size", 0) > 0) else None
                    if snap_frame is None:
                        lf = globals().get("_last_frame")
                        if lf is not None and getattr(lf, "size", 0) > 0:
                            snap_frame = lf.copy()
                    if snap_frame is None:
                        shm_p = Path("/dev/shm/m3_live.jpg")
                        if shm_p.exists() and (time.time() - shm_p.stat().st_mtime) <= 3.0:
                            img = cv2.imread(str(shm_p))
                            if img is not None and getattr(img, "size", 0) > 0:
                                snap_frame = img
                    print(
                        f"📸 [TAMPER_SNAP] ev={ev_id} ok={snap_frame is not None} "
                        f"mean={(float(snap_frame.mean()) if snap_frame is not None else -1.0):.1f}",
                        flush=True,
                    )
                    if snap_frame is not None:
                        cv2.imwrite(str(snap), snap_frame)

                    vib_state = read_latest_vib_state("/home/piwa/vib_runtime_log.csv", max_age_sec=120.0) if _L3_FUSION is not None else {}
                    vib_ts = vib_state.get("ts", "") if isinstance(vib_state, dict) else ""
                    if vib_ts:
                        last_sent["_VIB_TS_FIRED"] = vib_ts

                    if _L3_FUSION is not None and frame is not None:
                        pir_raw = getattr(ROUTER, "pir_active", getattr(ROUTER, "pir_state", False)) if ROUTER is not None else False
                        if not hasattr(camera_loop, "_pir_hold_until"):
                            camera_loop._pir_hold_until = 0.0
                            camera_loop._prev_door_gray = None
                        if bool(pir_raw):
                            camera_loop._pir_hold_until = now_ts + 4.0
                        pir_active = now_ts <= camera_loop._pir_hold_until
                        dh, dw = frame.shape[:2]
                        roi = frame[int(dh * 0.25) : int(dh * 0.95), int(dw * 0.25) : int(dw * 0.85)]
                        door_active = False
                        if roi.size:
                            g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (9, 9), 0)
                            if camera_loop._prev_door_gray is not None and camera_loop._prev_door_gray.shape == g.shape:
                                door_active = float((cv2.absdiff(g, camera_loop._prev_door_gray) > 28).mean()) >= 0.08
                            camera_loop._prev_door_gray = g
                        vib_raw_hit = isinstance(vib_state, dict) and (
                            bool(vib_state.get("triggered"))
                            or bool(vib_state.get("alert_fired"))
                            or float(vib_state.get("proba", 0.0)) >= 0.55
                        )
                        if not hasattr(camera_loop, "_last_vib_ts"):
                            camera_loop._last_vib_ts = ""
                            camera_loop._vib_hold_until = 0.0
                        if vib_raw_hit and vib_ts and vib_ts != camera_loop._last_vib_ts:
                            camera_loop._last_vib_ts = vib_ts
                            camera_loop._vib_hold_until = now_ts + 25.0
                        vib_strong = bool(now_ts <= camera_loop._vib_hold_until)
                        l3_hit, l3_reason, l3_score = _L3_FUSION.evaluate(
                            now_ts=now_ts,
                            frame_bgr=frame,
                            pir_active=pir_active,
                            door_motion_active=door_active,
                            vib_features=vib_state,
                        )
                        if SIREN_CTRL is None and ROUTER is not None:
                            SIREN_CTRL = SirenAutoController(ROUTER, off_delay_sec=300.0, manual_mute_sec=15.0)
                        if SIREN_CTRL is not None:
                            is_night_now = estimate_is_night(frame)
                            if vib_strong:
                                SIREN_CTRL.trigger_strong_vibration(now_ts, reason="VIB_STRONG", force=True)
                            SIREN_CTRL.tick(
                                now_ts=now_ts,
                                is_night=is_night_now,
                                stranger_seen=bool(globals().get("stranger_active", False)),
                                pir_active=bool(pir_active),
                                motion_active=bool(door_active),
                                vib_active=bool(vib_strong),
                            )

                    events[ev_id] = str(snap)
                    append_alert_log("ALARM", "TAMPER", 0.0, tamper_reason)
                    app.bot_data["depart_watch"] = {
                        "active": True,
                        "level": 3,
                        "photo": str(snap) if snap.exists() else None,
                        "left_since": None,
                        "sent": False,
                        "event_id": ev_id,
                    }

                    await asyncio.sleep(1.0)
                    kb = InlineKeyboardMarkup([[InlineKeyboardButton("🔇 Tắt còi", callback_data=f"siren_off:{ev_id}")]])
                    if snap.exists():
                        with snap.open("rb") as fh:
                            await app.bot.send_photo(
                                chat_id=ALLOWED_CHAT_ID,
                                photo=fh,
                                caption="🚨 Cảnh báo có người xâm nhập!",
                                reply_markup=kb,
                            )
                await asyncio.sleep(LOOP_DELAY)
                continue
                # heo dõi rời đi 120s cho cả Mức 2 & Mức 3 (nếu quay lại trong 120s thì hủy đếm)

            dep_watch = app.bot_data.setdefault("depart_watch", {"active": False, "sent": True, "level": 0, "left_since": None})
            if dep_watch.get("active") and not dep_watch.get("sent"):
                face_now = detect_best_face(frame)
                pres_now, bg_gray = detect_presence(frame, bg_gray, face_now)
                if face_now is not None or pres_now:
                    if dep_watch.get("left_since") is not None:
                        print("↩️ [DW_RESET] co nguoi quay lai -> reset 120s", flush=True)
                    dep_watch["left_since"] = None
                else:
                    if dep_watch.get("left_since") is None:
                        dep_watch["left_since"] = now_ts
                        print(f"⏱️ [DW_START] lvl={dep_watch.get('level')} ts={now_ts:.1f}", flush=True)
                    elif (now_ts - float(dep_watch["left_since"])) >= DEPART_TIMEOUT_SEC:
                        dep_watch["sent"] = True
                        dep_watch["active"] = False
                        dep_watch["left_since"] = None
                        msg_left = "🔔 Người lạ đã rời đi được 2 phút"
                        print(f"🔔 [DW_SENT_TEXT] lvl={dep_watch.get('level')} ts={now_ts:.1f}", flush=True)
                        if ALLOWED_CHAT_ID != 0:
                            await app.bot.send_message(chat_id=ALLOWED_CHAT_ID, text=msg_left)
            _m2d = app.bot_data.get("_m2_dep")
            if isinstance(_m2d, dict) and _m2d.get("armed") and not _m2d.get("sent"):
                if (now_ts - float(_m2d.get("since", now_ts))) >= DEPART_TIMEOUT_SEC:
                    _m2d["sent"] = True
                    _m2d["armed"] = False
                    print(f"🔔 [_M2_DEP_TEXT_SENT] ts={now_ts:.1f}", flush=True)
                    if ALLOWED_CHAT_ID != 0:
                        await app.bot.send_message(chat_id=ALLOWED_CHAT_ID, text="🔔 Người lạ đã rời đi được 2 phút")
            bbox = detect_best_face(frame)
            has_presence, bg_gray = detect_presence(frame, bg_gray, bbox)

            if not has_presence:
                match_streak_name = None
                match_streak_count = 0

                if (
                    tracker["active"]
                    and tracker["alert_sent"]
                    and tracker["track_departure"]
                    and not tracker["departure_sent"]
                ):
                    ev_id = tracker["event_id"]
                    if ev_id in ignored_events:
                        tracker["track_departure"] = False
                    elif (now_ts - float(tracker["last_seen"])) >= DEPART_TIMEOUT_SEC:
                        tracker["departure_sent"] = True
                        tracker["track_departure"] = False
                        depart_time = datetime.now().strftime("%H:%M:%S")
                        snap_frame = tracker["last_frame"] if tracker["last_frame"] is not None else frame
                        snap = TMP_DIR / f"depart_{datetime.now():%H%M%S_%f}.jpg"
                        cv2.imwrite(str(snap), snap_frame)
                        append_alert_log("DEPART", "STRANGER", float(tracker["best_score"]), depart_time)
                        if ALLOWED_CHAT_ID != 0:
                            await app.bot.send_message(chat_id=ALLOWED_CHAT_ID, text=f"🔔 Người lạ đã rời đi lúc {depart_time}")
                        try:
                            with open("/tmp/m3_stranger_departed.ts", "w", encoding="utf-8") as df:
                                df.write(str(time.time()))
                        except Exception:
                            pass
                        tracker["active"] = False
                        tracker["accum_sec"] = 0.0
                        tracker["alert_sent"] = False
                        tracker["face_seen"] = False
                        tracker["event_id"] = None

                if tracker["active"] and not tracker["alert_sent"]:
                    if (now_ts - float(tracker["last_seen"])) >= 3.0:
                        tracker["active"] = False
                        tracker["accum_sec"] = 0.0
                        tracker["first_seen"] = 0.0
                        tracker["face_seen"] = False
                        tracker["best_name"] = None
                        tracker["best_score"] = 0.0
                        tracker["best_frame"] = None
                        tracker["track_departure"] = False
                        tracker["departure_sent"] = False
                        continue
                await asyncio.sleep(LOOP_DELAY)
                continue

            # Mức 3: Rung cửa mạnh (từ CSV hoặc cờ /tmp/m3_vib_hit.flag)
            vib_flag = Path("/tmp/m3_vib_hit.flag")
            vib_flag_hit = False
            if vib_flag.exists():
                try:
                    vib_flag_hit = (now_ts - vib_flag.stat().st_mtime) <= 3.0
                except Exception:
                    vib_flag_hit = False
            vib_state = read_latest_vib_state("/home/piwa/vib_runtime_log.csv", max_age_sec=5.0)
            vib_csv_hit = bool(
                isinstance(vib_state, dict)
                and vib_state.get("fresh")
                and (
                    bool(vib_state.get("triggered"))
                    or bool(vib_state.get("alert_fired"))
                    or float(vib_state.get("proba", 0.0)) >= 0.55
                )
            )
            if vib_flag_hit or vib_csv_hit:
                tracker["active"] = False
                tracker["accum_sec"] = 0.0
                tracker["alert_sent"] = False
                if frame is not None and getattr(frame, "size", 0) > 0:
                    cv2.imwrite("/dev/shm/m3_live.jpg", frame)
                await _trigger_level3_vibration(app, frame, events, last_sent, "Cảnh báo có người xâm nhập!")

            # Mức 1: Chỉ khi nhìn rõ khuôn mặt mới đối chiếu danh tính
            name: Optional[str] = None
            score = 0.0
            clear_face = is_clear_face_roi(frame, bbox)
            if clear_face and bbox is not None and db_cache:
                emb = extract_embedding(frame, bbox)
                if estimate_is_night(frame) and not bool(locals().get("pir_active", False)) and not bool(locals().get("vib_strong", False)):
                    await asyncio.sleep(LOOP_DELAY)
                    continue
                name, score = match_face(emb, db_cache)

                match_min = max(float(MATCH_THRESHOLD_HIGH), float(os.getenv("MATCH_MIN_SCORE", "0.88")))
                if name is not None and clear_face and score >= match_min:
                    if name == match_streak_name:
                        match_streak_count += 1
                    else:
                        match_streak_name = name
                        match_streak_count = 1
                else:
                    match_streak_name = None
                    match_streak_count = 0

                if match_streak_count >= WELCOME_CONSECUTIVE_FRAMES:
                    match_streak_count = 0
                    match_streak_name = None
                    if now_ts - last_sent["WELCOME"] >= COOLDOWN_WELCOME:
                        last_sent["WELCOME"] = now_ts
                        if ROUTER is not None:
                            ROUTER.siren.mute_by_user()
                            _m3_reset_to_initial(globals().get("APP") or locals().get("context") and getattr(locals().get("context"), "application", None) or locals().get("app"), "siren_off_btn")
                        snap = TMP_DIR / f"welcome_{datetime.now():%H%M%S_%f}.jpg"
                        cv2.imwrite(str(snap), frame)
                        append_alert_log("WELCOME", name, score, "clear_face")
                        tracker.update(
                            {
                                "active": False,
                                "accum_sec": 0.0,
                                "first_seen": 0.0,
                                "last_seen": 0.0,
                                "last_tick": 0.0,
                                "alert_sent": False,
                                "track_departure": False,
                                "departure_sent": False,
                                "face_seen": False,
                                "best_name": None,
                                "best_score": 0.0,
                                "best_frame": None,
                                "last_frame": None,
                                "event_id": None,
                                "welcome_grace_until": now_ts + float(os.getenv("WELCOME_RESET_GRACE_SEC", "8.0")),
                            }
                        )
                        await send_photo_file(app, snap, f"🎉 Chào mừng ({name}) đã về")
                    await asyncio.sleep(LOOP_DELAY)
                    continue
            else:
                match_streak_name = None
                match_streak_count = 0

            # Cộng dồn bóng dáng / mặt chưa rõ trong khung hình đủ 1 phút -> Mức 2
            if now_ts < float(tracker.get("welcome_grace_until", 0.0)):
                tracker["active"] = False
                tracker["accum_sec"] = 0.0
                tracker["first_seen"] = 0.0
                continue
            if not tracker["active"]:
                tracker.update(
                    {
                        "active": True,
                        "accum_sec": 0.0,
                        "first_seen": now_ts,
                        "last_tick": now_ts,
                        "last_seen": now_ts,
                        "alert_sent": False,
                        "track_departure": False,
                        "departure_sent": False,
                        "face_seen": bool(clear_face),
                        "event_id": None,
                        "best_name": name,
                        "best_score": score,
                        "best_frame": frame.copy(),
                        "last_frame": frame.copy(),
                    }
                )
            else:
                dt = max(0.0, min(now_ts - float(tracker["last_tick"]), 5.0))
                tracker["accum_sec"] = float(tracker["accum_sec"]) + dt
                tracker["last_tick"] = now_ts
                tracker["last_seen"] = now_ts
                tracker["last_frame"] = frame.copy()
                if clear_face:
                    tracker["face_seen"] = True
                if score >= float(tracker["best_score"]):
                    tracker["best_score"] = score
                    tracker["best_name"] = name
                    tracker["best_frame"] = frame.copy()

            if (
                not tracker["alert_sent"]
                and now_ts >= float(tracker.get("welcome_grace_until", 0.0))
                and float(tracker["accum_sec"]) >= STRANGER_ALERT_WINDOW_SEC
                and (now_ts - float(tracker.get("last_seen", 0.0))) <= 3.0
            ):
                tracker["alert_sent"] = True
                tracker["track_departure"] = True
                tracker["departure_sent"] = False

                snap_frame = (
                    frame
                    if frame is not None
                    else (tracker.get("last_frame") if tracker.get("last_frame") is not None else tracker["best_frame"])
                )
                snap = TMP_DIR / f"stranger_{datetime.now():%H%M%S_%f}.jpg"
                cv2.imwrite(str(snap), snap_frame)
                ev_id = str(int(now_ts * 1000))
                events[ev_id] = str(snap)
                tracker["event_id"] = ev_id

                best_score = float(tracker["best_score"])
                has_face_seen = bool(tracker.get("face_seen"))
                label = str(tracker["best_name"]) if (has_face_seen and tracker["best_name"]) else "NO_FACE"
                has_recent_presence = (now_ts - float(tracker.get("last_seen", 0.0))) <= 2.0 and float(
                    tracker.get("accum_sec", 0.0)
                ) >= STRANGER_ALERT_WINDOW_SEC
                in_welcome_grace = now_ts < float(tracker.get("welcome_grace_until", 0.0))
                if (not in_welcome_grace) and has_recent_presence and (now_ts - last_sent["SUSPICIOUS"] >= COOLDOWN_SUSPICIOUS):
                    last_sent["SUSPICIOUS"] = now_ts
                    if ROUTER is not None:
                        BUZZER.beep(1)
                    append_alert_log("SUSPICIOUS", label, best_score, "presence_1m")
                    if _m3_suppress_m2_check(25.0):
                        continue
                    app.bot_data["depart_watch"] = {
                        "active": True,
                        "level": 2,
                        "photo": str(snap),
                        "left_since": None,
                        "sent": False,
                        "event_id": ev_id,
                    }
                    if isinstance(app.bot_data.get("depart_watch"), dict):
                        app.bot_data["depart_watch"].update({"active": True, "sent": False, "depart_notified": False, "level": 2, "left_since": None, "left_photo": None})
                    app.bot_data["_m2_dep"] = {"armed": True, "sent": False, "since": now_ts}
                    print(f"[DEP_DBG] M2 armed ev={ev_id} ts={now_ts:.1f} last_seen={tracker.get("last_seen")}", flush=True)
                    await send_photo_file(app, snap, "🔔 Có người lảng vảng quanh đây", ev_id)

            await asyncio.sleep(LOOP_DELAY)
    finally:
        cam.release()
        if ROUTER is not None:
            ROUTER.siren.mute_by_user()


CAMERA_TASK: Optional[asyncio.Task] = None


async def post_init(app: Application) -> None:
    global CAMERA_TASK
    ensure_dirs()
    CAMERA_TASK = asyncio.create_task(camera_loop(app))

    def _on_cam_done(t):
        try:
            exc = t.exception()
            if exc:
                print(f"❌ [CAM_TASK_ERR] {exc!r}", flush=True)
        except Exception as e:
            print(f"ℹ️ [CAM_TASK_DONE] {e!r}", flush=True)

    CAMERA_TASK.add_done_callback(_on_cam_done)


if "/home/piwa/datn" not in sys.path:
    sys.path.insert(0, "/home/piwa/datn")
from event_router import SecurityEventRouter  # type: ignore
from siren_controller import SirenAutoController, estimate_is_night  # type: ignore

ROUTER = None
SIREN_CTRL = None


def _m3_csv_watcher() -> None:
    last_ts = ""
    path = "/home/piwa/vib_runtime_log.csv"
    last_tg = 0.0
    while True:
        try:
            if not os.path.exists(path):
                time.sleep(1.0)
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                rows = [r for r in csv.reader(f) if r and len(r) >= 6]
            if rows:
                r = rows[-1]
                ts = r[0].strip()
                proba = float(r[4])
                trig = r[5].strip() in ("1", "True", "true")
                if ts != last_ts and (trig or proba >= 0.55):
                    last_ts = ts
                    now_m3 = time.time()
                    if now_m3 - last_tg >= 20.0:
                        _m3_touch_activity()
                        last_tg = now_m3

                        def _m3_send_tg() -> None:
                            import glob
                            import urllib.parse
                            import urllib.request

                            tok = os.environ.get("TELEGRAM_BOT_TOKEN", BOT_TOKEN).strip()
                            cid = os.environ.get("TELEGRAM_CHAT_ID", str(ALLOWED_CHAT_ID)).strip()
                            if not (tok and cid):
                                return
                            try:
                                with open("/tmp/m3_last_trigger.ts", "w", encoding="utf-8") as fl:
                                    fl.write(str(time.time()))
                            except Exception:
                                pass
                            caption = "🚨 Cảnh báo có người xâm nhập!"
                            kb = json.dumps(
                                {"inline_keyboard": [[{"text": "🔇 Tắt còi", "callback_data": "siren_off:m3"}]]}
                            )
                            candidates: List[str] = []
                            for _ in range(6):
                                files: List[str] = []
                                for pat in ("/tmp/*.jpg", "/dev/shm/*.jpg", "/home/piwa/*.jpg"):
                                    files.extend(glob.glob(pat))
                                files = [
                                    f
                                    for f in files
                                    if os.path.isfile(f)
                                    and os.path.getsize(f) > 1024
                                    and "test_pipe" not in os.path.basename(f)
                                    and (time.time() - os.path.getmtime(f)) <= 30.0
                                ]
                                if files:
                                    files.sort(key=os.path.getmtime)
                                    candidates = [files[-1]]
                                    break
                                time.sleep(0.2)
                            if os.path.isfile("/dev/shm/m3_live.jpg") and (time.time() - os.path.getmtime("/dev/shm/m3_live.jpg")) <= 3.0:
                                try:
                                    shutil.copyfile("/dev/shm/m3_live.jpg", "/dev/shm/m3_alert_snap.jpg")
                                    candidates = ["/dev/shm/m3_alert_snap.jpg"]
                                except Exception:
                                    pass
                            try:
                                if candidates:
                                    boundary = "----M3Boundary7MA4YWxkTrZu0gW"
                                    with open(candidates[-1], "rb") as fp:
                                        img_bytes = fp.read()
                                    parts = []
                                    for k, v in [("chat_id", cid), ("caption", caption), ("reply_markup", kb)]:
                                        parts.append(
                                            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
                                        )
                                    parts.append(
                                        f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"snap.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8")
                                        + img_bytes
                                        + b"\r\n"
                                    )
                                    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
                                    req = urllib.request.Request(
                                        f"https://api.telegram.org/bot{tok}/sendPhoto",
                                        data=b"".join(parts),
                                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                                    )
                                    urllib.request.urlopen(req, timeout=10).read()
                                else:
                                    q = urllib.parse.urlencode({"chat_id": cid, "text": caption, "reply_markup": kb})
                                    urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage?{q}", timeout=10).read()
                            except Exception as te:
                                print(f"⚠️ [M3_TG_ERR] {te}", flush=True)

                        threading.Thread(target=_m3_send_tg, daemon=True).start()

                    router = globals().get("ROUTER")
                    siren = getattr(router, "siren", None) if router is not None else None
                    if siren is not None:
                        siren.muted = False
                        siren.trigger_level3()
        except Exception as e:
            print(f"⚠️ [M3_WATCH_ERR] {e}", flush=True)
        time.sleep(0.25)


def _m3_depart_watcher_loop() -> None:
    import glob
    import urllib.request

    sent_for_cycle = False
    depart_started_at: Optional[float] = None
    while True:
        time.sleep(2.0)
        act_file = "/tmp/m3_active_until.ts"
        dep_file = "/tmp/m3_stranger_departed.ts"
        if not os.path.exists(act_file):
            continue
        try:
            last_act = float(open(act_file, encoding="utf-8").read().strip() or "0")
        except Exception:
            continue
        now = time.time()
        trig_file = "/tmp/m3_last_trigger.ts"
        if os.path.exists(trig_file):
            try:
                trig_ts = os.path.getmtime(trig_file)
                if trig_ts > last_act:
                    last_act = trig_ts
                    with open(act_file, "w", encoding="utf-8") as af:
                        af.write(str(last_act))
            except Exception:
                pass
        if now - last_act < 2.0:
            sent_for_cycle = False
            depart_started_at = None
            continue
        dep_ts = None
        if os.path.exists(dep_file):
            try:
                dep_ts = float(open(dep_file, encoding="utf-8").read().strip() or "0")
            except Exception:
                dep_ts = None
        if dep_ts is not None and dep_ts >= last_act:
            depart_started_at = dep_ts
        elif depart_started_at is None:
            depart_started_at = last_act
        depart_sec = float(os.environ.get("DEPART_TIMEOUT_SEC", "120"))
        if (not sent_for_cycle) and (now - depart_started_at >= depart_sec):
            sent_for_cycle = True
            try:
                with open("/tmp/m3_siren_off.flag", "w", encoding="utf-8") as f:
                    f.write(str(now))
            except Exception:
                pass
            tok = os.environ.get("TELEGRAM_BOT_TOKEN", BOT_TOKEN).strip()
            cid = os.environ.get("TELEGRAM_CHAT_ID", str(ALLOWED_CHAT_ID)).strip()
            if tok and cid:
                imgs = [f for f in glob.glob("/home/piwa/tmp_events/*.jpg") + glob.glob("/tmp/*.jpg") if os.path.getsize(f) > 1024]
                imgs.sort(key=os.path.getmtime)
                try:
                    if imgs:
                        boundary = "----M3DepartBoundary7MA4"
                        img_bytes = open(imgs[-1], "rb").read()
                        parts = []
                        for k, v in [("chat_id", cid), ("caption", "🔔 Người lạ đã rời đi")]:
                            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
                        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"depart.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8") + img_bytes + b"\r\n")
                        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
                        req = urllib.request.Request(
                            f"https://api.telegram.org/bot{tok}/sendPhoto",
                            data=b"".join(parts),
                            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                        )
                        urllib.request.urlopen(req, timeout=10).read()
                except Exception as e:
                    print(f"⚠️ [M3_DEPART_ERR] {e}", flush=True)


def _m3_flag_siren_off_loop() -> None:
    flag = "/tmp/m3_siren_off.flag"
    while True:
        time.sleep(1.0)
        if not os.path.exists(flag):
            continue
        try:
            os.remove(flag)
        except Exception:
            pass
        rt = globals().get("ROUTER")
        siren = getattr(rt, "siren", None) if rt is not None else None
        turned_off = False
        for attr in ("mute_by_user", "off", "stop", "turn_off", "siren_off", "set_off"):
            fn = getattr(siren, attr, None)
            if callable(fn):
                try:
                    fn()
                    turned_off = True
                    break
                except Exception:
                    pass
        if (not turned_off) and siren is not None:
            try:
                setattr(siren, "muted", True)
                turned_off = True
            except Exception:
                pass
        print(f"🔇 [M3_FLAG_OFF] đã xử lý={turned_off}", flush=True)


def main() -> None:
    ensure_dirs()
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("ds", cmd_ds))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    global ROUTER
    if ROUTER is None:
        ROUTER = SecurityEventRouter()

    # _m3_csv_watcher disabled to avoid duplicate M3 Telegram alerts
    # _m3_depart_watcher_loop disabled to prevent stale departure alerts on startup
    threading.Thread(target=_m3_flag_siren_off_loop, daemon=True).start()

    try:
        app.run_polling(drop_pending_updates=True)
    finally:
        if ROUTER is not None:
            ROUTER.close()
            ROUTER = None


if __name__ == "__main__":
    main()
