from pathlib import Path
import shutil
import time
import cv2
import lgpio

from alarm_state import (
    DATASET_DIR,
    EnrollSession,
    SirenController,
    check_face_quality,
    now_str,
)

SIREN_PIN = 27


def detect_face_bbox(img_path: Path):
    """Dùng Haar cascade dự phòng; nếu chưa thấy mặt thì trả về None."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return (int(x), int(y), int(w), int(h))


class HardwareSiren:
    def __init__(self, pin: int = SIREN_PIN, active_high: bool = True):
        self.pin = pin
        self.active_high = active_high
        self._handle = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_output(self._handle, self.pin, 0 if active_high else 1)
        self._closed = False

    def set_state(self, on: bool):
        if self._closed:
            return
        level = (1 if on else 0) if self.active_high else (0 if on else 1)
        lgpio.gpio_write(self._handle, self.pin, level)
        print(f"[SIREN_HW BCM{self.pin}] {'ON' if on else 'OFF'} lúc {now_str()}")

    def close(self):
        if self._closed:
            return
        try:
            off_level = 0 if self.active_high else 1
            lgpio.gpio_write(self._handle, self.pin, off_level)
        finally:
            lgpio.gpiochip_close(self._handle)
            self._closed = True


class SecurityEventRouter:
    def __init__(self, siren_pin: int = SIREN_PIN):
        self._hw_siren = HardwareSiren(pin=siren_pin, active_high=True)
        self.siren = SirenController(on_siren_change=self._hw_siren.set_state)
        self.enroll = EnrollSession()

    def build_level_alert(self, level: int, img_path: Path, person_name: str = ""):
        ts = now_str()
        if level == 1:
            name = person_name or "Người quen"
            return {
                "caption": f"Chào mừng {name} đã về lúc {ts}",
                "buttons": [],
            }
        if level == 2:
            return {
                "caption": f"Có người lạ quanh đây lúc {ts}",
                "buttons": [
                    ("Thêm ảnh", "act:enroll"),
                    ("Bỏ qua", "act:ignore"),
                    ("Bật còi", "act:siren_on"),
                ],
            }
        self.siren.trigger_level3()
        return {
            "caption": f"CẢNH BÁO XÂM NHẬP (phá khóa/đạp cửa) lúc {ts}",
            "buttons": [("Tắt chuông (Bỏ qua)", "act:siren_off")],
        }

    def start_enroll(self, photo_path: Path):
        self.enroll = EnrollSession(state="WAIT_NAME", photo_path=Path(photo_path))

    def handle_name_input(self, raw_name: str):
        name = "".join(ch for ch in raw_name.strip() if ch.isalnum() or ch in ("_", "-")).upper()
        if not name:
            return "WAIT_NAME", "Tên không hợp lệ, vui lòng nhập lại tên."

        if self.enroll.photo_path is None or not self.enroll.photo_path.exists():
            self.enroll = EnrollSession()
            return "IDLE", "Không tìm thấy ảnh sự kiện để lưu."

        bbox = detect_face_bbox(self.enroll.photo_path)
        ok, reason = check_face_quality(self.enroll.photo_path, bbox)
        if not ok:
            return "WAIT_NAME", f"Ảnh này không đủ điều kiện làm dữ liệu ({reason}). Vui lòng gửi dữ liệu mới."

        self.enroll.candidate_name = name
        target_dir = DATASET_DIR / name
        if target_dir.exists() and any(target_dir.iterdir()):
            self.enroll.state = "WAIT_DUP_CONFIRM"
            return "WAIT_DUP_CONFIRM", f"Đã có tên {name}. Bạn muốn lấy làm dữ liệu hay đổi tên khác?"

        self._save_photo_to_person(name)
        return "DONE", f"Đã lưu ảnh mới cho {name} lúc {now_str()}."

    def confirm_duplicate(self, use_existing_name: bool):
        if self.enroll.state != "WAIT_DUP_CONFIRM" or not self.enroll.candidate_name:
            return "IDLE", "Không có phiên xác nhận tên trùng."
        if not use_existing_name:
            self.enroll.state = "WAIT_NAME"
            return "WAIT_NAME", "Vui lòng nhập tên khác."
        name = self.enroll.candidate_name
        self._save_photo_to_person(name)
        return "DONE", f"Đã thêm ảnh vào dữ liệu {name} lúc {now_str()}."

    def _save_photo_to_person(self, name: str):
        target_dir = DATASET_DIR / name
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"face_{int(time.time() * 1000)}.jpg"
        shutil.copy2(self.enroll.photo_path, out_path)
        self.enroll = EnrollSession()

    def poll_siren_timeout(self):
        if self.siren.tick():
            return f"Người lạ đã rời khỏi lúc {now_str()}"
        return None

    def close(self):
        self._hw_siren.close()
