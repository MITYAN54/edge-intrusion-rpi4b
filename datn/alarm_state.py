from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
import time
import cv2

DATASET_DIR = Path("/home/piwa/dataset")
ALARM_HOLD_SECONDS = 300  # 5 phút


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def check_face_quality(img_path: Path, face_bbox=None) -> tuple[bool, str]:
    img = cv2.imread(str(img_path))
    if img is None:
        return False, "Không đọc được file ảnh."

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mean_luma = float(gray.mean())
    if mean_luma < 45 or mean_luma > 230:
        return False, "Độ sáng chưa đạt (quá tối hoặc bị chói)."

    if face_bbox is None:
        return False, "Không nhìn rõ khuôn mặt trong khung hình."

    x, y, bw, bh = face_bbox
    if bw < 80 or bh < 80 or (bw * bh) / (w * h) < 0.03:
        return False, "Góc mặt quá xa hoặc bị khuất."

    roi = gray[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)]
    sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    if sharpness < 60.0:
        return False, "Ảnh bị nhòe, không đủ độ nét."

    return True, "OK"


@dataclass
class SirenController:
    active: bool = False
    last_trigger_ts: float = 0.0
    muted_by_user: bool = False
    on_siren_change: Optional[Callable[[bool], None]] = None

    def trigger_level3(self):
        self.muted_by_user = False
        self.last_trigger_ts = time.monotonic()
        if not self.active:
            self.active = True
            if self.on_siren_change:
                self.on_siren_change(True)

    def mute_by_user(self):
        self.active = False
        self.muted_by_user = True
        if self.on_siren_change:
            self.on_siren_change(False)

    def tick(self) -> bool:
        """Trả về True nếu vừa tự động tắt còi sau 5 phút vắng tín hiệu."""
        if self.active and not self.muted_by_user:
            if time.monotonic() - self.last_trigger_ts >= ALARM_HOLD_SECONDS:
                self.active = False
                if self.on_siren_change:
                    self.on_siren_change(False)
                return True
        return False


@dataclass
class EnrollSession:
    state: str = "IDLE"  # IDLE | WAIT_NAME | WAIT_DUP_CONFIRM
    photo_path: Optional[Path] = None
    candidate_name: str = ""
    extra: dict = field(default_factory=dict)
