import os
import time
from dataclasses import dataclass
import cv2
import numpy as np


def estimate_is_night(frame_bgr, luma_thresh: float = 45.0) -> bool:
    forced = os.getenv("FORCE_NIGHT_MODE", "").strip().lower()
    if forced in {"1", "true", "yes", "on", "night"}:
        return True
    if forced in {"0", "false", "no", "off", "day"}:
        return False
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return True
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < luma_thresh


@dataclass
class SirenAutoController:
    router: object
    off_delay_sec: float = 300.0
    manual_mute_sec: float = 15.0
    vib_notify_cooldown_sec: float = 15.0
    active: bool = False
    mode: str = "idle"  # "day_stranger" | "night_pir_vib" | "vib_strong" | "idle"
    last_threat_ts: float = 0.0
    last_present_ts: float = 0.0
    last_vib_notify_ts: float = 0.0
    muted_until: float = 0.0
    last_reason: str = ""

    def _set_hw(self, on: bool) -> None:
        siren = getattr(self.router, "siren", None) if self.router is not None else None
        if siren is None:
            return
        if on:
            siren.muted = False
            if hasattr(siren, "trigger_level3"):
                siren.trigger_level3()
        else:
            if hasattr(siren, "stop"):
                siren.stop()
            elif hasattr(siren, "off"):
                siren.off()
            elif hasattr(siren, "set_state"):
                siren.set_state(False)
            siren.muted = True

    def mute_by_user(self, now_ts: float | None = None) -> str:
        now = time.time() if now_ts is None else now_ts
        self.muted_until = now + self.manual_mute_sec
        self.active = False
        self.mode = "idle"
        siren = getattr(self.router, "siren", None) if self.router is not None else None
        if siren is not None and hasattr(siren, "mute_by_user"):
            siren.mute_by_user()
        else:
            self._set_hw(False)
        return f"Đã tắt còi thủ công (tạm khóa bật lại {self.manual_mute_sec:.0f}s)."


    def mute_manual(self, now_ts: float | None = None) -> str:
        now = time.time() if now_ts is None else now_ts
        self.muted_until = now + self.manual_mute_sec
        self.active = False
        self.mode = "idle"
        self._set_hw(False)
        return f"Đã tắt còi thủ công (tạm khóa bật lại {self.manual_mute_sec:.0f}s)."

    def trigger_strong_vibration(self, now_ts: float, reason: str = "VIB_STRONG", force: bool = False) -> dict:
        """Trả về dict trạng thái để bot quyết định gửi ảnh Telegram kèm nút tắt còi."""
        if (not force) and now_ts < self.muted_until:
            return {"siren_on": False, "notify": False, "reason": "MUTED"}
        if force:
            self.muted_until = 0.0
        was_active = self.active
        self.active = True
        self.mode = "vib_strong"
        self.last_threat_ts = now_ts
        self.last_reason = reason
        self._set_hw(True)

        should_notify = (not was_active) or (
            (now_ts - self.last_vib_notify_ts) >= self.vib_notify_cooldown_sec
        )
        if should_notify:
            self.last_vib_notify_ts = now_ts
        return {"siren_on": True, "notify": should_notify, "reason": reason}

    def tick(
        self,
        now_ts: float,
        is_night: bool,
        stranger_seen: bool,
        pir_active: bool,
        motion_active: bool,
        vib_active: bool = False,
    ) -> str | None:
        if now_ts < self.muted_until:
            if self.active:
                self.active = False
                self._set_hw(False)
            return None
        # [DEPART_HOLD_SIREN]
        _present = bool(stranger_seen or pir_active or motion_active or vib_active)
        if _present:
            self.last_present_ts = now_ts

        if is_night:
            # Ban đêm không IR: chỉ dựa PIR + rung (+ chuyển động phụ)
            threat_now = bool(pir_active or vib_active or motion_active)
            target_mode = "night_pir_vib"
        else:
            # Ban ngày: người lạ hoặc rung đều tính là mối đe dọa
            threat_now = bool(stranger_seen or vib_active)
            target_mode = "day_stranger"

        if threat_now:
            self.last_threat_ts = now_ts
            self.mode = target_mode
            if not self.active:
                self.active = True
                self._set_hw(True)
                return f"ON:{target_mode}"
            return None

        if self.active and self.last_present_ts > 0 and (now_ts - self.last_present_ts) >= self.off_delay_sec:
            prev_mode = self.mode
            self.active = False
            self.mode = "idle"
            self._set_hw(False)
            return f"OFF:{prev_mode}"
        return None
