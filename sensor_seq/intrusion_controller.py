#!/usr/bin/env python3
import os
import time
from collections import deque
from dataclasses import dataclass
import cv2
import numpy as np
import RPi.GPIO as GPIO

from dual_vib_monitor import DualVibrationMonitor

BUZZER_PIN = 27
LOW_LIGHT_LUMA = 35.0
FACE_CHECK_TIMEOUT_S = 5.0
PERSON_HOLD_S = 60.0
PERSON_GRACE_S = 2.5
DOOR_HOLD_S = 30.0
SNAP_PRE_OFFSET_S = 1.0
DEPARTURE_NOTIFY_S = 120.0

LOW_LIGHT_PIR_HOLD_S = 3.0    # Xác nhận có người trước cửa qua PIR + rung khi thiếu sáng
LOW_LIGHT_COOLDOWN_S = 30.0
LEVEL2_COOLDOWN_S = 120.0
LEVEL3_COOLDOWN_S = 1.0
DOOR_ALERT_COOLDOWN_S = 20.0

DATASET_FILTERED_DIR = "/home/piwa/sensor_seq/data/dataset_filtered"
SNAP_DIR = "/home/piwa/sensor_seq/data/snaps"


@dataclass
class OutboundAlert:
    level: int
    kind: str         # "level2_person" | "level2_low_light" | "level3_vib" | "door_threat" | "stranger_left"
    reason: str
    image_path: str
    buttons: list


class FrameBuffer:
    def __init__(self, max_age_s=6.0):
        self.max_age_s = max_age_s
        self._items = deque()

    def push(self, ts: float, frame):
        if frame is None:
            return
        self._items.append((ts, frame.copy()))
        cutoff = ts - self.max_age_s
        while self._items and self._items[0][0] < cutoff:
            self._items.popleft()

    def get_before(self, now: float, offset_s: float = 1.0):
        if not self._items:
            return None
        target = now - offset_s
        best = self._items[0][1]
        for ts, frame in self._items:
            if ts <= target:
                best = frame
            else:
                break
        return best

    def get_latest(self):
        return self._items[-1][1] if self._items else None


class DatasetFilter:
    def __init__(self, min_laplacian_var=60.0, min_diff_hash_gap=6):
        self.min_laplacian_var = min_laplacian_var
        self.min_diff_hash_gap = min_diff_hash_gap
        self._recent_hashes = []

    @staticmethod
    def _dhash(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (9, 8))
        diff = resized[:, 1:] > resized[:, :-1]
        bits = "".join("1" if b else "0" for b in diff.flatten())
        return int(bits, 2)

    @staticmethod
    def _hamming(a, b):
        return (a ^ b).bit_count()

    def check(self, image_path: str, has_person_box: bool = True):
        if not image_path or not os.path.exists(image_path):
            return False, "missing_file"
        img = cv2.imread(image_path)
        if img is None or img.size == 0:
            return False, "corrupt_image"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < self.min_laplacian_var:
            return False, f"blurry({sharpness:.1f})"

        if not has_person_box:
            return False, "no_person"

        h = self._dhash(img)
        for prev in self._recent_hashes[-20:]:
            if self._hamming(h, prev) < self.min_diff_hash_gap:
                return False, "duplicate_frame"

        self._recent_hashes.append(h)
        return True, "ok"


class IntrusionController:
    def __init__(
        self,
        send_alert_cb,
        get_vision_cb=None,
        face_check_cb=None,
        buzzer_pin=BUZZER_PIN,
    ):
        self.send_alert_cb = send_alert_cb
        self.get_vision_cb = get_vision_cb
        self.face_check_cb = face_check_cb
        self.buzzer_pin = buzzer_pin

        os.makedirs(DATASET_FILTERED_DIR, exist_ok=True)
        os.makedirs(SNAP_DIR, exist_ok=True)

        self.vib = DualVibrationMonitor(setup_gpio=True)
        self.dataset_filter = DatasetFilter()
        self.frames = FrameBuffer(max_age_s=6.0)

        GPIO.setup(self.buzzer_pin, GPIO.OUT)
        GPIO.output(self.buzzer_pin, GPIO.LOW)
        self.siren_on = False
        self._siren_latched = False

        self._person_start_t = None
        self._person_last_seen_t = 0.0
        self._face_window_start_t = None
        self._known_person_active = False
        self._face_resolved_unknown = False
        self._level2_sent = False
        self._last_level2_t = 0.0
        self._low_light_pir_start_t = None
        self._last_low_light_t = 0.0
        self._last_level3_t = 0.0

        self._near_door_start_t = None
        self._last_door_alert_t = 0.0

        self._stranger_alerted = False
        self._absence_start_t = None
        self._last_stranger_frame = None

        self._last_level2_image = None
        self._last_level2_has_box = True

    def set_siren(self, enabled: bool, latch: bool | None = None):
        self.siren_on = bool(enabled)
        if latch is not None:
            self._siren_latched = bool(latch)
        elif enabled:
            self._siren_latched = True
        GPIO.output(self.buzzer_pin, GPIO.HIGH if self.siren_on else GPIO.LOW)

    def _enforce_siren_state(self):
        if self._siren_latched and not self.siren_on:
            self.set_siren(True, latch=True)
        elif self.siren_on:
            GPIO.output(self.buzzer_pin, GPIO.HIGH)

    def _save_snapshot(self, frame, tag: str, caption: str = "") -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        path = os.path.join(SNAP_DIR, f"{tag}_{ts}_{ms:03d}.jpg")
        img = frame
        if img is None:
            img = self.frames.get_latest()
        if img is None:
            # Luôn tạo ảnh hợp lệ để kênh gửi ảnh không bao giờ thiếu file
            img = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                img,
                caption or f"NO FRAME - {tag}",
                (24, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
            )
        cv2.imwrite(path, img)
        return path

    def handle_button(self, action: str) -> str:
        if action == "add_dataset":
            ok, reason = self.dataset_filter.check(
                self._last_level2_image,
                has_person_box=self._last_level2_has_box,
            )
            if not ok:
                return f"Đã loại ảnh khỏi tập dữ liệu ({reason})."
            base = os.path.basename(self._last_level2_image)
            dst = os.path.join(DATASET_FILTERED_DIR, base)
            if not os.path.exists(dst):
                with open(self._last_level2_image, "rb") as f_src, open(dst, "wb") as f_dst:
                    f_dst.write(f_src.read())
            return f"Đã lọc và thêm ảnh vào dataset: {dst}"
        if action == "ignore":
            return "Đã bỏ qua cảnh báo."
        if action == "siren_on":
            self.set_siren(True, latch=True)
            return "Đã bật loa."
        if action in ("siren_off", "speaker_off"):
            self.set_siren(False, latch=False)
            return "Đã tắt loa."
        return "Hành động không hợp lệ."

    def _reset_person_session(self):
        self._person_start_t = None
        self._face_window_start_t = None
        self._known_person_active = False
        self._face_resolved_unknown = False
        self._level2_sent = False

    def _send_level2(self, now: float, kind: str, reason: str, frame, has_person_box: bool):
        pre_frame = self.frames.get_before(now, SNAP_PRE_OFFSET_S)
        if pre_frame is None:
            pre_frame = frame if frame is not None else self.frames.get_latest()
        img_path = self._save_snapshot(pre_frame, kind, caption=kind)
        self._last_level2_image = img_path
        self._last_level2_has_box = has_person_box
        self.send_alert_cb(
            OutboundAlert(
                level=2,
                kind=kind,
                reason=reason,
                image_path=img_path,
                buttons=[
                    ("Thêm ảnh (lọc data)", "add_dataset"),
                    ("Bỏ qua", "ignore"),
                    ("Bật loa", "siren_on"),
                    ("Tắt loa", "siren_off"),
                ],
            )
        )

    @staticmethod
    def _is_low_light(frame) -> bool:
        if frame is None:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) < LOW_LIGHT_LUMA

    def _read_vision(self, info):
        door_handle_covered = False
        near_door = False
        if self.get_vision_cb is None:
            person_present = bool(info["pir"]) if info is not None else False
            return person_present, person_present, False, None, door_handle_covered, near_door

        res = self.get_vision_cb()
        if len(res) >= 6:
            person_present, has_person_box, face_present, frame, door_handle_covered, near_door = res[:6]
        else:
            person_present, has_person_box, face_present, frame = res[:4]
        return (
            bool(person_present),
            bool(has_person_box),
            bool(face_present),
            frame,
            bool(door_handle_covered),
            bool(near_door),
        )

    def tick(self):
        now = time.monotonic()
        self._enforce_siren_state()
        info = self.vib.step_sample()

        person_present, has_person_box, face_present, frame, door_handle_covered, near_door = self._read_vision(info)
        if frame is not None:
            self.frames.push(now, frame)

        low_light = self._is_low_light(frame)

        # --- MỨC 3: Rung mạnh 1 phát là báo + bật còi luôn ---
        if info is not None and info["heavy_hit"] and (now - self._last_level3_t >= LEVEL3_COOLDOWN_S):
            self._last_level3_t = now
            self.set_siren(True, latch=True)
            img_path = self._save_snapshot(
                frame if frame is not None else self.frames.get_latest(),
                "lvl3_vib",
                caption="LEVEL 3 - VIBRATION",
            )
            self.send_alert_cb(
                OutboundAlert(
                    level=3,
                    kind="level3_vib",
                    reason=(
                        f"Rung mạnh mức 3 (p_sum={info['p_sum']}, s_sum={info['s_sum']}, "
                        f"rf_p2={info['p2']:.2f}, seq_p2={info['seq_p2']:.2f})"
                    ),
                    image_path=img_path,
                    buttons=[("Tắt loa", "siren_off")],
                )
            )
            return

        # --- VÙNG CỬA: che tay nắm hoặc đứng gần cánh cửa 30s -> báo còi + ảnh + Tắt loa ---
        door_trigger = False
        door_reason = ""
        if door_handle_covered:
            door_trigger = True
            door_reason = "Phát hiện che tay nắm cửa"
        elif near_door:
            if self._near_door_start_t is None:
                self._near_door_start_t = now
            elif (now - self._near_door_start_t) >= DOOR_HOLD_S:
                door_trigger = True
                door_reason = f"Đứng gần cánh cửa >= {int(DOOR_HOLD_S)}s"
        else:
            self._near_door_start_t = None

        if door_trigger and (now - self._last_door_alert_t >= DOOR_ALERT_COOLDOWN_S):
            self._last_door_alert_t = now
            self._near_door_start_t = None
            self.set_siren(True, latch=True)
            pre_frame = self.frames.get_before(now, SNAP_PRE_OFFSET_S)
            if pre_frame is None:
                pre_frame = frame if frame is not None else self.frames.get_latest()
            img_path = self._save_snapshot(pre_frame, "door_threat", caption="DOOR THREAT")
            self.send_alert_cb(
                OutboundAlert(
                    level=3,
                    kind="door_threat",
                    reason=door_reason,
                    image_path=img_path,
                    buttons=[("Tắt loa", "siren_off")],
                )
            )
            return

        # --- CHẾ ĐỘ THIẾU SÁNG: xác nhận có người trước cửa qua PIR + độ rung ---
        if low_light:
            pir_active = bool(info["pir"]) if info is not None else False
            vib_light = (
                info is not None
                and info["seq_smooth"] == 1
                and (info["p_sum"] >= 8 or info["s_sum"] >= 1)
            )

            if pir_active:
                if self._low_light_pir_start_t is None:
                    self._low_light_pir_start_t = now
                self._last_stranger_frame = (frame or self.frames.get_latest())
                if self._last_stranger_frame is not None:
                    self._last_stranger_frame = self._last_stranger_frame.copy()
            else:
                self._low_light_pir_start_t = None

            pir_confirmed = (
                self._low_light_pir_start_t is not None
                and (now - self._low_light_pir_start_t) >= LOW_LIGHT_PIR_HOLD_S
            )

            if (
                pir_confirmed
                and vib_light
                and (now - self._last_low_light_t >= LOW_LIGHT_COOLDOWN_S)
            ):
                self._last_low_light_t = now
                self._stranger_alerted = True
                self._absence_start_t = None
                self._send_level2(
                    now=now,
                    kind="level2_low_light",
                    reason=(
                        f"Thiếu sáng - có người trước cửa (PIR+rung: seq_p2={info['seq_p2']:.2f}, "
                        f"p_sum={info['p_sum']}, s_sum={info['s_sum']})"
                    ),
                    frame=frame,
                    has_person_box=False,
                )
            elif self._stranger_alerted and not pir_active:
                if self._absence_start_t is None:
                    self._absence_start_t = now
                elif (now - self._absence_start_t) >= DEPARTURE_NOTIFY_S:
                    left_frame = self._last_stranger_frame or self.frames.get_latest()
                    img_path = self._save_snapshot(left_frame, "stranger_left", caption="STRANGER LEFT (LOW LIGHT)")
                    self._stranger_alerted = False
                    self._absence_start_t = None
                    self._last_stranger_frame = None
                    self.send_alert_cb(
                        OutboundAlert(
                            level=2,
                            kind="stranger_left",
                            reason="Người lạ đã rời khỏi khu vực (~2 phút, thiếu sáng)",
                            image_path=img_path,
                            buttons=[],
                        )
                    )
            return

        # --- CHẾ ĐỘ ĐỦ SÁNG: check mặt <= 5s -> Mức 2 (> 60s) -> rời đi (120s) ---
        self._low_light_pir_start_t = None
        if person_present:
            self._absence_start_t = None
            self._person_last_seen_t = now
            if frame is not None:
                self._last_stranger_frame = frame.copy()
            if self._person_start_t is None:
                self._person_start_t = now

            if face_present and not self._known_person_active:
                if self._face_window_start_t is None:
                    self._face_window_start_t = now
                if self.face_check_cb is not None and frame is not None:
                    if self.face_check_cb(frame):
                        self._known_person_active = True
                        self._face_resolved_unknown = False
                        self._level2_sent = False
                        return
                if (now - self._face_window_start_t) >= FACE_CHECK_TIMEOUT_S:
                    self._face_resolved_unknown = True
            elif not face_present:
                self._face_window_start_t = None

            if self._known_person_active:
                return

            elapsed = now - self._person_start_t
            if (
                elapsed >= PERSON_HOLD_S
                and not self._level2_sent
                and (now - self._last_level2_t >= LEVEL2_COOLDOWN_S)
            ):
                self._level2_sent = True
                self._last_level2_t = now
                self._stranger_alerted = True
                tag = "không rõ mặt" if not self._face_resolved_unknown else "người lạ"
                self._send_level2(
                    now=now,
                    kind="level2_person",
                    reason=f"Phát hiện {tag} trong khung hình > {int(PERSON_HOLD_S)}s",
                    frame=frame,
                    has_person_box=has_person_box,
                )
        else:
            if self._person_start_t is not None and (now - self._person_last_seen_t > PERSON_GRACE_S):
                self._reset_person_session()

            if self._stranger_alerted:
                if self._absence_start_t is None:
                    self._absence_start_t = now
                elif (now - self._absence_start_t) >= DEPARTURE_NOTIFY_S:
                    left_frame = self._last_stranger_frame or self.frames.get_latest()
                    img_path = self._save_snapshot(left_frame, "stranger_left", caption="STRANGER LEFT")
                    self._stranger_alerted = False
                    self._absence_start_t = None
                    self._last_stranger_frame = None
                    self.send_alert_cb(
                        OutboundAlert(
                            level=2,
                            kind="stranger_left",
                            reason="Người lạ đã rời khỏi khu vực (~2 phút)",
                            image_path=img_path,
                            buttons=[],
                        )
                    )

    def close(self):
        self.set_siren(False, latch=False)
        self.vib.close()
