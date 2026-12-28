#!/usr/bin/env python3
import csv
import datetime as dt
import os
import re
import sys
import threading
import time
import RPi.GPIO as GPIO

SW420_PIN = 22          # Chân vật lý 15 (BCM 22)
PIR_PIN = 17            # Đổi đúng chân BCM đang cắm PIR HC-SR501
SAMPLE_DT = 0.1         # 10 Hz (0.1s / mẫu)
DURATION_S = 30.0       # 30 giây / phiên
OUT_DIR = "data/raw"

LABELS = {
    0: "no_shake",
    1: "light_shake",
    2: "heavy_shake",
}

_pulse_count = 0
_pulse_lock = threading.Lock()


def _on_vib_edge(channel: int) -> None:
    global _pulse_count
    with _pulse_lock:
        _pulse_count += 1


def safe_input(prompt: str) -> str:
    sys.stdout.write(prompt)
    sys.stdout.flush()
    raw = sys.stdin.buffer.readline()
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace").strip()


def sanitize_tag(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())
    return cleaned.strip("_") or "none"


def init_csv(filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    header = [
        "session_id",
        "sample_idx",
        "t_rel_s",
        "pir",
        "sw420",
        "vib_pulses",
        "label",
        "label_name",
        "note",
    ]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)


def main() -> None:
    global _pulse_count
    session_id = sanitize_tag(
        safe_input("Mã phiên (vd S01, S02, S03...): ")
    ).upper()
    label_raw = safe_input("Nhãn (0: Không rung, 1: Rung nhẹ, 2: Rung mạnh): ")
    note = sanitize_tag(safe_input("Ghi chú ngắn (vd idle / walk_by / tap): "))

    try:
        label = int(label_raw)
    except ValueError as exc:
        raise ValueError("Nhãn chỉ được là 0, 1 hoặc 2.") from exc

    if label not in LABELS:
        raise ValueError("Nhãn chỉ được là 0, 1 hoặc 2.")

    ts_str = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(
        OUT_DIR, f"{session_id}_lbl{label}_{LABELS[label]}_{ts_str}.csv"
    )
    init_csv(filepath)

    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SW420_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
    GPIO.setup(PIR_PIN, GPIO.IN)
    GPIO.add_event_detect(SW420_PIN, GPIO.RISING, callback=_on_vib_edge)

    print(f"Tạo file: {filepath}")
    print(f"Chuẩn bị ghi {session_id} | label={label} ({LABELS[label]}) trong {DURATION_S}s...")
    time.sleep(2.0)
    with _pulse_lock:
        _pulse_count = 0
    print("BẮT ĐẦU GHI (nhấn Ctrl+C để dừng sớm)...")

    rows = []
    t0 = time.monotonic()
    next_tick = t0
    sample_idx = 0
    dropped = 0

    try:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= DURATION_S:
                break

            if now > next_tick + SAMPLE_DT:
                dropped += 1

            with _pulse_lock:
                pulses = _pulse_count
                _pulse_count = 0

            pir_val = GPIO.input(PIR_PIN)
            sw_level = GPIO.input(SW420_PIN)
            sw_val = 1 if (pulses > 0 or sw_level == 1) else 0

            rows.append([
                session_id,
                sample_idx,
                round(elapsed, 3),
                pir_val,
                sw_val,
                pulses,
                label,
                LABELS[label],
                note,
            ])
            sample_idx += 1
            next_tick += SAMPLE_DT
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("\nĐã dừng sớm.")
    finally:
        GPIO.remove_event_detect(SW420_PIN)
        GPIO.cleanup()

    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    n = len(rows)
    pir_rate = sum(r[3] for r in rows) / n if n else 0.0
    sw_rate = sum(r[4] for r in rows) / n if n else 0.0
    total_pulses = sum(r[5] for r in rows)
    print(f"Xong! Đã ghi {n} dòng | Nhịp trễ: {dropped}")
    print(f"Tỷ lệ PIR=1: {pir_rate:.2f} | Tỷ lệ SW420=1: {sw_rate:.2f} | Tổng xung rung: {total_pulses}")


if __name__ == "__main__":
    main()
