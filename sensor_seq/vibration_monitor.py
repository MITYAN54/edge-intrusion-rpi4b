#!/usr/bin/env python3
import time
import warnings
from collections import deque
import joblib
import numpy as np
import RPi.GPIO as GPIO

warnings.filterwarnings("ignore", category=UserWarning)


class VibrationMonitor:
    def __init__(
        self,
        model_path="/home/piwa/sensor_seq/vib_detector.joblib",
        pir_pin=17,
        sw420_pin=22,
        win_len=20,
        stride=5,
        vote_n=5,
        p2_enter=0.55,
        p2_hold=0.42,
        pulse_heavy_min=60,
        pulse_light_min=8,
        cooldown_s=3.0,
        setup_gpio=True,
    ):
        bundle = joblib.load(model_path)
        self.clf = bundle["model"]
        self.pir_pin = pir_pin
        self.sw420_pin = sw420_pin
        self.win_len = win_len
        self.stride = stride
        self.p2_enter = p2_enter
        self.p2_hold = p2_hold
        self.pulse_heavy_min = pulse_heavy_min
        self.pulse_light_min = pulse_light_min
        self.cooldown_s = cooldown_s

        self._pulse_count = 0
        self._buf = deque(maxlen=win_len)
        self._votes = deque(maxlen=vote_n)
        self._step = 0
        self._state = 0
        self._last_event_t = 0.0
        self._gpio_ready = False

        if setup_gpio:
            self.start_gpio()

    def _on_pulse(self, channel):
        self._pulse_count += 1

    def start_gpio(self):
        if self._gpio_ready:
            return
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(self.pir_pin, GPIO.IN)
        GPIO.setup(self.sw420_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        GPIO.add_event_detect(self.sw420_pin, GPIO.RISING, callback=self._on_pulse)
        self._gpio_ready = True

    def _extract_vector(self):
        arr = np.array(self._buf, dtype=float)
        pir = arr[:, 0]
        sw = arr[:, 1]
        pulses = arr[:, 2]

        runs, cur = [], 0
        for v in sw:
            if v > 0:
                cur += 1
            elif cur > 0:
                runs.append(cur)
                cur = 0
        if cur > 0:
            runs.append(cur)

        active = (pulses > 0).astype(float)
        sw_sum = float(sw.sum())
        pulse_sum = float(pulses.sum())
        q75, q25 = np.percentile(pulses, [75, 25])

        vec = np.array([[
            float(pir.mean()),
            float(pir.max()),
            float((pir * pulses).mean()),
            float(sw.mean()),
            sw_sum,
            float(np.abs(np.diff(sw)).sum()) if len(sw) > 1 else 0.0,
            float(max(runs)) if runs else 0.0,
            float(active.mean()),
            pulse_sum,
            float(pulses.mean()),
            float(pulses.max()),
            float(pulses.std()),
            float(np.percentile(pulses, 90)),
            float(np.percentile(pulses, 95)),
            float(q75 - q25),
            float(pulse_sum / (sw_sum + 1e-6)),
        ]], dtype=float)
        return vec, pulse_sum, sw_sum

    def step_sample(self):
        """Gọi mỗi 0.1s. Trả về dict khi đủ stride cửa sổ, ngược lại None."""
        pir_val = int(GPIO.input(self.pir_pin))
        sw_val = int(GPIO.input(self.sw420_pin))
        pulses_val = self._pulse_count
        self._pulse_count = 0

        self._buf.append((pir_val, sw_val, pulses_val))
        self._step += 1

        if len(self._buf) < self.win_len or self._step % self.stride != 0:
            return None

        vec, p_sum, s_sum = self._extract_vector()
        if p_sum == 0 and s_sum == 0:
            raw_pred = 0
            p2 = 0.0
        else:
            proba = self.clf.predict_proba(vec)[0]
            classes = list(self.clf.classes_)
            p2 = float(proba[classes.index(2)]) if 2 in classes else 0.0
            raw_pred = int(self.clf.predict(vec)[0])
            if p_sum >= self.pulse_heavy_min and p2 >= 0.45:
                raw_pred = 2
            elif raw_pred == 2 and p2 < self.p2_enter:
                raw_pred = 1
            elif self._state == 2 and p2 >= self.p2_hold:
                raw_pred = 2

        self._votes.append(raw_pred)
        vals, counts = np.unique(list(self._votes), return_counts=True)
        smooth_pred = int(vals[np.argmax(counts)])

        now = time.monotonic()
        event = None
        if smooth_pred == 2 and (self._state != 2 or now - self._last_event_t >= self.cooldown_s):
            event = "ALERT_HEAVY"
            self._last_event_t = now
        elif (
            smooth_pred == 1
            and self._state == 0
            and p2 < self.p2_enter
            and (p_sum >= self.pulse_light_min or s_sum >= 1)
            and (now - self._last_event_t >= self.cooldown_s)
        ):
            event = "LOG_LIGHT"
            self._last_event_t = now

        self._state = smooth_pred
        return {
            "pir": pir_val,
            "sw420": sw_val,
            "raw": raw_pred,
            "p2": p2,
            "smooth": smooth_pred,
            "p_sum": int(p_sum),
            "s_sum": int(s_sum),
            "event": event,
        }

    def close(self):
        if self._gpio_ready:
            GPIO.cleanup()
            self._gpio_ready = False
