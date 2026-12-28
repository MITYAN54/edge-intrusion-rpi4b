#!/usr/bin/env python3
from collections import deque
import joblib
import numpy as np

from vibration_monitor import VibrationMonitor


class DualVibrationMonitor:
    def __init__(
        self,
        rf_model_path="/home/piwa/sensor_seq/vib_detector.joblib",
        seq_model_path="/home/piwa/sensor_seq/vib_seq_detector.joblib",
        setup_gpio=True,
    ):
        self.rf_mon = VibrationMonitor(model_path=rf_model_path, setup_gpio=setup_gpio)
        seq_bundle = joblib.load(seq_model_path)
        self.seq_clf = seq_bundle["model"]
        self.win_len = int(seq_bundle.get("win_len", 20))
        self._seq_votes = deque(maxlen=5)

    def step_sample(self):
        info = self.rf_mon.step_sample()
        if info is None:
            return None

        raw_buf = list(self.rf_mon._buf)
        if len(raw_buf) == self.win_len:
            arr = np.array(raw_buf, dtype=np.float32)
            seq_x = np.column_stack([
                arr[:, 0],
                arr[:, 1],
                np.log1p(np.maximum(arr[:, 2], 0.0)),
            ]).reshape(1, -1)

            seq_proba = self.seq_clf.predict_proba(seq_x)[0]
            classes = list(self.seq_clf.classes_)
            seq_p2 = float(seq_proba[classes.index(2)]) if 2 in classes else 0.0
            seq_raw = int(self.seq_clf.predict(seq_x)[0])

            if info["p_sum"] == 0 and info["s_sum"] == 0:
                seq_raw = 0
                seq_p2 = 0.0

            self._seq_votes.append(seq_raw)
            vals, counts = np.unique(list(self._seq_votes), return_counts=True)
            seq_smooth = int(vals[np.argmax(counts)])
        else:
            seq_p2 = 0.0
            seq_raw = info["raw"]
            seq_smooth = info["smooth"]

        heavy_hit = (
            info["event"] == "ALERT_HEAVY"
            or info["p_sum"] >= 60
            or info["s_sum"] >= 2
            or info["p2"] >= 0.75
            or seq_p2 >= 0.75
        )

        info["seq_p2"] = seq_p2
        info["seq_raw"] = seq_raw
        info["seq_smooth"] = seq_smooth
        info["heavy_hit"] = heavy_hit
        return info

    def close(self):
        self.rf_mon.close()
