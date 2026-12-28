from collections import deque
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch
from train_mobilenetv3_seq import MobileNetV3SeqClassifier

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class Level3Fusion:
    def __init__(
        self,
        pt_path: str = "/home/piwa/datn/baseline_mobilenetv3.pt",
        vib_path: str = "/home/piwa/vib_detector.joblib",
        seq_len: int = 6,
        seq_interval_sec: float = 0.8,
        door_dwell_req_sec: float = 30.0,
        seq_prob_thresh: float = 0.65,
        vib_prob_thresh: float = 0.45,
    ):
        self.seq_len = seq_len
        self.seq_interval_sec = seq_interval_sec
        self.door_dwell_req_sec = door_dwell_req_sec
        self.seq_prob_thresh = seq_prob_thresh
        self.vib_prob_thresh = vib_prob_thresh

        self.buf = deque(maxlen=seq_len)
        self.last_push_ts = 0.0
        self.last_infer_ts = 0.0
        self.last_seq_label = None
        self.last_seq_prob = 0.0
        self.dwell_sec = 0.0
        self.last_dwell_ts = None

        self.classes = []
        self.tamper_indices = set()
        self.seq_model = None
        self._load_seq_model(pt_path)

        self.vib_model = None
        self.vib_features = None
        self.vib_thresh = vib_prob_thresh
        self._load_vib_model(vib_path)

    def _load_seq_model(self, pt_path: str) -> None:
        p = Path(pt_path)
        if not p.exists():
            return
        ckpt = torch.load(str(p), map_location="cpu")
        if isinstance(ckpt, dict):
            raw_classes = ckpt.get("classes") or []
            self.classes = [str(c) for c in raw_classes]
            num_classes = len(self.classes) if self.classes else 4
            model = MobileNetV3SeqClassifier(
                num_classes=num_classes, hidden_size=128, freeze_backbone=True
            )
            state = ckpt.get("model", ckpt)
            model.load_state_dict(state, strict=False)
            model.eval()
            self.seq_model = model
            for idx, name in enumerate(self.classes):
                low = name.lower()
                if low in ("lv3", "level3", "3") or any(
                    k in low
                    for k in ("tamper", "break", "force", "handle", "lock", "door", "loiter", "susp")
                ):
                    self.tamper_indices.add(idx)

    def _load_vib_model(self, vib_path: str) -> None:
        p = Path(vib_path)
        if not p.exists():
            return
        obj = joblib.load(str(p))
        if isinstance(obj, dict):
            self.vib_model = (
                obj.get("model") or obj.get("clf") or obj.get("estimator") or obj.get("pipeline")
            )
            cols = obj.get("features") or obj.get("feature_cols") or obj.get("feature_names")
            if cols:
                self.vib_features = list(cols)
            if obj.get("threshold") is not None:
                self.vib_thresh = float(obj["threshold"])
        else:
            self.vib_model = obj
        if self.vib_features is None and hasattr(self.vib_model, "feature_names_in_"):
            self.vib_features = list(self.vib_model.feature_names_in_)

    def predict_vibration(self, feature_map: dict | None) -> tuple[bool, float]:
        if self.vib_model is None or not feature_map:
            return False, 0.0
        try:
            cols = self.vib_features or sorted(feature_map.keys())
            x = np.array([[float(feature_map.get(c, 0.0)) for c in cols]], dtype=np.float32)
            if hasattr(self.vib_model, "predict_proba"):
                proba = float(self.vib_model.predict_proba(x)[0][-1])
                return proba >= self.vib_thresh, proba
            pred = int(self.vib_model.predict(x)[0])
            return pred > 0, float(pred > 0)
        except Exception:
            return False, 0.0

    def step_seq_model(self, frame_bgr: np.ndarray, now_ts: float) -> tuple[str | None, float]:
        if self.seq_model is None or frame_bgr is None or frame_bgr.size == 0:
            return None, 0.0
        if now_ts - self.last_push_ts >= self.seq_interval_sec:
            self.last_push_ts = now_ts
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            chw = np.transpose(resized, (2, 0, 1))
            norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
            self.buf.append(norm)

        if len(self.buf) == self.seq_len and (
            now_ts - self.last_infer_ts >= max(0.8, self.seq_interval_sec)
        ):
            self.last_infer_ts = now_ts
            x = torch.from_numpy(np.stack(self.buf, axis=0)).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(self.seq_model(x), dim=-1).squeeze(0).cpu().numpy()
            idx = int(np.argmax(probs))
            prob = float(probs[idx])
            label = self.classes[idx] if idx < len(self.classes) else str(idx)
            self.last_seq_label = label
            self.last_seq_prob = prob
        return self.last_seq_label, self.last_seq_prob

    def evaluate(
        self,
        now_ts: float,
        frame_bgr: np.ndarray,
        pir_active: bool,
        door_motion_active: bool,
        vib_features: dict | None = None,
    ) -> tuple[bool, str, float]:
        if isinstance(vib_features, dict) and "active" in vib_features and "proba" in vib_features:
            vib_hit = bool(vib_features.get("active"))
            vib_score = float(vib_features.get("proba", 0.0))
        else:
            vib_hit, vib_score = self.predict_vibration(vib_features)
        if vib_hit:
            return True, "vib_detector_tamper", vib_score

        seq_label, seq_prob = self.step_seq_model(frame_bgr, now_ts)
        seq_hit = False
        if seq_label is not None and seq_prob >= self.seq_prob_thresh:
            if self.tamper_indices:
                seq_hit = any(
                    idx < len(self.classes) and self.classes[idx] == seq_label
                    for idx in self.tamper_indices
                )
            else:
                seq_hit = seq_label != "0" and "normal" not in seq_label.lower()

        dt = 0.0 if self.last_dwell_ts is None else max(0.0, min(now_ts - self.last_dwell_ts, 3.0))
        self.last_dwell_ts = now_ts

        active_door = door_motion_active and (pir_active or seq_hit)
        if active_door:
            weight = 1.5 if seq_hit else 1.0
            self.dwell_sec += dt * weight
        else:
            self.dwell_sec = max(0.0, self.dwell_sec - dt * 2.0)

        if self.dwell_sec >= self.door_dwell_req_sec:
            self.dwell_sec = 0.0
            reason = "seq_pir_door_30s" if seq_hit else "pir_door_30s"
            return True, reason, max(seq_prob, 1.0 if pir_active else 0.0)

        return False, "ok", max(vib_score, seq_prob)
