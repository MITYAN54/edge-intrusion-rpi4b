from dataclasses import dataclass
from datetime import datetime

LOITER_SEC = 30.0
DEPART_GRACE_SEC = 60.0

def fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

@dataclass
class Evidence:
    ts: float
    frame: object
    kind: str

class StrangerLoiterTracker:
    def __init__(self, loiter_sec: float = LOITER_SEC, depart_grace_sec: float = DEPART_GRACE_SEC):
        self.loiter_sec = loiter_sec
        self.depart_grace_sec = depart_grace_sec
        self.state = "IDLE"
        self.first_seen_ts = None
        self.last_frame = None
        self.last_kind = "person_or_pir"
        self.departed_since = None

    def reset_to_idle(self):
        self.state = "IDLE"
        self.first_seen_ts = None
        self.last_frame = None
        self.last_kind = "person_or_pir"
        self.departed_since = None

    def update(self, now: float, matched_user, has_unknown_face: bool, has_person_or_pir: bool, get_frame_fn):
        if matched_user:
            self.reset_to_idle()
            return None

        stranger_present = bool(has_unknown_face or has_person_or_pir)
        kind = "unknown_face" if has_unknown_face else "person_or_pir"

        if stranger_present:
            self.departed_since = None
            self.last_kind = kind

            if self.state == "IDLE":
                self.state = "DETECTING"
                self.first_seen_ts = now
                self.last_frame = get_frame_fn()
                return None

            if self.state == "DETECTING":
                self.last_frame = get_frame_fn()
                if now - self.first_seen_ts >= self.loiter_sec:
                    snap_ts = now
                    frame = self.last_frame if self.last_frame is not None else get_frame_fn()
                    self.state = "ALERTED_L2"
                    label = "mặt lạ" if kind == "unknown_face" else "người lạ"
                    return {
                        "type": "LEVEL2_LOITER",
                        "evidence": Evidence(ts=snap_ts, frame=frame, kind=kind),
                        "text": f"⚠️ Cảnh báo mức 2: Có {label} lảng vảng ({fmt_ts(snap_ts)})",
                    }
                return None

            self.last_frame = get_frame_fn()
            return None

        if self.state == "DETECTING":
            self.reset_to_idle()
            return None

        if self.state == "ALERTED_L2":
            if self.departed_since is None:
                self.departed_since = now
                return None
            if now - self.departed_since >= self.depart_grace_sec:
                snap_ts = now
                frame = get_frame_fn() if get_frame_fn() is not None else self.last_frame
                out = {
                    "type": "LEVEL2_DEPARTED",
                    "evidence": Evidence(ts=snap_ts, frame=frame, kind=self.last_kind),
                    "text": f"✅ Người lạ đã rời đi ({fmt_ts(snap_ts)})",
                }
                self.reset_to_idle()
                return out

        return None
