#!/usr/bin/env python3
import glob
import os
import re
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
WIN_LEN = 20      # 2.0s @ 10Hz
STRIDE = 5        # 0.5s @ 10Hz

EXPECTED_COLS = [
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


def parse_meta_from_name(path: str):
    base = os.path.basename(path)
    m = re.match(r"^(S\d+)_lbl([012])_([a-zA-Z0-9_-]+)_\d{8}_\d{6}\.csv$", base)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), m.group(3)


def load_all_raw(raw_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Không tìm thấy CSV trong {raw_dir}")

    dfs = []
    for path in files:
        df = pd.read_csv(path)
        sid_f, lbl_f, lbl_name_f = parse_meta_from_name(path)

        if "vib_pulses" not in df.columns:
            df["vib_pulses"] = 0
        if "session_id" not in df.columns and sid_f is not None:
            df["session_id"] = sid_f
        if "label" not in df.columns and lbl_f is not None:
            df["label"] = lbl_f
        if "label_name" not in df.columns and lbl_name_f is not None:
            df["label_name"] = lbl_name_f
        if "note" not in df.columns:
            df["note"] = "none"
        if "sample_idx" not in df.columns:
            df["sample_idx"] = np.arange(len(df))
        if "t_rel_s" not in df.columns:
            df["t_rel_s"] = np.arange(len(df)) * 0.1

        df["session_id"] = df["session_id"].astype(str).str.upper()
        df["label"] = df["label"].astype(int)
        df["pir"] = pd.to_numeric(df["pir"], errors="coerce").fillna(0).astype(int)
        df["sw420"] = pd.to_numeric(df["sw420"], errors="coerce").fillna(0).astype(int)
        df["vib_pulses"] = pd.to_numeric(df["vib_pulses"], errors="coerce").fillna(0).astype(int)
        df["source_file"] = os.path.basename(path)
        df["group_id"] = df.apply(lambda r: f"lbl{r['label']}_{r['session_id']}", axis=1)

        dfs.append(df[["group_id"] + EXPECTED_COLS + ["source_file"]])

    return pd.concat(dfs, ignore_index=True)


def extract_window_features(seg: pd.DataFrame) -> dict:
    pir = seg["pir"].to_numpy(dtype=float)
    sw = seg["sw420"].to_numpy(dtype=float)
    pulses = seg["vib_pulses"].to_numpy(dtype=float)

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

    return {
        "pir_mean": float(pir.mean()),
        "pir_max": float(pir.max()),
        "pir_x_pulse": float((pir * pulses).mean()),
        "sw_rate": float(sw.mean()),
        "sw_sum": sw_sum,
        "sw_transitions": float(np.abs(np.diff(sw)).sum()) if len(sw) > 1 else 0.0,
        "sw_max_run": float(max(runs)) if runs else 0.0,
        "active_ratio": float(active.mean()),
        "pulse_sum": pulse_sum,
        "pulse_mean": float(pulses.mean()),
        "pulse_max": float(pulses.max()),
        "pulse_std": float(pulses.std()),
        "pulse_p90": float(np.percentile(pulses, 90)),
        "pulse_p95": float(np.percentile(pulses, 95)),
        "pulse_iqr": float(q75 - q25),
        "pulse_per_sw": float(pulse_sum / (sw_sum + 1e-6)),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    merged = load_all_raw(RAW_DIR)
    merged.to_csv(os.path.join(OUT_DIR, "merged_raw.csv"), index=False)

    feat_rows, seq_x, seq_y, seq_groups = [], [], [], []
    for gid, gdf in merged.groupby("group_id", sort=False):
        gdf = gdf.sort_values("sample_idx").reset_index(drop=True)
        for start in range(0, len(gdf) - WIN_LEN + 1, STRIDE):
            seg = gdf.iloc[start : start + WIN_LEN]
            if seg["label"].nunique() != 1:
                continue
            lbl = int(seg["label"].iloc[0])

            row = extract_window_features(seg)
            row.update({
                "group_id": gid,
                "session_id": seg["session_id"].iloc[0],
                "note": seg["note"].iloc[0],
                "start_idx": int(seg["sample_idx"].iloc[0]),
                "label": lbl,
            })
            feat_rows.append(row)

            seq_x.append(np.column_stack([
                seg["pir"].to_numpy(dtype=np.float32),
                seg["sw420"].to_numpy(dtype=np.float32),
                np.log1p(seg["vib_pulses"].to_numpy(dtype=np.float32)),
            ]))
            seq_y.append(lbl)
            seq_groups.append(gid)

    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(os.path.join(OUT_DIR, "windows_features.csv"), index=False)
    np.savez(
        os.path.join(OUT_DIR, "windows_seq.npz"),
        X=np.array(seq_x, dtype=np.float32),
        y=np.array(seq_y, dtype=np.int64),
        groups=np.array(seq_groups),
    )

    print(f"Tổng cửa sổ: {len(feat_df)} (WIN_LEN={WIN_LEN}, STRIDE={STRIDE})")
    print("Phân bố theo nhãn:", feat_df["label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
