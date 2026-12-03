"""Level 1 frame set: frames at 0 s and 5 s of N random Frigate segments in the window."""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import pandas as pd
from common import ROOT
from common import list_segments
from common import segment_time

N_SEGMENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
OFFSETS_S = (0.0, 5.0)
OUT = ROOT / "frames"


def grab(seg_idx_path):
    idx, path = seg_idx_path
    rows = []
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    for off in OFFSETS_S:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(off * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        fid = f"{idx:05d}_{int(off)}"
        cv2.imwrite(str(OUT / f"{fid}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows.append(
            {
                "frame_id": fid,
                "segment": str(path),
                "offset_s": off,
                "ts": segment_time(path).timestamp() + off,
                "luma": float(gray.mean()),
                "h": frame.shape[0],
                "w": frame.shape[1],
            }
        )
    cap.release()
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    segs = list_segments()
    random.Random(20261203).shuffle(segs)
    picked = sorted(segs[:N_SEGMENTS])
    with ProcessPoolExecutor(16) as ex:
        rows = [r for rs in ex.map(grab, enumerate(picked), chunksize=8) for r in rs]
    df = pd.DataFrame(rows)
    # Night: by luminance (the camera switches to IR/greyscale at night)
    df["night"] = df["luma"] < df["luma"].quantile(0.5) * 0.6
    df.to_parquet(ROOT / "frames.parquet")
    print(json.dumps({"frames": len(df), "night": int(df.night.sum()), "segments": len(picked)}))
