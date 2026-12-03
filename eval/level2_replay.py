"""Replay cached clip detections through production's ByteTrack + CarTracker + StopDetector.

Runs inside the stopsign repo's own environment so the tracking and stop logic is exactly what ships.
Every candidate gets the same 15 fps frame schedule; only the detections differ.
Database writes and image saves are stubbed; completed passes are collected instead.

Usage: level2_replay.py <eval_root> <stopsign_config.yaml> [candidate ...]
Output: <eval_root>/level2_passes.parquet
"""

import logging
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import supervision as sv

import stopsign.tracking as tracking
from stopsign.config import Config
from stopsign.onnx_detector import DetectionBox
from stopsign.tracking import CarTracker
from stopsign.tracking import StopDetector

logging.disable(logging.WARNING)
SCALE = 0.75  # production video_processing.scale, crop 0
CONF = 0.25  # production detector conf_thresh
REPLAY_HZ = float(os.getenv("REPLAY_HZ", "15"))  # detector rate to simulate (frames are 15 fps)
VEHICLE_CLASSES_COCO = {1, 2, 3, 5, 6, 7}
RFDETR_TO_COCO = {2: 1, 3: 2, 4: 3, 6: 5, 7: 6, 8: 7}


class FakeAnalyzer:
    raw_width, raw_height = 2560, 1440

    def __init__(self):
        self.detection_times = []

    def detections_between(self, start_ts, end_ts):
        return sum(1 for t in self.detection_times if start_ts <= t <= end_ts)

    def raw_to_processing_coordinates(self, x, y):
        return x * SCALE, y * SCALE

    def get_coordinate_info(self):
        return None

    def get_model_snapshot(self):
        return {}

    def increment_exception_counter(self, *a, **k):
        pass


def verdict(p):
    """Same gate as Database.get_pass_stop_scores (stopsign/database.py); keep in step."""
    tiz = p.get("time_in_zone") or 0.0
    min_spd = p.get("min_speed") if p.get("min_speed") is not None else 999.0
    stop_dur = p.get("stop_duration") or 0.0
    if tiz >= 2.0 and stop_dur >= 1.2 and min_spd < 12.0:
        decel, quality, entry = p.get("decel_score"), p.get("track_quality"), p.get("entry_speed")
        ok = (
            (decel is None or decel <= 0.05)
            and (entry is None or entry >= 10.0)
            and (quality is None or quality >= 0.35)
        )
        return "Full Stop" if ok else "Rolling Stop"
    return "Rolling Stop" if tiz >= 1.5 else "No Stop"


def replay(dets, frames, config):
    passes = []
    tracking.enqueue_pass = lambda payload: passes.append(payload) or f"k{len(passes)}"
    tracking.save_vehicle_image = lambda **kw: "local://stub.jpg"
    frame = np.zeros((1080, 1920, 3), np.uint8)
    by_clip = {k: v for k, v in dets.groupby("clip_id")}
    out = []
    for clip_id, fr in frames.groupby("clip_id"):
        db = MagicMock()
        tracker = CarTracker(config, db)
        detector = StopDetector(config, db)
        analyzer = FakeAnalyzer()
        detector.set_video_analyzer(analyzer)
        bytetrack = sv.ByteTrack(
            track_activation_threshold=0.5, lost_track_buffer=30, minimum_matching_threshold=0.8, frame_rate=15
        )
        cd = by_clip.get(clip_id)
        per_frame = {k: v for k, v in cd.groupby("frame_idx")} if cd is not None else {}
        start = len(passes)
        last_kept = -1e18
        for f in fr.sort_values("frame_idx").itertuples():
            # REPLAY_HZ below 15 keeps only the frames a slower detector would reach.
            if REPLAY_HZ < 15 and float(f.ts) - last_kept < 1.0 / REPLAY_HZ - 1e-3:
                continue
            last_kept = float(f.ts)
            analyzer.detection_times.append(last_kept)
            d = per_frame.get(f.frame_idx)
            boxes = []
            if d is not None and len(d):
                xyxy = d[["x1", "y1", "x2", "y2"]].to_numpy(np.float32) * SCALE
                sd = sv.Detections(xyxy=xyxy, confidence=d.conf.to_numpy(np.float32), class_id=d.cls.to_numpy(int))
                sd = bytetrack.update_with_detections(sd)
                for i in range(len(sd)):
                    x1, y1, x2, y2 = sd.xyxy[i]
                    w, h = x2 - x1, y2 - y1
                    boxes.append(
                        DetectionBox(
                            int(sd.tracker_id[i]),
                            np.array([x1 + w / 2, y1 + h / 2, w, h], np.float32),
                            np.array([x1, y1, x2, y2], np.float32),
                            int(sd.class_id[i]),
                        )
                    )
            ts = float(f.ts)
            tracker.update_cars(boxes, ts, frame)
            current = tracker.current_frame_car_ids
            for car in tracker.get_cars().values():
                if car.id in current and (not car.state.motion.is_parked or car.state.zone.in_zone):
                    detector.update_car_stop_status(car, ts, frame, tracker.prev_timestamps.get(car.id, 0.0))
            for car in tracker.get_cars().values():
                if car.id in current and car.state.motion.is_parked:
                    detector.capture_if_approaching(car, ts, frame)
        for p in passes[start:]:
            out.append(
                {
                    "clip_id": clip_id,
                    "exit_ts": p.get("exit_time") or p.get("timestamp"),
                    "entry_ts": p.get("entry_time"),
                    "time_in_zone": p.get("time_in_zone"),
                    "min_speed": p.get("min_speed"),
                    "stop_duration": p.get("stop_duration"),
                    "entry_speed": p.get("entry_speed"),
                    "decel_score": p.get("decel_score"),
                    "track_quality": p.get("track_quality"),
                    "verdict": verdict(p),
                }
            )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    config = Config(sys.argv[2])
    frames = pd.read_parquet(root / "l2frames.parquet")
    names = sys.argv[3:] or sorted(p.stem for p in (root / "l2dets").glob("*.parquet"))
    rows = []
    for name in names:
        d = pd.read_parquet(root / "l2dets" / f"{name}.parquet")
        d = d[d.conf >= CONF].copy()
        if name.startswith("rfdetr"):
            d["cls"] = d.cls.map(RFDETR_TO_COCO)
        res = replay(d, frames, config)
        for r in res:
            r["candidate"] = name if REPLAY_HZ == 15 else f"{name}@{REPLAY_HZ:g}hz"
        rows += res
        print(f"{name}: {len(res)} passes", flush=True)
    pd.DataFrame(rows).to_parquet(root / os.getenv("REPLAY_OUT", "level2_passes.parquet"))
