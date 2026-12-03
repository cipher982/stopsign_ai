"""Shared paths, geometry and helpers for the stopsign detector eval."""

from __future__ import annotations

import os
from datetime import datetime
from datetime import timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get("EVAL_ROOT", "/scratch/agents/stopsign-eval"))
REC = Path(os.environ.get("FRIGATE_REC", "/mnt/storage/frigate/recordings"))
CAMERA = "tapo_c120"
WINDOW_START = datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc)  # camera re-aimed 2026-12-02
CONFIG_PATH = ROOT / "config.yaml"  # copy of the live /app/config/config.yaml

# Production vehicle_classes (COCO ids): bicycle, car, motorcycle, bus, train, truck
VEHICLE_CLASSES = [1, 2, 3, 5, 6, 7]
AOI_PAD = 300
FRAME_W, FRAME_H = 2560, 1440


def load_geometry() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())["stopsign_detection"]
    zone = np.array(cfg["stop_zone"], dtype=np.float32)
    pre = np.array(cfg["pre_stop_line"], dtype=np.float32)
    cap = np.array(cfg["capture_line"], dtype=np.float32)
    pts = np.vstack([zone, pre, cap])
    x0, y0 = pts.min(0) - AOI_PAD
    x1, y1 = pts.max(0) + AOI_PAD
    aoi = (max(0, int(x0)), max(0, int(y0)), min(FRAME_W, int(x1)), min(FRAME_H, int(y1)))
    return {"stop_zone": zone, "pre_stop_line": pre, "capture_line": cap, "aoi": aoi, "raw": cfg}


def segment_time(path: Path) -> datetime:
    """recordings/<YYYY-MM-DD>/<HH>/<cam>/<MM.SS>.mp4 (UTC) -> start time."""
    mm, ss = path.stem.split(".")
    day = path.parent.parent.parent.name
    hh = path.parent.parent.name
    return datetime.strptime(f"{day} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def list_segments() -> list[Path]:
    segs = []
    for day in sorted(REC.iterdir()):
        for hour in sorted(day.iterdir()):
            cam = hour / CAMERA
            if not cam.is_dir():
                continue
            for f in sorted(cam.glob("*.mp4")):
                try:
                    if segment_time(f) >= WINDOW_START:
                        segs.append(f)
                except ValueError:
                    continue
    return segs


def center_in_aoi(xyxy: np.ndarray, aoi) -> np.ndarray:
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
    cy = (xyxy[:, 1] + xyxy[:, 3]) / 2
    x0, y0, x1, y1 = aoi
    return (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
