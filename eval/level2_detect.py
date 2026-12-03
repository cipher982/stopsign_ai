"""Decode each Level 2 clip once at 15 fps and run several detectors on every frame (GPU).

Usage: level2_detect.py --device 0 model@config [model@config ...]
Output: l2dets/<model>__<config>.parquet: clip_id, frame_idx, ts, x1, y1, x2, y2 (full-frame px), conf, cls.
"""

import argparse
import time

import cv2
import numpy as np
import pandas as pd
from common import ROOT
from common import VEHICLE_CLASSES
from common import list_segments
from common import load_geometry
from common import segment_time

FPS = 15.0
BATCH = 16
RFDETR_VEHICLE_IDS = [2, 3, 4, 6, 7, 8]


def clip_frames(t0, t1, segs):
    """Yield (ts, frame) at FPS between t0 and t1 from the recorded segments."""
    next_t = t0
    for start, path in segs:
        if start + 10.0 < t0 or start > t1:
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            ts = start + i / fps
            i += 1
            if ts < next_t or ts > t1:
                continue
            ok, frame = cap.retrieve()
            if ok:
                yield ts, frame
                next_t += 1.0 / FPS
                while next_t <= ts:
                    next_t += 1.0 / FPS
        cap.release()


class Runner:
    def __init__(self, spec, device, aoi):
        self.spec = spec
        self.model_name, self.cfg = spec.split("@", 1)
        self.roi = self.cfg.startswith("roi")
        size = self.cfg.split("@")[-1] if "@" in self.cfg else self.cfg
        self.aoi = aoi
        self.rows = []
        if self.model_name.startswith("rfdetr"):
            import rfdetr

            cls = {
                "nano": rfdetr.RFDETRNano,
                "small": rfdetr.RFDETRSmall,
                "medium": rfdetr.RFDETRMedium,
                "large": rfdetr.RFDETRLarge,
            }[self.model_name.split("-")[1]]
            self.m = cls(device=f"cuda:{device}")
            self.kw = {"shape": tuple(int(v) for v in size.split("x"))} if "x" in size else {}
            self.kind = "detr"
        else:
            from ultralytics import YOLO

            self.m = YOLO(f"{self.model_name}.pt")
            self.imgsz = [int(v) for v in size.split("x")] if "x" in size else int(size)
            self.device = device
            self.kind = "yolo"

    def run(self, keys, imgs):
        x0, y0, x1, y1 = self.aoi
        src = [im[y0:y1, x0:x1] for im in imgs] if self.roi else imgs
        ox, oy = (x0, y0) if self.roi else (0, 0)
        if self.kind == "yolo":
            res = self.m.predict(
                src,
                imgsz=self.imgsz,
                conf=0.05,
                iou=0.7,
                agnostic_nms=True,
                classes=VEHICLE_CLASSES,
                device=self.device,
                verbose=False,
            )
            for k, r in zip(keys, res):
                for xyxy, c, cl in zip(
                    r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
                ):
                    self.rows.append((*k, xyxy[0] + ox, xyxy[1] + oy, xyxy[2] + ox, xyxy[3] + oy, float(c), int(cl)))
        else:
            dets = self.m.predict([cv2.cvtColor(s, cv2.COLOR_BGR2RGB) for s in src], threshold=0.05, **self.kw)
            dets = dets if isinstance(dets, list) else [dets]
            for k, d in zip(keys, dets):
                d = d[np.isin(d.class_id, RFDETR_VEHICLE_IDS)].with_nms(threshold=0.7, class_agnostic=True)
                for xyxy, c, cl in zip(d.xyxy, d.confidence, d.class_id):
                    self.rows.append((*k, xyxy[0] + ox, xyxy[1] + oy, xyxy[2] + ox, xyxy[3] + oy, float(c), int(cl)))

    def save(self):
        out = pd.DataFrame(self.rows, columns=["clip_id", "frame_idx", "ts", "x1", "y1", "x2", "y2", "conf", "cls"])
        (ROOT / "l2dets").mkdir(exist_ok=True)
        out.to_parquet(ROOT / "l2dets" / f"{self.model_name}__{self.cfg}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args()
    geo = load_geometry()
    clips = pd.read_parquet(ROOT / "clips.parquet")
    segs = sorted((segment_time(p).timestamp(), p) for p in list_segments())
    runners = [Runner(s, a.device, geo["aoi"]) for s in a.specs]
    t_start = time.time()
    n = 0
    frame_index = []
    for clip in clips.itertuples():
        keys, imgs = [], []
        for idx, (ts, frame) in enumerate(clip_frames(clip.t0, clip.t1, segs)):
            keys.append((clip.clip_id, idx, ts))
            imgs.append(frame)
            frame_index.append((clip.clip_id, idx, ts))
            if len(imgs) == BATCH:
                for r in runners:
                    r.run(keys, imgs)
                n += len(imgs)
                keys, imgs = [], []
        if imgs:
            for r in runners:
                r.run(keys, imgs)
            n += len(imgs)
        print(f"{clip.clip_id} done, {n} frames, {time.time() - t_start:.0f}s", flush=True)
    for r in runners:
        r.save()
    pd.DataFrame(frame_index, columns=["clip_id", "frame_idx", "ts"]).to_parquet(ROOT / "l2frames.parquet")
    print(f"{n} frames x {len(runners)} models in {time.time() - t_start:.0f}s")
