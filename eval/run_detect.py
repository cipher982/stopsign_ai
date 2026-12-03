"""Run one detector over the Level 1 frame set on GPU and cache raw detections (conf >= 0.05).

Usage: run_detect.py <model> <config> [--device 0]
  model : ultralytics weight name (yolo11n, yolo26x, yolov9t, ...) or rfdetr-{nano,small,medium,large}
  config: full@640 | roi@HxW (rectangular ROI crop, e.g. roi@384x800) | roi@native (RF-DETR default)
Output: dets/<model>__<config>.parquet with boxes in full-frame 2560x1440 coordinates.
"""

import argparse
import time

import cv2
import numpy as np
import pandas as pd
from common import ROOT
from common import VEHICLE_CLASSES
from common import load_geometry

RFDETR_VEHICLE_IDS = {2, 3, 4, 6, 7, 8}  # RF-DETR uses 1-based COCO category ids
BATCH = 16


def frames_iter(df, aoi, roi):
    x0, y0, x1, y1 = aoi
    for i in range(0, len(df), BATCH):
        chunk = df.iloc[i : i + BATCH]
        imgs = []
        for fid in chunk.frame_id:
            im = cv2.imread(str(ROOT / "frames" / f"{fid}.jpg"))
            imgs.append(im[y0:y1, x0:x1] if roi else im)
        yield chunk.frame_id.tolist(), imgs


def run_ultralytics(name, cfg, df, aoi, device):
    from ultralytics import YOLO

    model = YOLO(f"{name}.pt")
    roi = cfg.startswith("roi")
    size = cfg.split("@")[1]
    imgsz = [int(v) for v in size.split("x")] if "x" in size else int(size)  # "native" not used for YOLO
    rows = []
    for fids, imgs in frames_iter(df, aoi, roi):
        res = model.predict(
            imgs,
            imgsz=imgsz,
            conf=0.05,
            iou=0.7,
            agnostic_nms=True,
            classes=VEHICLE_CLASSES,
            device=device,
            verbose=False,
            half=False,
            rect=False,
        )
        for fid, r in zip(fids, res):
            b = r.boxes
            for xyxy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                rows.append((fid, *xyxy, float(c), int(k)))
    return rows, roi


def run_rfdetr(name, cfg, df, aoi, device):
    import rfdetr

    cls = {
        "nano": rfdetr.RFDETRNano,
        "small": rfdetr.RFDETRSmall,
        "medium": rfdetr.RFDETRMedium,
        "large": rfdetr.RFDETRLarge,
    }[name.split("-")[1]]
    model = cls(device=f"cuda:{device}")
    roi = cfg.startswith("roi")
    size = cfg.split("@")[1]
    kw = {}
    if "x" in size:
        kw["shape"] = tuple(int(v) for v in size.split("x"))
    rows = []
    for fids, imgs in frames_iter(df, aoi, roi):
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs]
        dets = model.predict(rgb, threshold=0.05, **kw)
        dets = dets if isinstance(dets, list) else [dets]
        for fid, d in zip(fids, dets):
            keep = np.isin(d.class_id, list(RFDETR_VEHICLE_IDS))
            # class-agnostic NMS at 0.7 to match production's post-processing
            d = d[keep].with_nms(threshold=0.7, class_agnostic=True)
            for xyxy, c, k in zip(d.xyxy, d.confidence, d.class_id):
                rows.append((fid, *xyxy, float(c), int(k)))
    return rows, roi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    geo = load_geometry()
    df = pd.read_parquet(ROOT / "frames.parquet")
    t0 = time.time()
    fn = run_rfdetr if a.model.startswith("rfdetr") else run_ultralytics
    rows, roi = fn(a.model, a.config, df, geo["aoi"], a.device)
    out = pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "conf", "cls"])
    if roi:
        out[["x1", "x2"]] += geo["aoi"][0]
        out[["y1", "y2"]] += geo["aoi"][1]
    (ROOT / "dets").mkdir(exist_ok=True)
    path = ROOT / "dets" / f"{a.model}__{a.config}.parquet"
    out.to_parquet(path)
    print(f"{a.model} {a.config}: {len(out)} dets over {len(df)} frames in {time.time() - t0:.0f}s -> {path.name}")
