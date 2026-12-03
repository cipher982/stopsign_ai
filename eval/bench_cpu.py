"""CPU cost per frame, end to end (preprocess + ONNX Runtime + decode), on pinned cores.

Usage: bench_cpu.py <model> <config> [--threads 4] [--cores 0-3] [--default-ort]
  --default-ort reproduces production today: InferenceSession with no SessionOptions, no pinning.
Appends one JSON line to bench.jsonl.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from common import ROOT
from common import load_geometry

N_WARM, N_RUN = 10, 60


def export(model, cfg):
    path = ROOT / "onnx" / f"{model}__{cfg}.onnx"
    if path.exists():
        return path
    path.parent.mkdir(exist_ok=True)
    size = cfg.split("@")[1]
    if model.startswith("rfdetr"):
        import rfdetr

        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium}[
            model.split("-")[1]
        ]
        m = cls(device="cpu")
        out_dir = ROOT / "onnx" / f"{model}__{cfg}_export"
        m.export(output_dir=str(out_dir), simplify=True)
        src = next(out_dir.glob("*.onnx"))
        src.rename(path)
        return path
    from ultralytics import YOLO

    imgsz = [int(v) for v in size.split("x")] if "x" in size else int(size)
    src = YOLO(f"{model}.pt").export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    os.rename(src, path)
    return path


def letterbox(img, h, w):
    ih, iw = img.shape[:2]
    s = min(h / ih, w / iw)
    nh, nw = int(round(ih * s)), int(round(iw * s))
    out = np.full((h, w, 3), 114, np.uint8)
    py, px = (h - nh) // 2, (w - nw) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def decode(out, conf=0.25, iou=0.7):
    o = out[0]
    if o.ndim == 3 and o.shape[-1] == 6:  # end-to-end head: (1, 300, 6) x1 y1 x2 y2 score cls
        d = o[0]
        return d[d[:, 4] >= conf]
    p = o[0].T  # (N, 4+80)
    scores = p[:, 4:].max(1)
    keep = scores >= conf
    p, scores = p[keep], scores[keep]
    if len(p) == 0:
        return p
    xywh = p[:, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
    return p[np.array(idx).reshape(-1)] if len(idx) else p[:0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cores", default="0-3")
    ap.add_argument("--default-ort", action="store_true")
    a = ap.parse_args()
    path = export(a.model, a.config)
    geo = load_geometry()
    x0, y0, x1, y1 = geo["aoi"]
    roi = a.config.startswith("roi")

    if not a.default_ort:
        lo, hi = (int(v) for v in a.cores.split("-"))
        os.sched_setaffinity(0, set(range(lo, hi + 1)))
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    else:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    _, _, h, w = inp.shape
    is_detr = a.model.startswith("rfdetr")
    frames = sorted((ROOT / "frames").glob("*.jpg"))[:: max(1, 4000 // (N_WARM + N_RUN))][: N_WARM + N_RUN]
    imgs = [cv2.imread(str(f)) for f in frames]

    times = []
    for i, img in enumerate(imgs):
        t = time.perf_counter()
        src = img[y0:y1, x0:x1] if roi else cv2.resize(img, None, fx=0.75, fy=0.75)  # prod scales 0.75 first
        if is_detr:
            x = cv2.resize(src, (w, h))[:, :, ::-1].astype(np.float32) / 255.0
            x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32)
        else:
            x = letterbox(src, h, w)[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = sess.run(None, {inp.name: x})
        if not is_detr:
            decode(out)
        dt = time.perf_counter() - t
        if i >= N_WARM:
            times.append(dt * 1000)
    rec = {
        "candidate": f"{a.model}__{a.config}",
        "arm": "prod-default-ort" if a.default_ort else f"{a.threads}t@{a.cores}",
        "input": [h, w],
        "ms_p50": round(float(np.median(times)), 1),
        "ms_p95": round(float(np.percentile(times, 95)), 1),
        "fps_p50": round(1000 / float(np.median(times)), 1),
    }
    with open(ROOT / "bench.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
