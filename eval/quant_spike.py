"""int8 spike: build quantized variants of one model and time them on pinned cores.

Calibration and timing use the same input production feeds the model: the frame scaled by
0.75, cut to the detection ROI, letterboxed to the model input.

Usage:
  quant_spike.py build <fp32.onnx>       writes quant/*.onnx (ONNX Runtime) and quant/ov_* (OpenVINO)
  quant_spike.py bench <model> [...]     ms per frame on 4 threads pinned to cores 0-3
  quant_spike.py compare <ref> <model>   per-frame vehicle boxes of each model vs the first
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from common import ROOT
from common import load_geometry

OUT = ROOT / "quant"
SCALE = 0.75
PAD = int(os.getenv("ROI_PAD", "300"))
N_CAL = 300
N_WARM, N_RUN = 10, 100


def roi_processing():
    g = load_geometry()
    pts = np.vstack([g["stop_zone"], g["pre_stop_line"], g["capture_line"]])
    x1, y1 = np.maximum(pts.min(0) - PAD, 0)
    x2, y2 = np.minimum(pts.max(0) + PAD, [2560, 1440])
    return [int(v * SCALE) for v in (x1, y1, x2, y2)]


def letterbox(img, h, w):
    ih, iw = img.shape[:2]
    s = min(h / ih, w / iw)
    nh, nw = int(ih * s), int(iw * s)
    out = np.full((h, w, 3), 114, np.uint8)
    py, px = (h - nh) // 2, (w - nw) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def model_input(path, h=320, w=640):
    x0, y0, x1, y1 = roi_processing()
    img = cv2.imread(str(path))
    img = cv2.resize(img, (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE)), interpolation=cv2.INTER_AREA)
    crop = letterbox(img[y0:y1, x0:x1], h, w)
    return np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0), crop


def frame_paths(n, offset):
    frames = sorted((ROOT / "frames").glob("*.jpg"))
    return frames[offset :: max(1, len(frames) // n)][:n]


def build(fp32):
    from onnxruntime.quantization import CalibrationDataReader
    from onnxruntime.quantization import CalibrationMethod
    from onnxruntime.quantization import QuantFormat
    from onnxruntime.quantization import QuantType
    from onnxruntime.quantization import quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    OUT.mkdir(exist_ok=True)
    cal = frame_paths(N_CAL, 0)  # timing uses offset 1, so calibration frames are not the timed ones

    class Reader(CalibrationDataReader):
        def __init__(self, name):
            self.it = iter(cal)
            self.name = name

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {self.name: model_input(p)[0]}

    pre = OUT / "pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    import onnx

    g = onnx.load(str(pre)).graph
    # Keep the detection head's decode (everything in model.23 except its convolutions) in float.
    head_decode = [n.name for n in g.node if n.name.startswith("/model.23/") and n.op_type != "Conv"]
    print(f"excluding {len(head_decode)} head decode nodes", flush=True)
    variants = {
        "ort_s8s8_pc": dict(activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True),
        "ort_u8s8_pc_rr": dict(
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True
        ),
        "ort_u8u8_pc": dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QUInt8, per_channel=True),
    }
    for name, kw in variants.items():
        quantize_static(
            str(pre),
            str(OUT / f"{name}.onnx"),
            Reader(g.input[0].name),
            quant_format=QuantFormat.QDQ,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=head_decode,
            **kw,
        )
        print("built", name, flush=True)

    # OpenVINO through Ultralytics, which keeps the head decode in float itself.
    cal_dir = OUT / "cal" / "images" / "val"
    cal_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = roi_processing()
    for p in cal:
        img = cv2.imread(str(p))
        img = cv2.resize(img, (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cal_dir / p.name), img[y0:y1, x0:x1])
    (OUT / "cal.yaml").write_text(f"path: {OUT / 'cal'}\ntrain: images/val\nval: images/val\nnames: {{0: x}}\n")
    from ultralytics import YOLO

    os.chdir(OUT)
    for q, name in ((None, "ov_fp32"), (8, "ov_int8")):
        kw = dict(format="openvino", imgsz=(320, 640), batch=1)
        if q:
            kw.update(quantize=8, data=str(OUT / "cal.yaml"))
        src = Path(YOLO(str(ROOT / "weights" / "yolo26s.pt")).export(**kw))
        dst = OUT / name
        if dst.exists():
            import shutil

            shutil.rmtree(dst)
        src.rename(dst)
        print("built", name, flush=True)


def bench(names):
    os.sched_setaffinity(0, {0, 1, 2, 3})
    inputs = [model_input(p)[0] for p in frame_paths(N_WARM + N_RUN, 1)]
    for name in names:
        if name.startswith("ov_"):
            import openvino as ov

            core = ov.Core()
            xml = next((OUT / name).glob("*.xml"))
            cm = core.compile_model(
                str(xml), "CPU", {"INFERENCE_NUM_THREADS": 4, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1}
            )
            req = cm.create_infer_request()

            def run(x, req=req):
                req.infer({0: x})
                return req.get_output_tensor(0).data
        else:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            path = Path(name) if name.endswith(".onnx") and "/" in name else OUT / f"{name}.onnx"
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            iname = sess.get_inputs()[0].name

            def run(x, sess=sess, iname=iname):
                return sess.run(None, {iname: x})[0]

        import time

        times = []
        for i, x in enumerate(inputs):
            t = time.perf_counter()
            run(x)
            if i >= N_WARM:
                times.append((time.perf_counter() - t) * 1000)
        rec = {
            "model": name,
            "ms_p50": round(float(np.median(times)), 1),
            "ms_p95": round(float(np.percentile(times, 95)), 1),
        }
        print(json.dumps(rec), flush=True)
        with open(OUT / "bench.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__" and sys.argv[1] in ("build", "bench"):
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        bench(sys.argv[2:])


def compare(names, n=600):
    """Test 2: per-frame boxes of each variant vs fp32 on the same inputs (vehicles, conf >= 0.25)."""
    import onnxruntime as ort
    from bench_cpu import decode

    vehicle = {1, 2, 3, 5, 6, 7}

    def runner(name):
        if name.startswith("ov_"):
            import openvino as ov

            cm = ov.Core().compile_model(str(next((OUT / name).glob("*.xml"))), "CPU")
            return lambda x: [cm(x)[0]]
        path = Path(name) if "/" in name else OUT / f"{name}.onnx"
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return lambda x: s.run(None, {s.get_inputs()[0].name: x})

    def boxes(out):
        d = decode(out)
        if len(d) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        cls = d[:, 4:].argmax(1)
        keep = np.isin(cls, list(vehicle))
        b = d[keep, :4].copy()
        b[:, :2] -= b[:, 2:] / 2
        b[:, 2:] += b[:, :2]
        return b, d[keep, 4:].max(1)

    def iou(a, b):
        x1 = np.maximum(a[:, None, 0], b[None, :, 0])
        y1 = np.maximum(a[:, None, 1], b[None, :, 1])
        x2 = np.minimum(a[:, None, 2], b[None, :, 2])
        y2 = np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
        return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)

    xs = [model_input(p)[0] for p in frame_paths(n, 2)]
    ref_run = runner(names[0])
    ref = [boxes(ref_run(x)) for x in xs]
    for name in names[1:]:
        run = runner(name)
        n_ref = matched = extra = 0
        ious, dconf = [], []
        for x, (rb, rc) in zip(xs, ref):
            cb, cc = boxes(run(x))
            n_ref += len(rb)
            if len(rb) and len(cb):
                m = iou(rb, cb)
                best = m.argmax(1)
                ok = m.max(1) >= 0.5
                matched += int(ok.sum())
                ious += m.max(1)[ok].tolist()
                dconf += np.abs(rc[ok] - cc[best[ok]]).tolist()
                extra += int((m.max(0) < 0.5).sum())
            else:
                extra += len(cb)
        rec = {
            "model": name,
            "fp32_boxes": n_ref,
            "kept": round(matched / max(n_ref, 1), 4),
            "extra": extra,
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "mean_abs_conf_diff": round(float(np.mean(dconf)), 4) if dconf else None,
        }
        print(json.dumps(rec), flush=True)


if __name__ == "__main__" and sys.argv[1] == "compare":
    compare(sys.argv[2:])
