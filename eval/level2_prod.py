"""Run the production detector code itself on the Level 2 clips, for the pass replay.

Level 2 compared models through ultralytics on raw frames. This runs what the analyzer
runs: the frame scaled by video_processing.scale, OnnxYoloDetector with its thread cap,
and the ROI VideoAnalyzer.detection_roi() derives from the zone config. Boxes go back to
raw pixels so level2_replay.py treats them like any other candidate.

Usage (in the stopsign_src venv): level2_prod.py <model.onnx|model.xml> <name> [shard nshards [fp32.onnx]]
An OpenVINO .xml needs the fp32 ONNX of the same model as the 5th argument (for input shape).
Shards write l2parts/<name>.part<shard>.parquet; the last one to finish merges them.
Env YOLO_CPU_THREADS / YOLO_ROI / YOLO_ROI_PAD_PX as in production.
Output: l2dets/<name>.parquet
"""

import os
import sys
import time
from types import SimpleNamespace

import cv2
import pandas as pd
from common import ROOT
from common import VEHICLE_CLASSES
from common import list_segments
from common import segment_time
from level2_detect import clip_frames

from stopsign.config import Config
from stopsign.onnx_detector import OnnxYoloDetector
from stopsign.video_analyzer import VideoAnalyzer

if __name__ == "__main__":
    model_path, name = sys.argv[1], sys.argv[2]
    shard, nshards = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    config = Config(str(ROOT / "config.yaml"))
    if model_path.endswith(".xml"):
        # OpenVINO IR: same detector code, with the runtime session swapped for an OpenVINO one.
        import openvino as ov

        det = OnnxYoloDetector(sys.argv[5], device="cpu", conf_thresh=0.25, nms_iou_thresh=0.7)
        compiled = ov.Core().compile_model(
            model_path,
            "CPU",
            {"INFERENCE_NUM_THREADS": int(os.getenv("YOLO_CPU_THREADS", "4")), "PERFORMANCE_HINT": "LATENCY"},
        )
        request = compiled.create_infer_request()

        class _OvSession:
            def run(self, _names, feeds):
                request.infer({0: next(iter(feeds.values()))})
                return [request.get_output_tensor(0).data.copy()]

        det.session = _OvSession()
    else:
        det = OnnxYoloDetector(model_path, device="cpu", conf_thresh=0.25, nms_iou_thresh=0.7)

    # The analyzer's own ROI code, on a stand-in carrying just what it reads.
    fake = SimpleNamespace(config=config, raw_width=2560, raw_height=1440, model=det)
    fake.raw_to_processing_coordinates = lambda x, y: VideoAnalyzer.raw_to_processing_coordinates(fake, x, y)
    roi = VideoAnalyzer.detection_roi(fake)
    det.set_roi(roi)
    s = config.scale
    print(f"roi (processing px) {roi}, scale {s}, input {det.input_hw}", flush=True)

    clips = pd.read_parquet(ROOT / "clips.parquet").iloc[shard::nshards]
    frames = pd.read_parquet(ROOT / "l2frames.parquet")
    segs = sorted((segment_time(p).timestamp(), p) for p in list_segments())
    rows, times, t0 = [], [], time.time()
    for clip in clips.itertuples():
        want = frames[frames.clip_id == clip.clip_id]
        n_want = len(want)
        for idx, (ts, frame) in enumerate(clip_frames(clip.t0, clip.t1, segs)):
            if idx >= n_want:
                break
            proc = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
            t = time.perf_counter()
            xyxy, conf, cls = det.detect(proc, class_filter=sorted(VEHICLE_CLASSES))
            times.append(time.perf_counter() - t)
            for b, c, k in zip(xyxy / s, conf, cls):
                rows.append((clip.clip_id, idx, ts, *map(float, b), float(c), int(k)))
        print(f"{clip.clip_id} done, {len(times)} frames, {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=["clip_id", "frame_idx", "ts", "x1", "y1", "x2", "y2", "conf", "cls"])
    ms = pd.Series(times) * 1000
    print(f"detect() ms p50 {ms.median():.1f} p95 {ms.quantile(0.95):.1f} over {len(ms)} frames")
    if nshards == 1:
        out.to_parquet(ROOT / "l2dets" / f"{name}.parquet")
        sys.exit()
    parts = ROOT / "l2parts"
    parts.mkdir(exist_ok=True)
    out.to_parquet(parts / f"{name}.part{shard}.parquet")
    done = sorted(parts.glob(f"{name}.part*.parquet"))
    if len(done) == nshards:
        merged = pd.concat([pd.read_parquet(f) for f in done]).sort_values(["clip_id", "frame_idx"])
        merged.to_parquet(ROOT / "l2dets" / f"{name}.parquet")
        print(f"merged {nshards} shards -> l2dets/{name}.parquet")
