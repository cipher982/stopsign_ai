"""ONNX Runtime YOLO detector with supervision ByteTrack.

Drop-in replacement for ultralytics YOLO — exposes the same DetectionBox
interface that tracking.py:328-340 consumes:
    box.id          → _TensorLike | None  (.item() → int)
    box.xywh[0]     → np.ndarray  [x, y, w, h]
    box.xyxy[0]     → np.ndarray  [x1, y1, x2, y2]
    box.cls         → int
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List
from typing import Optional
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DetectionBox shim — mirrors the ultralytics box interface
# ---------------------------------------------------------------------------


class _TensorLike:
    """Mimics a single-element tensor with an .item() method."""

    __slots__ = ("_value",)

    def __init__(self, value: int):
        self._value = value

    def item(self) -> int:
        return self._value

    def __repr__(self) -> str:
        return f"_TensorLike({self._value})"


class _Indexable:
    """list-like wrapper so that obj[0] returns the inner array."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx != 0:
            raise IndexError("DetectionBox coordinate arrays only support [0]")
        return self._arr


@dataclass(slots=True)
class DetectionBox:
    """Compatibility shim matching the ultralytics box interface."""

    _track_id: Optional[int]
    _xywh: np.ndarray  # [x_center, y_center, w, h]
    _xyxy: np.ndarray  # [x1, y1, x2, y2]
    _cls: int

    @property
    def id(self) -> Optional[_TensorLike]:
        return _TensorLike(self._track_id) if self._track_id is not None else None

    @property
    def xywh(self) -> _Indexable:
        return _Indexable(self._xywh)

    @property
    def xyxy(self) -> _Indexable:
        return _Indexable(self._xyxy)

    @property
    def cls(self) -> int:
        return self._cls


# ---------------------------------------------------------------------------
# ONNX YOLO detector
# ---------------------------------------------------------------------------

# YOLO model output shape: (1, 84, 8400) for 80-class COCO at 640x640
# Transpose to (8400, 84): first 4 values = cx, cy, w, h; remaining 80 = class scores
_INPUT_SIZE = 640
_PAD_VALUE = 114


def _letterbox(
    frame: np.ndarray,
    target_size: int | tuple[int, int] = _INPUT_SIZE,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize *frame* preserving aspect ratio and pad to the model input.

    *target_size* is a square side or an (height, width) pair.
    Returns (padded_image, scale, (pad_x, pad_y)).
    """
    target_h, target_w = (target_size, target_size) if isinstance(target_size, int) else target_size
    h, w = frame.shape[:2]
    scale = min(target_h / h, target_w / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    padded = np.full((target_h, target_w, 3), _PAD_VALUE, dtype=np.uint8)
    padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return padded, scale, (pad_x, pad_y)


def _preprocess(
    frame: np.ndarray,
    target_size: int | tuple[int, int] = _INPUT_SIZE,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Letterbox + BGR→RGB + normalise + HWC→CHW + batch dim."""
    padded, scale, (pad_x, pad_y) = _letterbox(frame, target_size)
    blob = padded[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB, [0,1]
    blob = blob.transpose(2, 0, 1)  # HWC→CHW
    blob = np.ascontiguousarray(np.expand_dims(blob, 0))  # add batch
    return blob, scale, (pad_x, pad_y)


def _cpu_threads() -> int:
    """Threads for ONNX Runtime on CPU. Unset, ORT starts one per visible core
    (128 on cube) and they spend more time contending than computing."""
    return max(1, int(os.getenv("YOLO_CPU_THREADS", "4")))


class _OpenVinoSession:
    """The slice of onnxruntime.InferenceSession the detector uses, backed by OpenVINO."""

    class _Input:
        def __init__(self, name: str, shape: list):
            self.name = name
            self.shape = shape

    def __init__(self, model_path: str, threads: int):
        import openvino as ov

        compiled = ov.Core().compile_model(
            model_path,
            "CPU",
            {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1},
        )
        port = compiled.inputs[0]
        shape = port.get_partial_shape()
        dims = [d.get_length() if d.is_static else None for d in shape]
        self._input = self._Input(port.get_any_name(), dims)
        self._request = compiled.create_infer_request()

    def get_inputs(self) -> list:
        return [self._input]

    def get_providers(self) -> list[str]:
        return ["OpenVINO:CPU"]

    def run(self, _output_names, feeds: dict) -> list[np.ndarray]:
        self._request.infer({0: next(iter(feeds.values()))})
        return [self._request.get_output_tensor(0).data.copy()]


class OnnxYoloDetector:
    """ONNX Runtime YOLO detector with ByteTrack tracking."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        conf_thresh: float = 0.25,
        nms_iou_thresh: float = 0.7,
    ):
        if model_path.endswith(".xml"):
            # OpenVINO IR (the .bin beside it holds the weights). Used for the int8
            # model: on this Zen 3 CPU (AVX2, no VNNI) ORT's int8 kernels lose to fp32,
            # OpenVINO's run it in about half the fp32 time.
            self.session = _OpenVinoSession(model_path, _cpu_threads())
            self.backend = "openvino"
            thread_desc: object = _cpu_threads()
        else:
            # Build provider list based on device
            if device.startswith("cuda"):
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            options = ort.SessionOptions()
            if not device.startswith("cuda"):
                options.intra_op_num_threads = _cpu_threads()
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(model_path, options, providers=providers)
            self.backend = "onnxruntime"
            thread_desc = options.intra_op_num_threads or "ort-default"

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        # Static exports carry their size (e.g. 320x640); a dynamic one falls back to 640 square.
        in_h, in_w = model_input.shape[2], model_input.shape[3]
        self.input_hw: tuple[int, int] = (
            (int(in_h), int(in_w)) if isinstance(in_h, int) and isinstance(in_w, int) else (_INPUT_SIZE, _INPUT_SIZE)
        )
        # Region of the frame the model sees, (x1, y1, x2, y2) in frame pixels. None = whole frame.
        self.roi: Optional[tuple[int, int, int, int]] = None
        self.conf_thresh = conf_thresh
        self.nms_iou_thresh = nms_iou_thresh

        # ByteTrack — params match the ultralytics bytetrack.yaml defaults
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.5,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=15,
        )

        logger.info(
            "OnnxYoloDetector ready — providers: %s, input=%s, threads=%s, conf=%.2f, nms_iou=%.2f",
            self.session.get_providers(),
            self.input_hw,
            f"{self.backend}/{thread_desc}",
            conf_thresh,
            nms_iou_thresh,
        )

    def set_roi(self, roi: Optional[tuple[int, int, int, int]]) -> None:
        """Run the model on this region only; boxes still come back in full-frame pixels."""
        if roi is not None:
            x1, y1, x2, y2 = (int(v) for v in roi)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"empty detection ROI {roi}")
            roi = (x1, y1, x2, y2)
        if roi != self.roi:
            logger.info("Detection ROI set to %s", roi)
        self.roi = roi

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _postprocess(
        self,
        output: np.ndarray,
        scale: float,
        padding: tuple[int, int],
        orig_shape: tuple[int, int],
        class_filter: Optional[Sequence[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Parse raw ONNX output → (xyxy, confidences, class_ids) in original coords.

        *output* is (1, 84, N) for a classic head, or (1, K, 6) [x1 y1 x2 y2 score cls]
        for an end-to-end (NMS-free) export. Returns arrays suitable for sv.Detections.
        """
        if output.ndim == 3 and output.shape[2] == 6:
            return self._postprocess_end2end(output[0], scale, padding, orig_shape, class_filter)

        # (1, 84, N) → (N, 84)
        pred = output[0].T

        # Split box coords and class scores
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        class_scores = pred[:, 4:]  # (8400, 80)

        # Best class per detection
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        # Confidence filter
        mask = confidences >= self.conf_thresh
        if class_filter is not None:
            class_set = set(class_filter)
            class_mask = np.array([cid in class_set for cid in class_ids])
            mask = mask & class_mask

        cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(confidences) == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
            )

        # xywh → xyxy in letterboxed coords
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        # NMS
        boxes_for_nms = np.stack([x1, y1, w, h], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_for_nms,
            confidences.tolist(),
            self.conf_thresh,
            self.nms_iou_thresh,
        )
        if len(indices) == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
            )
        indices = np.array(indices).flatten()

        x1, y1, x2, y2 = x1[indices], y1[indices], x2[indices], y2[indices]
        confidences = confidences[indices]
        class_ids = class_ids[indices]

        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        return (
            self._to_frame(xyxy, scale, padding, orig_shape),
            confidences.astype(np.float32),
            class_ids.astype(np.int32),
        )

    def _postprocess_end2end(self, det, scale, padding, orig_shape, class_filter):
        keep = det[:, 4] >= self.conf_thresh
        if class_filter is not None:
            keep &= np.isin(det[:, 5].astype(np.int32), np.asarray(list(class_filter), dtype=np.int32))
        det = det[keep]
        return (
            self._to_frame(det[:, :4], scale, padding, orig_shape),
            det[:, 4].astype(np.float32),
            det[:, 5].astype(np.int32),
        )

    @staticmethod
    def _to_frame(xyxy, scale, padding, orig_shape) -> np.ndarray:
        """Letterboxed model pixels → pixels of the image that was letterboxed, clipped to it."""
        pad_x, pad_y = padding
        out = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4).copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / scale
        out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale
        orig_h, orig_w = orig_shape
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, orig_w)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, orig_h)
        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        frame: np.ndarray,
        class_filter: Optional[Sequence[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inference + NMS on *frame* (or its ROI). Boxes are in full-frame pixels."""
        ox = oy = 0
        image = frame
        roi = self.roi  # read once: a config reload may replace it mid-call
        if roi is not None:
            fh, fw = frame.shape[:2]
            x1, y1, x2, y2 = roi
            ox, oy = max(0, min(x1, fw)), max(0, min(y1, fh))
            image = frame[oy : max(oy + 1, min(y2, fh)), ox : max(ox + 1, min(x2, fw))]
        blob, scale, padding = _preprocess(image, self.input_hw)
        raw_output = self.session.run(None, {self.input_name: blob})[0]
        xyxy, confidences, class_ids = self._postprocess(raw_output, scale, padding, image.shape[:2], class_filter)
        if len(xyxy) and (ox or oy):
            xyxy[:, [0, 2]] += ox
            xyxy[:, [1, 3]] += oy
        return xyxy, confidences, class_ids

    def detect_and_track(
        self,
        frame: np.ndarray,
        class_filter: Optional[Sequence[int]] = None,
    ) -> List[DetectionBox]:
        """Run ONNX inference + NMS + ByteTrack on *frame*.

        Returns a list of DetectionBox objects compatible with tracking.py.
        """
        xyxy, confidences, class_ids = self.detect(frame, class_filter)

        if len(xyxy) == 0:
            return []

        # Build supervision Detections for ByteTrack
        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids,
        )
        detections = self.tracker.update_with_detections(detections)

        # Convert to DetectionBox shim objects
        result: List[DetectionBox] = []
        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w / 2
            cy = y1 + h / 2

            tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else None
            cid = int(detections.class_id[i]) if detections.class_id is not None else 0

            result.append(
                DetectionBox(
                    _track_id=tid,
                    _xywh=np.array([cx, cy, w, h], dtype=np.float32),
                    _xyxy=np.array([x1, y1, x2, y2], dtype=np.float32),
                    _cls=cid,
                )
            )

        return result
