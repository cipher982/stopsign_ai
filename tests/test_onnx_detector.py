"""Unit tests for the ONNX detector shim and preprocessing."""

import numpy as np
import pytest

from stopsign.onnx_detector import DetectionBox
from stopsign.onnx_detector import _Indexable
from stopsign.onnx_detector import _letterbox
from stopsign.onnx_detector import _preprocess
from stopsign.onnx_detector import _TensorLike

# ---------------------------------------------------------------------------
# _TensorLike
# ---------------------------------------------------------------------------


class TestTensorLike:
    def test_item_returns_int(self):
        t = _TensorLike(42)
        assert t.item() == 42

    def test_repr(self):
        assert "42" in repr(_TensorLike(42))


# ---------------------------------------------------------------------------
# _Indexable
# ---------------------------------------------------------------------------


class TestIndexable:
    def test_index_zero(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        idx = _Indexable(arr)
        np.testing.assert_array_equal(idx[0], arr)

    def test_index_nonzero_raises(self):
        idx = _Indexable(np.array([1.0]))
        with pytest.raises(IndexError):
            _ = idx[1]


# ---------------------------------------------------------------------------
# DetectionBox shim
# ---------------------------------------------------------------------------


class TestDetectionBox:
    def _make_box(self, track_id=1, cls=2):
        return DetectionBox(
            _track_id=track_id,
            _xywh=np.array([100.0, 200.0, 50.0, 60.0], dtype=np.float32),
            _xyxy=np.array([75.0, 170.0, 125.0, 230.0], dtype=np.float32),
            _cls=cls,
        )

    def test_id_with_track_id(self):
        box = self._make_box(track_id=7)
        assert box.id is not None
        assert box.id.item() == 7

    def test_id_none(self):
        box = self._make_box(track_id=None)
        assert box.id is None

    def test_xywh_indexable(self):
        box = self._make_box()
        x, y, w, h = box.xywh[0]
        assert x == pytest.approx(100.0)
        assert y == pytest.approx(200.0)
        assert w == pytest.approx(50.0)
        assert h == pytest.approx(60.0)

    def test_xyxy_indexable(self):
        box = self._make_box()
        x1, y1, x2, y2 = box.xyxy[0]
        assert x1 == pytest.approx(75.0)
        assert y1 == pytest.approx(170.0)
        assert x2 == pytest.approx(125.0)
        assert y2 == pytest.approx(230.0)

    def test_cls(self):
        box = self._make_box(cls=5)
        assert box.cls == 5

    def test_tracking_contract(self):
        """Verify the exact code path from tracking.py:328-340 works."""
        box = self._make_box(track_id=3)

        # tracking.py line 328-329
        assert box.id is not None
        car_id = int(box.id.item())
        assert car_id == 3

        # tracking.py line 333
        x, y, w, h = box.xywh[0]
        location = (float(x), float(y))
        assert location == (100.0, 200.0)

        # video_analyzer.py line 920 (draw_box)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        assert (x1, y1, x2, y2) == (75, 170, 125, 230)

        # video_analyzer.py line 780 (cls filter)
        assert box.cls == 2


# ---------------------------------------------------------------------------
# Letterbox preprocessing
# ---------------------------------------------------------------------------


class TestLetterbox:
    def test_square_input(self):
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        padded, scale, (px, py) = _letterbox(frame)
        assert padded.shape == (640, 640, 3)
        assert scale == pytest.approx(1.0)
        assert px == 0
        assert py == 0

    def test_landscape_input(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        padded, scale, (px, py) = _letterbox(frame)
        assert padded.shape == (640, 640, 3)
        assert scale == pytest.approx(1.0)
        assert px == 0
        assert py == 80  # (640-480)//2

    def test_portrait_input(self):
        frame = np.zeros((640, 480, 3), dtype=np.uint8)
        padded, scale, (px, py) = _letterbox(frame)
        assert padded.shape == (640, 640, 3)
        assert scale == pytest.approx(1.0)
        assert px == 80  # (640-480)//2
        assert py == 0

    def test_large_input_downscaled(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        padded, scale, (px, py) = _letterbox(frame)
        assert padded.shape == (640, 640, 3)
        expected_scale = 640 / 1920
        assert scale == pytest.approx(expected_scale, rel=1e-3)


class TestPreprocess:
    def test_output_shape(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        blob, scale, padding = _preprocess(frame)
        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32

    def test_pixel_range(self):
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        blob, _, _ = _preprocess(frame)
        assert blob.min() >= 0.0
        assert blob.max() <= 1.0


# ---------------------------------------------------------------------------
# Model-sized input, ROI crop and end-to-end heads
# ---------------------------------------------------------------------------


class _FakeSession:
    def __init__(self, output):
        self.output = output
        self.blobs = []

    def run(self, _names, feeds):
        self.blobs.append(next(iter(feeds.values())))
        return [self.output]


def _detector(output, input_hw=(320, 640), roi=None):
    from stopsign.onnx_detector import OnnxYoloDetector

    det = OnnxYoloDetector.__new__(OnnxYoloDetector)
    det.session = _FakeSession(output)
    det.input_name = "images"
    det.input_hw = input_hw
    det.conf_thresh = 0.25
    det.nms_iou_thresh = 0.7
    det.roi = None
    if roi is not None:
        det.set_roi(roi)
    return det


class TestRectangularLetterbox:
    def test_pair_target_fits_wide_crop(self):
        frame = np.zeros((700, 1400, 3), dtype=np.uint8)
        padded, scale, (px, py) = _letterbox(frame, (320, 640))
        assert padded.shape == (320, 640, 3)
        assert scale == pytest.approx(640 / 1400)
        assert px == 0
        assert py == (320 - int(700 * scale)) // 2


class TestRoiDetection:
    def test_roi_crop_feeds_model_input_and_boxes_return_in_frame_pixels(self):
        # Crop 1400x700 at (500, 300) -> scale 640/1400, no horizontal pad, 0px vertical pad.
        roi = (500, 300, 1900, 1000)
        s = 640 / 1400
        box_in_crop = np.array([100.0, 200.0, 300.0, 400.0])
        model_box = box_in_crop * s
        out = np.zeros((1, 300, 6), dtype=np.float32)
        out[0, 0] = [*model_box, 0.9, 2]  # car
        out[0, 1] = [*model_box, 0.9, 0]  # person: filtered out
        out[0, 2] = [*model_box, 0.1, 2]  # below threshold
        det = _detector(out, roi=roi)

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        xyxy, conf, cls = det.detect(frame, class_filter=[2, 7])

        assert det.session.blobs[0].shape == (1, 3, 320, 640)
        assert len(xyxy) == 1
        assert cls.tolist() == [2]
        np.testing.assert_allclose(xyxy[0], box_in_crop + [500, 300, 500, 300], atol=1.0)

    def test_classic_head_without_roi_uses_whole_frame(self):
        # One anchor: cx, cy, w, h in model pixels then 80 class scores.
        out = np.zeros((1, 84, 1), dtype=np.float32)
        out[0, :4, 0] = [320, 160, 64, 32]
        out[0, 4 + 2, 0] = 0.8
        det = _detector(out)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        xyxy, conf, cls = det.detect(frame, class_filter=[2])
        s = min(320 / 1080, 640 / 1920)
        pad_y = (320 - int(1080 * s)) // 2
        pad_x = (640 - int(1920 * s)) // 2
        expected = [(288 - pad_x) / s, (144 - pad_y) / s, (352 - pad_x) / s, (176 - pad_y) / s]
        np.testing.assert_allclose(xyxy[0], expected, atol=1.0)
        assert conf[0] == pytest.approx(0.8)

    def test_empty_roi_rejected(self):
        det = _detector(np.zeros((1, 300, 6), dtype=np.float32))
        with pytest.raises(ValueError):
            det.set_roi((100, 100, 100, 200))
