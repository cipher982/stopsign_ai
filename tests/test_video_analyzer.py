"""Tests for analyzer overlays, frame geometry, and frame decoding."""

from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest


class TestVisualizationWithInterpolation:
    """Retained track history must not appear as a vehicle on an empty road."""

    @pytest.fixture
    def analyzer(self, mock_config, mock_database):
        from stopsign.tracking import CarTracker
        from stopsign.tracking import StopDetector
        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.car_tracker = CarTracker(mock_config, mock_database)
        analyzer.stop_detector = StopDetector(mock_config, mock_database)
        analyzer.stop_detector.stop_zone = np.array([(400, 300), (500, 300), (500, 400), (400, 400)])
        analyzer.frame_count = 1
        analyzer.debug_mode = False
        return analyzer

    def render(self, analyzer, frame, timestamp, cars=None):
        return analyzer.visualize(
            frame.copy(),
            analyzer.car_tracker.cars if cars is None else cars,
            [],
            analyzer.stop_detector,
            timestamp,
        )

    def test_lost_track_clears_overlays_but_preserves_history(self, analyzer, black_frame, mock_yolo_boxes):
        tracker = analyzer.car_tracker
        tracker.update_cars(mock_yolo_boxes, 1000.0, black_frame)
        car = tracker.cars[1]
        car.state.motion.is_parked = False
        car.state.zone.in_zone = True
        car.state.zone.stop_duration = 1.25
        car.state.track = [((100.0, 250.0), 999.9), ((200.0, 250.0), 1000.0)]

        visible = self.render(analyzer, black_frame, 1000.0)
        np.testing.assert_array_equal(visible[135, 150], (0, 255, 0))  # bbox
        np.testing.assert_array_equal(visible[250, 150], (255, 0, 0))  # trail
        np.testing.assert_array_equal(visible[350, 420], (0, 76, 0))  # occupied zone

        # One car disappears while another is still detected.
        tracker.update_cars(mock_yolo_boxes[1:], 1000.1, black_frame)
        lost = self.render(analyzer, black_frame, 1000.1)
        remaining = self.render(analyzer, black_frame, 1000.1, cars={2: tracker.cars[2]})
        np.testing.assert_array_equal(lost, remaining)

        # An entirely empty detection frame must clear even parked-car overlays.
        tracker.update_cars([], 1000.2, black_frame)
        empty = self.render(analyzer, black_frame, 1000.2, cars={})
        np.testing.assert_array_equal(self.render(analyzer, black_frame, 1000.2), empty)

        # Reacquisition keeps accumulated stop evidence rather than creating a new car.
        tracker.update_cars(mock_yolo_boxes[:1], 1000.3, black_frame)
        assert tracker.cars[1] is car
        assert car.state.zone.stop_duration == 1.25
        reacquired = self.render(analyzer, black_frame, 1000.3)
        np.testing.assert_array_equal(reacquired[135, 150], (0, 255, 0))

    def test_skipped_inference_interpolates_briefly_then_clears(self, analyzer, black_frame, single_car_box):
        tracker = analyzer.car_tracker
        tracker.update_cars([single_car_box], 1000.0, black_frame)
        car = tracker.cars[1]
        car.state.motion.is_parked = False
        car.state.zone.in_zone = True
        car.state.velocity = (100.0, 0.0)

        # No tracker update: inference was skipped, not an empty detection result.
        between_detections = self.render(analyzer, black_frame, 1000.25)
        np.testing.assert_array_equal(between_detections[150, 150], (0, 255, 0))
        np.testing.assert_array_equal(between_detections[150, 125], (0, 0, 0))
        at_horizon = self.render(analyzer, black_frame, 1000.5)
        np.testing.assert_array_equal(at_horizon[150, 175], (0, 255, 0))

        # Prolonged inference skipping must not freeze a box at its old location.
        stale = self.render(analyzer, black_frame, 1000.501)
        empty = self.render(analyzer, black_frame, 1000.501, cars={})
        np.testing.assert_array_equal(stale, empty)


class TestRawDimensionSetup:
    """Test raw frame dimension setup without raw-frame overlay copies."""

    def test_ensure_raw_dimensions_initializes_geometry(self):
        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.raw_width = None
        analyzer.raw_height = None
        analyzer.frame_dimensions = None
        analyzer.stop_detector = MagicMock()
        analyzer._update_coordinate_system = MagicMock()

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        analyzer.ensure_raw_dimensions(frame)

        assert analyzer.raw_width == 1280
        assert analyzer.raw_height == 720
        assert analyzer.frame_dimensions == (1280, 720)
        analyzer._update_coordinate_system.assert_called_once()
        analyzer.stop_detector.set_video_analyzer.assert_called_once_with(analyzer)

    def test_ensure_raw_dimensions_is_noop_when_shape_unchanged(self):
        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.raw_width = 1280
        analyzer.raw_height = 720
        analyzer.frame_dimensions = (1280, 720)
        analyzer.stop_detector = MagicMock()
        analyzer._update_coordinate_system = MagicMock()

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        analyzer.ensure_raw_dimensions(frame)

        analyzer._update_coordinate_system.assert_not_called()
        analyzer.stop_detector.set_video_analyzer.assert_not_called()


class TestFrameEnvelopeHandling:
    def test_parse_raw_frame_accepts_legacy_jpeg_envelope(self):
        from stopsign.frame_codec import pack_legacy_jpeg_frame
        from stopsign.video_analyzer import VideoAnalyzer

        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        frame[:, :, 1] = 255
        ok, jpeg = cv2.imencode(".jpg", frame)
        assert ok

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        decoded, capture_ts = analyzer._parse_raw_frame(
            pack_legacy_jpeg_frame(jpeg.tobytes(), capture_ts=123.45, width=30, height=20)
        )

        assert capture_ts == pytest.approx(123.45)
        assert decoded is not None
        assert decoded.shape == frame.shape

    def test_store_frame_data_writes_self_describing_processed_frame(self):
        from stopsign.frame_codec import unpack_frame
        from stopsign.video_analyzer import VideoAnalyzer

        pipeline = MagicMock()
        redis_client = MagicMock()
        redis_client.pipeline.return_value = pipeline
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.redis_client = redis_client
        analyzer.frame_buffer_size = 10
        analyzer.frame_count = 5
        analyzer.redis_op_latency = MagicMock()

        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        analyzer.store_frame_data(frame, {"capture_timestamp": 123.45})

        pushed = pipeline.lpush.call_args.args[1]
        decoded = unpack_frame(pushed)
        assert decoded is not None
        assert decoded.metadata["format"] == "bgr24"
        assert decoded.metadata["width"] == 30
        assert decoded.metadata["height"] == 20
        assert decoded.metadata["ts"] == pytest.approx(123.45)
        assert decoded.payload == frame.tobytes()


class TestDetectionRoi:
    """The detector's crop follows the zone config, in processing pixels."""

    def _analyzer(self, scale=0.75):
        from types import SimpleNamespace

        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.raw_width, analyzer.raw_height = 2560, 1440
        analyzer.config = SimpleNamespace(
            crop_top=0.0,
            crop_side=0.0,
            scale=scale,
            stop_zone=[(1500, 990), (1617, 990), (1225, 1172), (1146, 1161)],
            pre_stop_line=[(2218, 935), (2244, 1167)],
            capture_line=[(1931, 967), (1888, 1185)],
        )
        analyzer.model = MagicMock()
        return analyzer

    def test_roi_pads_geometry_and_clips_to_frame(self, monkeypatch):
        monkeypatch.delenv("YOLO_ROI", raising=False)
        monkeypatch.setenv("YOLO_ROI_PAD_PX", "450")
        roi = self._analyzer().detection_roi()
        # raw (696, 485, 2560, 1440) scaled by 0.75
        assert roi == (522, 363, 1920, 1080)

    def test_roi_off_means_whole_frame(self, monkeypatch):
        monkeypatch.setenv("YOLO_ROI", "off")
        assert self._analyzer().detection_roi() is None

    def test_config_reload_moves_the_roi(self, monkeypatch):
        monkeypatch.delenv("YOLO_ROI", raising=False)
        monkeypatch.setenv("YOLO_ROI_PAD_PX", "0")
        analyzer = self._analyzer(scale=1.0)
        analyzer._update_detection_roi()
        analyzer.model.set_roi.assert_called_with((1146, 935, 2244, 1185))
        analyzer.config.stop_zone = [(100, 100), (200, 100), (200, 200), (100, 200)]
        analyzer._update_detection_roi()
        analyzer.model.set_roi.assert_called_with((100, 100, 2244, 1185))


class TestDetectionWorker:
    """The detector always works on the newest frame and never blocks the stream loop."""

    def test_waiting_frame_is_replaced_and_newest_is_detected(self):
        import threading

        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.detector_frames_superseded = MagicMock()
        seen, first_started, release, done = [], threading.Event(), threading.Event(), threading.Event()

        def fake_detect(frame, ts, capture_ts, meta):
            seen.append(ts)
            if ts == 1.0:
                first_started.set()
                release.wait(5)
            if ts == 3.0:
                done.set()

        analyzer._detect_and_track = fake_detect
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        analyzer._submit_for_detection(frame, 1.0, 1.0, {})
        assert first_started.wait(5)
        analyzer._submit_for_detection(frame, 2.0, 2.0, {})  # waits, then replaced
        analyzer._submit_for_detection(frame, 3.0, 3.0, {})
        release.set()
        assert done.wait(5)
        assert seen == [1.0, 3.0]
        analyzer.detector_frames_superseded.inc.assert_called_once()

    def test_detector_gets_a_copy_not_the_frame_being_drawn_on(self):
        import threading

        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.detector_frames_superseded = MagicMock()
        got, done = [], threading.Event()
        analyzer._detect_and_track = lambda f, *a: (got.append(f), done.set())
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        analyzer._submit_for_detection(frame, 1.0, 1.0, {})
        frame[:] = 255  # the stream loop draws overlays
        assert done.wait(5)
        assert got[0].max() == 0


class TestDetectionShareEvidence:
    def test_share_of_published_frames_the_detector_ran_on(self):
        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        for i in range(300):  # 20 s at 15 fps
            analyzer._output_times.append(1000.0 + i / 15)
            if i % 2 == 0:
                analyzer._detection_times.append(1000.0 + i / 15)
        evidence = analyzer._detection_share_evidence(now=2000.0)
        assert evidence["detect_window_frames"] == 300
        assert evidence["detect_share"] == 0.5

    def test_no_frames_yet_is_unknown(self):
        from stopsign.video_analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        evidence = analyzer._detection_share_evidence(now=2000.0)
        assert evidence["detect_share"] is None
        assert evidence["detect_window_frames"] == 0
