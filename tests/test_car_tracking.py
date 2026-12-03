"""Tests for Car class and bbox interpolation."""

import time

import numpy as np
import pytest

from stopsign.tracking import Car
from stopsign.tracking import CarState
from stopsign.tracking import CarTracker
from stopsign.tracking import StopDetector


class TestCarState:
    """Test suite for CarState dataclass."""

    def test_default_values(self):
        """Test that CarState has sensible defaults."""
        state = CarState()

        assert state.location == (0.0, 0.0)
        assert state.bbox == (0.0, 0.0, 0.0, 0.0)
        assert state.velocity == (0.0, 0.0)
        assert state.speed == 0.0
        assert state.motion.is_parked is True
        assert state.zone.in_zone is False

    def test_state_is_mutable(self):
        """Test that state can be updated."""
        state = CarState()
        state.location = (100.0, 200.0)
        state.velocity = (50.0, 25.0)
        state.bbox = (90.0, 190.0, 110.0, 210.0)

        assert state.location == (100.0, 200.0)
        assert state.velocity == (50.0, 25.0)
        assert state.bbox == (90.0, 190.0, 110.0, 210.0)


class TestCar:
    """Test suite for Car class."""

    def test_init(self, mock_config):
        """Test Car initialization."""
        car = Car(id=1, config=mock_config)

        assert car.id == 1
        assert car.state is not None
        assert car.kalman_filter is not None

    def test_update_sets_bbox(self, mock_config):
        """Test that update() sets the bbox."""
        car = Car(id=1, config=mock_config)
        timestamp = time.time()

        car.update(
            location=(150.0, 150.0),
            timestamp=timestamp,
            bbox=(125.0, 135.0, 175.0, 165.0),
        )

        assert car.state.bbox == (125.0, 135.0, 175.0, 165.0)
        assert car.state.last_update_time == timestamp

    def test_update_tracks_location_history(self, mock_config):
        """Test that update() maintains location history."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        for i in range(5):
            car.update(
                location=(100.0 + i * 10, 100.0 + i * 5),
                timestamp=base_time + i * 0.1,
                bbox=(90.0, 95.0, 110.0, 105.0),
            )

        assert len(car.state.track) == 5

    def test_track_history_is_time_bounded(self, mock_config):
        """Long-lived parked cars should not accumulate unbounded trajectory history."""
        car = Car(id=1, config=mock_config)
        car.TRACK_WINDOW_SECONDS = 1.0
        base_time = time.time()

        for i in range(30):
            car.update(
                location=(100.0, 100.0),
                timestamp=base_time + i * 0.1,
                bbox=(90.0, 95.0, 110.0, 105.0),
            )

        earliest_ts = car.state.track[0][1]
        latest_ts = car.state.track[-1][1]
        assert earliest_ts >= latest_ts - car.TRACK_WINDOW_SECONDS
        assert len(car.state.track) < 30

    def test_velocity_calculation_after_multiple_updates(self, mock_config):
        """Test that velocity is calculated from position history."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        # Move 10 pixels per frame at ~15 FPS = 150 px/s
        for i in range(10):
            car.update(
                location=(100.0 + i * 10, 100.0),
                timestamp=base_time + i * (1 / 15),
                bbox=(90.0, 95.0, 110.0, 105.0),
            )

        # Velocity magnitude should be approximately 150 px/s
        vx, vy = car.state.velocity
        assert vx == pytest.approx(150.0, rel=0.5)  # 50% tolerance for Kalman smoothing
        assert abs(vy) < 50  # Should be close to zero

    def test_duplicate_timestamps_do_not_create_invalid_velocity(self, mock_config):
        """Duplicate timestamps should not produce NaN or infinite velocity."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        for i in range(5):
            car.update(
                location=(100.0 + i * 10, 100.0),
                timestamp=base_time,
                bbox=(90.0, 95.0, 110.0, 105.0),
            )

        vx, vy = car.state.velocity
        assert np.isfinite(vx)
        assert np.isfinite(vy)
        assert np.isfinite(car.state.speed)


class TestCarInterpolation:
    """Test suite for bbox interpolation between YOLO frames."""

    def test_get_interpolated_bbox_no_time_elapsed(self, mock_config):
        """Test interpolation when no time has elapsed returns original bbox."""
        car = Car(id=1, config=mock_config)
        timestamp = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (50.0, 25.0)
        car.state.last_update_time = timestamp

        bbox = car.get_interpolated_bbox(timestamp)

        assert bbox == (100.0, 100.0, 150.0, 130.0)

    def test_get_interpolated_bbox_translates_by_velocity(self, mock_config):
        """Test that bbox is translated by velocity * dt."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (150.0, 75.0)  # pixels/second
        car.state.last_update_time = base_time

        # Interpolate 100ms later
        bbox = car.get_interpolated_bbox(base_time + 0.1)

        # Expected: x += 150 * 0.1 = 15, y += 75 * 0.1 = 7.5
        assert bbox[0] == pytest.approx(115.0, abs=0.1)  # x1
        assert bbox[1] == pytest.approx(107.5, abs=0.1)  # y1
        assert bbox[2] == pytest.approx(165.0, abs=0.1)  # x2
        assert bbox[3] == pytest.approx(137.5, abs=0.1)  # y2

    @pytest.mark.parametrize(
        "dt,vx,vy",
        [
            (0.0667, 150.0, 75.0),  # 15 FPS interval
            (0.125, 100.0, 50.0),  # 8 FPS interval
            (0.25, 200.0, 100.0),  # 4 FPS interval
        ],
    )
    def test_get_interpolated_bbox_various_frame_rates(self, mock_config, dt, vx, vy):
        """Test interpolation at various frame rates."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (vx, vy)
        car.state.last_update_time = base_time

        bbox = car.get_interpolated_bbox(base_time + dt)

        expected_dx = vx * dt
        expected_dy = vy * dt

        assert bbox[0] == pytest.approx(100.0 + expected_dx, abs=0.1)
        assert bbox[1] == pytest.approx(100.0 + expected_dy, abs=0.1)

    def test_get_interpolated_bbox_clamps_at_500ms(self, mock_config):
        """Test that interpolation doesn't extrapolate beyond 500ms."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (150.0, 75.0)
        car.state.last_update_time = base_time

        # Interpolate 600ms later (beyond 500ms clamp)
        bbox = car.get_interpolated_bbox(base_time + 0.6)

        # Should return original bbox, not extrapolated
        assert bbox == (100.0, 100.0, 150.0, 130.0)

    def test_get_interpolated_bbox_negative_dt_returns_original(self, mock_config):
        """Test that negative dt returns original bbox."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (150.0, 75.0)
        car.state.last_update_time = base_time

        # Interpolate with negative dt (timestamp before last update)
        bbox = car.get_interpolated_bbox(base_time - 0.1)

        assert bbox == (100.0, 100.0, 150.0, 130.0)

    def test_get_interpolated_bbox_zero_velocity(self, mock_config):
        """Test interpolation with zero velocity (stationary car)."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (100.0, 100.0, 150.0, 130.0)
        car.state.velocity = (0.0, 0.0)
        car.state.last_update_time = base_time

        bbox = car.get_interpolated_bbox(base_time + 0.1)

        # Should stay in place
        assert bbox == (100.0, 100.0, 150.0, 130.0)

    def test_get_interpolated_bbox_negative_velocity(self, mock_config):
        """Test interpolation with negative velocity (car moving backwards)."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        car.state.bbox = (200.0, 200.0, 250.0, 230.0)
        car.state.velocity = (-100.0, -50.0)  # Moving up-left
        car.state.last_update_time = base_time

        bbox = car.get_interpolated_bbox(base_time + 0.1)

        # Expected: x -= 10, y -= 5
        assert bbox[0] == pytest.approx(190.0, abs=0.1)
        assert bbox[1] == pytest.approx(195.0, abs=0.1)
        assert bbox[2] == pytest.approx(240.0, abs=0.1)
        assert bbox[3] == pytest.approx(225.0, abs=0.1)

    def test_interpolation_maintains_bbox_size(self, mock_config):
        """Test that interpolation preserves bbox dimensions."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        original_width = 50.0
        original_height = 30.0
        car.state.bbox = (100.0, 100.0, 100.0 + original_width, 100.0 + original_height)
        car.state.velocity = (150.0, 75.0)
        car.state.last_update_time = base_time

        bbox = car.get_interpolated_bbox(base_time + 0.2)

        # Width and height should remain the same
        interpolated_width = bbox[2] - bbox[0]
        interpolated_height = bbox[3] - bbox[1]

        assert interpolated_width == pytest.approx(original_width, abs=0.01)
        assert interpolated_height == pytest.approx(original_height, abs=0.01)


class TestCarMovementStatus:
    """Test car parked/moving state transitions."""

    def test_car_starts_parked(self, mock_config):
        """Test that new cars start in parked state."""
        car = Car(id=1, config=mock_config)
        assert car.state.motion.is_parked is True

    def test_car_becomes_unparked_with_movement(self, mock_config):
        """Test that car becomes unparked after sustained movement."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        # Simulate fast movement (high speed)
        for i in range(10):
            car.update(
                location=(100.0 + i * 50, 100.0),  # Large jumps = high speed
                timestamp=base_time + i * (1 / 15),
                bbox=(90.0, 95.0, 110.0, 105.0),
            )

        # Car should be unparked after sustained high-speed movement
        # (depends on config thresholds)
        assert car.state.motion.consecutive_moving_frames > 0 or not car.state.motion.is_parked


class TestBboxXYXYFormat:
    """Test that XYXY bbox format is handled correctly throughout the pipeline.

    CRITICAL: These tests ensure that functions consuming bbox correctly interpret
    the XYXY format (x1, y1, x2, y2) rather than the old XYWH format (cx, cy, w, h).

    This was added after a production bug where _get_car_polygon and save_vehicle_image
    were treating XYXY coords as XYWH, causing zone detection and image cropping to fail.
    """

    def test_get_car_polygon_xyxy_format(self, mock_config, mock_database):
        """Test that _get_car_polygon correctly interprets XYXY bbox format."""
        from stopsign.tracking import StopDetector

        detector = StopDetector(mock_config, mock_database)

        # XYXY bbox: top-left (100, 150), bottom-right (200, 250)
        bbox = (100.0, 150.0, 200.0, 250.0)
        polygon = detector._get_car_polygon(bbox)

        # Expected polygon corners (counter-clockwise from top-left)
        assert polygon.shape == (4, 2), "Polygon should have 4 corners"

        # Top-left
        assert polygon[0][0] == pytest.approx(100.0), "Top-left x should be x1"
        assert polygon[0][1] == pytest.approx(150.0), "Top-left y should be y1"

        # Top-right
        assert polygon[1][0] == pytest.approx(200.0), "Top-right x should be x2"
        assert polygon[1][1] == pytest.approx(150.0), "Top-right y should be y1"

        # Bottom-right
        assert polygon[2][0] == pytest.approx(200.0), "Bottom-right x should be x2"
        assert polygon[2][1] == pytest.approx(250.0), "Bottom-right y should be y2"

        # Bottom-left
        assert polygon[3][0] == pytest.approx(100.0), "Bottom-left x should be x1"
        assert polygon[3][1] == pytest.approx(250.0), "Bottom-left y should be y2"

    def test_get_car_polygon_width_height_correct(self, mock_config, mock_database):
        """Test that polygon dimensions match the bbox width/height."""
        from stopsign.tracking import StopDetector

        detector = StopDetector(mock_config, mock_database)

        # bbox with known dimensions: width=80, height=60
        x1, y1, x2, y2 = 50.0, 100.0, 130.0, 160.0
        expected_width = x2 - x1  # 80
        expected_height = y2 - y1  # 60

        polygon = detector._get_car_polygon((x1, y1, x2, y2))

        # Check polygon width (x2 - x1)
        actual_width = polygon[1][0] - polygon[0][0]
        assert actual_width == pytest.approx(
            expected_width
        ), f"Polygon width {actual_width} should match bbox width {expected_width}"

        # Check polygon height (y2 - y1)
        actual_height = polygon[2][1] - polygon[0][1]
        assert actual_height == pytest.approx(
            expected_height
        ), f"Polygon height {actual_height} should match bbox height {expected_height}"

    def test_save_vehicle_image_crop_bounds(self, sample_frame):
        """Test that compute_crop_rect pads the XYXY bbox and clamps to the frame."""
        from stopsign.image_storage import CROP_PADDING_FACTOR
        from stopsign.image_storage import compute_crop_rect

        bbox = (100.0, 150.0, 200.0, 250.0)  # XYXY: 100x100 box
        pad = int(100 * CROP_PADDING_FACTOR)

        x1, y1, x2, y2 = compute_crop_rect(bbox, frame_width=1000, frame_height=1000)
        assert (x1, y1, x2, y2) == (100 - pad, 150 - pad, 200 + pad, 250 + pad)

        # Verify this is NOT the old buggy calculation
        # Old buggy code would do: x - w/2 where w=200 (actually x2), giving x1=0
        # which would result in a much larger crop
        assert x1 > 50, f"x1={x1} suggests correct XYXY handling (buggy code gives ~0)"
        assert y1 > 100, f"y1={y1} suggests correct XYXY handling (buggy code gives ~0)"

        # Frame edges clamp the padded rect
        x1, y1, x2, y2 = compute_crop_rect((10.0, 10.0, 110.0, 110.0), frame_width=120, frame_height=115)
        assert (x1, y1) == (0, 0)
        assert (x2, y2) == (120, 115)

    def test_bbox_format_consistency_through_update(self, mock_config):
        """Test that bbox maintains XYXY format through Car.update()."""
        car = Car(id=1, config=mock_config)

        # XYXY bbox representing a 50x30 box at position (125, 135) to (175, 165)
        input_bbox = (125.0, 135.0, 175.0, 165.0)

        car.update(
            location=(150.0, 150.0),  # center
            timestamp=time.time(),
            bbox=input_bbox,
        )

        # Verify bbox is stored unchanged
        assert car.state.bbox == input_bbox

        # Verify we can derive correct width/height from stored bbox
        x1, y1, x2, y2 = car.state.bbox
        width = x2 - x1
        height = y2 - y1

        assert width == pytest.approx(50.0), f"Width should be 50, got {width}"
        assert height == pytest.approx(30.0), f"Height should be 30, got {height}"

    def test_interpolated_bbox_maintains_xyxy_format(self, mock_config):
        """Test that get_interpolated_bbox returns valid XYXY format."""
        car = Car(id=1, config=mock_config)
        base_time = time.time()

        # Set up car with XYXY bbox and velocity
        car.state.bbox = (100.0, 100.0, 150.0, 130.0)  # 50x30 box
        car.state.velocity = (100.0, 50.0)  # Moving right and down
        car.state.last_update_time = base_time

        # Get interpolated bbox 100ms later
        bbox = car.get_interpolated_bbox(base_time + 0.1)
        x1, y1, x2, y2 = bbox

        # Verify XYXY invariant: x2 > x1 and y2 > y1
        assert x2 > x1, f"XYXY invariant violated: x2 ({x2}) should be > x1 ({x1})"
        assert y2 > y1, f"XYXY invariant violated: y2 ({y2}) should be > y1 ({y1})"

        # Verify dimensions preserved
        width = x2 - x1
        height = y2 - y1
        assert width == pytest.approx(50.0, abs=0.1), f"Width should be preserved at 50, got {width}"
        assert height == pytest.approx(30.0, abs=0.1), f"Height should be preserved at 30, got {height}"


class TestStopDurationClamping:
    """Test that stop_duration never exceeds time_in_zone."""

    def _make_detector(self, mock_config, mock_database):
        """Create a StopDetector with stop zone geometry bypassed."""
        mock_config.in_zone_frame_threshold = 3
        mock_config.out_zone_frame_threshold = 3
        mock_config.in_zone_time_threshold = 0.1
        mock_config.out_zone_time_threshold = 0.1
        mock_config.stop_speed_threshold = 20.0
        detector = StopDetector(mock_config, mock_database)
        # Stop zone: y=400-600. Pre-stop and capture lines above zone.
        detector.stop_zone = np.array([[0, 400], [600, 400], [600, 600], [0, 600]], dtype=np.float32)
        detector.pre_stop_line_proc = np.array([[0, 300], [600, 300]], dtype=np.float32)
        detector.capture_line_proc = np.array([[0, 350], [600, 350]], dtype=np.float32)
        return detector

    def test_stop_duration_clamped_to_entry_time(self, mock_config, mock_database):
        """stop_duration should not include time before zone entry."""
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 5.0  # Below stop threshold
        car.state.raw_speed_ready = True  # a measured speed, not the warm-up placeholder
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        # Cross pre-stop line (y=300), outside zone
        car.state.bbox = (100.0, 280.0, 200.0, 320.0)
        detector.update_car_stop_status(car, base, frame, prev_timestamp=base - 1.0)

        # Move car into the stop zone for enough frames to pass debounce
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        for i in range(1, 5):
            ts = base + i * 0.1
            prev_ts = base + (i - 1) * 0.1
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=prev_ts)

        # stop_duration must have accumulated (car is stopped in zone)
        assert car.state.zone.stop_duration > 0, "stop_duration should accumulate for stopped car in zone"
        # stop_duration must not exceed time since entry
        if car.state.zone.entry_time > 0:
            max_possible = (base + 4 * 0.1) - car.state.zone.entry_time
            assert car.state.zone.stop_duration <= max_possible + 0.01

    def test_stop_duration_with_large_dt_gap(self, mock_config, mock_database):
        """A large dt gap before entry should not inflate stop_duration."""
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 5.0
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        # Cross pre-stop line
        car.state.bbox = (100.0, 280.0, 200.0, 320.0)
        detector.update_car_stop_status(car, base, frame, prev_timestamp=0.0)

        # Large gap (5 seconds), then enter zone
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        for i in range(5):
            ts = base + 5.0 + i * 0.1
            prev_ts = base if i == 0 else (base + 5.0 + (i - 1) * 0.1)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=prev_ts)

        # stop_duration should be at most the time spent since entry, not 5+ seconds
        assert car.state.zone.stop_duration < 2.0


class TestTimeDebouncedZoneTransitions:
    """Test time-based zone entry/exit debouncing."""

    def _make_detector(self, mock_config, mock_database, in_time=0.2, out_time=0.2):
        mock_config.in_zone_frame_threshold = 3
        mock_config.out_zone_frame_threshold = 3
        mock_config.in_zone_time_threshold = in_time
        mock_config.out_zone_time_threshold = out_time
        mock_config.stop_speed_threshold = 20.0
        detector = StopDetector(mock_config, mock_database)
        # Stop zone: y=400-600 region. Pre-stop and capture lines above the zone.
        detector.stop_zone = np.array([[0, 400], [600, 400], [600, 600], [0, 600]], dtype=np.float32)
        detector.pre_stop_line_proc = np.array([[0, 300], [600, 300]], dtype=np.float32)
        detector.capture_line_proc = np.array([[0, 350], [600, 350]], dtype=np.float32)
        return detector

    def _cross_pre_stop(self, detector, car, base):
        """Move car across pre-stop line (y=300), outside stop zone."""
        frame = np.zeros((700, 700, 3), dtype=np.uint8)
        car.state.bbox = (100.0, 280.0, 200.0, 320.0)  # Spans y=300 line
        detector.update_car_stop_status(car, base, frame)

    def test_single_frame_in_zone_does_not_trigger_entry(self, mock_config, mock_database):
        """A single detection inside zone should not count as zone entry."""
        detector = self._make_detector(mock_config, mock_database, in_time=0.2)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 50.0
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        self._cross_pre_stop(detector, car, base)

        # Single frame in zone
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        detector.update_car_stop_status(car, base + 0.05, frame)

        assert car.state.zone.in_zone is False

    def test_sustained_presence_triggers_entry(self, mock_config, mock_database):
        """Multiple frames over time threshold should trigger zone entry."""
        detector = self._make_detector(mock_config, mock_database, in_time=0.15)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 50.0
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        self._cross_pre_stop(detector, car, base)

        # Multiple frames in zone over 0.2s
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        for i in range(1, 5):
            detector.update_car_stop_status(car, base + i * 0.07, frame)

        assert car.state.zone.in_zone is True

    def test_min_observation_guard(self, mock_config, mock_database):
        """Even with enough elapsed time, need >= 2 observations to enter."""
        detector = self._make_detector(mock_config, mock_database, in_time=0.05)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 50.0
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        self._cross_pre_stop(detector, car, base)

        # Single frame in zone with large dt (time threshold easily met, but only 1 observation)
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        detector.update_car_stop_status(car, base + 1.0, frame)

        assert car.state.zone.in_zone is False

    def test_exit_debounce_requires_sustained_absence(self, mock_config, mock_database):
        """Car should not exit zone on a single out-of-zone frame."""
        detector = self._make_detector(mock_config, mock_database, in_time=0.1, out_time=0.2)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 50.0
        base = 1000.0
        frame = np.zeros((700, 700, 3), dtype=np.uint8)

        # Cross pre-stop line and enter zone
        self._cross_pre_stop(detector, car, base)
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        for i in range(1, 5):
            detector.update_car_stop_status(car, base + i * 0.07, frame)
        assert car.state.zone.in_zone is True

        # Single frame outside zone — should NOT exit yet
        car.state.bbox = (100.0, 50.0, 200.0, 150.0)  # Outside zone
        detector.update_car_stop_status(car, base + 0.5, frame)
        assert car.state.zone.in_zone is True, "Should not exit zone after single out-of-zone frame"

        # Back in zone — resets out-of-zone debounce
        car.state.bbox = (100.0, 450.0, 200.0, 550.0)
        detector.update_car_stop_status(car, base + 0.6, frame)
        assert car.state.zone.in_zone is True


class TestLatePreStopRecovery:
    """Handle tracks that start after the pre-stop line because the tracker fragmented."""

    def _make_detector(self, mock_config, mock_database):
        mock_config.in_zone_frame_threshold = 2
        mock_config.out_zone_frame_threshold = 2
        mock_config.in_zone_time_threshold = 0.1
        mock_config.out_zone_time_threshold = 0.1
        mock_config.stop_speed_threshold = 20.0
        mock_database.add_vehicle_pass.return_value = 123
        mock_database.save_vehicle_pass_raw.return_value = True

        detector = StopDetector(mock_config, mock_database)
        detector.stop_zone = np.array([[900, 700], [1150, 700], [1150, 860], [900, 860]], dtype=np.float32)
        detector.pre_stop_line_proc = np.array([[1660, 650], [1660, 900]], dtype=np.float32)
        detector.capture_line_proc = np.array([[1460, 650], [1460, 900]], dtype=np.float32)
        return detector

    def _update_car(self, car, timestamp, location, bbox):
        car.update(location, timestamp, bbox)
        car.state.raw_speed = car.state.speed

    def test_late_track_entering_from_pre_stop_side_records_pass(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        queued = []
        monkeypatch.setattr(tracking, "enqueue_pass", lambda payload: queued.append(payload) or "pass-key")
        monkeypatch.setattr(
            tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "local://vehicle_late_42.jpg"
        )
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=42, config=mock_config)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)
        base = 1000.0

        # Track starts after the pre-stop line, then moves right-to-left into the stop zone.
        samples = [
            ((1185.0, 735.0), (1160.0, 670.0, 1260.0, 780.0)),
            ((1120.0, 735.0), (1040.0, 690.0, 1200.0, 780.0)),
            ((1060.0, 740.0), (980.0, 700.0, 1140.0, 790.0)),
            ((1000.0, 745.0), (920.0, 705.0, 1080.0, 795.0)),
        ]
        for idx, (location, bbox) in enumerate(samples):
            ts = base + idx * 0.1
            self._update_car(car, ts, location, bbox)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)

        assert car.state.zone.passed_pre_stop is True
        assert car.state.zone.in_zone is True

        # Sustained exit should complete the pass.
        for idx, bbox in enumerate(
            [
                (780.0, 705.0, 880.0, 795.0),
                (700.0, 705.0, 800.0, 795.0),
                (620.0, 705.0, 720.0, 795.0),
            ],
            start=5,
        ):
            ts = base + idx * 0.1
            self._update_car(car, ts, (bbox[0] + 50.0, 750.0), bbox)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + (idx - 1) * 0.1)

        assert queued
        kwargs = queued[0]
        assert kwargs["raw_payload"]["raw_complete"] is True
        assert kwargs["raw_complete"] is True
        assert kwargs["sample_count"] == len(kwargs["raw_payload"]["samples"])
        # The track was acquired past the capture line, so this pass has no line shot;
        # it gets the first usable view instead of no picture at all.
        assert saved, "a late-acquired track must still be photographed"
        assert kwargs["image_path"] == "local://vehicle_late_42.jpg"
        assert kwargs["capture_reason"] == "captured"
        assert not mock_database.save_vehicle_pass_raw.called

    def test_parked_jitter_in_zone_does_not_recover_pre_stop(self, mock_config, mock_database):
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=7, config=mock_config)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)
        base = 1000.0

        for idx, x in enumerate([1040.0, 1042.0, 1039.0, 1041.0]):
            ts = base + idx * 0.1
            bbox = (980.0, 710.0, 1100.0, 800.0)
            self._update_car(car, ts, (x, 750.0), bbox)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)

        assert car.state.zone.passed_pre_stop is False
        assert mock_database.add_vehicle_pass.call_count == 0

    def test_wrong_direction_in_zone_does_not_recover_pre_stop(self, mock_config, mock_database):
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=8, config=mock_config)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)
        base = 1000.0

        # This moves away from the pre-stop -> stop-zone approach vector.
        for idx, x in enumerate([980.0, 1010.0, 1040.0, 1070.0]):
            ts = base + idx * 0.1
            bbox = (x - 50.0, 710.0, x + 50.0, 800.0)
            self._update_car(car, ts, (x, 750.0), bbox)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)

        assert car.state.zone.passed_pre_stop is False
        assert mock_database.add_vehicle_pass.call_count == 0

    def test_diagonal_approach_in_zone_recovers_pre_stop(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: "local://vehicle_diag.jpg")
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=9, config=mock_config)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)
        base = 1000.0

        samples = [
            ((1180.0, 710.0), (1120.0, 680.0, 1240.0, 770.0)),
            ((1120.0, 740.0), (1060.0, 700.0, 1180.0, 790.0)),
            ((1060.0, 780.0), (1000.0, 730.0, 1120.0, 830.0)),
            ((1000.0, 820.0), (940.0, 760.0, 1060.0, 860.0)),
        ]
        for idx, (location, bbox) in enumerate(samples):
            ts = base + idx * 0.1
            self._update_car(car, ts, location, bbox)
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)

        assert car.state.zone.passed_pre_stop is True

    def test_failed_pass_admission_is_retried_without_resetting_track(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=10, config=mock_config)
        payload = {"vehicle_id": car.id, "event_time": 1000.0}
        car.state.pending_pass_kwargs = payload
        attempts = iter([RuntimeError("sqlite temporarily unavailable"), "pass-key"])

        def fake_enqueue(_payload):
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(tracking, "enqueue_pass", fake_enqueue)

        assert detector._retry_pending_pass(car) is True
        assert car.state.pending_pass_kwargs is payload

        assert detector._retry_pending_pass(car) is True
        assert car.state.pending_pass_kwargs is None


class TestCaptureDecision:
    """When a vehicle is photographed: at the configured line, or on a late-acquired track.

    The pass is written at stop-zone exit, so a track the tracker only picks up past the
    capture line used to reach the database with no picture at all.
    """

    def _detector(self, mock_config, mock_database):
        mock_config.in_zone_frame_threshold = 2
        mock_config.out_zone_frame_threshold = 2
        mock_config.in_zone_time_threshold = 0.1
        mock_config.out_zone_time_threshold = 0.1
        mock_config.stop_speed_threshold = 20.0
        detector = StopDetector(mock_config, mock_database)
        detector.stop_zone = np.array([[900, 700], [1150, 700], [1150, 860], [900, 860]], dtype=np.float32)
        detector.pre_stop_line_proc = np.array([[1660, 650], [1660, 900]], dtype=np.float32)
        detector.capture_line_proc = np.array([[1460, 650], [1460, 900]], dtype=np.float32)
        return detector

    def _run(self, detector, frame, positions, start_x=None):
        car = Car(id=1, config=detector.config)
        base = 1000.0
        for idx, x in enumerate(positions):
            ts = base + idx * 0.1
            bbox = (x - 60.0, 700.0, x + 60.0, 800.0)
            car.update((x, 750.0), ts, bbox)
            car.state.raw_speed = car.state.speed
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)
        return car

    def test_past_the_line_track_is_photographed_at_first_sight(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(
            tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "local://vehicle_late.jpg"
        )
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        # First seen at x=1185, already past the capture line (1460), heading for the zone.
        car = self._run(detector, frame, [1185.0, 1120.0, 1060.0, 1000.0])

        assert len(saved) == 1, "expected exactly one capture, at the earliest usable view"
        assert saved[0]["bbox"] == car.state.capture.bbox
        assert car.state.capture.image_path == "local://vehicle_late.jpg"
        assert car.state.capture.crop_rect is not None

    def test_track_still_right_of_the_line_is_left_for_the_line_shot(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "x.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        # Approaching but not yet at the line: the configured capture point is still ahead.
        self._run(detector, frame, [1900.0, 1820.0, 1740.0, 1690.0])

        assert saved == [], "the line shot must not be pre-empted by first sight"

    def test_track_past_the_line_heading_away_is_not_photographed(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "x.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        # Past the line but driving away from the stop zone: an exit-angle crop, not evidence.
        self._run(detector, frame, [1000.0, 1080.0, 1160.0, 1240.0])

        assert saved == []

    def test_jittering_track_past_the_line_is_not_photographed(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "x.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        # A parked vehicle the tracker keeps re-acquiring is not an approaching vehicle.
        self._run(detector, frame, [1100.0, 1101.0, 1099.0, 1100.0])

        assert saved == []

    def test_track_off_the_roadway_is_not_photographed(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "x.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        # Past the capture line, moving towards the zone centre, but far off the roadway
        # the two configured lines span: not traffic approaching the junction.
        car = Car(id=1, config=mock_config)
        base = 1000.0
        for idx, x in enumerate([1185.0, 1120.0, 1060.0, 1000.0]):
            ts = base + idx * 0.1
            bbox = (x - 60.0, 250.0, x + 60.0, 350.0)
            car.update((x, 300.0), ts, bbox)
            car.state.raw_speed = car.state.speed
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + max(idx - 1, 0) * 0.1)

        assert saved == []

    def test_a_track_is_photographed_only_once(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "local://once.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        car = self._run(detector, frame, [1185.0, 1120.0, 1060.0])
        assert len(saved) == 1

        # A completed pass resets the zone/capture state underneath the track. The
        # vehicle keeps driving with geometry that qualifies again; without a latch that
        # would take a second, exit-angle photograph of the same vehicle.
        detector._reset_car_state(car)
        base = 1000.0
        for idx, x in enumerate([1100.0, 1060.0, 1020.0]):
            ts = base + 5 + idx * 0.1
            bbox = (x - 60.0, 700.0, x + 60.0, 800.0)
            car.update((x, 750.0), ts, bbox)
            car.state.raw_speed = car.state.speed
            detector.update_car_stop_status(car, ts, frame, prev_timestamp=base + 4 + idx * 0.1)

        assert len(saved) == 1, "one photograph per tracked vehicle"

    def test_a_track_not_yet_unparked_is_still_photographed(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(
            tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "local://early.jpg"
        )
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        car = Car(id=1, config=mock_config)
        base = 1000.0
        for idx, x in enumerate([1185.0, 1120.0, 1060.0]):
            ts = base + idx * 0.1
            car.update((x, 750.0), ts, (x - 60.0, 700.0, x + 60.0, 800.0))
            car.state.raw_speed = car.state.speed

        # The analyzer's active-car filter excludes this one, so nothing has called the
        # stop-zone logic yet; the capture path is what must not wait for the gate.
        car.state.motion.is_parked = True
        entry_time_before = car.state.zone.entry_time

        assert detector.capture_if_approaching(car, base + 0.3, frame) is True

        assert len(saved) == 1
        assert car.state.capture.latched is True
        assert car.state.zone.entry_time == entry_time_before, "capture must not touch zone state"

    def test_capture_if_approaching_leaves_a_parked_vehicle_alone(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        saved = []
        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: saved.append(kwargs) or "x.jpg")
        detector = self._detector(mock_config, mock_database)
        frame = np.zeros((900, 1800, 3), dtype=np.uint8)

        car = Car(id=1, config=mock_config)
        base = 1000.0
        for idx, x in enumerate([1100.0, 1101.0, 1099.0]):
            ts = base + idx * 0.1
            car.update((x, 750.0), ts, (x - 60.0, 700.0, x + 60.0, 800.0))
            car.state.raw_speed = car.state.speed
        car.state.motion.is_parked = True

        assert detector.capture_if_approaching(car, base + 0.3, frame) is False
        assert saved == []


class TestResetCarState:
    """Test that _reset_car_state fully resets all sub-states."""

    def test_full_motion_reset(self, mock_config, mock_database):
        """Motion state timestamps should be reset on pass completion."""
        detector = StopDetector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)

        # Set up some motion state
        car.state.motion.is_parked = False
        car.state.motion.moving_since = 1000.0
        car.state.motion.stationary_since = 999.0
        car.state.motion.consecutive_moving_frames = 10

        detector._reset_car_state(car)

        assert car.state.motion.is_parked is True
        assert car.state.motion.moving_since == 0.0
        assert car.state.motion.stationary_since == 0.0
        assert car.state.motion.consecutive_moving_frames == 0
        assert car.state.motion.consecutive_stationary_frames == 0

    def test_zone_and_capture_reset(self, mock_config, mock_database):
        """Zone and capture states should be fully reset."""
        detector = StopDetector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)

        car.state.zone.in_zone = True
        car.state.zone.stop_duration = 3.5
        car.state.zone.speed_samples = [10.0, 15.0, 20.0]
        car.state.capture.image_captured = True
        car.state.capture.image_path = "/some/path.jpg"

        detector._reset_car_state(car)

        assert car.state.zone.in_zone is False
        assert car.state.zone.stop_duration == 0.0
        assert car.state.zone.speed_samples == []
        assert car.state.capture.image_captured is False
        assert car.state.capture.image_path == ""


class TestCurrentFrameCarIds:
    """Test that CarTracker exposes current_frame_car_ids correctly."""

    def test_current_frame_ids_populated(self, mock_config, mock_database):
        """current_frame_car_ids should contain only cars from the latest update."""
        from tests.conftest import MockBox

        tracker = CarTracker(mock_config, mock_database)
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        base = 1000.0

        # First frame: cars 1 and 2
        boxes = [
            MockBox(car_id=1, x=150.0, y=150.0, w=50.0, h=30.0),
            MockBox(car_id=2, x=200.0, y=200.0, w=50.0, h=30.0),
        ]
        tracker.update_cars(boxes, base, frame)
        assert tracker.current_frame_car_ids == {1, 2}

        # Second frame: only car 1
        boxes = [MockBox(car_id=1, x=155.0, y=150.0, w=50.0, h=30.0)]
        tracker.update_cars(boxes, base + 0.1, frame)
        assert tracker.current_frame_car_ids == {1}

    def test_empty_frame(self, mock_config, mock_database):
        """current_frame_car_ids should be empty when no detections."""
        tracker = CarTracker(mock_config, mock_database)
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        tracker.update_cars([], 1000.0, frame)
        assert tracker.current_frame_car_ids == set()

    def test_expired_car_is_removed_without_database_history_write(self, mock_config, mock_database):
        tracker = CarTracker(mock_config, mock_database)
        tracker.cars[1] = Car(id=1, config=mock_config)
        tracker.last_seen[1] = 1000.0
        tracker.prev_timestamps[1] = 1000.0

        tracker.remove_car(1)

        assert 1 not in tracker.cars
        assert 1 not in tracker.last_seen
        assert 1 not in tracker.prev_timestamps
        assert mock_database.method_calls == []


class TestCaptureCarImage:
    """capture_car_image must distinguish local-save success from silence on failure."""

    def _make_detector(self, mock_config, mock_database):
        detector = StopDetector(mock_config, mock_database)
        return detector

    def test_capture_sets_path_and_flag_on_local_save_success(self, monkeypatch, mock_config, mock_database):
        import stopsign.tracking as tracking

        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: "local://vehicle_abc_123.jpg")
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        detector.capture_car_image(car, 1000.0, frame)

        assert car.state.capture.image_captured is True
        assert car.state.capture.image_path == "local://vehicle_abc_123.jpg"
        assert car.state.capture.capture_reason == "captured"

    def test_capture_does_not_masquerade_failure_as_success(self, monkeypatch, mock_config, mock_database):
        """A failed local save must NOT set image_captured or store an empty path as success."""
        import stopsign.tracking as tracking

        monkeypatch.setattr(tracking, "save_vehicle_image", lambda **kwargs: "")
        detector = self._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        detector.capture_car_image(car, 1000.0, frame)
        assert car.state.capture.image_captured is False
        assert car.state.capture.image_path == ""
        assert car.state.capture.capture_reason == "local_save_failed"


class TestRawSpeedWarmUp:
    """Before a track has enough points, its speed is unknown, not zero."""

    def test_warm_up_samples_record_unknown_speed_and_first_reading_is_not_halved(self, mock_config):
        car = Car(id=1, config=mock_config)
        for i in range(12):
            x = 1000.0 - 10.0 * i  # 10 px per 0.1 s = 100 px/s
            car.update((x, 500.0), 1000.0 + 0.1 * i, (x - 50, 450, x + 50, 550))
        speeds = [sample[7] for sample in car.state.samples]
        n_points = Car.RAW_SPEED_HISTORY_POINTS
        assert speeds[: n_points - 1] == [None] * (n_points - 1)
        assert all(v is not None for v in speeds[n_points - 1 :])
        # Kalman lag keeps it under the true 100 px/s, but it is not halved by a 0 placeholder.
        assert speeds[n_points - 1] > 40.0

    def test_unknown_speed_does_not_count_as_stopped(self, mock_config, mock_database):
        detector = TestStopDurationClamping()._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        car.state.raw_speed = 0.0
        car.state.raw_speed_ready = False
        car.state.zone.entry_time = 999.0
        detector._update_stop_duration(car, 1000.0, 999.5)
        assert car.state.zone.stop_duration == 0.0


class TestTrackQuality:
    def test_counts_against_actual_detector_runs(self, mock_config, mock_database):
        detector = TestStopDurationClamping()._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        car.state.zone.entry_time = 100.0
        car.state.zone.exit_time = 102.0
        car.state.zone.time_in_zone = 2.0
        # Detector ran at 5 Hz (11 runs in the zone) and saw the car on 10 of them.
        car.state.samples = [[100.0 + 0.2 * i, 0, 0, 0, 0, 0, 0, 10.0, 10.0] for i in range(11) if i != 5]

        class Analyzer:
            def detections_between(self, a, b):
                return 11

        detector._video_analyzer = Analyzer()
        assert detector._track_quality(car) == pytest.approx(10 / 11)

    def test_falls_back_to_15_fps_without_an_analyzer(self, mock_config, mock_database):
        detector = TestStopDurationClamping()._make_detector(mock_config, mock_database)
        car = Car(id=1, config=mock_config)
        car.state.zone.entry_time = 100.0
        car.state.zone.exit_time = 102.0
        car.state.zone.time_in_zone = 2.0
        car.state.samples = [[100.0 + 0.2 * i, 0, 0, 0, 0, 0, 0, 10.0, 10.0] for i in range(11)]
        detector._video_analyzer = None
        assert detector._track_quality(car) == pytest.approx(11 / 30)
