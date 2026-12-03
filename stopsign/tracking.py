import logging
import math
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import cv2
import numpy as np

from stopsign.config import Config
from stopsign.database import Database
from stopsign.image_storage import CROP_PADDING_FACTOR
from stopsign.image_storage import compute_crop_rect
from stopsign.image_storage import save_vehicle_image
from stopsign.kalman_filter import KalmanFilterWrapper
from stopsign.pass_spool import enqueue_pass
from stopsign.settings import PROCESSED_FRAME_KEY
from stopsign.trajectory_scorer import TrajectoryScore
from stopsign.trajectory_scorer import score_samples

Point = Tuple[float, float]
Line = Tuple[Point, Point]

# Raw sample schema (processed coordinate space)
RAW_SAMPLE_SCHEMA = ["t", "x", "y", "x1", "y1", "x2", "y2", "raw_speed", "speed"]

# Bounded retries for the pass insert on transient DB errors (1s, 2s backoff).
VEHICLE_PASS_INSERT_ATTEMPTS = 3

# Set logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MotionState:
    is_parked: bool = True
    consecutive_moving_frames: int = 0
    consecutive_stationary_frames: int = 0
    stationary_since: float = 0.0
    moving_since: float = 0.0


@dataclass
class ZoneState:
    in_zone: bool = False
    passed_pre_stop: bool = False
    entry_time: float = 0.0
    exit_time: float = 0.0
    time_in_zone: float = 0.0
    consecutive_in_frames: int = 0
    consecutive_out_frames: int = 0
    first_seen_in_zone: float = 0.0
    first_seen_out_zone: float = 0.0
    min_speed: float = float("inf")
    speed_samples: List[float] = field(default_factory=list)
    stop_duration: float = 0.0
    stop_position: Point = field(default_factory=lambda: (0.0, 0.0))


@dataclass
class CaptureState:
    image_captured: bool = False
    image_path: str = ""
    # Why the pass does or does not have an image. This is persisted with the pass
    # so no-image alerts identify a failure mode instead of only a count.
    capture_reason: str = "not_attempted"
    # Set once a photograph has been taken for this tracked vehicle and deliberately
    # carried across _reset_car_state: one picture per track, however many times the
    # zone state resets underneath it.
    latched: bool = False
    # Geometry at capture (processed coordinate space): the detection bbox and the
    # padded/clamped rect actually saved, so offline passes can re-crop tighter.
    bbox: Optional[Tuple[float, float, float, float]] = None
    crop_rect: Optional[Tuple[int, int, int, int]] = None


@dataclass
class CarState:
    location: Point = field(default_factory=lambda: (0.0, 0.0))
    bbox: Tuple[float, float, float, float] = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))
    raw_speed: float = 0.0
    # False until the track has RAW_SPEED_HISTORY_POINTS points. Until then raw_speed is
    # a placeholder 0.0, not a measurement, and must not count as the car being stopped.
    raw_speed_ready: bool = False
    speed: float = 0.0
    prev_speed: float = 0.0
    velocity: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    track: List[Tuple[Point, float]] = field(default_factory=list)
    last_update_time: float = 0.0
    motion: MotionState = field(default_factory=MotionState)
    zone: ZoneState = field(default_factory=ZoneState)
    capture: CaptureState = field(default_factory=CaptureState)
    samples: List[List[float]] = field(default_factory=list)
    pending_pass_kwargs: Optional[Dict] = None


class Car:
    TRACK_WINDOW_SECONDS = 120.0
    SPEED_HISTORY_POINTS = 10
    RAW_SPEED_HISTORY_POINTS = 6
    # 10-minute sliding window for samples (bounds memory for long-lived cars)
    SAMPLE_WINDOW_SECONDS = 600.0
    MAX_INTERPOLATION_SECONDS = 0.5

    def __init__(self, id: int, config: Config):
        self.id = id
        self.state = CarState()
        self.kalman_filter = KalmanFilterWrapper(process_noise=0.1, measurement_noise=1.0)
        self.config = config

    def update(
        self,
        location: Tuple[float, float],
        timestamp: float,
        bbox: Tuple[float, float, float, float],
    ) -> float:
        """Update the car's state with new location data.

        Returns the previous update timestamp (for explicit passing to stop detector).
        """
        prev_timestamp = self.state.last_update_time
        self._update_location(location, timestamp)
        self._update_speed()
        self._update_movement_status()
        self._update_parked_status()
        self.state.bbox = bbox
        self._record_sample(timestamp)
        return prev_timestamp

    def _record_sample(self, timestamp: float) -> None:
        x, y = self.state.location
        x1, y1, x2, y2 = self.state.bbox
        self.state.samples.append(
            [
                float(timestamp),
                float(x),
                float(y),
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                float(self.state.raw_speed) if self.state.raw_speed_ready else None,
                float(self.state.speed),
            ]
        )
        # Trim samples older than the sliding window
        cutoff = timestamp - self.SAMPLE_WINDOW_SECONDS
        while self.state.samples and self.state.samples[0][0] < cutoff:
            self.state.samples.pop(0)

    def _update_location(self, location: Tuple[float, float], timestamp: float) -> None:
        """Update the car's location using Kalman filter."""
        # Calculate dt for accurate Kalman prediction
        dt = timestamp - self.state.last_update_time if self.state.last_update_time > 0 else None
        self.kalman_filter.predict(dt)
        smoothed_location = self.kalman_filter.update(np.array(location))
        self.state.location = (float(smoothed_location[0]), float(smoothed_location[1]))
        self.state.track.append((self.state.location, timestamp))
        self._trim_track(timestamp)
        self.state.last_update_time = timestamp

    def _trim_track(self, timestamp: float) -> None:
        cutoff = timestamp - self.TRACK_WINDOW_SECONDS
        drop_count = 0
        for _, sample_ts in self.state.track:
            if sample_ts >= cutoff:
                break
            drop_count += 1
        if drop_count:
            del self.state.track[:drop_count]

    @staticmethod
    def _velocities_from_track(track: List[Tuple[Point, float]]) -> np.ndarray:
        if len(track) < 2:
            return np.empty((0, 2), dtype=float)

        positions = np.array([pos for pos, _ in track], dtype=float)
        times = np.array([ts for _, ts in track], dtype=float)
        dt = np.diff(times)
        valid = dt > 1e-6
        if not np.any(valid):
            return np.empty((0, 2), dtype=float)

        deltas = np.diff(positions, axis=0)
        return deltas[valid] / dt[valid, np.newaxis]

    def _update_speed(self) -> None:
        """Calculate and update the car's velocity, raw speed, and smoothed speed."""
        history_length = min(len(self.state.track), self.SPEED_HISTORY_POINTS)
        if history_length > 2:
            recent_track = self.state.track[-history_length:]
            velocities = self._velocities_from_track(recent_track)
            if len(velocities) == 0:
                self.state.velocity = (0.0, 0.0)
                self.state.speed = 0.0
                self.state.raw_speed = 0.0
            else:
                median_velocity = np.median(velocities, axis=0)

                self.state.velocity = (float(median_velocity[0]), float(median_velocity[1]))
                self.state.speed = float(np.linalg.norm(median_velocity))

                # Calculate raw speed using the last 6 frames (median filters bbox jitter)
                if history_length >= self.RAW_SPEED_HISTORY_POINTS:
                    raw_track = self.state.track[-self.RAW_SPEED_HISTORY_POINTS :]
                    raw_velocities = self._velocities_from_track(raw_track)
                    if len(raw_velocities) == 0:
                        raw_speed = 0.0
                    else:
                        raw_speed = float(np.median(np.linalg.norm(raw_velocities, axis=1)))

                    # Apply light smoothing to raw speed. The first measurement starts the
                    # filter: blending it with the 0.0 placeholder would halve it.
                    raw_alpha = 0.5
                    if self.state.raw_speed_ready:
                        self.state.raw_speed = raw_alpha * raw_speed + (1 - raw_alpha) * self.state.raw_speed
                    else:
                        self.state.raw_speed = raw_speed
                        self.state.raw_speed_ready = True
        else:
            self.state.velocity = (0.0, 0.0)
            self.state.speed = 0.0
            self.state.raw_speed = 0.0
            self.state.raw_speed_ready = False

        # Apply low-pass filter to smoothed speed
        alpha = 0.3
        self.state.speed = alpha * self.state.speed + (1 - alpha) * self.state.prev_speed
        self.state.prev_speed = self.state.speed

    def _update_movement_status(self) -> None:
        """Update the car's movement status based on its speed (time-based)."""
        now = self.state.last_update_time
        if abs(self.state.speed) < self.config.max_movement_speed:
            self.state.motion.consecutive_moving_frames = 0
            self.state.motion.consecutive_stationary_frames += 1
            if self.state.motion.stationary_since == 0.0:
                self.state.motion.stationary_since = now
            self.state.motion.moving_since = 0.0
        else:
            self.state.motion.consecutive_moving_frames += 1
            self.state.motion.consecutive_stationary_frames = 0
            if self.state.motion.moving_since == 0.0:
                self.state.motion.moving_since = now
            self.state.motion.stationary_since = 0.0

    def get_direction(self) -> float:
        """Calculate horizontal direction from recent trajectory."""
        history_length = min(len(self.state.track), self.SPEED_HISTORY_POINTS)
        if history_length > 2:
            recent_track = self.state.track[-history_length:]
            velocities = self._velocities_from_track(recent_track)
            if len(velocities) == 0:
                return 0.0

            vx, vy = np.median(velocities, axis=0)
            total_movement = abs(vx) + abs(vy)

            if total_movement > 0:
                return float(vx / total_movement)
            else:
                return 0.0
        else:
            return 0.0

    def _update_parked_status(self) -> None:
        """Update the car's parked status based on its movement and speed (time-based)."""
        now = self.state.last_update_time
        # Time-based thresholds with frame-count fallback for backward compat
        parked_time = getattr(self.config, "parked_time_threshold", None) or 4.0
        unparked_time = getattr(self.config, "unparked_time_threshold", None) or 1.33

        if self.state.motion.is_parked:
            moving_elapsed = (now - self.state.motion.moving_since) if self.state.motion.moving_since > 0 else 0.0
            if moving_elapsed >= unparked_time or self.state.speed > self.config.unparked_speed_threshold:
                self.state.motion.is_parked = False
                self.state.motion.consecutive_stationary_frames = 0
                self.state.motion.stationary_since = 0.0
        else:
            stationary_elapsed = (
                (now - self.state.motion.stationary_since) if self.state.motion.stationary_since > 0 else 0.0
            )
            if stationary_elapsed >= parked_time:
                self.state.motion.is_parked = True
                self.state.motion.consecutive_moving_frames = 0
                self.state.motion.moving_since = 0.0

    def get_interpolated_bbox(self, current_ts: float) -> Tuple[float, float, float, float]:
        """Predict bbox position based on velocity and time since last YOLO update.

        Used for smooth visualization between detection frames. The velocity
        is in pixels/second, so we multiply by dt (seconds) to get pixel offset.
        """
        dt = current_ts - self.state.last_update_time
        # Don't extrapolate if no time has passed, or too far into future
        if dt <= 0 or dt > self.MAX_INTERPOLATION_SECONDS:
            return self.state.bbox

        vx, vy = self.state.velocity
        x1, y1, x2, y2 = self.state.bbox
        # Translate bbox by velocity * time
        return (x1 + vx * dt, y1 + vy * dt, x2 + vx * dt, y2 + vy * dt)

    def __repr__(self) -> str:
        return (
            f"Car {self.id} @ ({self.state.location[0]:.2f}, {self.state.location[1]:.2f}) "
            f"(Speed: {self.state.speed:.1f}px/s, Parked: {self.state.motion.is_parked})"
        )


class CarTracker:
    def __init__(self, config: Config, db: Database):
        self.cars: Dict[int, Car] = {}
        self.config = config
        self.db = db
        self.last_seen: Dict[int, float] = {}
        self.prev_timestamps: Dict[int, float] = {}
        self.current_frame_car_ids: set[int] = set()
        self.persistence_threshold = 10.0  # seconds

        # Initialize tracer once for better performance
        from stopsign.telemetry import get_tracer

        self._tracer = get_tracer("stopsign.vehicle_tracking")

    def update_cars(self, boxes: List, timestamp: float, frame: np.ndarray) -> None:
        current_car_ids: set[int] = set()

        for box in boxes:
            if box.id is None:
                continue
            try:
                car_id = int(box.id.item())
                current_car_ids.add(car_id)
                x, y, w, h = box.xywh[0]
                location = (float(x), float(y))
                # Convert XYWH (center) to XYXY (corners) for drawing
                x1 = float(x - w / 2)
                y1 = float(y - h / 2)
                x2 = float(x + w / 2)
                y2 = float(y + h / 2)
                bbox = (x1, y1, x2, y2)

                if car_id not in self.cars:
                    self.cars[car_id] = Car(id=car_id, config=self.config)

                    # Emit telemetry for new vehicle tracking started
                    try:
                        with self._tracer.start_as_current_span("vehicle_tracking_started") as span:
                            span.set_attribute("vehicle.id", car_id)
                            span.set_attribute("vehicle.initial_location_x", location[0])
                            span.set_attribute("vehicle.initial_location_y", location[1])
                            span.set_attribute("vehicle.bbox_width", bbox[2])
                            span.set_attribute("vehicle.bbox_height", bbox[3])
                    except Exception as e:
                        logger.warning(f"Failed to emit vehicle_tracking_started telemetry: {e}")

                prev_ts = self.cars[car_id].update(location, timestamp, bbox)
                self.prev_timestamps[car_id] = prev_ts
                self.last_seen[car_id] = timestamp
            except Exception as e:
                logger.error(f"Error updating car {box.id}: {str(e)}")

        # Expose which cars were detected this frame (for stop detection gating)
        self.current_frame_car_ids = current_car_ids

        # Handle cars no longer tracked
        for car_id in list(self.cars.keys()):
            if car_id not in current_car_ids:
                if timestamp - self.last_seen[car_id] > self.persistence_threshold:
                    self.remove_car(car_id)

    def remove_car(self, car_id: int) -> None:
        del self.cars[car_id]
        del self.last_seen[car_id]
        self.prev_timestamps.pop(car_id, None)

    def get_cars(self) -> Dict[int, Car]:
        return self.cars


class StopDetector:
    # Max time a car can be in_zone before we treat it as parking, not a pass
    ZONE_TIMEOUT_SECONDS = 60.0
    APPROACH_MIN_PROGRESS_PX = 20.0
    # Movement needed before a track counts as approaching rather than jittering in place
    CAPTURE_MIN_APPROACH_PX = 5.0
    # How far off the approach axis (in multiples of the roadway's own half-width) a
    # vehicle may sit and still be treated as traffic approaching the junction.
    CORRIDOR_HALF_WIDTH_FACTOR = 2.0

    def __init__(self, config: Config, db: Database):
        self.config = config
        self.db = db
        self.stop_zone: Optional[np.ndarray] = None  # Will be set when dimensions are known
        self.pre_stop_line_proc: Optional[np.ndarray] = None
        self.capture_line_proc: Optional[np.ndarray] = None
        self.in_zone_frame_threshold = config.in_zone_frame_threshold
        self.out_zone_frame_threshold = config.out_zone_frame_threshold
        self.in_zone_time_threshold = getattr(config, "in_zone_time_threshold", 0.2)
        self.out_zone_time_threshold = getattr(config, "out_zone_time_threshold", 0.2)
        self.stop_speed_threshold = config.stop_speed_threshold
        self._video_analyzer = None  # Will be set by video analyzer

        # Initialize tracer once for better performance
        from stopsign.telemetry import get_tracer

        self._tracer = get_tracer("stopsign.vehicle_tracking")

    def set_video_analyzer(self, video_analyzer):
        """Set reference to video analyzer for coordinate conversion."""
        self._video_analyzer = video_analyzer
        try:
            self._initialize_geometry()
            print(f"Stop geometry initialized with {len(self.config.stop_zone)} points")
        except ValueError as e:
            # Video dimensions not available yet - will be created when first frame is processed
            print(f"Stop geometry initialization deferred: {e}")
            self._reset_geometry()

    def _get_dimensions_snapshot(self) -> Optional[Dict[str, Dict[str, int]]]:
        raw_width = None
        raw_height = None

        if self._video_analyzer is not None:
            raw_width = getattr(self._video_analyzer, "raw_width", None)
            raw_height = getattr(self._video_analyzer, "raw_height", None)

            if raw_width is None or raw_height is None:
                coord_info = self._video_analyzer.get_coordinate_info()
                if coord_info:
                    raw_resolution = coord_info.get("raw_resolution", {})
                    raw_width = raw_resolution.get("width")
                    raw_height = raw_resolution.get("height")

        if raw_width is None or raw_height is None:
            return None

        cropped_width = int(raw_width * (1.0 - 2 * self.config.crop_side))
        cropped_height = int(raw_height * (1.0 - self.config.crop_top))
        processed_width = int(cropped_width * self.config.scale)
        processed_height = int(cropped_height * self.config.scale)

        return {
            "raw": {"width": raw_width, "height": raw_height},
            "cropped": {"width": cropped_width, "height": cropped_height},
            "processed": {"width": processed_width, "height": processed_height},
        }

    def _build_raw_payload(self, car: Car) -> dict:
        samples = [list(sample) for sample in car.state.samples]
        capture_reason = car.state.capture.capture_reason
        if not car.state.capture.image_path and capture_reason == "not_attempted":
            capture_reason = "not_triggered"
        summary = {
            "entry_time": car.state.zone.entry_time,
            "exit_time": car.state.zone.exit_time,
            "time_in_zone": car.state.zone.time_in_zone,
            "stop_duration": car.state.zone.stop_duration,
            "min_speed": car.state.zone.min_speed,
            "stop_position": [float(car.state.zone.stop_position[0]), float(car.state.zone.stop_position[1])],
            "image_path": car.state.capture.image_path,
            "capture_reason": capture_reason,
            "clip_path": None,
        }

        capture = {
            "bbox": list(car.state.capture.bbox) if car.state.capture.bbox else None,
            "crop_rect": list(car.state.capture.crop_rect) if car.state.capture.crop_rect else None,
            "padding_factor": CROP_PADDING_FACTOR,
            "reason": capture_reason,
        }

        config_snapshot = self.config.get_snapshot()

        model_snapshot = {}
        if self._video_analyzer is not None:
            try:
                model_snapshot = self._video_analyzer.get_model_snapshot()
            except Exception as e:
                logger.debug(f"Failed to capture model snapshot: {e}")

        dimensions = self._get_dimensions_snapshot() or {}

        payload = {
            "version": 1,
            "coordinate_space": "processed",
            "sample_schema": RAW_SAMPLE_SCHEMA,
            "samples": samples,
            "summary": summary,
            "capture": capture,
            "dimensions": dimensions,
            "config_snapshot": config_snapshot,
            "model_snapshot": model_snapshot,
            "raw_complete": True,
        }

        return payload

    def _estimate_stream_lag_at_exit(self) -> tuple[int | None, float | None]:
        """Estimate processed-stream FIFO lag using queue depth at pass exit."""
        try:
            if self._video_analyzer is None:
                return None, None
            redis_client = getattr(self._video_analyzer, "redis_client", None)
            if redis_client is None:
                return None, None

            depth = int(redis_client.llen(PROCESSED_FRAME_KEY) or 0)
            fps = float(getattr(self.config, "fps", 15) or 15)
            if not math.isfinite(fps) or fps <= 0:
                fps = 15.0

            lag_est = max(0.0, depth / fps)
            return depth, lag_est
        except Exception as e:
            logger.debug("Failed to estimate stream lag at pass exit: %s", e)
            return None, None

    def _create_stop_zone(self) -> np.ndarray:
        # Get processing coordinates from video analyzer
        if self._video_analyzer is None:
            raise ValueError("Video analyzer not set. Call set_video_analyzer first.")

        if not self.config.stop_zone:
            raise ValueError("No stop zone configured in config")

        if len(self.config.stop_zone) != 4:
            raise ValueError(f"Stop zone must have exactly four points, got {len(self.config.stop_zone)}")

        # Check if video analyzer has dimensions set yet
        if self._video_analyzer.raw_width is None or self._video_analyzer.raw_height is None:
            raise ValueError(
                "Video dimensions not yet detected. Stop zone will be created after video dimensions are available."
            )

        stop_zone_polygon = []
        for i, point in enumerate(self.config.stop_zone):
            if point is None:
                raise ValueError(f"Stop zone point {i + 1} is None. Stop zone: {self.config.stop_zone}")
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"Stop zone point {i + 1} must be a [x, y] pair, got: {point}")
            x, y = point
            proc_x, proc_y = self._video_analyzer.raw_to_processing_coordinates(x, y)
            stop_zone_polygon.append([proc_x, proc_y])

        return np.array(stop_zone_polygon, dtype=np.float32)

    def _initialize_geometry(self) -> None:
        if self._video_analyzer is None:
            raise ValueError("Video analyzer not set. Call set_video_analyzer first.")

        self.stop_zone = self._create_stop_zone()
        self.pre_stop_line_proc = self._convert_line_to_processing(self.config.pre_stop_line)
        self.capture_line_proc = self._convert_line_to_processing(self.config.capture_line)

    def _reset_geometry(self) -> None:
        self.stop_zone = None
        self.pre_stop_line_proc = None
        self.capture_line_proc = None

    def _convert_line_to_processing(self, raw_line: List[Point]) -> np.ndarray:
        if self._video_analyzer is None:
            raise ValueError("Video analyzer not set. Cannot convert line to processing coordinates.")

        if self._video_analyzer.raw_width is None or self._video_analyzer.raw_height is None:
            raise ValueError("Video dimensions not yet detected. Line conversion deferred.")

        processed: list[list[float]] = []
        for raw_x, raw_y in raw_line:
            proc_x, proc_y = self._video_analyzer.raw_to_processing_coordinates(raw_x, raw_y)
            processed.append([proc_x, proc_y])

        if processed[0] == processed[1]:
            raise ValueError("Detection line points collapse to zero length after coordinate conversion")

        return np.array(processed, dtype=np.float32)

    def _get_car_polygon(self, bbox: Tuple[float, float, float, float]) -> np.ndarray:
        # bbox is XYXY format (x1, y1, x2, y2) - corner coordinates
        x1, y1, x2, y2 = bbox
        bbox_polygon = np.array(
            [
                [x1, y1],  # Top-left
                [x2, y1],  # Top-right
                [x2, y2],  # Bottom-right
                [x1, y2],  # Bottom-left
            ],
            dtype=np.float32,
        )
        return bbox_polygon

    def _check_polygon_intersection(self, poly1: np.ndarray, poly2: np.ndarray) -> bool:
        # Ensure polygons are convex and in the correct format
        poly1 = poly1.astype(np.float32).reshape(-1, 2)
        poly2 = poly2.astype(np.float32).reshape(-1, 2)

        # Check if polygons have at least 3 points
        if poly1.shape[0] < 3 or poly2.shape[0] < 3:
            logger.warning(f"Invalid polygon shape: poly1 {poly1.shape}, poly2 {poly2.shape}")
            return False

        try:
            retval, _ = cv2.intersectConvexConvex(poly1, poly2)
            return retval > 0
        except cv2.error as e:
            logger.error(f"OpenCV error in intersectConvexConvex: {str(e)}")
            logger.debug(f"poly1: {poly1}")
            logger.debug(f"poly2: {poly2}")
            return False

    @staticmethod
    def _polygon_crosses_line(polygon: np.ndarray, line: Optional[np.ndarray]) -> bool:
        if line is None:
            return False

        reshaped = polygon.reshape(-1, 2)
        if reshaped.size == 0:
            return False

        (x1, y1), (x2, y2) = line
        dx = x2 - x1
        dy = y2 - y1

        sides: list[float] = []
        for vx, vy in reshaped:
            value = dx * (vy - y1) - dy * (vx - x1)
            if abs(value) < 1e-6:
                # Treat touching the line as a crossing
                return True
            sides.append(value)

        has_positive = any(value > 0 for value in sides)
        has_negative = any(value < 0 for value in sides)

        return has_positive and has_negative

    def _trajectory_approaches_stop_zone(self, car: Car, in_stop_zone: bool) -> bool:
        if not in_stop_zone or self.stop_zone is None or self.pre_stop_line_proc is None:
            return False

        recent_track = car.state.track[-30:]
        if len(recent_track) < 2:
            return False

        stop_center = np.mean(self.stop_zone, axis=0)
        pre_stop_center = np.mean(self.pre_stop_line_proc, axis=0)
        approach_vector = stop_center - pre_stop_center
        approach_norm = float(np.linalg.norm(approach_vector))
        if approach_norm < 1e-6:
            return False

        unit_approach = approach_vector / approach_norm
        start = np.array(recent_track[0][0], dtype=float)
        end = np.array(recent_track[-1][0], dtype=float)
        progress = float(np.dot(end - start, unit_approach))

        return progress >= self.APPROACH_MIN_PROGRESS_PX

    def _has_pre_stop_approach(self, car: Car, car_polygon: np.ndarray, in_stop_zone: bool) -> bool:
        crossed_pre_stop_line = self._polygon_crosses_line(car_polygon, self.pre_stop_line_proc)
        if crossed_pre_stop_line and not in_stop_zone:
            return True
        return self._trajectory_approaches_stop_zone(car, in_stop_zone)

    def _past_capture_line(self, location: Tuple[float, float]) -> bool:
        """Is this point on the stop-zone side of the capture line?"""
        if self.capture_line_proc is None or self.stop_zone is None:
            return False
        zone_center = np.mean(self.stop_zone, axis=0)
        return self._side_of_capture_line(location) * self._side_of_capture_line(zone_center) > 0

    def _side_of_capture_line(self, point) -> float:
        (x1, y1), (x2, y2) = self.capture_line_proc
        return float((x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1))

    def _approaching_stop_zone(self, car: Car) -> bool:
        """Is the vehicle upstream of the zone centre and moving along the approach?

        Both halves matter. A vehicle past the middle of the intersection is not
        approaching anything - that includes a vehicle photographed on an earlier pass
        whose track is still alive while it drives off - and a vehicle moving against
        the approach direction is traffic going the other way.
        """
        if self.stop_zone is None or self.pre_stop_line_proc is None:
            return False

        recent_track = car.state.track[-30:]
        if len(recent_track) < 2:
            return False

        approach_vector = np.mean(self.stop_zone, axis=0) - np.mean(self.pre_stop_line_proc, axis=0)
        approach_norm = float(np.linalg.norm(approach_vector))
        if approach_norm < 1e-6:
            return False
        unit_approach = approach_vector / approach_norm

        start = np.array(recent_track[0][0], dtype=float)
        end = np.array(recent_track[-1][0], dtype=float)
        travelled = float(np.dot(end - start, unit_approach))
        to_zone_centre = float(np.dot(np.mean(self.stop_zone, axis=0) - end, unit_approach))

        return travelled >= self.CAPTURE_MIN_APPROACH_PX and to_zone_centre > 0

    def _in_approach_corridor(self, point) -> bool:
        """Is this point on the roadway band the two configured lines are drawn across?

        The stop zone and the pre-stop line both span the approach roadway, so the widest
        of the two is the road's own width at this point. A vehicle further out than that
        is not approaching the junction - it is somewhere else in the scene (a driveway,
        a side street, the far pavement) and must not be photographed as if it were
        traffic. Measured against stored late-track captures, real vehicles sit within
        1.8 of this half-width; a track crossing well clear of the roadway sits at ~3.5.
        """
        if self.stop_zone is None or self.pre_stop_line_proc is None:
            return False

        approach_vector = np.mean(self.stop_zone, axis=0) - np.mean(self.pre_stop_line_proc, axis=0)
        approach_norm = float(np.linalg.norm(approach_vector))
        if approach_norm < 1e-6:
            return False
        perpendicular = np.array([-approach_vector[1], approach_vector[0]]) / approach_norm

        zone_centre = np.mean(self.stop_zone, axis=0)
        halves = [
            max(abs(float(np.dot(vertex - zone_centre, perpendicular))) for vertex in self.stop_zone),
            max(abs(float(np.dot(vertex - zone_centre, perpendicular))) for vertex in self.pre_stop_line_proc),
        ]
        road_half_width = max(halves)
        if road_half_width < 1e-6:
            return False

        lateral = abs(float(np.dot(np.asarray(point, dtype=float) - zone_centre, perpendicular)))
        return lateral <= self.CORRIDOR_HALF_WIDTH_FACTOR * road_half_width

    def _should_capture(self, car: Car, car_polygon: np.ndarray) -> bool:
        """Is this frame's view of the vehicle the one to keep?

        The configured capture line is the intended shot: the approach was observed, so
        the vehicle crosses the line and is photographed side-on there. A track acquired
        after that line - the tracker missed the approach, which is a third of passes,
        most of them after dark - can never cross it, and the pass it produces is real,
        so it gets the first usable view instead of no picture at all. Both paths need
        the vehicle heading towards the stop zone within the approach corridor, which is
        what keeps exit-angle, wrong-way and off-roadway crops out.
        """
        if car.state.capture.latched:
            return False
        if car.state.zone.passed_pre_stop and self._polygon_crosses_line(car_polygon, self.capture_line_proc):
            return True
        return (
            self._past_capture_line(car.state.location)
            and self._approaching_stop_zone(car)
            and self._in_approach_corridor(car.state.location)
        )

    def capture_if_approaching(self, car: Car, timestamp: float, frame: np.ndarray) -> bool:
        """Photograph a moving vehicle whose track has not cleared the parked gate yet.

        The analyzer only runs the stop-zone logic for cars it no longer judges parked,
        and a track acquired mid-approach starts out parked until it has moved long
        enough to clear that gate. Waiting for it costs the picture: replayed over 600
        stored late-track passes, photographing from the first evaluated frame recovers
        577 of them and waiting for the gate recovers 451. This runs the capture
        decision alone - no zone state, no pass, nothing recorded - for those cars.
        """
        if car.state.capture.image_captured or car.state.capture.latched:
            return False
        if self.capture_line_proc is None or self.stop_zone is None:
            return False
        if not self._should_capture(car, self._get_car_polygon(car.state.bbox)):
            return False
        self.capture_car_image(car, timestamp, frame)
        return True

    def _score_current_trajectory(self, car: Car, samples: list[list[float]] | None = None) -> TrajectoryScore:
        if self.stop_zone is None or self.pre_stop_line_proc is None:
            return TrajectoryScore(False, "bad_geometry")

        return score_samples(
            samples if samples is not None else car.state.samples,
            RAW_SAMPLE_SCHEMA,
            self.stop_zone,
            self.pre_stop_line_proc,
            stop_speed_threshold=self.stop_speed_threshold,
            min_zone_time_sec=self.in_zone_time_threshold,
            max_zone_time_sec=self.ZONE_TIMEOUT_SECONDS,
            min_approach_progress_px=self.APPROACH_MIN_PROGRESS_PX,
        )

    @staticmethod
    def _apply_trajectory_score(car: Car, score: TrajectoryScore) -> None:
        car.state.zone.entry_time = score.entry_time
        car.state.zone.exit_time = score.exit_time
        car.state.zone.time_in_zone = score.time_in_zone
        car.state.zone.stop_duration = score.stop_duration
        if score.min_speed is not None:
            car.state.zone.min_speed = score.min_speed

    def _track_quality(self, car: Car) -> float:
        """Share of detector runs during the zone interval that found this car.

        Counted against the runs the detector actually made, not a nominal 15 fps:
        the analyzer detects on the newest frame, so its rate follows host load, and
        a fixed denominator would turn a busy host into lost Full Stops.
        """
        entry, exit_ = car.state.zone.entry_time, car.state.zone.exit_time
        hits = sum(1 for sample in car.state.samples if entry <= sample[0] <= exit_)
        runs = None
        analyzer = self._video_analyzer
        counter = getattr(analyzer, "detections_between", None)
        if callable(counter) and exit_ >= entry > 0:
            runs = counter(entry, exit_)
        if not runs:
            runs = max(car.state.zone.time_in_zone * 15.0, 1.0)
        return float(min(1.0, hits / runs))

    def _update_stop_duration(self, car: Car, timestamp: float, prev_timestamp: float) -> None:
        if not car.state.raw_speed_ready:
            return  # speed unknown yet: neither stopped nor moving
        if car.state.raw_speed <= self.stop_speed_threshold:
            if car.state.zone.stop_position == (0.0, 0.0):
                car.state.zone.stop_position = car.state.location
            # Clamp prev_timestamp to entry_time so we never count time before zone entry
            entry = car.state.zone.entry_time
            if prev_timestamp <= 0 or entry <= 0:
                dt = 0.0
            else:
                dt = timestamp - max(prev_timestamp, entry)
            car.state.zone.stop_duration += dt
        else:
            car.state.zone.stop_position = (0.0, 0.0)

    def _retry_pending_pass(self, car: Car) -> bool:
        """Retry a completed pass whose durable admission previously failed."""
        payload = car.state.pending_pass_kwargs
        if payload is None:
            return False
        try:
            pass_key = enqueue_pass(payload)
        except Exception as exc:  # noqa: BLE001 - keep the completion attached to the track
            logger.error("Completed pass is still not durably admitted for car_id=%s: %s", car.id, exc)
            analyzer = self._video_analyzer
            if analyzer is not None:
                try:
                    analyzer.increment_exception_counter("PassOutboxError", "retry_enqueue_pass")
                except Exception:
                    pass
            return True
        logger.info("Previously rejected vehicle pass durably queued: key=%s vehicle_id=%s", pass_key, car.id)
        car.state.pending_pass_kwargs = None
        self._reset_car_state(car)
        return True

    def update_car_stop_status(
        self, car: Car, timestamp: float, frame: np.ndarray, prev_timestamp: float = 0.0
    ) -> None:
        if self._retry_pending_pass(car):
            return
        # Lazy initialization of geometry once video dimensions are available
        if self._video_analyzer is not None and (
            self.stop_zone is None or self.pre_stop_line_proc is None or self.capture_line_proc is None
        ):
            if self._video_analyzer.raw_width is not None and self._video_analyzer.raw_height is not None:
                try:
                    self._initialize_geometry()
                    print(f"Stop geometry initialized with {len(self.config.stop_zone)} points and detection lines")
                except ValueError as e:
                    print(f"Failed to initialize stop geometry: {e}")
                    self._reset_geometry()
                    return
            else:
                return  # Still waiting for video dimensions

        # Skip if geometry still not available
        if self.stop_zone is None or self.pre_stop_line_proc is None or self.capture_line_proc is None:
            return

        car_polygon = self._get_car_polygon(car.state.bbox)

        # Check if car is in stop zone
        in_stop_zone = self._check_polygon_intersection(car_polygon, self.stop_zone)

        if not car.state.zone.passed_pre_stop and self._has_pre_stop_approach(car, car_polygon, in_stop_zone):
            car.state.zone.passed_pre_stop = True

        # Capture at the configured line once the approach has been seen, or at the
        # first usable view when the track was acquired past that line.
        if not car.state.capture.image_captured and self._should_capture(car, car_polygon):
            self.capture_car_image(car, timestamp, frame)

        # Update consecutive frame counters and time-based debounce timestamps
        if in_stop_zone:
            car.state.zone.consecutive_in_frames += 1
            car.state.zone.consecutive_out_frames = 0
            car.state.zone.first_seen_out_zone = 0.0
            if car.state.zone.first_seen_in_zone == 0.0:
                car.state.zone.first_seen_in_zone = timestamp
        else:
            car.state.zone.consecutive_out_frames += 1
            car.state.zone.consecutive_in_frames = 0
            car.state.zone.first_seen_in_zone = 0.0
            if car.state.zone.first_seen_out_zone == 0.0:
                car.state.zone.first_seen_out_zone = timestamp

        # Time-based state transitions with minimum observation guard
        in_zone_elapsed = (
            (timestamp - car.state.zone.first_seen_in_zone) if car.state.zone.first_seen_in_zone > 0 else 0.0
        )
        out_zone_elapsed = (
            (timestamp - car.state.zone.first_seen_out_zone) if car.state.zone.first_seen_out_zone > 0 else 0.0
        )

        if in_zone_elapsed >= self.in_zone_time_threshold and car.state.zone.consecutive_in_frames >= 2:
            if not car.state.zone.in_zone:
                car.state.zone.in_zone = True
                car.state.zone.entry_time = timestamp
                logger.debug(f"Car {car.id} has entered the stop zone at {timestamp}")

                # Emit telemetry for vehicle entering stop zone
                try:
                    with self._tracer.start_as_current_span("vehicle_zone_entered") as span:
                        span.set_attribute("vehicle.id", car.id)
                        span.set_attribute("vehicle.entry_time", timestamp)
                        span.set_attribute("vehicle.speed_at_entry", car.state.raw_speed)
                        span.set_attribute("vehicle.location_x", car.state.location[0])
                        span.set_attribute("vehicle.location_y", car.state.location[1])
                except Exception as e:
                    logger.warning(f"Failed to emit vehicle_zone_entered telemetry: {e}")
        elif out_zone_elapsed >= self.out_zone_time_threshold and car.state.zone.consecutive_out_frames >= 2:
            if car.state.zone.in_zone:
                car.state.zone.in_zone = False
                car.state.zone.exit_time = timestamp
                car.state.zone.time_in_zone = car.state.zone.exit_time - car.state.zone.entry_time
                logger.debug(f"Car {car.id} has exited the stop zone at {timestamp}")

                trajectory_score = self._score_current_trajectory(car)
                if not trajectory_score.would_record_pass:
                    logger.info(
                        "Trajectory scorer skipped car_id=%s reason=%s time_in_zone=%.2fs progress=%.1fpx samples=%d",
                        car.id,
                        trajectory_score.reason,
                        trajectory_score.time_in_zone,
                        trajectory_score.approach_progress,
                        trajectory_score.zone_sample_count,
                    )
                    self._reset_car_state(car)
                    return

                self._apply_trajectory_score(car, trajectory_score)

                # Emit business telemetry for completed vehicle pass
                try:
                    with self._tracer.start_as_current_span("vehicle_pass_completed") as span:
                        span.set_attribute("vehicle.id", car.id)
                        span.set_attribute("vehicle.time_in_zone", car.state.zone.time_in_zone)
                        span.set_attribute("vehicle.stop_duration", car.state.zone.stop_duration)
                        span.set_attribute("vehicle.min_speed", car.state.zone.min_speed)
                        span.set_attribute("vehicle.has_image", bool(car.state.capture.image_path))
                        span.set_attribute("vehicle.entry_time", car.state.zone.entry_time)
                        span.set_attribute("vehicle.exit_time", car.state.zone.exit_time)
                except Exception as e:
                    logger.warning(f"Failed to emit vehicle_pass_completed telemetry: {e}")

                # Compute robust min speed from collected samples (5th percentile)
                samples = car.state.zone.speed_samples
                if trajectory_score.min_speed is not None:
                    car.state.zone.min_speed = trajectory_score.min_speed
                elif len(samples) >= 3:
                    car.state.zone.min_speed = float(np.percentile(samples, 5))
                elif samples:
                    car.state.zone.min_speed = min(samples)

                # --- Signal quality features ---
                entry_speed: float | None = None
                decel_score: float | None = None
                track_quality: float | None = None
                stop_pos_x: float | None = None
                stop_pos_y: float | None = None

                if samples:
                    entry_speed = float(samples[0])
                    sp = car.state.zone.stop_position
                    stop_pos_x = float(sp[0])
                    stop_pos_y = float(sp[1])

                if len(samples) >= 4:
                    t = list(range(len(samples)))
                    slope = float(np.polyfit(t, samples, 1)[0])
                    # Normalise slope by entry speed so it's scale-independent
                    decel_score = slope / entry_speed if entry_speed and entry_speed > 0 else 0.0
                    track_quality = self._track_quality(car)
                stream_queue_depth_exit, stream_lag_est_sec = self._estimate_stream_lag_at_exit()
                raw_payload = None
                sample_count = 0
                try:
                    raw_payload = self._build_raw_payload(car)
                    sample_count = len(car.state.samples)
                except Exception as e:
                    logger.error("Failed to build raw payload for car_id=%s: %s", car.id, e)

                # Save data to the database. Images are only captured at the configured
                # capture line; a recovered late track should not save an exit-angle crop.
                capture_reason = car.state.capture.capture_reason
                if not car.state.capture.image_path and capture_reason == "not_attempted":
                    capture_reason = "not_triggered"
                pass_kwargs = {
                    "vehicle_id": car.id,
                    "time_in_zone": car.state.zone.time_in_zone,
                    "stop_duration": car.state.zone.stop_duration,
                    "min_speed": car.state.zone.min_speed,
                    "image_path": car.state.capture.image_path,
                    "capture_reason": capture_reason,
                    "entry_time": car.state.zone.entry_time,
                    "exit_time": car.state.zone.exit_time,
                    "entry_speed": entry_speed,
                    "event_time": car.state.zone.exit_time,
                    "decel_score": decel_score,
                    "track_quality": track_quality,
                    "stop_pos_x": stop_pos_x,
                    "stop_pos_y": stop_pos_y,
                    "stream_queue_depth_exit": stream_queue_depth_exit,
                    "stream_lag_est_sec": stream_lag_est_sec,
                    "raw_payload": raw_payload,
                    "sample_count": sample_count,
                    "raw_complete": raw_payload.get("raw_complete", False) if raw_payload else False,
                }

                # Admit the completed pass to the local durable outbox before
                # attempting any remote database write. The worker owns retries,
                # restart recovery, and idempotent acknowledgement.
                try:
                    pass_key = enqueue_pass(pass_kwargs)
                except Exception as e:
                    logger.exception(
                        "Failed to durably queue vehicle pass for car_id=%s; retaining completion on track: %s",
                        car.id,
                        e,
                    )
                    car.state.pending_pass_kwargs = pass_kwargs
                    analyzer = self._video_analyzer
                    if analyzer is not None:
                        try:
                            analyzer.increment_exception_counter("PassOutboxError", "enqueue_pass")
                        except Exception:
                            pass
                    return
                logger.info(
                    "Vehicle pass durably queued: key=%s vehicle_id=%s "
                    "time_in_zone=%.2fs stop_duration=%.2fs min_speed=%.2fpx/s "
                    "timestamp=%s",
                    pass_key,
                    car.id,
                    car.state.zone.time_in_zone,
                    car.state.zone.stop_duration,
                    car.state.zone.min_speed,
                    datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                )
                self._reset_car_state(car)

        if car.state.zone.in_zone:
            # Zone timeout: car in zone too long is parking, not a pass
            zone_elapsed = timestamp - car.state.zone.entry_time if car.state.zone.entry_time > 0 else 0.0
            if zone_elapsed > self.ZONE_TIMEOUT_SECONDS:
                logger.info(
                    f"Car {car.id} zone timeout ({zone_elapsed:.0f}s > {self.ZONE_TIMEOUT_SECONDS:.0f}s), "
                    f"treating as parked — no pass recorded"
                )
                self._reset_car_state(car)
                return
            self._update_stop_duration(car, timestamp, prev_timestamp)
            if car.state.raw_speed_ready:
                car.state.zone.speed_samples.append(car.state.raw_speed)

    def _reset_car_state(self, car: Car) -> None:
        car.state.zone = ZoneState()
        latched = car.state.capture.latched
        car.state.capture = CaptureState(latched=latched)
        car.state.motion = MotionState()
        car.state.samples = []
        logger.debug(f"Reset state for Car {car.id}")

    def is_in_capture_zone(self, bbox: Tuple[float, float, float, float]) -> bool:
        if self.capture_line_proc is None:
            return False

        car_polygon = self._get_car_polygon(bbox)
        return self._polygon_crosses_line(car_polygon, self.capture_line_proc)

    def capture_car_image(self, car: Car, timestamp: float, frame: np.ndarray) -> None:
        car.state.capture.capture_reason = "capture_attempted"
        image_path = save_vehicle_image(
            frame=frame,
            timestamp=timestamp,
            bbox=car.state.bbox,
            db=self.db,
        )
        if image_path:
            # Local save succeeded (archive upload is async and trailing). Record the
            # real local path so the pass is honest and visible in live stats.
            car.state.capture.image_captured = True
            car.state.capture.latched = True
            car.state.capture.capture_reason = "captured"
            car.state.capture.image_path = image_path
            car.state.capture.bbox = tuple(float(v) for v in car.state.bbox)
            car.state.capture.crop_rect = compute_crop_rect(car.state.bbox, frame.shape[1], frame.shape[0])
        else:
            # Local save failed. Do NOT masquerade as a successful capture: leave the
            # path empty (the pass is recorded without an image) and surface the
            # failure loudly via the health signal so the next hardening pass can alert.
            car.state.capture.capture_reason = "local_save_failed"
            logger.error(
                "Vehicle image LOCAL save failed for car_id=%s; pass recorded without image",
                car.id,
            )
