import json
import logging
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import cv2
import numpy as np
import psutil
import pytz
import redis
from prometheus_client import Counter
from prometheus_client import Gauge
from prometheus_client import Histogram
from prometheus_client import start_http_server
from redis import Redis
from redis import exceptions as redis_exceptions

from stopsign.onnx_detector import OnnxYoloDetector

# Debug telemetry issues
try:
    from stopsign import debug_otel  # This will patch OpenTelemetry for debugging  # noqa: F401
except ImportError:
    pass  # debug_otel.py not available, continue without debug

from stopsign.config import Config
from stopsign.coordinate_transform import Resolution
from stopsign.database import Database
from stopsign.frame_codec import HEADER_MIN_LEN
from stopsign.frame_codec import LEGACY_MAGIC
from stopsign.frame_codec import frame_metadata_error
from stopsign.frame_codec import pack_frame
from stopsign.frame_codec import unpack_frame
from stopsign.image_storage import start_upload_worker
from stopsign.pass_spool import start_pass_outbox_worker
from stopsign.service_status import VideoAnalyzerStatusMixin
from stopsign.settings import ANALYZER_BOOT_TS_KEY
from stopsign.settings import ANALYZER_LAST_FRAME_AT_KEY
from stopsign.settings import ANALYZER_LAST_INFERENCE_AT_KEY
from stopsign.settings import ANALYZER_STALL_KEY
from stopsign.settings import DB_URL
from stopsign.settings import FRAME_METADATA_KEY
from stopsign.settings import PROCESSED_FRAME_KEY
from stopsign.settings import PROCESSED_FRAME_SHAPE_KEY
from stopsign.settings import PROMETHEUS_PORT
from stopsign.settings import RAW_FRAME_KEY
from stopsign.settings import REDIS_URL
from stopsign.settings import YOLO_DEVICE
from stopsign.settings import YOLO_MODEL_NAME
from stopsign.telemetry import get_tracer
from stopsign.telemetry import setup_video_analyzer_telemetry
from stopsign.tracking import Car
from stopsign.tracking import CarTracker
from stopsign.tracking import StopDetector

# Load environment variables
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MIN_BUFFER_LENGTH = 30
MAX_ERRORS = 100
YOLO_MODEL_PATH = os.path.join("/app/models", YOLO_MODEL_NAME)

# Analyzer catch-up policy: if the popped frame is too old compared
# to wall-clock (capture_ts), skip ahead by trimming the raw queue so that
# we process the most recent frames. This prevents long "time-to-fresh"
# after upstream stalls.
ANALYZER_CATCHUP_SEC = float(os.getenv("ANALYZER_CATCHUP_SEC", "15"))
ANALYZER_CATCHUP_KEEP_N = int(os.getenv("ANALYZER_CATCHUP_KEEP_N", "30"))  # keep last N newest frames
ANALYZER_HEALTH_PORT = int(os.getenv("ANALYZER_HEALTH_PORT", "8081"))
ANALYZER_STALL_SEC = float(os.getenv("ANALYZER_STALL_SEC", "120"))

RAW_HEADER_MAGIC = LEGACY_MAGIC
RAW_HEADER_MIN_LEN = HEADER_MIN_LEN
RELEASE_GENERATION = os.getenv("RELEASE_GENERATION")
if not RELEASE_GENERATION or RELEASE_GENERATION == "unknown":
    RELEASE_GENERATION = os.getenv("SOURCE_COMMIT", "unknown")
PROJECT_IDENTITY = os.getenv("PROJECT_IDENTITY", "stopsign")
ANALYZER_HEALTH_KEY = os.getenv("ANALYZER_HEALTH_KEY", "stopsign.analyzer.health")
ANALYZER_HEALTH_TTL_SEC = int(os.getenv("ANALYZER_HEALTH_TTL_SEC", "300"))


class VideoAnalyzer(VideoAnalyzerStatusMixin):
    def __init__(self, config: Config, db: Database):
        # Initialize status tracking first
        super().__init__()

        # Service dependencies
        self.config = config
        self.db = db
        self.redis_client: Redis = redis.from_url(REDIS_URL)
        self.initialize_metrics()
        self.model = self.initialize_model()
        self.car_tracker = CarTracker(config, self.db)
        self.stop_detector = StopDetector(config, db)
        self._last_config_mtime = self.config.get_file_mtime()  # Track config file modification time
        self.frame_rate = 15
        self.frame_count = 0
        self.fps_frame_count = 0
        self.frame_buffer_size = self.config.frame_buffer_size
        self.last_processed_time = time.time()
        self.last_fps_update = time.time()
        self.stats_update_interval = 300  # Update stats every 5 minutes
        self.source_generation: Optional[str] = None
        self.last_consumed_seq: Optional[int] = None
        self.last_consumed_capture_ts: Optional[float] = None
        self.last_output_seq: Optional[int] = None
        self.last_output_capture_ts: Optional[float] = None
        self.last_inference_seq: Optional[int] = None
        self.last_inference_capture_ts: Optional[float] = None
        self.last_inference_at: Optional[float] = None
        self.stale_dropped_count = 0
        self.last_stage_reason = "starting"

        # Pipeline-health + error-handling state
        self._redis_error_backoff = 0.0  # grows 1s -> 30s while Redis is unreachable
        self._last_discard_log_ts = 0.0  # rate-limit undecodable-frame logs (once/60s)

        # YOLO timing - run every frame on GPU, can be throttled for CPU
        self.last_yolo_ts = 0.0
        self.min_yolo_interval = 0.0  # Run YOLO every frame (GPU can handle it)
        self.stats_queue = queue.Queue()
        self.frame_dimensions = self.get_frame_dimensions()

        # Initialize coordinate system tracking
        self.current_stream_resolution = None
        self.coordinate_transformer = None
        self._update_coordinate_system()

        # Track raw frame dimensions (will be set on first frame)
        self.raw_width = None
        self.raw_height = None

        # Debug mode flag - check if debug mode is enabled via Redis
        self.debug_mode = False
        self.check_debug_mode()

        # Initialize FPS counters for each stage
        self.incoming_fps_count = 0

        self.object_detection_fps_count = 0
        self.car_tracking_fps_count = 0
        self.visualization_fps_count = 0
        self.output_fps_count = 0

        # Set the interval for FPS logging (e.g., every 5 seconds)
        self.fps_log_interval = 5  # seconds
        self.last_fps_log_time = time.time()

        self._start_stats_update_thread()
        self._start_fps_logging_thread()  # Start FPS logging thread
        start_http_server(PROMETHEUS_PORT)
        self._start_health_server()
        self._start_stall_watchdog()

    def _publish_health(self, status: Optional[str] = None, reason: Optional[str] = None) -> None:
        """Publish truthful analyzer stage evidence without replacing legacy keys."""
        now = time.time()
        capture_age = max(0.0, now - self.last_output_capture_ts) if self.last_output_capture_ts is not None else None
        inference_age = max(0.0, now - self.last_inference_at) if self.last_inference_at is not None else None
        queue_depth = None
        try:
            queue_depth = int(self.redis_client.llen(RAW_FRAME_KEY))
        except Exception:
            pass
        if status is None:
            if self.last_consumed_seq is None or self.source_generation is None:
                status = "deferred"
                reason = reason or "waiting for complete source metadata"
            elif self.last_output_capture_ts is None:
                status = "deferred"
                reason = reason or "no processed frame evidence yet"
            elif capture_age is not None and capture_age > ANALYZER_CATCHUP_SEC:
                status = "failed"
                reason = reason or f"processed capture is {capture_age:.1f}s old"
            elif self.last_inference_at is None or (inference_age is not None and inference_age > ANALYZER_CATCHUP_SEC):
                status = "degraded"
                reason = reason or "no fresh successful inference evidence"
            else:
                status = "healthy"
                reason = reason or "processed frame and inference evidence are current"
        payload = {
            "schema_version": 2,
            "status": status,
            "release_generation": RELEASE_GENERATION,
            "project_identity": PROJECT_IDENTITY,
            "source_generation": self.source_generation,
            "last_consumed_seq": self.last_consumed_seq,
            "last_consumed_capture_ts": self.last_consumed_capture_ts,
            "last_output_seq": self.last_output_seq,
            "last_output_capture_ts": self.last_output_capture_ts,
            "last_inference_seq": self.last_inference_seq,
            "last_inference_capture_ts": self.last_inference_capture_ts,
            "last_inference_at": self.last_inference_at,
            "capture_age_seconds": capture_age,
            "inference_age_seconds": inference_age,
            "queue_depth": queue_depth,
            "stale_dropped_count": self.stale_dropped_count,
            # Share of published frames the detector ran on. Stop verdicts are calibrated at
            # every frame (15/s); eval/README.md "Findings" shows full stops lost below that.
            **self._detection_share_evidence(now),
            "reason": reason or self.last_stage_reason,
            "updated_at": now,
        }
        try:
            self.redis_client.set(ANALYZER_HEALTH_KEY, json.dumps(payload), ex=ANALYZER_HEALTH_TTL_SEC)
        except Exception:
            logger.debug("Could not publish analyzer health heartbeat", exc_info=True)

    def _start_stats_update_thread(self):
        def schedule_stats_update():
            while True:
                time.sleep(self.stats_update_interval)
                self.stats_queue.put("update_stats")

        thread = threading.Thread(target=schedule_stats_update, daemon=True)
        thread.start()

    def _start_fps_logging_thread(self):
        def log_fps():
            while True:
                time.sleep(self.fps_log_interval)
                current_time = time.time()
                elapsed = current_time - self.last_fps_log_time
                self.last_fps_log_time = current_time

                incoming_fps = self.incoming_fps_count / elapsed
                object_detection_fps = self.object_detection_fps_count / elapsed
                car_tracking_fps = self.car_tracking_fps_count / elapsed
                visualization_fps = self.visualization_fps_count / elapsed
                output_fps = self.output_fps_count / elapsed

                # Update Prometheus metrics
                self.analyzer_incoming_fps.set(incoming_fps)
                self.object_detection_fps.set(object_detection_fps)
                self.car_tracking_fps.set(car_tracking_fps)
                self.visualization_fps.set(visualization_fps)
                self.analyzer_output_fps.set(output_fps)

                # Reset counters after logging
                self.incoming_fps_count = 0
                self.object_detection_fps_count = 0
                self.car_tracking_fps_count = 0
                self.visualization_fps_count = 0
                self.output_fps_count = 0

        thread = threading.Thread(target=log_fps, daemon=True)
        thread.start()

    def check_debug_mode(self):
        """Check if debug mode is enabled via Redis flag."""
        try:
            debug_flag = self.redis_client.get("debug_zones_enabled")
            self.debug_mode = debug_flag == b"1" if debug_flag else False
        except Exception as e:
            logger.debug(f"Could not check debug mode: {e}")
            self.debug_mode = False

    def check_config_updates(self):
        """Check if config has been updated via Redis flag or file mtime."""
        try:
            # Check Redis flag for immediate updates
            update_flag = self.redis_client.get("config_updated")
            if update_flag == b"1":
                logger.info("Config update detected via Redis flag, reloading...")
                self.on_config_updated()
                # Clear the flag
                self.redis_client.set("config_updated", "0")
                self._last_config_mtime = self.config.get_file_mtime()
                return

            # Also check file mtime as backup (in case Redis flag was missed)
            current_mtime = self.config.get_file_mtime()
            if current_mtime > self._last_config_mtime:
                logger.info(f"Config file changed (mtime: {current_mtime}), reloading...")
                self.on_config_updated()
                self._last_config_mtime = current_mtime
        except Exception as e:
            logger.debug(f"Could not check config updates: {e}")

    def initialize_metrics(self):
        # Frame processing metrics
        self.frames_processed = Counter("frames_processed", "Number of frames processed")
        self.frame_processing_time = Histogram("frame_processing_time_seconds", "Time taken to process each frame")
        self.total_frame_time = Gauge("total_frame_time_seconds", "Total time taken for each frame")
        self.fps = Gauge("fps", "Frames processed per second")
        self.processed_buffer_size = Gauge("processed_frame_buffer_size", "Current size of the processed frame buffer")
        self.raw_buffer_size = Gauge("raw_frame_buffer_size", "Current size of the raw frame buffer")
        self.capture_lag_seconds = Gauge(
            "frame_capture_lag_seconds", "Lag between frame capture and analyzer processing"
        )

        # Error and performance metrics
        self.exception_counter = Counter("exceptions_total", "Total number of exceptions", ["type", "method"])
        self.frames_discarded = Counter("frames_discarded_total", "Frames skipped because they could not be decoded")
        # yolo_stale_frames_total (frames skipped because the analyzer was behind) is
        # retired: with the detection worker, skipping frames is normal operation.
        self.detector_frames_superseded = Counter(
            "detector_frames_superseded_total",
            "Frames replaced by a newer one before the detection worker got to them (normal under load)",
        )
        self.detector_frames_detected = Counter(
            "detector_frames_detected_total",
            "Frames the detection worker ran detection, tracking and stop logic on",
        )
        self.current_memory_usage = Gauge("current_memory_usage_bytes", "Current memory usage of the process")
        self.current_cpu_usage = Gauge("current_cpu_usage_percent", "Current CPU usage percentage of the process")

        # Redis metrics
        self.redis_op_latency = Histogram("redis_op_latency_sec", "Latency of Redis operations in seconds")

        # Model metrics
        self.model_inference_latency = Histogram("model_inference_latency_seconds", "Model latency")

        # Object tracking metrics
        self.cars_tracked = Gauge("cars_tracked", "Number of cars currently being tracked")
        self.cars_in_stop_zone = Gauge("cars_in_stop_zone", "Number of cars in the stop zone")

        # System metrics
        self.cpu_package_temp = Gauge("cpu_package_temp", "CPU package temperature")
        self.cpu_core_temp_avg = Gauge("cpu_core_temp_avg", "Average CPU core temperature")
        self.nvme_temp_avg = Gauge("nvme_temp_avg", "Average NVMe temperature")
        self.acpitz_temp = Gauge("acpitz_temp", "ACPI thermal zone temperature")

        # Image metrics
        self.avg_brightness = Gauge("avg_frame_brightness", "Average brightness of processed frames")
        self.contrast = Gauge("frame_contrast", "Contrast of processed frames")

        # Timing specific metrics
        self.visualization_time = Histogram("visualization_time_seconds", "Time taken to visualize the frame")
        self.object_detection_time = Histogram("object_detection_time_seconds", "Time taken for object detection")
        self.car_tracking_time = Histogram("car_tracking_time_seconds", "Time taken to update car tracking")
        self.stop_detection_time = Histogram("stop_detection_time_seconds", "Time to update stop detection")
        self.metadata_creation_time = Histogram("metadata_creation_time_seconds", "Time taken to create metadata")
        self.frame_encoding_time = Histogram("frame_encoding_time_seconds", "Time taken to encode the frame")

        # FPS metrics
        self.analyzer_incoming_fps = Gauge("analyzer_incoming_fps", "Analyzer incoming frames per second")
        self.object_detection_fps = Gauge("object_detection_fps", "Object detection frames per second")
        self.car_tracking_fps = Gauge("car_tracking_fps", "Car tracking frames per second")
        self.visualization_fps = Gauge("visualization_fps", "Visualization frames per second")
        self.analyzer_output_fps = Gauge("analyzer_output_fps", "Analyzed to Redis buffer frames per second")

    def update_temp_metrics(self):
        temps = psutil.sensors_temperatures()

        if "coretemp" in temps:
            cpu_temps = temps["coretemp"]
            self.cpu_package_temp.set(cpu_temps[0].current)  # Package id 0
            core_temps = [t.current for t in cpu_temps[1:]]  # All core temperatures
            if core_temps:
                self.cpu_core_temp_avg.set(sum(core_temps) / len(core_temps))

        if "nvme" in temps:
            nvme_temps = [t.current for t in temps["nvme"] if t.label == "Composite"]
            if nvme_temps:
                self.nvme_temp_avg.set(sum(nvme_temps) / len(nvme_temps))

        if "acpitz" in temps:
            if temps["acpitz"]:
                self.acpitz_temp.set(temps["acpitz"][0].current)

    def increment_exception_counter(self, exception_type: str, method: str):
        self.exception_counter.labels(type=exception_type, method=method).inc()

    def initialize_model(self):
        """Load ONNX YOLO model via OnnxYoloDetector."""
        logger.info("Loading ONNX model from %s", YOLO_MODEL_PATH)
        device = YOLO_DEVICE
        detector = OnnxYoloDetector(
            model_path=YOLO_MODEL_PATH,
            device=device,
            conf_thresh=float(os.getenv("YOLO_CONF_THRESH", "0.25")),
            nms_iou_thresh=float(os.getenv("YOLO_NMS_IOU_THRESH", "0.7")),
        )
        logger.info("ONNX model ready, providers: %s", detector.session.get_providers())
        return detector

    def _parse_raw_frame(self, data: bytes, include_metadata: bool = False):
        """Parse a frame while retaining a legacy two-value return by default."""
        decoded = unpack_frame(data)
        if decoded is None:
            return (None, None, {}) if include_metadata else (None, None)
        metadata = dict(decoded.metadata)
        raw_capture_ts = metadata.get("capture_ts")
        if raw_capture_ts is None:
            raw_capture_ts = metadata.get("ts")
        try:
            capture_ts = float(raw_capture_ts)
        except (TypeError, ValueError):
            return (None, None, metadata) if include_metadata else (None, None)
        nparr = np.frombuffer(decoded.payload, dtype=np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return (frame, capture_ts, metadata) if include_metadata else (frame, capture_ts)

    def _discard_frame(self, reason: str) -> None:
        """Record a rejected source frame without advancing analyzer progress."""
        self.frames_discarded.inc()
        self.last_stage_reason = f"source frame contract invalid: {reason}"
        if time.time() - self._last_discard_log_ts > 60:
            logger.error("Discarding source frame: %s", reason)
            self._last_discard_log_ts = time.time()
        self._publish_health("deferred", self.last_stage_reason)

    def _source_metadata_error(self, metadata: dict[str, Any], now: float) -> str | None:
        return frame_metadata_error(metadata, now=now)

    def get_frame_from_redis(self, key: str) -> Optional[np.ndarray]:
        try:
            # Use BRPOP so LPUSH/BRPOP forms a FIFO queue (oldest first)
            frame_data = self.redis_client.brpop([key], timeout=1)
            if frame_data:
                _, data = frame_data  # type: ignore
                frame, _ = self._parse_raw_frame(data)
                if frame is None:
                    logger.error("Failed to decode frame data")
                return frame
        except Exception as e:
            logger.error(f"Error retrieving frame from Redis: {str(e)}")
            return None

    def _trim_raw_queue_to_newest(self, key: str) -> int:
        """Atomically retain only the newest bounded window after a stale pop."""
        keep_n = max(1, ANALYZER_CATCHUP_KEEP_N)
        try:
            before = int(self.redis_client.llen(key))
            if before <= keep_n:
                return 0
            pipe = self.redis_client.pipeline(transaction=True)
            pipe.ltrim(key, 0, keep_n - 1)
            pipe.llen(key)
            _, kept = pipe.execute()
            dropped = max(0, before - int(kept))
            self.stale_dropped_count += dropped
            return dropped
        except Exception as exc:
            logger.warning("Failed to trim stale analyzer queue: %s", exc)
            return 0

    def get_frame_with_meta(self, key: str) -> Optional[Tuple[np.ndarray, float, Dict[str, Any]]]:
        """Pop only frames that carry a current, identifiable source contract."""
        try:
            # LPUSH/BRPOP remains FIFO until a stale pop proves catch-up is needed.
            frame_data = self.redis_client.brpop([key], timeout=1)
            if not frame_data:
                self._redis_error_backoff = 0.0
                return None

            _, data = frame_data  # type: ignore
            frame, capture_ts, metadata = self._parse_raw_frame(data, include_metadata=True)
            now = time.time()
            if frame is None or capture_ts is None:
                self._discard_frame("frame payload or capture timestamp is invalid")
                return None
            metadata_error = self._source_metadata_error(metadata, now)
            if metadata_error:
                self._discard_frame(metadata_error)
                return None
            source_seq = int(metadata["source_seq"])
            source_generation = str(metadata["source_generation"])
            if (
                self.source_generation == source_generation
                and self.last_consumed_seq is not None
                and source_seq <= self.last_consumed_seq
            ):
                self._discard_frame(f"source sequence {source_seq} replayed after {self.last_consumed_seq}")
                return None

            lag = now - float(capture_ts)
            dropped = 0
            if ANALYZER_CATCHUP_SEC > 0 and lag > ANALYZER_CATCHUP_SEC:
                self.stale_dropped_count += 1  # the frame already removed by BRPOP
                dropped = self._trim_raw_queue_to_newest(key)
                if dropped:
                    # RPOP is the oldest member of the retained newest window.
                    newest_data = self.redis_client.rpop(key)
                    if newest_data:
                        frame, capture_ts, metadata = self._parse_raw_frame(newest_data, include_metadata=True)
                        now = time.time()
                        if frame is not None and capture_ts is not None:
                            metadata_error = self._source_metadata_error(metadata, now)
                            if metadata_error is None:
                                source_seq = int(metadata["source_seq"])
                                source_generation = str(metadata["source_generation"])
                                if (
                                    self.source_generation == source_generation
                                    and self.last_consumed_seq is not None
                                    and source_seq <= self.last_consumed_seq
                                ):
                                    metadata_error = (
                                        f"source sequence {source_seq} replayed after {self.last_consumed_seq}"
                                    )
                                if metadata_error is None:
                                    lag = now - float(capture_ts)
            if frame is None or capture_ts is None or metadata_error:
                reason = metadata_error or f"dropped stale capture ({lag:.1f}s)"
                self._discard_frame(reason)
                return None
            if lag > ANALYZER_CATCHUP_SEC:
                self.last_stage_reason = f"dropped stale capture ({lag:.1f}s) while waiting for a fresh source frame"
                self._publish_health("degraded", self.last_stage_reason)
                return None
            if dropped:
                logger.info(
                    "Analyzer catch-up dropped %d stale frame(s); retaining newest window of %d",
                    dropped + 1,
                    max(1, ANALYZER_CATCHUP_KEEP_N),
                )

            self._redis_error_backoff = 0.0
            return frame, capture_ts, metadata
        except redis_exceptions.RedisError as e:
            self._redis_error_backoff = min(30.0, (self._redis_error_backoff or 1.0) * 2)
            self.last_stage_reason = f"Redis frame read failed: {e}"
            logger.warning(
                "Redis error retrieving frame from Redis: %s (backing off %.0fs)", e, self._redis_error_backoff
            )
            time.sleep(self._redis_error_backoff)
            self._publish_health("unavailable", self.last_stage_reason)
            return None
        except Exception as e:
            self.last_stage_reason = f"Frame decode failed: {e}"
            logger.error(f"Error retrieving frame+meta from Redis: {str(e)}")
            return None

    def process_stream(self):
        logger.info("Starting frame processing")
        self.last_fps_update = time.time()
        self.start_time = time.time()

        logger.info(
            f"Connecting to Redis at {self.redis_client.connection_pool.connection_kwargs['host']}:"
            f"{self.redis_client.connection_pool.connection_kwargs['port']}"
        )

        try:
            self.redis_client.ping()
            logger.info("Successfully connected to Redis")
            # Pipeline-health signal: process start time so restarts are observable
            # Legacy timestamp keys have no process identity. Clear them before
            # publishing the new boot so a restart cannot inherit another
            # process's apparently fresh frame/inference evidence.
            delete = getattr(self.redis_client, "delete", None)
            if callable(delete):
                delete(ANALYZER_LAST_FRAME_AT_KEY, ANALYZER_LAST_INFERENCE_AT_KEY)
            try:
                self.redis_client.set(ANALYZER_BOOT_TS_KEY, time.time())
            except Exception as boot_err:
                logger.warning(f"Failed to record analyzer boot_ts: {boot_err}")
            self._publish_health("deferred", "Redis connected; waiting for source frame evidence")
        except redis_exceptions.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {str(e)}")
            return

        last_usage_update = time.time()
        usage_update_interval = 60

        while True:
            try:
                item = self.get_frame_with_meta(RAW_FRAME_KEY)
                if item is None:
                    logger.warning("No frame available in Redis. Waiting...")
                    time.sleep(1)
                    continue
                frame, capture_ts, source_metadata = item
                source_seq = source_metadata.get("source_seq")
                try:
                    source_seq = int(source_seq) if source_seq is not None else None
                except (TypeError, ValueError):
                    source_seq = None
                self.last_consumed_seq = source_seq
                self.last_consumed_capture_ts = capture_ts
                self.source_generation = source_metadata.get("source_generation") or self.source_generation

                frame_start_time = time.time()

                # Increment incoming FPS counter
                self.incoming_fps_count += 1

                # Timing for frame processing
                start_time = time.time()
                processed_frame, metadata = self.process_frame(
                    frame, capture_ts=capture_ts, source_metadata=source_metadata
                )
                processing_time = time.time() - start_time
                self.frame_processing_time.observe(processing_time)

                self.last_output_seq = source_seq
                self.last_output_capture_ts = capture_ts
                self._output_times.append(float(capture_ts))
                self.store_frame_data(processed_frame, metadata)
                now_ts = time.time()
                self.last_processed_time = now_ts
                self.update_status_metric("last_frame_ts", now_ts)

                # Pipeline-health signal: wall-clock time of the newest analyzer-processed
                # frame. No TTL by design - a growing age after the analyzer dies is exactly
                # the stall the pipeline-health job alerts on.
                try:
                    self.redis_client.set(ANALYZER_LAST_FRAME_AT_KEY, now_ts)
                except Exception:
                    pass

                raw_queue_depth = self.redis_client.llen(RAW_FRAME_KEY)  # type: ignore
                processed_queue_depth = self.redis_client.llen(PROCESSED_FRAME_KEY)  # type: ignore

                self.raw_buffer_size.set(raw_queue_depth)
                self.processed_buffer_size.set(processed_queue_depth)

                # Increment output FPS counter
                self.output_fps_count += 1

                self.frame_count += 1
                self.fps_frame_count += 1
                self.frames_processed.inc()
                self.last_stage_reason = "processed frame published"
                self._publish_health()

                capture_lag = max(0.0, now_ts - float(capture_ts))
                self.capture_lag_seconds.set(capture_lag)

                metrics_obj = globals().get("metrics")
                if metrics_obj is not None:
                    metrics_obj.queue_depth.record(raw_queue_depth, {"queue": "raw"})
                    metrics_obj.queue_depth.record(processed_queue_depth, {"queue": "processed"})
                    metrics_obj.pipeline_lag.record(capture_lag, {"stage": "analyzer"})

                # Update usage metrics less frequently
                current_time = time.time()
                if current_time - last_usage_update >= usage_update_interval:
                    self.update_usage_metrics()
                    last_usage_update = current_time

                while not self.stats_queue.empty():
                    _ = self.stats_queue.get()

                total_frame_time = time.time() - frame_start_time
                self.total_frame_time.set(total_frame_time)

            except Exception as e:
                logger.error(f"Error in stream processing: {str(e)}", exc_info=True)
                self.increment_exception_counter(type(e).__name__, "process_stream")
                time.sleep(1)

    def _start_health_server(self):
        analyzer = self

        class HealthHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/healthz":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                elif self.path == "/ready":
                    now = time.time()
                    frame_lag = max(0.0, now - analyzer.last_processed_time)
                    capture_age = (
                        max(0.0, now - analyzer.last_output_capture_ts)
                        if analyzer.last_output_capture_ts is not None
                        else None
                    )
                    inference_age = (
                        max(0.0, now - analyzer.last_inference_at) if analyzer.last_inference_at is not None else None
                    )
                    reasons = []
                    if analyzer.last_consumed_seq is None or analyzer.source_generation is None:
                        reasons.append("complete source sequence metadata is unavailable")
                    if frame_lag > ANALYZER_STALL_SEC:
                        reasons.append(f"no output for {frame_lag:.1f}s")
                    if capture_age is None:
                        reasons.append("no processed capture evidence")
                    elif capture_age > ANALYZER_CATCHUP_SEC:
                        reasons.append(f"processed capture is {capture_age:.1f}s old")
                    if analyzer.last_inference_at is None:
                        reasons.append("no successful inference evidence")
                    elif inference_age is not None and inference_age > ANALYZER_CATCHUP_SEC:
                        reasons.append(f"successful inference is {inference_age:.1f}s old")
                    ready = not reasons
                    stage_status = (
                        "healthy"
                        if ready
                        else (
                            "deferred"
                            if analyzer.last_consumed_seq is None or analyzer.source_generation is None
                            else "failed"
                        )
                    )
                    reason = "analyzer output and inference are current" if ready else "; ".join(reasons)
                    analyzer._publish_health(stage_status, reason)
                    status_code = 200 if ready else 503
                    payload = json.dumps(
                        {
                            "ready": ready,
                            "status": stage_status,
                            "reason": reason,
                            "frame_lag_seconds": frame_lag,
                            "capture_age_seconds": capture_age,
                            "inference_age_seconds": inference_age,
                            "stall_threshold_seconds": ANALYZER_STALL_SEC,
                            "source_generation": analyzer.source_generation,
                            "last_consumed_seq": analyzer.last_consumed_seq,
                            "last_output_seq": analyzer.last_output_seq,
                            "last_inference_seq": analyzer.last_inference_seq,
                            "stale_dropped_count": analyzer.stale_dropped_count,
                        }
                    ).encode()
                    self.send_response(status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):  # noqa: A003
                return  # suppress default logging

        try:
            server = HTTPServer(("0.0.0.0", ANALYZER_HEALTH_PORT), HealthHandler)
        except OSError as e:
            logger.error(f"Failed to start analyzer health server: {e}")
            return

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info(f"Analyzer health server listening on port {ANALYZER_HEALTH_PORT}")

    def _pending_frame_count(self) -> Optional[int]:
        """How many frames are waiting, or None when that cannot be determined.

        None keeps the watchdog's original behaviour (terminate): not knowing whether
        there is work is not a reason to assume there is none.
        """
        try:
            return int(self.redis_client.llen(RAW_FRAME_KEY))  # type: ignore[union-attr]
        except Exception:
            return None

    def _stall_should_exit(self, lag: float) -> bool:
        """What does this stall mean: nothing to process, or a wedged analyzer?

        An empty frame queue is upstream starvation - restarting cannot fix it, and
        during the 2026-09-12 camera outage it tried anyway, 280 times in ten hours,
        each restart reloading the model against a dead camera. Frames waiting while
        nothing is processed is the wedge this watchdog exists for. When the queue
        depth cannot be read, the original behaviour stands: not knowing is not a
        reason to assume there is no work.
        """
        pending = self._pending_frame_count()
        if pending == 0:
            logger.warning(
                "No frames processed for %.1fs and the frame queue is empty - "
                "upstream starvation, not an analyzer stall; waiting",
                lag,
            )
            return False

        logger.error(
            "Analyzer watchdog trip: no frames processed for %.1fs (threshold %.1fs, %s frame(s) waiting)",
            lag,
            ANALYZER_STALL_SEC,
            pending,
        )
        # Record the stall reason observably BEFORE exiting so the pipeline-health
        # endpoint/job can surface why the analyzer died.
        try:
            self.redis_client.set(
                ANALYZER_STALL_KEY,
                json.dumps(
                    {
                        "triggered_at": time.time(),
                        "lag_seconds": lag,
                        "threshold_seconds": ANALYZER_STALL_SEC,
                        "pending_frames": pending,
                        "reason": f"no frames processed for {lag:.1f}s "
                        f"(threshold {ANALYZER_STALL_SEC:.1f}s) with {pending} frame(s) waiting",
                    }
                ),
                ex=900,
            )
        except Exception as e:
            logger.warning(f"Failed to record analyzer stall reason: {e}")
        return True

    def _start_stall_watchdog(self):
        if ANALYZER_STALL_SEC <= 0:
            logger.info("Analyzer stall watchdog disabled (ANALYZER_STALL_SEC <= 0)")
            return

        def watchdog_loop():
            logger.info(
                "Analyzer stall watchdog active: will terminate if no frames processed for > %.0fs",
                ANALYZER_STALL_SEC,
            )
            while True:
                time.sleep(5)
                now = time.time()
                lag = now - self.last_processed_time
                if lag > ANALYZER_STALL_SEC:
                    if self._stall_should_exit(lag):
                        os._exit(1)
                    # Starvation: carry on waiting rather than churning the process.
                    self.last_processed_time = time.time()
                # Frames flowing but the detection worker silent: it is wedged
                # (stuck in the runtime, or its thread died). Restart the process.
                detector_lag = now - (self.last_inference_at or getattr(self, "start_time", now))
                if lag < ANALYZER_STALL_SEC and detector_lag > ANALYZER_STALL_SEC:
                    logger.error(
                        "Detection worker silent for %.0fs while frames flow; exiting for restart", detector_lag
                    )
                    os._exit(1)

        thread = threading.Thread(target=watchdog_loop, daemon=True)
        thread.start()

    def process_frame(
        self,
        frame: np.ndarray,
        capture_ts: float,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        source_metadata = dict(source_metadata or {})
        start_time = time.time()
        ts_for_logic = capture_ts

        # Calculate average brightness using thumbnail (Carmack optimization)
        # Don't process 2560x1440 (11MB) - resize to 64x64 first (12KB)
        # Statistically identical result, ~1000x less memory bandwidth
        thumb = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_NEAREST)
        gray_thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray_thumb)  # type: ignore
        contrast = np.std(gray_thumb)  # type: ignore
        self.avg_brightness.set(float(avg_brightness))
        self.contrast.set(float(contrast))

        # The stream loop never waits for the detector. It hands each frame to the
        # detection worker, which always takes the newest one and runs back to back;
        # a frame replaced before the worker got to it is counted in
        # detector_frames_superseded. With detection inline, drawing and publishing the
        # stream (~60ms a frame on cube) left no room, so the detector ran on about
        # 1 frame in 10 and tracks broke between sightings.
        with self.state_lock:
            self.ensure_raw_dimensions(frame)
        frame = self.crop_scale_frame(frame)
        processed_frame = frame
        boxes: List = []
        self._submit_for_detection(frame, ts_for_logic, capture_ts, source_metadata)

        # Check debug mode periodically, config updates every frame for instant feedback
        if self.frame_count % 30 == 0:  # Check debug mode every 30 frames
            self.check_debug_mode()

        # Check config updates every frame for near-instant reload
        self.check_config_updates()

        # Visualization
        visualization_start = time.time()
        with self.state_lock:
            annotated_frame = self.visualize(
                processed_frame,
                self.car_tracker.cars,
                boxes,
                self.stop_detector,
                timestamp=ts_for_logic,
            )
        visualization_time = time.time() - visualization_start
        self.visualization_time.observe(visualization_time)
        self.visualization_fps_count += 1  # Increment visualization FPS counter

        # Metadata (lists the tracked cars, which the detector thread updates)
        metadata_start = time.time()
        with self.state_lock:
            if self.config.draw_grid:
                self.draw_gridlines(annotated_frame)
            metadata = self.create_metadata(capture_ts=capture_ts, source_metadata=source_metadata)
        self.metadata_creation_time.observe(time.time() - metadata_start)

        with self.state_lock:
            cars_tracked = len(self.car_tracker.get_cars())
            cars_in_stop_zone = sum(
                1
                for car in self.car_tracker.get_cars().values()
                if car.state.zone.in_zone and not car.state.motion.is_parked
            )
        self.cars_tracked.set(cars_tracked)
        self.cars_in_stop_zone.set(cars_in_stop_zone)

        # Measure frame processing time
        total_time = time.time() - start_time
        self.frame_processing_time.observe(total_time)

        # Create a single span for all frame processing telemetry
        with tracer.start_as_current_span("process_frame_complete") as span:
            span.set_attribute("frame.height", frame.shape[0])
            span.set_attribute("frame.width", frame.shape[1])
            span.set_attribute("frame.channels", frame.shape[2])
            span.set_attribute("frame.brightness", float(avg_brightness))
            span.set_attribute("frame.contrast", float(contrast))
            span.set_attribute("processing.total_duration_seconds", total_time)
            span.set_attribute("processing.cars_detected", cars_tracked)

        return annotated_frame, metadata

    # ------------------------------------------------------------------
    # Detection worker
    # ------------------------------------------------------------------

    @property
    def state_lock(self) -> threading.RLock:
        """Guards tracker, stop detector and geometry between the stream loop and the detector."""
        lock = self.__dict__.get("_state_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_state_lock", threading.RLock())
        return lock

    def _submit_for_detection(
        self, frame: np.ndarray, ts_for_logic: float, capture_ts: float, source_metadata: Dict[str, Any]
    ) -> None:
        """Offer a frame to the detector; it replaces any frame still waiting."""
        if not hasattr(self, "_detect_cv"):
            self._detect_cv = threading.Condition()
            self._detect_slot = None
            threading.Thread(target=self._detection_loop, name="detector", daemon=True).start()
        # Copy: the stream loop draws overlays on its frame, and vehicle pictures
        # are cut from the detector's.
        item = (frame.copy(), ts_for_logic, capture_ts, dict(source_metadata))
        with self._detect_cv:
            if self._detect_slot is not None:
                self.detector_frames_superseded.inc()
            self._detect_slot = item
            self._detect_cv.notify()

    @property
    def _detection_times(self) -> "deque[float]":
        """Capture timestamps of recent detector runs (about the last 10 minutes at 15 fps)."""
        times = self.__dict__.get("_detection_times_buf")
        if times is None:
            times = self.__dict__.setdefault("_detection_times_buf", deque(maxlen=9000))
        return times

    DETECT_SHARE_WINDOW_SEC = 300.0

    @property
    def _output_times(self) -> "deque[float]":
        """Capture timestamps of recently published frames (matches _detection_times)."""
        times = self.__dict__.get("_output_times_buf")
        if times is None:
            times = self.__dict__.setdefault("_output_times_buf", deque(maxlen=9000))
        return times

    def _detection_share_evidence(self, now: float) -> Dict[str, Any]:
        """Detected / published frames over the last DETECT_SHARE_WINDOW_SEC, recomputed every 5 s."""
        cached = self.__dict__.get("_detect_share_cache")
        if cached is not None and now - cached[0] < 5.0:
            return cached[1]
        window = self.DETECT_SHARE_WINDOW_SEC
        outputs = list(self._output_times)
        evidence: Dict[str, Any] = {"detect_window_seconds": window, "detect_window_frames": 0, "detect_share": None}
        if outputs:
            newest = outputs[-1]
            frames = sum(1 for t in outputs if t >= newest - window)
            detected = self.detections_between(newest - window, newest)
            evidence["detect_window_frames"] = frames
            evidence["detect_share"] = round(min(1.0, detected / frames), 4) if frames else None
        self.__dict__["_detect_share_cache"] = (now, evidence)
        return evidence

    def detections_between(self, start_ts: float, end_ts: float) -> int:
        """How many detector runs fell in [start_ts, end_ts] (capture time). Used for track quality."""
        with self.state_lock:
            return sum(1 for t in self._detection_times if start_ts <= t <= end_ts)

    def _detection_loop(self) -> None:
        while True:
            with self._detect_cv:
                while self._detect_slot is None:
                    self._detect_cv.wait()
                frame, ts_for_logic, capture_ts, source_metadata = self._detect_slot
                self._detect_slot = None
            try:
                self._detect_and_track(frame, ts_for_logic, capture_ts, source_metadata)
            except Exception as exc:
                # The health watchdog sees inference stop (last_inference_at goes stale).
                logger.exception("Detection failed")
                self.increment_exception_counter(type(exc).__name__, "detection_loop")
                time.sleep(0.5)

    def _detect_and_track(
        self, frame: np.ndarray, ts_for_logic: float, capture_ts: float, source_metadata: Dict[str, Any]
    ) -> None:
        """Run the detector on one processed frame, then tracking and stop detection."""
        # A processed frame is not proof that YOLO completed. Publish a
        # separate timestamp only after the detector returns successfully;
        # pipeline health can then distinguish forwarding from inference.
        object_detection_start = time.time()
        processed_frame, boxes = self.detect_objects(frame)
        inference_at = time.time()
        self.last_inference_seq = source_metadata.get("source_seq")
        try:
            self.last_inference_seq = int(self.last_inference_seq) if self.last_inference_seq is not None else None
        except (TypeError, ValueError):
            self.last_inference_seq = None
        self.last_inference_capture_ts = capture_ts
        self.last_inference_at = inference_at
        try:
            self.redis_client.set(ANALYZER_LAST_INFERENCE_AT_KEY, time.time())
        except Exception:
            # Redis health publication is best-effort; the watchdog fails
            # closed when this durable signal is absent or stale.
            logger.debug("Could not publish last successful inference timestamp", exc_info=True)
        object_detection_time = time.time() - object_detection_start
        self.object_detection_time.observe(object_detection_time)
        self.object_detection_fps_count += 1
        self.detector_frames_detected.inc()

        with self.state_lock:
            self._detection_times.append(ts_for_logic)
            self._track_and_judge(boxes, ts_for_logic, processed_frame)

    def _track_and_judge(self, boxes: List, ts_for_logic: float, processed_frame: np.ndarray) -> None:
        # Car Tracking - update with new detections
        car_tracking_start = time.time()
        cars_before = len(self.car_tracker.get_cars())
        self.car_tracker.update_cars(boxes, ts_for_logic, processed_frame)
        cars_after = len(self.car_tracker.get_cars())
        new_cars = cars_after - cars_before

        if new_cars > 0:
            metrics.vehicles_tracked.add(new_cars)

        car_tracking_time = time.time() - car_tracking_start
        self.car_tracking_time.observe(car_tracking_time)
        self.car_tracking_fps_count += 1

        self.last_yolo_ts = ts_for_logic

        # Stop Detection - only on YOLO frames (state doesn't change between detections)
        stop_detection_start = time.time()
        # Only run stop detection for cars detected in this YOLO frame
        # to avoid stale prev_timestamps inflating stop_duration
        current_ids = self.car_tracker.current_frame_car_ids
        active_cars = [
            car
            for car in self.car_tracker.get_cars().values()
            if car.id in current_ids and (not car.state.motion.is_parked or car.state.zone.in_zone)
        ]

        violations_detected = 0

        with tracer.start_as_current_span("stop_detection") as span:
            span.set_attribute("cars.active_count", len(active_cars))
            span.set_attribute("cars.total_count", len(self.car_tracker.get_cars()))

            for car in active_cars:
                was_violating = getattr(car.state, "violating_stop", False)
                prev_ts = self.car_tracker.prev_timestamps.get(car.id, 0.0)
                self.stop_detector.update_car_stop_status(car, ts_for_logic, processed_frame, prev_ts)
                is_violating = getattr(car.state, "violating_stop", False)
                if is_violating and not was_violating:
                    violations_detected += 1

            span.set_attribute("violations.total_detected", violations_detected)
            if violations_detected > 0:
                metrics.stop_violations.add(violations_detected)
                span.set_attribute("violations.detected_count", violations_detected)

        # A track acquired mid-approach is judged parked until it has moved long
        # enough to clear that gate, and waiting for it puts the vehicle past the
        # zone centre where no usable view is left. Take the picture now; the
        # zone logic above still waits.
        for car in self.car_tracker.get_cars().values():
            if car.id in current_ids and car.state.motion.is_parked:
                self.stop_detector.capture_if_approaching(car, ts_for_logic, processed_frame)

        stop_detection_time = time.time() - stop_detection_start
        self.stop_detection_time.observe(stop_detection_time)

    def ensure_raw_dimensions(self, frame: np.ndarray) -> None:
        """Initialize raw dimensions and geometry from the current frame shape."""
        raw_height, raw_width = frame.shape[:2]
        if self.raw_width == raw_width and self.raw_height == raw_height:
            return

        self.raw_width = raw_width
        self.raw_height = raw_height
        self.frame_dimensions = (raw_width, raw_height)
        logger.info(f"Detected raw video dimensions: {self.raw_width}x{self.raw_height}")
        self._update_coordinate_system()
        self.stop_detector.set_video_analyzer(self)
        self._update_detection_roi()

    def detection_roi(self) -> Optional[tuple[int, int, int, int]]:
        """The part of the processed frame the detector sees: the stop zone, pre-stop
        line and capture line, padded by YOLO_ROI_PAD_PX raw pixels on every side.

        The lines mark where wheels cross, so the pad must hold a whole vehicle above
        and beside them. At 300px the tallest vehicle seen near the lines in 4,000 eval
        frames fits with 60px to spare, and the pass replay kept 94/96 passes (450px: 93/96,
        since a bigger crop shrinks each car more on the way into the model).
        None means the whole frame: YOLO_ROI=off, or no geometry configured yet.
        """
        if os.getenv("YOLO_ROI", "on").lower() in {"off", "0", "false", "no"}:
            return None
        if self.raw_width is None or self.raw_height is None:
            return None
        points = [
            p
            for p in [
                *(self.config.stop_zone or []),
                *(self.config.pre_stop_line or []),
                *(self.config.capture_line or []),
            ]
            if p is not None and p[0] is not None and p[1] is not None
        ]
        if not points:
            return None
        pad = float(os.getenv("YOLO_ROI_PAD_PX", "300"))
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x1 = max(0.0, min(xs) - pad)
        y1 = max(0.0, min(ys) - pad)
        x2 = min(float(self.raw_width), max(xs) + pad)
        y2 = min(float(self.raw_height), max(ys) + pad)
        px1, py1 = self.raw_to_processing_coordinates(x1, y1)
        px2, py2 = self.raw_to_processing_coordinates(x2, y2)
        return (max(0, int(px1)), max(0, int(py1)), int(round(px2)), int(round(py2)))

    def _update_detection_roi(self) -> None:
        set_roi = getattr(getattr(self, "model", None), "set_roi", None)
        if set_roi is None:
            return
        try:
            set_roi(self.detection_roi())
        except Exception:
            logger.exception("Could not set detection ROI; detecting on the whole frame")
            set_roi(None)

    def raw_to_processing_coordinates(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        """Convert raw frame coordinates to processing coordinates for stop detection."""
        # Require dimensions to be set
        if self.raw_width is None or self.raw_height is None:
            raise ValueError("Video dimensions not yet detected. Cannot convert coordinates.")

        raw_height, raw_width = self.raw_height, self.raw_width

        # Apply cropping transformation
        crop_top_pixels = int(raw_height * self.config.crop_top)
        crop_side_pixels = int(raw_width * self.config.crop_side)

        # Adjust for cropping
        cropped_x = raw_x - crop_side_pixels
        cropped_y = raw_y - crop_top_pixels

        # Apply scaling
        processing_x = cropped_x * self.config.scale
        processing_y = cropped_y * self.config.scale

        return processing_x, processing_y

    def on_config_updated(self):
        """Called when config is updated to clear caches."""
        with self.state_lock:
            self._reload_config()

    def _reload_config(self):
        # Reload config
        self.config.load_config()
        # Log the new version and stop zone coordinates
        logger.info(f"✅ Config reloaded to version {self.config.version}")
        self._last_config_mtime = self.config.get_file_mtime()
        if self.config.stop_zone:
            logger.info(f"New stop zone corners: {self.config.stop_zone}")
        # Recreate stop zone if dimensions are available
        if self.raw_width is not None and self.raw_height is not None:
            self.stop_detector.set_video_analyzer(self)
            self._update_detection_roi()

    def crop_scale_frame(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        crop_top = int(height * self.config.crop_top)
        crop_side = int(width * self.config.crop_side)

        cropped = frame[crop_top:, crop_side : width - crop_side]

        if self.config.scale != 1.0:
            new_width = int(cropped.shape[1] * self.config.scale)
            new_height = int(cropped.shape[0] * self.config.scale)
            return cv2.resize(cropped, (new_width, new_height), interpolation=cv2.INTER_AREA)

        return cropped

    def detect_objects(self, frame: np.ndarray) -> Tuple[np.ndarray, List]:
        try:
            with tracer.start_as_current_span("yolo_inference") as span:
                span.set_attribute("frame.shape", str(frame.shape))
                span.set_attribute("vehicle_classes", str(self.config.vehicle_classes))

                start_time = time.time()
                boxes = self.model.detect_and_track(
                    frame=frame,
                    class_filter=self.config.vehicle_classes,
                )
                inference_time = time.time() - start_time
                self.model_inference_latency.observe(inference_time)
                metrics.yolo_inference_duration.record(inference_time)

                span.set_attribute("inference.duration_seconds", inference_time)
                metrics.objects_detected.add(len(boxes), {"type": "vehicle"})
                span.set_attribute("objects.detected_count", len(boxes))

            return frame, boxes
        except Exception as e:
            logger.error(f"Error in object detection: {str(e)}")
            self.increment_exception_counter(type(e).__name__, "detect_objects")
            raise

    def visualize(
        self,
        frame,
        cars: Dict[int, Car],
        boxes: List,
        stop_detector: StopDetector,
        timestamp: float,
    ) -> np.ndarray:
        overlay = frame.copy()
        # Retain lost tracks for reacquisition, not for display. Between inference
        # frames, keep only recent detections within the bbox prediction horizon.
        visible_cars = [
            car
            for car_id, car in cars.items()
            if car_id in self.car_tracker.current_frame_car_ids
            and 0 <= timestamp - car.state.last_update_time <= Car.MAX_INTERPOLATION_SECONDS
        ]

        car_in_stop_zone = any(car.state.zone.in_zone for car in visible_cars if not car.state.motion.is_parked)

        # draw stop zone
        if stop_detector.stop_zone is not None:
            color = (0, 255, 0) if car_in_stop_zone else (255, 255, 255)
            stop_box_corners = np.array(stop_detector.stop_zone, dtype=np.int32)
            cv2.fillPoly(overlay, [stop_box_corners], color)
            alpha = 0.3
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

            # draw stop zone midline
            top_mid = (stop_box_corners[0] + stop_box_corners[1]) // 2
            bottom_mid = (stop_box_corners[2] + stop_box_corners[3]) // 2
            cv2.line(frame, tuple(top_mid), tuple(bottom_mid), (0, 0, 255), 2)

        # Interpolation still works on skipped YOLO frames without reviving lost cars.
        for car in visible_cars:
            try:
                # Skip cars with no bbox yet (just created)
                if car.state.bbox == (0.0, 0.0, 0.0, 0.0):
                    continue
                if car.state.motion.is_parked:
                    self.draw_car_interpolated(frame, car, timestamp, color=(255, 255, 255), thickness=1)
                else:
                    self.draw_car_interpolated(frame, car, timestamp, color=(0, 255, 0), thickness=2)
            except Exception as e:
                logger.error(f"Error drawing car {car.id} in visualize: {str(e)}")
                self.increment_exception_counter(type(e).__name__, "visualize")

        current_time = timestamp
        for car in visible_cars:
            if car.state.motion.is_parked:
                continue
            recent_locations = [(loc, t) for loc, t in car.state.track if current_time - t <= 30]
            if len(recent_locations) > 1:
                points = np.array([loc for loc, _ in recent_locations], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=(255, 0, 0), thickness=2)

        cv2.putText(frame, f"Frame: {self.frame_count}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Add capture timestamp in top-right corner
        tz = pytz.timezone("America/Chicago")
        utc_dt = datetime.fromtimestamp(timestamp, pytz.UTC)
        local_dt = utc_dt.astimezone(tz)
        current_time = local_dt.strftime("%Y-%m-%d %H:%M:%S")
        text_size, _ = cv2.getTextSize(current_time, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        text_x = frame.shape[1] - text_size[0] - 10
        cv2.putText(frame, current_time, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw debug zones if debug mode is enabled
        if self.debug_mode:
            self.draw_debug_zones(frame)

        return frame

    def draw_debug_zones(self, frame: np.ndarray):
        """Draw all zones when in debug mode (processing coordinates)."""
        # Pre-stop line (yellow)
        if getattr(self.config, "pre_stop_line", None):
            try:
                line_points = []
                for raw_x, raw_y in self.config.pre_stop_line:
                    proc_x, proc_y = self.raw_to_processing_coordinates(raw_x, raw_y)
                    line_points.append((int(proc_x), int(proc_y)))
                if len(line_points) == 2:
                    cv2.line(frame, line_points[0], line_points[1], (0, 255, 255), 3)
                    cv2.putText(
                        frame,
                        "PRE-STOP",
                        (line_points[0][0] + 5, line_points[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
            except ValueError as exc:
                logger.debug(f"Skipping pre-stop line drawing: {exc}")

        # Capture line (green)
        if getattr(self.config, "capture_line", None):
            try:
                line_points = []
                for raw_x, raw_y in self.config.capture_line:
                    proc_x, proc_y = self.raw_to_processing_coordinates(raw_x, raw_y)
                    line_points.append((int(proc_x), int(proc_y)))
                if len(line_points) == 2:
                    cv2.line(frame, line_points[0], line_points[1], (0, 255, 0), 3)
                    cv2.putText(
                        frame,
                        "CAPTURE",
                        (line_points[0][0] + 5, line_points[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
            except ValueError as exc:
                logger.debug(f"Skipping capture line drawing: {exc}")

        # Stop zone buffer (semi-transparent overlay)
        if self.stop_detector.stop_zone is not None:
            overlay = frame.copy()
            stop_box_corners = np.array(self.stop_detector.stop_zone, dtype=np.int32)
            cv2.fillPoly(overlay, [stop_box_corners], (255, 0, 255))  # Magenta for debug
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            cv2.polylines(frame, [stop_box_corners], True, (255, 0, 255), 2)
            cv2.putText(
                frame,
                "STOP BUFFER",
                (int(stop_box_corners[0][0]), int(stop_box_corners[0][1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2,
            )

    def draw_box(self, frame: np.ndarray, car, box, color=(0, 255, 0), thickness=2):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # format velocity and direction
        vx, vy = car.state.velocity
        direction = car.get_direction()

        label1 = f"ID: {car.id}, Speed: {car.state.speed:.1f}"
        label2 = f"Vel: {int(vx)}, {int(vy)}, Dir: {direction:.2f}"
        cv2.putText(frame, label1, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(frame, label2, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    def draw_car_interpolated(self, frame: np.ndarray, car, timestamp: float, color=(0, 255, 0), thickness=2):
        """Draw car bbox using interpolated position based on velocity."""
        bbox = car.get_interpolated_bbox(timestamp)
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # format velocity and direction
        vx, vy = car.state.velocity
        direction = car.get_direction()

        label1 = f"ID: {car.id}, Speed: {car.state.speed:.1f}"
        label2 = f"Vel: {int(vx)}, {int(vy)}, Dir: {direction:.2f}"
        cv2.putText(frame, label1, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(frame, label2, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    def draw_gridlines(self, frame: np.ndarray):
        height, width = frame.shape[:2]

        for x in range(0, width, self.config.grid_size):
            cv2.line(frame, (x, 0), (x, height), (128, 128, 128), 1)

        for y in range(0, height, self.config.grid_size):
            cv2.line(frame, (0, y), (width, y), (128, 128, 128), 1)

    def create_metadata(self, capture_ts: float, source_metadata: Optional[Dict[str, Any]] = None) -> Dict:
        now_ts = time.time()
        source = dict(source_metadata or {})
        return {
            "schema_version": 2,
            "capture_timestamp": capture_ts,
            "capture_ts": capture_ts,
            "arrival_ts": source.get("arrival_ts"),
            "source_seq": source.get("source_seq"),
            "source_generation": source.get("source_generation"),
            "content_hash": source.get("content_hash"),
            "processed_ts": now_ts,
            "latency_sec": max(0.0, now_ts - capture_ts),
            "frame_count": self.frame_count,
            "cars": [
                {
                    "id": car.id,
                    "location": car.state.location,
                    "speed": car.state.speed,
                    "is_parked": car.state.motion.is_parked,
                    "time_in_zone": car.state.zone.time_in_zone,
                }
                for car in self.car_tracker.get_cars().values()
            ],
            "raw_video_dimensions": {
                "width": self.raw_width,
                "height": self.raw_height,
            },
        }

    def store_frame_data(self, frame: np.ndarray, metadata: Dict):
        # Ensure the frame is in BGR24 format
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must be in BGR24 format (3-channel uint8 numpy array)")

        frame_height, frame_width = frame.shape[:2]
        shape_payload = json.dumps({"width": frame_width, "height": frame_height, "format": "raw"})
        capture_ts = float(metadata.get("capture_timestamp", time.time())) if metadata else time.time()
        frame_metadata = {
            "schema_version": 2,
            "format": "bgr24",
            "width": frame_width,
            "height": frame_height,
            "channels": 3,
            "ts": capture_ts,
            "capture_ts": capture_ts,
            "arrival_ts": metadata.get("arrival_ts") if metadata else None,
            "source_seq": metadata.get("source_seq") if metadata else None,
            "source_generation": metadata.get("source_generation") if metadata else None,
            "content_hash": metadata.get("content_hash") if metadata else None,
            "processed_ts": metadata.get("processed_ts", time.time()) if metadata else time.time(),
            "src": "video_analyzer",
        }
        frame_data = pack_frame(frame.tobytes(), frame_metadata)

        start_time = time.time()
        pipeline = self.redis_client.pipeline()

        # Store processed frame data
        pipeline.lpush(PROCESSED_FRAME_KEY, frame_data)
        pipeline.ltrim(PROCESSED_FRAME_KEY, 0, self.frame_buffer_size - 1)

        # Store latest processed frame shape (used by ffmpeg_service)
        pipeline.set(PROCESSED_FRAME_SHAPE_KEY, shape_payload)
        pipeline.expire(PROCESSED_FRAME_SHAPE_KEY, 300)

        # Store latest metadata separately
        if metadata:
            pipeline.set(FRAME_METADATA_KEY, json.dumps(metadata))
            pipeline.expire(FRAME_METADATA_KEY, 300)  # expire after 5 minutes, adjust as needed

        pipeline.execute()
        self.redis_op_latency.observe(time.time() - start_time)

        logger.debug(f"Processed frame {self.frame_count} stored in Redis")
        self.frame_count += 1

    def get_frame_dimensions(self):
        # Attempt to get frame dimensions from Redis
        time.sleep(3)
        max_attempts = 3
        for _ in range(max_attempts):
            item = self.get_frame_with_meta(RAW_FRAME_KEY)
            frame = item[0] if item is not None else None
            if frame is not None:
                return frame.shape[1], frame.shape[0]  # width, height
            time.sleep(0.5)
        # Fallback to default if unable to retrieve from Redis
        logger.warning("Unable to determine frame dimensions from Redis. Using default 1920x1080.")
        return 1920, 1080

    def update_usage_metrics(self):
        process = psutil.Process(os.getpid())
        self.current_memory_usage.set(process.memory_info().rss)
        self.current_cpu_usage.set(process.cpu_percent())
        self.update_temp_metrics()

    def _update_coordinate_system(self):
        """Update coordinate system based on current processed frame dimensions."""
        if hasattr(self, "frame_dimensions") and self.frame_dimensions:
            width, height = self.frame_dimensions
            raw_resolution = Resolution(width, height)

            # Calculate processed resolution after crop/scale
            crop_width = int(width * (1.0 - 2 * self.config.crop_side))
            crop_height = int(height * (1.0 - self.config.crop_top))

            scaled_width = int(crop_width * self.config.scale)
            scaled_height = int(crop_height * self.config.scale)
            scaled_resolution = Resolution(scaled_width, scaled_height)

            # Stream resolution starts as scaled, may be updated by FFmpeg service
            self.current_stream_resolution = scaled_resolution

            logger.info(f"Coordinate system updated: {raw_resolution} → {scaled_resolution}")

    def get_coordinate_info(self) -> Optional[Dict]:
        """Get current coordinate system information for API consumption."""
        if not hasattr(self, "frame_dimensions") or not self.frame_dimensions:
            return None

        width, height = self.frame_dimensions

        # Calculate all coordinate system dimensions
        raw_resolution = Resolution(width, height)

        crop_width = int(width * (1.0 - 2 * self.config.crop_side))
        crop_height = int(height * (1.0 - self.config.crop_top))
        cropped_resolution = Resolution(crop_width, crop_height)

        scaled_width = int(crop_width * self.config.scale)
        scaled_height = int(crop_height * self.config.scale)
        scaled_resolution = Resolution(scaled_width, scaled_height)

        # Current stream resolution (may differ from scaled if FFmpeg resizes)
        stream_resolution = self.current_stream_resolution or scaled_resolution

        return {
            "raw_resolution": {"width": raw_resolution.width, "height": raw_resolution.height},
            "cropped_resolution": {"width": cropped_resolution.width, "height": cropped_resolution.height},
            "scaled_resolution": {"width": scaled_resolution.width, "height": scaled_resolution.height},
            "stream_resolution": {"width": stream_resolution.width, "height": stream_resolution.height},
            "transform_parameters": {
                "crop_top": self.config.crop_top,
                "crop_side": self.config.crop_side,
                "scale_factor": self.config.scale,
            },
            "current_stop_zone": {
                "coordinates": [list(point) for point in self.config.stop_zone] if self.config.stop_zone else [],
                "coordinate_system": "scaled_resolution",
            },
        }

    def get_model_snapshot(self) -> Dict[str, Any]:
        """Return model metadata for persistence alongside passes."""
        snapshot: Dict[str, Any] = {
            "model_name": YOLO_MODEL_NAME,
            "model_path": YOLO_MODEL_PATH,
            "device": YOLO_DEVICE,
        }

        model = getattr(self, "model", None)
        if model is not None:
            snapshot["conf_thresh"] = getattr(model, "conf_thresh", None)
            snapshot["nms_iou_thresh"] = getattr(model, "nms_iou_thresh", None)
            try:
                snapshot["providers"] = list(model.session.get_providers())
            except Exception:
                snapshot["providers"] = []

        return snapshot

    def update_stream_resolution(self, width: int, height: int):
        """Update the actual stream resolution (called from FFmpeg service)."""
        self.current_stream_resolution = Resolution(width, height)
        logger.info(f"Stream resolution updated to: {width}x{height}")

    def run(self):
        while True:
            try:
                self.process_stream()
            except Exception as e:
                logger.error(f"Error in stream processor: {str(e)}")
                self.increment_exception_counter(type(e).__name__, "run")
                time.sleep(1)
            finally:
                logger.info("Stream processor restarting...")


if __name__ == "__main__":
    # Initialize telemetry
    metrics = setup_video_analyzer_telemetry()
    tracer = get_tracer("stopsign.video_analyzer")

    # Make telemetry available globally for class methods
    globals()["metrics"] = metrics
    globals()["tracer"] = tracer

    config = Config("/app/config/config.yaml")
    db = Database(db_url=DB_URL)

    # Drain anything a previous process admitted: a pass is still a pass even
    # when the remote database was unavailable during the prior process lifetime.
    start_pass_outbox_worker(db)

    # Same for the archive: start with the DB handle so restart reconciliation
    # can complete delayed path flips before another vehicle is captured.
    start_upload_worker(db)

    processor = VideoAnalyzer(config, db)
    processor.run()
