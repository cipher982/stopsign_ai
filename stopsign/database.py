import functools
import logging
import os
import time
from datetime import UTC
from datetime import datetime
from typing import Dict
from typing import List

from sqlalchemy import JSON
from sqlalchemy import BigInteger
from sqlalchemy import Boolean
from sqlalchemy import Column
from sqlalchemy import DateTime
from sqlalchemy import Float
from sqlalchemy import ForeignKey
from sqlalchemy import Integer
from sqlalchemy import LargeBinary
from sqlalchemy import String
from sqlalchemy import UniqueConstraint
from sqlalchemy import create_engine
from sqlalchemy import or_
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func

from stopsign.telemetry import get_tracer

# Set logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MAKE_MODEL_CONFIDENCE_MIN = 0.7
_MAKE_TITLE = {"bmw": "BMW", "gmc": "GMC"}


def _format_make_model(make, model, confidence=None):
    """Compose a display make/model string from vehicle_labels columns.

    Returns None for the no-op buckets and for below-threshold confidence
    (honest gating: never surface a guess as a fact).
    """
    if not make or make in ("unknown", "other"):
        return None
    if confidence is not None and confidence < MAKE_MODEL_CONFIDENCE_MIN:
        return None
    make_title = _MAKE_TITLE.get(make, make.replace("_", " ").title())
    if model:
        return f"{make_title} {model}"
    return make_title


Base = declarative_base()


def log_execution_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tracer = get_tracer("stopsign.database")
        with tracer.start_as_current_span(f"db_{func.__name__}") as span:
            span.set_attribute("db.operation", func.__name__)
            span.set_attribute("db.system", "postgresql")

            start_time = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time

            span.set_attribute("db.duration_seconds", elapsed)
            logger.debug(f"{func.__name__} completed in {elapsed:.2f} seconds")
            return result

    return wrapper


class VehiclePass(Base):
    __tablename__ = "vehicle_passes"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=func.now())
    vehicle_id = Column(Integer)
    time_in_zone = Column(Float)
    stop_duration = Column(Float)
    min_speed = Column(Float)
    image_path = Column(String)
    capture_reason = Column(String)
    entry_time = Column(Float)
    exit_time = Column(Float)
    clip_path = Column(String)
    clip_status = Column(String)
    clip_error = Column(String)
    # Signal quality features (added Feb 2026)
    entry_speed = Column(Float)  # raw_speed at zone entry (px/s)
    decel_score = Column(Float)  # normalised speed slope; negative = decelerating
    track_quality = Column(Float)  # detection hit-rate while in zone (0-1)
    stop_pos_x = Column(Float)  # image-x where vehicle first hit stop threshold
    stop_pos_y = Column(Float)  # image-y where vehicle first hit stop threshold
    # Stream alignment instrumentation (Method B, Phase 0)
    stream_queue_depth_exit = Column(Integer)  # processed queue depth at pass exit
    stream_lag_est_sec = Column(Float)  # estimated FIFO lag at pass exit


class VehiclePassRaw(Base):
    __tablename__ = "vehicle_pass_raw"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    vehicle_pass_id = Column(BigInteger, ForeignKey("vehicle_passes.id"), unique=True, nullable=False)
    raw_payload = Column(JSONB, nullable=False)
    sample_count = Column(Integer, nullable=False, default=0)
    raw_complete = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


class ConfigSetting(Base):
    __tablename__ = "config_settings"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    category = Column(String, nullable=False)  # "zones", "video_processing", "tracking", etc.
    key = Column(String, nullable=False)  # "stop_zone", "scale", "fps", etc.
    value = Column(JSON, nullable=False)  # The actual config value
    coordinate_system = Column(String)  # "raw", "processing", null for non-zones
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    updated_by = Column(String, default="system")
    change_reason = Column(String)
    is_active = Column(Boolean, default=True)

    # Only one active setting per category/key combination
    __table_args__ = (UniqueConstraint("category", "key", "is_active", name="_category_key_active_uc"),)


class VehicleEmbedding(Base):
    __tablename__ = "vehicle_embeddings"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    vehicle_pass_id = Column(BigInteger, ForeignKey("vehicle_passes.id"), unique=True, nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # 384 x float32 = 1,536 bytes
    model_name = Column(String(64), nullable=False)  # e.g. 'dinov2-small'
    created_at = Column(DateTime, default=func.now())


class VehicleAttribute(Base):
    __tablename__ = "vehicle_attributes"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    vehicle_pass_id = Column(BigInteger, ForeignKey("vehicle_passes.id"), unique=True, nullable=False)
    cluster_id = Column(Integer)
    vehicle_type = Column(String(64))  # sedan, suv, pickup, van, etc.
    color = Column(String(64))  # white, silver, black, etc.
    make_model = Column(String(128))  # Toyota Camry, Ford F-150, etc.
    confidence = Column(Float)  # LLM confidence 0.0-1.0
    is_representative = Column(Boolean, default=False)
    raw_llm_response = Column(JSON)  # Full structured response for debugging
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


class VehiclePassSchemaError(RuntimeError):
    """The vehicle_passes table is missing columns required by the application."""


_VEHICLE_PASS_COLUMNS = {
    "entry_time": "DOUBLE PRECISION",
    "exit_time": "DOUBLE PRECISION",
    "clip_path": "TEXT",
    "clip_status": "TEXT",
    "clip_error": "TEXT",
    "capture_reason": "TEXT",
    "entry_speed": "DOUBLE PRECISION",
    "decel_score": "DOUBLE PRECISION",
    "track_quality": "DOUBLE PRECISION",
    "stop_pos_x": "DOUBLE PRECISION",
    "stop_pos_y": "DOUBLE PRECISION",
    "stream_queue_depth_exit": "INTEGER",
    "stream_lag_est_sec": "DOUBLE PRECISION",
}


class Database:
    def __init__(self, db_url: str):
        self.engine = create_engine(
            db_url,
            pool_size=20,  # Increased pool size
            max_overflow=0,  # No overflow
            pool_timeout=30,  # Timeout for getting a connection
            pool_recycle=300,  # Recycle connections after 5 minutes
            pool_pre_ping=True,  # Test connections before use
        )
        self.Session = sessionmaker(bind=self.engine)
        self._score_cache: dict = {"tiz_sorted": [], "expires": 0.0}

        # Check if we're in read-only mode before any schema operation. Read-only
        # instances may verify schema but must never attempt to create or alter it.
        self.read_only_mode = os.getenv("READ_ONLY_MODE", "false").lower() == "true"
        if self.read_only_mode:
            logger.warning("🔒 DATABASE IN READ-ONLY MODE - All write operations will be blocked")
        else:
            Base.metadata.create_all(self.engine)

        logger.info("Database connection established")
        self._ensure_vehicle_pass_columns()
        self.log_database_summary()

    @staticmethod
    def _existing_vehicle_pass_columns(session) -> set[str]:
        result = session.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'vehicle_passes'
                """
            )
        )
        return {row[0] for row in result.fetchall()}

    def _ensure_vehicle_pass_columns(self) -> None:
        """Migrate and verify the columns required by vehicle_passes.

        This is intentionally a small, idempotent migration rather than a general
        migration framework. Verification also runs in read-only mode, where a
        missing column is a startup/readiness failure instead of something the
        process can safely work around.
        """
        desired = _VEHICLE_PASS_COLUMNS
        try:
            with self.Session() as session:
                existing = self._existing_vehicle_pass_columns(session)
                missing = [name for name in desired if name not in existing]

                if missing and not self.read_only_mode:
                    try:
                        for name in missing:
                            session.execute(text(f"ALTER TABLE vehicle_passes ADD COLUMN {name} {desired[name]}"))
                        session.commit()
                        logger.info("Added missing columns to vehicle_passes: %s", ", ".join(missing))
                    except Exception as exc:
                        session.rollback()
                        raise VehiclePassSchemaError(
                            f"Failed to migrate vehicle_passes; missing required columns: {', '.join(missing)}"
                        ) from exc

                    # ALTER TABLE may have succeeded only partially on a backend
                    # or through a proxy, so never assume the migration completed.
                    existing = self._existing_vehicle_pass_columns(session)
                    missing = [name for name in desired if name not in existing]

                if missing:
                    mode = "read-only mode" if self.read_only_mode else "after migration"
                    raise VehiclePassSchemaError(
                        f"vehicle_passes schema is incomplete in {mode}; "
                        f"missing required columns: {', '.join(missing)}"
                    )
        except VehiclePassSchemaError:
            raise
        except Exception as exc:
            raise VehiclePassSchemaError(f"Failed to verify vehicle_passes schema: {exc}") from exc

    @log_execution_time
    def log_database_summary(self):
        with self.Session() as session:
            total_passes = session.query(VehiclePass).count()
            summary = "Database summary:\n"
            summary += f"Total vehicle passes: {total_passes:,}\n"
            logger.info(summary)

    @log_execution_time
    def add_vehicle_pass(
        self,
        vehicle_id: int,
        time_in_zone: float,
        stop_duration: float,
        min_speed: float,
        image_path: str,
        capture_reason: str | None = None,
        entry_time: float | None = None,
        exit_time: float | None = None,
        entry_speed: float | None = None,
        decel_score: float | None = None,
        track_quality: float | None = None,
        stop_pos_x: float | None = None,
        stop_pos_y: float | None = None,
        stream_queue_depth_exit: int | None = None,
        stream_lag_est_sec: float | None = None,
        raw_payload: dict | None = None,
        event_time: float | None = None,
        sample_count: int = 0,
        raw_complete: bool = True,
    ):
        if self.read_only_mode:
            logger.debug("🚫 Blocked add_vehicle_pass (READ-ONLY MODE)")
            return None

        with self.Session() as session:
            vehicle_pass = VehiclePass(
                vehicle_id=vehicle_id,
                time_in_zone=time_in_zone,
                stop_duration=stop_duration,
                min_speed=min_speed,
                image_path=image_path,
                capture_reason=capture_reason or ("captured" if image_path else "legacy_unknown"),
                entry_time=entry_time,
                exit_time=exit_time,
                entry_speed=entry_speed,
                decel_score=decel_score,
                track_quality=track_quality,
                stop_pos_x=stop_pos_x,
                stop_pos_y=stop_pos_y,
                stream_queue_depth_exit=stream_queue_depth_exit,
                stream_lag_est_sec=stream_lag_est_sec,
            )
            if event_time is not None:
                vehicle_pass.timestamp = datetime.fromtimestamp(event_time, tz=UTC).replace(tzinfo=None)
            session.add(vehicle_pass)
            session.flush()
            pass_id = vehicle_pass.id
            if raw_payload is not None:
                session.add(
                    VehiclePassRaw(
                        vehicle_pass_id=pass_id,
                        raw_payload=raw_payload,
                        sample_count=sample_count,
                        raw_complete=raw_complete,
                    )
                )
            session.commit()
            return pass_id

    @log_execution_time
    def has_vehicle_pass(self, vehicle_id: int | None, exit_time: float | None) -> bool:
        """Has this pass already been written?

        Only needed when replaying a spooled pass: the insert either commits or raises,
        with one exception - the commit lands and the response never returns. Vehicle id
        plus zone exit time identifies the pass well enough to catch that replay.
        """
        if vehicle_id is None or exit_time is None:
            return False

        with self.Session() as session:
            return (
                session.query(VehiclePass.id)
                .filter(VehiclePass.vehicle_id == vehicle_id, VehiclePass.exit_time == exit_time)
                .first()
                is not None
            )

    @log_execution_time
    def save_vehicle_pass_raw(
        self,
        vehicle_pass_id: int,
        raw_payload: dict,
        sample_count: int,
        raw_complete: bool = True,
    ) -> bool:
        if self.read_only_mode:
            logger.debug("🚫 Blocked save_vehicle_pass_raw (READ-ONLY MODE)")
            return False

        with self.Session() as session:
            existing = (
                session.query(VehiclePassRaw).filter(VehiclePassRaw.vehicle_pass_id == vehicle_pass_id).one_or_none()
            )
            if existing:
                existing.raw_payload = raw_payload
                existing.sample_count = sample_count
                existing.raw_complete = raw_complete
            else:
                session.add(
                    VehiclePassRaw(
                        vehicle_pass_id=vehicle_pass_id,
                        raw_payload=raw_payload,
                        sample_count=sample_count,
                        raw_complete=raw_complete,
                    )
                )
            session.commit()
            return True

    @log_execution_time
    def get_pass_detail(self, pass_id: int):
        with self.Session() as session:
            result = (
                session.query(VehiclePass, VehiclePassRaw)
                .outerjoin(VehiclePassRaw, VehiclePassRaw.vehicle_pass_id == VehiclePass.id)
                .filter(VehiclePass.id == pass_id)
                .first()
            )
            if not result:
                return None
            vehicle_pass, raw = result
            # Expunge so objects survive session close
            session.expunge(vehicle_pass)
            if raw is not None:
                session.expunge(raw)
            return {"pass": vehicle_pass, "raw": raw}

    @log_execution_time
    def update_image_path(self, old_path: str, new_path: str) -> int:
        """Update image_path for a specific record. Returns rows updated."""
        if self.read_only_mode:
            logger.debug("🚫 Blocked update_image_path (READ-ONLY MODE)")
            return 0

        with self.Session() as session:
            rows = (
                session.query(VehiclePass).filter(VehiclePass.image_path == old_path).update({"image_path": new_path})
            )
            session.commit()
            return rows

    @log_execution_time
    def get_passes_needing_clips(self, limit: int = 10, min_exit_age_sec: float = 2.0):
        """Return passes that need clip work: new, retryable, or needing upload.

        Picks up:
        - clip_status IS NULL: never attempted
        - clip_status = 'retry': ffmpeg failed but retries remain
        - clip_status = 'local': built locally but MinIO upload pending
        """
        cutoff = time.time() - min_exit_age_sec
        with self.Session() as session:
            return (
                session.query(VehiclePass)
                .filter(VehiclePass.exit_time.isnot(None))
                .filter(VehiclePass.exit_time > 0)
                .filter(VehiclePass.exit_time <= cutoff)
                .filter(VehiclePass.clip_status.is_(None) | VehiclePass.clip_status.in_(["retry", "local"]))
                .order_by(VehiclePass.timestamp.desc())
                .limit(limit)
                .all()
            )

    @log_execution_time
    def get_clips_missing_locally(self, limit: int = 10):
        """Return passes with ready clips that may need local file restoration."""
        with self.Session() as session:
            return (
                session.query(VehiclePass)
                .filter(VehiclePass.clip_status == "ready")
                .filter(VehiclePass.clip_path.isnot(None))
                .order_by(VehiclePass.timestamp.desc())
                .limit(limit)
                .all()
            )

    @log_execution_time
    def get_clip_statuses(self, pass_ids: list[int]) -> dict[int, str | None]:
        """Map pass id -> clip_status for the given ids (missing ids are omitted)."""
        if not pass_ids:
            return {}
        with self.Session() as session:
            rows = session.query(VehiclePass.id, VehiclePass.clip_status).filter(VehiclePass.id.in_(pass_ids)).all()
            return {row.id: row.clip_status for row in rows}

    @log_execution_time
    def update_clip_status(
        self,
        pass_id: int,
        status: str | None,
        clip_path: str | None = None,
        clip_error: str | None = None,
    ):
        if self.read_only_mode:
            logger.debug("🚫 Blocked update_clip_status (READ-ONLY MODE)")
            return

        with self.Session() as session:
            update_fields = {"clip_status": status}
            if clip_path is not None:
                update_fields["clip_path"] = clip_path
            if clip_error is not None:
                update_fields["clip_error"] = clip_error
            session.query(VehiclePass).filter(VehiclePass.id == pass_id).update(update_fields)
            session.commit()

    @log_execution_time
    def get_extreme_passes(self, field: str, order: str, limit: int, hours: int) -> List[VehiclePass]:
        valid_fields = ["min_speed", "time_in_zone", "stop_duration"]
        valid_orders = ["asc", "desc"]

        if field not in valid_fields:
            raise ValueError(f"Invalid field. Must be one of: {valid_fields}")
        if order.lower() not in valid_orders:
            raise ValueError(f"Invalid order. Must be one of: {valid_orders}")

        with self.Session() as session:
            result = (
                session.query(VehiclePass)
                .filter(VehiclePass.image_path.isnot(None))  # Not null
                .filter(VehiclePass.image_path != "")  # Not empty string
                .filter(
                    or_(
                        VehiclePass.image_path.like("minio://%"),  # Legacy minio prefix
                        VehiclePass.image_path.like("local://%"),  # Local prefix (pre-archive)
                        VehiclePass.image_path.like("bremen://%"),  # Bremen archive prefix
                    )
                )
                .filter(VehiclePass.timestamp >= func.now() - text(f"INTERVAL '{hours} hours'"))
                .order_by(text(f"{field} {order}"))
                .limit(limit)
                .all()
            )
            return result

    @log_execution_time
    def get_total_passes_last_24h(self):
        with self.Session() as session:
            return (
                session.query(VehiclePass)
                .filter(VehiclePass.timestamp >= func.now() - text("INTERVAL '24 hours'"))
                .count()
            )

    def get_pass_stop_scores(self, passes: list[dict]) -> list[dict]:
        """Compute stop_score (0-100 tiz percentile) and verdict for each pass.

        Uses all-time clean historical data as reference distribution.
        Caches the sorted tiz list for 1 hour to avoid repeated full-table scans.

        Triple-gate verdict (per Codex review, see docs/analysis/2026-02-21-stop-calibration.md):
          Full Stop   : tiz >= 2.0s AND stop_duration >= 1.2s AND min_speed < 12 px/s
            - tiz floor prevents partial-zone false positives
            - stop_duration gate ensures sustained sub-threshold time (not a single noisy frame)
            - min_speed gate filters slow rolls that accumulate stop_duration at 15-19 px/s
          Rolling Stop: tiz >= 1.5s
          No Stop     : tiz < 1.5s

        Noise floor reference: parked cars p95 = 2.3 px/s, max = 6.1 px/s.
        min_speed < 12 sits above noise ceiling (6.1) but well below stop_speed_threshold (20).
        """
        import bisect

        if time.time() > self._score_cache["expires"]:
            with self.Session() as session:
                rows = session.execute(
                    text("""
                        SELECT time_in_zone FROM vehicle_passes
                        WHERE time_in_zone < 30
                        ORDER BY time_in_zone
                    """)
                ).fetchall()
            self._score_cache["tiz_sorted"] = [float(r[0]) for r in rows]
            self._score_cache["expires"] = time.time() + 3600

        tiz_sorted = self._score_cache["tiz_sorted"]
        total = len(tiz_sorted)

        results = []
        for p in passes:
            tiz = p.get("time_in_zone", 0.0)
            min_spd = p.get("min_speed", 999.0)
            stop_dur = p.get("stop_duration", 0.0)
            decel = p.get("decel_score")  # None for historical passes
            quality = p.get("track_quality")  # None for historical passes
            entry_spd = p.get("entry_speed")  # None for historical passes

            stop_score = round(bisect.bisect_right(tiz_sorted, tiz) / total * 100) if total else 0

            # Base triple gate (Codex-reviewed)
            base_stop = tiz >= 2.0 and stop_dur >= 1.2 and min_spd < 12.0

            if base_stop:
                # Apply signal-quality gates when data is available (new passes only).
                # Historical passes (None) pass through — don't retroactively downgrade.
                decel_ok = decel is None or decel <= 0.05  # decelerating, not flat-creep
                entry_ok = entry_spd is None or entry_spd >= 10.0  # entered at meaningful speed
                quality_ok = quality is None or quality >= 0.35  # ≥35% detection hit-rate
                verdict = "Full Stop" if (decel_ok and entry_ok and quality_ok) else "Rolling Stop"
            elif tiz >= 1.5:
                verdict = "Rolling Stop"
            else:
                verdict = "No Stop"

            results.append({"stop_score": stop_score, "verdict": verdict})

        return results

    @log_execution_time
    def get_daily_statistics(self, date):
        # Assuming you have a DailyStatistics model
        # You would need to create this model and its corresponding table
        pass

    @log_execution_time
    def get_recent_vehicle_passes(self, limit=10):
        # The image_path filter is deliberate: it separates CAPTURED passes from
        # no-capture passes. Passes recorded without an image (local save failed, or
        # the car never crossed the capture line) have an empty/NULL image_path and
        # are excluded so the live dashboard only counts passes that have visual
        # evidence. Since August 2026, a successful LOCAL save counts as captured:
        # the path is recorded immediately as local://<filename> when the image is
        # written to disk, and the async archive worker later flips it to
        # bremen://<filename> once the object is on Bremen MinIO. Both prefixes (plus
        # the pre-August-2026 minio:// legacy prefix) therefore mean "captured";
        # only NULL/"" means the pass has no image.
        with self.Session() as session:
            result = (
                session.query(VehiclePass)
                .filter(VehiclePass.image_path.isnot(None))
                .filter(VehiclePass.image_path != "")
                .filter(
                    or_(
                        VehiclePass.image_path.like("minio://%"),  # Legacy minio prefix
                        VehiclePass.image_path.like("local://%"),  # Local prefix (pre-archive)
                        VehiclePass.image_path.like("bremen://%"),  # Bremen archive prefix
                    )
                )
                .order_by(VehiclePass.timestamp.desc())
                .limit(limit)
                .all()
            )
        return result

    def close(self):
        self.engine.dispose()

    @log_execution_time
    def get_config_setting(self, category: str, key: str):
        """Get a single active config setting."""
        with self.Session() as session:
            setting = session.query(ConfigSetting).filter_by(category=category, key=key, is_active=True).first()
            return setting.value if setting else None

    @log_execution_time
    def get_config_category(self, category: str) -> dict:
        """Get all active settings for a category."""
        with self.Session() as session:
            settings = session.query(ConfigSetting).filter_by(category=category, is_active=True).all()
            return {setting.key: setting.value for setting in settings}

    @log_execution_time
    def update_config_setting(
        self, category: str, key: str, value, coordinate_system=None, updated_by="system", change_reason="Config update"
    ):
        """Update a config setting, keeping history."""
        with self.Session() as session:
            # Deactivate old setting if it exists
            old_setting = session.query(ConfigSetting).filter_by(category=category, key=key, is_active=True).first()

            if old_setting:
                old_setting.is_active = False
                session.flush()  # Ensure constraint is satisfied before inserting new record

            # Create new setting
            new_setting = ConfigSetting(
                category=category,
                key=key,
                value=value,
                coordinate_system=coordinate_system,
                updated_by=updated_by,
                change_reason=change_reason,
            )
            session.add(new_setting)
            session.commit()
            logger.info(f"Updated config: {category}.{key} = {value}")

    @log_execution_time
    def get_config_history(self, category: str, key: str, limit: int = 10):
        """Get change history for a config setting."""
        with self.Session() as session:
            history = (
                session.query(ConfigSetting)
                .filter_by(category=category, key=key)
                .order_by(ConfigSetting.created_at.desc())
                .limit(limit)
                .all()
            )

            return [
                {
                    "value": h.value,
                    "created_at": h.created_at,
                    "updated_by": h.updated_by,
                    "change_reason": h.change_reason,
                    "is_active": h.is_active,
                }
                for h in history
            ]

    # ==========================================
    # Full Config Backup/Restore
    # ==========================================

    def save_full_config(self, yaml_string: str) -> None:
        """Persist the full config YAML to the database for disaster recovery."""
        self.update_config_setting(
            category="system",
            key="full_config_yaml",
            value=yaml_string,
            updated_by="config_save",
            change_reason="Config file saved",
        )

    def load_full_config(self) -> str | None:
        """Load the most recent full config YAML from the database."""
        return self.get_config_setting(category="system", key="full_config_yaml")

    # ==========================================
    # Vehicle Attributes Methods
    # ==========================================

    @log_execution_time
    def get_vehicle_stats_summary(self) -> dict | None:
        """Get summary stats: total labeled, distinct makes, coverage %."""
        with self.Session() as session:
            result = session.execute(
                text("""
                SELECT
                    (SELECT COUNT(*) FROM vehicle_labels) AS total_labeled,
                    (SELECT COUNT(DISTINCT make) FROM vehicle_labels
                     WHERE make NOT IN ('unknown', 'other')) AS make_count,
                    ROUND(
                        (SELECT COUNT(*) FROM vehicle_labels)::numeric * 100.0
                        / GREATEST((SELECT COUNT(*) FROM vehicle_passes), 1),
                        1
                    ) AS coverage_pct
                """)
            ).first()
            if result and result.total_labeled > 0:
                return {
                    "total_labeled": result.total_labeled,
                    "make_count": result.make_count,
                    "coverage_pct": float(result.coverage_pct),
                }
            return None

    @log_execution_time
    def get_vehicle_type_distribution(self) -> list[dict]:
        """Get vehicle type counts ordered by frequency."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT vehicle_type, COUNT(*) AS cnt
                FROM vehicle_labels
                WHERE vehicle_type NOT IN ('unknown', 'other')
                GROUP BY vehicle_type
                ORDER BY cnt DESC
                """)
            ).fetchall()
            return [{"vehicle_type": r.vehicle_type, "count": r.cnt} for r in rows]

    @log_execution_time
    def get_vehicle_color_distribution(self) -> list[dict]:
        """Get vehicle color counts ordered by frequency."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT color, COUNT(*) AS cnt
                FROM vehicle_labels
                WHERE color NOT IN ('unknown')
                GROUP BY color
                ORDER BY cnt DESC
                """)
            ).fetchall()
            return [{"color": r.color, "count": r.cnt} for r in rows]

    @log_execution_time
    def get_top_make_models(self, limit: int = 15) -> list[dict]:
        """Top make/model pairs from vehicle_labels, confidence-gated, with a representative image."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT
                    vl.make,
                    vl.model,
                    COUNT(*) AS cnt,
                    (
                        SELECT vp.image_path
                        FROM vehicle_labels vl2
                        JOIN vehicle_passes vp ON vp.id = vl2.vehicle_pass_id
                        WHERE vl2.make = vl.make
                          AND vl2.model = vl.model
                          AND vp.image_path IS NOT NULL
                          AND vp.image_path != ''
                        ORDER BY vl2.make_model_confidence DESC NULLS LAST
                        LIMIT 1
                    ) AS image_path
                FROM vehicle_labels vl
                WHERE vl.model IS NOT NULL
                  AND vl.make NOT IN ('unknown', 'other')
                  AND vl.make_model_confidence >= :min_conf
                GROUP BY vl.make, vl.model
                ORDER BY cnt DESC
                LIMIT :limit
                """),
                {"limit": limit, "min_conf": MAKE_MODEL_CONFIDENCE_MIN},
            ).fetchall()
            return [
                {"make_model": _format_make_model(r.make, r.model), "count": r.cnt, "image_path": r.image_path}
                for r in rows
            ]

    @log_execution_time
    def get_cluster_gallery(self, limit: int = 30) -> list[dict]:
        """Get representative images for top clusters."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT
                    va.cluster_id,
                    va.vehicle_type,
                    va.color,
                    va.make_model,
                    vp.image_path,
                    cs.cluster_size
                FROM vehicle_attributes va
                JOIN vehicle_passes vp ON vp.id = va.vehicle_pass_id
                LEFT JOIN (
                    SELECT cluster_id, COUNT(*) AS cluster_size
                    FROM vehicle_attributes
                    WHERE cluster_id IS NOT NULL
                    GROUP BY cluster_id
                ) cs ON cs.cluster_id = va.cluster_id
                WHERE va.is_representative = true
                  AND vp.image_path IS NOT NULL
                  AND vp.image_path != ''
                ORDER BY cs.cluster_size DESC NULLS LAST
                LIMIT :limit
                """),
                {"limit": limit},
            ).fetchall()
            return [
                {
                    "cluster_id": r.cluster_id,
                    "vehicle_type": r.vehicle_type,
                    "color": r.color,
                    "make_model": r.make_model,
                    "image_path": r.image_path,
                    "cluster_size": r.cluster_size,
                }
                for r in rows
            ]

    @log_execution_time
    def get_compliance_by_type(self) -> list[dict]:
        """Compliance + stop stats grouped by vehicle_type (labeled subset, all-time)."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT vl.vehicle_type AS label,
                       COUNT(*) AS n,
                       ROUND(SUM((vp.time_in_zone >= 2)::int)::numeric * 100 / COUNT(*), 1) AS compliance_pct,
                       ROUND(AVG(vp.time_in_zone)::numeric, 2) AS avg_stop_s,
                       ROUND(AVG(vp.min_speed)::numeric, 1) AS avg_min_speed
                FROM vehicle_passes vp
                JOIN vehicle_labels vl ON vl.vehicle_pass_id = vp.id
                WHERE vl.vehicle_type NOT IN ('unknown', 'other')
                GROUP BY vl.vehicle_type
                ORDER BY n DESC
                """)
            ).fetchall()
            return [
                {
                    "label": r.label,
                    "n": r.n,
                    "compliance_pct": float(r.compliance_pct),
                    "avg_stop_s": float(r.avg_stop_s),
                    "avg_min_speed": float(r.avg_min_speed),
                }
                for r in rows
            ]

    @log_execution_time
    def get_compliance_by_hour(self) -> list[dict]:
        """Compliance by hour of day (Chicago), all passes."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT to_char(date_trunc('hour', vp."timestamp" AT TIME ZONE 'America/Chicago'), 'HH24') AS hour,
                       COUNT(*) AS n,
                       ROUND(SUM((vp.time_in_zone >= 2)::int)::numeric * 100 / COUNT(*), 1) AS compliance_pct
                FROM vehicle_passes vp
                GROUP BY 1
                ORDER BY 1
                """)
            ).fetchall()
            return [{"hour": r.hour, "n": r.n, "compliance_pct": float(r.compliance_pct)} for r in rows]

    @log_execution_time
    def get_offenders_weekly(self, weeks: int = 16) -> list[dict]:
        """Weekly violation rate over the trailing N weeks."""
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT to_char(date_trunc('week', vp."timestamp" AT TIME ZONE 'America/Chicago'), 'YYYY-MM-DD') AS week,
                       COUNT(*) AS n,
                       SUM(CASE WHEN vp.time_in_zone < 2 THEN 1 ELSE 0 END) AS viols
                FROM vehicle_passes vp
                WHERE vp."timestamp" > now() - make_interval(weeks => :weeks)
                GROUP BY 1
                ORDER BY 1
                """),
                {"weeks": weeks},
            ).fetchall()
            return [
                {
                    "week": r.week,
                    "n": r.n,
                    "viols": r.viols,
                    # Handle weeks with zero traffic so we don't report 0% as "great".
                    "viol_pct": round(r.viols * 100.0 / r.n, 1) if r.n else None,
                }
                for r in rows
            ]

    @log_execution_time
    def get_vehicle_labels_for_passes(self, pass_ids: list[int]) -> Dict[int, dict]:
        """Bulk lookup vehicle labels keyed by vehicle_pass_id.

        make_model is composed from make+model and confidence-gated so a
        below-threshold guess never surfaces as a fact.
        """
        if not pass_ids:
            return {}
        with self.Session() as session:
            rows = session.execute(
                text("""
                SELECT vehicle_pass_id, vehicle_type, color, make, model, make_model_confidence
                FROM vehicle_labels
                WHERE vehicle_pass_id = ANY(:ids)
                """),
                {"ids": pass_ids},
            ).fetchall()
            return {
                r.vehicle_pass_id: {
                    "vehicle_type": r.vehicle_type,
                    "color": r.color,
                    "make_model": _format_make_model(r.make, r.model, r.make_model_confidence),
                }
                for r in rows
            }

    # ==========================================
    # Real-time Insights Methods
    # ==========================================

    @log_execution_time
    def get_peak_hour_today(self):
        """Get today's peak hour with vehicle count in Chicago timezone."""
        with self.Session() as session:
            result = session.execute(
                text("""
                WITH hourly_series AS (
                    SELECT generate_series(0, 23) AS hour
                ),
                today_counts AS (
                    SELECT
                        EXTRACT(hour FROM timestamp AT TIME ZONE 'America/Chicago') AS hour,
                        COUNT(*) AS vehicle_count
                    FROM vehicle_passes
                    WHERE DATE(timestamp AT TIME ZONE 'America/Chicago') = CURRENT_DATE
                    GROUP BY EXTRACT(hour FROM timestamp AT TIME ZONE 'America/Chicago')
                )
                SELECT
                    hs.hour,
                    COALESCE(tc.vehicle_count, 0) AS count,
                    CASE
                        WHEN hs.hour = 0 THEN '12-1 AM'
                        WHEN hs.hour < 12 THEN hs.hour || '-' || (hs.hour + 1) || ' AM'
                        WHEN hs.hour = 12 THEN '12-1 PM'
                        ELSE (hs.hour - 12) || '-' || (hs.hour - 11) || ' PM'
                    END AS display_format
                FROM hourly_series hs
                LEFT JOIN today_counts tc ON hs.hour = tc.hour
                WHERE COALESCE(tc.vehicle_count, 0) > 0
                ORDER BY count DESC, hs.hour
                LIMIT 1
            """)
            ).first()

            if result and result.count > 0:
                return {"hour": result.hour, "count": result.count, "display": result.display_format}
            return None

    @log_execution_time
    def get_compliance_streak(self):
        """Get the longest compliance streak from recent passes using gaps-and-islands technique."""
        with self.Session() as session:
            result = session.execute(
                text("""
                WITH compliance_data AS (
                    SELECT
                        id,
                        timestamp,
                        time_in_zone >= 2.0 AS is_compliant,
                        ROW_NUMBER() OVER (ORDER BY timestamp) as rn
                    FROM vehicle_passes
                    WHERE timestamp >= CURRENT_DATE - INTERVAL '7 days'
                    ORDER BY timestamp
                ),
                groups AS (
                    SELECT
                        id,
                        timestamp,
                        is_compliant,
                        rn - ROW_NUMBER() OVER (PARTITION BY is_compliant ORDER BY timestamp) AS grp
                    FROM compliance_data
                ),
                streaks AS (
                    SELECT
                        is_compliant,
                        grp,
                        COUNT(*) AS streak_length,
                        MIN(timestamp) AS streak_start,
                        MAX(timestamp) AS streak_end
                    FROM groups
                    GROUP BY is_compliant, grp
                )
                SELECT
                    streak_length,
                    streak_start AT TIME ZONE 'America/Chicago' AS start_chicago,
                    streak_end AT TIME ZONE 'America/Chicago' AS end_chicago
                FROM streaks
                WHERE is_compliant = true
                ORDER BY streak_length DESC
                LIMIT 1
            """)
            ).first()

            if result:
                return {"length": result.streak_length, "start": result.start_chicago, "end": result.end_chicago}
            return None

    @log_execution_time
    def get_average_stop_time(self, hours=24):
        """Get average stop time for the last N hours."""
        with self.Session() as session:
            result = session.execute(
                text("""
                SELECT
                    AVG(time_in_zone) AS avg_time_in_zone,
                    AVG(stop_duration) AS avg_stop_duration,
                    COUNT(*) AS sample_size
                FROM vehicle_passes
                WHERE timestamp >= NOW() - INTERVAL ':hours hours'
            """),
                {"hours": hours},
            ).first()

            if result and result.sample_size > 0:
                return {
                    "avg_time_in_zone": round(result.avg_time_in_zone, 1),
                    "avg_stop_duration": round(result.avg_stop_duration or 0, 1),
                    "sample_size": result.sample_size,
                }
            return None

    @log_execution_time
    def get_fastest_vehicle_today(self):
        """Get fastest vehicle from today with timestamp and details."""
        with self.Session() as session:
            result = session.execute(
                text("""
                SELECT
                    min_speed,
                    timestamp AT TIME ZONE 'America/Chicago' AS chicago_time,
                    image_path
                FROM vehicle_passes
                WHERE DATE(timestamp AT TIME ZONE 'America/Chicago') = CURRENT_DATE
                ORDER BY min_speed DESC
                LIMIT 1
            """)
            ).first()

            if result:
                return {
                    "speed": round(result.min_speed, 1),
                    "time": result.chicago_time,
                    "image_path": result.image_path,
                }
            return None

    @log_execution_time
    def get_traffic_summary_today(self):
        """Get comprehensive traffic summary for today."""
        with self.Session() as session:
            result = session.execute(
                text("""
                SELECT
                    COUNT(*) AS total_vehicles,
                    AVG(time_in_zone) AS avg_stop_time,
                    SUM(CASE WHEN time_in_zone >= 2.0 THEN 1 ELSE 0 END) AS compliant_vehicles,
                    MAX(min_speed) AS fastest_speed,
                    COUNT(DISTINCT EXTRACT(hour FROM timestamp AT TIME ZONE 'America/Chicago'))
                        AS active_hours
                FROM vehicle_passes
                WHERE DATE(timestamp AT TIME ZONE 'America/Chicago') = CURRENT_DATE
            """)
            ).first()

            if result and result.total_vehicles > 0:
                # Calculate compliance rate in Python to avoid division by zero
                compliance_rate = (
                    (result.compliant_vehicles / result.total_vehicles * 100) if result.total_vehicles > 0 else 0
                )

                return {
                    "total_vehicles": result.total_vehicles,
                    "avg_stop_time": round(result.avg_stop_time, 1),
                    "compliance_rate": round(compliance_rate, 1),
                    "fastest_speed": round(result.fastest_speed, 1),
                    "active_hours": result.active_hours,
                }
            return None
