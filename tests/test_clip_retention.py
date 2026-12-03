"""Local replay clips are pruned only once uploaded, and a low disk stops new builds."""

import logging
import os
from collections import namedtuple
from types import SimpleNamespace

import pytest

from stopsign.web.services import clips

_Usage = namedtuple("_Usage", "total used free")


class FakeDb:
    def __init__(self, statuses):
        self.statuses = statuses
        self.updates = []
        self.read_only_mode = False

    def get_clip_statuses(self, pass_ids):
        return {pid: self.statuses[pid] for pid in pass_ids if pid in self.statuses}

    def update_clip_status(self, pass_id, status, clip_path=None, clip_error=None):
        self.updates.append((pass_id, status))


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(clips, "CLIP_DIR", str(tmp_path))
    monkeypatch.setattr(clips, "_last_low_disk_log", -1e9)
    monkeypatch.setattr(clips, "_last_over_cap_log", -1e9)


def _make_clips(tmp_path, ids):
    paths = {}
    for n, pid in enumerate(ids):
        p = tmp_path / f"clip_{pid}_{1_700_000_000 + n}.mp4"
        p.write_bytes(b"mp4")
        os.utime(p, (1_000 + n, 1_000 + n))  # oldest first
        paths[pid] = p
    return paths


def test_outage_backlog_is_kept_and_only_uploaded_clips_are_pruned(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(clips, "LOCAL_CLIP_MAX_COUNT", 3)
    # Oldest four are un-uploaded ('local') from a MinIO outage; two newest are uploaded.
    paths = _make_clips(tmp_path, [1, 2, 3, 4, 5, 6])
    db = FakeDb({1: "local", 2: "local", 3: "local", 4: "local", 5: "ready", 6: "ready"})

    with caplog.at_level(logging.ERROR, logger=clips.logger.name):
        clips._prune_local_clips(db)

    assert all(paths[pid].exists() for pid in (1, 2, 3, 4)), "an un-uploaded clip was deleted"
    assert not paths[5].exists() and not paths[6].exists()
    assert "not uploaded to MinIO yet" in caplog.text


def test_prunes_oldest_uploaded_first_down_to_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(clips, "LOCAL_CLIP_MAX_COUNT", 2)
    paths = _make_clips(tmp_path, [10, 11, 12, 13])
    db = FakeDb({10: "ready", 11: "local", 12: "ready", 13: "ready"})

    clips._prune_local_clips(db)

    assert [pid for pid, p in paths.items() if p.exists()] == [11, 13]


def test_unknown_status_and_foreign_files_are_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(clips, "LOCAL_CLIP_MAX_COUNT", 0)
    paths = _make_clips(tmp_path, [20, 21])
    odd = tmp_path / "clip_manual.mp4"
    odd.write_bytes(b"mp4")

    clips._prune_local_clips(FakeDb({21: "ready"}))  # pass 20 missing from DB

    assert paths[20].exists() and odd.exists()
    assert not paths[21].exists()


def test_db_failure_deletes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(clips, "LOCAL_CLIP_MAX_COUNT", 0)
    paths = _make_clips(tmp_path, [30, 31])

    class BrokenDb(FakeDb):
        def get_clip_statuses(self, pass_ids):
            raise RuntimeError("db down")

    clips._prune_local_clips(BrokenDb({}))
    assert all(p.exists() for p in paths.values())


def test_under_cap_does_not_query_db(monkeypatch, tmp_path):
    monkeypatch.setattr(clips, "LOCAL_CLIP_MAX_COUNT", 5)
    _make_clips(tmp_path, [40])

    class NoQueryDb(FakeDb):
        def get_clip_statuses(self, pass_ids):
            raise AssertionError("queried under cap")

    clips._prune_local_clips(NoQueryDb({}))


def test_disk_floor(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(clips, "CLIP_MIN_FREE_BYTES", 100)
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda _p: _Usage(1000, 950, 50))
    with caplog.at_level(logging.ERROR, logger=clips.logger.name):
        assert clips._clip_disk_has_room() is False
    assert "Clip disk floor reached" in caplog.text

    monkeypatch.setattr(clips.shutil, "disk_usage", lambda _p: _Usage(1000, 100, 900))
    assert clips._clip_disk_has_room() is True

    monkeypatch.setattr(clips, "CLIP_MIN_FREE_BYTES", 0)
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda _p: _Usage(1000, 1000, 0))
    assert clips._clip_disk_has_room() is True


def test_build_skips_ffmpeg_below_floor_but_still_uploads_existing(monkeypatch, tmp_path):
    now = 2_000_000_000.0
    monkeypatch.setattr(clips.time, "time", lambda: now)
    monkeypatch.setattr(clips, "CLIP_MIN_FREE_BYTES", 100)
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda _p: _Usage(1000, 999, 1))
    segments = [{"path": "seg.ts", "start": now - 600, "end": now, "duration": 2.0}]
    monkeypatch.setattr(clips, "_load_hls_segments", lambda _p: segments)

    def no_ffmpeg(*_a, **_k):
        raise AssertionError("ffmpeg ran below the disk floor")

    monkeypatch.setattr(clips.subprocess, "run", no_ffmpeg)
    db = FakeDb({})
    app = SimpleNamespace(state=SimpleNamespace(db=db))
    pass_data = SimpleNamespace(
        id=7,
        entry_time=now - 300,
        exit_time=now - 290,
        stop_duration=1.0,
        clip_error=None,
        stream_lag_est_sec=0.0,
        stream_queue_depth_exit=None,
    )

    assert clips._build_clip_for_pass(app, pass_data) is False
    assert db.updates == []  # status untouched, so the pass is retried

    # An already-built local clip still gets its upload retried at the floor.
    (tmp_path / f"clip_7_{int(pass_data.exit_time)}.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(clips, "_upload_clip_to_minio", lambda *_a: True)
    monkeypatch.setattr(clips, "_prune_local_clips", lambda _db: None)
    assert clips._build_clip_for_pass(app, pass_data) is True
    assert db.updates == [(7, "ready")]
