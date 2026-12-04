# Detector eval

Scores any detector against the biggest available model on this camera's own footage, then replays
real passes through production's tracking and stop logic. Plan, review outcome and decisions:
`PLAN.md`. First run and results: 2026-12-03, report at https://claude.ai/artifact/H7zXYk95VY6GhKKjXYYnCS.

Runs on cube; scratch and outputs live in `/scratch/agents/stopsign-eval` (`EVAL_ROOT`), with a uv
venv there (ultralytics, rfdetr, onnxruntime, supervision 0.27) and a copy of this repo with its own
venv in `stopsign_src/` for the replay. Copy the live `/app/config/config.yaml` to `$EVAL_ROOT/config.yaml`.

| Step | Script | What |
|---|---|---|
| 1 | `aim_check.py` | Draw the live zone on first/middle/last frames; confirm the camera did not move |
| 2 | `extract_frames.py`, `tag_night.py` | 4,000 frames from Frigate recordings since `WINDOW_START` |
| 3 | `run_detect.py` via `queue.sh` | Gold (`yolo26x roi@640x1280`), check (`rfdetr-large roi@640x1344`) and every candidate, GPU, cached at conf 0.05 |
| 4 | `score_level1.py` | Recall vs gold for intersection-size vehicles, moving/parked, day/night, false positives |
| 5 | `bench_cpu.py`, `bench_all.sh` | ONNX Runtime ms a frame end to end, 4 pinned threads; `--default-ort` reproduces production |
| 6 | `select_clips.py` | Clips around Frigate car events that cross the stop zone, plus empty-street clips |
| 7 | `level2_detect.py` | Decode clips at 15 fps once, run several detectors per frame |
| 7b | `level2_prod.py` (run in `stopsign_src`) | The production detector code itself (0.75 scale, ROI from the zone config, ORT thread cap) on the same clips; the pre-deploy check for a model swap |
| 8 | `level2_replay.py` (run in `stopsign_src`) | Production ByteTrack + CarTracker + StopDetector with storage stubbed |
| 9 | `score_level2.py`, `report_data.py` | Pass recall and verdict agreement vs gold; CSVs for the report |

To evaluate a new model: add it to a job list, rerun steps 3-5 for it, add it to a `level2_detect.py`
call and rerun 8-9. Everything is cached per model, so nothing else reruns.

## Findings worth keeping (2026-12-03)

- **Verdicts depend on detector rate.** The tracker's speed filters count samples and were
  calibrated (Feb 2026) at 15 detections/s. Replaying the 96 passes with gold detections at a
  simulated rate (`REPLAY_HZ`, `rate_score.py`): full stops kept 11/11 at 15/s, 6/11 at 10/s,
  4/11 at 5/s (after the warm-up and track-quality fixes in a25b178f; before them 3/11 and 0/11).
  Production must detect every frame; `detector_frames_superseded_total` rising means it is not.
- **Time-based speed filters were tried and rejected.** Expressing the median windows, EMA and
  decel slope in seconds helped slightly at 5-10/s but dropped full stops to 5/11 at 15/s:
  min_speed rose (e.g. 8 -> 16 px/s) past the `< 12` gate. Any filter change moves the stop
  calibration, and the gold model runs through the same tracker, so this eval cannot recalibrate
  it. That needs hand-labelled stops.
- **int8:** OpenVINO int8 matches fp32 on passes and full stops; ONNX Runtime int8 is slower than
  fp32 on cube's Zen 3 (no VNNI) unless u8s8 + reduce_range, and loses more boxes.
