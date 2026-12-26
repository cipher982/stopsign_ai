# Speed Tracking

Pipeline (tracking.py), layers before storage:
1. **Median over the last 6 Kalman-smoothed positions** → kills single-frame bbox outliers
2. **EMA α=0.5** → `raw_speed` (used for stop detection)
3. **EMA α=0.3** → `speed` (heavier lag, display/parked logic)

`min_speed` stored in DB = **5th percentile of all `raw_speed`** samples while car in stop zone.

## Thresholds (live `/app/config/config.yaml`; `config/config.example.yaml` differs)
- `stop_speed_threshold: 20` — raw_speed ≤ 20 px/s counts toward `stop_duration`
- `max_movement_speed: 20` — same threshold for "stationary"
- `unparked_speed_threshold: 30` — triggers unparked transition

## Data Quality — What to Filter
- **Exclude `time_in_zone >= 30`** (191 records, Feb 2026): parked cars where the 60s zone timeout didn't fire; `min_speed ≈ 0`, hours-long zones — tracking artifacts
- **Anomaly window `2026-02-19 18:00` – `2026-02-21 14:00`**: stop zone misconfigured (in intersection); Feb 20 zero records; 39 affected records
- **Calibrated stops** (parked-car noise floor, Feb 2026, ~53k passes — `docs/analysis/2026-02-21-stop-calibration.md`): noise floor ~6 px/s (parked p95 < 2.3, max 6.1); `min_speed < 10 px/s` = hardware-calibrated stop (above noise, below bimodal 10-15 dip); full stop = `min_speed < 10 AND time_in_zone >= 3s` ≈ 10.8% of clean traffic
- Score on `time_in_zone` (primary); `min_speed` is a binary gate — don't use speed alone
