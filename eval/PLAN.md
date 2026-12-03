# Stop Sign detector eval: plan (draft for review, 2026-12-03)

## Why

Production (`video_analyzer`) runs YOLO11-L ONNX on CPU (`YOLO_DEVICE=cpu`, chosen so the RTX 3090
idles in P8 instead of P2). With ONNX Runtime default threading on a 128-core EPYC it averages ~47
cores and still only reaches 0.2-0.8 inferences/s (0.5-1 s each) against a 12-15 fps feed, so the
ByteTrack + stop-zone logic gets too few frames to follow a car through the zone. Goal: find the
cheapest detector configuration that tracks cars through the zone about as well as the biggest
model, and know its false-negative / false-positive cost.

## Ground truth decision (David)

No human labels. The biggest available model is the golden path; every candidate is scored by
how far it falls from it. YOLO27 is announced but has no public weights (docs.ultralytics.com/models/yolo27,
checked 2026-12-03), so the gold is **YOLO26x at imgsz 1280 on the full 2560x1440 frame, GPU,
conf 0.25**. As a sanity check of the gold itself, RF-DETR-L (different architecture, transformer)
also labels the frames and we report gold-vs-RF-DETR agreement; disagreement there bounds how much
the per-candidate numbers mean.

## Data

Frigate already records the same camera (`tapo_c120`, 2560x1440, 20 fps H.264, 10 s segments,
motion-retained 180 days) at `/mnt/storage/frigate/recordings/<date>/<UTC hour>/tapo_c120/` on cube.
Production reads the same stream via go2rtc, so pixels and geometry match production.
The camera was factory reset and re-aimed on 2026-12-02; the stop zone was redrawn
2026-12-03 10:39 CST. Only footage from 2026-12-02 20:00 UTC onward is used (~20 h: day, dusk, night).
Before use, a frame from the oldest and newest hour is rendered with the live zone polygon drawn on
it to confirm the aim did not change inside the window.

- **Frame set (Level 1):** ~2,000 frames sampled uniformly in time across the window, plus
  oversampling of frames with motion near the intersection so the set is not mostly empty street.
  Each frame tagged day/night by timestamp (sunrise/sunset for Crestwood) and mean luminance.
- **Clip set (Level 2):** ~40-60 contiguous runs of segments (30-90 s each) in which the gold
  tracker sees a vehicle enter the stop zone.

## Region of interest

Live config (`/app/config/config.yaml`) stop zone, pre-stop line and capture line are all inside
roughly x 1100-2300, y 900-1200 of the 2560x1440 frame. Production feeds the whole frame
(scaled 0.75, letterboxed to 640). Scoring counts only gold vehicles whose box centre falls inside
an "area of interest": the bounding rectangle of zone + lines, padded by 300 px. Vehicles elsewhere
(parked down the street, far background) neither count as misses nor as false positives.

## Candidates

Ultralytics COCO-pretrained, vehicle classes = production's `vehicle_classes` (bicycle, car,
motorcycle, bus, train, truck), merged class-agnostic as "vehicle":

- YOLOv8 n/s/m/l/x, YOLOv9 t/s/m/c/e, YOLOv10 n/s/m/b/l/x, YOLO11 n/s/m/l/x, YOLO26 n/s/m/l/x
- RF-DETR nano/small/medium (Apache-2.0, non-YOLO)

Input configurations per model:
- `full@{320,480,640}`: whole frame letterboxed (production's approach; 640 = production today)
- `roi@{320,480,640}`: the area-of-interest crop only, letterboxed (more pixels per car)

## Level 1: frame-level detection vs gold

Per model x config, conf 0.25 (production threshold), class-agnostic NMS IoU 0.45 (or NMS-free head
where the model has one):
- **Recall** of gold vehicles in the area of interest at IoU >= 0.5 (also report IoU >= 0.3, since
  tracking tolerates loose boxes)
- **False positives per 100 frames** (detections in the area of interest with no gold match)
- Split by day / night, and by gold box size (small / medium / large)
- **CPU cost**: ONNX Runtime FP32 on cube, `intra_op_num_threads=4`, `inter_op=1`, pinned with
  `taskset` to 4 otherwise-quiet cores; median and p95 ms over 100 runs after warm-up.
  Derived: max sustainable fps on 4 threads, and core-seconds per frame.

Accuracy runs on GPU (fast); only latency is measured on CPU. GPU use is a batch job; the cards
return to idle afterwards.

## Level 2: does tracking through the zone survive?

For the clips, run each shortlisted candidate (top ~8 by Level 1 recall-per-ms, plus YOLO11-L as
today's baseline) through **production's own detector wrapper and ByteTrack settings**
(`stopsign/onnx_detector.py`, `sv.ByteTrack(track_activation_threshold=0.5, lost_track_buffer=30, ...)`)
at the frame rate that candidate can actually sustain on 4 CPU threads (capped at 15 fps), by
dropping frames the same way the analyzer's staleness skip does. Gold = YOLO26x@1280 on every
frame at 15 fps through the same tracker.

Events per clip: a "zone pass" = a track whose box polygon intersects the live stop-zone polygon
for >= `in_zone_frame_threshold` frames. Match candidate passes to gold passes by time overlap.
Report: missed passes, extra passes, ID switches inside the zone, error in time-in-zone, and error in
the zone's minimum speed (px/s, same 6-sample median + EMA as `tracking.py`).

Stretch (if time): replay the clips through the real `StopDetector` with a stub database to compare
recorded full stop / rolling / no-stop verdicts directly.

## Deliverables

- `eval/` in the stopsign repo: `extract_frames.py`, `label_gold.py`, `run_level1.py`,
  `bench_cpu.py`, `run_level2.py`, `report.py`; one command re-runs everything for a new model.
- Data and outputs on cube under `/scratch/agents/stopsign-eval/` (not in git).
- A report: one table per level, a recall-vs-CPU-ms scatter, day/night split, and a recommendation:
  the cheapest config within ~5% of gold on Level 2 pass recall and verdict agreement.

## Known limits

- Gold is a model, so candidates that share its failure modes (same training data, COCO) look
  better than they are. RF-DETR agreement and a visual spot check of ~30 disagreement frames are the
  only checks on that.
- Footage is ~20 h from one camera in early December; no snow/rain unless it happened.
- CPU timings on a shared 128-core host are noisy; repeat runs and report p95.
- AGPL licence applies to Ultralytics weights (already the case in production).

## Not in scope now (follow-ups)

Fine-tuning a nano model on gold labels from this camera (distillation), INT8 quantisation /
OpenVINO, motion gating to skip empty frames, frame-skip schedules.

---

## Review outcome (2026-12-03): what changed

Reviewed by `hatch gemini neon` (run hatch_20261203T165826.241644000Z_18bfa716b23a4847) and
`hatch deepseek --reasoning-effort max` (run hatch_20261203T165826.975802000Z_ea42990ac8208012).

Accepted:
- **The real bottleneck is a cliff, not a slope** (both). `video_analyzer.py` skips YOLO when a frame
  is older than 1.5 frame budgets (100 ms at 15 fps) and only forces an inference every
  `ANALYZER_INFERENCE_INTERVAL_SEC` (5 s). Any detector slower than ~67-100 ms per frame end-to-end
  collapses to 0.2 inferences/s. Production also builds `ort.InferenceSession` with no
  `SessionOptions`, so ORT spreads across all 128 cores. CPU benchmark runs first and includes
  YOLO11-L with default threads (today) vs 4/8 pinned threads, end to end (preprocess + run + decode).
- **Gold on the ROI crop at 1280, not the full frame** (deepseek): YOLO26x on the area-of-interest
  crop at imgsz (640, 1280). **Consensus gold** = YOLO26x boxes that RF-DETR-L also finds (IoU >= 0.5);
  metrics reported against both.
- **Confidence sweep offline** (both): detect once at conf 0.05, cache, score at 0.10/0.25/0.50.
  0.25 is production's detection threshold; 0.50 is ByteTrack's track-start threshold.
- **NMS class-agnostic IoU 0.7**, matching production (both).
- **Rectangular ROI inputs** (both): ROI crop exported at (320, 640), (384, 800), (448, 928)
  instead of square letterbox; `full@640` stays as today's baseline; `full@320` dropped.
- **Moving vs parked split** (neon): a gold box present at the same place 5 s later in the same
  segment counts as parked. Recall is reported for moving vehicles separately.
- **Level 2 uses production's real `CarTracker` + `StopDetector`** with the database and image
  upload stubbed (both), on the same 15 fps frame schedule for every candidate so only detections
  differ. Output: full / rolling / no-stop verdict confusion vs gold, missed and extra passes.
  Clips chosen from Frigate's own car events whose path crosses the stop zone, plus hard-negative
  clips with no crossing.
- **Funnel, not grid** (both): stage A = all candidates at their production-like config; stage B =
  input-size sweep for the top few; Level 2 for the shortlist.
- Pin ultralytics / rfdetr versions and weight hashes; freeze detections to parquet so results can be
  re-scored without re-inference.

Rejected:
- *Use the zone from `config_settings` as of each clip* (deepseek #6). The camera aim is unchanged
  across the window (verified by rendering the first, middle and last frames with the polygon); the
  old zone was the misaligned one David replaced, so the live zone is the correct geometry for all of it.
- *Cut YOLOv9/v10 entirely* (deepseek). David asked for them; they run through Ultralytics at no
  extra adapter cost on the GPU accuracy pass. Kept at small sizes only.

Deferred (noted in the report as next steps): OpenVINO EP, INT8, motion-gating duty cycle,
real-fps replay through the skip policy (moot once the skip policy is fixed).
