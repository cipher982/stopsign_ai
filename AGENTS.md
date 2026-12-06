# Stop Sign AI - Deployment & Architecture

## Deployment Overview
Production is one four-service Docker Compose release on **cube**, managed by the estate manual-app `stopsign` (manifest `~/git/me/domains/mytech/infrastructure/manual-apps/stopsign/app.json`):
1. `rtsp_to_redis` - captures the RTSP stream (`rtsp://frigate:8554/tapo_main` via Frigate's `go2rtc` over `stopsign-net`) and pushes frames to Redis.
2. `video_analyzer` - CPU ONNX AI detection/tracking (`YOLO_DEVICE=cpu` on EPYC so RTX 3090 GPU 0 idles in P8). Model YOLO26s at 320x640, int8 OpenVINO (`yolo26s-320x640-int8.xml`; `YOLO_MODEL_NAME` in cube's `docker/production/.env`, fp32 `yolo26s-320x640.onnx` from release `v0.4.0-onnx` is the rollback), 4 threads (`YOLO_CPU_THREADS`), detection in a worker thread on the newest frame, run only on the zone and lines padded by `YOLO_ROI_PAD_PX` (300 raw px; `YOLO_ROI=off` for the whole frame). Pick models with `eval/` (README there). Pinned to 16 CPUs (8 cores) on one NUMA node (`cpuset`, override `VIDEO_ANALYZER_CPUSET`) with `OPENCV_THREAD_POOL_ACTIVE_WAIT_WORKER=0`: unpinned, OpenCV, TBB and OpenBLAS size their thread pools to all 128 CPUs and OpenCV's workers yield-spin between frames (~0.7 cores, measured 2026-12-05). The live Compose file is the estate copy (`~/git/me/domains/mytech/infrastructure/manual-apps/stopsign/compose.yaml`); keep `docker/production/docker-compose.yml` in step with it.
3. `ffmpeg_service` - HLS segment generation for the web stream.
4. `web_server` - FastAPI web interface + API.
All four images build from the same Stop Sign checkout and Compose project. The producer's runtime env remains on cube at `/home/drose/manual-apps/stopsign_ai/rtsp_to_redis/.env`; it is referenced by the release Compose file and is not copied into git. Deploy with an explicit scope, for example `~/git/me/domains/mytech/bin/manual-app deploy stopsign --repo-dir ~/git/stopsign_ai --services video_analyzer` for analyzer/database changes, or `--services web_server` for web-only changes. Use all four service names for a coordinated full release; scoped deploys use `--no-deps` and wait for each selected Compose healthcheck plus `/healthz`.

## Frontend Design System
"Field Instrument" (Aug 2026, replaced the win98 theme): dark asphalt ground, verdict semantics green/amber/red (`--ok/--warn/--bad`) as the ONLY data colors, magenta `--accent` as identity-only, Overpass + Overpass Mono type, verdict stamp chips (FULL STOP / ROLLING STOP / NO STOP) site-wide. Tokens in `static/base.css`; page CSS in each template's style block. Rules: evidence images always `object-fit: contain` on `--well` (cover re-crops the tight capture crops); thumbnails served by `/vehicle-thumb/{obj}?v=<variant>` — bump `THUMBNAIL_VARIANT` (stopsign/web/services/images.py) on any rendering change because Cloudflare caches immutably by URL.

## Data Persistence

### PostgreSQL (shared container on clifford, NOT cube)
- **Location**: `clifford.coin-castor.ts.net:5432/stopsign` (Tailscale TCP)
- **Container**: `kgcos0o4cw4ok0ss0g08wswo` — one retained PostgreSQL 16 daemon shared with Collector; the empty legacy `rag` DB was retired 2026-07-29
- **Tables**: `vehicle_passes` (timestamp, speed, stop duration, time_in_zone, image_path), `vehicle_pass_raw` (per-pass raw evidence incl `capture` bbox/crop geometry since Aug 2026), `vehicle_labels` (per-pass gpt-5.6-luna closed-vocab labels, Aug 2026, 67.7k rows ≈ 99% of imaged passes — feeds /vehicles + per-pass badges, make/model confidence-gated at 0.7), `vehicle_attributes` (legacy cluster pipeline, frozen Feb 2026 — only the /vehicles "Cluster Gallery" regulars view), `config_settings` (versioned config, full history)
- **Data**: ~73k passes as of Aug 2026 (`SELECT COUNT(*) FROM vehicle_passes`)
- **Labeling**: `scripts/label_passes.py` — resumable, idempotent, 50-way concurrent; ~$0.00004/pass (`z-ai/glm-5.3-flash` via OpenRouter, chosen by a bake-off on 2026-10-16); needs DB_URL, OPENROUTER_API_KEY, BREMEN_MINIO_* env and `--extra db --extra storage --extra labeling`. Incremental: `scripts/label_increment.sh` runs daily via cube cron (~210 passes/day ≈ $0.01/day); it pulls DB_URL/OPENROUTER_API_KEY/BREMEN_MINIO_* from the `stopsign-ai` Infisical project at runtime via `infisical run` (same Universal Auth machine identity as the containers), logs to `/home/drose/manual-apps/stopsign/logs/label_increment.log`. Moved off OpenAI on 2026-10-16: the old key was a Zeta-billed key that got revoked, freezing labels for a day.
- **Env**: Infisical `DB_URL` injects restricted owner/login `stopsign_app` into analyzer + web. The old shared-superuser URL is a bounded rollback artifact through 2026-08-05, not an app credential.

### Images (Bremen NAS MinIO, NOT clifford)
- **Bucket**: `vehicle-images` (clips: `vehicle-clips`) on the Bremen NAS MinIO, env `BREMEN_MINIO_*`
- **Format**: cropped JPEGs `vehicle_{uuid}_{timestamp}.jpg`. `image_path` is `local://…` until the upload lands, then `stopsign/image_storage.py` rewrites it to `bremen://…`; `minio://` is the pre-August-2026 clifford prefix.

### Data Flow
1. RTSP camera → rtsp_to_redis → **Redis** (raw frames, cube)
2. `video_analyzer`: Redis frames → YOLO → tracking logic
3. Capture: crop → cube disk, then Bremen MinIO (`StopDetector.capture_car_image`). Stop-zone exit: metrics → **PostgreSQL** on clifford through the `stopsign/pass_spool.py` outbox (`Database.add_vehicle_pass`)
4. `web_server` queries PostgreSQL and serves images at `/vehicle-image/` from cube's copy, else from Bremen

## HLS Stream

```
Camera (WiFi) → RTSP → rtsp_to_redis → Redis → ffmpeg_service → HLS → web_server
```
- `ffmpeg_service`: 2s segments, `HLS_LIST_SIZE=450` (~15 min rolling window), libx264 `veryfast` CPU encode (`FFMPEG_PRESET`; `medium` cost ~1.4 cores until 2026-12-05); `web_server` serves `/stream/stream.m3u8`
- Player quirk (root-caused Aug 2026): ffmpeg writes `EXT-X-TARGETDURATION:4` (rounds 2s segments up), so hls.js targets `liveSyncDurationCount(5) × 4 = 20s` behind live edge with a `10 × 4 = 40s` correction ceiling. The player deliberately runs ~19s behind.

External access: the site and its player use same-origin `/stream/stream.m3u8` through the Cloudflare Tunnel. `stream.crestwoodstopsign.com` is a clifford-caddy route to cube's :8002 over Tailscale; it was tried as the player's source and reverted as slower (`docs/tasks/homepage-performance-experiments.md`, E6). Sauron's `stopsign-camera-health` job (every 30 min) grabs a frame from the tunnel URL.

## Implementation Details
- **Capture**: images at the "capture line" crossing (configurable via debug UI); a track the detector only picks up *past* that line - a third of passes, most of them after dark - is photographed at its first usable view instead, so a recorded pass always carries a picture. 40% bbox padding since Aug 2026 (broad archival crop; detection bbox + crop rect recorded in `vehicle_pass_raw.capture` for later tight re-cropping), synchronous local save + async Bremen upload, 1:1 `image_path` mapping
- **Capture link (fixed constraint)**: the camera is on WiFi through exterior walls and stays there — loss is accepted, not fixable. RTSP runs over TCP (`OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`) so lost packets are retransmitted instead of decoded as corrupt slices. `rtsp_to_redis` guards the *frame arrival rate* (`RTSP_MIN_INPUT_FPS`, reconnect at `RTSP_LOW_FPS_RECONNECT_SEC`, process exit at `RTSP_LOW_FPS_EXIT_SEC`) as well as picture motion, because the MAD freeze detector reports healthy through a starved-but-live camera — see `docs/analysis/2026-09-11-ingest-starvation-postmortem.md`. Its `/ready` (not `/healthz`) is what the compose healthcheck probes.
- **Config**: `/app/config/config.yaml` (volume-mounted); dynamic web-UI updates → `config_settings` (versioned stop zones, lines, thresholds)
- **Zone editor**: `/debug` (lines and zones) and `/docs` need `STOPSIGN_ENABLE_DEBUG=true` plus `STOPSIGN_ADMIN_TOKEN`, both in Infisical `stopsign-ai/prod`. A browser signs in at `/debug/login` with the token and gets a 30-day HttpOnly cookie; scripts send `Authorization: Bearer <token>`. Rotating the token signs every browser out.
- **Redis**: ephemeral frame buffer only (no persistence); `raw_frames` (in), `processed_frames` (out); inter-container comms on cube

## Troubleshooting Data
PostgreSQL is in the shared clifford container, not a native host service. `DB_URL` is injected, not visible via `docker exec env`.
```bash
# Get creds from Infisical (Tailscale required for query)
python3 ~/git/me/scripts/infisical-get.py DB_URL --project-id 9c373776-768f-454b-a7b3-d1cc40deb475 --env prod
# → postgresql://stopsign_app:<password>@clifford.coin-castor.ts.net:5432/stopsign
PGPASSWORD="<above>" psql -h clifford.coin-castor.ts.net -p 5432 -U stopsign_app -d stopsign
```
- Tapo C120 password: after a camera reset, change it in all five places together: Infisical `ops-infra/prod` (`TAPO_C120_PASSWORD`, `TAPO_C120_RTSP_MAIN`), Infisical `stopsign-ai/prod` (`RTSP_URL`), the `rtsp_to_redis` `.env` on cube, Frigate (its `.env` is rendered from ops-infra by `~/git/me/domains/mytech/cube/frigate/render-env.sh`), and Scrypted's camera settings.
- Creds are server-side env vars: RTSP at `/home/drose/manual-apps/stopsign_ai/rtsp_to_redis/.env`; main stack at `/home/drose/manual-apps/stopsign/repo/docker/production/.env`

## Speed Tracking

Pipeline (tracking.py), layers before storage:
1. **Median over the last 6 Kalman-smoothed positions** → kills single-frame bbox outliers
2. **EMA α=0.5** → `raw_speed` (used for stop detection)
3. **EMA α=0.3** → `speed` (heavier lag, display/parked logic)

`min_speed` stored in DB = **5th percentile of all `raw_speed`** samples while car in stop zone.

### Thresholds (live `/app/config/config.yaml`; `config/config.example.yaml` differs)
- `stop_speed_threshold: 20` — raw_speed ≤ 20 px/s counts toward `stop_duration`
- `max_movement_speed: 20` — same threshold for "stationary"
- `unparked_speed_threshold: 30` — triggers unparked transition

### Data Quality — What to Filter
- **Exclude `time_in_zone >= 30`** (191 records, Feb 2026): parked cars where the 60s zone timeout didn't fire; `min_speed ≈ 0`, hours-long zones — tracking artifacts
- **Anomaly window `2026-02-19 18:00` – `2026-02-21 14:00`**: stop zone misconfigured (in intersection); Feb 20 zero records; 39 affected records
- **Calibrated stops** (parked-car noise floor, Feb 2026, ~53k passes — `docs/analysis/2026-02-21-stop-calibration.md`): noise floor ~6 px/s (parked p95 < 2.3, max 6.1); `min_speed < 10 px/s` = hardware-calibrated stop (above noise, below bimodal 10-15 dip); full stop = `min_speed < 10 AND time_in_zone >= 3s` ≈ 10.8% of clean traffic
- Score on `time_in_zone` (primary); `min_speed` is a binary gate — don't use speed alone

## Google Ads

Campaign **Stop Sign Nanny - DIY Hackers**: ID `23374137482`, ad group `193403091587`. Search only, exact match, manual CPC, $1/day (~$30/mo), landing `/about`. No conversion tracking (awareness only).

Keywords (19 exact, 3 audience segments):
- **DIY/Maker**: raspberry pi traffic camera, raspberry pi yolo, diy ai camera, yolo live demo, computer vision live stream, traffic camera diy project, ai traffic camera project, home traffic camera ai, diy object detection
- **Frustrated Neighbor**: cars running stop signs, stop sign violations neighborhood, do cars stop at stop signs, traffic safety residential
- **Data/Voyeur**: traffic pattern analysis, vehicle counting camera, intersection traffic data, live traffic camera, real time street camera, watch traffic live

`google-ads-hub query-campaigns` reads spend and status; it is read-only. No agent tool can pause, enable or edit keywords (`~/git/google-ads-cli` is gone).
Later gtag.js: follow HDRPop pattern in `~/git/hdr` (GOOGLE_ADS_ID env var + gtag snippet).

## SEO
Dec 2025: meta (description, Open Graph, Twitter Cards) in `stopsign/web/templates/base.html`; JSON-LD (WebSite, Person, WebApplication, VideoObject, Dataset) from `build_json_ld` in `stopsign/web/services/seo.py`; `/static/robots.txt` → `/robots.txt`; `/static/sitemap.xml` → `/sitemap.xml`, routes in `stopsign/web/routes/infrastructure.py`; Google Search Console sitemap submitted, 3 pages.

## Stream Debug Harness (Aug 2026)

Investigated "live feed jumps multi-seconds, image never freezes". Root cause (proven by CDP fault injection): **failed HLS segment deliveries on the viewer's network path create holes in the MSE buffer; hls.js's GapController seeks over the hole instantly (`bufferSeekOverHole`), so playback jumps 7-8s in one frame with no freeze.** The server pipeline is exonerated (rtsp 15fps steady, ffmpeg dup 0%, all segment numbers present). The white overlay timestamp = capture time; both overlays are burned into the same frames, so a jump shows in the picture too.

Custom tools (shipped in repo, all in `main`):

| Tool | Where | Purpose |
|---|---|---|
| Harness page | `static/debug-harness.html` → `/static/debug-harness.html` | Production-identical hls.js player logging every rendered frame (`requestVideoFrameCallback`), 500ms state (with visibility/focus), hls events, per-segment fetch timing, playlist snapshots, canvas ring (2s cadence), skip detector (>1.5s mediaTime jump), scene-cut detector, `MARK JUMP` button, auto-POST every 60s to `/debug/harness/log`. Exposes `window.__harness.{log,mark,readout}` for live pull. Same origin as the stream (no CORS). |
| Log endpoint | `stopsign/web/routes/debug_api.py` → `POST /debug/harness/log` | Persists captures to `/app/data/debug-logs/` (storage-dir volume). Gated by `require_debug_admin`: 404 unless `STOPSIGN_ENABLE_DEBUG=true`, then a `STOPSIGN_ADMIN_TOKEN` bearer. |
| Server logger | `scripts/debug_server_logger.py` (in web image via `COPY scripts`) | Every 2s: Redis queue depths, ffmpeg health key (dup/fps), analyzer last-frame age, HLS segment production. Run: `docker exec -d <web_server> python scripts/debug_server_logger.py --seconds 900 --interval 2` (detach survives ssh exit; dies with container restart). |
| Analyzer | `scripts/debug_harness_analyze.py` (local) | Merges browser + server logs; re-derives skips from rvfc; classifies `pipeline_gap` (server dup>10% / analyzer age>3s) vs `fetch_gap` (segments missing/slow near skip) vs `render_skip`. `--epoch` flags capture-time of mediaTime 0 (OCR a frameSnap); `--export-snaps` dumps snapshots for OCR. |

Capture flow: open `<origin>/static/debug-harness.html` on the same origin you watch (the site, or cube's Tailscale IP) and paste `STOPSIGN_ADMIN_TOKEN` into its token field (kept in that tab's sessionStorage; saves also need `STOPSIGN_ENABLE_DEBUG=true` on the web server), start the server logger, let it run past what you're investigating, then pull `/app/data/debug-logs/harness_*.json` + `server_*.jsonl` (volume at `/var/lib/docker/volumes/is844go80k088kcgo88s8cs8_storage-dir/_data/debug-logs/`, root-owned, so `sudo tar`) and run the analyzer. Known gotchas: browser `keepalive` fetch caps at 64KB (auto-save must not use keepalive); occluded Chrome windows pause video and resume with a ~100s live-edge seek (real-world trigger for the same symptom); `PerformanceResourceTiming.duration` is ms; hls.js 1.6 load stats live under `stats.loading.{start,end}` (legacy `trequest/tload` are dead).