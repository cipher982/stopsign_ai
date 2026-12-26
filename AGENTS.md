# Stop Sign AI

Watches a stop sign over RTSP, detects vehicles and scores whether they stop. Four Compose services:
`rtsp_to_redis` -> Redis -> `video_analyzer` (CPU YOLO) -> `ffmpeg_service` (HLS) and `web_server`.

This repo is public. Hosts, databases, secrets, ads and labeling jobs are in the private estate notes:
`~/git/me/domains/mytech/infrastructure/manual-apps/stopsign/README.md`. Read them before deploying or
querying production.

```bash
make test
~/git/me/domains/mytech/bin/manual-app deploy stopsign --repo-dir ~/git/stopsign_ai --services web_server
```

`--services` takes any of the four names; name all four for a full release. The live Compose file is the one
beside the private notes; keep `docker/production/docker-compose.yml` in step with it.

## Traps

- The camera is on WiFi through exterior walls and stays there. Loss is accepted, not fixable.
- `rtsp_to_redis` is healthy by `/ready`, not `/healthz`: a starved camera still looks alive.
- Without a CPU pin, OpenCV's pool spins on every core of the host.
- `config/config.example.yaml` differs from the live `/app/config/config.yaml`; zones and thresholds are
  versioned in the `config_settings` table.
- Thumbnails are cached forever by URL: bump `THUMBNAIL_VARIANT` (`stopsign/web/services/images.py`) on any
  rendering change. Evidence images are always `object-fit: contain`.
- The player runs about 19 s behind live on purpose. Jumps without a freeze are missing segments on the
  viewer's network, not the server.
- Score stops on `time_in_zone`; `min_speed` is only a yes/no gate. Drop rows with `time_in_zone >= 30`
  (parked cars) and 2026-02-19 18:00 to 2026-02-21 14:00 (zone misplaced).
- Green, amber and red mean the verdict and nothing else; magenta is identity only. Tokens: `static/base.css`.

## Docs

`docs/speed-tracking.md` (pipeline, thresholds), `docs/stream-debug-harness.md`, `docs/analysis/`
(stop calibration, ingest starvation), `eval/README.md` (choosing a model).
