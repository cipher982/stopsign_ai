"""Level 2 clip set from Frigate's own car events (an independent detector picks the clips).

Positive clip: CLIP_HALF s either side of the moment a Frigate car event's path comes closest to the
live stop-zone polygon (within MARGIN px): long enough to see the approach, the stop and the exit.
Negative clip: a 20 s window with no car event at all (empty street, parked cars, wind, headlights).
Writes clips.parquet: clip_id, t0, t1, kind.
"""

import json
import random
import sqlite3

import cv2
import numpy as np
import pandas as pd
from common import FRAME_H
from common import FRAME_W
from common import ROOT
from common import WINDOW_START
from common import list_segments
from common import load_geometry
from common import segment_time

MARGIN = 150.0
CLIP_HALF = 8.0
N_NEG = 20

geo = load_geometry()
zone = geo["stop_zone"].reshape(-1, 1, 2)
con = sqlite3.connect(ROOT / "frigate-copy.db")
rows = con.execute(
    "select start_time, end_time, data from event where camera='tapo_c120' and label='car' and start_time >= ?",
    (WINDOW_START.timestamp(),),
).fetchall()

seg_starts = np.array(sorted(segment_time(s).timestamp() for s in list_segments()))


def covered(t0, t1):
    """True when recorded segments cover [t0, t1] without gaps."""
    i = np.searchsorted(seg_starts, t0, side="right") - 1
    if i < 0 or seg_starts[i] + 10.5 < t0:
        return False
    while seg_starts[i] + 10.0 < t1:
        if i + 1 >= len(seg_starts) or seg_starts[i + 1] - (seg_starts[i] + 10.0) > 1.0:
            return False  # a gap of more than 1 s between recorded segments
        i += 1
    return True


pos = []
for start, end, data in rows:
    path = json.loads(data).get("path_data") or []
    best, t_best = -1e9, None
    for (x, y), t in path:
        d = cv2.pointPolygonTest(zone, (float(x * FRAME_W), float(y * FRAME_H)), True)
        if d > best:
            best, t_best = d, t
    if best >= -MARGIN and t_best is not None:
        pos.append([t_best - CLIP_HALF, t_best + CLIP_HALF])

# merge overlapping positive windows
pos.sort()
merged = []
for t0, t1 in pos:
    if merged and t0 <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], t1)
    else:
        merged.append([t0, t1])
merged = [m for m in merged if covered(*m)]

busy = [(s - 5, (e or s) + 5) for s, e, _ in rows]
rng = random.Random(7)
neg = []
tries = 0
while len(neg) < N_NEG and tries < 20000:
    tries += 1
    t0 = float(rng.choice(seg_starts)) + rng.uniform(0, 5)
    t1 = t0 + 20
    if any(not (t1 < a or t0 > b) for a, b in busy) or not covered(t0, t1):
        continue
    neg.append([t0, t1])

clips = pd.DataFrame(
    [{"t0": a, "t1": b, "kind": "pos"} for a, b in merged] + [{"t0": a, "t1": b, "kind": "neg"} for a, b in neg]
)
clips["clip_id"] = [f"c{i:03d}" for i in range(len(clips))]
clips["night"] = (pd.to_datetime(clips.t0, unit="s") - pd.Timedelta(hours=6)).dt.hour.pipe(
    lambda h: (h >= 17) | (h < 7)
)
clips.to_parquet(ROOT / "clips.parquet")
print(
    json.dumps(
        {
            "car_events": len(rows),
            "near_zone_events": len(pos),
            "pos_clips": len(merged),
            "neg_clips": len(neg),
            "pos_seconds": round(sum(b - a for a, b in merged)),
            "pos_night": int(clips[clips.kind == "pos"].night.sum()),
        }
    )
)
