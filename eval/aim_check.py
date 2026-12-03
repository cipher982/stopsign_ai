"""Render first/middle/last frames of the window with the live geometry drawn, to confirm the aim held."""

import cv2
import numpy as np
from common import ROOT
from common import list_segments
from common import load_geometry

geo = load_geometry()
segs = list_segments()
out = ROOT / "aim"
out.mkdir(exist_ok=True)
for name, seg in (("first", segs[0]), ("middle", segs[len(segs) // 2]), ("last", segs[-1])):
    cap = cv2.VideoCapture(str(seg))
    ok, frame = cap.read()
    cap.release()
    assert ok, seg
    cv2.polylines(frame, [geo["stop_zone"].astype(np.int32)], True, (0, 0, 255), 3)
    cv2.line(frame, *[tuple(map(int, p)) for p in geo["pre_stop_line"]], (0, 255, 255), 3)
    cv2.line(frame, *[tuple(map(int, p)) for p in geo["capture_line"]], (255, 0, 255), 3)
    x0, y0, x1, y1 = geo["aoi"]
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 3)
    cv2.putText(frame, str(seg), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.imwrite(str(out / f"{name}.jpg"), cv2.resize(frame, (1280, 720)))
print(len(segs), "segments; aoi", geo["aoi"])
