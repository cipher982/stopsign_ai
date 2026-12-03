"""Draw a sample of gold 'moving' boxes (consensus and not) for a visual sanity check."""

import cv2
import pandas as pd
from common import ROOT
from common import load_geometry
from score_level1 import build_gold

geo = load_geometry()
frames = pd.read_parquet(ROOT / "frames.parquet")
gold = build_gold(frames, geo["aoi"])
gold.to_parquet(ROOT / "gold_tagged.parquet")
out = ROOT / "inspect"
out.mkdir(exist_ok=True)
x0, y0, x1, y1 = geo["aoi"]
for tag, sub in (
    ("moving_cons", gold[~gold.parked & gold.consensus]),
    ("moving_nocons", gold[~gold.parked & ~gold.consensus]),
):
    fids = sub.frame_id.drop_duplicates().sample(6, random_state=1)
    tiles = []
    for fid in fids:
        im = cv2.imread(str(ROOT / "frames" / f"{fid}.jpg"))
        for r in gold[gold.frame_id == fid].itertuples():
            color = (0, 255, 0) if r.parked else ((0, 255, 255) if r.consensus else (0, 0, 255))
            cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 3)
            cv2.putText(im, f"{r.conf:.2f}", (int(r.x1), int(r.y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        tiles.append(cv2.resize(im[y0:y1, x0:x1], (850, 403)))
    grid = cv2.vconcat([cv2.hconcat(tiles[i : i + 2]) for i in range(0, 6, 2)])
    cv2.imwrite(str(out / f"{tag}.jpg"), grid)
print(gold.groupby(["parked", "consensus"]).size())
print(gold[~gold.parked].conf.describe())
