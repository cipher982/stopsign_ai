"""Score every cached candidate against the gold detections (Level 1).

Gold      = YOLO26x on the ROI crop at 640x1280, conf >= GOLD_CONF.
Consensus = gold boxes that RF-DETR-L (ROI, 640x1344) also finds at conf >= GOLD_CONF, IoU >= 0.5.
Parked    = a gold box with a gold box at IoU >= 0.5 in the same segment 5 s later/earlier.
Near      = gold box at least NEAR_H px tall in the 2560x1440 frame: a vehicle at the intersection,
            not a distant parked car up the cross street (those jitter and do not matter here).
False positive = a candidate box at least NEAR_H tall that overlaps (IoU >= 0.3) nothing either
            reference model saw, even at conf >= 0.10.
"""

import json

import numpy as np
import pandas as pd
from common import ROOT
from common import center_in_aoi
from common import load_geometry

GOLD = "yolo26x__roi@640x1280"
CHECK = "rfdetr-large__roi@640x1344"
GOLD_CONF = 0.25
THRESHOLDS = (0.10, 0.25, 0.50)
IOU_MATCH = 0.5
NEAR_H = 80
LENIENT_CONF = 0.10


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(gold_xy, det_xy, det_conf, thr):
    """Return (matched gold mask, matched det mask, ious of matches)."""
    order = np.argsort(-det_conf)
    m = iou_matrix(gold_xy, det_xy[order]) if len(det_xy) else np.zeros((len(gold_xy), 0))
    g_used = np.zeros(len(gold_xy), bool)
    d_used = np.zeros(len(det_xy), bool)
    ious = []
    for j in range(m.shape[1]):
        if len(gold_xy) == 0:
            break
        col = np.where(g_used, -1, m[:, j])
        i = int(np.argmax(col))
        if col[i] >= thr:
            g_used[i] = True
            d_used[order[j]] = True
            ious.append(col[i])
    return g_used, d_used, ious


def by_frame(df):
    return {k: v for k, v in df.groupby("frame_id")}


def load(name):
    return pd.read_parquet(ROOT / "dets" / f"{name}.parquet")


def build_gold(frames, aoi):
    g = load(GOLD)
    g = g[(g.conf >= GOLD_CONF)].copy()
    g = g[center_in_aoi(g[["x1", "y1", "x2", "y2"]].to_numpy(), aoi)].reset_index(drop=True)
    g["h"] = g.y2 - g.y1
    # consensus with RF-DETR-L
    c = load(CHECK)
    c = c[c.conf >= GOLD_CONF]
    cf = by_frame(c)
    g["consensus"] = False
    g["parked"] = False
    gf = by_frame(g)
    for fid, rows in gf.items():
        xy = rows[["x1", "y1", "x2", "y2"]].to_numpy()
        if fid in cf:
            m, _, _ = greedy_match(xy, cf[fid][["x1", "y1", "x2", "y2"]].to_numpy(), cf[fid].conf.to_numpy(), 0.5)
            g.loc[rows.index[m], "consensus"] = True
        seg, off = fid.rsplit("_", 1)
        other = f"{seg}_{'5' if off == '0' else '0'}"
        if other in gf:
            m = iou_matrix(xy, gf[other][["x1", "y1", "x2", "y2"]].to_numpy())
            g.loc[rows.index[(m >= 0.5).any(1)], "parked"] = True
    g["near"] = g.h >= NEAR_H
    return g


def build_lenient(aoi):
    """Everything either reference model saw at conf >= LENIENT_CONF; used to call a box a false positive."""
    parts = []
    for name in (GOLD, CHECK):
        d = load(name)
        parts.append(d[d.conf >= LENIENT_CONF])
    return by_frame(pd.concat(parts))


def score(name, gold, frames, aoi, lenient):
    d = load(name)
    d = d[center_in_aoi(d[["x1", "y1", "x2", "y2"]].to_numpy(), aoi)]
    gold = gold[gold.near].reset_index(drop=True)
    gf = by_frame(gold)
    out = []
    for thr in THRESHOLDS:
        dt = d[d.conf >= thr]
        df_ = by_frame(dt)
        hit = np.zeros(len(gold), bool)
        hit30 = np.zeros(len(gold), bool)
        fp = fp_empty = 0
        ious = []
        for fid in frames.frame_id:
            g = gf.get(fid)
            dd = df_.get(fid)
            gxy = g[["x1", "y1", "x2", "y2"]].to_numpy() if g is not None else np.zeros((0, 4))
            if dd is None:
                continue
            dxy = dd[["x1", "y1", "x2", "y2"]].to_numpy()
            gm, dm, iu = greedy_match(gxy, dxy, dd.conf.to_numpy(), IOU_MATCH)
            gm30, _, _ = greedy_match(gxy, dxy, dd.conf.to_numpy(), 0.3)
            if g is not None:
                hit[g.index] = gm
                hit30[g.index] = gm30
            ious += iu
            cand = (~dm) & ((dxy[:, 3] - dxy[:, 1]) >= NEAR_H)
            if cand.any():
                ref = lenient.get(fid)
                if ref is not None:
                    seen = (iou_matrix(dxy[cand], ref[["x1", "y1", "x2", "y2"]].to_numpy()) >= 0.3).any(1)
                    nfp = int((~seen).sum())
                else:
                    nfp = int(cand.sum())
            else:
                nfp = 0
            fp += nfp
            if g is None:
                fp_empty += nfp
        night = gold.frame_id.map(frames.set_index("frame_id").night).to_numpy()
        moving = ~gold.parked.to_numpy()
        cons = gold.consensus.to_numpy()
        small = gold.h.to_numpy() < 150

        def r(mask):
            return round(float(hit[mask].mean()), 4) if mask.any() else None

        n_frames = len(frames)
        empty_frames = n_frames - gold.frame_id.nunique()
        out.append(
            {
                "candidate": name,
                "conf": thr,
                "recall": r(np.ones(len(gold), bool)),
                "recall_consensus": r(cons),
                "recall_moving": r(moving),
                "recall_moving_consensus": r(moving & cons),
                "recall_moving_day": r(moving & ~night),
                "recall_moving_night": r(moving & night),
                "recall_h80_150": r(small),
                "recall_iou30": round(float(hit30.mean()), 4),
                "fp_per_100f": round(100 * fp / n_frames, 2),
                "fp_per_100_empty_f": round(100 * fp_empty / max(1, empty_frames), 2),
                "mean_iou": round(float(np.mean(ious)), 3) if ious else None,
            }
        )
    return out


if __name__ == "__main__":
    geo = load_geometry()
    frames = pd.read_parquet(ROOT / "frames.parquet")
    gold = build_gold(frames, geo["aoi"])
    lenient = build_lenient(geo["aoi"])
    near = gold[gold.near]
    summary = {
        "near_boxes": len(near),
        "near_frames": int(near.frame_id.nunique()),
        "near_consensus_rate": round(float(near.consensus.mean()), 3),
        "near_moving": int((~near.parked).sum()),
        "near_moving_consensus": int((~near.parked & near.consensus).sum()),
        "near_moving_night": int((~near.parked & near.frame_id.map(frames.set_index("frame_id").night)).sum()),
        "gold_boxes": len(gold),
        "frames": len(frames),
        "frames_with_gold": int(gold.frame_id.nunique()),
        "consensus_rate": round(float(gold.consensus.mean()), 3),
        "parked_rate": round(float(gold.parked.mean()), 3),
        "moving_boxes": int((~gold.parked).sum()),
        "moving_consensus": int((~gold.parked & gold.consensus).sum()),
        "night_frames": int(frames.night.sum()),
    }
    rows = []
    for p in sorted((ROOT / "dets").glob("*.parquet")):
        if p.stem == GOLD:
            continue
        rows += score(p.stem, gold, frames, geo["aoi"], lenient)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "level1.csv", index=False)
    (ROOT / "level1_gold.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(res[res.conf == 0.25].sort_values("recall_moving", ascending=False).to_string(index=False))
