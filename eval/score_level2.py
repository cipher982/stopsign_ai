"""Compare each candidate's recorded passes with the gold model's passes on the same clips."""

import json
import os

import pandas as pd
from common import ROOT

GOLD = "yolo26x__roi@640x1280"
MATCH_S = 1.5  # passes match when exit times are within this many seconds


def match(g, c):
    pairs, used = [], set()
    for gi, gr in g.iterrows():
        best, bd = None, MATCH_S
        for ci, cr in c.iterrows():
            if ci in used:
                continue
            d = abs(cr.exit_ts - gr.exit_ts)
            if d <= bd:
                best, bd = ci, d
        if best is not None:
            used.add(best)
            pairs.append((gi, best))
    return pairs, used


if __name__ == "__main__":
    passes = pd.read_parquet(ROOT / os.getenv("PASSES", "level2_passes.parquet"))
    clips = pd.read_parquet(ROOT / "clips.parquet").set_index("clip_id")
    gold = passes[passes.candidate == GOLD]
    rows, confusion = [], {}
    for cand, cp in passes.groupby("candidate"):
        tp = miss = extra = extra_neg = agree = 0
        err_tiz, err_spd = [], []
        conf = {}
        for clip_id in clips.index:
            g = gold[gold.clip_id == clip_id]
            c = cp[cp.clip_id == clip_id]
            if clips.loc[clip_id, "kind"] == "neg":
                extra_neg += len(c)
                continue
            pairs, used = match(g, c)
            tp += len(pairs)
            miss += len(g) - len(pairs)
            extra += len(c) - len(used)
            for gi, ci in pairs:
                gv, cv = g.loc[gi, "verdict"], c.loc[ci, "verdict"]
                agree += gv == cv
                conf[(gv, cv)] = conf.get((gv, cv), 0) + 1
                err_tiz.append(abs(g.loc[gi, "time_in_zone"] - c.loc[ci, "time_in_zone"]))
                err_spd.append(abs(g.loc[gi, "min_speed"] - c.loc[ci, "min_speed"]))
        n_gold = tp + miss
        rows.append(
            {
                "candidate": cand,
                "gold_passes": n_gold,
                "matched": tp,
                "pass_recall": round(tp / n_gold, 3) if n_gold else None,
                "missed": miss,
                "extra": extra,
                "extra_on_empty_clips": extra_neg,
                "verdict_agree": round(agree / tp, 3) if tp else None,
                "tiz_mae_s": round(float(pd.Series(err_tiz).mean()), 2) if err_tiz else None,
                "min_speed_mae_px_s": round(float(pd.Series(err_spd).mean()), 1) if err_spd else None,
            }
        )
        confusion[cand] = {f"{a} -> {b}": n for (a, b), n in sorted(conf.items())}
    res = pd.DataFrame(rows).sort_values("pass_recall", ascending=False)
    res.to_csv(ROOT / os.getenv("OUT_CSV", "level2.csv"), index=False)
    (ROOT / os.getenv("OUT_CONF", "level2_confusion.json")).write_text(json.dumps(confusion, indent=2))
    print(res.to_string(index=False))
    print(json.dumps({"gold_verdicts": gold.verdict.value_counts().to_dict()}))
