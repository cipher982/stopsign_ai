"""Level 2 at reduced detector rates: passes, verdicts and full stops vs gold at 15 fps, old vs new tracker code.

Expects rate/{old,new}-{15,10,5}.parquet from level2_replay.py runs with REPLAY_HZ / REPLAY_OUT and
PYTHONPATH pointing at each code version. Usage: rate_score.py [candidate ...]
"""

import sys

import pandas as pd
from common import ROOT
from score_level2 import match

clips = pd.read_parquet(ROOT / "clips.parquet").set_index("clip_id")
pos = clips.index[clips.kind != "neg"]
G = "yolo26x__roi@640x1280"
CANDS = sys.argv[1:] or ["prod-yolo26s-320x640-pad300"]


def load(code):
    return pd.concat([pd.read_parquet(ROOT / "rate" / f"{code}-{hz}.parquet") for hz in (15, 10, 5)])


for code in ("old", "new"):
    df = load(code)
    gold = df[(df.candidate == G) & df.clip_id.isin(pos)]
    gfs = int((gold.verdict == "Full Stop").sum())
    print("==", code, "gold@15 verdicts", gold.verdict.value_counts().to_dict())
    for cand in [G + "@10hz", G + "@5hz"] + [c + s for c in CANDS for s in ("", "@10hz", "@5hz")]:
        cp = df[df.candidate == cand]
        tp = agree = fs_ok = fs_cand = 0
        for cid in pos:
            g = gold[gold.clip_id == cid]
            c = cp[cp.clip_id == cid]
            fs_cand += int((c.verdict == "Full Stop").sum())
            pairs, _ = match(g, c)
            tp += len(pairs)
            for gi, ci in pairs:
                a, b = g.loc[gi].verdict, c.loc[ci].verdict
                agree += a == b
                fs_ok += a == "Full Stop" and b == "Full Stop"
        print(
            f"  {cand:42s} passes {tp}/{len(gold)}  verdicts agree {agree}/{tp}"
            f"  full stops {fs_ok}/{gfs} (cand calls {fs_cand})"
        )

o, n = load("old"), load("new")
og = o[(o.candidate == G) & o.clip_id.isin(pos)]
ng = n[(n.candidate == G) & n.clip_id.isin(pos)]
ch = {}
for cid in pos:
    pairs, _ = match(og[og.clip_id == cid], ng[ng.clip_id == cid])
    for a, b in pairs:
        k = f"{og.loc[a].verdict} -> {ng.loc[b].verdict}"
        ch[k] = ch.get(k, 0) + 1
print("gold@15, old code -> new code:", ch)
