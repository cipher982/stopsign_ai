"""Merge Level 1, CPU and Level 2 results into the CSV files the report page reads."""

import json

import pandas as pd
from common import ROOT

OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)


def family(name):
    m = name.split("__")[0]
    if m.startswith("rfdetr"):
        return "RF-DETR"
    for p, f in (
        ("yolo26", "YOLO26"),
        ("yolo11", "YOLO11"),
        ("yolov10", "YOLOv10"),
        ("yolov9", "YOLOv9"),
        ("yolov8", "YOLOv8"),
    ):
        if m.startswith(p):
            return f
    return m


l1 = pd.read_csv(ROOT / "level1.csv")
l1 = l1[l1.conf == 0.25].drop(columns=["conf"])
bench = pd.DataFrame([json.loads(x) for x in (ROOT / "bench.jsonl").read_text().splitlines()])
b4 = bench[bench.arm == "4t@0-3"].drop_duplicates("candidate", keep="last")[["candidate", "ms_p50", "ms_p95"]]
df = l1.merge(b4, on="candidate", how="left")
df["family"] = df.candidate.map(family)
df["model"] = df.candidate.str.split("__").str[0]
df["input"] = (
    df.candidate.str.split("__")
    .str[1]
    .str.replace("roi@native", "crop, native size")
    .str.replace("full@native", "full frame, native size")
    .str.replace("roi@", "crop ")
    .str.replace("full@", "full frame ")
)
df["realtime_15fps"] = df.ms_p50 <= 66.7
cols = [
    "candidate",
    "model",
    "family",
    "input",
    "recall_consensus",
    "recall_moving_consensus",
    "recall_moving_day",
    "recall_moving_night",
    "fp_per_100f",
    "mean_iou",
    "ms_p50",
    "ms_p95",
    "realtime_15fps",
]
df[cols].sort_values("recall_moving_consensus", ascending=False).to_csv(OUT / "level1_candidates.csv", index=False)

prod = bench[bench.candidate == "yolo11l__full@640"][["arm", "ms_p50", "ms_p95"]].drop_duplicates("arm", keep="last")
prod["arm"] = prod.arm.map(
    {"prod-default-ort": "Today: no thread limit", "8t@0-7": "8 threads, pinned", "4t@0-3": "4 threads, pinned"}
)
prod.to_csv(OUT / "prod_cpu.csv", index=False)

if (ROOT / "level2.csv").exists():
    l2 = pd.read_csv(ROOT / "level2.csv")
    l2 = l2.merge(b4, on="candidate", how="left")
    l2["input"] = l2.candidate.str.split("__").str[1]
    l2.to_csv(OUT / "level2.csv", index=False)
print("ok", len(df))
