"""Tag frames as night by local clock (CST, UTC-6; December dark ~17:00-07:00).

The camera uses colour night vision, so luminance and saturation do not separate night from day.
"""

from concurrent.futures import ProcessPoolExecutor

import cv2
import pandas as pd
from common import ROOT


def sat(fid):
    img = cv2.imread(str(ROOT / "frames" / f"{fid}.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean())


if __name__ == "__main__":
    df = pd.read_parquet(ROOT / "frames.parquet")
    with ProcessPoolExecutor(16) as ex:
        df["sat"] = list(ex.map(sat, df.frame_id, chunksize=32))
    local_hour = (pd.to_datetime(df.ts, unit="s") - pd.Timedelta(hours=6)).dt.hour
    df["night"] = (local_hour >= 17) | (local_hour < 7)
    df.to_parquet(ROOT / "frames.parquet")
    df["hour_utc"] = pd.to_datetime(df.ts, unit="s").dt.hour
    print(df.groupby("hour_utc").agg(sat=("sat", "median"), night=("night", "mean")).round(2).to_string())
    print("night frames:", int(df.night.sum()), "of", len(df))
