#!/usr/bin/env python3
"""Which lid saw an animal when: hourly tracked fraction and distance per lid, from daily tracklet exports.

Days with no export ("no files" in the pull log) mean the lid was not recording in a study. Within recorded days,
an hour with an animal shows tracked frames and some movement; an empty cage shows little of either.

    PYTHONPATH=src python scripts/lid_occupancy.py <tracklets_daily dir> <out dir>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neu_oldenlabs.tracklets import mice, read_coordinates


def hourly(path: Path) -> pd.DataFrame:
    df = read_coordinates(path)
    slots = mice(df)
    h = df.t.dt.floor("h")
    out = pd.DataFrame({"frames": df.groupby(h).size()})
    out["n_slots"] = len(slots)
    out["tracked_pct"] = pd.concat([df[f"centroid_mouse{m}_x"].notna() for m in slots], axis=1).any(axis=1).groupby(h).mean() * 100
    out["distance_cm"] = sum(df[f"dist_mouse{m}"].fillna(0) for m in slots).groupby(h).sum()
    return out.rename_axis("hour").reset_index().assign(device_uid=path.name[:8])


def main(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    hrs = pd.concat([hourly(p) for p in sorted(src.glob("*.zip"))], ignore_index=True)
    hrs.to_csv(out / "hourly_by_lid.csv", index=False)
    log = (src / "pull.log").read_text() if (src / "pull.log").exists() else ""
    nofiles = sorted(set(re.findall(r"([0-9a-f]{8})_(\d{8})T\d{6}: no files", log)))
    pd.DataFrame(nofiles, columns=["device_uid", "date"]).to_csv(out / "no_files_days.csv", index=False)

    hrs["date"] = hrs.hour.dt.date
    day = hrs.groupby(["device_uid", "date"]).agg(hours=("hour", "size"), tracked_pct=("tracked_pct", "mean"),
                                                  distance_m=("distance_cm", lambda s: s.sum() / 100),
                                                  slots=("n_slots", "max")).reset_index()
    day.to_csv(out / "daily_by_lid.csv", index=False)

    lids = sorted(hrs.device_uid.unique())
    fig, axes = plt.subplots(len(lids), 1, figsize=(16, 1.6 * len(lids)), sharex=True)
    for ax, uid in zip(np.atleast_1d(axes), lids):
        d = hrs[hrs.device_uid == uid].sort_values("hour")
        ax.fill_between(d.hour, 0, d.tracked_pct, color="#C9D3DE", step="post", label="tracked %")
        ax2 = ax.twinx(); ax2.plot(d.hour, d.distance_cm / 100, color="#0072B2", lw=0.8)
        ax.set_ylim(0, 105); ax.set_ylabel(uid, rotation=0, ha="right", va="center"); ax2.set_ylabel("m/h", fontsize=8)
    fig.suptitle("Per lid: grey = % of each hour with a tracked animal; blue = distance (m/h)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "lid_occupancy.png", dpi=150)
    print(day.pivot(index="date", columns="device_uid", values="distance_m").round(0).to_string())
    print("\nno-files days:", len(nofiles))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
