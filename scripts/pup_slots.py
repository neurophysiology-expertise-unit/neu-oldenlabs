#!/usr/bin/env python3
"""Basic KI vs CTR look at the Janssens pup cages (Ppp2r1a R182W), per tracker slot = ear-tag number.

Per lid, slot and hour: distance (vendor per-frame dist), sleep, rearing and eating fractions, tracked fraction.
Identity check: if the tracker still follows individuals, slots differ from each other hour by hour; if it swaps
freely between untagged animals, all slots converge. The between-slot spread of hourly distance (coefficient of
variation across the 5 slots) measures that, per day.

    PYTHONPATH=src python scripts/pup_slots.py <260619_pups dir> <animals csv> <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neu_oldenlabs.tracklets import mice, read_coordinates

KI, CTR = "#D55E00", "#0072B2"          # Okabe-Ito vermillion / blue
COLS = {"sleep": "binary_time_sleep", "rearing": "binary_rearing_activity", "eating": "binary_food_activity"}


def hourly(path: Path) -> pd.DataFrame:
    df = read_coordinates(path)
    h = df.t.dt.floor("h")
    out = []
    for m in mice(df):
        g = pd.DataFrame({"tracked": df[f"centroid_mouse{m}_x"].notna(), "dist": df[f"dist_mouse{m}"],
                          **{k: df[f"{c}_mouse{m}"] for k, c in COLS.items()}}).groupby(h)
        o = pd.DataFrame({"frames": g.size(), "tracked_pct": g.tracked.mean() * 100, "distance_m": g.dist.sum() / 100,
                          **{f"{k}_pct": g[k].mean() * 100 for k in COLS}})
        out.append(o.rename_axis("hour").reset_index().assign(slot=m))
    return pd.concat(out).assign(lid=path.name[:8])


def main(src: Path, animals: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    import zipfile
    zips = sorted(src.glob("video_*_raw/*.zip"))
    has = [z for z in zips if any("_coordinates_" in n for n in zipfile.ZipFile(z).namelist())]
    print("no tracking file (video only):", [z.name for z in zips if z not in has])
    hrs = pd.concat([hourly(p) for p in has], ignore_index=True)
    hrs = hrs[hrs.frames >= 0.9 * 36000].drop_duplicates(["lid", "slot", "hour"])
    an = pd.read_csv(animals, dtype={"cage": str})
    tagged = an.dropna(subset=["tag"]).assign(slot=lambda d: d.tag.astype(int))[["device_uid", "cage", "slot", "ppp2r1a", "animal_id"]]
    hrs = hrs.merge(tagged.rename(columns={"device_uid": "lid"}), on=["lid", "slot"], how="left")
    hrs.to_csv(out / "hourly_by_slot.csv", index=False)

    # identity check: between-slot spread of hourly distance, per lid and day
    hrs["date"] = hrs.hour.dt.date
    cv = (hrs.groupby(["lid", "hour"]).distance_m.agg(lambda s: s.std() / s.mean() if s.mean() > 0 else np.nan)
          .rename("cv").reset_index())
    cv["date"] = cv.hour.dt.date
    cvd = cv.groupby(["lid", "date"]).cv.median().reset_index()
    cvd.to_csv(out / "identity_check_by_day.csv", index=False)

    day = hrs.groupby(["lid", "cage", "slot", "ppp2r1a", "date"]).agg(
        distance_m=("distance_m", "sum"), sleep_pct=("sleep_pct", "mean"), rearing_pct=("rearing_pct", "mean"),
        eating_pct=("eating_pct", "mean"), hours=("hour", "size")).reset_index()
    day.to_csv(out / "daily_by_slot.csv", index=False)
    day = day[day.hours >= 20]                                  # partial first/last days distort daily sums

    events = {"d801299e": [("2026-06-11", "tag 1 lost"), ("2026-06-12", "tag 4 (KI) died"), ("2026-06-17", "tag 3 (KI) died")],
              "e5e38a45": [("2026-06-11", "tags 1, 2 lost"), ("2026-06-17", "tag 3 (KI) died"), ("2026-06-18", "tag 5 (KI) died")]}
    names = {"d801299e": "cage 048512 (lid d801299e)", "e5e38a45": "cage 053059 (lid e5e38a45)"}
    meas = [("distance_m", "distance (m/day)"), ("sleep_pct", "sleep (% of time)"), ("rearing_pct", "rearing (% of time)")]
    fig, axes = plt.subplots(len(meas) + 1, 2, figsize=(14, 12), sharex=True)
    for j, lid in enumerate(["d801299e", "e5e38a45"]):
        d = day[day.lid == lid]
        for i, (m, lab) in enumerate(meas):
            ax = axes[i, j]
            for (slot, g), dd in d.groupby(["slot", "ppp2r1a"]):
                dd = dd.sort_values("date")
                ax.plot(pd.to_datetime(dd.date), dd[m], marker="o", ms=4, lw=1.6, color=KI if g == "KI" else CTR)
                ax.annotate(f"tag {slot}", (pd.to_datetime(dd.date.iloc[-1]), dd[m].iloc[-1]), fontsize=8,
                            xytext=(4, 0), textcoords="offset points", color=KI if g == "KI" else CTR)
            for dt, txt in events[lid]:
                ax.axvline(pd.Timestamp(dt), color="0.6", lw=0.8, ls="--")
            ax.set_ylabel(lab); ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(names[lid])
        ax = axes[-1, j]
        c = cvd[cvd.lid == lid]
        ax.bar(pd.to_datetime(c.date), c.cv, color="0.4", width=0.7)
        ax.set_ylabel("between-slot difference\n(CV of hourly distance)")
        for dt, txt in events[lid]:
            ax.axvline(pd.Timestamp(dt), color="0.6", lw=0.8, ls="--")
            ax.text(pd.Timestamp(dt), ax.get_ylim()[1] * 0.95, txt, rotation=90, fontsize=8, va="top", ha="right", color="0.3")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].plot([], [], color=KI, marker="o", label="KI (Mut/W)"); axes[0, 0].plot([], [], color=CTR, marker="o", label="CTR (W/W)")
    axes[0, 0].legend(frameon=False)
    fig.autofmt_xdate()
    fig.suptitle("Ppp2r1a R182W pups: tracker slot = ear-tag number. Bottom: if slots stop differing, they no longer follow individuals", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "pups_ki_vs_ctr_by_tag.png", dpi=150)
    print(cvd.pivot(index="date", columns="lid", values="cv").round(2).to_string())
    print(day.groupby(["lid", "ppp2r1a", "slot"]).distance_m.mean().round(0).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
