"""Piiholo's overnight dew point: moist trade air arriving before the day starts.

Sam, 2026-12-27: "RRFS is showing wet air. Why is base predicted so high?" The
morning number (build.base_blend) compared Kula Ag's 06:00 dew point only with
its month's mean, so air that had moistened overnight from a very dry start
still counted as dry. Over 1,034 days (2024-01..2026-11, a year held out at a
time), when Piiholo's 03:00-06:59 dew point was 5 F or more above the night
before's (69 days, about 1 in 15), the number ran 330 ft high; lowering it by
the typical miss on those days cut the average miss from 545 to 458 ft and
took it within 500 ft on 64% of them against 52%. Park HQ's humidity and falls
at Piiholo didn't help. Test: KulaModel/review/overnight.

history/piiholo.csv holds one value a night; monthly.py adds each month.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path(__file__).parent / "history" / "piiholo.csv"
STATION, HOURS = "0115", (3, 4, 5, 6)
JUMP_F = 5.0            # this much moister than the night before
MIN_DAYS = 20           # fewer jump days than this in the history: no lowering


def nights(first, last) -> dict:
    """{date: mean 03:00-06:59 dew point, F} from the Mesonet, the mean of the
    four hourly means; a night missing any hour (under 3 readings) is left out."""
    import mesonet
    rows = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids=STATION,
                       var_ids="Tair_1_Avg,RH_1_Avg", start_date=f"{first}T00:00:00-10:00",
                       end_date=f"{last}T23:59:59-10:00", row_mode="json", limit=1000000)
    if not rows:
        return {}
    d = pd.DataFrame(rows).dropna(subset=["value"])
    d["t"] = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert("Pacific/Honolulu")
    d["value"] = d.value.astype(float)
    p = d[d.t.dt.hour.isin(HOURS)].pivot_table(index="t", columns="variable", values="value")
    if p.empty or not {"Tair_1_Avg", "RH_1_Avg"} <= set(p):
        return {}
    p = p.dropna()
    p = p[p.RH_1_Avg.between(1, 103)]
    g = np.log(p.RH_1_Avg.clip(upper=100) / 100) + 17.625 * p.Tair_1_Avg / (243.04 + p.Tair_1_Avg)
    return _nights(243.04 * g / (17.625 - g) * 1.8 + 32)


def _nights(dew: pd.Series) -> dict:
    """nights() from dew point readings (F) indexed by Hawaii time."""
    dew = dew[dew.index.hour.isin(HOURS)]
    if dew.empty:
        return {}
    p = dew.to_frame()
    h = dew.groupby([p.index.date, p.index.hour]).agg(["mean", "size"])
    h = h[h["size"] >= 3]["mean"].unstack().reindex(columns=HOURS).dropna()
    return {f"{k}": round(float(v), 2) for k, v in h.mean(axis=1).items()}


def nights_nws(day) -> dict:
    """nights() for `day` and the night before from api.weather.gov, the same
    5-minute readings about 50 minutes behind: the Mesonet has failed on most
    GitHub builds since late November 2026."""
    import sampler
    st = next(s for s in sampler.STATIONS if s.hcdp == STATION)
    # 03:00 the day before to 07:00: one answer holds 500 readings, ~41 hours
    mid = pd.Timestamp(f"{day}").tz_localize("Pacific/Honolulu").tz_convert("UTC")
    got, _ = sampler.read_nws(st, (mid - pd.Timedelta(hours=21)).to_pydatetime(),
                              (mid + pd.Timedelta(hours=7)).to_pydatetime())
    return _nights(pd.Series([float(r.dew_f) for r in got], index=pd.DatetimeIndex([r.observed for r in got])))


def update(month: str) -> None:
    """Add one month to the history (the monthly job)."""
    m = pd.Period(month, freq="M")
    got = nights(m.start_time.date(), m.end_time.date())
    new = pd.DataFrame({"date": list(got), "dew_f": list(got.values())})
    old = pd.read_csv(FILE, dtype={"date": str})
    (pd.concat([old[~old.date.isin(new.date)], new]).sort_values("date").to_csv(FILE, index=False))


def lowering(dates: pd.Series, miss: pd.Series) -> float:
    """Feet to add (zero or negative) on a jump morning: the median of base
    minus number over the history's jump days."""
    try:
        s = pd.read_csv(FILE, parse_dates=["date"]).set_index("date").dew_f.asfreq("D")
    except Exception:
        return 0.0
    m = miss[(dates.map(s - s.shift(1)) >= JUMP_F).values]
    return min(0.0, float(m.median())) if len(m) >= MIN_DAYS else 0.0
