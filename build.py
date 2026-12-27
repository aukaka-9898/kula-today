"""Build the Kula Today page: measured conditions now, and the outlook.

Runs on GitHub Actions every 15 minutes in daylight, hourly overnight, and writes
docs/index.html, which GitHub Pages serves. All the meteorology comes from
the KulaModel repository (checked out beside this one, or wherever
$KULAMODEL points), so there is one copy of the forecast code, not two.

Every section is built on its own: a source that fails shows as
"unavailable" and the rest of the page still publishes.
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from string import Template
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("KULAMODEL", str(HERE / "KulaModel")))

import functools                        # noqa: E402

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import requests                         # noqa: E402

import convergence as cv                # noqa: E402
import mesonet                          # noqa: E402
import piiholo  # noqa: E402
import sampler                          # noqa: E402
import sounding as sd                   # noqa: E402
import thermal as th                    # noqa: E402
import patterns                         # noqa: E402
import rules                            # noqa: E402
from kula import OFF_SLOPE_STATIONS     # noqa: E402

def _retrying(fn, tries: int = 3):
    """Retry a forecast fetch that times out; Open-Meteo sometimes hangs a request."""
    @functools.wraps(fn)
    def run(*a, **k):
        for i in range(tries):
            try:
                return fn(*a, **k)
            except requests.RequestException:
                if i == tries - 1:
                    raise
                time.sleep(5 * (i + 1))
    return run


# One fetch of the surface forecast per build, shared by soaring() and
# base_by_hour(). Two fetches doubled the chance of a timeout, and on
# 2026-10-12 13:31 the second one hung and blanked every forecast cloudbase.
cv.slope_parcel = functools.lru_cache(maxsize=4)(_retrying(cv.slope_parcel))
cv.sun_forecast = _retrying(cv.sun_forecast)
cv.trade_direction = _retrying(cv.trade_direction)


# A slow Mesonet once per build, not once per request (Sam, 2026-10-31: "since
# retries seem to delay updates significantly" -- one build ran 10 min). Each
# request gets a 45 s answer limit and one retry; when that fails the Mesonet
# is out for the rest of the build and every later request fails at once,
# into the fallbacks the page already has (the last good fetch, the Limited
# data line). MesonetDown is not a RequestException, so _retrying does not
# retry it. Makapuu builds in this process and shares it.
class MesonetDown(Exception):
    pass


MESONET_TIMEOUT = (10, 45)
MESONET_TRIES = 2
_MESONET_OUT = []


def _mesonet_get(path: str, **params):
    if _MESONET_OUT:
        raise MesonetDown(f"Mesonet out this build ({_MESONET_OUT[0]})")
    token = os.environ.get("HCDP_API_TOKEN")
    if not token:
        raise RuntimeError("HCDP_API_TOKEN is not set")
    for i in range(MESONET_TRIES):
        try:
            r = requests.get(mesonet.BASE + path, params=params, timeout=MESONET_TIMEOUT,
                             headers={"Authorization": f"Bearer {token}"})
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if i == MESONET_TRIES - 1:
                _MESONET_OUT.append(f"{type(e).__name__} on {path}")
                OUTAGES.add("hcdp")
                raise MesonetDown(f"Mesonet out this build: {type(e).__name__}: {e}") from e
            time.sleep(3)


mesonet.get = _mesonet_get

HST = ZoneInfo("Pacific/Honolulu")
RELEASE_FT = 3162                       # Kula Ag
# Added to the forecast cloudbase: Open-Meteo's air runs cool at Kula Ag,
# putting the base low. Over Oct 2025 - Oct 2026 the monthly median miss
# was +150 to +740 ft except March and April (-540, -320: forecast too
# high). +650, from Sept-Oct alone, would put spring ~1,000 ft high; a
# monthly table was tried and judged not worth its upkeep (Sam,
# 2026-10-13). A flat +400 is within ~150 ft most of the year and ~450 ft
# high in spring. Revisit occasionally (scratchpad method: seasonal_poc.py).
# Off (Sam, 2026-10-21: "Let's get rid of the 400 ft correction and see what
# happens"): over the 28 days to 10-21 the page ran +495 ft against the
# derived base with it, +95 without.
FORECAST_BASE_LOW_FT = 0
# The /cameras/state/HI/... form: the /map/... form ignored the camera and
# opened on North (10-25). South, as on the home card (Sam, 2026-10-25).
WEBCAM = "https://weathercams.faa.gov/cameras/state/HI/cameraSite/931/details/camera/13417/full"
STALE = pd.Timedelta("75min")
GOOD_VERDICTS = {"Moderate", "Strong", "Boom!"}

# What the page says for thermal.py's words. Strength is climb rate, which
# cannot be predicted (Sam), and the top of thermal.py's scale gave "Boom!"
# too easily; three plain words say only as much as is known.
RATING = {"Flat": "Nope", "Light": "OK", "Moderate": "Good", "Strong": "Good", "Boom!": "Good"}


def rating(verdict) -> str:
    return RATING.get(str(verdict), "--")


# Thermals are rated on the energy reaching the slope, not thermal.py's
# parcel. Kula Ag's midday net radiation split Sam's calls cleanly (good
# days >= 490 W/m2, capped/overcast/weak/socked <= 360) and tracks its share
# of clear-sky sunlight at r 0.98; the share corrects for time of day, so it
# carries the rating. Good days measured 79-81%, the rest 20-51%. GFS's sun
# forecast lands in the same class 71% of days one day ahead (61% at two),
# against 7% for the old forecast rating from model air temperature.
def sun_rating(share) -> str:
    if share is None or pd.isna(share):
        return "--"
    return "Good" if share >= 0.75 else "OK" if share >= 0.55 else "Nope"


def window_sun(now: datetime) -> float | None:
    """Kula Ag's share of clear-sky sun over the rating window, 09:00-15:00."""
    day = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    start, end = day + timedelta(hours=9), min(day + timedelta(hours=15), now.replace(tzinfo=None))
    rows = [(t, w) for t, st, w in _retrying(sampler.read_mesonet_sun)(start, end)
            if st.name == "Kula Ag" and start <= t < end]
    if not rows:
        return None
    ts = pd.DatetimeIndex([t for t, _ in rows]).tz_localize(HST)
    clear = mesonet.clear_sky(ts).sum()
    return sum(w for _, w in rows) / clear if clear > 50 else None


# Typical upslope start at Kula Ag by month (median, Oct 2025-Oct 2026,
# 346 days; July interpolated): it follows the sun clearing Haleakala.
# When direct sun clears Haleakala onto Kula Ag, by month (median, same year).
# The first sunlight reading shown is the first full hour after it.
SUN_ON = {1: "08:45", 2: "08:30", 3: "08:15", 4: "07:15", 5: "07:30", 6: "07:15",
          7: "07:20", 8: "07:30", 9: "08:00", 10: "08:00", 11: "08:15", 12: "08:45"}


# Stations that come out of shadow later than Kula Ag, in minutes after SUN_ON
# (Sam, 2026-10-20: "Could be some local shading"). 10-17 to 10-20, clear
# mornings: Keokea 21-39% at 08:00 while Kula Ag read 85-95%; Kula 1 9-14% at
# 08:00 and ~65% at 09:00 every day whatever the sky -- terrain or trees. Before
# these times a station's reading is shadow, not cloud, and is left out.
LATE_SUN_MIN = {"Keokea": 60, "Kula 1": 120}
SHADOWED: set = set()


def first_sun_hour(month: int) -> int:
    h, m = map(int, SUN_ON[month].split(":"))
    return h if m == 0 else h + 1


UPSLOPE_TYPICAL = {1: "09:15", 2: "08:50", 3: "08:30", 4: "08:30", 5: "08:00", 6: "08:00",
                   7: "08:00", 8: "08:00", 9: "08:20", 10: "08:30", 11: "08:45", 12: "09:15"}

# The day is rated from upslope (about 08:00-09:15 by season) to 15:00 (Sam), not 09:00-16:00.
_assess = th.assess


@functools.wraps(_assess)
def _assess_in_window(surface, release_ft, lift_ft=0.0, window=(9, 15), path=None):
    return _assess(surface, release_ft, lift_ft, window, path)


th.assess = _assess_in_window

esc = html.escape


# What went wrong in this build, written into the page as an HTML comment.
# Actions logs need a GitHub sign-in to read; the page does not.
PROBLEMS: list[str] = []


def safely(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        traceback.print_exc()
        PROBLEMS.append(f"{fn.__name__}: {type(e).__name__}: {e}")
        return None


# -- today, measured ---------------------------------------------------------

# The Mesonet's own server has its stations about 15 minutes behind;
# api.weather.gov about 50. These four match api.weather.gov's values to
# rounding (Kula Ag, Keokea, Pulehu, 2026-10-12: T and Td within 0.03 F,
# direction exact), so they are the same sensors, just sooner.
HCDP_VARS = "Tair_1_Avg,RH_1_Avg,WS_1_Avg,WDrs_1_Avg,WS_1_Max"


def dewpoint_c(t_c: float, rh: float) -> float:
    a, b = 17.625, 243.04
    g = np.log(rh / 100) + a * t_c / (b + t_c)
    return b * g / (a - g)


# Mesonet-only stations for the map, not in the sampler (no NWS id, so the
# sampler's api.weather.gov poll would fail on them). Nakula, high on the south
# flank, is where cloud shows first coming round the backside below the
# summit (Sam, 2026-10-15). Off the Kula slope: above the core's 4,400 ft cut,
# and not on the sunlight ladder.
MAP_ONLY = [sampler.Station("HCDP0143", "Nakula", 5355, 20.67474, -156.23349, "0143")]
# Never in the Kula calculations (Sam): Nakula and the Kahikinui pair are
# there only to watch summit cloud being pushed over Kula. By id, not left to
# the elevation cut.
OFF_SLOPE = OFF_SLOPE_STATIONS | {s.id for s in MAP_ONLY}


def read_hcdp(start: datetime) -> dict[str, list]:
    """Today's Mesonet readings by station, oldest first, as sampler Readings."""
    by_hcdp = {s.hcdp: s for s in sampler.STATIONS + MAP_ONLY if s.hcdp}
    rows = mesonet.get("/mesonet/db/measurements", location="hawaii",
                       station_ids=",".join(by_hcdp), var_ids=HCDP_VARS,
                       start_date=start.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                       row_mode="json", limit=100000)
    vals: dict[tuple, dict] = {}
    for r in rows:
        if r.get("value") is None or r["station_id"] not in by_hcdp:
            continue
        t = (datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
             .astimezone(HST).replace(tzinfo=None, second=0, microsecond=0))
        vals.setdefault((r["station_id"], t), {})[r["variable"]] = float(r["value"])
    out: dict[str, list] = {}
    for (hid, t), v in sorted(vals.items(), key=lambda x: x[0][1]):
        if "Tair_1_Avg" not in v or not 0 < v.get("RH_1_Avg", 0) <= 100:
            continue
        st = by_hcdp[hid]
        t_c = v["Tair_1_Avg"]
        rd = sampler.Reading(st, t, sampler.f32(sampler.net_round(t_c * 9 / 5 + 32, 1)),
                             sampler.f32(sampler.net_round(
                                 dewpoint_c(t_c, v["RH_1_Avg"]) * 9 / 5 + 32, 1)))
        if "WS_1_Max" in v:
            rd.gust_mph = sampler.f32(round(v["WS_1_Max"] * 2.23694))
        if "WS_1_Avg" in v:
            rd.wind_mph = sampler.f32(round(v["WS_1_Avg"] * 2.23694))
            if "WDrs_1_Avg" in v:
                rd.wind_dir = sampler.f32(v["WDrs_1_Avg"] % 360)
        out.setdefault(st.id, []).append(rd)
    return out


# The last good Mesonet fetch, reused when a build can't reach HCDP (Sam,
# 2026-10-24, "Do A, not that it's really going to help much": since 10-23
# about half the GitHub builds time out connecting). Kept beside the
# soundings in the Actions cache, not in docs/ -- a day's readings committed
# every 15 minutes would bloat the repo. Used only if under HCDP_REUSE_MAX old.
HCDP_LAST = Path(os.environ.get("KULA_SOUNDING_CACHE", HERE / ".sounding")) / "hcdp_last.pkl"
HCDP_REUSE_MAX = timedelta(minutes=30)
HCDP_FROM = None          # when the reused fetch was made, for the badge


def save_hcdp(got: dict, now: datetime) -> None:
    import pickle
    HCDP_LAST.parent.mkdir(parents=True, exist_ok=True)
    HCDP_LAST.write_bytes(pickle.dumps({"made": now, "got": got}))


def load_hcdp(now: datetime) -> dict:
    global HCDP_FROM
    import pickle
    try:
        saved = pickle.loads(HCDP_LAST.read_bytes())
    except Exception:
        return {}
    if saved["made"].date() != now.date() or now - saved["made"] > HCDP_REUSE_MAX:
        return {}
    HCDP_FROM = saved["made"]
    return saved["got"]


# The two RAWS reach NOAA's HADS directly as well as the NWS API, and HADS
# had them again on 2026-10-25 while the API's mesonet feed stayed frozen
# (Sam: "add the two"). Used only when the API has nothing for today. SHEF,
# English units, UTC, hourly: TA air F, XR humidity %, US wind mph, UD
# direction, UP peak wind mph.
HADS_IDS = {"KLFH1": "AA10F12E", "KMEH1": "32BBF92C"}      # Kula 1, Kamehamenui 1
HADS_URL = ("https://hads.ncep.noaa.gov/nexhads2/servlet/DecodedData"
            "?sinceday=-1&hsa=nil&state=nil&nesdis_ids={nesdis}&of=1")


def read_hads(st, since: datetime) -> list:
    vals: dict = {}
    for line in requests.get(HADS_URL.format(nesdis=HADS_IDS[st.id]), timeout=40).text.splitlines():
        f = line.split("|")
        if len(f) > 4 and f[2] in ("TA", "XR", "US", "UD", "UP"):
            try:
                t = (datetime.strptime(f[3], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                     .astimezone(HST).replace(tzinfo=None))
                vals.setdefault(t, {})[f[2]] = float(f[4])
            except ValueError:
                continue
    out = []
    for t, v in sorted(vals.items()):
        if t < since.replace(tzinfo=None) or "TA" not in v or not 0 < v.get("XR", 0) <= 100:
            continue
        t_c = (v["TA"] - 32) * 5 / 9
        rd = sampler.Reading(st, t, sampler.f32(v["TA"]), sampler.f32(sampler.net_round(
            dewpoint_c(t_c, v["XR"]) * 9 / 5 + 32, 1)))
        if "US" in v:
            rd.wind_mph = sampler.f32(v["US"])
            if "UD" in v:
                rd.wind_dir = sampler.f32(v["UD"] % 360)
        if "UP" in v:
            rd.gust_mph = sampler.f32(v["UP"])
        out.append(rd)
    return out


# Data dropouts through the day, for the wrap-up (Sam, 2026-10-23: "The daily
# wrap up should include any data dropouts"): each build notes which map
# stations reported (first and last reading seen) and whether the Mesonet
# could be reached at all.
OUTAGES: set = set()
DROPOUT_LOG = HERE / "docs" / "dropout_log.json"
DROPOUT_STOPPED_BY = "16:00"    # a station last heard from before this "stopped"


def log_dropouts(now: datetime) -> None:
    today = f"{now:%Y-%m-%d}"
    try:
        log = json.loads(DROPOUT_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    if log.get("date") != today:
        log = {"date": today, "builds": 0, "hcdp_fail": 0, "seen": {}, "names": []}
    rows = json.loads(STATIONS_FILE.read_text(encoding="utf-8"))["stations"]
    log["builds"] += 1
    log["hcdp_fail"] += "hcdp" in OUTAGES
    log["names"] = sorted(set(log["names"]) | {r["name"] for r in rows})
    for r in rows:
        if r.get("at"):
            first, last = log["seen"].get(r["name"], [r["at"], r["at"]])
            log["seen"][r["name"]] = [min(first, r["at"]), max(last, r["at"])]
    DROPOUT_LOG.write_text(json.dumps(log), encoding="utf-8")


# A badge on the live Today panel when the readings are thin (Sam,
# 2026-10-24: "The page needs a large badge on the today page" -- the NWS
# mesonet frozen since 10-22, the Mesonet unreachable on half the builds).
# Shown when under BADGE_MIN_SHARE of the stations have a reading in the last
# 90 min, or the Mesonet could not be reached this update.
BADGE_MIN_SHARE = 0.8
# Far down the south slope, not critical to Kula most of the time (Sam, 10-31):
# never counted for the badge, either way.
BADGE_SKIP = {"Kahikinui", "Upper Kahikinui", "Nakula"}


def data_badge() -> str:
    rows = [r for r in json.loads(STATIONS_FILE.read_text(encoding="utf-8"))["stations"]
            if r["name"] not in BADGE_SKIP]
    out = [r["name"] for r in rows if not r.get("at")]
    # Stations missing, nothing else (Sam, 10-31: "26 of 26 stations reporting;
    # the Mesonet could not be reached ... ???", twice): with the Mesonet out its
    # stations still come through api.weather.gov, and the rows only it feeds
    # (sun, sky, rain) say Unavailable for themselves. The outage is still
    # named when stations are missing.
    hcdp = "hcdp" in OUTAGES
    if len(out) < (1 - BADGE_MIN_SHARE) * len(rows):
        return ""
    sub = f"{len(rows) - len(out)} of {len(rows)} stations reporting"
    if hcdp:
        sub += ("; the Mesonet could not be reached this update" if HCDP_FROM is None else
                f"; the Mesonet could not be reached, its readings are from the {HCDP_FROM:%H:%M} update")
    # One quiet line, not a tile (Sam, 10-31: "it's too prominent").
    return (f'<div class="datanote"><span class="chip fair">Limited data</span> {esc(sub)}.'
            + (f' Not reporting: {esc(", ".join(out))}.' if 0 < len(out) <= 6 else "")
            + "</div>")


def dropout_sentence(now: datetime) -> str | None:
    """'Data gaps: ...' for today's wrap-up, or None if nothing dropped out."""
    try:
        log = json.loads(DROPOUT_LOG.read_text(encoding="utf-8"))
    except Exception:
        return None
    if log.get("date") != f"{now:%Y-%m-%d}":
        return None
    never = [n for n in log["names"] if n not in log["seen"]]
    stopped = sorted((v[1], n) for n, v in log["seen"].items() if v[1] < DROPOUT_STOPPED_BY)
    parts = []
    if never:
        parts.append(f"no readings all day from {len(never)} station{'s' if len(never) > 1 else ''} ("
                     + (", ".join(never) if len(never) <= 4 else ", ".join(never[:3]) + f" and {len(never) - 3} more")
                     + ")")
    parts += [f"{n} stopped at {t}" for t, n in stopped]
    if log.get("hcdp_fail"):
        parts.append(f"the Mesonet could not be reached on {log['hcdp_fail']} of {log['builds']} updates")
    return ("Data gaps: " + "; ".join(parts) + ".") if parts else None


def observations(now: datetime) -> pd.DataFrame:
    """Today's readings: Mesonet stations from HCDP, the rest and any HCDP gap
    from api.weather.gov."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = midnight.astimezone(timezone.utc)
    try:
        hcdp = _retrying(read_hcdp)(midnight)
        safely(save_hcdp, hcdp, now)
    except Exception as e:
        hcdp = load_hcdp(now)
        OUTAGES.add("hcdp")
        PROBLEMS.append(f"HCDP observations, using {'the last good fetch' if hcdp else 'api.weather.gov'}: "
                        f"{type(e).__name__}: {e}")
    rows = []
    for st in sampler.STATIONS + MAP_ONLY:
        got = hcdp.get(st.id)
        if st in MAP_ONLY and not got:
            continue                              # Mesonet only; remote, often down
        for attempt in range(0 if got else 3):   # api.weather.gov drops single requests
            try:
                got, _ = sampler.read_nws(st, start)
                break
            except Exception as e:
                fault = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        if not got and st.id in HADS_IDS:
            got = safely(read_hads, st, midnight) or got
        if got is None:
            PROBLEMS.append(f"no observations for {st.id} ({fault})")
            continue
        for r in got:
            rows.append({"station_id": st.id, "name": st.name, "elev_ft": st.elev_ft,
                         "observed": r.observed, "temp_f": float(r.temp_f),
                         "dew_f": float(r.dew_f), "lcl_ft": float(r.lcl_ft),
                         "wind_dir": None if r.wind_dir is None else float(r.wind_dir),
                         "wind_mph": None if r.wind_mph is None else float(r.wind_mph),
                         "gust_mph": None if r.gust_mph is None else float(r.gust_mph),
                         "suspect": r.suspect})
    return pd.DataFrame(rows)


def cloudbase_now(obs: pd.DataFrame) -> dict | None:
    """Middle of the slope stations' latest condensation levels, with their range.

    Not the highest station alone: on 2026-10-12 that matched the webcam at
    10:45 (6,000 ft) but read 6,100 at 12:45 when Sam saw 4,900 -- the low
    slope had moistened under it and Crater Rd sat above the new moist air.
    The middle of the group was about 4,600.
    """
    fresh_after = obs.observed.max() - STALE
    core = obs[~obs.station_id.isin(OFF_SLOPE | {"TT925"}) & (obs.elev_ft <= 4400)
               & (obs.suspect == "") & (obs.observed >= fresh_after)]
    latest = core.sort_values("observed").groupby("station_id").tail(1)
    if len(latest) < 3:
        return None
    # The range drops the single lowest and highest station when 7+ report
    # (Sam, 2026-10-14). The usual odd ones out are Pulehu in a trade-air pulse
    # (4,160 ft at 12:00 that day) and Crater Rd, the top station; the middle
    # is unchanged and "Stations disagree" stops firing on one outlier.
    v = latest.lcl_ft.sort_values()
    span = v.iloc[1:-1] if len(v) >= 7 else v
    return {"mid": float(v.median()), "lo": float(span.min()),
            "hi": float(span.max()), "n": len(latest),
            "at": latest.observed.max()}


def west_intrusion(obs: pd.DataFrame) -> str | None:
    """Pulehu leaving the upslope sector: trade air coming round the low west slope.

    The ladder runs down the middle of the slope and misses this route. On
    2026-10-12 Pulehu turned N at 6-8 mph while the ladder still read upslope
    and Sam saw the shear move far south; on 9/26, 10/4 and 10/5 it read NE.
    """
    p = obs[(obs.station_id == "042HI") & obs.wind_dir.notna()].sort_values("observed").tail(2)
    if p.empty or p.observed.max() < obs.observed.max() - STALE:
        return None
    d, mph = cv.mean_direction(p.wind_dir), p.wind_mph.mean()
    if cv._side(d) == "upslope" or mph < 5:
        return None
    return f"Trade air reaching the lower west slope: Pulehu {cv.compass(d)} at {mph:.0f} mph"


# The line is read by where it crosses the road up the slope -- Makawao
# Avenue from Makawao to Pukalani, then Kula Highway south -- and, north of
# Makawao, by where it reaches the shore (Sam, 2026-10-12). By latitude,
# like convergence.LANDMARKS, which these come from.
# "Kula" alone was too vague to place on the road (Sam). Kamehameha Schools
# (OSM 20.8216) and the middle junction of Lower Kula Road with the highway
# (OSM 20.767-20.774) are Sam's picks to fill the gaps.
ROAD = sorted([(n, lat) for n, lat in cv.LANDMARKS
               if n in ("Makawao", "Pukalani", "Omaopio", "Waiakoa", "Keokea", "Ulupalakua")]
              + [("Kamehameha Schools", 20.8216),
                 ("the middle Lower Kula Road junction", 20.7707)], key=lambda m: -m[1])
# North of Makawao the line is named by the coast (Sam: "It just keeps moving
# north until it goes away"; his order Paia, Kuau, Hookipa, Haiku runs EAST
# along the shore). The forecast only gives a latitude, and even at 132 deg,
# near the edge of the trade sector, it reaches only Paia's -- so a forecast
# line north of Makawao is "near Paia". Kuau/Hookipa/Haiku come only from the
# measured coastal stations below (map drawn 2026-10-14).
SHORE = [("Paia", 20.9033)]
# The ladder's coastal stations, by where they actually sit. "Paia" (GW5395,
# 20.938 -156.348) is out by Hookipa; Hamakuapoko Rd and Peahi Rd are on the
# Haiku side.
COAST_STATION = {"Paia": "Hookipa", "Hamakuapoko Rd": "Haiku", "Peahi Rd": "Haiku"}
NORTH_OF_ROAD = 20.866          # past Makawao, about halfway to Haliimaile


# Sam: "if the shear is there it's not flyable" -- the line at Naalae Road
# (MECO Naalaea Rd, 20.767) or further south puts Kula in the trades.
# Measured: trades already at MECO Kula (20.771) or south of it.
NOT_FLYABLE_LAT = 20.775
NOT_FLYABLE = "The line is at Naalae Road or further south, where Kula is usually not flyable."


def _place(lat: float) -> tuple[str, str]:
    marks = SHORE if lat > NORTH_OF_ROAD else ROAD
    return ("shore" if lat > NORTH_OF_ROAD else "road",
            min(marks, key=lambda m: abs(m[1] - lat))[0])


def line_at(lat: float) -> str:
    """Where a forecast line crosses the road, lower case, for a sentence."""
    kind, name = _place(lat)
    if kind == "shore":
        return f"north of Makawao, reaching the coast near {name}"
    if name == "Makawao":
        return "on Makawao Avenue near Makawao"
    if name == "Pukalani":
        return "at Pukalani"
    if name.startswith("the "):
        return f"crossing Kula Highway at {name}"
    return f"crossing Kula Highway near {name}"


# A fitted line is worded by its own geometry, not by the stations nearest it
# (Sam, 10-31: "Haiku is not near Kahului" -- the fit ran Makawao to Kahului,
# and the wording named Haiku after the nearest trade station, Hamakuapoko).
KAHULUI_SHORE = (20.885, -156.43)


def fit_words(lat: float, west_ll, east_ll) -> str:
    kind, name = _place(lat)
    text = ("north of Makawao" if kind == "shore" else line_at(lat))
    k = (west_ll[0] - east_ll[0]) / (west_ll[1] - east_ll[1])
    if lat + k * (KAHULUI_SHORE[1] - KULA_HWY_LON) >= KAHULUI_SHORE[0]:
        text += ", running toward Kahului"
    return text


def line_text(e: dict) -> str:
    """The words for a line: a fitted line's own, else the station bracket's."""
    return e.get("words") or line_between(e["north_lat"], e["south_lat"], e["north_of"], e["south_of"])


def line_between(north_lat: float, south_lat: float,
                 north_name: str | None = None, south_name: str | None = None) -> str:
    """The same for a measured bracket between two ladder stations."""
    (nk, nn), (sk, sn) = _place(north_lat), _place(south_lat)
    if north_name in COAST_STATION:
        nk, nn = "shore", COAST_STATION[north_name]
    if south_name in COAST_STATION:
        sk, sn = "shore", COAST_STATION[south_name]
    if (nk, nn) == (sk, sn):
        return (f"north of Makawao, reaching the coast near {nn}" if nk == "shore"
                else line_at(north_lat))
    if nk == "shore" and sk == "shore":
        return f"north of Makawao, reaching the coast between {sn} and {nn}"
    if nk == "shore":
        # Not "running from" the road: the line is anchored to the north (Sam).
        # Name the coast only when the south end is at Pukalani or north of
        # it; a bracket from Omaopio to the Haiku coast is a gap, not a line.
        if south_lat >= dict(ROAD)["Pukalani"] - 0.003:
            return f"north of {sn}, reaching the coast near {nn}"
        return f"north of {sn}"
    road = ("Makawao Avenue" if sn in ("Makawao", "Pukalani") else
            "Kula Highway" if nn != "Makawao" else "the road")
    return f"crossing {road} between {nn} and {sn}"


def line_short(name) -> str:
    """A forecast landmark as the week table shows it."""
    lat = dict(cv.LANDMARKS).get(name)
    if lat is None:
        return str(name)
    kind, place = _place(lat)
    if kind == "shore":
        return f"{place} (coast)"
    return "Lower Kula Rd (middle)" if place.startswith("the middle") else place


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _core(obs: pd.DataFrame) -> pd.DataFrame:
    return obs[~obs.station_id.isin(OFF_SLOPE | {"TT925"}) & (obs.elev_ft <= 4400)
               & (obs.suspect == "")]


# Off the Kula side: shaded by trade cloud to the north and west, not by the
# Kula deck. With them in, the 11:30 replay of 2026-10-12 said the cloud
# "tops out between Piiholo and Keokea".
OFF_DECK = {"Piiholo", "Pulehu"}

# The sun trend averages these. Kula Ag alone flipped fading / returning /
# fading at 11:30, 12:30 and 13:30 on 2026-10-12 as gaps in broken cloud passed.
SUN_TREND_STATIONS = {"Kula Ag", "Keokea", "Park HQ"}


def sun_trend(now: datetime) -> float | None:
    """Share of clear-sky sun over the last 30 min minus the 30 min an hour earlier."""
    end = now.replace(tzinfo=None, second=0, microsecond=0)
    rows = [(t, w) for t, st, w in _retrying(sampler.read_mesonet_sun)(end - timedelta(minutes=90), end)
            if st.name in SUN_TREND_STATIONS]
    if not rows:
        return None
    s = pd.Series([w for _, w in rows], index=pd.DatetimeIndex([t for t, _ in rows]))
    clear = pd.Series(mesonet.clear_sky(s.index.tz_localize(HST)), index=s.index)

    def share(a, b):
        m = (s.index > a) & (s.index <= b)
        return s[m].sum() / clear[m].sum() if clear[m].sum() > 100 else None

    late = share(end - timedelta(minutes=30), end)
    early = share(end - timedelta(minutes=90), end - timedelta(minutes=60))
    return None if late is None or early is None else late - early


def _stations_at(core: pd.DataFrame, t) -> int:
    c = core[(core.observed <= t) & (core.observed > t - pd.Timedelta("20min"))]
    return int(c.station_id.nunique())


# The chart's derived points, kept through the day (Sam, 2026-10-17): an
# update that can't reach the Mesonet falls back to api.weather.gov, ~50 min
# late, and a point that needed the Mesonet stations vanished (10:45 that
# day). A point is only ever replaced by one built from more stations.
DERIVED_LOG = HERE / "docs" / "derived_log.json"


def _kept_points(day, fresh: list) -> list:
    """[[minute, ft]] for the chart: today's saved points merged with this
    update's (t, base, n_stations), keeping the most stations per point."""
    d = f"{day:%Y-%m-%d}"
    try:
        log = json.loads(DERIVED_LOG.read_text(encoding="utf-8"))
        pts = log.get("points", {}) if log.get("date") == d else {}
    except Exception:
        pts = {}
    for t, v, n in fresh:
        if v is None:
            continue
        k = str(t.hour * 60 + t.minute)
        if k not in pts or n >= pts[k][1]:
            pts[k] = [round(v, -1), n]
    try:
        DERIVED_LOG.write_text(json.dumps({"date": d, "points": pts}), encoding="utf-8")
    except Exception:
        pass
    return [[int(k), v] for k, (v, n) in sorted(pts.items(), key=lambda kv: int(kv[0]))]


# Dew-morning base phases (Sam, 2026-10-17): "Two transitions." 1: the
# saturated morning -- every station near saturation, the median is right.
# 2: convection starts while the lower slope is still damp from the dew --
# the median undershoots and the upper stations show the moisture above the
# surface (Crater Rd, the highest, matched his 4,900 that day). 3: the lower
# slope has dried -- the median is right again. Only after a wet morning (the
# morning-cloud line fired). Switches: highest station >= 500 ft above the median
# (2), back within 300 ft (3) -- fitted to one day, logged to be checked.
BASE_PHASE_FILE = HERE / "docs" / "base_phase.json"
PHASE2_SPLIT_FT = 500
PHASE3_CLOSE_FT = 300
PHASE = {}


def _upper_pair(latest: pd.DataFrame):
    """The highest station reporting (normally Crater Rd). A pair of the two
    highest depended on who had reported: Waipoli Rd (~4,360) pulled it to
    4,560 on 2026-10-17 while Crater Rd (4,740-4,920) matched Sam's 4,900."""
    top = latest.sort_values("elev_ft", ascending=False).head(1)
    return float(top.lcl_ft.iloc[0]), list(top.name)


def update_phase(obs: pd.DataFrame, now: datetime, wet_now: bool, up, day_over: bool,
                 morning_now: bool = False) -> dict:
    """wet: a dew morning (the morning line after a saturated night) -- only
    then may phase 2 read the base from the highest stations. Sam, 2026-10-18:
    "morning derived heights should not ignore lower stations" -- on a damp
    but dewless morning phase 2 ran 08:30-11:45 and put the base at
    4,700-5,400 ft while it sat at 4,000 or less. morning: the morning line
    fired at all today (for the hand-over "First clouds" line)."""
    d = f"{now:%Y-%m-%d}"
    try:
        ph = json.loads(BASE_PHASE_FILE.read_text(encoding="utf-8"))
        if ph.get("date") != d:
            raise ValueError
    except Exception:
        ph = {"date": d, "wet": False, "phase": 1, "intervals": []}
    if wet_now:
        ph["wet"] = True
    if morning_now or wet_now:
        ph["morning"] = True
    if ph["wet"] and up is not None and not day_over and len(obs):
        core = _core(obs)
        core = core[core.observed >= obs.observed.max() - STALE]
        latest = core.sort_values("observed").groupby("station_id").tail(1)
        if len(latest) >= 4:
            med = float(latest.lcl_ft.median())
            upper, _ = _upper_pair(latest)
            stamp = f"{latest.observed.max():%H:%M}"
            if ph["phase"] == 1 and upper - med >= PHASE2_SPLIT_FT:
                ph["phase"] = 2
                ph["intervals"].append([stamp, None])
            elif ph["phase"] == 2 and upper - med <= PHASE3_CLOSE_FT:
                ph["phase"] = 3
                ph["intervals"][-1][1] = stamp
    BASE_PHASE_FILE.write_text(json.dumps(ph), encoding="utf-8")
    return ph


def _in_phase2(t) -> bool:
    hm = f"{t:%H:%M}"
    return any(a <= hm and (b is None or hm < b) for a, b in PHASE.get("intervals", []))


def _derived_at(core: pd.DataFrame, t) -> float | None:
    """The derived base at t: the median of all stations, dew or not (Sam,
    2026-10-18: "Even with dew, stations provide correct base"). The highest
    stations are a forecast of where it lifts to, shown beside it in phase 2."""
    return _base_at(core, t)


def _base_at(core: pd.DataFrame, t) -> float | None:
    """Median of each core station's latest LCL at t, readings up to 20 min old.

    Per station, not per clock slot: the MECO stations report every 10
    minutes and the rest every 5, so slot medians jumped between station sets.
    """
    c = core[(core.observed <= t) & (core.observed > t - pd.Timedelta("20min"))]
    latest = c.sort_values("observed").groupby("station_id").tail(1)
    return float(latest.lcl_ft.median()) if len(latest) >= 3 else None


def summary(obs: pd.DataFrame, ladder, up, verdict, pos, west, now: datetime,
            sun_change: float | None = None, evening=None, cu_clear: bool = False) -> str:
    """A few plain sentences on how the day is going, from rules, not a model.

    Only what the rows below don't already say (Sam, 2026-11-01: "The Today
    call and First Cloud call are redundant"): the base's trend, where the
    cloud tops out, trade air on the lower west slope. Sun, upslope, wind,
    thermals and the shear line are in their own rows.

    No cloudbase figures: an estimate from ground stations is not good to
    the foot, and the Cloudbase line already gives its range (Sam,
    2026-10-12). The base is told by its trend, the deck by the stations
    it lies between. When two of base, sun and upslope move the same way
    over the last hour and none the other, it opens by saying so.
    """
    out, worse, better = [], [], []

    core = _core(obs)
    upslope_on = up is not None and not (evening and evening[0] in ("over", "drain"))
    if upslope_on and cu_clear:
        # No cloud yet: a "cloudbase rising/falling" sentence would describe
        # cloud that isn't there (Sam, 2026-10-14).
        out.append("No Kula cumulus.")      # Sam, 12-15
    elif not core.empty and upslope_on:            # no base talk outside the upslope
        t = core.observed.max()
        # The trend describes the END of the chart's line: the last 30 minutes,
        # two chart steps (Sam, 2026-10-17: "The today description window
        # should match the chart"). Subject to change.
        cur, ago = _derived_at(core, t), _derived_at(core, t - pd.Timedelta("30min"))
        if cur is not None and ago is not None and t >= obs.observed.max() - STALE:
            d = cur - ago
            trend = ("rising" if d >= 200 else "edging up" if d >= 100 else
                     "lowering" if d <= -200 else "edging down" if d <= -100 else "steady")
            if d <= -200:
                worse.append("base lowering")
            elif d >= 200:
                better.append("base rising")
            day = t.normalize()
            morning = [x for x in (_derived_at(core, day + pd.Timedelta(minutes=m))
                                   for m in range(600, 721, 30)) if x is not None]
            if t.hour >= 12 and morning and max(morning) - cur >= 700:
                out.append(f"Cloudbase has come down from its late-morning high and is {trend} now.")
            elif t.hour < 12 and morning and cur >= max(morning) - 200 and d >= 100:
                out.append(f"Cloudbase is at its highest of the day and still {trend}.")
            else:
                out.append(f"Cloudbase is {trend}.")

    if sun_change is not None:
        if sun_change <= -0.2:
            worse.append("sun fading")
        elif sun_change >= 0.2:
            better.append("sun returning")

    if up is not None and now.hour >= 10:
        w = core.dropna(subset=["wind_mph"])
        t = obs.observed.max()
        w_now = w[w.observed > t - pd.Timedelta("30min")].wind_mph.mean()
        w_then = w[(w.observed > t - pd.Timedelta("90min"))
                   & (w.observed <= t - pd.Timedelta("60min"))].wind_mph.mean()
        if pd.notna(w_now) and pd.notna(w_then):
            if w_now - w_then <= -2:
                worse.append("upslope fading")
            elif w_now - w_then >= 2:
                better.append("upslope building")

    if len(worse) >= 2 and not better:
        out.insert(0, f"Conditions are going downhill: {' and '.join(worse)}.")
    elif len(better) >= 2 and not worse:
        out.insert(0, f"Conditions are improving: {' and '.join(better)}.")

    lit = [(n, s) for n, _, s in ladder if s is not None and n not in OFF_DECK]  # top down
    ka = next((s for n, s in lit if n == "Kula Ag"), None)
    if ka is not None:
        if all(s >= 0.75 for _, s in lit):
            out.append("The whole slope is in sun.")
        else:
            text = ""
            # Where the deck tops out (Sam, 2026-10-17): heights, and only from
            # the sunlight stations at 4,000 ft and up -- a shaded station
            # lower down sits UNDER the cloud ("between about 2,800 and 3,200
            # ft" with the base at 3,800). When they can't place it, fall back
            # to the Puunianiau camera (6,854 ft): in cloud or clear.
            high = [(n, e, s) for n, e, s in ladder
                    if s is not None and e >= 4000 and n not in OFF_DECK]      # top down
            cb = safely(cloudbase_now, obs)
            shaded = [i for i, (_, _, s) in enumerate(high) if s < 0.5]
            top = shaded[0] if shaded else None
            above = [(n, e) for n, e, s in high[:top] if s >= 0.75] if top else []
            if cu_clear:
                pass        # no cumulus: a low reading is terrain shadow or haze, not a deck
            elif top == 0:
                text = "Cloud reaches all the way to the Summit"
            else:
                placed = False
                if top is not None and above:
                    floor = max(high[top][1], cb["mid"]) if cb else high[top][1]
                    if floor < above[-1][1] - 200:
                        text = (f"The cloud tops out between about {round(floor, -2):,.0f} and "
                                f"{round(above[-1][1], -2):,.0f} ft, with sun above it")
                        placed = True
                # The lower Kula slope's average sun, as P4 uses: Kula Ag alone at
                # 53% hid the tops while Keokea sat at 31% (Sam, 2026-10-17).
                lowk = [min(s, 1.0) for n, _, s in ladder if n in ("Kula Ag", "Keokea") and s is not None]
                shaded_low = bool(lowk) and sum(lowk) / len(lowk) < 0.6
                cam = safely(camera_now, "Puunianiau") if not placed and (shaded_low or top is not None) else None
                if cam is not None:
                    text = ("Cloud reaches about 6,900 ft (Puunianiau camera in cloud)" if cam
                            else "The cloud tops out below about 6,900 ft (Puunianiau camera clear)")
            if text:
                out.append(text + ".")

    if west:
        out.append("Trade air is reaching the lower west slope at Pulehu.")
    elif pos and pos.get("found"):
        out.append("No trade air on the lower west slope.")

    return " ".join(out)


def forecast_summary(r, pair, today_pair, inv, today_word: str) -> str:
    """The forecast panel's few sentences, in the same style as summary().

    Base by comparison only -- with the other day and through the day --
    never as a figure.
    """
    out = []
    sun = r["sun"]
    if sun is not None and not pd.isna(sun):
        # Qualified (Sam): GFS cannot see the slope's own cumulus. On the 7
        # days it gave 90%+ in Sept-Oct 2026, Kula Ag measured a median 81%.
        sky = ("The model sees little cloud over Kula; the slope's own cumulus are too "
               "small for it to show, so expect some" if sun >= 0.8 else
               "The model sees some cloud over Kula, on top of the slope's own cumulus"
               if sun >= 0.6 else
               "The model sees a partly cloudy sky over Kula" if sun >= 0.4 else
               "The model sees mostly cloudy skies over Kula")
    else:
        sky = None
    am, pm = pair if pair else (None, None)
    bits = []
    if am is not None and today_pair and today_pair[0] is not None:
        d = am - today_pair[0]
        if d >= 500:
            bits.append(f"a higher base than {today_word}")
        elif d <= -500:
            bits.append(f"a lower base than {today_word}")
    # No "rising / lowering through the afternoon": the forecast's afternoon
    # shape had no skill over 32 days (Sam, 2026-10-17).
    # No sky sentence (Sam, 2026-10-17: "Unnecessary"): the model cannot see
    # Kula's own cumulus, and the Sun row already says so.
    if bits:
        out.append(_cap(", ".join(bits)) + ".")
    word = strength_word(r["thermal"])
    if word in ("Flat", "Light", "Moderate", "Strong"):
        out.append(f"Thermals probably {word.lower()}.")
    line = r["shear_location"]
    if line is None or pd.isna(line):
        out.append("No shear line is expected.")
    elif not pd.isna(r["dir_deg"]):
        where = (line_at(dict(cv.LANDMARKS)[line]) if line in dict(cv.LANDMARKS)
                 else f"near {line}")
        out.append(f"Wind from the {cv.compass(r['dir_deg'])} offshore should put the shear line {where}.")
        if dict(cv.LANDMARKS).get(line, 99) <= NOT_FLYABLE_LAT:
            out.append(NOT_FLYABLE)
    return " ".join(out)


def thermal_today(obs: pd.DataFrame, now: datetime, path=None):
    ka = obs[obs.station_id == "001HI"].copy()
    ka["hour"] = ka.observed.dt.hour
    surf = ka.groupby("hour").agg(temp_f=("temp_f", "mean"),
                                  dewpoint_f=("dew_f", "mean")).reset_index()
    surf["day"] = now.date()
    got = th.assess(surf, RELEASE_FT, path=path)
    return None if got.empty else got


def thermal_now(obs: pd.DataFrame, path=None):
    """(row, newest) -- the rating from Kula Ag's last 60 minutes of readings.

    The clock-hour rating rested on 1-3 readings early in each hour; a full
    rolling hour is steady, and is labelled by its newest reading (Sam).
    """
    ka = obs[obs.station_id == "001HI"].dropna(subset=["temp_f", "dew_f"])
    if ka.empty:
        return None
    end = ka.observed.max()
    w = ka[ka.observed > end - pd.Timedelta("60min")]
    surf = pd.DataFrame({"hour": [end.hour], "temp_f": [w.temp_f.mean()],
                         "dewpoint_f": [w.dew_f.mean()], "day": [end.date()]})
    # thermal.py's window stops at 16:00; the live call runs to the upslope's end.
    got = th.assess(surf, RELEASE_FT, window=(9, 18), path=path)
    return None if got.empty else (got.iloc[0], end)


# Gustiness on the lower slope (Sam: "indications of relatively gusty
# conditions may be useful"). Kula's midday wind is light but its gusts run
# well above it: over a year at Kula Ag and Keokea, 10:00-15:00, the typical
# gust (90th percentile) ran ~6.5 mph above the average, and 7.3-7.4 mph or
# more on the gustiest quarter of days. Stations below 3,600 ft on the core
# slope -- Mesonet, MECO, Kaonoulu -- over the last hour.
GUSTY_EXCESS_MPH = 7.5


def lower_wind(obs: pd.DataFrame, since=None, until=None):
    """Lower-slope wind over the last hour, or over [since, until] for the day review."""
    w = _core(obs)
    since = obs.observed.max() - pd.Timedelta("60min") if since is None else since
    until = obs.observed.max() if until is None else until
    w = w[(w.elev_ft <= 3600) & (w.observed >= since) & (w.observed <= until)]
    w = w.dropna(subset=["wind_mph"])
    if w.station_id.nunique() < 3:
        return None
    gusts = w.gust_mph.dropna() if "gust_mph" in w else pd.Series(dtype=float)
    avg = float(w.wind_mph.mean())
    typ = float(gusts.quantile(0.9)) if len(gusts) >= 5 else None
    # The flag is judged at Kula Ag and Keokea only, where the threshold was
    # measured; MECO's gusts are reported differently and may always run high.
    ref = w[w.station_id.isin(["001HI", "016HI"])].dropna(subset=["gust_mph"])
    gusty = (len(ref) >= 6 and
             ref.gust_mph.quantile(0.9) - ref.wind_mph.mean() >= GUSTY_EXCESS_MPH)
    return {"avg": avg, "gust": typ, "max": float(gusts.max()) if len(gusts) else None,
            "n": int(w.station_id.nunique()), "gusty": bool(gusty)}


# Upslope by consensus, not one averaged vector (Sam, 2026-10-31: "How about
# a consensus of stations to declare upslope?"). At 08:00 that morning the
# slope sat at 0-2 mph, the average's direction was noise, and it read upslope
# with 3 of 9 stations upslope -- which let a ladder line south of Naalae
# Road through. Each station is judged on its own last 30 minutes; upslope
# needs half or more of them reading 190-320 deg, UPSLOPE_MIN_N reporting,
# for two quarter hours running. Replayed 10-24..10-31: the same or 15 min
# later on good days (10-27 30 min), 10-26's wet 11:15 and 10-31's 08:00
# gone. A quarter hour with most stations draining is drainage.
UPSLOPE_SHARE = 0.5
UPSLOPE_MIN_N = 5


def upslope_since(obs: pd.DataFrame):
    core = obs[~obs.station_id.isin(OFF_SLOPE) & (obs.elev_ft <= 4400)].dropna(
        subset=["wind_dir", "wind_mph"]).copy()
    core = core[core.observed.dt.hour.between(5, 11)]
    if core.empty:
        return None, None
    core["t"] = core.observed.dt.floor("15min")
    r = np.radians(core.wind_dir)
    core["u"], core["v"] = core.wind_mph * np.sin(r), core.wind_mph * np.cos(r)
    count = {}
    for t in sorted(core.t.unique()):
        w = core[(core.observed > t - pd.Timedelta("15min")) & (core.observed < t + pd.Timedelta("15min"))]
        g = w.groupby("station_id")[["u", "v"]].mean()
        d = np.degrees(np.arctan2(g.u, g.v)) % 360
        count[t] = (int(d.between(190, 320).sum()), int(d.between(70, 160).sum()), len(d))
    drains = [t for t, (u, dr, n) in count.items() if dr > n / 2]
    last_drain = drains[-1] if drains else None
    ts = [t for t in count if last_drain is None or t > last_drain]
    # Two quarter hours (30 min) of upslope confirm it (Sam, 2026-10-14);
    # three made the page trail Weather Guesser's cusp by ~45-60 min.
    for i in range(len(ts) - 1):
        if all(count[ts[i + k]][2] >= UPSLOPE_MIN_N and count[ts[i + k]][0] >= UPSLOPE_SHARE * count[ts[i + k]][2]
               for k in range(2)):
            return ts[i], last_drain
    return None, last_drain


# Whether cumulus have formed over the slope yet today, from sunlight. The
# derived cloudbase is a condensation level -- where cumulus WOULD form -- and
# on a clear morning it read as cloud that wasn't there (Sam, 2026-10-14).
# A station sees cloud between itself and the sun: share of clear-sky under
# 75%, or Kula Ag's sky radiating warm (emissivity over 0.85; clear ~0.75-0.8).
# The radiometer version was checked against Sam's days (first cu 09:00-13:20).
CU_STATIONS = {"0119": "Kula Ag", "0116": "Keokea", "0151": "Park HQ"}
KULA_SIDE = {"Keokea", "Kula Ag", "Kula 1", "Kamehamenui 1", "Park HQ"}


def first_cumulus(now: datetime):
    """("clear", None) if no cumulus yet since the sun cleared Haleakala,
    ("cumulus", time) once seen, or None if there is too little data."""
    day = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    h, m = map(int, SUN_ON[now.month].split(":"))
    start = day + timedelta(hours=h, minutes=m) - timedelta(minutes=30)
    end = now.replace(tzinfo=None)
    if end - start < timedelta(minutes=50):
        return None
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=",".join(CU_STATIONS),
                                  var_ids="SWin_1_Avg,LWin_1_Avg,Tair_1_Avg",
                                  start_date=start.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                                  end_date=end.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                                  row_mode="json", limit=100000)
    if not rows:
        return None
    x = pd.DataFrame(rows)
    x["t"] = pd.to_datetime(x.timestamp).dt.tz_convert(HST)
    x["value"] = pd.to_numeric(x.value, errors="coerce")
    p = x.pivot_table(index=["t", "station_id"], columns="variable", values="value").reset_index()
    p["clear"] = mesonet.clear_sky(pd.DatetimeIndex(p.t))
    p["share"] = p.SWin_1_Avg / p.clear.where(p.clear > 50)
    p["slot"] = p.t.dt.floor("15min")
    g = p.groupby(["slot", "station_id"]).share.mean().unstack()
    # Each station counts only after its own sunrise over Haleakala: Keokea
    # sat in shadow until 08:50 on 2026-10-14, Kula Ag lit at 08:05.
    lit = g.ge(0.85).cummax()
    shaded = (g.lt(0.75) & lit).any(axis=1)
    ka = p[p.station_id == "0119"].copy()
    if "LWin_1_Avg" in ka:
        ka["emis"] = ka.LWin_1_Avg / (5.67e-8 * (ka.Tair_1_Avg + 273.15) ** 4)
        shaded = shaded | ka.groupby("slot").emis.mean().gt(0.85).reindex(shaded.index, fill_value=False)
    seen = shaded[shaded & shaded.shift(-1, fill_value=False)]       # two quarter hours in a row
    return ("cumulus", seen.index[0].tz_localize(None)) if len(seen) else ("clear", None)


def net_radiation(now: datetime) -> pd.Series:
    """Kula Ag's net radiation (W/m2) since noon, quarter-hour means, from HCDP.

    The energy the slope surface is banking: positive heats it and drives
    the upslope, negative cools it and builds the drainage.
    """
    noon = now.replace(hour=12, minute=0, second=0, microsecond=0)
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids="0119", var_ids="Rnet_1_Avg",
                                  start_date=noon.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                                  row_mode="json", limit=100000)
    s = pd.Series({pd.Timestamp(r["timestamp"]).tz_convert(HST).tz_localize(None): float(r["value"])
                   for r in rows if r.get("value") is not None}, dtype=float).sort_index()
    return s.resample("15min").mean().dropna() if len(s) else s


# The night's two signals for the morning (Sam, 2026-10-22, "add them"),
# both at Kula Ag, 02:00-04:00. Tested on 1,019 nights (2022-26, against
# history/days.csv): humidity >= 95% AND net radiation above -15 W/m2 (cloud
# holding the slope's heat in) -> saturated start 49%, low day 57%, base ~700
# ft lower (47 nights; base rates 4% / 20%). The deck without the humidity ->
# normal start, low day 41%, base ~450 ft lower (76 nights). An evening deck
# that clears by 02:00 means nothing (23% low). Humidity alone without the
# deck is weak (11 nights) and gets no line.
NIGHT_WET_RH = 95
NIGHT_DECK_RNET = -15


@functools.lru_cache(maxsize=2)
def night_signals(day) -> dict | None:
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids="0119", var_ids="Rnet_1_Avg,RH_1_Avg",
                                  start_date=f"{day}T02:00:00-10:00", end_date=f"{day}T04:00:00-10:00",
                                  row_mode="json", limit=10000)
    v = {}
    for r in rows:
        if r.get("value") is not None:
            v.setdefault(r["variable"], []).append(float(r["value"]))
    rn, rh = v.get("Rnet_1_Avg", []), v.get("RH_1_Avg", [])
    if len(rn) < 18 or len(rh) < 18:
        return None
    return {"rnet": sum(rn) / len(rn), "rh": sum(rh) / len(rh)}


# Rain, not dew (Sam, 2026-10-29: "I think Kula is wet due to rain, not dew").
# That morning phase 2 said "damp from the dew overnight" while Kula Ag had 2 mm
# overnight and 3-4 more after 09:00, Keokea 2 and 7 (Flood Watch). The lower
# slope's gauges over the last 12 hours decide the word.
# Rain, not drip (10-31, Sam: "verify dew/rain"): Keokea tipped once every
# 1.5-3 h all night at 96% humid (1.5 mm, mist or fog drip) while Kula Ag stayed
# dry under a dew night. A shower tips the gauge at least twice within an hour
# (10-29 night: Keokea 0.76 mm, Kula Ag 0.51 mm in 60 min; 10-31: 0.25).
RAIN_GAUGES = "0119,0116"          # Kula Ag, Keokea
RAIN_WET_MM = 1.0
RAIN_HOUR_MM = 0.5                 # two 0.254 mm tips inside 60 minutes
# The dew-drying lift is predicted only with this much sun on the lower Kula
# side over the last hour (the Sun row's share of clear sky): good days ~80%,
# overcast ~50% (Sam, 10-31).
DRY_SUN_MIN = 0.60


@functools.lru_cache(maxsize=4)
def _recent_rain(stamp: str) -> tuple | None:
    """(most 12-hour total, most in any 60 minutes) at one gauge, in mm."""
    end = datetime.strptime(stamp, "%Y-%m-%dT%H")
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=RAIN_GAUGES, var_ids="RF_1_Tot300s",
                                  start_date=f"{end - timedelta(hours=12):%Y-%m-%dT%H:00:00}-10:00",
                                  end_date=f"{end:%Y-%m-%dT%H:59:59}-10:00", row_mode="json", limit=10000)
    x = pd.DataFrame([r for r in rows if r.get("value") is not None])
    if x.empty:
        return None
    x["t"] = pd.to_datetime(x.timestamp)
    x["value"] = x.value.astype(float)
    hour = max(float(g.set_index("t").value.sort_index().rolling("60min").sum().max())
               for _, g in x.groupby("station_id"))
    return float(x.groupby("station_id").value.sum().max()), hour


# Soaked, not just damp (Sam, 10-31: "the wet is not just dew. Pretty sure a
# couple of days have soaked Kula"; 10-27..29 brought 37 mm at Kula Ag, 30 at
# Keokea). 48 h: "If wet enough the low deck could persist for more than a day."
WET_CAUSE = None     # this build's wet_cause(), for every sentence that would say dew
SOAKED_HOURS = 48
SOAKED_MM = 10.0


@functools.lru_cache(maxsize=4)
def _rain_total(stamp: str, hours: int) -> float | None:
    """The most rain at one lower-slope gauge in the last `hours`, mm."""
    end = datetime.strptime(stamp, "%Y-%m-%dT%H")
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=RAIN_GAUGES, var_ids="RF_1_Tot300s",
                                  start_date=f"{end - timedelta(hours=hours):%Y-%m-%dT%H:00:00}-10:00",
                                  end_date=f"{end:%Y-%m-%dT%H:59:59}-10:00", row_mode="json", limit=100000)
    tot: dict = {}
    for r in rows:
        if r.get("value") is not None:
            tot[r["station_id"]] = tot.get(r["station_id"], 0.0) + float(r["value"])
    return max(tot.values()) if tot else None


# Still wet after the rain clock runs out (Sam, 11-01: "It didn't have a chance
# to dry yesterday"; "absolutely include soil moisture"). The Mesonet probes,
# at 06:00 each day -- in the rain itself they spike and fall back within a
# day (Kula Ag 0.47 at 15:00 on 10-09, 0.39 next morning). Wet while a probe
# is within SOIL_NEAR_PEAK of its post-soaking peak, and has stayed within it
# since, after a rise of at least SOIL_SOAK. Two soakings to go on: after the
# 10-09 front Kula Ag's air was back to dry-week humidity by 10-11 although the
# probe stayed 0.07 high for two weeks; 0.03 calls 10-10/11 wet and 10-12 on
# dry. Keokea rose only 0.055 in the front and dries slowly, which kept it
# "wet" to 10-15; 10-27..30 rises were 0.10-0.20, hence 0.08. "Such soakings are not
# common" -- logged daily to SOIL_LOG to check the margins.
SOIL_PROBES = {"0119": "Kula Ag", "0116": "Keokea", "0118": "Pulehu"}
SOIL_SOAK = 0.08                # volumetric water content
SOIL_NEAR_PEAK = 0.03
SOIL_DAYS = 14
SOIL_LOG = HERE / "docs" / "soil_log.csv"


@functools.lru_cache(maxsize=2)
def soil_state(day: str) -> dict:
    """Per probe: today's 06:00 soil moisture, the peak of the last
    SOIL_DAYS mornings, the rise into it and whether the slope is still wet."""
    d = datetime.strptime(day, "%Y-%m-%d")
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=",".join(SOIL_PROBES), var_ids="SM_1_Avg",
                                  start_date=f"{d - timedelta(days=SOIL_DAYS + 3):%Y-%m-%d}T06:00:00-10:00",
                                  end_date=f"{d:%Y-%m-%d}T06:59:59-10:00", row_mode="json", limit=100000)
    x = pd.DataFrame([r for r in rows if r.get("value") is not None])
    out = {}
    if x.empty:
        return out
    x["t"] = pd.to_datetime(x.timestamp).dt.tz_convert(HST).dt.tz_localize(None)
    x["value"] = x.value.astype(float)
    x = x[x.t.dt.hour == 6]
    for sid, g in x.groupby("station_id"):
        s = g.groupby(g.t.dt.date).value.mean()
        if s.index[-1] != d.date():
            continue
        recent = s[s.index > (d - timedelta(days=SOIL_DAYS)).date()]
        pk = recent.idxmax()
        pre = s[(s.index < pk) & (s.index >= pk - timedelta(days=3))]
        rise = float(recent.max() - pre.min()) if len(pre) else 0.0
        below = float(recent.max() - s.iloc[-1])
        held = float(recent.max() - s[s.index >= pk].min()) <= SOIL_NEAR_PEAK
        out[SOIL_PROBES.get(sid, sid)] = {"sm": round(float(s.iloc[-1]), 3), "peak": round(float(recent.max()), 3),
                                          "peak_day": f"{pk:%Y-%m-%d}", "rise": round(rise, 3),
                                          "below": round(below, 3),
                                          "wet": rise >= SOIL_SOAK and held and below <= SOIL_NEAR_PEAK}
    return out


def soil_wet(now: datetime) -> bool:
    try:
        return any(p["wet"] for p in soil_state(f"{now:%Y-%m-%d}").values())
    except Exception:
        return False


def log_soil(now: datetime) -> None:
    """One row per probe per day, the first build after 07:00."""
    if now.hour < 7:
        return
    day = f"{now:%Y-%m-%d}"
    if SOIL_LOG.exists() and f"\n{day}," in "\n" + SOIL_LOG.read_text(encoding="utf-8"):
        return
    st = soil_state(day)
    if not st:
        return
    new = not SOIL_LOG.exists()
    with SOIL_LOG.open("a", encoding="utf-8") as f:
        if new:
            f.write("date,probe,sm_06,peak,peak_day,rise,below_peak,wet\n")
        for name, p in st.items():
            f.write(f"{day},{name},{p['sm']},{p['peak']},{p['peak_day']},{p['rise']},{p['below']},{int(p['wet'])}\n")


# A north-side push (Sam, 2026-11-01: "A head's up about such a switch on the
# today tile could be useful. but not enough confidence at this point" --
# "log it"). 11-01: the offshore forecast turned NE around noon (day-ahead
# ~2 h late), Red Hill went NNE 13 mph at 10:30 and Kula Ag NE at 12:00 with
# its dewpoint falling 3.5 F, lifting the base above launch. One row a day,
# the first build after 15:00 (Red Hill's 6 hours then reach back to 09:00),
# to learn how often a forecast turn comes with a real push, and how often not.
PUSH_LOG = HERE / "docs" / "north_push_log.csv"
PUSH_HOURS = (8, 15)
PUSH_FC_NE = 60                  # offshore forecast at or north of this: "turned NE"
PUSH_SECTOR = (345, 75)          # N through ENE at a station
PUSH_RED_HILL_MPH = 8
PUSH_KULA_AG_MPH = 5


# The valley (isthmus) flow, logged for Sam's hypothesis (11-16): when the
# isthmus trade flow is MARGINAL (light/variable, not north through to
# Maalaea), hot moist valley air pools and the Kula upslope pulls it round the
# Kealia corner -> afternoon base drop. 11-15 valley N 17-22 mph, base held;
# 11-16 light/variable 3-7 mph to 11:00, then the flow arrived at Veterans Hwy
# and Kihei from the WEST with dew 70-71 and the base fell 6,100 -> 4,000.
# "If it holds there could have been a warning as early as 1100." Logging only;
# nothing on the page. api.weather.gov keeps the MECO stations ~7 days, so each
# run after 16:00 fills any missing day still in reach. Kihei (Mesonet "Lipoa",
# Lipoa Pkwy) comes from HCDP.
VALLEY_LOG = HERE / "docs" / "valley_log.csv"
VALLEY_NWS = (("106HE", "Mokulele Hwy"), ("005HE", "Maalaea"), ("125HE", "Lower Maalaea Rd"),
              ("053HE", "Veterans Hwy"), ("044HE", "MECO Naalaea Rd"))
VALLEY_HCDP = (("0121", "Kihei Lipoa"),)
VALLEY_HOURS = (8, 16)
VALLEY_BACK_DAYS = 6


def _hourly(rows: list) -> list:
    """rows (hour, temp_f, dew_f, dir, mph) -> one row per hour: means, vector-mean direction."""
    out = []
    df = pd.DataFrame(rows, columns=["hour", "temp_f", "dew_f", "dir", "mph"])
    for h, g in df.groupby("hour"):
        w = g.dropna(subset=["dir", "mph"])
        d = None
        if len(w):
            u = (w.mph * np.sin(np.radians(w.dir))).mean()
            v = (w.mph * np.cos(np.radians(w.dir))).mean()
            d = round(float(np.degrees(np.arctan2(u, v)) % 360)) if (u or v) else None
        out.append((int(h), round(g.temp_f.mean(), 1) if g.temp_f.notna().any() else None,
                    round(g.dew_f.mean(), 1) if g.dew_f.notna().any() else None,
                    d, round(g.mph.mean(), 1) if g.mph.notna().any() else None, len(g)))
    return out


def _valley_nws(sid: str, day: str) -> list:
    r = requests.get(f"https://api.weather.gov/stations/{sid}/observations", headers=cv.HEAD, timeout=45,
                     params={"start": f"{day}T{VALLEY_HOURS[0]:02d}:00:00-10:00",
                             "end": f"{day}T{VALLEY_HOURS[1]:02d}:59:00-10:00"})
    r.raise_for_status()
    rows = []
    for f in r.json().get("features", []):
        p = f["properties"]
        g = lambda k: (p.get(k) or {}).get("value")
        t, td, d, sp = g("temperature"), g("dewpoint"), g("windDirection"), g("windSpeed")
        rows.append((pd.Timestamp(p["timestamp"]).tz_convert(HST).hour,
                     None if t is None else t * 9 / 5 + 32, None if td is None else td * 9 / 5 + 32,
                     d, None if sp is None else sp / 1.609344))
    return rows


def _valley_hcdp(hid: str, day: str) -> list:
    got = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids=hid,
                      var_ids="Tair_1_Avg,RH_1_Avg,WS_1_Avg,WDrs_1_Avg", row_mode="json", limit=100000,
                      start_date=f"{day}T{VALLEY_HOURS[0]:02d}:00:00-10:00",
                      end_date=f"{day}T{VALLEY_HOURS[1]:02d}:59:00-10:00")
    by = {}
    for r in got:
        if r.get("value") is not None:
            by.setdefault(r["timestamp"], {})[r["variable"]] = float(r["value"])
    rows = []
    for ts, v in by.items():
        tc, rh = v.get("Tair_1_Avg"), v.get("RH_1_Avg")
        rows.append((pd.Timestamp(ts).tz_convert(HST).hour,
                     None if tc is None else tc * 9 / 5 + 32,
                     dewpoint_c(tc, rh) * 9 / 5 + 32 if tc is not None and rh and 0 < rh <= 100 else None,
                     v.get("WDrs_1_Avg"), None if v.get("WS_1_Avg") is None else v["WS_1_Avg"] * 2.23694))
    return rows


def log_valley(now: datetime) -> None:
    if now.hour < 16:
        return
    have = set()
    if VALLEY_LOG.exists():
        have = set(pd.read_csv(VALLEY_LOG, dtype={"date": str}, usecols=["date"]).date)
    days = [f"{now - timedelta(days=k):%Y-%m-%d}" for k in range(VALLEY_BACK_DAYS, -1, -1)]
    new = []
    for day in [d for d in days if d not in have]:
        for sid, name in VALLEY_NWS:
            try:
                rows = _valley_nws(sid, day)
            except Exception:
                continue
            new += [(day, h, name, *r) for h, *r in _hourly(rows)]
        for hid, name in VALLEY_HCDP:
            try:
                rows = _valley_hcdp(hid, day)
            except Exception:
                continue
            new += [(day, h, name, *r) for h, *r in _hourly(rows)]
    if not new:
        return
    df = pd.DataFrame(new, columns=["date", "hour", "station", "temp_f", "dew_f", "dir", "mph", "n"])
    if VALLEY_LOG.exists():
        df = pd.concat([pd.read_csv(VALLEY_LOG, dtype={"date": str}), df])
    df.sort_values(["date", "station", "hour"]).to_csv(VALLEY_LOG, index=False)


def log_north_push(obs: pd.DataFrame, now: datetime) -> None:
    if now.hour < 15:
        return
    day = f"{now:%Y-%m-%d}"
    if PUSH_LOG.exists() and f"\n{day}," in "\n" + PUSH_LOG.read_text(encoding="utf-8"):
        return
    lat, lon = 21.05, -156.12            # convergence.MARINE_GRID's point
    h = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": lat, "longitude": lon, "timezone": "Pacific/Honolulu", "start_date": day, "end_date": day,
        "hourly": "wind_direction_10m_previous_day1,wind_direction_10m"}).json()["hourly"]
    f = pd.DataFrame({"hour": pd.to_datetime(h["time"]).hour, "ahead": h["wind_direction_10m_previous_day1"],
                      "latest": h["wind_direction_10m"]})
    f = f[f.hour.between(*PUSH_HOURS)]
    # Directions past north (300-360) count as north of NE, and are unwrapped for the minimum.
    unwrap = lambda d: d - 360 if d >= 300 else d
    first_ne = lambda s: next((f"{hr:02d}:00" for hr, d in zip(f.hour, s) if d is not None and unwrap(d) <= PUSH_FC_NE), "")
    least = lambda s: f"{min(unwrap(d) for d in s if d is not None) % 360:.0f}"
    north = lambda d: d >= PUSH_SECTOR[0] or d <= PUSH_SECTOR[1]
    rh = safely(read_kekoa)
    rh_first = ""
    if rh is not None and len(rh):
        hit = rh[(rh.observed.dt.hour.between(*PUSH_HOURS)) & rh.wind_dir.map(north)
                 & (rh.wind_mph >= PUSH_RED_HILL_MPH)].sort_values("observed")
        rh_first = f"{hit.observed.iloc[0]:%H:%M}" if len(hit) else ""
        rh_from = f"{rh.observed.min():%H:%M}"
    else:
        rh_from = ""
    ka = obs[(obs.station_id == "001HI") & obs.observed.dt.hour.between(*PUSH_HOURS)].dropna(subset=["wind_dir"])
    ka = ka.sort_values("observed")
    ok = ka.wind_dir.map(north) & (ka.wind_mph >= PUSH_KULA_AG_MPH)
    hit = ka[ok & ok.shift(-1, fill_value=False)]          # two readings running, not a gust
    ka_first = f"{hit.observed.iloc[0]:%H:%M}" if len(hit) else ""
    td = lambda a, b: ka[ka.observed.dt.hour.between(a, b)].dew_f.mean()
    drop = td(10, 11) - td(13, 14)
    new = not PUSH_LOG.exists()
    with PUSH_LOG.open("a", encoding="utf-8") as fh:
        if new:
            fh.write("date,fc_ahead_min_dir,fc_ahead_first_ne,fc_latest_min_dir,fc_latest_first_ne,"
                     "red_hill_first_north,red_hill_from,kula_ag_first_north,kula_ag_dew_drop_f\n")
        fh.write(f"{day},{least(f.ahead)},{first_ne(f.ahead)},{least(f.latest)},{first_ne(f.latest)},"
                 f"{rh_first},{rh_from},{ka_first},{'' if pd.isna(drop) else f'{drop:.1f}'}\n")


def wet_cause(now: datetime) -> str | None:
    """'rain for two days' or 'rain yesterday' when the slope is soaked (10 mm
    in 48 h at a lower gauge), 'the rain earlier in the week' when the rain is
    older but the soil probes say the slope is still wet, else None (Sam,
    10-31: describe it that way and "fix all references to dew"). Two days:
    2 mm or more in each 24 h."""
    try:
        last = _rain_total(f"{now:%Y-%m-%dT%H}", 24) or 0.0
        both = _rain_total(f"{now:%Y-%m-%dT%H}", SOAKED_HOURS) or 0.0
    except Exception:
        return "the rain earlier in the week" if soil_wet(now) else None
    if both < SOAKED_MM:
        return "the rain earlier in the week" if soil_wet(now) else None
    return "rain for two days" if last >= 2 and both - last >= 2 else "rain yesterday"


def rained(now: datetime) -> bool:
    """Did the lower slope's gauges catch rain in the last 12 hours?"""
    try:
        mm = _recent_rain(f"{now:%Y-%m-%dT%H}")
    except Exception:
        return False
    return mm is not None and mm[0] >= RAIN_WET_MM and mm[1] >= RAIN_HOUR_MM - 0.01


def overnight_line(now: datetime) -> str | None:
    if not 4 <= now.hour < 12:
        return None
    got = night_signals(now.date())
    if not got or got["rnet"] <= NIGHT_DECK_RNET:
        return None
    if got["rh"] >= NIGHT_WET_RH:
        return "The slope stayed saturated under cloud overnight: expect a wet, slow start and a lower base."
    return "Cloud held over the slope overnight: expect a lower base."


def _first_two(s: pd.Series):
    for a, b in zip(s.index[:-1], s.index[1:]):
        if s[a] and s[b]:
            return a
    return None


def sundown(now: datetime):
    """When the clear-sky sun at Kula fell below 10 W/m2 this evening, or None
    while it is still up. The page's own clock for dark: on 2026-10-15 the
    Mesonet timed out, net radiation never arrived, and at 18:37 the page
    still said the upslope was ending (Sam: "It's dark out")."""
    ts = pd.date_range(now.replace(hour=15, minute=0, second=0, microsecond=0), now, freq="5min")
    if len(ts) == 0:
        return None
    cs = np.asarray(mesonet.clear_sky(ts))
    if cs[-1] >= 10:
        return None
    return ts[np.argmax(cs < 10)].tz_localize(None)


def evening_state(obs: pd.DataFrame, rnet: pd.Series | None):
    """("ending" | "over" | "drain", since) once the slope stops heating.

    Net radiation is the signal (29 days, 9/14-10/12): it falls below
    50 W/m2 about 17:15, within 15 minutes of the upslope weakening, and
    turns negative about 17:45 every day, +-15 min; drainage follows about
    1 h 45 min later and varies far more. From 15:00 only, so a thick deck
    at midday is not read as the evening. Drainage itself, and the old
    wind rule when net radiation is missing, come from evening_flow().
    """
    wind = evening_flow(obs)
    if wind and wind[0] == "drain":
        return wind
    if rnet is None or rnet.empty:
        return ("ending", wind[1]) if wind else None
    # Half-hour means (Sam), stamped at the half hour's start. Back-tested on
    # Oct 2025 - Oct 2026: below 100 W/m2 the wind weakened a median 45 min
    # later; the upslope ran on for an hour after only 5% of the time.
    r = rnet.rolling(2).mean().shift(-1).dropna()
    r = r[r.index.hour >= 15]
    over = r.index[(r < 0).values]
    if len(over):
        return "over", over[0]
    # A cloud can do the same for half an hour and the sun bring the upslope
    # back (2026-10-14: 15:00-15:45 under 100, calm at Kula Ag, then 210 W/m2
    # and SSW 5 mph by 16:15), so "ending" holds only while it stays low and
    # dates from the last time it was still above.
    if len(r) and r.iloc[-1] < 100:
        above = r.index[(r >= 100).values]
        low = r[r.index > above[-1]] if len(above) else r
        return "ending", low.index[0]
    return None


def evening_flow(obs: pd.DataFrame):
    """After 14:00: ("cusp", since) or ("drain", since) once the upslope gives way.

    The evening mirror of upslope_since, at Kula Ag, where Sam watches it.
    Kula Ag's afternoon upslope is itself SSW (203-217 deg at 3-6 mph on
    10-03, 10-05, 10-11), so direction alone cannot see the end. The cusp
    is the wind dying to about 2 mph and backing below 200 deg (17:30-18:30
    on those days); drainage from the east follows within half an hour.
    Needs two quarter hours in a row out of the upslope, so one lull does
    not end the day.
    """
    ka = obs[(obs.station_id == "001HI")].dropna(subset=["wind_dir", "wind_mph"]).copy()
    ka = ka[ka.observed.dt.hour >= 12]
    if ka.empty:
        return None
    ka["t"] = ka.observed.dt.floor("15min")
    r = np.radians(ka.wind_dir)
    ka["u"], ka["v"] = ka.wind_mph * np.sin(r), ka.wind_mph * np.cos(r)
    g = ka.groupby("t").agg(u=("u", "mean"), v=("v", "mean"), mph=("wind_mph", "mean"))
    g["d"] = np.degrees(np.arctan2(g.u, g.v)) % 360
    # The same weak wind means more as the day runs down (Sam: include time
    # of day): a lull at 14:00, the end of the upslope by 17:00.
    def floor_mph(t):
        return 2.5 if t.hour < 16 else 3.5 if t.hour < 17 else 4.5

    phase = pd.Series({t: "drain" if 70 <= x.d <= 160 else
                       "up" if FIT_UP_FROM <= x.d <= 320 and x.mph > floor_mph(t) else "mix"
                       for t, x in g.iterrows()})
    if len(phase) < 2 or phase.index[-1].hour < 14 or "up" not in phase.values:
        return None
    # From 16:00, the first two quarter hours in a row out of the upslope end
    # it for the day; a later gust does not bring it back (it flickered back
    # on 10-11 and 10-12). Before 16:00 a weak spell is only a lull.
    since = None
    for a, b in zip(phase.index[:-1], phase.index[1:]):
        if a.hour >= 16 and phase[a] != "up" and phase[b] != "up" and (phase[:a] == "up").any():
            since = a
            break
    if since is None:
        return None
    drains = phase[(phase.index >= since) & (phase == "drain")]
    if phase.iloc[-1] == "drain" and len(drains):
        return "drain", drains.index[0]
    return "cusp", since


def sun_ladder(now: datetime) -> list[tuple[str, int, float | None]]:
    """Share of clear-sky sun over the 60 minutes up to the newest reading,
    per station, top down.

    Not the last clock hour (Sam, 2026-10-15): at :52 that was 12:00-13:00,
    up to two hours old. The Mesonet runs about 15 minutes behind, so the
    window ends at its newest reading rather than now. RAWS reports by the
    hour only, so Kula 1 and Kamehamenui keep their latest whole hour.
    Mesonet and RAWS each fail on their own; a HCDP connect timeout at
    14:23 on 2026-10-12 used to blank the whole ladder, RAWS included.
    """
    now_l = now.replace(tzinfo=None, second=0, microsecond=0)
    got_m = []
    try:
        got_m = _retrying(sampler.read_mesonet_sun)(now_l - timedelta(minutes=100), now_l)
    except Exception as e:
        PROBLEMS.append(f"Mesonet sun: {type(e).__name__}: {e}")
    stamps = [t for t, st, _ in got_m if st.name == "Kula Ag"] or [t for t, _, _ in got_m]
    end = max(stamps) if stamps else now_l
    start = end - timedelta(hours=1)
    rows: dict[str, list] = {}
    for obs_t, st, w in got_m:
        if start < obs_t <= end:
            rows.setdefault(st.id, []).append((obs_t, w))
    for st in (s for s in sampler.STATIONS if s.raws):
        try:
            got = _retrying(sampler.read_raws_sun)(st.raws, now_l.date(), now_l.date())
        except Exception as e:
            PROBLEMS.append(f"RAWS sun {st.raws}: {type(e).__name__}: {e}")
            continue
        done = [(t, w) for t, w in got if t <= now_l]      # hour-ending stamps
        if done:
            t, w = max(done)
            rows.setdefault(st.id, []).append((t - timedelta(minutes=30), w))
    ladder = []
    for st in sampler.STATIONS:
        if st.id not in rows or st.id in ("019HI",):
            continue
        ts = pd.DatetimeIndex([t for t, _ in rows[st.id]]).tz_localize(HST)
        clear = mesonet.clear_sky(ts).sum()
        share = sum(w for _, w in rows[st.id]) / clear if clear > 50 else None
        ladder.append((st.name, int(st.elev_ft), share))
    return sorted(ladder, key=lambda x: -x[1]), start


# The last good ladder, reused for up to two hours when both sources fail.
# The heading names the hour it covers, so an old one shows as old.
LADDER_FILE = HERE / "docs" / "ladder.json"
LADDER_MAX_AGE = timedelta(hours=2)


def ladder_or_last(now: datetime):
    got = safely(sun_ladder, now)
    # Good only with Kula Ag in it: RAWS alone answering made a two-station
    # ladder that replaced the full one at 14:54 on 2026-10-12.
    if got and any(name == "Kula Ag" and s is not None for name, _, s in got[0]):
        LADDER_FILE.write_text(json.dumps({"start": got[1].isoformat(), "ladder": got[0]}),
                               encoding="utf-8")
        return got
    try:
        saved = json.loads(LADDER_FILE.read_text(encoding="utf-8"))
        start = datetime.fromisoformat(saved["start"])
    except (OSError, ValueError, KeyError):
        return got
    if now.replace(tzinfo=None) - start > LADDER_MAX_AGE:
        return got
    PROBLEMS.append(f"sun ladder from {start:%H:%M} reused")
    return [tuple(r) for r in saved["ladder"]], start


# The line "flaps like a flag on the micro level" (Sam): one reading per
# station moved the bracket around from build to build. Each station's
# wind is averaged over its last hour instead.
LINE_SMOOTH = pd.Timedelta("60min")

# The FAA weather camera Sam watches, Kekoa (HNMA), has its own wind, temperature
# and humidity every 10 minutes ("advisory, not certified"; the last 6 hours
# only). It sits at Waihou Springs' latitude, in the ladder's widest gap: on
# 2026-10-14 it turned from SSW 13-19 mph to NNE-NE at 12:30-12:40 and stayed
# in the trades while the ladder still bracketed the line north of it. Ladder
# and map only -- like Piiholo it is often in trade air, so it stays out of
# the cloudbase and the upslope clock.
KEKOA = ("HNMA", "Red Hill", 20.79729, 2819)   # FAA calls it Kekoa; Sam: "Red Hill"
KEKOA_LON = -156.31142
KEKOA_URL = "https://weathercams.faa.gov/api/summary"
# More rungs for the shear line (Sam), read from api.weather.gov like the
# coastal three: (id, name, lat, elev_ft, lon). Ladder and map only.
EXTRA_LADDER = [
    ("015HE", "MECO Makawao Ave", 20.83766, 1595, -156.32803),
    ("129HE", "MECO Pulehu Rd 2", 20.82525, 647, -156.39461),
    ("003HE", "MECO Kula 2", 20.82302, 2320, -156.30763),
    ("094HE", "MECO Olinda Rd", 20.80301, 4021, -156.27382),
]
KEKOA_PAGE = "https://weathercams.faa.gov/cameras/state/HI/cameraSite/931/summary"


@functools.cache
def kekoa_site() -> dict:
    # The API answers 401 without the camera page as the referrer.
    r = requests.get(KEKOA_URL, params={"siteId": 931},
                     headers={**cv.HEAD, "Referer": KEKOA_PAGE}, timeout=30)
    r.raise_for_status()
    return (r.json().get("payload") or {}).get("site", {})


@functools.cache
def read_kekoa() -> pd.DataFrame:
    rows = []
    for o in kekoa_site().get("advisoryWeather") or []:
        if o.get("windDirDegrees") is None or o.get("windSpeedKnots") is None:
            continue
        rows.append({"observed": pd.Timestamp(o["observationDateTime"]).tz_convert(HST).tz_localize(None),
                     "wind_dir": float(o["windDirDegrees"]),
                     "wind_mph": float(o["windSpeedKnots"]) * 1.15078})
    return pd.DataFrame(rows)


# Cloud on the ridge from the Kekoa South camera (Sam, 2026-10-22: "now that
# the cam knows where the ridge is, it can see morning clouds there ... The
# point being P1"). The ridgeline is found on the camera's clear-day image
# (tools/kekoa_skyline.json); each frame counts cloud-coloured pixels (bright,
# grey-white) in a band from 30 px above to 50 px below it, which leaves out
# the foreground grass and high cloud in open sky. On the archived mornings
# 10-18..22 it saw cloud on the ridge from 08:25 (10-18), 10:23 (10-20), 10:10
# (10-21) and 08:44 (10-22). Logged only for now.
#
# For P1 the cloud must sit BEHIND the crest: "score ridge clouds as those with
# the silhouette of the ridge on them" (Sam, 2026-10-22) -- cloud just above
# the crest with the ridge under it still dark. Kula's own cumulus forms in
# front and hides the ridgeline (10-20 10:32). And only frames up to 08:00,
# "before any Kula clouds form"; the sunrise glow reads as cloud for ~45 min
# after sunrise, so the morning check starts 50 min after it.
KEKOA_SOUTH = 13417
RIDGE_FILE = HERE / "docs" / "ridge_cloud_log.json"
RIDGE_CLOUD = 0.06            # share of the band that is cloud (first clouds); 0.06 matched
                              # Sam's first-cumulus calls within 8-17 min on 10-20/21/22 (0.05 took
                              # 10-20's altocumulus at 09:40; 0.10 ran up to 27 min late)
RIDGE_BEHIND = 0.10           # share of columns with cloud behind the crest (P1)
# Sky-relative check (Sam, 12-15: "Fix Kekoa"). The pale dawn sky above the
# crest and the afternoon haze under the December sun pass the cloud mask: on
# cloudless 12-15 the page said "Cumulus in view since 07:58" (dawn sky, 23%
# at window open) and the afternoon crept to 6-11%. When Kekoa's base reader
# sees the slope clear in that frame, crest cloud must also be 25 levels
# brighter than the sky 60-110 rows above it. Not when the slope is hidden or
# grey (11-27 front morning: the sky above was the same cloud). Archive check
# 11-26..12-15: 12-15 no call (was 13:29 on the archived afternoon), 11-26
# +9 min, 12-12 +8 min, 11-27/11-28/12-13/12-14 unchanged.
RIDGE_SKY_MARGIN = 25
# The camera's own base, logged beside derived (Sam, 2026-10-23: "implement
# option 2" -- derived ran 730 ft under his blind calls on a high day while
# the camera was within ~120 ft). Numbers only, nothing on the page, no images
# kept: the record a derived correction will be fitted on once there are a
# couple of weeks of varied days. tools/cambase.py reads the frame: the
# cloud edge, then under a grey sky the slope against the clear-day picture
# (tools/kekoa_clearday.jpg; Sam: "keep a clear day image").
CAMERA_BASE_LOG = HERE / "docs" / "camera_base.csv"
RIDGE_WINDOW_MIN = 50         # the check runs this long (Sam, 2026-10-22: "use the 50
                              # minute window" -- moves with sunrise, so winter keeps one)


@functools.cache
def _kekoa_skyline():
    sky = {int(k): v for k, v in json.loads((HERE / "tools" / "kekoa_skyline.json").read_text()).items()}
    xs = np.arange(300, 1301, 5)
    return xs, np.interp(xs, sorted(sky), [sky[k] for k in sorted(sky)]).astype(int)


def _cloud_mask(jpeg: bytes):
    from PIL import Image
    import io
    a = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=float)
    sat = (a.max(axis=2) - a.min(axis=2)) / np.maximum(a.max(axis=2), 1)
    return (a.mean(axis=2) > 165) & (sat < 0.18)


def ridge_fraction(jpeg: bytes) -> float:
    cl = _cloud_mask(jpeg)
    xs, sk = _kekoa_skyline()
    n = t = 0
    for x, s in zip(xs, sk):
        c = cl[s - 30:s + 50, x]
        n, t = n + int(c.sum()), t + c.size
    return n / t


def ridge_fraction_rel(jpeg: bytes) -> float:
    """ridge_fraction counting only cloud RIDGE_SKY_MARGIN brighter than the sky above it."""
    from PIL import Image
    import io
    a = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=float)
    m = a.mean(axis=2)
    sat = (a.max(axis=2) - a.min(axis=2)) / np.maximum(a.max(axis=2), 1)
    cl = (m > 165) & (sat < 0.18)
    xs, sk = _kekoa_skyline()
    n = t = 0
    for x, s in zip(xs, sk):
        ref = float(np.median(m[max(s - 110, 0):max(s - 60, 1), x]))
        c = cl[s - 30:s + 50, x] & (m[s - 30:s + 50, x] >= ref + RIDGE_SKY_MARGIN)
        n, t = n + int(c.sum()), t + c.size
    return n / t


def ridge_behind(jpeg: bytes) -> float:
    """Share of columns with cloud just above the crest and the ridge under
    it still dark: cloud behind the ridge, its silhouette showing."""
    cl = _cloud_mask(jpeg)
    xs, sk = _kekoa_skyline()
    hits = sum(1 for x, s in zip(xs, sk)
               if cl[s - 30:s - 2, x].mean() >= 0.3 and cl[s + 2:s + 14, x].mean() < 0.2)
    return hits / len(xs)


def morning_start(day) -> str:
    """50 minutes after the clear-sky sun at Kula passes 10 W/m2."""
    ts = pd.date_range(pd.Timestamp(f"{day} 05:30").tz_localize(HST), periods=48, freq="5min")
    cs = np.asarray(mesonet.clear_sky(ts))
    return f"{ts[int(np.argmax(cs >= 10))] + pd.Timedelta(minutes=50):%H:%M}"


def camera_sees_cloud(now: datetime) -> bool:
    """True once the Kekoa camera has called first cloud on the ridge today."""
    log = json.loads(RIDGE_FILE.read_text(encoding="utf-8"))
    return log.get("date") == f"{now:%Y-%m-%d}" and bool(log.get("first_cloud"))


def log_ridge(now: datetime) -> None:
    """Read every Kekoa South frame in the feed not yet logged today."""
    today = f"{now:%Y-%m-%d}"
    try:
        log = json.loads(RIDGE_FILE.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    if log.get("date") != today:
        log = {"date": today, "points": {}, "behind": {}}
    log.setdefault("behind", {})
    log.setdefault("rel", {})
    cam = next(c for c in kekoa_site().get("cameras", []) if c.get("cameraId") == KEKOA_SOUTH)
    for im in cam.get("currentImages") or []:
        t = pd.Timestamp(im["imageDatetime"]).tz_convert(HST)
        hm = f"{t:%H:%M}"
        if f"{t:%Y-%m-%d}" != today or hm in log["points"] or not ("06:30" <= hm <= "18:30"):
            continue
        r = requests.get(im["imageUri"], timeout=60)
        r.raise_for_status()
        log["points"][hm] = round(ridge_fraction(r.content), 3)
        log["behind"][hm] = round(ridge_behind(r.content), 3)
        log["rel"][hm] = round(ridge_fraction_rel(r.content), 3)
        if "07:00" <= hm <= "17:30":
            safely(log_camera_base, today, hm, r.content)
    start = morning_start(now.date())
    cr = safely(camera_rows, today)
    why = dict(zip(cr.time, cr.why.fillna(""))) if cr is not None and len(cr) else {}
    cloud = lambda k, v: v >= RIDGE_CLOUD and (why.get(k) != "slope clear"
                                               or log["rel"].get(k, v) >= RIDGE_CLOUD)
    pts = sorted((k, cloud(k, v)) for k, v in log["points"].items() if k >= start)
    first = next((a[0] for a, b in zip(pts, pts[1:]) if a[1] and b[1]), None)
    log["first_cloud"] = first
    end = f"{pd.Timestamp(f'{now.date()} {start}') + pd.Timedelta(minutes=RIDGE_WINDOW_MIN):%H:%M}"
    early = {k: v for k, v in log["behind"].items() if start <= k <= end}
    log["morning_window"] = [start, end]
    log["morning_ridge_cloud"] = (any(v >= RIDGE_BEHIND for v in early.values()) if early else None)
    RIDGE_FILE.write_text(json.dumps(log, sort_keys=True), encoding="utf-8")


@functools.cache
def _cam_heights():
    sys.path.insert(0, str(HERE / "tools"))
    import cambase
    return cambase.load_heights()


def log_camera_base(day: str, hm: str, jpeg: bytes) -> None:
    from PIL import Image
    import io, csv
    heights = _cam_heights()
    import cambase
    im = Image.open(io.BytesIO(jpeg))
    rgb = np.asarray(im.convert("RGB"), dtype=float)
    base, spread, why = cambase.camera_base(rgb, heights, np.asarray(im.convert("L"), float))
    new = not CAMERA_BASE_LOG.exists()
    with CAMERA_BASE_LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "time", "camera_ft", "spread_ft", "why", "derived_ft"])
        w.writerow([day, hm, base if base is not None else "", spread if spread is not None else "", why, ""])


def fill_camera_derived(now: datetime) -> None:
    """Today's camera rows get the chart's derived point within 8 minutes."""
    if not CAMERA_BASE_LOG.exists():
        return
    c = pd.read_csv(CAMERA_BASE_LOG, dtype=str, keep_default_na=False)
    dl = json.loads(DERIVED_LOG.read_text(encoding="utf-8"))
    if dl.get("date") != f"{now:%Y-%m-%d}" or not dl.get("points"):
        return
    pts = {int(k): v[0] for k, v in dl["points"].items()}
    todo = (c.date == dl["date"]) & (c.derived_ft == "")
    for i in c.index[todo]:
        m = int(c.at[i, "time"][:2]) * 60 + int(c.at[i, "time"][3:])
        k = min(pts, key=lambda p: abs(p - m))
        if abs(k - m) <= 8:
            c.at[i, "derived_ft"] = f"{pts[k]:.0f}"
    c.to_csv(CAMERA_BASE_LOG, index=False)


def _ladder_readings(sid: str, since: datetime) -> pd.DataFrame:
    """One ladder station's wind since a time, from api.weather.gov."""
    r = requests.get(f"https://api.weather.gov/stations/{sid}/observations",
                     params={"start": since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                     headers=cv.HEAD, timeout=45)
    r.raise_for_status()
    rows = []
    for f in r.json().get("features", []):
        p = f["properties"]
        d, s = p["windDirection"]["value"], p["windSpeed"]["value"]
        if d is None:
            continue
        rows.append({"observed": pd.Timestamp(p["timestamp"]).tz_convert(HST).tz_localize(None),
                     "wind_dir": float(d), "wind_mph": (s or 0) * 0.621371})
    return pd.DataFrame(rows)


def smoothed_ladder(obs: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Each ladder station's vector-mean wind over the last hour.

    The page's own readings (HCDP and api.weather.gov, already fetched) for
    the stations it has; api.weather.gov for the coastal three it does not.
    """
    since = now - LINE_SMOOTH
    cut = since.replace(tzinfo=None)
    rows = []
    for sid, name, lat, elev in cv.LADDER + [KEKOA] + [e[:4] for e in EXTRA_LADDER]:
        have = (obs[(obs.station_id == sid) & obs.wind_dir.notna()]
                [["observed", "wind_dir", "wind_mph"]] if len(obs) else pd.DataFrame())
        if sid == KEKOA[0]:
            have = safely(read_kekoa)
            if have is None:
                continue
        elif have.empty:
            try:
                have = _retrying(_ladder_readings)(sid, since)
            except Exception:
                continue
        if have.empty:
            continue
        cadence, overdue = _schedule(have.observed, now)
        recent = have[have.observed >= cut]
        if recent.empty:
            # No reading in the hour: use up to three hours rather than drop
            # the rung. Piiholo missing once let the bracket jump from the
            # Haiku coast to Omaopio (12:00 on 2026-10-14).
            recent = have[have.observed >= cut - timedelta(hours=2)]
        have = recent
        if have.empty:
            continue
        d = cv.mean_direction(have.wind_dir)
        rows.append({"station": sid, "name": name, "lat": lat, "elev_ft": elev,
                     "observed_local": have.observed.max(), "wind_dir": d,
                     "wind_mph": float(have.wind_mph.mean()), "side": cv._side(d),
                     "n": len(have), "cadence_min": cadence, "overdue": overdue})
    return pd.DataFrame(rows)


# Each station's own schedule (Sam, 2026-10-30: "Use station schedule"; the
# NWS metadata carries none): its reporting interval from the gaps between its
# recent readings -- Mesonet 5 min, MECO 10, the RAWS hourly (Waihou Springs
# at :26). A station is overdue only when it has missed reports: its newest
# reading older than two intervals plus SCHEDULE_RELAY for the relay
# (api.weather.gov runs ~30-50 min behind; 45 allowed). An hourly station's 60-minute-old
# reading is on schedule, not stale.
SCHEDULE_RELAY = pd.Timedelta("45min")


def _schedule(times: pd.Series, now: datetime) -> tuple[float, bool]:
    t = pd.Series(sorted(set(times))).tail(13)
    gaps = t.diff().dropna()
    cadence = gaps.median() if len(gaps) >= 2 else pd.Timedelta("60min")
    cadence = min(max(cadence, pd.Timedelta("1min")), pd.Timedelta("3h"))
    overdue = pd.Timestamp(now.replace(tzinfo=None)) - t.iloc[-1] > 2 * cadence + SCHEDULE_RELAY
    return round(cadence.total_seconds() / 60, 1), bool(overdue)


# Off (Sam, 2026-10-21, "Stale-stations, let's see what happens"): it sat a
# station out of 62% of updates over the week to 10-21. Back on 10-30 judged
# by each station's own schedule (_schedule): only a rung that has missed its
# reports sits out.
STALE_RUNGS_SIT_OUT = True
# Paia under this is no trade reading for paia_check; Honolua stands in.
PAIA_MIN_MPH = 4.0


def best_split(lad: pd.DataFrame) -> dict:
    """The line where the most ladder stations agree: trades north of it,
    upslope south of it. Shear readings count for neither side.

    convergence.position() stops at the first non-trade station walking
    south, so one coastal station on a local southwest wind (Hamakuapoko Rd,
    afternoon of 2026-10-14) put the line "north of Makawao" while the trades
    reached Piiholo and Pulehu (Sam: "Contradiction").
    """
    f = lad.sort_values("lat", ascending=False).reset_index(drop=True)
    # A rung whose newest reading lags the ladder's typical one by 30 min or
    # more sits out (Sam, option 2): at 17:07 on 2026-10-16 Lower Kimo Dr's
    # 16:10 trades and a lone stale Waihou reading outvoted Red Hill's fresh
    # upslope and put the line at Omaopio. Measured from the median, not the
    # freshest: api.weather.gov runs ~50 min behind the Mesonet and FAA, so
    # "45 min behind the freshest" would have dropped most MECO and coast rungs.
    dropped = 0
    if STALE_RUNGS_SIT_OUT and len(f) >= 4 and "overdue" in f:
        keep = ~f.overdue.astype(bool)
        dropped = int((~keep).sum())
        f = f[keep].reset_index(drop=True)
    if len(f) < 2:
        return {"found": False, "why": "too few ladder stations reporting"}
    side = f.side.tolist()
    # A shear reading counts half a vote for the side its direction is
    # nearer (Sam, 2026-10-17): Pulehu Rd 2 NNE 17 and Olinda Rd N 10 sat just
    # outside the trades sector, counted for nothing, and with Makawao Ave and
    # Kula 2 missing a tie sent the line 2.5 mi north of Red Hill, where the
    # webcam had it. Gaps: 330-20 splits at 355, 140-180 at 160.
    def lean(d):
        if d is None or pd.isna(d):
            return None
        d = d % 360
        if d >= 330 or d < 20:
            return "trades" if (d >= 355 or d < 20) else "upslope"
        if 140 < d < 180:
            return "trades" if d < 160 else "upslope"
        return None
    leans = [lean(d) if sd == "shear" else None for d, sd in zip(f.wind_dir, side)]
    best, k_best = -1, None
    for k in range(1, len(f)):
        score = (side[:k].count("trades") + side[k:].count("upslope")
                 + 0.5 * leans[:k].count("trades") + 0.5 * leans[k:].count("upslope"))
        if score > best:
            best, k_best = score, k
    if "trades" not in side[:k_best] or "upslope" not in side[k_best:]:
        return {"found": False, "why": f"no transition in the ladder; all stations read {sorted(set(side))}"}
    north, south = f.loc[k_best - 1], f.loc[k_best]
    return {"found": True, "north_lat": north.lat, "south_lat": south.lat,
            "north_of": north["name"], "south_of": south["name"],
            "landmarks": [m for m, lat in cv.LANDMARKS if south.lat <= lat <= north.lat],
            "in_shear": south.side == "shear",
            "span_miles": abs(north.lat - south.lat) * cv.MILES_PER_DEG,
            "as_of": f.observed_local.max(), "dropped": dropped}


LINE_SILENT_WARN = 6
# Where the traced line meets Kula Highway (Pukalani-Omaopio-Waiakoa run
# close to this longitude).
KULA_HWY_LON = -156.333


# A trade day first (Sam, 2026-10-27, after the line was drawn between
# Pukalani and Paia on a day of light southerlies: "the problem seems to be
# with defining trades. Today was not a trade day"; "If it's less than 8 knots
# land/sea breezes will dominate anyway"). The marine grid off the north coast
# -- the gradient wind, as convergence.trade_direction() reads it -- for this
# hour: in the trade sector at 8 kt or more, or no line. (Until 2026-11-01
# this comment also called Pāʻia's ENE 17 that morning a sea breeze; that was
# my inference, never Sam's. Until the same date the grid point was off
# Oahu, not Maui -- see convergence.MARINE_GRID.)
TRADE_DAY_MIN_KT = 8
KMH_PER_KT = 1.852


def marine_now(now: datetime):
    """(direction deg, speed kt) on the marine grid for this hour, or None."""
    grid = requests.get(cv.MARINE_GRID, headers=cv.HEAD, timeout=60).json()["properties"]
    hour = pd.Timestamp(now).tz_convert("Pacific/Honolulu").floor("h")

    def at(name):
        for v in grid[name]["values"]:
            start, duration = v["validTime"].split("/")
            begin = pd.Timestamp(start).tz_convert("Pacific/Honolulu")
            if begin <= hour < begin + pd.Timedelta(hours=cv._hours(duration)):
                return v["value"]
        return None
    d, kmh = at("windDirection"), at("windSpeed")
    return None if d is None or kmh is None else (float(d), float(kmh) / KMH_PER_KT)


# The map fit (Sam, 2026-10-31: "When I view the current station map I can
# instantly see where the shear should be. perhaps the rules I gave you
# (driving south) are not the best approach"). Every straight line across the
# slope within LINE_EW_MAX_DEG of east-west is scored on the whole map:
# trades north of it and upslope south count for it, the reverse against,
# each station weighted by its speed (capped at FIT_CAP_MPH, so calm counts
# for ~nothing); a reading in neither sector ("other directions should not be
# disregarded") counts FIT_OTHER when within FIT_ZONE_MI of the line -- where
# the flows meet. The best line is the call; no line without FIT_MIN_T of
# trades on the slope north of it (the coast alone is not enough) and
# FIT_MIN_U of upslope south of it. Blind tests against Sam's drawn lines
# (review/2026-10-31_sheartest, _sheartest2): batch 2, unseen, median miss at
# Kula Hwy 0.29 mi vs 0.48 for the trace + ladder, 13 of 16 within 0.5 mi vs 9
# of 15; 10-27's 4-6 mi misses gone. Olinda and Waihou kept (dropping them
# doubled the median miss).
FIT_CAP_MPH = 10.0
FIT_OTHER = 0.5
FIT_ZONE_MI = 0.5
FIT_MIN_T = 0.5
FIT_MIN_U = 1.0
FIT_TOP_FT = 4500
FIT_SOUTH_LAT = 20.70
FIT_L0 = np.arange(20.74, 20.9001, 0.0005)           # the line's latitude at Kula Highway
FIT_K = (np.tan(np.radians(np.arange(-45, 46, 5)))     # within LINE_EW_MAX_DEG of east-west
         * math.cos(math.radians(20.8)))            # latitude per degree of longitude
FIT_WEST_LON, FIT_EAST_LON = -156.39, -156.28       # the line's drawn ends (Sam's lines span these)
COAST_TRADES = ("Paia", "Hamakuapoko Rd", "Peahi Rd")
# No cross-check against Paia through the convergence formula (075 at
# Pukalani, 0.8 mi per 10 deg): against Sam's 40 drawn lines it ran 2.4 mi
# north on average (median miss 2.5 mi; the fit 0.34) and silenced most good
# calls. Re-anchor it before using it as a check (10-31).


# "T" is flow from the north side, whatever drives it -- not only the trades
# (Sam, 2026-11-01: "Northy can occur and it will push the shear south";
# "It's not really trades though. Don't get trapped by the term"; 10-30,
# Pulehu Rd 2 "from 15 deg at 17 mph ... This is not a backwind"). The
# sector was 20-160, which let Pulehu at 015 count for
# nothing and drew the line north of it. 345-160 on the blind tests: median
# miss 0.35 / 0.28 mi against 0.43 / 0.29.
FIT_TRADE_FROM = 345
# Upslope from 161 everywhere on the page (line fit, end of the upslope, Pulehu
# in the sunlight average). Kula Ag's evening drainage came from 70-158 on all
# 52 evenings 09-10..11-09, so 161-184 is not the katabatic (Sam, 11-10:
# "katabatic breeze should be cool" -- it is, 36 of 52 onsets cooled >= 1 F).
# Upslope from 161 (Sam, 11-10: "Pulehu is showing backwind. Shear is
# misplaced"): Pulehu 170, MECO Kula 173, Naalaea 176 counted for nothing and
# the line tilted 43 deg to 20.781, south of Pulehu. 161-320 on the blind
# tests: median miss 0.26 / 0.30 mi against 0.31 / 0.35, nothing worse.
FIT_UP_FROM = 161


def _fit_class(d):
    d %= 360
    return "T" if d <= 160 or d >= FIT_TRADE_FROM else "U" if FIT_UP_FROM <= d <= 320 else "O"


def map_fit(rows: list) -> dict:
    use = [r for r in rows if r.get("dir") is not None and r.get("mph") is not None
           and r["lat"] >= FIT_SOUTH_LAT and (r.get("elev_ft") or 0) <= FIT_TOP_FT]
    if len(use) < 6:
        return {"found": False, "why": "too few stations reporting"}
    lat = np.array([r["lat"] for r in use]); lon = np.array([r["lon"] for r in use])
    w = np.array([min(r["mph"], FIT_CAP_MPH) / FIT_CAP_MPH for r in use])
    c = np.array([_fit_class(r["dir"]) for r in use])
    score = np.zeros((len(FIT_L0), len(FIT_K)))
    for j, k in enumerate(FIT_K):
        ll = FIT_L0[:, None] + k * (lon[None, :] - KULA_HWY_LON)
        north = lat[None, :] > ll
        v = (np.where(c == "T", np.where(north, w, -w), 0.0) + np.where(c == "U", np.where(north, -w, w), 0.0)
             + np.where((c == "O") & (np.abs(lat[None, :] - ll) * cv.MILES_PER_DEG <= FIT_ZONE_MI), FIT_OTHER * w, 0.0))
        score[:, j] = v.sum(axis=1)
    i, j = np.nonzero(score >= score.max() - 1e-9)
    l0, k = float(np.median(FIT_L0[i])), float(np.median(FIT_K[j]))
    at = lambda x: l0 + k * (x - KULA_HWY_LON)
    north = lat > at(lon)
    # The coast counts (Sam, 10-31, GOES and stations: a line Makawao-Kahului
    # with trades only at the coast; blind tests: lines missed 13 -> 3).
    north_t = float(w[(c == "T") & north].sum())
    up_s = float(w[(c == "U") & ~north].sum())
    if north_t < FIT_MIN_T:
        return {"found": False, "why": "no flow from the north side north of the upslope"}
    if up_s < FIT_MIN_U:
        return {"found": False, "why": "no upslope south of the north-side flow"}
    # The stations either side nearest the line, for the words.
    dist = lambda n: abs(lat[n] - at(lon[n]))
    tn = [n for n in range(len(use)) if c[n] == "T" and north[n]]
    us = [n for n in range(len(use)) if c[n] == "U" and not north[n]]
    return {"found": True, "lat": l0, "north_of": use[min(tn, key=dist)]["name"],
            "south_of": use[min(us, key=dist)]["name"], "score": round(float(score.max()), 2),
            "west_ll": [round(at(FIT_WEST_LON), 5), FIT_WEST_LON], "east_ll": [round(at(FIT_EAST_LON), 5), FIT_EAST_LON],
            "tilt": round(math.degrees(math.atan(k / math.cos(math.radians(20.8)))))}


# Which stations sit out of the line fit (Sam, 12-13: the line at 09:37 went
# south of Pukalani's backwind -- MECO Makawao Ave 242, Kula 2 209 -- pulled by
# Pulehu Rd 2's 08:50 SSE 148, drainage before the upslope; then the MECO feed
# went empty at 09:00 and the fit kept up-to-90-minute-old readings; "build
# it"). Out: a station that has missed its reports by its own schedule
# (_schedule, as the old ladder did), and a slope station whose latest wind is
# from before the upslope began -- drainage says nothing about the shear. The
# coast stations keep their readings (no upslope there). The map greys them.
def sit_out(rows: list, obs: pd.DataFrame, lad: pd.DataFrame, now: datetime) -> dict:
    up_start = (safely(upslope_since, obs) or (None, None))[0] if len(obs) else None
    od = dict(zip(lad.name, lad.overdue)) if len(lad) and "overdue" in lad else {}
    ids = {st.name: st.id for st in sampler.STATIONS + MAP_ONLY}
    out = {}
    for r in rows:
        if r.get("dir") is None or not r.get("at"):
            continue
        name = r["name"]
        overdue = od.get(name)
        if overdue is None and name in ids and len(obs):
            t = obs[obs.station_id == ids[name]].dropna(subset=["wind_mph"]).observed
            if len(t):
                overdue = _schedule(t, now)[1]
        if overdue:
            out[name] = f"its latest wind ({r['at']}) is overdue -- it has missed its recent reports"
        elif up_start is not None and name in ids and name not in COAST_POS:
            if pd.Timestamp(f"{now:%Y-%m-%d} {r['at']}") < up_start:
                out[name] = f"its latest wind ({r['at']}) is from before the upslope began ({up_start:%H:%M})"
    return out


def line_now(obs: pd.DataFrame, now: datetime):
    """The traced line (Sam, 2026-10-21: "build it"), as the page's bracket:
    where the anchor->origin line crosses Kula Highway. The ladder's best split
    stands in when the trace finds no line."""
    lad = smoothed_ladder(obs, now)
    if lad.empty:
        return None, lad
    rows = station_rows(obs, lad)
    out = safely(sit_out, rows, obs, lad, now) or {}
    rows = [dict(r, dir=None, mph=None) if r["name"] in out else r for r in rows]
    m = safely(marine_now, now)            # unreachable: judge from the stations, as before
    # The forecast vetoes a line only when the coast measures no trades either
    # (Sam, 10-23: "Don't use forecasts to establish current conditions";
    # 10-31: the grid said SSW 5 kt while Paia had 100 at 21 mph).
    coast = [r for r in rows if r["name"] in COAST_TRADES and r.get("dir") is not None and r.get("mph") is not None
             and _fit_class(r["dir"]) == "T" and r["mph"] >= TRADE_DAY_MIN_KT * 1.15078]
    if m is not None and not coast and (_fit_class(m[0]) != "T" or m[1] < TRADE_DAY_MIN_KT):
        return {"found": False, "no_call": True, "no_trades": True,
                "why": (f"No flow from the north: {cv.compass(m[0])} {m[1]:.0f} kt off the north coast (NWS marine forecast). "
                        "Sea breezes and upslope rule; no shear line.")}, lad
    # Paia is the check (Sam, 2026-11-01: "Paia should be effective as a shear
    # check"): reporting but not in the trades at TRADE_DAY_MIN_KT, no line,
    # whatever the forecast says. Paia silent: the forecast gate above stands.
    paia = next((r for r in rows if r["name"] == "Paia" and r.get("dir") is not None
                 and r.get("mph") is not None), None)
    if paia and (_fit_class(paia["dir"]) != "T" or paia["mph"] < TRADE_DAY_MIN_KT * 1.15078):
        return {"found": False, "no_call": True, "no_trades": True,
                "why": (f"No flow from the north at the coast: Paia {cv.compass(paia['dir'])} {paia['mph']:.0f} mph. "
                        "Sea breezes and upslope rule; no shear line.")}, lad
    # How many corridor stations are silent (Sam, 2026-10-22: "Lots of stations
    # not reporting today. Wreaked havoc with locating the shear" -- every
    # station via api.weather.gov stopped at 03:20).
    corridor = [r for r in rows if r["lat"] >= TRACE_SOUTH_LAT and (r.get("elev_ft") or 0) <= CORRIDOR_TOP_FT]
    silent = [r["name"] for r in corridor if r.get("dir") is None]
    note = (f"{len(silent)} of {len(corridor)} stations not reporting or out of date"
            if len(silent) >= LINE_SILENT_WARN else None)
    # The old trace and ladder, logged beside the fit for comparison (Sam, 10-31).
    tr = safely(trace_line, rows, m[0] if m is not None else None) or {}
    old_lad = best_split(lad)
    old = {"trace": [tr.get("origin"), tr.get("anchor")] if tr.get("found") else None,
           "ladder": [str(old_lad["north_of"]), str(old_lad["south_of"])] if old_lad.get("found") else None}
    f = safely(map_fit, rows) or {"found": False, "why": "the fit failed"}
    if not f.get("found"):
        return {"found": False, "why": f["why"], "silent_note": note, "old": old}, lad
    lat = f["lat"]
    got = {"found": True, "north_lat": lat, "south_lat": lat, "north_of": f["north_of"], "south_of": f["south_of"],
           "traced": True, "fit": f, "trace": {"anchor_ll": f["west_ll"], "origin_ll": f["east_ll"]},
           "words": fit_words(lat, f["west_ll"], f["east_ll"]),
           "landmarks": [], "in_shear": False, "span_miles": 0.0,
           "as_of": lad.observed_local.max(), "dropped": 0, "old": old}
    if note:
        got = line_sane(got, lat, lad)
    got["silent_note"] = note
    return paia_check(got, lad, rows), lad


# A line traced more than this far off east-west is a no call (Sam, 10-23),
# always on. Good days traced 1-30 deg (10-21); the outage day 10-22 gave
# 34-87. 45, not 35 (Sam, "do both"): the angle is the anchor-origin chord,
# so station layout, the line's west-end bend and a real tilt under northerly
# trades or a moving line all add to it.
LINE_EW_MAX_DEG = 45
# South of Kula Ag "possible, but requires a strong north component to the
# trades" (Sam, 10-23). A backstop only: checked when the silent-station note
# is up (Sam: "Sanity check only applies with a lack of Kula data"). The convergence fit (0.8 mi per 10 deg, 75 deg at
# Pukalani) only reaches Kula Ag near 10 deg; 30 (NNE) is the start value.
KULA_AG_LAT = 20.7579
LINE_SOUTH_MAX_DIR = 30


def trades_north_of(lad: pd.DataFrame, lat: float):
    """Measured trade direction north of the line: Paia when it reports,
    else the mean of the ladder's trade stations north of it; None if none.
    Measured, not the marine forecast (Sam, 10-23: "Don't use forecasts to
    establish current conditions" -- on 10-23 the grid said 230 at 3 mph
    while Paia read 52)."""
    north = lad[(lad.lat > lat) & (lad.side == "trades")].dropna(subset=["wind_dir"])
    if north.empty:
        return None, None
    paia = north[north.name == "Paia"]
    if len(paia):
        return float(paia.wind_dir.iloc[0]), "Paia"
    return float(cv.mean_direction(north.wind_dir)), ", ".join(north.name)


# The sanity check's trades: Honolua, the Mesonet station near Lipoa Point on
# West Maui's windward coast (Sam, 10-23: "use Honolua instead of Molokai";
# before that PHMK -- Kahului "is the throat of the venturi so tends north").
# The HCDP Mesonet the page already reads, so it is up when api.weather.gov
# is not. Speed-weighted mean of its last hour; None if stale or calm.
TRADE_CHECK = ("0133", "Honolua")
TRADE_CHECK_MAX_AGE = timedelta(minutes=90)
TRADE_CHECK_CALM_MS = 0.5


@functools.cache
def honolua_trades():
    now = datetime.now(timezone.utc)
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=TRADE_CHECK[0], var_ids="WDrs_1_Avg,WSrs_1_Avg",
                                  start_date=f"{now - timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}",
                                  row_mode="json", limit=1000)
    d = pd.DataFrame([r for r in rows if r.get("value") is not None])
    if d.empty:
        return None
    w = d.pivot_table(index="timestamp", columns="variable", values="value", aggfunc="first").dropna()
    if w.empty or now - pd.Timestamp(w.index.max()).to_pydatetime() > TRADE_CHECK_MAX_AGE:
        return None
    w = w.astype(float)
    if w.WSrs_1_Avg.mean() < TRADE_CHECK_CALM_MS:
        return None
    rad = np.deg2rad(w.WDrs_1_Avg)
    u, v = (w.WSrs_1_Avg * np.sin(rad)).sum(), (w.WSrs_1_Avg * np.cos(rad)).sum()
    return float(np.rad2deg(np.arctan2(u, v)) % 360)


# Kula outranks Paia when it is definite (Sam, 2026-11-02: at 09:37-09:52 the
# check cancelled a Naalae line with Red Hill NE 21-24 mph, Lower Kimo 17,
# Olinda and Pulehu Rd 2 NNE 11-22 just north of it and upslope south, while
# Paia read ENE 068: "If I were driving from Pukalani to Waipoli road the
# telltales along the road would have told me the shear was near Naalae. The
# velocity at Red Hill, strong indication"). This many stations within
# PAIA_DEFER_MI north of the line, in north-side flow at PAIA_DEFER_MPH or more,
# and Paia is not asked.
PAIA_DEFER_N = 2
PAIA_DEFER_MI = 2.0
PAIA_DEFER_MPH = 10


def kula_definite(got: dict, rows: list) -> bool:
    f = got.get("fit") or {}
    (wl, wlon), (el, elon) = f.get("west_ll") or (None, None), f.get("east_ll") or (None, None)
    if wl is None:
        return False
    line = lambda lon: wl + (el - wl) * (lon - wlon) / (elon - wlon)
    near = [r for r in rows if r.get("dir") is not None and r.get("mph") is not None and r.get("lon") is not None
            and 0 < (r["lat"] - line(r["lon"])) * cv.MILES_PER_DEG <= PAIA_DEFER_MI
            and _fit_class(r["dir"]) == "T" and r["mph"] >= PAIA_DEFER_MPH]
    return len(near) >= PAIA_DEFER_N


def paia_check(got: dict, lad: pd.DataFrame, rows: list | None = None) -> dict:
    """A line at Naalae Road or further south takes trades with a north
    component; Paia from east of LINE_SOUTH_MAX_DIR says it is well north of
    there (Sam, 2026-10-31: "Paia reading should be an indication that the
    Naalae call is problematic"). Always on, unlike line_sane. Honolua stands
    in when Paia is out or calm. Not asked when Kula is definite."""
    if not got.get("found") or got["north_lat"] > NOT_FLYABLE_LAT:
        return got
    if rows and kula_definite(got, rows):
        return got
    paia = lad[(lad.name == "Paia") & lad.wind_dir.notna()] if len(lad) else lad
    if len(paia) and paia.wind_mph.iloc[0] >= PAIA_MIN_MPH:
        d, where = float(paia.wind_dir.iloc[0]), "Paia"
    else:
        d, where = safely(honolua_trades), TRADE_CHECK[1]
    if d is None or d <= LINE_SOUTH_MAX_DIR or d >= 330:
        return got
    return {"found": False, "no_call": True, "silent_note": got.get("silent_note"),
            "why": (f"the stations put it at Naalae Road or further south, which takes wind from "
                    f"the north; {where}'s wind from {d:03.0f}° puts it well north of there")}


def line_sane(got: dict, lat: float, lad: pd.DataFrame) -> dict:
    """No call south of Kula Ag unless the trades come from the north."""
    if lat >= KULA_AG_LAT:
        return got
    d = safely(honolua_trades)
    where = TRADE_CHECK[1]
    if d is None:
        d, where = trades_north_of(lad, lat)
    if d is not None and d <= LINE_SOUTH_MAX_DIR:
        return got
    seen = (f"the wind at {where} is from {d:.0f}°" if d is not None
            else "no station north of it has flow from the north side")
    return {"found": False, "no_call": True,
            "why": f"the stations put it south of Kula Ag, which takes wind from the north; {seen}"}


# -- forecast ------------------------------------------------------------------

# Front outlook (Sam, 11-24: "both sites, front days only"). The front day
# comes from the NWS hourly grid off Paia (HFO 215,127), by the same rule as
# Makapuʻu's page: the midday wind swings into the north sector (290-030) at
# 15 mph+ after a day that wasn't, within 4 days. (The week's daily offshore
# direction can't tell the pre-frontal westerly from the post-frontal
# northwesterly: 292 vs 297 deg on 11-25/26.)
MAUI_GRID = "https://api.weather.gov/gridpoints/HFO/215,127"
# Past fronts (history, 7 clear ones Oct-Apr 2024-26): the front day's midday
# base ran about 850 ft under the month's usual with ~40% sun; the day after
# about 150 ft under; by the third day back to normal.
FRONT_SECTOR = (290, 30)


def maui_front(now: datetime):
    """(front date, swing hour, compass) from the Maui grid, or (None, None, None)."""
    import makapuu
    grid = makapuu.grid_hours(MAUI_GRID)
    front, swing = makapuu.front_day(grid, now)
    return front, swing, (cv.compass(grid[swing]["dir"]) if swing else None)


def front_outlook(week: pd.DataFrame | None, now: datetime, mf=None) -> str:
    if week is None or not len(week) or not mf or mf[0] is None:
        return ""
    front, swing, comp = mf
    days = [now.date() + timedelta(days=k) for k in range(0, 5)]
    out = [f"A cold front: the wind swings to the {comp} from about {swing:%a} {swing:%H}:00 (NWS grid off Paia)."
           if swing else "A cold front in the forecast."]
    d, last = now.date() + timedelta(days=1), min(front + timedelta(days=2), days[-1])
    while d <= last:
        if d in week.index:
            r = week.loc[d]
            lt = r["shear_location"]
            line = ("no shear line" if lt is None or pd.isna(lt) else
                    line_at(dict(cv.LANDMARKS)[lt]) if lt in dict(cv.LANDMARKS) else f"near {lt}")
            th_w = strength_word(r["thermal"]).lower()
            if d == front:
                bit = f"{d:%a} (front day): base usually well under the usual and cloudier; thermals {th_w}"
            elif d == front + timedelta(days=1):
                bit = f"{d:%a} (day after): base usually back near the usual; {line}; thermals {th_w}"
            else:
                bit = f"{d:%a}: {line}; thermals {th_w}"
            out.append(bit + ".")
        d += timedelta(days=1)
    return " ".join(out)


def outlook() -> pd.DataFrame:
    return cv.soaring()


def base_by_hour() -> dict:
    """Forecast cloudbase at fixed hours, 11:00 and 14:00, by day, adjusted.

    soaring() reports the base at each day's strongest hour, which moved
    between 11:00 and 14:00 across one week -- not comparable day to day,
    and it hid afternoon drops of up to 1,500 ft. 11:00 is about when
    Kula's base peaks; 14:00 shows how far it comes down.
    """
    out = {}
    for day, part in cv.slope_parcel().groupby("day"):
        got = th.assess(part, RELEASE_FT)
        out[day] = tuple(round(got.loc[h, "lcl_ft"] + FORECAST_BASE_LOW_FT, -2)
                         if h in got.index else None for h in (11, 14))
    return out


def am_pm(pair) -> str:
    if not pair or pair[0] is None:
        return "--"
    am, pm = pair
    return ft(am) if pm is None or pm == am else f"{ft(am)} → {ft(pm)}"


# Summit cloud pushed over Kula (Sam, 2026-10-15; site lore: "early clouds on
# the summit mean a short day in Kula"). On 10-15 trade moisture lifted up the
# windward slope came over the ridge on an easterly and shaded Kula from
# 15:00. The forecast column is Kahului's free air, which cannot show the
# slope's own lifting, so the test is orographic: would the 6,000-8,500 ft
# trade-layer air condense before an 8,500 ft crest (LCL = z + 410 ft per C of
# spread), with an easterly >= 5 kt at 8,000-10,000 ft and no inversion below
# 10,000 ft to hold the tops under the ridge. RRFS 18Z, 2026-08-14..10-15:
# flagged 13 of 63 afternoons and caught 4 of the 5 measured intrusions
# (Summit moist on an easterly, Kula Ag's sun halving), so "possible" only.
SUMMIT_CREST_FT = 8500
SUMMIT_EAST_KT = 5
# The forecast day's summit-cloud call, for Sam's session-start reminder to
# check the webcam while its short loop still holds the morning
# (KulaModel/.claude/hooks/session_alert.py reads it from the live site).
# One day only, overwritten each build: "If I catch the note, great. If
# not, next time" (Sam) -- no history kept.
ALERTS_FILE = HERE / "docs" / "alerts.json"


def log_alert(day, push, now: datetime) -> None:
    ALERTS_FILE.write_text(json.dumps({f"{day}": {"summit_push_from": push,
                                                  "updated": f"{now:%Y-%m-%d %H:%M}"}}),
                           encoding="utf-8")


def summit_push(path, day) -> int | None:
    """First hour, 12:00-16:00 HST on day, when the RRFS column says summit
    cloud could be pushed over Kula; None if it never does."""
    prof = sd.profiles(path)
    for h in (12, 13, 14, 15, 16):
        key = (pd.Timestamp(day) + pd.Timedelta(hours=h + 10)).tz_localize("UTC")
        if key not in prof:
            continue
        q = prof[key]
        lay = q[(q.height_ft >= 6000) & (q.height_ft <= 8500)]
        ridge = q[(q.height_ft >= 8000) & (q.height_ft <= 10000)]
        if lay.empty or ridge.empty:
            continue
        lcl = (lay.height_ft + 410 * (lay.temp_c - lay.dewpoint_c)).min()
        east = (ridge.wind_kt * np.sin(np.radians(ridge.wind_dir))).mean()
        if lcl <= SUMMIT_CREST_FT and east >= SUMMIT_EAST_KT and not sd.inversion(q):
            return h
    return None


# The Ceiling line's sounding: NAM, then RRFS once NAM retires (check.py does
# the same). Against Hilo and Lihue balloons (Jan-Oct 2026, 14:00 HST) NAM put
# the trade inversion within ~75-280 ft and RRFS ~200-315 ft (20 afternoons),
# where GFS was 560-1,700 ft too low and often missed it; GFS stays for sun.
def cap_model(now: datetime) -> str:
    utc = now.astimezone(timezone.utc).replace(tzinfo=None)
    return "NAM" if utc < sd.RETIRED["NAM"] else "RRFS"


# The day's measured rating sends Kula Ag's 10:00-14:00 air up through the
# model's air aloft. It was re-rated every build after the day ended against
# the newest run, and by evening the newest run starts after 14:00 HST: the
# word flipped or went blank, and the night's last build won (found 11-14:
# eight days blanked, 11-07 Flat > Light > blank, 11-12 Light > Moderate).
# The day is rated against the run current at midday: that day's 18Z (08:00
# HST), else its 12Z, from the archive; else the live run if it began by
# 10:00 HST that day. None when there is none -- the scorecard then keeps
# what it had.
def midday_run(day):
    model = "NAM" if pd.Timestamp(f"{day} 18:00") < sd.RETIRED["NAM"] else "RRFS"
    for c in (18, 12):
        try:
            return sd.fetch(model, cycle=c, day=pd.Timestamp(f"{day}"))
        except Exception:
            pass
    try:
        live = sd.fetch(model)
        t = sd.run_time(live).tz_convert("UTC").tz_localize(None)
        if pd.Timestamp(f"{day} 06:00") <= t <= pd.Timestamp(f"{day} 20:00"):
            return live
    except Exception:
        pass
    return None


def inversion_on(day, path, model):
    found = []
    for h in ("11:00", "14:00"):
        try:
            inv = sd.inversion(sd.at(pd.Timestamp(f"{day} {h}"), path=path, model=model), floor_ft=4000)
            found.append(None if inv is None else {k: float(v) for k, v in inv.items()})
        except Exception:
            found.append(None)
    return found


# The forecasts change on model cycles a few times a day, not every 15
# minutes. Refetching them each build only added chances for a timeout, and
# one blanked every forecast cloudbase at 13:31 on 2026-10-12. So they are
# refreshed hourly, saved beside the page, and reused when a fetch fails.
FORECAST_FILE = HERE / "docs" / "forecast.json"
FORECAST_MAX_AGE = timedelta(minutes=60)


# The forecast thermal word, like Today's: thermal.py on Open-Meteo's
# forecast air for Kula Ag, through the NAM/RRFS sounding where its run
# reaches (~3.5 days) and GFS beyond. The air was warmed a fixed 3 F from
# 10-13 (autumn: it ran ~4 F cool; 30 days 9/14-10/13 same word 47%, raw
# leaned 0.7 category weak). By late November the cool bias was gone:
# backtest 11-11..12-07 (27 days) -- forecast air minus measured +0.1 F;
# +3 F right 10/27, bias +0.74 steps; +0 F right 17/27, +0.07 (12-07). Now
# self-adjusting (Sam, 12-07: "1 and 2"): the median of measured minus
# day-ahead forecast midday air (10-14 at Kula Ag) over the last 30 days,
# worked out once a day (docs/air_bias.json); 0 with under 15 days. The old
# notes say the bias flips warm in March-April; a 30-day median lags a
# season change by a couple of weeks.
FORECAST_AIR_WARM_F = 0.0
AIR_BIAS_FILE = HERE / "docs" / "air_bias.json"
AIR_BIAS_DAYS, AIR_BIAS_MIN, AIR_BIAS_CAP_F = 30, 15, 5.0


def air_warm(now: datetime) -> float:
    """Forecast-air correction, F (added to the forecast): last 30 days' median of measured
    minus day-ahead forecast, Kula Ag 10:00-14:00. Cached for the day."""
    try:
        got = json.loads(AIR_BIAS_FILE.read_text(encoding="utf-8"))
        if got.get("date") == f"{now:%Y-%m-%d}":
            return float(got["warm_f"])
    except (OSError, ValueError, KeyError):
        pass
    end = now.date() - timedelta(days=1)
    start = end - timedelta(days=AIR_BIAS_DAYS - 1)
    r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": cv.KULA_AG_LAT, "longitude": cv.KULA_AG_LON, "hourly": "temperature_2m_previous_day1",
        "timezone": "Pacific/Honolulu", "temperature_unit": "fahrenheit",
        "start_date": f"{start}", "end_date": f"{end}"}).json()["hourly"]
    f = pd.DataFrame({"t": pd.to_datetime(r["time"]), "v": r["temperature_2m_previous_day1"]}).dropna()
    f = f[f.t.dt.hour.between(10, 14)]
    fc = f.groupby(f.t.dt.date).v.mean()
    rows = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids="0119", var_ids="Tair_1_Avg",
                       start_date=f"{start}T00:00:00-10:00", end_date=f"{end + timedelta(days=1)}T00:00:00-10:00",
                       row_mode="json", limit=200000)
    m = pd.DataFrame([{"t": pd.Timestamp(x["timestamp"]).tz_convert(HST), "v": float(x["value"])}
                      for x in rows if x.get("value") is not None])
    m = m[m.t.dt.hour.between(10, 14)]
    ob = m.groupby(m.t.dt.date).v.mean() * 9 / 5 + 32
    diff = (ob - fc).dropna()
    raw = round(float(diff.median()), 1) if len(diff) else None
    warm = (round(float(np.clip(raw, -AIR_BIAS_CAP_F, AIR_BIAS_CAP_F)), 1)
            if len(diff) >= AIR_BIAS_MIN and abs(raw) >= 0.5 else 0.0)        # under 0.5 F: leave the air alone
    AIR_BIAS_FILE.write_text(json.dumps({"date": f"{now:%Y-%m-%d}", "warm_f": warm, "median_f": raw, "days": len(diff),
                                         "from": f"{start}", "to": f"{end}",
                                         "made": f"{now:%Y-%m-%d %H:%M}"}), encoding="utf-8")
    return warm


def air_note() -> str:
    w = FORECAST_AIR_WARM_F
    if abs(w) < 0.5:
        return "uncorrected: it has matched Kula Ag's measured air over the last 30 days"
    return (f"{w:+.1f} F, the last 30 days' gap between forecast and measured air at Kula Ag")


def forecast_words(cap) -> dict:
    parcel = cv.slope_parcel()
    gfs = safely(sd.fetch, "GFS")
    out = {}
    for day, part in parcel.groupby("day"):
        part = part.assign(temp_f=part.temp_f + FORECAST_AIR_WARM_F)
        for path in (cap, gfs):
            if path is None:
                continue
            got = th.assess(part, RELEASE_FT, window=(10, 14), path=path)
            if not got.empty:
                out[day] = strength_word(th.describe(got.ti_c.mean()))
                break
    return out


def fresh_forecast(now: datetime, cap) -> dict:
    week = outlook()
    words = safely(forecast_words, cap) or {}
    week["thermal"] = [words.get(d, "--") for d in week.index]
    hours = base_by_hour()
    days = [now.date(), now.date() + timedelta(days=1)]
    return {
        "made": now.isoformat(),
        "week": [{"day": str(d), "dir_deg": None if pd.isna(r["dir_deg"]) else float(r["dir_deg"]),
                  "thermal": str(r["thermal"]),
                  "sun": None if pd.isna(r["sun"]) else float(r["sun"]),
                  "line": None if r["shear_location"] is None or pd.isna(r["shear_location"])
                  else str(r["shear_location"])}
                 for d, r in week.iterrows()],
        "hours": {str(d): list(v) for d, v in hours.items()},
        "inversions": {str(d): inversion_on(d, cap, cap_model(now)) if cap else [None, None] for d in days},
    }


def forecast(now: datetime, cap) -> dict | None:
    """Last saved forecast if under an hour old, else a fresh one, else the saved one."""
    saved = None
    try:
        saved = json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if saved and now - datetime.fromisoformat(saved["made"]) < FORECAST_MAX_AGE:
        return saved
    got = safely(fresh_forecast, now, cap)
    if got and got["week"] and any(v[0] is not None for v in got["hours"].values()):
        FORECAST_FILE.write_text(json.dumps(got), encoding="utf-8")
        return got
    return saved


def unpack(fc: dict | None, now: datetime):
    """Saved forecast back into the shapes the page code uses."""
    if not fc:
        return None, {}, [None, None], [None, None], None
    week = pd.DataFrame([{**w, "shear_location": w["line"]} for w in fc["week"]])
    week.index = pd.to_datetime(week.pop("day")).dt.date
    hours = {datetime.fromisoformat(d).date(): tuple(v) for d, v in fc["hours"].items()}
    inv = fc.get("inversions", {})
    return (week, hours, inv.get(str(now.date()), [None, None]),
            inv.get(str(now.date() + timedelta(days=1)), [None, None]),
            datetime.fromisoformat(fc["made"]))


# -- page ------------------------------------------------------------------------

def ft(x) -> str:
    return "--" if x is None or pd.isna(x) else f"{x:,.0f}"


def pct(x) -> str:
    return "--" if x is None or pd.isna(x) else f"{x:.0%}"


def chip(kind: str, text: str) -> str:
    return f'<span class="chip {kind}">{esc(text)}</span>'


def rating_chip(word):
    return {"Good": chip("good", "Good"), "OK": chip("fair", "OK"), "Nope": chip("warn", "Nope"),
            "Strong": chip("good", "Strong"), "Moderate": chip("good", "Moderate"),
            "Light": chip("fair", "Light"), "Flat": chip("warn", "Flat")}.get(word, "")


# Today's rating is thermal.py again (Sam, 2026-10-14: sunlight alone "too
# simplistic"): Kula Ag's measured air through the NAM / RRFS Kahului
# sounding -- the model Weather Guesser now uses -- in its words, with
# "Boom!" folded into Strong (it came too easily). Sunlight is the check
# that thermal.py lacks: under 55% of clear sky the slope isn't heating
# whatever the air says (9/30: overcast, warm air, thermal.py said Light).
def strength_word(verdict) -> str:
    return "Strong" if verdict == "Boom!" else str(verdict)


def day_chip(verdict, sun):
    if sun is not None and not pd.isna(sun) and sun < 0.55:
        return chip("warn", "Shaded")
    if verdict in ("Flat",):
        return chip("warn", "Weak")
    if verdict in GOOD_VERDICTS and (sun is None or pd.isna(sun) or sun >= 0.7):
        return chip("good", "Good")
    return chip("fair", "Fair")


# The station map (Sam, 2026-10-14: "for identification of stations referenced
# in the report(s)"). Each build writes every station's position and latest
# wind; the page draws them over Esri's topographic basemap with Leaflet.
COAST_POS = {"Paia": (20.9380, -156.3478), "Hamakuapoko Rd": (20.9200, -156.3410),
             "Peahi Rd": (20.9076, -156.2896)}
STATIONS_FILE = HERE / "docs" / "stations.json"


# The Details page (Sam, 2026-10-20 and 10-25): Weather Guesser's Thermal
# Conditions tab for Kula. The build writes docs/details.json once an hour --
# RRFS and GFS profiles (Kahului BUFKIT) for 08:00-16:00 today and tomorrow,
# the latest 00Z Hilo balloon ("For Kula use ITO RAOB"), and Kula Ag's surface
# air per hour -- and docs/details.html does thermal.py's arithmetic in the
# browser on whatever temperature the viewer dials in. No live fetches from
# the page (Sam: "No live fetch other than scheduled"). The dew point is not
# a choice, as in Weather Guesser: Kula Ag measured for hours gone, its
# forecast for hours ahead; none when Kula Ag is out.
DETAILS_FILE = HERE / "docs" / "details.json"
DETAILS_HOURS = range(8, 17)
DETAILS_TOP_FT = 20000
# Launch, for the chart: Peter Fay's takeoff on 2026-10-23, GPS 1,434 m (Sam,
# 10-25: "use Peter's launch elevation").
KULA_LAUNCH_FT = 4700
RAOB_URL = ("https://weather.uwyo.edu/wsgi/sounding?datetime={t:%Y-%m-%d %H}:00:00"
            "&id=91285&type=TEXT:CSV&src=BUFR")


def _levels(prof: pd.DataFrame) -> list:
    p = prof[prof.height_ft <= DETAILS_TOP_FT].sort_values("height_ft")
    return [[round(float(r.height_ft)), round(float(r.pres), 1), round(float(r.temp_c), 2),
             round(float(r.dewpoint_c), 2),
             None if pd.isna(getattr(r, "wind_dir", None)) else round(float(r.wind_dir)),
             None if pd.isna(getattr(r, "wind_kt", None)) else round(float(r.wind_kt))]
            for r in p.itertuples() if r.dewpoint_c > -100]


def hilo_raob(now: datetime):
    """The newest 00Z Hilo ascent: (UTC time, levels every 100 ft)."""
    day = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for back in range(3):
        t = day - timedelta(days=back)
        r = requests.get(RAOB_URL.format(t=t), timeout=60)
        if r.status_code != 200 or not r.text.startswith("time,"):
            continue
        from io import StringIO
        d = pd.read_csv(StringIO(r.text), skipinitialspace=True)
        d.columns = ["time", "lon", "lat", "pres", "z_m", "temp_c", "dewpoint_c", "ice", "rh", "rhi",
                     "w", "wind_dir", "wind_ms"][:len(d.columns)]
        d = d.dropna(subset=["z_m", "temp_c", "dewpoint_c"]).sort_values("z_m").drop_duplicates("z_m")
        if len(d) < 50:
            continue
        hts = np.arange(0, DETAILS_TOP_FT + 1, 100.0)
        z = d.z_m.to_numpy() * 3.28084
        prof = pd.DataFrame({"height_ft": hts,
                             **{c: np.interp(hts, z, d[c].to_numpy()) for c in ("pres", "temp_c", "dewpoint_c")},
                             "wind_dir": d.wind_dir.to_numpy()[np.clip(np.searchsorted(z, hts), 0, len(z) - 1)],
                             "wind_kt": np.interp(hts, z, d.wind_ms.to_numpy() * 1.94384)})
        return t, _levels(prof[hts <= z.max()])
    return None, []


CAMERA_HOURS_FILE = HERE / "docs" / "camera_hours.json"


def write_camera_hours(now: datetime) -> None:
    """Today's Kekoa camera base by hour, for the details page's Cloudbase
    (Sam, 10-31: "should be using the cam, when available"). Every build:
    details.json is rewritten only hourly."""
    c = camera_rows(f"{now:%Y-%m-%d}").dropna(subset=["camera_ft"])
    hours = {}
    for h, g in c.groupby(c.time.str[:2]):
        hours[f"{now:%Y-%m-%d}T{h}"] = {"ft": round(float(g.camera_ft.median()), -1), "n": len(g),
                                         "last": str(g.time.max())}
    CAMERA_HOURS_FILE.write_text(json.dumps({"made": now.isoformat(), "hours": hours}), encoding="utf-8")


def write_details(now: datetime, obs: pd.DataFrame) -> None:
    try:
        old = json.loads(DETAILS_FILE.read_text(encoding="utf-8"))
        if now - datetime.fromisoformat(old["made"]) < FORECAST_MAX_AGE:
            return
    except Exception:
        pass
    days = [now.date(), now.date() + timedelta(days=1)]
    wanted = [datetime.combine(d, datetime.min.time()).replace(hour=h, tzinfo=HST)
              for d in days for h in DETAILS_HOURS]
    out = {"made": now.isoformat(), "release_ft": RELEASE_FT, "launch_ft": KULA_LAUNCH_FT, "top_ft": 18000,
           "bands": [[None if lim == float("-inf") else lim, w] for lim, w in th.TI_BANDS], "sources": {}, "surface": {}}
    for model in ("RRFS", "GFS"):
        try:
            path = sd.fetch(model)
            got = sd.profiles(path, model)
        except Exception as e:
            PROBLEMS.append(f"details {model}: {type(e).__name__}: {e}")
            continue
        hours = {}
        for w in wanted:
            t = pd.Timestamp(w).tz_convert("UTC")
            near = min(got, key=lambda k: abs((k - t).total_seconds()))
            if abs((near - t).total_seconds()) <= 5400:
                hours[f"{w:%Y-%m-%dT%H}"] = _levels(got[near])
        out["sources"][model] = {"run": f"{sd.run_time(path):%Y-%m-%d %H}Z",
                                 "where": "Kahului (PHOG) BUFKIT", "hours": hours}
    t, lv = safely(hilo_raob, now) or (None, [])
    if lv:
        out["sources"]["RAOB"] = {"run": f"{t:%Y-%m-%d %H}Z", "where": "Hilo (ITO) balloon, 91285",
                                  "levels": lv}
    # Kula Ag's surface air per hour: measured where the hour is done, forecast after.
    ka = obs[obs.station_id == "001HI"].dropna(subset=["temp_f", "dew_f"]) if len(obs) else obs
    meas = ka.groupby(ka.observed.dt.floor("h"))[["temp_f", "dew_f"]].mean() if len(ka) else pd.DataFrame()
    yest = {}
    try:
        y0 = datetime.combine(now.date() - timedelta(days=1), datetime.min.time())
        for r in read_hcdp(y0).get("001HI", []):
            if r.observed.date() == y0.date() and r.observed.hour in DETAILS_HOURS:
                yest.setdefault(r.observed.hour, []).append(float(r.temp_f))
    except Exception as e:
        PROBLEMS.append(f"details yesterday: {type(e).__name__}")
    fc = safely(cv.slope_parcel)
    for w in wanted:
        key, row = f"{w:%Y-%m-%dT%H}", {}
        hour_t = pd.Timestamp(w.replace(tzinfo=None))
        if hour_t + pd.Timedelta("1h") <= pd.Timestamp(now.replace(tzinfo=None)) and hour_t in meas.index:
            m = meas.loc[hour_t]
            row = {"temp_f": round(float(m.temp_f), 1), "dew_f": round(float(m.dew_f), 1),
                   "from": "Kula Ag, measured"}
        elif fc is not None:
            f = fc[(fc.day == w.date()) & (fc.hour == w.hour)]
            if len(f):
                row = {"temp_f": round(float(f.temp_f.iloc[0]) + FORECAST_AIR_WARM_F, 1),
                       "dew_f": round(float(f.dewpoint_f.iloc[0]), 1),
                       "from": f"Kula Ag forecast (Open-Meteo, air {FORECAST_AIR_WARM_F:+.1f} F)"}
        if w.date() == now.date() and w.hour in yest:
            row["yesterday_f"] = round(float(np.mean(yest[w.hour])), 1)
        out["surface"][key] = row
    DETAILS_FILE.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


def write_station_map(obs: pd.DataFrame, lad: pd.DataFrame, now: datetime, pos=None, west=None,
                      sun=None) -> None:
    rows = station_rows(obs, lad, sun or {})
    for name, why in (safely(sit_out, rows, obs, lad, now) or {}).items():
        for r in rows:
            if r["name"] == name:
                r["sat_out"] = why
    for k in (safely(kahului_row, now), safely(harbor_row, now)):
        if k:
            rows.append(k)
    _write_map(rows, now, pos, west)


# Kahului on the map (Sam, 2026-10-31: "put Kahului on the map"), for its trade
# speed; "the direction will not be reliable" (the isthmus venturi turns it
# north), so it is drawn but never in the line fit. The latest METAR from
# aviationweather.gov: api.weather.gov's copy drops the wind from most reports
# (10-31; the METARs carry the "$" maintenance flag).
KAHULUI_LL = (20.8986, -156.4305, 54)
KAHULUI_MAX_AGE = timedelta(minutes=90)


# Kahului Harbor (NOS tide station 1615680, KLIH1), on the map only (Sam,
# 2026-10-31: "Add the harbor. Useful for SE conditions"): the onshore wind at
# the Kahului end of the line every 6 minutes, where the airport reports
# hourly. Last hour's mean. Its neighbour Kaehu (071HI) left off: light and
# sheltered, and its dew point is no use here (Sam).
HARBOR_LL = (20.895, -156.47667, 0)


def harbor_row(now: datetime) -> dict | None:
    got = _ladder_readings("KLIH1", now - timedelta(hours=1))
    if got.empty:
        return None
    return {"name": "Kahului Harbor", "lat": HARBOR_LL[0], "lon": HARBOR_LL[1], "elev_ft": HARBOR_LL[2],
            "dir": round(float(cv.mean_direction(got.wind_dir))), "mph": round(float(got.wind_mph.mean())),
            "at": f"{got.observed.max():%H:%M}"}


def kahului_row(now: datetime) -> dict | None:
    r = requests.get("https://aviationweather.gov/api/data/metar",
                     params={"ids": "PHOG", "format": "json", "hours": 2}, headers=cv.HEAD, timeout=20)
    r.raise_for_status()
    obs = [m for m in r.json() if isinstance(m.get("wspd"), (int, float))]
    if not obs:
        return None
    m = max(obs, key=lambda m: m["reportTime"])
    # obsTime is when it was observed (10:54); reportTime rounds to the hour.
    t = (pd.Timestamp(m["obsTime"], unit="s", tz="UTC") if isinstance(m.get("obsTime"), (int, float))
         else pd.Timestamp(m["reportTime"])).tz_convert(HST)
    if now - t.to_pydatetime() > KAHULUI_MAX_AGE:
        return None
    row = {"name": "Kahului", "lat": KAHULUI_LL[0], "lon": KAHULUI_LL[1], "elev_ft": KAHULUI_LL[2],
           "dir": m["wdir"] if isinstance(m.get("wdir"), (int, float)) else None,
           "mph": round(m["wspd"] * 1.15078), "at": f"{t:%H:%M}"}
    if isinstance(m.get("wgst"), (int, float)):
        row["gust"] = round(m["wgst"] * 1.15078)
    return row


def station_rows(obs: pd.DataFrame, lad: pd.DataFrame, sun: dict | None = None) -> list:
    """The map's stations. "at" is the latest WIND reading (the badge and the
    dropout log count by it); the rest is everything the station's latest
    reading carries, for the popup (Sam, 2026-10-25: "provide all data on
    station click")."""
    sun = sun or {}
    rows = []
    fresh = obs.observed.max() - pd.Timedelta("90min") if len(obs) else None
    for st in sampler.STATIONS + MAP_ONLY:
        o_all = obs[(obs.station_id == st.id)] if len(obs) else obs
        o_all = o_all[o_all.observed >= fresh] if len(o_all) else o_all
        o = o_all.dropna(subset=["wind_mph"]) if len(o_all) else o_all
        last = o.loc[o.observed.idxmax()] if len(o) else None
        air = o_all.loc[o_all.observed.idxmax()] if len(o_all) else None
        row = {"name": st.name, "lat": st.lat, "lon": st.lon, "elev_ft": int(st.elev_ft),
               "dir": None if last is None or pd.isna(last.wind_dir) else round(float(last.wind_dir)),
               "mph": None if last is None else round(float(last.wind_mph)),
               "at": None if last is None else f"{last.observed:%H:%M}"}
        if last is not None and not pd.isna(last.get("gust_mph")):
            row["gust"] = round(float(last.gust_mph))
        if air is not None:
            t, d = float(air.temp_f), float(air.dew_f)
            row.update({"temp_f": round(t, 1), "dew_f": round(d, 1),
                        "rh": round(100 * math.exp(17.625 * ((d - 32) / 1.8) / (243.04 + (d - 32) / 1.8)
                                                   - 17.625 * ((t - 32) / 1.8) / (243.04 + (t - 32) / 1.8))),
                        "lcl_ft": round(float(air.lcl_ft), -1), "air_at": f"{air.observed:%H:%M}",
                        "suspect": str(air.suspect or "")})
        if sun.get(st.name) is not None:
            row["sun"] = round(float(min(sun[st.name], 1.0)), 2)
        rows.append(row)
    for name, (lat, lon) in COAST_POS.items():
        r = lad[lad.name == name] if len(lad) else lad
        last = r.iloc[0] if len(r) else None
        rows.append({"name": name, "lat": lat, "lon": lon, "elev_ft": None,
                     "dir": None if last is None else round(float(last.wind_dir)),
                     "mph": None if last is None else round(float(last.wind_mph)),
                     "at": None if last is None else f"{last.observed_local:%H:%M}"})
    for sid, name, lat, elev, lon in EXTRA_LADDER:
        r = lad[lad.name == name] if len(lad) else lad
        last = r.iloc[0] if len(r) else None
        rows.append({"name": name, "lat": lat, "lon": lon, "elev_ft": elev,
                     "dir": None if last is None else round(float(last.wind_dir)),
                     "mph": None if last is None else round(float(last.wind_mph)),
                     "at": None if last is None else f"{last.observed_local:%H:%M}"})
    r = lad[lad.name == KEKOA[1]] if len(lad) else lad
    last = r.iloc[0] if len(r) else None
    rows.append({"name": KEKOA[1], "lat": KEKOA[2], "lon": KEKOA_LON, "elev_ft": KEKOA[3],
                 "dir": None if last is None else round(float(last.wind_dir)),
                 "mph": None if last is None else round(float(last.wind_mph)),
                 "at": None if last is None else f"{last.observed_local:%H:%M}"})
    return rows


# The traced line carries on up the slope from its origin until it meets the
# 5,000 ft contour (Sam, 2026-10-21: "Extend the origin to intersect the slope
# at 5000'"). Heights from Open-Meteo's elevation model, cached by the pair.
SLOPE_END_FT = 5000
SLOPE_END_FILE = HERE / "docs" / "slope_end.json"
SLOPE_END_MAX_M = 8000


def slope_end(a, o):
    key = f"{a[0]:.4f},{a[1]:.4f},{o[0]:.4f},{o[1]:.4f}"
    try:
        cache = json.loads(SLOPE_END_FILE.read_text(encoding="utf-8"))
    except Exception:
        cache = {}
    if key in cache:
        return cache[key]
    k = math.cos(math.radians(o[0]))
    dx, dy = (o[1] - a[1]) * k, o[0] - a[0]
    n = math.hypot(dx, dy)
    if n == 0:
        return None
    # Traps (Sam, 2026-10-21: "may be problematic under some conditions ...
    # there should at least be a trap if it can't be found"): the line has to
    # head up the mountain (east of the origin) and reach 5,000 ft within
    # SLOPE_END_MAX_M; otherwise no extension, and the map ends at the origin.
    if dx <= 0:
        PROBLEMS.append("shear line points away from the mountain; no 5,000 ft end")
        return None
    pts = [(o[0] + dy / n * d / 110540, o[1] + dx / n / k * d / 111320)
           for d in range(150, SLOPE_END_MAX_M + 1, 150)]
    r = requests.get("https://api.open-meteo.com/v1/elevation", timeout=30,
                     params={"latitude": ",".join(f"{p[0]:.5f}" for p in pts),
                             "longitude": ",".join(f"{p[1]:.5f}" for p in pts)})
    r.raise_for_status()
    els = r.json().get("elevation") or []
    if len(els) != len(pts):
        raise ValueError("elevation lookup came back short")       # not cached; next build retries
    end = next(([round(p[0], 5), round(p[1], 5)] for p, e in zip(pts, els)
                if e is not None and e * 3.281 >= SLOPE_END_FT), None)
    if end is None:
        PROBLEMS.append("shear line does not reach 5,000 ft within 8 km of its origin")
    cache[key] = end
    SLOPE_END_FILE.write_text(json.dumps(cache), encoding="utf-8")
    return end


def _write_map(rows: list, now: datetime, pos, west) -> None:
    # The shear line, drawn as a stylised stroke through the middle of the
    # bracket (Sam liked it with "a little artistic license"); none when the
    # page reports no line.
    line = None
    if pos and pos.get("found"):
        (_, nn), (_, sn) = _place(pos["north_lat"]), _place(pos["south_lat"])
        nn = COAST_STATION.get(pos["north_of"], nn)
        line = {"mid": (pos["north_lat"] + pos["south_lat"]) / 2,
                "label": "Shear line · " + (nn if nn == sn else f"{nn}–{sn}"),
                # Trade air at Pulehu (the west-slope alert): the line swings
                # south round the lower west slope, passing below Pulehu (Sam).
                # Always south of where the line would otherwise end: once the
                # line itself is south of Pulehu, "below Pulehu" bent it north.
                "west_lat": None,
                # The traced line's ends, for the map to draw it as traced.
                "a": pos["trace"]["anchor_ll"] if pos.get("traced") else None,
                "o": pos["trace"]["origin_ll"] if pos.get("traced") else None,
                "e": safely(slope_end, pos["trace"]["anchor_ll"], pos["trace"]["origin_ll"])
                     if pos.get("traced") else None}
        if west:
            west_end = line["mid"] - 0.006          # the template's plain west end
            line["west_lat"] = min(20.7953 - 0.005, west_end - 0.005)   # Sam: less bend
    STATIONS_FILE.write_text(json.dumps({"made": f"{now:%H:%M}", "built": f"{now:%Y-%m-%dT%H:%M}",
                                         "stations": rows, "line": line}),
                             encoding="utf-8")


# The traced line (Sam, 2026-10-21, "Shearline analysis needs work. New
# plan."): (1) walk the lowest band north to south to the first backwind --
# anything not in the trades, since in the shear the direction can read
# "other" -- the anchor; (2) the highest station above it still in the
# trades, the origin; (3) the line runs from anchor to origin, and odd
# readings near it are expected and help confirm it. Logged beside the
# ladder's bracket to compare, not on the page yet.
TRACE_LOG = HERE / "docs" / "line_trace_log.json"
LOW_BAND_FT = 2400           # coast to ~2,400 ft: Paia ... MECO Kula 2
CORRIDOR_TOP_FT = 4500       # Crater Rd; above it the summit stations sit over the trade layer
TRACE_NEAR_MI = 1.0
# Trades proper, for the origin and the stations near the line (Sam, 10-21:
# "Red Hill is not in the trades. 1. Note wind speed 2. Note direction is not
# trades" -- 119-132 deg at 7-8 mph -- then: "There is no minimum speed for
# trades, use a comparison to other 'true' trade reports. Same applies to
# direction. Remember, under the shear the wind can be variable."). The true
# trades are the low band north of the anchor; a station is in them when its
# direction is within TRACE_DIR_DEG of their median and its speed at least
# TRACE_SPEED_FRAC of theirs. The anchor's test stays any non-trade direction.
TRACE_DIR_DEG = 45
TRACE_SPEED_FRAC = 0.5


# The Kula side only: on 2026-10-22, with the MECO and coastal stations silent,
# the trace took Kahikinui and Upper Kahikinui (20.63-20.64 N, the south flank's
# own easterlies) as the origin.
TRACE_SOUTH_LAT = 20.69


# A light station may still be the origin when the line to it fits the ambient
# wind (Sam, 2026-10-30: Olinda Rd at 3 mph, under the shear, with a cloud
# street on the camera along Pulehu-Olinda; "Can ambient supercede the speed
# minimum"). The line's trade side is north, so the flow it implies comes from
# its bearing minus 90 deg; within TRACE_AMBIENT_DEG of the marine wind it fits.
TRACE_AMBIENT_DEG = 90


def _fits_ambient(a: dict, o: dict, ambient: float) -> bool:
    k = math.cos(math.radians(a["lat"]))
    bearing = math.degrees(math.atan2((o["lon"] - a["lon"]) * k, o["lat"] - a["lat"])) % 360
    return abs((bearing - 90 - ambient + 180) % 360 - 180) <= TRACE_AMBIENT_DEG


def trace_line(rows: list, ambient: float | None = None) -> dict:
    live = [r for r in rows if r.get("dir") is not None and r.get("mph") is not None
            and r["lat"] >= TRACE_SOUTH_LAT]
    trades = lambda r: cv._side(r["dir"]) == "trades"
    elev = lambda r: r["elev_ft"] or 0
    low = sorted((r for r in live if elev(r) <= LOW_BAND_FT), key=lambda r: -r["lat"])
    # A backwind is wind blowing back -- the upslope sector -- or light and
    # variable under the shear. A strong wind just north of the trade sector is
    # the trades veered (Sam, 2026-10-30: Pulehu Rd 2 "from 15 deg at 17 mph
    # ... This is not a backwind"; Paia 075 at 25, Hamakuapoko 039).
    back = lambda r, north: (cv._side(r["dir"]) == "upslope" or not north
                             or r["mph"] < TRACE_SPEED_FRAC * float(np.median([q["mph"] for q in north])))
    anchor, seen = None, False
    for r in low:
        if trades(r):
            seen = True
        elif seen and back(r, [q for q in low if q["lat"] > r["lat"] and trades(q)]):
            anchor = r
            break
    if anchor is None:
        return {"found": False, "why": "no backwind in the low band" if seen else "no trades in the low band"}
    ref = [r for r in low if r["lat"] > anchor["lat"] and trades(r)]
    # Guards (2026-10-22, 17:07: with the MECO and coast silent the reference
    # was Piiholo alone at 2 mph, Keokea's 1 mph "passed", and the line ran
    # south to Ulupalakua).
    if len(ref) < 2:
        return {"found": False, "why": "too few stations in the trades to compare with", "anchor": anchor["name"]}
    ref_dir = cv.mean_direction(pd.Series([r["dir"] for r in ref], dtype=float))
    ref_mph = float(np.median([r["mph"] for r in ref]))
    in_dir = lambda r: abs((r["dir"] - ref_dir + 180) % 360 - 180) <= TRACE_DIR_DEG
    solid = lambda r: in_dir(r) and r["mph"] >= TRACE_SPEED_FRAC * ref_mph
    # East of the anchor (Sam, 2026-10-21: "For the origin, try highest station
    # east of anchor").
    # A light station is under the shear, where the direction wanders: any
    # trade-sector direction, when its line fits the ambient wind.
    # Above the low band only: Piiholo (2,090 ft) reads light in full trades
    # and on 10-27/28 made Makawao Ave -> Piiholo lines at Pukalani.
    cand = lambda r: solid(r) or (elev(r) > LOW_BAND_FT and trades(r) and ambient is not None
                                  and _fits_ambient(anchor, r, ambient))
    up = [r for r in live if cand(r) and r["lon"] > anchor["lon"] and r["lat"] >= anchor["lat"]
          and elev(anchor) < elev(r) <= CORRIDOR_TOP_FT]
    if not up:
        return {"found": False, "why": "no trades above the anchor", "anchor": anchor["name"]}
    # Highest; of stations within 300 ft of the highest, the southernmost --
    # Olinda Rd (4,021) and Waihou (4,011) both in the trades means the line
    # passes south of Waihou.
    top = max(elev(r) for r in up)
    group = [r for r in up if elev(r) >= top - 300]
    if all(solid(r) for r in group):
        origin = min(group, key=lambda r: r["lat"])
    else:
        # A light station in the tie (Sam, 2026-10-30: Waihou at 1 mph, an hour
        # old, beat Olinda Rd for being further south): fresh readings only,
        # then the most wind.
        mins = lambda r: int(r["at"][:2]) * 60 + int(r["at"][3:5]) if r.get("at") else -10**6
        newest = max(mins(r) for r in live)
        fresh = [r for r in group if newest - mins(r) <= 30] or group
        origin = max(fresh, key=lambda r: r["mph"])
    # Stations near the line: which side of it they sit, and what they read.
    (a_lat, a_lon), (o_lat, o_lon) = (anchor["lat"], anchor["lon"]), (origin["lat"], origin["lon"])
    k = math.cos(math.radians(a_lat))
    dx, dy = (o_lon - a_lon) * k, o_lat - a_lat
    near = []
    for r in live:
        if r is anchor or r is origin:
            continue
        px, py = (r["lon"] - a_lon) * k, r["lat"] - a_lat
        t = (px * dx + py * dy) / (dx * dx + dy * dy)
        if not 0 <= t <= 1:
            continue
        off = (px * dy - py * dx) / math.hypot(dx, dy)       # > 0: south/right of anchor->origin
        if abs(off) * cv.MILES_PER_DEG > TRACE_NEAR_MI:
            continue
        side = "south" if off > 0 else "north"
        fits = solid(r) if side == "north" else not trades(r)
        near.append({"name": r["name"], "side": side, "dir": r["dir"], "mph": r["mph"],
                     "miles": round(abs(off) * cv.MILES_PER_DEG, 2), "fits": fits})
    return {"found": True, "trades": [round(ref_dir), round(ref_mph, 1)],
            "anchor": anchor["name"], "anchor_dir": anchor["dir"],
            "anchor_ll": [a_lat, a_lon], "origin": origin["name"], "origin_dir": origin["dir"],
            "origin_ll": [o_lat, o_lon], "near": near}


def log_trace(now: datetime, pos) -> None:
    today = f"{now:%Y-%m-%d}"
    try:
        log = json.loads(TRACE_LOG.read_text(encoding="utf-8"))
        rows = json.loads(STATIONS_FILE.read_text(encoding="utf-8"))["stations"]
    except Exception:
        return
    entries = log.get("entries", []) if log.get("date") == today else []
    got = trace_line(rows)
    got["t"] = f"{now:%H:%M}"
    got["ladder"] = ([str(pos["north_of"]), str(pos["south_of"])] if pos and pos.get("found") else None)
    got["fit"] = ({k: pos["fit"][k] for k in ("lat", "tilt", "score")} if pos and pos.get("fit") else None)
    got["old"] = pos.get("old") if pos else None
    entries.append(got)
    TRACE_LOG.write_text(json.dumps({"date": today, "entries": entries}), encoding="utf-8")


# -- the day in review -----------------------------------------------------------
# Once the upslope is over the live rows describe the drainage, not the flying
# day, so the Today panel shows the whole day instead and keeps it through the
# night until the next upslope begins; the Forecast panel has the new day by
# then (Sam, 2026-10-15).

REVIEW_FILE = HERE / "docs" / "review.json"
LINE_LOG = HERE / "docs" / "line_log.json"


def log_line(now: datetime, pos) -> list:
    """Add this update's shear-line bracket to today's log; return today's entries."""
    today = f"{now:%Y-%m-%d}"
    try:
        log = json.loads(LINE_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    entries = log.get("entries", []) if log.get("date") == today else []
    if pos and pos.get("found"):
        entries.append({"t": f"{now:%H:%M}", "north_lat": float(pos["north_lat"]),
                        "south_lat": float(pos["south_lat"]), "north_of": str(pos["north_of"]),
                        "south_of": str(pos["south_of"]), "dropped": int(pos.get("dropped", 0)),
                        **({"words": pos["words"]} if pos.get("words") else {})})
    LINE_LOG.write_text(json.dumps({"date": today, "entries": entries}), encoding="utf-8")
    return entries


def upslope_end(rnet, evening):
    """When the day's upslope ended: the start of the last net-radiation dip
    under 100 W/m2 before it turned negative; else the evening state's time."""
    if rnet is not None and len(rnet):
        r = rnet.rolling(2).mean().shift(-1).dropna()
        r = r[r.index.hour >= 15]
        neg = r.index[(r < 0).values]
        if len(neg):
            r = r[r.index < neg[0]]
            above = r.index[(r >= 100).values]
            low = r[r.index > above[-1]] if len(above) else r
            return low.index[0] if len(low) else neg[0]
    return evening[1] if evening else None


def line_moves(entries: list) -> str | None:
    """The day's shear-line landmarks in words (Sam, 2026-10-20: the wrap-up
    should mention shear movement): where it sat most of the day, and its
    furthest north and south with times, when they differ."""
    if not entries:
        return None
    text = line_text
    texts = [text(e) for e in entries]
    common = max(dict.fromkeys(texts), key=texts.count)
    south = min(entries, key=lambda e: e["south_lat"])
    north = max(entries, key=lambda e: e["north_lat"])
    out = f"Most of the day the shear line was {common}"
    for label, e in (("furthest north", north), ("furthest south", south)):
        if text(e) != common:
            out += f"; {label} about {e['t']}, {text(e)}"
    return out + "."


THERM_HOURS = None      # thermal_today() for the review's thermal landmarks


def thermal_moves(hours) -> str | None:
    """Thermal landmarks for the wrap-up (Sam, 2026-10-20): when the measured
    rating reached its strongest, or that it stayed light, 10:00-15:00."""
    if hours is None or len(hours) == 0 or "ti_c" not in hours:
        return None
    h = hours[(hours.index >= 10) & (hours.index <= 15)].ti_c.dropna()
    if h.empty:
        return None
    words = {int(k): th.describe(v) for k, v in h.items()}
    order = ["Flat", "Light", "Moderate", "Strong", "Boom!"]
    best = max(words.values(), key=order.index)
    first = min(k for k, w in words.items() if w == best)
    last = max(k for k, w in words.items() if w == best)
    if best in ("Flat", "Light"):
        return f"Thermals stayed {best.lower()} all day."
    span = f"about {first:02d}:00" + (f" to {last + 1:02d}:00" if last > first else "")
    return f"Thermals were strongest ({best.lower()}) {span}."


def line_day(entries: list):
    """(where it sat most of the day, the furthest south and when) from the log."""
    if not entries:
        return None
    texts = [line_text(e) for e in entries]
    common = max(dict.fromkeys(texts), key=texts.count)
    far = min(entries, key=lambda e: e["south_lat"])
    far_text = line_text(far)
    return common, (None if far_text == common else (far_text, far["t"]))


# The review's cloudbase chart (Sam, 2026-10-15: "a direct comparison
# between derived and predicted would create (or destroy) interest"; sun
# dropped). The forecast is the one a pilot saw: saved each morning update
# until the upslope begins, then frozen for the day.
MORNING_BASE_FILE = HERE / "docs" / "forecast_base.json"


@functools.lru_cache(maxsize=1)
def _slope_parcel():
    return cv.slope_parcel()


def forecast_base_hours(day) -> dict:
    """Forecast cloudbase by hour, with the same +400 ft as the page, only
    from the first to the last hour thermal.py has thermals working: before
    and after, a condensation level is no cloudbase (Sam: "meaningless until
    thermal activity begins")."""
    part = _slope_parcel()
    part = part[part.day == day]
    got = th.assess(part, RELEASE_FT, window=(8, 17))
    on = got.index[got.working.astype(bool)] if "working" in got else got.index
    if not len(on):
        return {}
    got = got.loc[on.min():on.max()]
    return {int(h): round(float(v) + FORECAST_BASE_LOW_FT, -1) for h, v in got.lcl_ft.items()
            if not pd.isna(v)}


# The sounding forecast of the base (Sam, 2026-10-31, after a preview: "I'm
# sort of impressed, for today anyway"). The RRFS Kahului sounding's air at
# Kula Ag's height, lifted to condensation, hour by hour, drawn at its own
# values on the live and wrap-up charts. Briefly a projection from the latest
# call; Sam: adjusting it "defeats the purpose". On 10-31 it caught the
# morning's moisture dip but ran 500-900 ft high after 11:30.
def sounding_base_hours(day) -> tuple[dict, datetime]:
    """({hour: base ft}, run) from the RRFS Kahului sounding for `day`, 09-16."""
    path = sd.fetch("RRFS")
    out = {}
    for vt, tab in sd.profiles(path, "RRFS").items():
        t = pd.Timestamp(vt)
        t = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(HST)
        if t.date() != day or not 9 <= t.hour <= 16:
            continue
        tab = tab.sort_values("height_ft")
        tt = float(np.interp(RELEASE_FT, tab.height_ft, tab.temp_c)) * 1.8 + 32
        td = float(np.interp(RELEASE_FT, tab.height_ft, tab.dewpoint_c)) * 1.8 + 32
        out[t.hour] = RELEASE_FT + (tt - td) / 4.4 * 1000
    return out, sd.run_time(path)


SOUNDING_BASE_FILE = HERE / "docs" / "sounding_base.json"


SOUNDING_FREEZE_HOUR = 10


def save_sounding_base(now: datetime) -> None:
    """Keep the day's sounding run that covers 09:00-16:00: by evening the
    newest run no longer reaches back to the morning (Sam, 10-31: "On the
    wrapup, show the full forecast curve"). Newer runs replace it until 10:00,
    then it stays (Sam, 11-09: "use the run as close to 1000 as possible");
    on 11-09 the 06Z run was kept from 06:21 although the 12Z came later."""
    try:
        old = json.loads(SOUNDING_BASE_FILE.read_text(encoding="utf-8"))
    except Exception:
        old = {}
    if old.get("date") == f"{now:%Y-%m-%d}" and now.hour >= SOUNDING_FREEZE_HOUR:
        return
    hours, run = sounding_base_hours(now.date())
    if old.get("date") == f"{now:%Y-%m-%d}" and old.get("run") == f"{run:%d %H}Z":
        return
    if all(h in hours for h in range(9, 17)):
        SOUNDING_BASE_FILE.write_text(json.dumps({"date": f"{now:%Y-%m-%d}", "run": f"{run:%d %H}Z",
                                                  "hours": {str(h): round(v, -1) for h, v in hours.items()}}),
                                      encoding="utf-8")


def sounding_forecast(day) -> dict | None:
    """The saved sounding forecast for `day`, as a chart line, or None."""
    try:
        got = json.loads(SOUNDING_BASE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
    if got.get("date") != f"{day:%Y-%m-%d}":
        return None
    return {"points": sorted([int(h) * 60, v] for h, v in got["hours"].items()),
            "label": "Forecast (sounding)",
            "note": (f"Forecast: the RRFS Kahului sounding (run {got['run']}), its air at Kula Ag's height "
                     f"lifted to condensation, hour by hour.")}


# The Forecast panel's caveat (Sam, 11-10: "a 'disclaimer' for the
# 'predictions'. Kula's microclimate"; "A is fine"; thermal accuracy unknown,
# "solicit data"; contact flyhiwx@gmail.com from 11-10).
FORECAST_CAVEAT = ('<p class="sub">A guide, not a promise: Kula makes its own weather, and no model sees it. '
                   'The cloudbase number is the month’s normal, adjusted for the latest base and the moisture aloft. '
                   'It typically misses by about 400 ft. How well the thermal call holds up we don’t yet know: the only checks so far '
                   'are the stations, not pilots. If you fly Kula, your report or flight log (altitude and time '
                   'only) is what will tell us: <a href="mailto:flyhiwx@gmail.com">flyhiwx@gmail.com</a>.</p>')


# The month's usual shape of the day in place of the model's hourly curve
# (Sam, 11-09: "Model does not handle Kula at all"; "Can you find a seasonal
# pattern which might be applied in lieu of the model?"; "trend is the
# priority"). From history/days.csv (3-station base, 2024-26): the mean of
# each hour against the 11:00-14:59 level, and against 10:00. November peaks
# about 11:00 and falls ~400 ft by 15:00; July rises ~270 ft into 14:00.
# Anchored on the 10:00 base it beat holding 10:00 flat (389 vs 400 ft, a year
# held out at a time); the RRFS curve shifted at 10:00 missed by 666 (10 days).
# The sounding curve is still saved (sounding_base.json), just not drawn.
@functools.cache
def month_shape(month: int):
    d = pd.read_csv(HERE / "history" / "days.csv", parse_dates=["date"])
    # To 16:00 (Sam, 11-10: "extend the guesses to 1600").
    d = d[d.date.dt.month == month].dropna(subset=[f"b{h}" for h in range(9, 17)] + ["level"])
    vs_level = {h: float((d[f"b{h}"] - d["level"]).mean()) for h in range(9, 17)}
    vs_ten = {h: float((d[f"b{h}"] - d["b10"]).mean()) for h in range(10, 17)}
    return vs_level, vs_ten


def shape_text(month: int) -> str:
    vs_level, _ = month_shape(month)
    name = datetime(2000, month, 1).strftime("%B")
    peak = max(range(10, 16), key=lambda h: vs_level[h])
    if peak >= 14:
        rise = round(vs_level[peak] - vs_level[10], -2)
        return (f"A usual {name} day: the base rises about {rise:,.0f} ft from 10:00 to {peak}:00."
                if rise >= 100 else f"A usual {name} day: the base holds about level through the afternoon.")
    fall = round(vs_level[peak] - vs_level[15], -2)
    return (f"A usual {name} day: the base peaks about {peak}:00, then falls about {fall:,.0f} ft by 15:00."
            if fall >= 100 else f"A usual {name} day: the base holds about level through the afternoon.")


# The three-day call (Sam, 11-20: "a short term adjustment to the seasonal
# shape based on the past three days. What needs to be considered however is
# any synoptic patterns"; "The past three days seem to say today will do this
# but..."; then "build it"). The number is the mean midday base (11:00-14:59)
# of the three days before, the camera first, derived where the camera has no
# reading. The lines rise along a usual sunny-afternoon day of the month (days
# with Kula Ag 13-15 sun >= 40%) to the peak and then hold level -- the camera
# and derived held or rose after noon on most days while every month curve
# fell (11-18..11-20; a flat line after noon beat the month curve on this
# month's camera days, 425 vs 514 ft). The line slopes down (the month's
# all-days curve) only when a "but" fires: a front (850 mb wind from the west
# through north), moister air aloft (700 mb humidity >= 15 points above the
# last three days), or an overcast afternoon (GFS sun < 40%). History
# (2024-26): a 700 mb jump >20 points or a W-N 850 wind cut day-to-day
# persistence from 0.68 to 0.37. The Kihei feed can't be forecast yet.
# Since 12-21 this number only stands in when the blend (base_blend) can't be
# made; the lines keep their shape.
THREE_DAY_N = 3
BUT_RH700_JUMP = 15
BUT_OVERCAST_SUN = 0.40
# The "but" stays out of the words (Sam, 11-20: "Remove the caveats about
# synoptic conditions from the narrative, just add them to the predicted
# shapes"): it only bends the lines.


def midday_base(d):
    """(ft, 'camera'|'derived') for day d's 11:00-14:59 base, or None."""
    cam = [v for m, v in (camera_points(datetime.combine(d, datetime.min.time())) or [])
           if 11 * 60 <= m < 15 * 60]
    if len(cam) >= CAMERA_BASE_DAYS:
        return sum(cam) / len(cam), "camera"
    try:
        s = pd.read_csv(SCORE_HOURS, dtype={"date": str})
        v = s[(s.date == f"{d}") & s.hour.between(11, 14)].derived.dropna()
    except Exception:
        return None
    if f"{d}" == f"{datetime.now(HST).date()}":
        lv = today_level(datetime.now(HST))
        return (lv, "derived") if lv else None
    return (float(v.mean()), "derived") if len(v) else None


def three_day_level(day):
    """The mean midday base of the three days before `day` (2 needed), to 100 ft."""
    vals = [safely(midday_base, day - timedelta(days=k)) for k in range(1, THREE_DAY_N + 1)]
    vals = [v[0] for v in vals if v]
    return round(sum(vals) / len(vals), -2) if len(vals) >= 2 else None


@functools.cache
def _synoptic_noon(today: str) -> dict:
    """{date: (rh700 %, dir850 deg)} at noon over Maui, three days back and ahead."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": 20.8, "longitude": -156.3, "timezone": "Pacific/Honolulu",
        "past_days": 3, "forecast_days": 4,
        "hourly": "relative_humidity_700hPa,wind_direction_850hPa"}).json()["hourly"]
    out = {}
    for t, rh, wd in zip(r["time"], r["relative_humidity_700hPa"], r["wind_direction_850hPa"]):
        if t.endswith("T12:00") and rh is not None and wd is not None:
            out[t[:10]] = (float(rh), float(wd))
    return out


# What each "but" does to the line (Sam, 11-20: "check the history for moist
# days. The history and synoptic should have some sort of merge"; then "build
# it"). From history/days.csv joined to history/synoptic.csv, 1,036 days
# 2024-26, flags as here: moist days (183) came in BELOW the last three days'
# midday mean by a median 200 ft for a 700 mb jump of 15-25 points, 325 for
# 25-40, 540 for 40+, and fell after noon only ~100 ft more than plain days
# by 15:00 -> lowered, still held level. Fronts (60) came in 280 ft low and
# fell after noon (vs plain, from 12:00: 13 -30, 14 -230, 15 -270, 16 -130)
# -> lowered and bent. A GFS overcast forecast (107) changed neither the level
# (-90) nor the afternoon, so it is no longer a "but". These are the fallback
# amounts; but_amounts() refits them from the history on every build.
MOIST_LOWER = ((40, -540), (25, -325), (BUT_RH700_JUMP, -200))   # (jump >=, ft)
FRONT_LOWER = -280
FRONT_BEND = {13: -30, 14: -230, 15: -270, 16: -130}


def synoptic_but(day, sun=None):
    """('front'|'moist'|None, 700 mb jump in points or None) for `day`."""
    noon = _synoptic_noon(f"{datetime.now(HST).date()}")
    if f"{day}" not in noon:
        return None, None
    rh, wd = noon[f"{day}"]
    before = [noon[k][0] for k in (f"{day - timedelta(days=i)}" for i in (1, 2, 3)) if k in noon]
    jump = round(rh - sum(before) / len(before)) if before else None
    if wd >= 250 or wd <= 20:
        return "front", jump
    if jump is not None and jump >= BUT_RH700_JUMP:
        return "moist", jump
    return None, jump


# The amounts refit from the history (Sam, 11-20: "build the merge"):
# history/days.csv joined to history/synoptic.csv by date -- the monthly job
# adds a month to both -- flagged as synoptic_but does, refit on each build.
# A band or the front needs BUT_FIT_MIN days, else the fixed amounts above.
BUT_FIT_MIN = 20


@functools.cache
def but_amounts():
    """{'moist': ((jump >=, ft), ...), 'front': ft, 'bend': {hour: ft}, 'n': {...}}."""
    d = pd.read_csv(HERE / "history" / "days.csv", parse_dates=["date"]).set_index("date")
    s = pd.read_csv(HERE / "history" / "synoptic.csv", parse_dates=["date"]).set_index("date")
    m = d.join(s[["rh700", "dir850"]], how="inner").asfreq("D")
    prev3 = lambda x: x.shift(1).rolling(THREE_DAY_N, min_periods=2).mean()
    m["jump"] = m.rh700 - prev3(m.rh700)
    m["low"] = m.level - prev3(m.level)
    front = (m.dir850 >= 250) | (m.dir850 <= 20)
    moist = ~front & (m.jump >= BUT_RH700_JUMP)
    plain = ~front & ~moist & m.jump.notna()
    out = {"moist": MOIST_LOWER, "front": FRONT_LOWER, "bend": FRONT_BEND, "n": {}}
    bands = []
    for (lo, fixed), hi in zip(MOIST_LOWER, [None] + [lo for lo, _ in MOIST_LOWER[:-1]]):
        g = m[moist & (m.jump >= lo) & ((m.jump < hi) if hi else True)].low.dropna()
        out["n"][f"moist {lo}+"] = len(g)
        bands.append((lo, round(float(g.median()), -1) if len(g) >= BUT_FIT_MIN else fixed))
    out["moist"] = tuple(bands)
    g = m[front].dropna(subset=["low", "b12"])
    out["n"]["front"] = len(g)
    if len(g) >= BUT_FIT_MIN:
        out["front"] = round(float(g.low.median()), -1)
        p = m[plain].dropna(subset=["b12"])
        out["bend"] = {h: round(float((g[f"b{h}"] - g.b12).median() - (p[f"b{h}"] - p.b12).median()), -1)
                       for h in (13, 14, 15, 16)}
    return out


def but_lower(call: dict) -> float:
    """How far the evening line sits below a three-day number on a 'but' day.
    The blend already counts the moisture aloft, so its number is drawn as is."""
    if not call.get("three_day"):
        return 0
    a = safely(but_amounts) or {"moist": MOIST_LOWER, "front": FRONT_LOWER}
    if call.get("but") == "front":
        return a["front"]
    if call.get("but") == "moist":
        j = call.get("rh_jump") or BUT_RH700_JUMP
        return next(ft for lo, ft in a["moist"] if j >= lo)
    return 0


def three_day_text(ft) -> str:
    return f"The past three days say about {ft:,.0f} ft."


def blend_text(month: int, morning: bool, lowered: float = 0) -> str:
    """The line under the blend's number. Morning: base_blend starts from
    yesterday's base and the overnight run. lowered: feet the Piiholo rule took off."""
    return (f"{datetime(2000, month, 1):%B}'s normal, adjusted for {'yesterday' if morning else 'today'}'s base "
            "and the moisture aloft."
            + (f" Lowered {lowered:,.0f} ft because moister air reached Piiholo overnight." if lowered else ""))


@functools.cache
def sunny_shape(month: int):
    """month_shape from the days with Kula Ag 13-15 sun >= 40% only."""
    d = pd.read_csv(HERE / "history" / "days.csv", parse_dates=["date"])
    d = d[(d.date.dt.month == month) & (d.sun_pm >= BUT_OVERCAST_SUN)].dropna(
        subset=[f"b{h}" for h in range(9, 17)] + ["level"])
    vs_level = {h: float((d[f"b{h}"] - d["level"]).mean()) for h in range(9, 17)}
    vs_ten = {h: float((d[f"b{h}"] - d["b10"]).mean()) for h in range(10, 17)}
    return vs_level, vs_ten


def _held(shape: dict) -> dict:
    """The shape up to its peak (11:00-13:00), level after."""
    peak = max((h for h in (11, 12, 13) if h in shape), key=lambda h: shape[h])
    return {h: (shape[h] if h <= peak else shape[peak]) for h in shape}


def _call(d) -> dict:
    try:
        return json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(f"{d:%Y-%m-%d}") or {}
    except Exception:
        return {}


def day_shape(d):
    """(vs_level, vs_ten) the lines use on day d: the month's sunny-afternoon
    day to its peak, held level after; bent down after noon on a front."""
    vs_level, vs_ten = (_held(s) for s in sunny_shape(d.month))
    if _call(d).get("but") == "front":
        bend = (safely(but_amounts) or {}).get("bend") or FRONT_BEND
        vs_level = {h: v + bend.get(h, 0) for h, v in vs_level.items()}
        vs_ten = {h: v + bend.get(h, 0) for h, v in vs_ten.items()}
    return vs_level, vs_ten


def shape_lines(now: datetime, derived: list):
    """(evening line, 10:00 line) as [minute, ft] chart points; either may be None.
    Each is drawn from its own number once and never redrawn. The evening line
    sits lower on a 'but' day; the 10:00 line starts from the measured base,
    which already carries it."""
    vs_level, vs_ten = day_shape(now)
    call = _call(now)
    ft = call.get("ft")
    ft = ft + but_lower(call) if ft else None
    evening = [[h * 60, round(ft + vs_level[h], -1)] for h in range(9, 17)] if ft else None
    near = [v for m, v in derived if 590 <= m <= 610]
    ten = [[h * 60, round(near[0] + vs_ten[h], -1)] for h in range(10, 17)] if near else None
    return evening, ten


def forecast_cu_end(day):
    """The hour the forecast thermals stop working for the rest of the day
    (no cumulus from then), or None if they run to 16:00."""
    part = cv.slope_parcel()
    part = part[part.day == day]
    got = th.assess(part, RELEASE_FT, window=(8, 17))
    on = got.index[got.working.astype(bool)] if "working" in got else got.index
    # Only when at least an hour is left before 16:00, where the charts end.
    return int(on.max()) + 1 if len(on) and on.max() < 15 else None


def core_stations() -> list:
    """The slope stations behind the derived base (as _core selects them)."""
    return [st for st in sampler.STATIONS
            if st.id not in OFF_SLOPE and st.id != "TT925" and st.elev_ft <= 4400]


def station_forecast_lcl(day) -> dict:
    """Forecast LCL by hour (09-15) at each core station's own position and
    elevation, one Open-Meteo request for all (sampler's formula: station
    elevation + 1000/4.5 ft per F of spread)."""
    sts = core_stations()
    r = requests.get(cv.OPEN_METEO, timeout=60, params={
        "latitude": ",".join(f"{st.lat:.5f}" for st in sts),
        "longitude": ",".join(f"{st.lon:.5f}" for st in sts),
        "elevation": ",".join(str(round(st.elev_ft / 3.28084)) for st in sts),
        "hourly": "temperature_2m,dew_point_2m", "timezone": "Pacific/Honolulu",
        "temperature_unit": "fahrenheit", "start_date": f"{day}", "end_date": f"{day}"}).json()
    out = {}
    for st, loc in zip(sts, r if isinstance(r, list) else [r]):
        hh = loc["hourly"]
        out[st.id] = {int(t[11:13]): round(st.elev_ft + (tt - td) / 4.5 * 1000, -1)
                      for t, tt, td in zip(hh["time"], hh["temperature_2m"], hh["dew_point_2m"])
                      if 9 <= int(t[11:13]) <= 15 and tt is not None and td is not None}
    return out


def morning_inversions(now: datetime) -> dict:
    """{hour: [base_ft, top_ft]} 09-15 from the morning's cap-model sounding
    (Kahului), for the capped-day log (Sam, 2026-10-17: "get a few more capped
    days logged")."""
    prof = sd.profiles(sd.fetch(cap_model(now)))
    out = {}
    for h in range(9, 16):
        k = (pd.Timestamp(now.date()) + pd.Timedelta(hours=h + 10)).tz_localize("UTC")
        if k in prof and (inv := sd.inversion(prof[k])):
            out[h] = [round(inv["base_ft"]), round(inv["top_ft"])]
    return out


# The latest forecast for each hour, beside the morning save (Sam, 2026-10-17:
# "Are we recording latest model cloudbase to compare with derived?"). Each
# build recomputes today's forecast base and keeps it only for hours not yet
# begun -- Open-Meteo's past hours are partly filled from what happened, which
# would flatter the score. Tells whether later runs fix the morning's misses
# (stale forecast) or repeat them (model bias a correction can fix).
FORECAST_LATEST_FILE = HERE / "docs" / "forecast_latest.json"


def log_forecast_latest(now: datetime) -> None:
    if not 6 <= now.hour < 16:
        return
    d = f"{now:%Y-%m-%d}"
    try:
        fl = json.loads(FORECAST_LATEST_FILE.read_text(encoding="utf-8"))
        if fl.get("date") != d:
            raise ValueError
    except Exception:
        fl = {"date": d, "hours": {}, "made": {}}
    hours = forecast_base_hours(now.date()) or {}
    for h, v in hours.items():
        if h > now.hour:
            fl["hours"][str(h)] = v
            fl["made"][str(h)] = f"{now:%H:%M}"
    FORECAST_LATEST_FILE.write_text(json.dumps(fl), encoding="utf-8")


def save_morning_forecast(now: datetime) -> None:
    hours = forecast_base_hours(now.date())
    if not hours:
        return
    part = cv.slope_parcel()
    part = part[(part.day == now.date()) & part.hour.between(9, 16)]
    MORNING_BASE_FILE.write_text(json.dumps({
        "date": f"{now:%Y-%m-%d}", "made": f"{now:%H:%M}", "hours": hours,
        "temp": {int(r.hour): float(r.temp_f) for r in part.itertuples()},
        "dew": {int(r.hour): float(r.dewpoint_f) for r in part.itertuples()},
        "sun": None if (fs := safely(cv.sun_forecast)) is None or now.date() not in fs.index
               else float(fs.loc[now.date()]),
        "summit_push": None,                       # P1 retired 12-12
        "stations": safely(station_forecast_lcl, now.date()),
        "inv": safely(morning_inversions, now)}), encoding="utf-8")


# -- the automated review (Sam, 2026-10-16: "Can your review be automated?") --
# Each evening the day review also writes the day's scorecard: hour rows
# (09-15) and one day row, kept in docs/ for good. Every build then
# recomputes a short summary that KulaModel's session-start hook reports --
# flags only, and it never changes a correction itself.
SCORE_HOURS = HERE / "docs" / "scorecard_hours.csv"
SCORE_DAYS = HERE / "docs" / "scorecard_days.csv"
PATTERN_LOG = HERE / "docs" / "patterns_log.json"

# The FAA cameras' image analytics -- visibility and sky cover every 10 min --
# as a CHECK on the stations, not shown on the page (Sam, 2026-10-17: "Use it
# as a check on other sources"). Puunianiau (6,854 ft) in cloud means the
# deck's top reaches it, against Park HQ's humidity a mile away; Red Hill
# (2,819 ft) in cloud means the base is down to it, against the derived base.
# The FAA keeps ~6 h, so every build saves what it sees.
CAMERA_LOG = HERE / "docs" / "camera_log.csv"
CAMERAS = {"Puunianiau": (850, 6854), "Red Hill": (931, 2819)}
CAM_IN_CLOUD_MI = 3          # visibility below this = camera in cloud
CAM_MIN_CONFIDENCE = 55      # the software's own confidence, per cent


def log_cameras(now: datetime) -> None:
    rows = []
    for name, (sid, elev) in CAMERAS.items():
        page = f"https://weathercams.faa.gov/cameras/state/HI/cameraSite/{sid}/summary"
        r = requests.get(KEKOA_URL, params={"siteId": sid}, timeout=30,
                         headers={**cv.HEAD, "Referer": page})
        r.raise_for_status()
        for v in (r.json().get("payload") or {}).get("site", {}).get("visibilities") or []:
            if v.get("visibilityStatuteMi") is None:
                continue
            t = pd.Timestamp(v["processedTime"]).tz_convert(HST).tz_localize(None)
            sc = v.get("skyCondition") or {}
            rows.append({"time": f"{t:%Y-%m-%d %H:%M}", "camera": name, "elev_ft": elev,
                         "vis_mi": v["visibilityStatuteMi"], "confidence": v.get("confidence"),
                         "cloud_pct": sc.get("cloudPercentage")})
    if not rows:
        return
    old = pd.read_csv(CAMERA_LOG) if CAMERA_LOG.exists() else pd.DataFrame()
    allr = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["time", "camera"], keep="last")
    cut = f"{now - timedelta(days=60):%Y-%m-%d}"
    allr[allr.time >= cut].sort_values(["time", "camera"]).to_csv(CAMERA_LOG, index=False)


# First cumulus from Puunianiau West (Sam, 12-13: "It may be useful for
# capture of first clouds if nothing else" -> "start the first-cloud log";
# logging only). The camera (6,854 ft) looks down the west slope; its fit
# (tools/puun_west_geom.json: bearing 256.9, 41 deg wide, tilt +1.4) puts the
# sea horizon at row ~281. Far band rows 296-320 (~2.3-4 deg down: cumulus at
# ~4,000 ft some 8-14 mi out, over the valley and isthmus); near band 320-440
# (the lower slope and the valley's east side; the bottom rows carry FAA's
# label). Cloud-white: every channel 185+ and within 35 of each other. A frame
# counts in daylight (mean 90+) and when FAA's visibility doesn't put the
# camera in cloud ("puuanianiau can get socked in from trade flow"). First
# cloud = the first of two counted frames in a row at 1%+ (far) / 0.5%+ (near);
# 12-13 calibration: far 07:39, near 08:07. Each build reads only the frames it
# hasn't seen (FAA keeps ~5 h). The page's own first-cumulus time sits beside.
PUUN_FRAMES = HERE / "docs" / "puun_frames.csv"
FIRST_CLOUD_LOG = HERE / "docs" / "first_cloud_log.csv"
PUUN_W = (850, 13104)
# Morning frames kept for the first-cloud blind test (Sam, 2026-12-15: "I thought the app
# was going to capture mornings for testing"; his PC, which runs tools/camcapture.py, is
# usually shut down overnight). Outside docs/ so Pages doesn't serve them; ~1.5 MB a day,
# 30 days kept in the tree (git history keeps the rest) -- stop once the test has its days.
# OFF 2026-12-21 (Sam: "turn them off"): the blind sessions are done -- no setting of the reader,
# grey cue included, beat the time of day. Saved days still age out below; the light times
# and the Kula-band backup read each frame as before.
PUUN_SAVE = False
PUUN_SAVE_DIR = HERE / "frames" / "puun_west"
PUUN_SAVE_HOURS = ("05:30", "12:30")
PUUN_SAVE_DAYS = 30
PUUN_FAR, PUUN_NEAR = (296, 320), (320, 440)
PUUN_FAR_MIN, PUUN_NEAR_MIN, PUUN_DAY_BRIGHT = 0.01, 0.005, 90
# The Kula band (Sam, 12-13: "Puuanianiau at 1952 looks like the first actual
# Kula clouds to me"): the near band's early white was the valley cloud bank
# dipping under row 320 at the right edge (x 470+), not Kula. Rows 325-420
# left of x 470 (~255-263 deg, ~5-10 deg down: cloud at 3,500-5,500 ft over
# the Kula slope) stayed 0.00-0.08% until 09:52, then 2.3% -- Sam's call.
# One frame at 1%+ counts (Kula's first cumulus come and go: 10:05 0.13%).
PUUN_KULA_ROWS, PUUN_KULA_X, PUUN_KULA_MIN = (325, 420), 470, 0.01
# No Puunianiau first-cloud call after 13:00: the camera looks west, and on the cloudless
# 12-15 afternoon the sun and haze read as cloud (Kula band 2.9% at 13:44 -> 31% by
# 16:36) while every morning stayed clean (Sam, 12-15: "push both").
PUUN_LAST_CALL = "13:00"
# Is the camera socked in? Judged on the frame itself, every frame all day
# (Sam, 12-13: "switch to the image test", "fog-check should run all day ...
# because puuanianiau may clear off and on"). FAA's visibility is one figure
# for the whole site from all four views, often under its own confidence bar
# (17 of 48), and read 7 mi while the West view sat in a veil; it stays logged
# (in_cloud) for comparison only. The near ground (rows 405-455, left and right
# of FAA's label): detail (mean step between neighbouring pixels) over
# brightness. 12-13: sunlit 0.39-0.54; socked in (10:35, 10:48) 0.04-0.06 with
# the ground grey, not dark; dawn shade 0.06-0.28 but dark (ground 20-30).
PUUN_GROUND = ((405, 455), ((0, 200), (440, 640)))
PUUN_FOG_RATIO, PUUN_VEIL_RATIO, PUUN_GROUND_LIT, PUUN_DARK = 0.12, 0.25, 40, 60


# First light (Sam, 12-13: "First light on the slope"; "add both to the log.
# dramatic. But only useful with clear air"): Haleakala's shadow lifts off the
# west slope in one step -- 12-13 the Kula band's ground went 49 -> 60 -> 96
# and the camera's foreground 34 -> 71 between 07:39 and 07:58. A first light
# is the first usable frame at 80%+ of the day's lit level (75th percentile of
# the day's non-fog frames) right after one under 60% -- a sharp jump, so a
# grey or fogged dawn gives none.
# Kula vs valley lighting (Sam, 12-13: "Kula vs valley lighting"; "5-10
# minutes is not a deal breaker"): one frame holds both sides of Haleakala's
# shadow line. Valley floor = x 470-640, rows 330-400 (toward Kihei and the
# Pulehu flats); Kula = the Kula band. Lit time = when the region's ground
# crosses halfway from its dawn darkness (the morning's minimum before) to its
# daytime level (75th percentile of the day's non-fog frames), interpolated
# between frames (FAA posts every ~9-10 min). Clear air only: the rise from
# under 20% to over 80% of the way must take 30 min or less, so a grey dawn
# gives no time. 12-13: valley 07:46, Kula 07:51 (5 min).
PUUN_VALLEY = ((330, 400), (470, 640))


def _lit_time(rows: pd.DataFrame, col: str):
    if col not in rows:
        return ""
    r = rows[~rows["view"].isin(["fog"])].dropna(subset=[col]) if "view" in rows else rows.dropna(subset=[col])
    r = r[r.time >= "05:30"].sort_values("time")
    if len(r) < 6:
        return ""
    mins = [int(t[:2]) * 60 + int(t[3:]) for t in r.time]
    v = r[col].astype(float).tolist()
    lit = float(np.percentile(v, 75))
    for i in range(1, len(v)):
        dark = min(v[:i])
        if lit - dark < 15:
            continue
        half = dark + 0.5 * (lit - dark)
        if v[i - 1] < half <= v[i]:
            lo = max((m for m, x in zip(mins[:i], v[:i]) if x <= dark + 0.2 * (lit - dark)), default=None)
            hi = min((m for m, x in zip(mins[i:], v[i:]) if x >= dark + 0.8 * (lit - dark)), default=None)
            if lo is None or hi is None or hi - lo > 30:
                return ""
            t = mins[i - 1] + (mins[i] - mins[i - 1]) * (half - v[i - 1]) / (v[i] - v[i - 1])
            rt = int(round(t))
            return f"{rt // 60:02d}:{rt % 60:02d}"
    return ""


# Two more first-sun times beside Puunianiau's (Sam, 12-13: "perhaps using
# Kekoa for first kula sunlight?" -> "add both to the log"). 12-13: Kekoa's
# pasture (rows 720-1000) stepped 77 -> 89 -> 96 at 07:48 (auto-exposure
# flattens it, so a relative step: +12% over the previous frame, held the next
# frame, 06:30-09:30); Kula Ag's radiometer had diffuse light only (5-38 W/m2)
# until the direct beam at ~08:25 (38 -> 149 -> 340). Direct sun = the first
# 5-min reading at 100 W/m2+ and at least double the one 15 min before -- a
# grey morning has no such jump.
KEKOA_LIGHT = HERE / "docs" / "kekoa_light.csv"
KEKOA_PASTURE_ROWS, KEKOA_STEP = (720, 1000), 1.12
# By colour, not brightness (Sam, 12-13: "Kekoa should use the shadow line"):
# sunlit grass is warm (red minus blue > 25), shade bluish, whatever the
# exposure. First sun at Red Hill = the near hill (x 0-700, rows 750-1000) at
# half or more sunlit, sun 3 deg+ up. 12-13: 0% at 07:39, 62% at 07:48.
KEKOA_NEAR = ((750, 1000), (0, 700))
KULA_AG_SUN_MIN = 100


def log_kekoa_light(now: datetime) -> None:
    from io import BytesIO
    from PIL import Image
    cam = next(c for c in kekoa_site().get("cameras", []) if c.get("cameraId") == KEKOA_SOUTH)
    old = pd.read_csv(KEKOA_LIGHT, dtype={"date": str, "time": str}) if KEKOA_LIGHT.exists() else pd.DataFrame(
        columns=["date", "time", "pasture"])
    done = old[old["near_warm"].notna()] if "near_warm" in old else old.iloc[0:0]
    seen = set(zip(done.date, done.time))
    new = []
    for im in cam.get("currentImages") or []:
        t = pd.Timestamp(im["imageDatetime"]).tz_convert(HST).tz_localize(None)
        if (f"{t:%Y-%m-%d}", f"{t:%H:%M}") in seen or not ("06:00" <= f"{t:%H:%M}" <= "10:00"):
            continue
        rgb = np.asarray(Image.open(BytesIO(requests.get(im["imageUri"], timeout=30).content)).convert("RGB"), float)
        g = rgb.mean(axis=2)
        nr = rgb[KEKOA_NEAR[0][0]:KEKOA_NEAR[0][1], KEKOA_NEAR[1][0]:KEKOA_NEAR[1][1]]
        new.append({"date": f"{t:%Y-%m-%d}", "time": f"{t:%H:%M}",
                    "pasture": round(float(g[KEKOA_PASTURE_ROWS[0]:KEKOA_PASTURE_ROWS[1]].mean()), 1),
                    "near_warm": round(float(((nr[..., 0] - nr[..., 2]) > 25).mean()), 3)})
    allr = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    cut = f"{now - timedelta(days=30):%Y-%m-%d}"
    allr[allr.date >= cut].drop_duplicates(["date", "time"], keep="last").sort_values(["date", "time"]).to_csv(KEKOA_LIGHT, index=False)


def kekoa_first_light(day: str):
    if not KEKOA_LIGHT.exists():
        return ""
    k = pd.read_csv(KEKOA_LIGHT, dtype={"date": str, "time": str})
    k = k[(k.date == day) & (k.time >= "06:30") & (k.time <= "09:30")].sort_values("time")
    # Dawn brightening before sunrise also steps the pasture up (12-13 06:38 -> 06:47
    # +14%), so only steps with the sun 3 deg+ above the horizon at Red Hill count.
    up = [sampler.solar_elevation(pd.Timestamp(f"{day} {t}").tz_localize(HST).tz_convert("UTC").to_pydatetime(),
                                  20.79729, -156.31142) >= 3 for t in k.time]
    if "near_warm" not in k:
        return ""
    for i, (w, ok) in enumerate(zip(k.near_warm.tolist(), up)):
        if ok and w == w and w >= 0.5:
            return k.time.iloc[i]
    return ""


def kula_ag_first_sun(day: str):
    rows = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids="0119", var_ids="SWin_1_Avg",
                       start_date=f"{day}T06:00:00-10:00", end_date=f"{day}T10:30:00-10:00", row_mode="json", limit=100000)
    sw = sorted((pd.Timestamp(r["timestamp"]).tz_convert(HST), float(r["value"])) for r in rows if r.get("value") is not None)
    for i, (t, v) in enumerate(sw):
        back = [u for tt, u in sw[:i] if t - tt >= pd.Timedelta("15min")]
        if v >= KULA_AG_SUN_MIN and back and v >= 2 * max(back[-1], 1.0):
            return f"{t:%H:%M}"
    return ""


def _puun_view(a) -> tuple:
    """(view, detail ratio) for a frame: dark, fog, veil or clear."""
    g = a.mean(axis=2)
    (r0, r1), cols = PUUN_GROUND
    w = np.concatenate([g[r0:r1, c0:c1] for c0, c1 in cols], axis=1)
    mu = float(w.mean())
    ratio = float(np.abs(np.diff(w, axis=0)).mean() + np.abs(np.diff(w, axis=1)).mean()) / max(mu, 1.0)
    if g.mean() < PUUN_DARK or mu < PUUN_GROUND_LIT and ratio < PUUN_FOG_RATIO:
        view = "dark"
    elif ratio < PUUN_FOG_RATIO:
        view = "fog"
    elif ratio < PUUN_VEIL_RATIO:
        view = "veil"
    else:
        view = "clear"
    return view, round(ratio, 3)


def _puun_in_cloud(t: pd.Timestamp):
    if not CAMERA_LOG.exists():
        return ""
    c = pd.read_csv(CAMERA_LOG)
    c = c[(c.camera == "Puunianiau") & (c.confidence >= CAM_MIN_CONFIDENCE)].copy()
    if c.empty:
        return ""
    c["dt"] = (pd.to_datetime(c.time) - t).abs()
    near = c[c.dt <= pd.Timedelta("10min")]
    return "" if near.empty else int(near.sort_values("dt").iloc[0].vis_mi < CAM_IN_CLOUD_MI)


def _first_cloud(rows: pd.DataFrame, col: str, need: float, run: int = 2):
    if col not in rows:
        return ""
    ok = ~rows["view"].isin(["fog", "dark"]) if "view" in rows else rows.in_cloud.astype(str) != "1"
    r = rows[(rows.bright >= PUUN_DAY_BRIGHT) & ok & (rows.time < PUUN_LAST_CALL)].dropna(subset=[col]).sort_values("time")
    hit = (r[col] >= need).tolist()
    for i in range(len(hit) - run + 1):
        if all(hit[i:i + run]):
            return r.time.iloc[i]
    return ""


# First launch, logged only (Sam, 12-13: "Scope adding first launch time based on
# upslope commencement" -> "Ferns and Treeline, each"; 12-15: "add them"). Per
# launch: first direct sun by terrain (DEM horizon toward sunrise, cached in
# tools/launch_horizons.json, + NOAA sun position), the upslope at the
# launch-height station, and "launchable" = the later of the two (a first
# rule, to be checked against Sam). Stations: MECO Waipoli Rd (3,542 ft, on
# the launch road 1.4 km from Treeline, ~4,680) and Kula 1 (6,554 ft, hourly,
# 2 km from Ferns, ~6,390). Not Kamehamenui 1 (sits in the trades over the
# top: E 29 mph g43 at 17:48 on 12-15) and not Crater Rd for the call (its
# drainage reads 145-180 deg); Crater Rd is logged beside for comparison.
LAUNCH_STATION = {"Treeline": "006HE", "Ferns": "KLFH1"}


@functools.cache
def _launch_horizons() -> dict:
    return json.loads((HERE / "tools" / "launch_horizons.json").read_text(encoding="utf-8"))


def _sun_el_az(t_utc: datetime, lat: float, lon: float) -> tuple:
    n, hr = t_utc.timetuple().tm_yday, t_utc.hour + t_utc.minute / 60
    g = 2 * math.pi / 365 * (n - 1 + (hr - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
           + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha, la = math.radians((hr * 60 + eot + 4 * lon) / 4 - 180), math.radians(lat)
    el = math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)))
    az = (math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(dec) * math.cos(la))) + 180) % 360
    return el, az


def launch_first_sun(day: str) -> dict:
    """{"Treeline": "HH:MM", "Ferns": "HH:MM"}: first minute the sun clears the
    terrain horizon at each launch (12-13: Treeline 08:16, Ferns 08:19)."""
    y, mo, d = map(int, day.split("-"))
    out = {}
    for name, h in _launch_horizons().items():
        for m in range(5 * 60, 11 * 60):
            t = datetime(y, mo, d, m // 60, m % 60, tzinfo=HST).astimezone(timezone.utc)
            el, az = _sun_el_az(t, h["lat"], h["lon"])
            if el > 0 and el >= float(np.interp(az, h["az"], h["horizon_deg"])):
                out[name] = f"{m // 60:02d}:{m % 60:02d}"
                break
    return out


def station_upslope_on(obs: pd.DataFrame, sid: str) -> str:
    """First of two reported steps in a row (15-minute vector means, 06:00-13:00)
    with the station's wind from 190-320 deg (upslope_since's sector, clear of
    the SSE drainage) at 0.5 mph or more (Waipoli Rd's upslope runs 1-2 mph)."""
    st = obs[obs.station_id == sid].dropna(subset=["wind_dir", "wind_mph"])
    st = st[st.observed.dt.hour.between(6, 12)]
    if st.empty:
        return ""
    r = np.radians(st.wind_dir)
    st = st.assign(t=st.observed.dt.floor("15min"), u=st.wind_mph * np.sin(r), v=st.wind_mph * np.cos(r))
    g = st.groupby("t")[["u", "v"]].mean()
    d = np.degrees(np.arctan2(g.u, g.v)) % 360
    ok = (d.between(190, 320) & (np.hypot(g.u, g.v) >= 0.5)).tolist()
    return next((f"{g.index[i]:%H:%M}" for i in range(len(ok) - 1) if ok[i] and ok[i + 1]), "")


# First upslope near Treeline (Sam, 12-27: "Rather than 'launchable' 'first
# upslope' would be better"; "add the Treeline line ... It should appear in
# Tomorrow and Today before upslope is detected"; "If the predicted time is
# passed, omit it. (Today)"). Expected = the middle of the last 14 logged days
# at Waipoli Rd, so it follows the season; 12-15..12-26 it was 09:45, 21 min
# off on average and 45 at most. Ferns stays logged only (Kula 1 is hourly).
TREELINE_DAYS, TREELINE_MIN_DAYS = 14, 5


def treeline_upslope_usual(day):
    """(expected, earliest, latest, days) as minutes of the day, or None."""
    log = pd.read_csv(FIRST_CLOUD_LOG, dtype=str)
    v = log[log.date < f"{day}"].tail(TREELINE_DAYS).station_upslope_treeline.dropna()
    v = sorted(int(t[:2]) * 60 + int(t[3:]) for t in v if t)
    if len(v) < TREELINE_MIN_DAYS:
        return None
    return int(round(float(np.median(v)) / 15) * 15), v[0], v[-1], len(v)


def upslope_expected_sub(now: datetime) -> str:
    """The line under "Not yet": the usual times still ahead, or nothing."""
    m, said = now.hour * 60 + now.minute, []
    h0, m0 = map(int, UPSLOPE_TYPICAL[now.month].split(":"))
    if m < h0 * 60 + m0:
        said.append(f"Usually starts around {UPSLOPE_TYPICAL[now.month]}")
    tl = safely(treeline_upslope_usual, now.date())
    if tl and m < tl[0]:
        said.append(f"First upslope near Treeline expected about {_hm(tl[0])}")
    return "".join(f'<div class="sub">{x}</div>' for x in said)


def log_puun_frames(now: datetime, obs: pd.DataFrame | None = None) -> None:
    from io import BytesIO
    from PIL import Image
    site, cam_id = PUUN_W
    j = requests.get(KEKOA_URL, params={"siteId": site}, timeout=30,
                     headers={**cv.HEAD, "Referer": f"https://weathercams.faa.gov/cameras/state/HI/cameraSite/{site}/summary"}).json()
    cam = next(c for c in j["payload"]["site"]["cameras"] if c["cameraId"] == cam_id)
    old = pd.read_csv(PUUN_FRAMES, dtype={"date": str, "time": str}) if PUUN_FRAMES.exists() else pd.DataFrame(
        columns=["date", "time", "bright", "far", "near", "in_cloud"])
    # A frame logged before the Kula column existed is read again while FAA still has it.
    done = old[old["valley_ground"].notna()] if "valley_ground" in old else old.iloc[0:0]
    seen = set(zip(done.date, done.time))
    new = []
    for im in cam.get("currentImages") or []:
        t = pd.Timestamp(im["imageDatetime"]).tz_convert(HST).tz_localize(None)
        key = (f"{t:%Y-%m-%d}", f"{t:%H:%M}")
        if key in seen:
            continue
        raw = requests.get(im["imageUri"], timeout=30).content
        if PUUN_SAVE and PUUN_SAVE_HOURS[0] <= key[1] <= PUUN_SAVE_HOURS[1]:
            f = PUUN_SAVE_DIR / key[0] / f"{key[1].replace(':', '')}.jpg"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(raw)
        a = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), float)
        mn, mx = a.min(axis=2), a.max(axis=2)
        white = (mn >= 185) & (mx - mn <= 35)
        new.append({"date": key[0], "time": key[1], "bright": round(float(a.mean()), 1),
                    "far": round(float(white[PUUN_FAR[0]:PUUN_FAR[1]].mean()), 4),
                    "near": round(float(white[PUUN_NEAR[0]:PUUN_NEAR[1]].mean()), 4),
                    "kula": round(float(white[PUUN_KULA_ROWS[0]:PUUN_KULA_ROWS[1], :PUUN_KULA_X].mean()), 4),
                    **dict(zip(("view", "detail"), _puun_view(a))),
                    "kula_ground": round(float(a.mean(axis=2)[PUUN_KULA_ROWS[0]:PUUN_KULA_ROWS[1], :PUUN_KULA_X][
                        ~white[PUUN_KULA_ROWS[0]:PUUN_KULA_ROWS[1], :PUUN_KULA_X]].mean()), 1),
                    "near_ground": round(float(np.concatenate([a.mean(axis=2)[PUUN_GROUND[0][0]:PUUN_GROUND[0][1], c0:c1]
                                                               for c0, c1 in PUUN_GROUND[1]], axis=1).mean()), 1),
                    "valley_ground": round(float(a.mean(axis=2)[PUUN_VALLEY[0][0]:PUUN_VALLEY[0][1],
                                                               PUUN_VALLEY[1][0]:PUUN_VALLEY[1][1]].mean()), 1),
                    "in_cloud": _puun_in_cloud(t),
                    # Bright exposure state (Sam, 12-17: "puuanianiau seems to have exposure
                    # glitches"): share of the lower sky clipped white; >= 0.25 = bright.
                    "sky_clip": round(float((a[230:290].min(axis=2) >= 250).mean()), 3)})
    allr = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    allr = allr.drop_duplicates(["date", "time"], keep="last")
    cut = f"{now - timedelta(days=30):%Y-%m-%d}"
    allr = allr[allr.date >= cut].sort_values(["date", "time"])
    allr.to_csv(PUUN_FRAMES, index=False)
    keep = f"{now - timedelta(days=PUUN_SAVE_DAYS):%Y-%m-%d}"
    for d in (PUUN_SAVE_DIR.iterdir() if PUUN_SAVE_DIR.exists() else []):
        if d.is_dir() and d.name < keep:
            shutil.rmtree(d, ignore_errors=True)
    day = f"{now:%Y-%m-%d}"
    today = allr[allr.date == day]
    if today.empty:
        return
    fc = first_cumulus_min(now)
    row = {"date": day, "puun_far": _first_cloud(today, "far", PUUN_FAR_MIN),
           "puun_near": _first_cloud(today, "near", PUUN_NEAR_MIN),
           "puun_kula": _first_cloud(today, "kula", PUUN_KULA_MIN, run=1),
           "page_first": "" if fc is None else f"{fc // 60:02d}:{fc % 60:02d}",
           "puun_frames": int((today.bright >= PUUN_DAY_BRIGHT).sum()),
           "puun_in_cloud": int((today.in_cloud.astype(str) == "1").sum()),
           "light_valley": _lit_time(today, "valley_ground"),
           "light_kula": _lit_time(today, "kula_ground"),
           "puun_fog": int((today["view"] == "fog").sum()) if "view" in today else "",
           "puun_veil": int((today["view"] == "veil").sum()) if "view" in today else ""}
    row["first_light_kekoa"] = safely(kekoa_first_light, day) or ""
    row["first_sun_kula_ag"] = safely(kula_ag_first_sun, day) or "" if now.hour >= 7 else ""
    ka = row["first_sun_kula_ag"]
    fk0 = row["puun_kula"]
    row["kula_ag_sun_to_kula_min"] = ((int(fk0[:2]) * 60 + int(fk0[3:])) - (int(ka[:2]) * 60 + int(ka[3:]))) if ka and fk0 else ""
    m = lambda hm: int(hm[:2]) * 60 + int(hm[3:])
    # The page's own drainage-end and upslope-on times beside the light (Sam,
    # 12-13: "Upslope should begin shortly after the cam calls" -> "add it to
    # the log. Experience tells me the timing is good"). Stations are read in
    # 15-minute steps and the upslope needs two of them, so +-15 min.
    up, drain = (safely(upslope_since, obs) or (None, None)) if obs is not None and len(obs) else (None, None)
    row["drainage_end"] = f"{drain:%H:%M}" if drain is not None else ""
    row["upslope_on"] = f"{up:%H:%M}" if up is not None else ""
    lk0 = row["light_kula"]
    row["light_to_drainage_end_min"] = m(row["drainage_end"]) - m(lk0) if lk0 and row["drainage_end"] else ""
    row["light_to_upslope_min"] = m(row["upslope_on"]) - m(lk0) if lk0 and row["upslope_on"] else ""
    lv, lk, fk = row["light_valley"], row["light_kula"], row["puun_kula"]
    row["valley_to_kula_light_min"] = m(lk) - m(lv) if lv and lk else ""
    row["light_to_kula_min"] = m(fk) - m(lk) if lk and fk else ""
    sun = safely(launch_first_sun, day) or {}
    for name, sid in LAUNCH_STATION.items():
        k = name.lower()
        fs = sun.get(name, "")
        su = (safely(station_upslope_on, obs, sid) or "") if obs is not None and len(obs) else ""
        row[f"first_sun_{k}"], row[f"station_upslope_{k}"] = fs, su
        row[f"launchable_{k}"] = max(fs, su) if fs and su else ""
    row["station_upslope_crater_rd"] = ((safely(station_upslope_on, obs, "052HE") or "")
                                        if obs is not None and len(obs) else "")
    log = pd.read_csv(FIRST_CLOUD_LOG, dtype=str) if FIRST_CLOUD_LOG.exists() else pd.DataFrame(columns=list(row))
    log = pd.concat([log[log.date != day], pd.DataFrame([row])], ignore_index=True).sort_values("date")
    log.to_csv(FIRST_CLOUD_LOG, index=False)


# Cloud triangulation log (Sam, 2026-12-17: "build the triangulation log"; the
# hope: "off slope calcs might be developed"). Each Kekoa South frame from 07:00
# to 17:30 is paired with the Puunianiau West frame within 4 minutes; every
# cloud in one is paired with every cloud in the other (tools/triang.py) and the
# pairings whose two heights agree within 200 ft are logged, with how many
# other pairings would also agree ("alternatives": 0 = clean). On the blind test
# agreement threw out every decoy but also kept two pairs Sam rejected, so
# nothing here is used on the page; the saved frames are for Sam to confirm
# pairs one at a time. Logged only.
# OFF 2026-12-21 (Sam: "turn them off"): five days gave three clean pairs, and cloud matching
# between the two cameras did no better than frames paired from the wrong times.
TRI_ON = False
TRI_LOG = HERE / "docs" / "tri_log.csv"            # one row per agreeing pairing
TRI_PAIRS = HERE / "docs" / "tri_pairs.csv"        # one row per frame pair checked
TRI_SAVE_DIR = HERE / "frames" / "tri"             # Kekoa crop (x 300-1900, y 120-760) + Puunianiau frame
TRI_HOURS = ("07:00", "17:30")
TRI_KEEP_DAYS = 30
TRI_PER_BUILD = 8           # frame pairs read per build, oldest first (FAA keeps ~5 h of frames)
TRI_SAVE_PER_DAY = 12       # frame pairs saved a day (~110-170 KB each; git keeps them all)
# puun_bright: Puunianiau's sudden bright-exposure frames (lower sky clipped white,
# 0.43-0.50 on 12-17's clear morning vs 0.00-0.05). An overcast afternoon also
# clips that sky gradually (12-17: 0.11 -> 0.40 by 14:19), so read the flag with
# the view and the trend; puun_clip is logged raw for re-tuning.


@functools.cache
def _faa_site(site_id: int) -> dict:
    r = requests.get(KEKOA_URL, params={"siteId": site_id}, timeout=30,
                     headers={**cv.HEAD, "Referer": f"https://weathercams.faa.gov/cameras/state/HI/cameraSite/{site_id}/summary"})
    r.raise_for_status()
    return (r.json().get("payload") or {}).get("site", {})


def log_triangulation(now: datetime) -> None:
    from io import BytesIO
    from PIL import Image
    sys.path.insert(0, str(HERE / "tools"))
    import triang

    def frames(site: dict, cam_id: int) -> dict:
        cam = next((c for c in site.get("cameras") or [] if c.get("cameraId") == cam_id), {})
        return {pd.Timestamp(im["imageDatetime"]).tz_convert(HST).tz_localize(None).floor("min"): im["imageUri"]
                for im in cam.get("currentImages") or []}

    kf, pf = frames(kekoa_site(), KEKOA_SOUTH), frames(_faa_site(PUUN_W[0]), PUUN_W[1])
    if not kf or not pf:
        return
    old = pd.read_csv(TRI_PAIRS, dtype=str) if TRI_PAIRS.exists() else pd.DataFrame(columns=["date", "kekoa"])
    seen = set(zip(old.date, old.kekoa))
    todo = []
    for tk in sorted(kf):
        if not (TRI_HOURS[0] <= f"{tk:%H:%M}" <= TRI_HOURS[1]) or (f"{tk:%Y-%m-%d}", f"{tk:%H:%M}") in seen:
            continue
        tp = min(pf, key=lambda t: abs(t - tk))
        if abs((tp - tk).total_seconds()) <= triang.MAX_DT_MIN * 60:
            todo.append((tk, tp))
    pairs, rows = [], []
    for tk, tp in todo[:TRI_PER_BUILD]:
        kraw = requests.get(kf[tk], timeout=30).content
        praw = requests.get(pf[tp], timeout=30).content
        kim = Image.open(BytesIO(kraw)).convert("RGB")
        ka, pa = np.asarray(kim), np.asarray(Image.open(BytesIO(praw)).convert("RGB"))
        view = _puun_view(pa.astype(float))[0]
        clip = triang.puun_clip(pa)
        m = triang.match(ka, pa) if view in ("clear", "veil") and ka.mean() >= 60 else None
        day, kt, pt = f"{tk:%Y-%m-%d}", f"{tk:%H:%M}", f"{tp:%H:%M}"
        found = m["pairs"] if m else []
        pairs.append({"date": day, "kekoa": kt, "puun": pt, "dt_min": round((tp - tk).total_seconds() / 60, 1),
                      "puun_view": view, "puun_clip": round(clip, 3),
                      "puun_bright": 1 if clip >= triang.PUUN_BRIGHT_CLIP else 0,
                      "kekoa_clouds": m["kekoa_clouds"] if m else "", "puun_clouds": m["puun_clouds"] if m else "",
                      "pairings": len(found), "clean": sum(p["alternatives"] == 0 for p in found)})
        for p in found:
            rows.append({"date": day, "kekoa": kt, "puun": pt,
                         "lat": round(p["lat"], 4), "lon": round(p["lon"], 4), "ground_ft": round(p["ground_ft"]),
                         "kekoa_ft": round(p["kekoa_ft"]), "puun_ft": round(p["puun_ft"]),
                         "diff_ft": round(p["puun_ft"] - p["kekoa_ft"]),
                         "kekoa_mi": round(p["kekoa_mi"], 2), "puun_mi": round(p["puun_mi"], 2),
                         "alternatives": p["alternatives"],
                         "width_kekoa_m": round(p["width_kekoa_m"]), "width_puun_m": round(p["width_puun_m"]),
                         "kekoa_x": round(p["k"]["bx"]), "kekoa_y": p["k"]["base"],
                         "puun_x": round(p["p"]["bx"]), "puun_y": p["p"]["base"],
                         "puun_bright": 1 if clip >= triang.PUUN_BRIGHT_CLIP else 0})
        d = TRI_SAVE_DIR / day
        if found and len(list(d.glob("*_kekoa.jpg")) if d.exists() else []) < TRI_SAVE_PER_DAY:
            d.mkdir(parents=True, exist_ok=True)
            y0, y1, x0, x1 = triang.KEKOA_BOX
            kim.crop((x0, y0, x1, y1)).save(d / f"{kt.replace(':', '')}_kekoa.jpg", "JPEG", quality=85)
            (d / f"{pt.replace(':', '')}_puun.jpg").write_bytes(praw)
    if pairs:
        pd.concat([old, pd.DataFrame(pairs)], ignore_index=True).to_csv(TRI_PAIRS, index=False)
    if rows:
        log = pd.read_csv(TRI_LOG, dtype=str) if TRI_LOG.exists() else pd.DataFrame()
        pd.concat([log, pd.DataFrame(rows)], ignore_index=True).to_csv(TRI_LOG, index=False)
    keep = f"{now - timedelta(days=TRI_KEEP_DAYS):%Y-%m-%d}"
    for d in (TRI_SAVE_DIR.iterdir() if TRI_SAVE_DIR.exists() else []):
        if d.is_dir() and d.name < keep:
            shutil.rmtree(d, ignore_errors=True)


def camera_now(camera: str):
    """True/False: the camera's latest confident reading (within 40 min) puts
    it in cloud; None if there is none."""
    if not CAMERA_LOG.exists():
        return None
    c = pd.read_csv(CAMERA_LOG)
    c = c[(c.camera == camera) & (c.confidence >= CAM_MIN_CONFIDENCE)]
    if c.empty:
        return None
    last = c.iloc[-1]
    if pd.Timestamp(last.time) < datetime.now(HST).replace(tzinfo=None) - timedelta(minutes=40):
        return None
    return bool(last.vis_mi < CAM_IN_CLOUD_MI)


def camera_cloud_minutes(day: str, camera: str):
    """Minutes, 09:00-16:00, the camera's analytics put it in cloud (None if no data)."""
    if not CAMERA_LOG.exists():
        return None
    c = pd.read_csv(CAMERA_LOG)
    c = c[(c.camera == camera) & c.time.str.startswith(day)]
    c = c[(c.time.str[11:16] >= "09:00") & (c.time.str[11:16] < "16:00")]
    if len(c) < 12:
        return None
    ok = c[c.confidence >= CAM_MIN_CONFIDENCE]
    return int(10 * (ok.vis_mi < CAM_IN_CLOUD_MI).sum())


def summit_spill(now: datetime, obs: pd.DataFrame):
    """{"su_rh", "su_dir", "dew"} for P8 once the 08:59 summit reading is in
    (Mesonet runs ~15 min behind): the Summit station 07:00-08:59 and whether
    Kula Ag started saturated (95%+ at 06:00-06:59)."""
    if now.hour * 60 + now.minute < 9 * 60 + 15:
        return None
    r = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids="0153",
                    var_ids="RH_1_Avg,WDrs_1_Avg,WS_1_Avg",
                    start_date=f"{now:%Y-%m-%d}T07:00:00-10:00", end_date=f"{now:%Y-%m-%d}T08:59:59-10:00",
                    row_mode="json", limit=5000)
    x = pd.DataFrame(r)
    x["value"] = pd.to_numeric(x.value)
    v = x.pivot_table(index="timestamp", columns="variable", values="value")
    rad = np.radians(v.WDrs_1_Avg)
    u, vv = float((v.WS_1_Avg * np.sin(rad)).mean()), float((v.WS_1_Avg * np.cos(rad)).mean())
    ka = obs[(obs.station_id == "001HI") & (obs.observed.dt.hour == 6)] if len(obs) else obs
    dew = bool(len(ka) and float(_rh(ka.temp_f, ka.dew_f).mean()) >= 95)
    return {"su_rh": float(v.RH_1_Avg.mean()), "su_dir": float(np.degrees(np.arctan2(u, vv)) % 360), "dew": dew}


def log_patterns(now: datetime, fired: list) -> dict:
    """{id: first HH:MM it fired today}, kept for the day's scorecard."""
    today = f"{now:%Y-%m-%d}"
    try:
        log = json.loads(PATTERN_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    seen = log.get("fired", {}) if log.get("date") == today else {}
    for pid, _, _ in fired:
        seen.setdefault(pid, f"{now:%H:%M}")
    PATTERN_LOG.write_text(json.dumps({"date": today, "fired": seen}), encoding="utf-8")
    return seen
# Per-station forecast vs measured LCL, for a per-station forecast base once
# 6-8 weeks are logged (Sam, 2026-10-16: test on 31 days had per-station
# corrections ~12% better than the flat +400, but too few days to trust).
SCORE_STATIONS = HERE / "docs" / "scorecard_stations.csv"
STATION_DAYS_NEEDED = 42
REVIEW_SUMMARY = HERE / "docs" / "review_summary.json"


def _replace_day(path, rows: list, day: str) -> None:
    old = pd.read_csv(path, dtype={"date": str}) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old.date != day]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)


# The page's own calls, kept for the monthly check (monthly.py): what the
# Forecast panel said the evening before each day.
CALLS_LOG = HERE / "docs" / "calls_log.json"


def log_call_ft(day, key: str, v) -> None:
    """The morning number (ft_am), overwritten each build until the upslope
    starts, so the last one before it stands."""
    log = json.loads(CALLS_LOG.read_text(encoding="utf-8"))
    log.setdefault(f"{day}", {})[key] = v
    CALLS_LOG.write_text(json.dumps(log, indent=0), encoding="utf-8")


# Season against RRFS, kept from 11-11 on for fuzzy reasoning (Sam, 11-10:
# "Season says A but RRFS says B"; "Let's start this section clean. Tomorrow
# and forward."). Each evening, until 18:00 like the call: the season's number,
# RRFS's own answer (its Kula Ag air lifted, 11:00-14:00), its lid (strongest
# inversion 3,500-10,000 ft: base, warming, drying), how high its moist layer
# reaches under the lid, its humidity aloft and low-level wind, and the recent
# camera-minus-call. The wrap-up adds what the day did. Nothing on the page
# uses it yet; rules get built and tested on these days only.
FUZZY_LOG = HERE / "docs" / "fuzzy_log.json"
FUZZY_MOIST_SPREAD_F = 5.0
FUZZY_LEVELS = (3162, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 8000, 9000, 10000)
P9_RH, P9_TOP_FT, P9_LOWER_FT = 85, 4500, 300


def _fuzzy_read() -> dict:
    try:
        return json.loads(FUZZY_LOG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def log_fuzzy_inputs(now: datetime, day, cap, season_ft) -> None:
    log = _fuzzy_read()
    old = log.get(f"{day}") or {}
    if str(old.get("made", "")) >= f"{day - timedelta(days=1)} 18:00":
        return
    rec = {"made": f"{now:%Y-%m-%d %H:%M}", "season_ft": season_ft}
    if cap:
        prof = _profiles(cap)
        rec["rrfs_run"] = f"{sd.run_time(cap):%Y-%m-%d %HZ}"
        lcl, surf = [], []
        for h in (11, 12, 13, 14):
            k = pd.Timestamp(f"{day} {h:02d}:00").tz_localize(HST).tz_convert("UTC")
            near = min(prof, key=lambda t: abs(t - k))
            if abs(near - k) > pd.Timedelta("90min"):
                continue
            t = prof[near].sort_values("height_ft")
            tt = float(np.interp(RELEASE_FT, t.height_ft, t.temp_c)) * 1.8 + 32
            td = float(np.interp(RELEASE_FT, t.height_ft, t.dewpoint_c)) * 1.8 + 32
            lcl.append(RELEASE_FT + (tt - td) / 4.4 * 1000)
            surf.append((tt, td))
            if h == 12:
                q = t.assign(temp_f=t.temp_c * 1.8 + 32, dewpoint_f=t.dewpoint_c * 1.8 + 32)
                inv = sd.inversion(q, floor_ft=3500)
                if inv:
                    rec.update(cap_base_ft=round(float(inv["base_ft"]), -1), cap_top_ft=round(float(inv["top_ft"]), -1),
                               cap_warming_f=round(float(inv["warming_f"]), 1), cap_drying_f=round(float(inv["drying_f"]), 1))
                # The humidity at each height (Sam, 11-10: "My main concern is the Rh
                # values" -- temperature and dew point close together through the
                # low layer; the 5-7k average blurs it).
                prof_rh = {}
                for z in FUZZY_LEVELS:
                    tz = float(np.interp(z, q.height_ft, q.temp_c)); dz = float(np.interp(z, q.height_ft, q.dewpoint_c))
                    if dz > -100:
                        prof_rh[str(z)] = round(100 * math.exp(17.625 * dz / (243.04 + dz) - 17.625 * tz / (243.04 + tz)))
                rec["rh_by_ft"] = prof_rh
                # P9 candidate "Moist low layer", tracked silently (Sam, 11-10: "At best,
                # perhaps a 'warning' of low base tomorrow. Against the seasonal";
                # "We'll track it for a while"): RRFS >= 85% from Kula Ag's height to
                # at least 4,500 ft. Hit if the day's midday base comes in 300+ ft
                # under the season's number (log_fuzzy_outcome).
                top = None
                for z in FUZZY_LEVELS:
                    if prof_rh.get(str(z), 0) >= P9_RH:
                        top = z
                    else:
                        break
                rec["p9_moist_to_ft"] = top
                rec["p9_fires"] = bool(top and top >= P9_TOP_FT)
                below = q[(q.height_ft >= RELEASE_FT) & (q.height_ft <= (inv["base_ft"] if inv else 10000))
                          & (q.temp_f - q.dewpoint_f <= FUZZY_MOIST_SPREAD_F)]
                rec["moist_top_ft"] = round(float(below.height_ft.max()), -1) if len(below) else None
                try:
                    import history
                    a = history.airmass(q)
                    rec.update(wdir_low=a.get("wdir_low"), wspd_low=a.get("wspd_low"))
                except Exception:
                    pass
        if lcl:
            rec["rrfs_parcel_ft"] = round(sum(lcl) / len(lcl), -1)
            rec["rrfs_kula_t_f"] = round(sum(x for x, _ in surf) / len(surf), 1)
            rec["rrfs_kula_td_f"] = round(sum(y for _, y in surf) / len(surf), 1)
        air = safely(airmass_noon, cap, day)
        if air:
            rec.update({k: round(v) for k, v in air.items()})
    rv = safely(recent_evening_variance, day)
    if rv:
        rec["recent_cam_minus_call"] = [x for _, x, _ in rv["days"]]
    log[f"{day}"] = {**{k: v for k, v in old.items() if k.startswith("obs_")}, **rec}
    keep = sorted(log)[-200:]
    FUZZY_LOG.write_text(json.dumps({k: log[k] for k in keep}, indent=0), encoding="utf-8")


def log_fuzzy_outcome(now: datetime) -> None:
    """What the day did, from the camera's 1-hour line (derived when no camera)."""
    day = f"{now:%Y-%m-%d}"
    log = _fuzzy_read()
    if day not in log:
        return
    cam = camera_points(now)
    line = camera_smooth(cam) if len(cam) >= VAR_MIN_FRAMES else []
    at = lambda m: min((q for q in line if abs(q[0] - m) <= 20), key=lambda q: abs(q[0] - m), default=[0, None])[1]
    mid = [v for m, v in line if 660 <= m <= 840]
    rec = {"obs_source": "camera" if mid else None,
           "obs_mid_ft": round(sum(mid) / len(mid), -1) if mid else None,
           "obs_max_ft": round(max(v for _, v in line), -1) if line else None,
           "obs_12_ft": at(720), "obs_15_ft": at(900), "obs_first_cu": (json.loads(RIDGE_FILE.read_text(encoding="utf-8"))
                                                                      .get("first_cloud") if RIDGE_FILE.exists() else None)}
    if not mid:
        try:
            dl = json.loads(DERIVED_LOG.read_text(encoding="utf-8"))
            v = [p[0] for m, p in dl.get("points", {}).items() if dl.get("date") == day and 660 <= int(m) <= 840]
            if v:
                rec.update(obs_source="derived", obs_mid_ft=round(sum(v) / len(v), -1))
        except Exception:
            pass
    if rec.get("obs_mid_ft") is not None and log[day].get("season_ft"):
        rec["obs_low_vs_season"] = rec["obs_mid_ft"] <= log[day]["season_ft"] - P9_LOWER_FT
        if log[day].get("p9_fires") is not None:
            rec["p9_hit"] = bool(log[day]["p9_fires"]) == rec["obs_low_vs_season"]
    log[day] = {**log[day], **rec}
    FUZZY_LOG.write_text(json.dumps(log, indent=0), encoding="utf-8")


def log_call(day, base: str, thermal: str, now: datetime, base_ft=None, extra=None) -> None:
    try:
        log = json.loads(CALLS_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    # The scored call is the one standing at 18:00 the evening before, when
    # pilots plan (Sam, 2026-10-20: "use 1800"); later runs no longer replace
    # it. Before 18:00 each build updates it, so a missed evening still leaves
    # the latest daytime call.
    old = log.get(f"{day}") or {}
    if str(old.get("made", "")) >= f"{day - timedelta(days=1)} 18:00":
        return
    log[f"{day}"] = {**old, "base": base, "rule": CALL_RULE.get(f"{day}"), "thermal": thermal,
                     "made": f"{now:%Y-%m-%d %H:%M}", "ft": base_ft, **(extra or {})}
    keep = sorted(log)[-120:]
    CALLS_LOG.write_text(json.dumps({k: log[k] for k in keep}, indent=0), encoding="utf-8")


# Accuracy (Sam, 2026-10-23: "develop an accuracy number for base and
# thermal. If pilot thermal reports are ever implemented they will govern").
# The evening call against the day. Truth, best first: pilot reports
# (docs/pilot_reports.csv: date, base_ft, thermal -- any day there overrides),
# then for the base the Kekoa camera (3+ readings 11:00-14:00; within ~120 ft of
# Sam's blind calls where derived ran 730 low, 10-23), then derived.
PILOT_REPORTS = HERE / "docs" / "pilot_reports.csv"
ACC_MIN_DAYS = 10          # scored days before the review suggests anything
ACC_MIN_RULE = 8           # firings before a rule's stated chance is questioned
ACC_CAMERA_DAYS = 14       # camera days before suggesting the derived correction (a first fit;
                           # refit each season)
ACC_SEASONAL_FROM = datetime(2026, 12, 1).date()   # weekly digest until then, seasonal after
RULE_SAID = {"B1": 0.80, "B2": 0.65, "B3": 0.50, "B4": 0.45}
CAMERA_BASE_DAYS = 3
ACCURACY_DAYS = 30
BASE_WITHIN_FT = 500
THERMAL_ORDER = {"Flat": 0, "Light": 1, "Moderate": 2, "Strong": 3, "Boom!": 3}


def day_truth(day: str) -> dict:
    """{'base': ft, 'base_from': ..., 'thermal': word, 'thermal_from': ...} for a past day."""
    out = {}
    try:
        p = pd.read_csv(PILOT_REPORTS, dtype={"date": str})
        p = p[p.date == day]
        if "base_ft" in p and p.base_ft.notna().any():
            out["base"], out["base_from"] = float(p.base_ft.mean()), "pilots"
        if "thermal" in p and p.thermal.notna().any():
            out["thermal"], out["thermal_from"] = p.thermal.dropna().mode().iloc[0], "pilots"
    except (OSError, ValueError):
        pass
    if "base" not in out:
        try:
            c = pd.read_csv(CAMERA_BASE_LOG, dtype={"date": str})
            v = c[(c.date == day) & c.time.between("11:00", "14:00")].camera_ft.dropna()
            if len(v) >= CAMERA_BASE_DAYS:
                out["base"], out["base_from"] = float(v.mean()), "camera"
        except (OSError, ValueError):
            pass
    if "base" not in out:
        try:
            h = pd.read_csv(SCORE_HOURS, dtype={"date": str})
            v = h[(h.date == day) & h.hour.between(11, 14)].derived.dropna()
            if len(v) >= 2:
                out["base"], out["base_from"] = float(v.mean()), "derived"
        except (OSError, ValueError):
            pass
    if "thermal" not in out:
        try:
            d = pd.read_csv(SCORE_DAYS, dtype={"date": str, "word": str}, keep_default_na=False)
            w = d[d.date == day].word
            if len(w) and w.iloc[0]:
                out["thermal"], out["thermal_from"] = w.iloc[0], "measured"
        except (OSError, ValueError):
            pass
    return out


def day_derived(day: str):
    try:
        h = pd.read_csv(SCORE_HOURS, dtype={"date": str})
    except (OSError, ValueError):
        return None
    v = h[(h.date == day) & h.hour.between(11, 14)].derived.dropna()
    return float(v.mean()) if len(v) >= 2 else None


def accuracy(now: datetime, days: int | None = None) -> dict:
    """Over the last ACCURACY_DAYS days before today: base (n, within, typical
    miss) and thermal (n, right, within one)."""
    try:
        calls = json.loads(CALLS_LOG.read_text(encoding="utf-8"))
    except Exception:
        return {}
    first = f"{now.date() - timedelta(days=days or ACCURACY_DAYS)}"
    base, therm, src, rules_rec, cam_gap = [], [], set(), {}, []
    for day, c in calls.items():
        if not (first <= day < f"{now.date()}"):
            continue
        t = day_truth(day)
        if c.get("ft") and "base" in t:
            base.append(c["ft"] - t["base"])
            src.add(t["base_from"])
        if "base" in t and c.get("rule"):
            cat = rules.category(t["base"], int(day[5:7]))
            want = "low" if c["rule"] == "B1" else "high"
            rules_rec.setdefault(c["rule"], []).append(cat == want)
        if t.get("base_from") == "camera":
            d = day_derived(day)
            if d is not None:
                cam_gap.append(d - t["base"])
        f, m = THERMAL_ORDER.get(c.get("thermal")), THERMAL_ORDER.get(t.get("thermal"))
        if f is not None and m is not None:
            therm.append(f - m)
            src.add(t["thermal_from"])
    ab = [abs(e) for e in base]
    return {"base_n": len(base), "base_within": sum(e <= BASE_WITHIN_FT for e in ab),
            "base_typical": round(float(np.mean(ab)), -1) if base else None,
            "base_bias": round(float(np.mean(base)), -1) if base else None,
            "thermal_n": len(therm), "thermal_right": sum(e == 0 for e in therm),
            "thermal_within_one": sum(abs(e) <= 1 for e in therm),
            "thermal_bias": round(float(np.mean(therm)), 2) if therm else None,
            "rules": {k: [sum(v), len(v)] for k, v in rules_rec.items()},
            "camera_days": len(cam_gap), "derived_minus_camera": round(float(np.mean(cam_gap)), -1) if cam_gap else None,
            "pilots": "pilots" in src}


# Afternoon trend (Sam, 11-10: "General trend scoring sounds like a good
# idea"): rising / holding / falling from 12:00 to 15:00 by the camera's 1-hour
# line, +-TREND_HOLD_FT, against the usual day for the month (what the evening
# and 10:00 lines carry). Until the shape varies by flow, the forecast trend is
# the month's, so this says how often the month's usual trend happened.
TREND_HOLD_FT = 200


def _trend_word(ch: float) -> str:
    return "rising" if ch > TREND_HOLD_FT else "falling" if ch < -TREND_HOLD_FT else "holding"


def trend_score(now: datetime):
    """(right, days) over the last ACCURACY_DAYS, or None."""
    c = pd.read_csv(CAMERA_BASE_LOG, dtype={"date": str, "time": str}).dropna(subset=["camera_ft"])
    first = f"{now.date() - timedelta(days=ACCURACY_DAYS)}"
    right = n = 0
    for d, g in c[(c.date >= first) & (c.date < f"{now:%Y-%m-%d}")].groupby("date"):
        pts = sorted([int(t[:2]) * 60 + int(t[3:5]), float(v)] for t, v in zip(g.time, g.camera_ft))
        line = camera_smooth(pts)
        at = {}
        for target in (720, 900):
            near = [q for q in line if abs(q[0] - target) <= 20]
            if near:
                at[target] = min(near, key=lambda q: abs(q[0] - target))[1]
        if len(at) < 2:
            continue
        vs_level, _ = day_shape(datetime.strptime(d, "%Y-%m-%d"))
        n += 1
        right += _trend_word(at[900] - at[720]) == _trend_word(vs_level[15] - vs_level[12])
    return (right, n) if n else None


def accuracy_line(now: datetime) -> str:
    a = accuracy(now)
    if not a or not (a["base_n"] or a["thermal_n"]):
        return ""
    parts = []
    if a["base_n"]:
        parts.append(f"cloudbase within {BASE_WITHIN_FT} ft on {a['base_within']} of {a['base_n']} days "
                     f"(typical miss {a['base_typical']:,.0f} ft)")
    else:
        parts.append("cloudbase scored from 24 October (tested on 1,000 past days: within 500 ft on 2 days in 3)")
    tr = safely(trend_score, now)
    if tr:
        parts.append(f"afternoon trend (rising, holding or falling, 12:00 to 15:00) right on {tr[0]} of {tr[1]}")
    if a["thermal_n"]:
        parts.append(f"thermals right on {a['thermal_right']} of {a['thermal_n']}, "
                     f"within one step on {a['thermal_within_one']}")
    src = "pilot reports where there are any, otherwise " if a["pilots"] else ""
    return (f'<div class="sub">Accuracy, last {ACCURACY_DAYS} days, the yesterday call against the day: '
            f"{'; '.join(parts)}. Scored against {src}the camera and stations.</div>")


def rules_line() -> str:
    """A quiet line saying the rules are still being checked (monthly.py)."""
    st = rules.status()
    if not st.get("checked"):
        return ""
    when = datetime.strptime(st["checked"], "%Y-%m")
    off = [f"{rules.RULES[k]['name']}" for k, v in st.get("rules", {}).items()
           if not v.get("active", True) and k in rules.RULES]
    tail = "all holding" if not off else "switched off: " + ", ".join(off)
    # "checked" is the month scored; the run is early the next month (the 5th),
    # so the line dates the run (Sam, 11-16: "Should it not be dated November?").
    ran = (when.replace(day=28) + timedelta(days=5)).replace(day=1)
    return f'<div class="sub">Forecast rules last checked {ran:%B %Y}: {tail}.</div>'


def write_scorecard(obs, now, up, end, word, entries) -> None:
    day = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    d = f"{day:%Y-%m-%d}"
    try:
        mf = json.loads(MORNING_BASE_FILE.read_text(encoding="utf-8"))
        mf = mf if mf.get("date") == d else {}
    except Exception:
        mf = {}
    core = _core(obs)
    core = core[core.observed.dt.date == day.date()].copy()
    core["h"] = core.observed.dt.hour
    derived = (core.groupby(["h", "station_id"]).lcl_ft.mean().groupby("h").median()
               if len(core) else pd.Series(dtype=float))
    # Logged for later (Sam, 2026-10-17): the mean of the two highest core
    # stations reporting each hour -- best of five methods against his 13
    # sightings (330 ft typical miss vs the median's 395), not yet the page's.
    if len(core):
        hs = core.groupby(["h", "station_id"]).agg(lcl=("lcl_ft", "mean"), elev=("elev_ft", "first")).reset_index()
        top2 = hs.sort_values("elev", ascending=False).groupby("h").head(2).groupby("h").lcl.mean()
    else:
        top2 = pd.Series(dtype=float)
    ka = obs[(obs.station_id == "001HI") & (obs.observed.dt.date == day.date())]
    ka_t = ka.groupby(ka.observed.dt.hour).temp_f.mean()
    ka_td = ka.groupby(ka.observed.dt.hour).dew_f.mean()
    sun = {}
    try:
        got = [(t, w) for t, st, w in _retrying(sampler.read_mesonet_sun)(day + timedelta(hours=9), day + timedelta(hours=16))
               if st.name == "Kula Ag"]
        sx = pd.DataFrame(got, columns=["t", "w"])
        sx["clear"] = mesonet.clear_sky(pd.DatetimeIndex(sx.t).tz_localize(HST))
        sun = {h: g.w.sum() / g.clear.sum() for h, g in sx.groupby(sx.t.dt.hour) if g.clear.sum() > 50}
    except Exception:
        pass
    try:
        _dl = json.loads(DERIVED_LOG.read_text(encoding="utf-8"))
        shown = {int(k): v[0] for k, v in _dl.get("points", {}).items()} if _dl.get("date") == d else {}
    except Exception:
        shown = {}
    try:
        fl = json.loads(FORECAST_LATEST_FILE.read_text(encoding="utf-8"))
        fl = fl.get("hours", {}) if fl.get("date") == d else {}
    except Exception:
        fl = {}
    hrs = []
    for h in range(9, 16):
        fb = mf.get("hours", {}).get(str(h))
        hrs.append({"date": d, "hour": h,
                    "fc_base": fb, "fc_base_raw": None if fb is None else fb - FORECAST_BASE_LOW_FT,
                    "fc_base_latest": fl.get(str(h)),
                    "derived": None if h not in derived.index else round(float(derived[h]), -1),
                    "derived_top2": None if h not in top2.index else round(float(top2[h]), -1),
                    "derived_shown": shown.get(h * 60),
                    "inv_base": (mf.get("inv") or {}).get(str(h), [None, None])[0],
                    "inv_top": (mf.get("inv") or {}).get(str(h), [None, None])[1],
                    "fc_capped": (None if fb is None else
                                  min(fb, (mf.get("inv") or {}).get(str(h), [None, 1e9])[1])
                                  if (mf.get("inv") or {}).get(str(h)) and fb >= (mf.get("inv") or {})[str(h)][0]
                                  else fb),
                    "fc_temp": mf.get("temp", {}).get(str(h)), "temp": None if h not in ka_t.index else round(float(ka_t[h]), 1),
                    "fc_dew": mf.get("dew", {}).get(str(h)), "dew": None if h not in ka_td.index else round(float(ka_td[h]), 1),
                    "sun": None if h not in sun else round(float(sun[h]), 2)})
    _replace_day(SCORE_HOURS, hrs, d)

    fcs = mf.get("stations") or {}
    per = (core.groupby(["station_id", "h"]).lcl_ft.mean() if len(core) else pd.Series(dtype=float))
    srows = [{"date": d, "hour": h, "station_id": st.id,
              "fc_lcl": (fcs.get(st.id) or {}).get(str(h)),
              "lcl": None if (st.id, h) not in per.index else round(float(per[(st.id, h)]), -1)}
             for st in core_stations() for h in range(9, 16)]
    _replace_day(SCORE_STATIONS, srows, d)

    # Did summit cloud come over? Summit near saturation on an easterly while
    # Kula Ag's sun halved from late morning to its worst afternoon hour.
    intrusion = None
    try:
        r = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids="0153",
                        var_ids="RH_1_Avg,WDrs_1_Avg,WS_1_Avg",
                        start_date=f"{d}T13:00:00-10:00", end_date=f"{d}T16:00:00-10:00",
                        row_mode="json", limit=5000)
        x = pd.DataFrame(r)
        x["value"] = pd.to_numeric(x.value)
        v = x.pivot_table(index="timestamp", columns="variable", values="value")
        east = float((v.WS_1_Avg * np.sin(np.radians(v.WDrs_1_Avg))).mean()) > 0
        early = np.mean([sun[h] for h in (11, 12) if h in sun]) if any(h in sun for h in (11, 12)) else None
        worst = min([sun[h] for h in (14, 15) if h in sun], default=None)
        if early is not None and worst is not None:
            intrusion = bool(v.RH_1_Avg.max() >= 93 and east and early >= 0.5 and worst <= early / 2)
    except Exception:
        pass
    dropped = sum(1 for e in entries if e.get("dropped"))
    ph = obs[(obs.station_id == "002HI") & (obs.observed.dt.date == day.date())
             & obs.observed.dt.hour.between(9, 15)]
    ph_cloud = (int(10 * (_rh(ph.temp_f, ph.dew_f) >= 95).groupby(ph.observed.dt.floor("10min")).max().sum())
                if len(ph) else None)
    rh_cloud = int(60 * sum(1 for r in hrs if r["derived"] is not None and r["derived"] <= 3300))
    if not word and SCORE_DAYS.exists():           # never blank a word already kept (11-14)
        try:
            old = pd.read_csv(SCORE_DAYS, dtype={"date": str, "word": str}, keep_default_na=False)
            old = old[old.date == d].word
            word = old.iloc[0] if len(old) and old.iloc[0] else word
        except Exception:
            pass
    _replace_day(SCORE_DAYS, [{
        "date": d, "word": word, "fc_morning_made": mf.get("made"), "fc_sun": mf.get("sun"),
        "summit_alert": mf.get("summit_push"), "intrusion": intrusion,
        "upslope": None if up is None else f"{up:%H:%M}", "upslope_end": None if end is None else f"{end:%H:%M}",
        "line_updates": len(entries), "line_updates_with_dropped": dropped,
        "patterns": " ".join(f"{k}@{v}" for k, v in sorted(_patterns_today(d).items())),
        "cam_puunianiau_cloud_min": camera_cloud_minutes(d, "Puunianiau"), "parkhq_cloud_min": ph_cloud,
        "cam_redhill_cloud_min": camera_cloud_minutes(d, "Red Hill"), "derived_low_min": rh_cloud,
        "base_phase2": " ".join(f"{a}-{b or ''}" for a, b in PHASE.get("intervals", [])) if PHASE.get("date") == d else "",
        **_call_scores(d, hrs)}], d)


def _call_scores(d: str, hrs: list) -> dict:
    """The evening-before calls for day d against what it did."""
    try:
        call = json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(d, {})
    except Exception:
        call = {}
    by_h = {r["hour"]: r["derived"] for r in hrs if r["derived"] is not None}
    mid = [by_h[h] for h in (11, 12, 13, 14) if h in by_h]
    fired = _patterns_today(d).get("P6")
    fell = None
    if fired:
        h0 = int(fired[:2])
        if h0 in by_h and 15 in by_h:
            fell = bool(by_h[15] - by_h[h0] <= -300)
    return {"base_call": call.get("base"), "base_rule": call.get("rule"), "thermal_call": call.get("thermal"),
            "base_cat": rules.category(sum(mid) / len(mid), int(d[5:7])) if mid else None,
            "p6_fell": fell}


def _patterns_today(d: str) -> dict:
    try:
        log = json.loads(PATTERN_LOG.read_text(encoding="utf-8"))
        return log.get("fired", {}) if log.get("date") == d else {}
    except Exception:
        return {}


def review_summary(now: datetime) -> None:
    flags, stats = [], {}
    if SCORE_HOURS.exists():
        h = pd.read_csv(SCORE_HOURS, dtype={"date": str})
        h = h[pd.to_datetime(h.date) >= pd.Timestamp(now.date()) - pd.Timedelta(days=30)].dropna(
            subset=["fc_base", "derived"])
        days = h.date.nunique()
        stats["base_days"] = int(days)
        if days >= 10:
            err = h.fc_base - h.derived
            m, raw = float(err.mean()), float((h.fc_base_raw - h.derived).mean())
            stats.update(base_mean=round(m), base_raw_mean=round(raw), base_sd=round(float(err.std())))
            # The hourly Open-Meteo base is no longer what the page shows (the
            # number is the blend, 10-23); its drift stays in the stats only.
            am, pm = err[h.hour <= 11].mean(), err[h.hour >= 13].mean()
            stats.update(base_morning=round(float(am)), base_afternoon=round(float(pm)))
            if abs(am - pm) > 600:
                flags.append(f"Forecast base error differs by time of day over {days} days: morning {am:+.0f} ft, "
                             f"afternoon {pm:+.0f} ft.")
    if SCORE_DAYS.exists():
        dd = pd.read_csv(SCORE_DAYS, dtype={"date": str})
        al = dd[dd.summit_alert.notna()]
        hits = int((al.intrusion == True).sum())  # noqa: E712
        missed = int(((dd.intrusion == True) & dd.summit_alert.isna()).sum())  # noqa: E712
        stats.update(alert_days=len(al), alert_hits=hits, intrusions_missed=missed)
        # (The summit-cloud alert's flag went with the alert, 12-12: 0 of 9.)
        rec = dd.tail(7)
        if rec.line_updates.sum() > 0:
            share = float(rec.line_updates_with_dropped.sum() / rec.line_updates.sum())
            stats["line_dropped_share_7d"] = round(share, 2)
            if share > 0.3:
                flags.append(f"Shear line: a stale station sat out of {share:.0%} of updates over the last week "
                             "(the rule under review).")
    if SCORE_DAYS.exists():
        dd = pd.read_csv(SCORE_DAYS, dtype={"date": str}).tail(14)
        for cam, stn, what in (("cam_puunianiau_cloud_min", "parkhq_cloud_min", "cloud at the tops (Puunianiau camera vs Park HQ)"),
                               ("cam_redhill_cloud_min", "derived_low_min", "cloud down to 2,800 ft (Red Hill camera vs derived base)")):
            if cam in dd and stn in dd:
                both = dd.dropna(subset=[cam, stn])
                off = both[(both[cam] - both[stn]).abs() >= 120]
                stats[f"{cam}_days"] = int(len(both))
                if len(both) >= 5 and len(off) >= 3:
                    flags.append(f"Camera check: {what} disagreed by 2 h or more on {len(off)} of {len(both)} days "
                                 f"({', '.join(off.date.str[5:])}).")
    if SCORE_STATIONS.exists() and SCORE_HOURS.exists():
        sc = pd.read_csv(SCORE_STATIONS, dtype={"date": str}).dropna(subset=["fc_lcl", "lcl"])
        nd = sc.date.nunique()
        stats["station_days"] = int(nd)
        if nd >= STATION_DAYS_NEEDED:
            days = sorted(sc.date.unique())
            first, second = set(days[:nd // 2]), set(days[nd // 2:])
            bias = (sc[sc.date.isin(first)].assign(e=lambda q: q.fc_lcl - q.lcl)
                    .groupby("station_id").e.mean())
            t = sc[sc.date.isin(second)].copy()
            t["fc_corr"] = t.fc_lcl - t.station_id.map(bias).fillna(0)
            fc_base = t.groupby(["date", "hour"])["fc_corr"].median()
            der = t.groupby(["date", "hour"]).lcl.median()
            hh = pd.read_csv(SCORE_HOURS, dtype={"date": str}).set_index(["date", "hour"])
            now_err = (hh.fc_base - hh.derived).reindex(fc_base.index).dropna()
            st_err = (fc_base - der).reindex(now_err.index)
            # No flag any more (Sam, 12-21): settled against it -- 698 ft against
            # the page's own number at 497 over 11-21..12-21. Logged only.
            stats["station_miss"], stats["station_raw_miss"] = (round(float(st_err.abs().mean())),
                                                                round(float(now_err.abs().mean())))
    # Accuracy review (Sam, 2026-10-23: "add accuracy review and suggestions
    # for periodic review"). Each flag fires only on enough days and says what
    # to consider; nothing here changes the forecast.
    a = safely(accuracy, now) or {}
    stats["accuracy"] = a
    if a.get("base_n", 0) >= ACC_MIN_DAYS:
        if abs(a["base_bias"]) >= 250:
            flags.append(f"Accuracy: the cloudbase number ran {a['base_bias']:+,.0f} ft against the day over "
                         f"{a['base_n']} days. Suggest: refit the blend, or refit it on camera-corrected history.")
        if a["base_within"] / a["base_n"] < 0.55:
            flags.append(f"Accuracy: the cloudbase number was within {BASE_WITHIN_FT} ft on only {a['base_within']} "
                         f"of {a['base_n']} days (tested at 2 in 3). Suggest: look at the misses for a pattern.")
    if a.get("thermal_n", 0) >= ACC_MIN_DAYS and abs(a["thermal_bias"]) >= 0.5:
        way = "strong" if a["thermal_bias"] > 0 else "weak"
        flags.append(f"Accuracy: the thermal forecast ran {abs(a['thermal_bias']):.1f} steps {way} over "
                     f"{a['thermal_n']} days (right on {a['thermal_right']}). Suggest: set apart the days "
                     "the sun forecast missed (no air setting fixes those), then backtest the forecast-air "
                     f"correction (now {FORECAST_AIR_WARM_F:+.1f} F, self-adjusting over 30 days) before changing it.")
    for rule, (hit, n) in sorted(a.get("rules", {}).items()):
        said = RULE_SAID.get(rule)
        if n >= ACC_MIN_RULE and said is not None and abs(hit / n - said) >= 0.2:
            flags.append(f"Accuracy: {rule} says {said:.0%} and was right on {hit} of {n} days ({hit / n:.0%}). "
                         "Suggest: restate its chance, or check it in the monthly rule run.")
    if a.get("camera_days", 0) >= ACC_CAMERA_DAYS:
        flags.append(f"Derived vs camera: {a['camera_days']} days with camera readings; derived ran "
                     f"{a['derived_minus_camera']:+,.0f} ft against the camera at midday. Suggest: fit a first "
                     "derived correction (option 2), to be refitted each season.")
    # Weekly only while the page is young (Sam, 10-23: weekly, two-weekly and
    # monthly "of questionable value until seasonal"); from December the review
    # is seasonal: the first week of Dec, Mar, Jun and Sep, the last 90 days.
    s90 = safely(accuracy, now, 90) or {} if now.month in (3, 6, 9, 12) and now.day <= 7 else {}
    if now.date() >= ACC_SEASONAL_FROM and (s90.get("base_n") or s90.get("thermal_n")):
        flags.append("Seasonal accuracy, last 90 days: "
                     + (f"cloudbase within {BASE_WITHIN_FT} ft on {s90['base_within']} of {s90['base_n']} days, "
                        f"typical miss {s90['base_typical']:,.0f} ft, bias {s90['base_bias']:+,.0f}; " if s90.get("base_n") else "")
                     + (f"thermals right on {s90['thermal_right']} of {s90['thermal_n']}, bias "
                        f"{s90['thermal_bias']:+.1f} steps" if s90.get("thermal_n") else "")
                     + ". Suggest for the new season: the forecast-air warming, the blend's month normals, "
                       "the derived correction and the rules' stated chances.")
    if now.date() < ACC_SEASONAL_FROM and now.weekday() == 0 and (a.get("base_n") or a.get("thermal_n")):
        flags.append("Weekly accuracy, last 30 days: "
                     + (f"cloudbase within {BASE_WITHIN_FT} ft on {a['base_within']} of {a['base_n']} days, "
                        f"typical miss {a['base_typical']:,.0f} ft; " if a.get("base_n") else "")
                     + (f"thermals right on {a['thermal_right']} of {a['thermal_n']}, within one step on "
                        f"{a['thermal_within_one']}" if a.get("thermal_n") else "")
                     + (" (pilot reports included)." if a.get("pilots") else "."))
    # The monthly rule check's events, for a week after it runs (monthly.py).
    try:
        mr = json.loads((HERE / "docs" / "monthly_report.json").read_text(encoding="utf-8"))
        if mr.get("events") and now.replace(tzinfo=None) - datetime.fromisoformat(mr["made"]) <= timedelta(days=7):
            flags += [f"Monthly rule check ({mr['month']}): {e}" for e in mr["events"]]
    except Exception:
        pass
    REVIEW_SUMMARY.write_text(json.dumps({"made": f"{now:%Y-%m-%d %H:%M}", "flags": flags, "stats": stats},
                                         indent=1), encoding="utf-8")


# The morning before the upslope (Sam, 2026-10-17: "the today tile should not
# wait for upslope"). The derived base is shown only when the slope is near
# saturation -- dew-fed low cloud, as at 08:30 that day (Kula Ag 64/64 F,
# median LCL 3,300 ft); on dry mornings the stations disagree wildly (3,000-
# 7,900 ft at 07:17 on 10-14, "absurd") and it waits for the upslope.
MORNING_SATURATED_RH = 90       # per cent (95 missed 10-17: Keokea, Waipoli, Crater sat at 93)
MORNING_SATURATED_N = 3         # stations at or above it
SKY_OVERCAST = 0.93             # cloudiest Kula sky emissivity that counts as cloud overhead


def _rh(t_f, td_f):
    t, td = (t_f - 32) / 1.8, (td_f - 32) / 1.8
    return 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))


def slope_warming(obs: pd.DataFrame) -> bool:
    """Kula Ag up WARM_F or more over the last hour with its humidity falling.
    2026-11-01 under a deck and the mountain shadow it sat at 67.7 F from 06:00
    while the page said "the slope is drying as it warms" (Sam: "Is it warming?")."""
    ka = obs[obs.station_id == "001HI"].sort_values("observed")
    if len(ka) < 2:
        return False
    k = ka.iloc[-1]
    then = ka[ka.observed <= k.observed - pd.Timedelta("55min")]
    if not len(then):
        return False
    p = then.iloc[-1]
    return bool(k.temp_f - p.temp_f >= WARM_F and _rh(k.temp_f, k.dew_f) < _rh(p.temp_f, p.dew_f))


WARM_F = 2.0


def slope_lcl(obs: pd.DataFrame):
    """The middle of the slope stations' condensation levels now, or None."""
    core = _core(obs)
    last = core.sort_values("observed").groupby("station_id").tail(1)
    last = last[last.observed > obs.observed.max() - pd.Timedelta("45min")]
    return float(last.lcl_ft.median()) if len(last) >= 4 else None


def morning_cloud(obs: pd.DataFrame, now: datetime):
    """Low morning cloud from a near-saturated slope, or None. Returns the
    median LCL, how many stations are near saturation, Kula Ag's air and its
    dew-point rise since the morning low (the night's dew evaporating)."""
    core = _core(obs)
    last = core.sort_values("observed").groupby("station_id").tail(1)
    last = last[last.observed > obs.observed.max() - pd.Timedelta("45min")]
    if len(last) < 4:
        return None
    wet = last[_rh(last.temp_f, last.dew_f) >= MORNING_SATURATED_RH]
    if len(wet) < MORNING_SATURATED_N:
        return None
    ka = obs[(obs.station_id == "001HI") & (obs.observed.dt.hour >= 4)].sort_values("observed")
    out = {"base": float(last.lcl_ft.median()), "n_wet": len(wet), "n": len(last)}
    if len(ka):
        k = ka.iloc[-1]
        low = ka.loc[ka.dew_f.idxmin()]
        out.update(ka_t=float(k.temp_f), ka_td=float(k.dew_f), ka_rh=float(_rh(k.temp_f, k.dew_f)),
                   rise=float(k.dew_f - low.dew_f), since=low.observed)
    # Was there dew? Only if Kula Ag reached saturation overnight (any half
    # hour at 95%+ from midnight to 06:30). Sam, 2026-10-18: on a dry night
    # the dew point still rose 4 F -- trade air and crater spillover arriving,
    # not dew -- and the page blamed the dew.
    night = obs[(obs.station_id == "001HI") & (obs.observed.dt.hour * 60 + obs.observed.dt.minute < 390)]
    out["dewy"] = bool(len(night) and (_rh(night.temp_f, night.dew_f)
                                       .groupby(night.observed.dt.floor("30min")).mean() >= 95).any())
    # Is there cloud overhead, or only damp air? (Sam, 2026-10-18: "There are
    # no clouds in Kula yet".) The cloudiest Kula sky over the last 45 min;
    # 0.97-0.98 under last evening's low cloud, ~0.81 clear. 0.93 is a
    # judgment between them, not a tested value.
    end = now.replace(tzinfo=None)
    sky = safely(kula_sky, end - timedelta(minutes=45), end)
    out["overhead"] = bool(sky is not None and len(sky) and float(sky.iloc[-1]) >= SKY_OVERCAST)
    return out


# A deck above a dry slope. 2026-11-01 the sky read 0.98 all night, the
# Kekoa camera saw the slope clear and Nene Nest and Summit sat at 98-99%
# with Park HQ at 95%; morning_cloud found no damp slope, so the page said
# only "First clouds will form at about 3,800 ft" (Sam: "kula has an
# extensive deck"; the crater camera socked in; the soundings did not show
# it). The upper stations place the layer between the highest one below it
# and the lowest one in it.
DECK_STATIONS = ("Kula 1", "Kamehamenui 1", "Park HQ", "Nene Nest", "Summit")
DECK_RH = 97                    # per cent: an upper station in the cloud


def upper_deck(obs: pd.DataFrame, now: datetime):
    """{"text", "why"}: a cloud layer over a dry slope, placed by the upper
    stations, or None when the sky is not overcast or no upper station is in it."""
    up = obs[obs.name.isin(DECK_STATIONS) & (obs.suspect == "")]
    last = up.sort_values("observed").groupby("station_id").tail(1)
    last = last[last.observed > obs.observed.max() - pd.Timedelta("45min")].sort_values("elev_ft")
    if not len(last):
        return None
    last = last.assign(rh=_rh(last.temp_f, last.dew_f))
    inside = last[last.rh >= DECK_RH]
    if not len(inside):
        return None
    end = now.replace(tzinfo=None)
    sky = safely(kula_sky, end - timedelta(minutes=45), end)
    if sky is None or not len(sky) or float(sky.iloc[-1]) < SKY_OVERCAST:
        return None
    low, high = inside.iloc[0], inside.iloc[-1]
    below = last[last.elev_ft < low.elev_ft]
    above = last[last.elev_ft > high.elev_ft]
    base = (f"between about {ft(round(below.iloc[-1].elev_ft, -2))} and {ft(round(low.elev_ft, -2))} ft"
            if len(below) else f"below about {ft(round(low.elev_ft, -2))} ft")
    top = ("to the summit or above" if high["name"] == "Summit" else
           f"to between about {ft(round(high.elev_ft, -2))} and {ft(round(above.iloc[0].elev_ft, -2))} ft"
           if len(above) else f"to above {ft(round(high.elev_ft, -2))} ft")
    names = list(inside["name"])
    who = " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]
    return {"text": f"A cloud layer is overhead, from {base} {top}",
            "why": f"{who} in it" + (f", {below.iloc[-1]['name']} below" if len(below) else "")}


# -- sky over the Kula stations ---------------------------------------------
# Sky emissivity (LWin / sigma T^4) from the Mesonet radiometers: high under
# cloud, low under clear sky, whatever the sun angle. One station alone is
# fooled by cloud streets and the gaps between them (2026-10-17: Keokea under
# the south street, Kula Ag in the gap), so the cloudiest of three is used.
SKY_STATIONS = ("0119", "0116", "0118")      # Kula Ag, Keokea, Pulehu
DECAY_DROP = 0.05                             # cleared this much in an hour


def kula_sky(start: datetime, end: datetime) -> pd.Series:
    """The cloudiest Kula station's sky emissivity per 15 minutes."""
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=",".join(SKY_STATIONS), var_ids="LWin_1_Avg,Tair_1_Avg",
                                  start_date=start.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                                  end_date=end.strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                                  row_mode="json", limit=100000)
    if not rows:
        return pd.Series(dtype=float)
    x = pd.DataFrame(rows)
    x["t"] = pd.to_datetime(x.timestamp).dt.tz_convert(HST).dt.tz_localize(None)
    x["value"] = pd.to_numeric(x.value, errors="coerce")
    w = x.pivot_table(index=["t", "station_id"], columns="variable", values="value").reset_index()
    w["emis"] = w.LWin_1_Avg / (5.67e-8 * (w.Tair_1_Avg + 273.15) ** 4)
    return w.groupby([w.t.dt.floor("15min"), "station_id"]).emis.mean().unstack().max(axis=1)


def sky_now(now: datetime):
    """{"drop", "cloudiest"}: how much the cloudiest Kula sky cleared over
    the last hour, or None before 14:00 or without data."""
    if now.hour < 14:
        return None
    end = now.replace(tzinfo=None)
    s = kula_sky(end - timedelta(minutes=90), end)
    if len(s) < 5:
        return None
    return {"drop": float(s.iloc[-5] - s.iloc[-1]), "cloudiest": float(s.iloc[-1])}


def decay_time(day: datetime, derived: list):
    """When the late-day decay began ("HH:MM"), for the review: the first
    quarter hour from 14:30 where the cloudiest Kula sky had cleared by
    DECAY_DROP over the hour while the base held within 300 ft."""
    s = kula_sky(day + timedelta(hours=13, minutes=15), day + timedelta(hours=18, minutes=30))
    base = dict(derived)
    for t in s.index:
        m = t.hour * 60 + t.minute
        if m < 14 * 60 + 30 or (t - timedelta(hours=1)) not in s.index:
            continue
        held = [v for k, v in base.items() if m - 60 <= k <= m]
        if s[t - timedelta(hours=1)] - s[t] >= DECAY_DROP and len(held) >= 3 and max(held) - min(held) <= 300:
            return f"{t:%H:%M}"
    return None


# -- the day's base as a category ----------------------------------------------
# Sam, 2026-10-17: "rather than worrying about feet we start with general
# rules." Each month's normal range is the middle 60% of the 1,020 history
# days (KulaModel history.py, 2024-01 to 2026-10). Low is called only when
# two independent signals agree -- moist air aloft (the evening-before rule
# that recurred in all three held-back years) and a forecast base in the
# month's lowest fifth: right 89% of the time on 8% of days. Either alone
# was right ~62%, so then it says normal.
MONTH_BASE_RANGE = rules.MONTH_BASE_RANGE


def _layer_rh(prof: pd.DataFrame, lo: float, hi: float) -> float:
    q = prof[(prof.height_ft >= lo) & (prof.height_ft <= hi)]
    # BUFKIT writes a missing dewpoint as -9999 -- in very dry air (NAM 12Z
    # 2026-02-26, 9,540 ft) -- which made the layer's humidity ~1e9 %, a moist
    # "Low" signal on exactly the driest days. Skip those levels.
    q = q[q.dewpoint_c > -100]
    rh = 100 * np.exp(17.625 * q.dewpoint_c / (243.04 + q.dewpoint_c) - 17.625 * q.temp_c / (243.04 + q.temp_c))
    return float(rh.mean())


@functools.lru_cache(maxsize=4)
def _profiles(path):
    return sd.profiles(path, model=cap_model(datetime.now(HST)))


def airmass_noon(path, day) -> dict | None:
    """Kahului humidity 5,000-7,000 and 7,000-10,000 ft at noon HST on `day`."""
    prof = _profiles(path)
    k = pd.Timestamp(f"{day} 12:00").tz_localize(HST).tz_convert("UTC")
    near = min(prof, key=lambda t: abs(t - k))
    if abs(near - k) > pd.Timedelta("90min"):
        return None
    return {"rh_5_7k": _layer_rh(prof[near], 5000, 7000), "rh_7_10k": _layer_rh(prof[near], 7000, 10000)}


# Tomorrow's base as a number (Sam, 10-23: "refine Tomorrow's cloudbase").
# Over ~1,000 history days, scored a year at a time on years it was not fitted
# on: the month's normal, nudged by today's base and the model's humidity
# aloft, missed by 430 ft typically against 557 for the normal alone and
# 1,089 for the raw forecast. Open-Meteo's own base is left out: its bias
# jumped between eras (+3,000 ft summer 2025, ~0 that winter, -400 now).
# Refitted from the history files each build.
@functools.cache
def base_blend_fit(morning: bool = False, dew: bool = False, b9: bool = False):
    """Fit on history. Evening: the day-ahead run (nam12_ahead lead 1) and
    today's base. Morning, before the upslope (Sam, 10-23: "the early Today
    panel"): the overnight 12Z run (nam12) and yesterday's base -- 411 ft
    typical miss against 430 the evening before. GOES at 06:00 added only
    6 ft more and was skipped (Sam). dew: plus Kula Ag's 06:00 dew point
    against its month's mean (Sam, 11-09: "Use the 6 am Kula Ag data"):
    ~40 ft lower per degree wetter; 396 ft typical miss against 411, a year
    held out at a time, 1,010 days. b9: plus the 09:00-hour base (Kula Ag,
    Keokea, Pulehu) against its month's mean, for the Today tile's midday
    number (Sam, 11-09, "use 1"): 356 ft typical miss."""
    d = pd.read_csv(HERE / "history" / "days.csv", parse_dates=["date"])
    td6 = dict(zip(d.date, d.td6)) if "td6" in d else {}
    base9 = dict(zip(d.date, d.b9))
    d = d[["date", "level"]].dropna()
    if morning:
        a = pd.read_csv(HERE / "history" / "nam12.csv", parse_dates=["date"])
    else:
        a = pd.read_csv(HERE / "history" / "nam12_ahead.csv", parse_dates=["date"])
        a = a[a.lead == 1]
    a = a[(a.rh_5_7k_12 <= 100) & (a.rh_7_10k_12 <= 100)]
    x = d.merge(a[["date", "rh_5_7k_12", "rh_7_10k_12"]], on="date")
    x["prev"] = x.date.map(dict(zip(d.date + pd.Timedelta(days=1), d.level)))
    cols = ["prev", "rh_5_7k_12", "rh_7_10k_12"]
    if dew:
        x["td6"] = x.date.map(td6)
        cols.append("td6")
    if b9:
        x["b9"] = x.date.map(base9)
        cols.append("b9")
    x = x.dropna(subset=cols)
    norm = x.groupby(x.date.dt.month)["level"].median()
    n = x.date.dt.month.map(norm)
    terms = [np.ones(len(x)), x.prev - n, x.rh_5_7k_12, x.rh_7_10k_12]
    dew_mean = None
    if dew:
        dew_mean = x.groupby(x.date.dt.month)["td6"].mean()
        terms.append(x.td6 - x.date.dt.month.map(dew_mean))
        dew_mean = dew_mean.to_dict()
    b9_mean = None
    if b9:
        b9_mean = x.groupby(x.date.dt.month)["b9"].mean()
        terms.append(x.b9 - x.date.dt.month.map(b9_mean))
        b9_mean = b9_mean.to_dict()
    A = np.column_stack(terms)
    b, *_ = np.linalg.lstsq(A, x.level - n, rcond=None)
    miss = x.level - n - A @ b
    q = np.quantile(miss, [0.1, 0.9])
    if b9:
        return norm.to_dict(), b, round(float(q[1] - q[0]) / 2, -1), dew_mean, b9_mean
    return (norm.to_dict(), b, round(float(q[1] - q[0]) / 2, -1), dew_mean,
            piiholo.lowering(x.date, miss) if morning else 0.0)


def base_blend(day, air, level_before, morning: bool = False, dew6=None, jump=None):
    """(ft, band) or None. level_before: the day before's midday base.
    dew6: Kula Ag's 06:00 dew point (F), morning only; None leaves it out.
    jump: Piiholo's overnight dew point change (F), morning only: at 5 or more
    the number is lowered (Sam, 12-27: "add the Piiholo rule"; piiholo.py)."""
    if not air or level_before is None:
        return None
    use_dew = morning and dew6 is not None
    norm, b, band, dew_mean, low = base_blend_fit(morning, use_dew)
    n = norm[day.month]
    v = [1, level_before - n, air["rh_5_7k"], air["rh_7_10k"]]
    if use_dew:
        v.append(dew6 - dew_mean[day.month])
    low = low if morning and jump is not None and jump >= piiholo.JUMP_F else 0
    return round(float(n + b @ v + low), -2), band


@functools.lru_cache(maxsize=2)
def _piiholo_nights(day):
    want = {f"{day - timedelta(days=1)}", f"{day}"}
    got = safely(piiholo.nights, day - timedelta(days=1), day) or {}
    if not want <= set(got):                # Mesonet out: the same readings from the NWS
        got = {**(safely(_retrying(piiholo.nights_nws), day) or {}), **got}
    return got


def piiholo_jump(now: datetime):
    """Piiholo's 03:00-06:59 dew point less last night's (F), from 07:00; the
    last logged value if both feeds are out, so the number doesn't jump back."""
    if now.hour < 7:
        return None
    day = now.date()
    got = safely(_piiholo_nights, day) or {}
    a, b = got.get(f"{day - timedelta(days=1)}"), got.get(f"{day}")
    if a is not None and b is not None:
        return round(b - a, 1)
    return (json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(f"{day}") or {}).get("pi_jump")


def _hour_mesonet(ids, day, hour: int) -> dict:
    rows = _retrying(mesonet.get)("/mesonet/db/measurements", location="hawaii",
                                  station_ids=",".join(ids), var_ids="Tair_1_Avg,RH_1_Avg",
                                  start_date=f"{day}T{hour:02d}:00:00-10:00",
                                  end_date=f"{day}T{hour:02d}:59:59-10:00", row_mode="json", limit=10000)
    v = {}
    for r in rows:
        if r.get("value") is not None:
            v.setdefault((r["station_id"], r["timestamp"]), {})[r["variable"]] = float(r["value"])
    out = {}
    for (sid, at), w in v.items():
        if "Tair_1_Avg" in w and 1 < w.get("RH_1_Avg", 0) <= 103:
            out.setdefault(sid, []).append((pd.Timestamp(at).minute, w["Tair_1_Avg"] * 1.8 + 32,
                                            dewpoint_c(w["Tair_1_Avg"], min(w["RH_1_Avg"], 100)) * 1.8 + 32))
    return out                              # Hawaii's minutes are UTC's


def _hour_nws(sid: str, day, hour: int) -> list:
    st = next(s for s in sampler.STATIONS if s.hcdp == sid)
    a = datetime(day.year, day.month, day.day, hour, tzinfo=HST).astimezone(timezone.utc)
    got, _ = sampler.read_nws(st, a, a + timedelta(minutes=59, seconds=59))
    return [(r.observed.minute, float(r.temp_f), float(r.dew_f)) for r in got]


@functools.lru_cache(maxsize=4)
def hour_air(ids: tuple, day, hour: int) -> dict:
    """{station: [(minute, temp F, dew point F), ...]} for one clock hour, 5-minute
    readings. The Mesonet first; any station it doesn't give comes from
    api.weather.gov, the same readings about an hour behind (Sam, 12-27:
    "add the backup to the 10:00 number"): the Mesonet has failed on most
    GitHub builds since late November, and the 10:00 number went with it."""
    got = safely(_hour_mesonet, ids, day, hour) or {}
    for sid in ids:
        if not got.get(sid):
            got[sid] = safely(_retrying(_hour_nws), sid, day, hour) or []
    return got


# Kula Ag's dew point over 06:00-06:59 (Sam, 11-09), for the morning number.
# Taken from 06:15 on (three 5-minute readings); the history uses the full hour.


def kula_ag_dew6(now: datetime):
    """Kula Ag's mean 06:00-hour dew point (F) so far today, or None."""
    if now.hour < 6 or (now.hour == 6 and now.minute < 15):
        return None
    dews = [td for _, _, td in hour_air(("0119",), now.date(), 6)["0119"]]
    return round(sum(dews) / len(dews), 1) if len(dews) >= 3 else None


# The 09:00-hour base as the history has it: Kula Ag, Keokea and Pulehu, each
# station's hourly mean condensation level (six or more 5-minute readings),
# all three required.
NINE_ELEV = {"0119": 3162, "0116": 2849, "0118": 1402}


def base_at_nine(day):
    """None until each station has six readings, the last at 09:45 or later: the
    base rises through the hour, and its first half alone would put the 10:00
    number 105-230 ft low (ten mornings, 12-27); up to 09:45, 30-70 ft."""
    air = hour_air(tuple(NINE_ELEV), day, 9)
    if any(len(v) < 6 or max(m for m, _, _ in v) < 45 for v in air.values()):
        return None
    return sum(sum((tf - td) / 4.5 * 1000 + NINE_ELEV[sid] for _, tf, td in v) / len(v)
               for sid, v in air.items()) / 3


def midday_from_nine(now: datetime, cap):
    """Today's 11:00-14:00 base forecast from the 09:00 base (Sam, 11-09), or None."""
    air = airmass_noon(cap, now.date()) if cap else None
    prev, b9 = yesterday_level(now), base_at_nine(now.date())
    if not air or prev is None or b9 is None:
        return None
    dew6 = safely(kula_ag_dew6, now)
    norm, b, band, dew_mean, b9_mean = base_blend_fit(True, dew6 is not None, True)
    n = norm[now.month]
    v = [1, prev - n, air["rh_5_7k"], air["rh_7_10k"]]
    if dew6 is not None:
        v.append(dew6 - dew_mean[now.month])
    v.append(b9 - b9_mean[now.month])
    return round(float(n + b @ v), -2)


def yesterday_level(now: datetime):
    """Yesterday's midday base (11:00-14:00 derived, from the scorecard), or None."""
    try:
        s = pd.read_csv(SCORE_HOURS, dtype={"date": str})
    except Exception:
        return None
    v = s[(s.date == f"{now.date() - timedelta(days=1)}") & s.hour.between(11, 14)].derived.dropna()
    return float(v.mean()) if len(v) else None


def today_level(now: datetime):
    """Today's midday base so far (11:00-14:59 derived points), or None."""
    try:
        dl = json.loads(DERIVED_LOG.read_text(encoding="utf-8"))
    except Exception:
        return None
    if dl.get("date") != f"{now:%Y-%m-%d}":
        return None
    v = [p[0] for m, p in dl.get("points", {}).items() if 11 * 60 <= int(m) < 15 * 60]
    return sum(v) / len(v) if v else None


CALL_RULE = {}          # the rule behind the last cloudbase_call, for the call log
# Flicker (Sam, 2026-10-20: "Fix the flicker, but not stuck on a single
# occurrence"): on 10-19 the call for 10-20 swung Leaning high <-> Normal a
# dozen times as model runs nudged B4's inputs across its edges. A call is now
# shown once it has held for 3 of the last 4 builds (~an hour by day); until
# then the previous call stays. One build can neither switch it on nor off.
CALL_HISTORY = HERE / "docs" / "call_history.json"
CALL_VOTES, CALL_NEEDED = 4, 3
SETTLED: dict = {}


# The same 3-of-4 settling for the live rows (Sam, 2026-10-22: items "settle
# the thermal rating" and the "No cumulus yet" row): on 10-20 the measured
# rating swung Strong <-> Moderate from 13:15 to 14:30, and the base row
# flipped between "No cumulus yet" and a height in the late morning.
SETTLE_FILE = HERE / "docs" / "settle_history.json"


def settle(key: str, raw, now: datetime):
    """The value to show for `key` today: switches to a new value only once it
    has held for CALL_NEEDED of the last CALL_VOTES builds."""
    if raw is None:
        return raw
    today = f"{now:%Y-%m-%d}"
    try:
        hist = json.loads(SETTLE_FILE.read_text(encoding="utf-8"))
    except Exception:
        hist = {}
    if hist.get("date") != today:
        hist = {"date": today}
    h = hist.get(key) or {"recent": [], "shown": raw}
    h["recent"] = (h["recent"] + [raw])[-CALL_VOTES:]
    shown = h["shown"]
    for v in dict.fromkeys(h["recent"]):
        if v != shown and h["recent"].count(v) >= CALL_NEEDED:
            shown = v
    h["shown"] = shown
    hist[key] = h
    try:
        SETTLE_FILE.write_text(json.dumps(hist), encoding="utf-8")
    except Exception:
        pass
    return shown


def settled_call(day, *args):
    key = f"{day}"
    if key in SETTLED:                      # Forecast panel and week table share a build
        return SETTLED[key]
    head, sub = cloudbase_call(day, *args)
    try:
        hist = json.loads(CALL_HISTORY.read_text(encoding="utf-8"))
    except Exception:
        hist = {}
    h = hist.get(key) or {"recent": [], "shown": None, "texts": {}, "rules": {}}
    h["recent"] = (h["recent"] + [head])[-CALL_VOTES:]
    h["texts"][head] = [head, sub]
    h["rules"][head] = CALL_RULE.get(key)
    shown = h["shown"] if h["shown"] in h["texts"] else head
    for lab in dict.fromkeys(h["recent"]):
        if lab != shown and h["recent"].count(lab) >= CALL_NEEDED:
            shown = lab
    h["shown"] = shown
    hist[key] = h
    keep = f"{datetime.now(HST).date() - timedelta(days=1)}"
    hist = {k: v for k, v in hist.items() if k >= keep}
    try:
        CALL_HISTORY.write_text(json.dumps(hist), encoding="utf-8")
    except Exception:
        pass
    CALL_RULE[key] = h["rules"].get(shown)
    SETTLED[key] = tuple(h["texts"][shown])
    return SETTLED[key]


CALL_CHANCE = {
    "B1": "80% chance of a low day: moist air aloft and a low forecast base.",
    "B2": "About 65% chance of a high day: dry air aloft after a high day today.",
    "B3": "About 50% chance of a high day: a high base today and a high forecast.",
    "B4": "About 45% chance of a high day: dry air aloft and a high forecast base.",
}


def cloudbase_call(day, path, fc_hours: dict, level_today, leaning=False) -> tuple[str, str]:
    """The day's base as a category, from the rules in rules.py (B1-B4).
    `leaning` allows B4, the weaker forecast-only high call, after B2 and B3
    (Sam, 2026-10-17: tomorrow falls back to it too)."""
    CALL_RULE[f"{day}"] = None
    lo, hi = MONTH_BASE_RANGE[day.month]
    air = airmass_noon(path, day) if path else None
    fc = [v - FORECAST_BASE_LOW_FT for h, v in fc_hours.items() if 11 <= h <= 14]
    if air:
        f = {"month": day.month, "rh_5_7k": air["rh_5_7k"], "rh_7_10k": air["rh_7_10k"],
             "fc_level": sum(fc) / len(fc) if fc else None,      # B1 needs it, B2 does not
             "today_cat": rules.category(level_today, datetime.now(HST).month),
             "today_level": level_today}
        if rules.says("B1", f):
            CALL_RULE[f"{day}"] = "B1"
            return ("Probably a low day",
                    "Moist air aloft and a low forecast base both point to it: 80% likely.")
        if rules.says("B2", f):
            CALL_RULE[f"{day}"] = "B2"
            return ("May be a high day", "Dry air aloft after a high day today: about 65% likely.")
        if rules.says("B3", f):
            CALL_RULE[f"{day}"] = "B3"
            return ("May be a high day", "High base today and a high forecast: about 50% likely.")
        if leaning and f["fc_level"] is not None and rules.says("B4", f):
            CALL_RULE[f"{day}"] = "B4"
            near = (day - datetime.now(HST).date()).days <= 1
            return ("Leaning high", "Dry air aloft and a high forecast base: "
                    + ("about 45% likely." if near else "about 40% likely."))
    return (f"Probably normal for {day:%B}, about {lo:,}–{hi:,} ft",
            "Most days the base levels off by mid-morning and holds. Nothing in the forecast points to "
            "a low or a high day.")


# The Kekoa camera's base on the page (Sam, 2026-10-25: "Consider adding cam
# cloudbase to Kula" ... "do all three"): it leads the Cloudbase row, is drawn
# on the chart beside the derived line, and gives the review its midday base.
# Read from docs/camera_base.csv, which log_camera_base fills every build.
CAMERA_RECENT = timedelta(minutes=30)
# The row's number is the median of the last hour's readings, as the chart's
# line (Sam, 11-10: "use 1 hour"); clear / hidden still judged on 30 minutes.
CAMERA_VALUE_WINDOW = timedelta(minutes=60)


def camera_rows(day: str):
    if not CAMERA_BASE_LOG.exists():
        return pd.DataFrame()
    c = pd.read_csv(CAMERA_BASE_LOG, dtype={"date": str, "time": str})
    # The log is appended as frames are read, not in frame order (12:45 lands
    # before 12:36), and the chart drew the line back and forth (11-01).
    return c[c.date == day].sort_values("time", kind="stable")


def camera_recent(now: datetime) -> dict | None:
    """{ft, at, clear, hidden}: the median of the last hour's camera readings
    (when the last 30 minutes have one),
    clear=True when every frame then saw the visible slope clear of cloud, or
    hidden=True when most frames had the slope lost in cloud or rain."""
    c = camera_rows(f"{now:%Y-%m-%d}")
    if c.empty:
        return None
    t = pd.to_datetime(c.date + " " + c.time)
    n = pd.Timestamp(now.replace(tzinfo=None))
    fc = safely(first_cumulus_min, now)
    if fc is not None:                       # heights before first cumulus don't count (11-11)
        early = (t.dt.hour * 60 + t.dt.minute) < fc
        c.loc[early, "camera_ft"] = float("nan")
    kept = {m for m, _ in (safely(camera_points, now) or [])}     # stray lone heights out (11-11)
    stray = c.camera_ft.notna() & ~(t.dt.hour * 60 + t.dt.minute).isin(kept)
    c.loc[stray, "camera_ft"] = float("nan")
    hour = c[(t >= n - CAMERA_VALUE_WINDOW) & (t <= n)]
    c = c[(t >= n - CAMERA_RECENT) & (t <= n)]
    if c.empty:
        return None
    last = c.time.max()
    v = c.camera_ft.dropna()
    if len(v):
        # Median, not mean (Sam, 11-10: "use the median"): one jumpy frame
        # (6,280 at 12:24 on 11-10) no longer pulls the row once there are 3+.
        return {"ft": round(float(hour.camera_ft.dropna().median()), -2), "at": last, "clear": False}
    # "bright" (blue sky, no edge in the box) is no cloud in the box too (Sam,
    # 11-10: "the cam could see cumies but not assign a height"): 11-10 the
    # bright frames sent the row to the plain stations reading and the
    # "Cumulus in view" note never showed.
    if c.why.fillna("").isin(["slope clear", "bright"]).all():
        return {"ft": None, "at": last, "clear": True}
    if (c.why.fillna("") == "hidden").mean() >= 0.5:
        return {"ft": None, "at": last, "clear": False, "hidden": True}
    return None


def camera_top_ft() -> int:
    """The skyline at the camera's read columns: 'above' this when the slope is clear."""
    sys.path.insert(0, str(HERE / "tools"))
    import cambase
    h = cambase.load_heights()
    tops = [h[x][cambase.skyline(h, x)] for x in cambase.COLS]
    return int(round(float(np.median(tops)), -2))


# A lone camera height with no height in the frames either side, far under the
# stations, is stray cloud between the camera and the slope (Sam, 11-11: "clouds
# away from the slope were used"; 09:02 3,330 and 09:27 3,340 against derived
# ~4,300). The newest frame counts as lone until the next one confirms it.
CAM_STRAY_BELOW_FT = 700


# The live chart's "Latest frame" dot: the newest EDGE reading only, and only
# while it is fresh (Sam, 11-14: "latest frame is too low" -- 12:48 was the
# grey-sky backup, 4,270 off a hazy pasture band under a ~5,000 base; the
# backup scatters -1,500..+2,800 ft against the stations, fine inside the
# 1-hour median, misleading alone). No dot when the last edge reading is older.
# And only when it is the newest point on the camera line (Sam, 11-14: "the dot
# is stuck"; "should only be displayed when it's newer than the mean line") --
# 13:56's edge reading sat there while backup frames ran the line on to 14:22.
LATEST_EDGE_MAX_MIN = 30


def latest_edge(day: datetime, now: datetime, cam: list):
    if not cam:
        return None
    c = camera_rows(f"{day:%Y-%m-%d}")
    edge = {int(t[:2]) * 60 + int(t[3:5]) for t, w, v in zip(c.time, c.why, c.camera_ft)
            if v == v and v is not None and not (isinstance(w, str) and w)}
    pts = sorted(q for q in cam if q[0] in edge)       # the log is not always in time order
    if not pts or pts[-1][0] < max(q[0] for q in cam):
        return None
    if now.hour * 60 + now.minute - pts[-1][0] > LATEST_EDGE_MAX_MIN:
        return None
    return pts[-1]


def camera_points(day: datetime) -> list:
    c = camera_rows(f"{day:%Y-%m-%d}").reset_index(drop=True)
    has = c.camera_ft.notna().tolist()
    out = []
    for i, r in c.iterrows():
        if not has[i]:
            continue
        lone = (i == 0 or not has[i - 1]) and (i == len(c) - 1 or not has[i + 1])
        d = r.get("derived_ft")
        if lone and d == d and d is not None and r.camera_ft < float(d) - CAM_STRAY_BELOW_FT:
            continue
        out.append([int(r.time[:2]) * 60 + int(r.time[3:5]), float(r.camera_ft)])
    return out


# The charts draw the camera as a running median, not frame by frame (Sam,
# 11-10: "camera show a few rapid changes"; "just show the smoothed curve"):
# each frame's value is the median of the frames within 30 minutes either side.
# Gaps after the first height are bridged from the camera's own calls, the
# frames with no height marked on the axis (Sam, 11-10: "After the first
# determined height gaps should be smoothed from the cam calls (with the 'no
# call' marked on the x axis)"). Scoring still uses the frames.
CAM_SMOOTH_MIN = 30


def camera_smooth(cam: list) -> list:
    cam = sorted(cam)
    out = []
    for i, (m, _) in enumerate(cam):
        vals = sorted(v for mm, v in cam if abs(mm - m) <= CAM_SMOOTH_MIN)
        n = len(vals)
        out.append([m, round(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2, -1)])
    return out


# The camera against derived through the day, for the wrap-up (Sam, 2026-11-02:
# "the discrepancies are obvious. In the wrap up note the discrepancies as
# trends across the day"). Each camera point is paired with the derived point
# within CAM_PAIR_MIN; a part of the day needs CAM_TREND_MIN pairs.
CAM_TREND_PARTS = (("morning", 0, 11 * 60), ("midday", 11 * 60, 14 * 60), ("afternoon", 14 * 60, 24 * 60))
CAM_PAIR_MIN = 10
CAM_TREND_MIN = 2
CAM_CLOSE_FT = 200


def camera_trend(derived: list, cam: list) -> str | None:
    if not derived or not cam:
        return None
    parts = []
    for name, lo, hi in CAM_TREND_PARTS:
        gaps = []
        for m, v in cam:
            if lo <= m < hi:
                dm, dv = min(derived, key=lambda p: abs(p[0] - m))
                if abs(dm - m) <= CAM_PAIR_MIN:
                    gaps.append(v - dv)
        if len(gaps) >= CAM_TREND_MIN:
            g = sum(gaps) / len(gaps)
            parts.append(f"{name} within {CAM_CLOSE_FT} ft" if abs(g) < CAM_CLOSE_FT else
                         f"{name} about {abs(round(g, -2)):,.0f} ft {'higher' if g > 0 else 'lower'}")
    return ("Camera against derived: " + ", ".join(parts) + ".") if parts else None


# The camera against the predictions (Sam, 11-10: "A second graph showing the
# variance might be instructive"; "as a curve"; "with obs smoothed"; then "the
# point is to validate (or not) the prediction(s)"): the camera's 1-hour line
# minus the evening line and minus the 10:00 line (each carried
# along the usual day), at each frame. Zero = the prediction held. For the
# wrap-up, under the chart.
# The same 1-hour camera line the main chart draws (Sam, 11-10: "evening call
# shows two intersections. I see none" -- the 30-minute line touched the evening
# line where the chart's 1-hour line did not).
VAR_SHORT_MIN = 30          # half-window of the camera smoothing: the chart's 1-hour line
VAR_MIN_FRAMES = 6
VARIANCE_CAPTION = ("How far the camera's cloudbase (the chart's 1-hour line) strayed from each prediction. "
                    "On the zero line: the prediction held. A steady offset: the level was off but the trend "
                    "held. A curve drifting away: the trend was wrong. Short dips and spikes: cloud or moist air "
                    "passing through.")


def camera_short(cam: list) -> list:
    """The camera smoothed over 30 minutes, at each frame."""
    global CAM_SMOOTH_MIN
    if len(cam) < VAR_MIN_FRAMES:
        return []
    keep = CAM_SMOOTH_MIN
    try:
        CAM_SMOOTH_MIN = VAR_SHORT_MIN
        return camera_smooth(cam)
    finally:
        CAM_SMOOTH_MIN = keep


def _line_at(line: list, m: int):
    if not line or m < line[0][0] or m > line[-1][0]:
        return None
    return float(np.interp(m, [q[0] for q in line], [q[1] for q in line]))


def camera_variance(short: list, line: list) -> list:
    """[[minute, camera minus the prediction]] where both exist."""
    out = []
    for m, v in short:
        f = _line_at(line, m)
        if f is not None:
            out.append([m, round(v - f, -1)])
    return out


def _var_words(name: str, var: list) -> str:
    typ = round(sum(abs(v) for _, v in var) / len(var), -1)
    mean = sum(v for _, v in var) / len(var)
    side = ("mostly above it" if mean > typ / 2 else "mostly below it" if mean < -typ / 2 else "either side")
    return f"{name}: typically {typ:,.0f} ft off, {side}"


def variance_html(cam: list, lines: list) -> str:
    """lines: [(label, colour, points)] -- the predictions drawn on the main chart."""
    short = camera_short(cam)
    sets = [(lab, col, camera_variance(short, pts)) for lab, col, pts in lines if pts]
    sets = [x for x in sets if x[2]]
    if not sets:
        return ""
    words = "; ".join(_var_words(lab, v) for lab, _, v in sets)
    data = json.dumps([{"label": lab, "colour": col, "points": [q for q in v if 540 <= q[0] <= 960]}
                       for lab, col, v in sets])
    keys = "".join(f'<span><span style="display:inline-block;width:16px;height:2px;background:{col};'
                   f'vertical-align:middle"></span> Camera minus the {esc(lab.lower())}</span>' for lab, col, _ in sets)
    return f"""<div style="font-weight:600;font-size:.9rem;margin:12px 0 2px">The camera against the predictions</div>
<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem;color:var(--muted,#6b6b66);margin:2px 0 4px">{keys}</div>
<div style="position:relative;width:100%;min-width:0;height:150px"><canvas id="varchart" role="img" aria-label="Camera cloudbase minus each prediction"></canvas></div>
<div class="sub">{esc(words)}. {esc(VARIANCE_CAPTION)}</div>
<script>
(function () {{
  var d = {data}, dark = matchMedia('(prefers-color-scheme: dark)').matches, muted = '#898781', grid = dark ? '#2c2c2a' : '#e1e0d9';
  var hm = function (m) {{ return String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0'); }};
  var all = [].concat.apply([], d.map(function (s) {{ return s.points.map(function (a) {{ return Math.abs(a[1]); }}); }}));
  var top = Math.max(500, Math.ceil(Math.max.apply(null, all) / 500) * 500);
  new Chart(document.getElementById('varchart'), {{
    type: 'line',
    data: {{ datasets: d.map(function (s) {{ return {{ label: s.label, data: s.points.map(function (a) {{ return {{x: a[0], y: a[1]}}; }}),
      borderColor: s.colour, borderWidth: 2, pointRadius: 0, tension: 0.3 }}; }}) }},
    options: {{ responsive: true, maintainAspectRatio: false, animation: false,
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{
        title: function (i) {{ return hm(i[0].parsed.x); }},
        label: function (i) {{ var v = Math.round(i.parsed.y); return i.dataset.label + ': camera ' + Math.abs(v).toLocaleString() + ' ft ' + (v < 0 ? 'below' : 'above'); }} }} }} }},
      scales: {{ x: {{ type: 'linear', min: 540, max: 960, ticks: {{ stepSize: 60, color: muted, callback: function (v) {{ return hm(v); }} }}, grid: {{ display: false }} }},
                y: {{ min: -top, max: top, ticks: {{ stepSize: 500, color: muted, callback: function (v) {{ return v === 0 ? 'Prediction' : (v > 0 ? '+' : '') + v.toLocaleString(); }} }},
                      grid: {{ color: function (c) {{ return c.tick.value === 0 ? muted : grid; }}, lineWidth: function (c) {{ return c.tick.value === 0 ? 1.5 : 1; }} }} }} }} }}
  }});
}})();
</script>"""


RECENT_DAYS = 3
RECENT_LOOKBACK = 10
RECENT_GRID = list(range(720, 961, 15))      # 12:00-16:00


def recent_evening_variance(before) -> dict | None:
    """The camera's 1-hour line minus the evening call (carried along the usual
    day) on the last RECENT_DAYS days before `before` with camera readings:
    {days: [(date, mean, points)], mean: [[minute, ft]]}."""
    try:
        calls = json.loads(CALLS_LOG.read_text(encoding="utf-8"))
    except Exception:
        return None
    days = []
    for k in range(1, RECENT_LOOKBACK + 1):
        d = before - timedelta(days=k)
        ft = (calls.get(f"{d}") or {}).get("ft")
        cam = camera_points(datetime.combine(d, datetime.min.time())) if ft else []
        if not ft or len(cam) < VAR_MIN_FRAMES:
            continue
        vs_level, _ = day_shape(d)
        low = but_lower(calls.get(f"{d}") or {})
        ev = [[h * 60, ft + low + vs_level[h]] for h in range(9, 17)]
        var = camera_variance(camera_short(cam), ev)
        pts = [[m, v] for m, v in var if 720 <= m <= 960]
        if len(pts) < 4:
            continue
        days.append((d, round(sum(v for _, v in pts) / len(pts), -1), pts))
        if len(days) == RECENT_DAYS:
            break
    if not days:
        return None
    mean = []
    for m in RECENT_GRID:
        vals = [_line_at(pts, m) for _, _, pts in days]
        vals = [v for v in vals if v is not None]
        if len(vals) >= min(2, len(days)):
            mean.append([m, round(sum(vals) / len(vals), -1)])
    return {"days": days, "mean": mean}


def recent_variance_html(before) -> str:
    r = recent_evening_variance(before)
    if not r:
        return ""
    days, mean = r["days"], r["mean"]
    avg = round(sum(x for _, x, _ in days) / len(days), -2)
    each = ", ".join(f"{x:+,.0f}" for _, x, _ in reversed(days))
    n = len(days)
    head = (f"Last {n} day{'s' if n > 1 else ''} the afternoon base ran about {abs(avg):,.0f} ft "
            f"{'above' if avg > 0 else 'below'} the yesterday call ({each})" if abs(avg) >= 100 else
            f"Last {n} day{'s' if n > 1 else ''} the afternoon base came in about on the yesterday call ({each})")
    data = json.dumps({"days": [{"label": f"{d:%a %d}", "points": pts} for d, _, pts in days], "mean": mean})
    return f"""<div class="sub" style="margin-top:6px">{esc(head)}.</div>
<div style="position:relative;width:100%;min-width:0;height:120px;margin-top:4px"><canvas id="recentvar" role="img" aria-label="Recent days: camera cloudbase minus the yesterday call"></canvas></div>
<div class="sub">Camera cloudbase minus the yesterday call, by time of day: the average (bold) and each day. Above the line: the base came in higher than called.</div>
<script>
(function () {{
  var d = {data}, dark = matchMedia('(prefers-color-scheme: dark)').matches, muted = '#898781', grid = dark ? '#2c2c2a' : '#e1e0d9';
  var hm = function (m) {{ return String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0'); }};
  var pt = function (a) {{ return {{x: a[0], y: a[1]}}; }};
  var all = d.mean.map(function (a) {{ return Math.abs(a[1]); }});
  d.days.forEach(function (s) {{ s.points.forEach(function (a) {{ all.push(Math.abs(a[1])); }}); }});
  var top = Math.max(500, Math.ceil(Math.max.apply(null, all) / 500) * 500);
  var sets = d.days.map(function (s) {{ return {{ label: s.label, data: s.points.map(pt), borderColor: 'rgba(235,104,52,0.35)', borderWidth: 1, pointRadius: 0, tension: 0.3 }}; }});
  sets.push({{ label: 'Average', data: d.mean.map(pt), borderColor: '#eb6834', borderWidth: 2.5, pointRadius: 0, tension: 0.3 }});
  new Chart(document.getElementById('recentvar'), {{
    type: 'line', data: {{ datasets: sets }},
    options: {{ responsive: true, maintainAspectRatio: false, animation: false,
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{
        title: function (i) {{ return hm(i[0].parsed.x); }},
        label: function (i) {{ var v = Math.round(i.parsed.y); return i.dataset.label + ': ' + Math.abs(v).toLocaleString() + ' ft ' + (v < 0 ? 'below' : 'above') + ' the call'; }} }} }} }},
      scales: {{ x: {{ type: 'linear', min: 720, max: 960, ticks: {{ stepSize: 60, color: muted, callback: function (v) {{ return hm(v); }} }}, grid: {{ display: false }} }},
                y: {{ min: -top, max: top, ticks: {{ stepSize: 500, color: muted, callback: function (v) {{ return v === 0 ? 'Call' : (v > 0 ? '+' : '') + v.toLocaleString(); }} }},
                      grid: {{ color: function (c) {{ return c.tick.value === 0 ? muted : grid; }}, lineWidth: function (c) {{ return c.tick.value === 0 ? 1.5 : 1; }} }} }} }} }}
  }});
}})();
</script>"""


def cumulus_seen_today(now: datetime) -> bool:
    """True once Kekoa's ridge log or Puunianiau's Kula band has logged today's first cumulus."""
    if first_cumulus_min(now) is not None:
        return True
    if FIRST_CLOUD_LOG.exists():
        log = pd.read_csv(FIRST_CLOUD_LOG, dtype=str)
        row = log[log.date == f"{now:%Y-%m-%d}"]
        return bool(len(row) and isinstance(row.iloc[0].get("puun_kula"), str) and row.iloc[0]["puun_kula"].strip())
    return False


CU_BY_CAMERA = False


def cameras_reading_today(now: datetime) -> bool:
    """Kekoa South frames read today: at least three since the morning window opened."""
    log = json.loads(RIDGE_FILE.read_text(encoding="utf-8"))
    start = (log.get("morning_window") or [None])[0]
    return (log.get("date") == f"{now:%Y-%m-%d}" and start is not None
            and sum(1 for k in log.get("points", {}) if k >= start) >= 3)


def first_cumulus_min(day: datetime):
    """Minute of the day the ridge log called first cloud, or None."""
    log = json.loads(RIDGE_FILE.read_text(encoding="utf-8"))
    fc = log.get("first_cloud") if log.get("date") == f"{day:%Y-%m-%d}" else None
    return int(fc[:2]) * 60 + int(fc[3:5]) if fc else None


def camera_stand_in(derived: list, cam: list, first_cu) -> list:
    """The camera line from first cumulus to the camera's first height: the
    camera sees cumulus but can't place them, so the derived base stands in
    (Sam, 11-10: "The camera curve begins when the cam recognizes cumies (and
    cannot determine height). Until height can be determined, derived is
    substituted"). Drawn green dashed; joins the camera's first point."""
    if first_cu is None or not derived:
        return []
    stop = cam[0][0] if cam else derived[-1][0]
    if first_cu >= stop:
        return []
    xs = [m for m, _ in derived]
    if first_cu < xs[0] or first_cu > xs[-1]:
        return []
    out = [[first_cu, round(float(np.interp(first_cu, xs, [v for _, v in derived])), -1)]]
    out += [[m, v] for m, v in derived if first_cu < m < stop]
    if cam:
        out.append(list(cam[0]))
    elif stop > first_cu:
        out.append([stop, derived[-1][1]])
    return out


def camera_hidden(day: datetime, why: str = "hidden") -> list:
    """Minutes of the day the camera logged this why: "hidden" (cloud or rain
    at it) or "no edge" (no call)."""
    c = camera_rows(f"{day:%Y-%m-%d}")
    if c.empty:
        return []
    return sorted(int(t[:2]) * 60 + int(t[3:5]) for t in c[c.why.fillna("") == why].time)


def base_chart(obs, now, up, end, cid="basechart", title="Cloudbase, derived vs forecast",
               with_forecast=True, proj=None, shapes=False) -> tuple[str, list, list]:
    """(html, derived, forecast): the derived base every 15 minutes through
    the upslope against that morning's forecast by hour."""
    day = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    core = _core(obs)
    stop = end if end is not None else obs.observed.max()
    derived = _kept_points(day, [(t, _derived_at(core, t), _stations_at(core, t))
                                 for t in pd.date_range(up.ceil("15min"), stop, freq="15min")])
    src = "that morning"
    try:
        saved = json.loads(MORNING_BASE_FILE.read_text(encoding="utf-8"))
        assert saved["date"] == f"{day:%Y-%m-%d}"
        fc = {int(h): v for h, v in saved["hours"].items()}
        src = f"the {saved['made']} morning forecast"
    except Exception:
        fc = safely(forecast_base_hours, day.date()) or {}
        src = "a later run (the morning forecast was not saved)"
    forecast = [[h * 60, v] for h, v in sorted(fc.items())]
    span = [up.hour * 60 + up.minute, stop.hour * 60 + stop.minute]
    note = (f"Derived from the stations every 15 minutes during the upslope; forecast by hour, "
            f"{src}." if with_forecast else "Derived from the stations every 15 minutes during the upslope.")
    # The forecast is still returned for the review notes and the scorecard,
    # just not drawn (Sam, 2026-10-17: derived-only charts).
    cam = safely(camera_points, day) or []
    # No camera height before the camera has seen cumulus (Sam, 11-10: "The
    # camera curve begins when the cam recognizes cumies"; 11-11: stray low
    # readings at 08:18-08:27, ~900 ft under derived, before first cumulus 09:02
    # -- "clouds away from the slope were used"). With no first cumulus logged,
    # the frames stand as they are.
    _fc = safely(first_cumulus_min, day)
    if _fc is not None:
        cam = [q for q in cam if q[0] >= _fc]
    hid = safely(camera_hidden, day) or []
    noc = safely(camera_hidden, day, "no edge") or []
    if cam:      # after the first height every frame without one is a no call
        noc = sorted(set(noc) | {m for w in ("slope clear", "bright")
                                  for m in (safely(camera_hidden, day, w) or []) if m > cam[0][0]})
    cam_line = safely(camera_smooth, cam) or []
    stand_in = safely(camera_stand_in, derived, cam, _fc) or []
    if stand_in and cam:
        # One running median across the stand-in and the camera frames, then
        # split at the first height, so dashed runs into solid without a step
        # (Sam, 11-10: "the transition from green dashed to green solid should
        # be smoothed").
        both = safely(camera_smooth, stand_in[:-1] + cam) or []
        stand_in = [q for q in both if q[0] <= cam[0][0]]
        cam_line = [q for q in both if q[0] >= cam[0][0]]
    fc_draw, fc_label = (forecast if with_forecast else []), "Forecast"
    if shapes:
        ev, ten = safely(shape_lines, now, derived) or (None, None)
        name = f"{now:%B}"
        proj = None
        if ev:
            fc_draw, fc_label = ev, "Yesterday call"
        if ten:
            proj = {"points": ten, "label": "10:00 line", "note": ""}
        if ev or ten:
            note += (f" Lines: the yesterday call's number and the 10:00 derived base, each carried to the "
                     f"usual {name} midday peak and held level after it. A front bends both down after noon. "
                     f"Drawn once, never redrawn.")
    if proj and proj.get("note"):
        note += " " + proj["note"]
    return (chart_html(cid, derived, fc_draw, span, note, title=title, camera=cam_line, cam_sub=stand_in,
                       hidden=hid, nocall=noc, proj=proj["points"] if proj else None,
                       proj_label=(proj or {}).get("label", "Forecast (sounding)"), fc_label=fc_label,
                       latest=safely(latest_edge, day, now, cam) if end is None else None),
            derived, forecast)


# A forecast base is an educated guess (Sam): hour by hour it missed the
# stations by 680-850 ft either way over 31 days (9/13-10/13), so the
# Forecast panel says "give or take" this much. The chart band that drew it
# was dropped (Sam, 2026-10-17).
FORECAST_BAND_FT = 700


# A sidebar on the derived base, under every Cloudbase chart (Sam, 11-11: "a
# 'sidebar' explanation of derived heights would be helpful"; option a).
DERIVED_EXPLAINER = (
    '<details class="sub" style="margin-top:6px"><summary style="cursor:pointer">How is the derived base worked out?'
    '</summary><div style="margin-top:6px;padding:8px 10px;border-left:3px solid var(--rule,#ddd)">'
    '<p style="margin:0 0 6px">Rising air cools about 5.4 &deg;F for every 1,000 ft it climbs, while its dew point '
    'drops only about 1 &deg;F. Where the two meet, the moisture condenses: that&rsquo;s the cloudbase. So a '
    'station&rsquo;s temperature and dew point tell how high its air would have to rise to make cloud: about 230 ft '
    'for every degree between them, added to the station&rsquo;s own height. 70 &deg;F with a 60 &deg;F dew point at '
    'Kula Ag (3,162 ft) gives about 5,400 ft.</p>'
    '<p style="margin:0 0 6px">The page does this for about a dozen slope stations every 15 minutes once the upslope '
    'has started, and shows the middle value.</p>'
    '<p style="margin:0">It can differ from the camera because the stations measure the air at the ground. Late in '
    'the day, or under cloud shade, that layer cools and moistens and no longer matches the air the thermals carry up, '
    'so the derived base reads low. Wet ground after dew or rain does the same in the morning. Before the upslope '
    'starts, the stations sit in the night&rsquo;s drainage air, so nothing is shown. When the camera has a reading, '
    'it leads.</p></div></details>')


def chart_html(cid, derived, forecast, span, note, nocu=None, title="", camera=None, hidden=None, nocall=None,
               proj=None, proj_label="Forecast (sounding)", fc_label="Forecast", cam_sub=None, latest=None) -> str:
    """Cloudbase line chart: derived (solid) and forecast (dashed) by minute of
    the day, the upslope shaded; derived and span may be empty for a forecast.

    One fixed scale, 3,500-7,000 ft, for every chart (Sam): the station
    estimate's 15-minute wobble reads as wobble, and days compare at a
    glance. It stretches only when a value falls outside."""
    # Every chart shows 09:00-16:00 (Sam): the flying day, nothing outside it.
    clip = lambda pts: [q for q in pts if 540 <= q[0] <= 960]
    derived, forecast, camera, proj = clip(derived), clip(forecast), clip(camera or []), clip(proj or [])
    cam_sub = clip(cam_sub or [])
    # The newest frame's own reading, a dot beside the 1-hour line (Sam, 11-14:
    # the hour's median sat 400-500 ft above the 12:14 frame as the base fell).
    latest = clip([latest] if latest else [])
    # Camera hidden (Sam, 10-29): a camera-sized dot in a caution colour on the
    # bottom axis for each frame with the slope lost in cloud or rain -- no height.
    hidden = [m for m in (hidden or []) if 540 <= m <= 960]
    # and a hollow grey dot for a frame with no call at all (Sam: "Use 2"), so
    # every frame shows: a reading, hidden, or no call.
    nocall = [m for m in (nocall or []) if 540 <= m <= 960]
    if span:
        span = [max(span[0], 540), min(span[1], 960)]
    data = json.dumps({"derived": derived, "forecast": forecast, "camera": camera, "camsub": cam_sub, "hidden": hidden, "proj": proj,
                       "nocall": nocall, "up": span, "nocu": nocu, "latest": latest})
    legend = ("" if not derived else
              '<span><span style="display:inline-block;width:16px;height:2px;background:#2a78d6;vertical-align:middle"></span> Derived (stations)</span>'
              '') + ('<span><span style="display:inline-block;width:16px;height:2px;background:#3f9d5a;vertical-align:middle"></span> Kekoa camera (1-hour median)</span>'
                     if camera else "") + (
              '<span><span style="display:inline-block;width:16px;border-top:2px dashed #3f9d5a;vertical-align:middle"></span> Cumulus seen, no camera height yet (stations)</span>'
              if cam_sub else "") + (
              '<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#3f9d5a;border:1.5px solid #fff;box-shadow:0 0 0 1px #3f9d5a;vertical-align:middle"></span> Latest frame</span>'
              if latest else "") + (
              '<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#e0a100;vertical-align:middle"></span> Camera hidden (cloud or rain)</span>'
              if hidden else "") + (
              '<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;border:1.5px solid #898781;box-sizing:border-box;vertical-align:middle"></span> Camera, no call</span>'
              if nocall else "")
    head = (f'<div style="font-weight:600;font-size:.9rem;margin:10px 0 2px">{esc(title)}</div>'
            if title else "")
    # The Forecast key only when there is a forecast line (Sam, 2026-10-17:
    # the derived-only charts still showed it).
    fkey = ('<span><span style="display:inline-block;width:16px;border-top:2px dashed #eb6834;'
            f'vertical-align:middle"></span> {esc(fc_label)}</span>' if forecast else "") + (
           '<span><span style="display:inline-block;width:16px;border-top:2px dashed #8a5cd6;'
           f'vertical-align:middle"></span> {esc(proj_label)}</span>' if proj else "")
    aria = "Derived cloudbase against the forecast through the day" if forecast else "Derived cloudbase through the day"
    return f"""{head}<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem;color:var(--muted,#6b6b66);margin:2px 0 4px">
{fkey}
{legend}</div>
<div style="position:relative;width:100%;min-width:0;height:220px"><canvas id="{cid}" role="img" aria-label="{aria}"></canvas></div>
{f'<div class="sub">{esc(note)}</div>' if note else ""}{DERIVED_EXPLAINER if derived else ""}
<script>
(function () {{
  var d = {data}, pt = function (a) {{ return {{x: a[0], y: a[1]}}; }};
  var dark = matchMedia('(prefers-color-scheme: dark)').matches, muted = '#898781', grid = dark ? '#2c2c2a' : '#e1e0d9';
  var nocu = {{ id: 'nocu', beforeDatasetsDraw: function (c) {{ if (!d.nocu) return; var x = c.scales.x, a = c.chartArea, g = c.ctx,
    x0 = x.getPixelForValue(d.nocu[0]), x1 = x.getPixelForValue(d.nocu[1]);
    g.save(); g.fillStyle = 'rgba(137,135,129,0.10)'; g.fillRect(x0, a.top, x1 - x0, a.bottom - a.top);
    g.fillStyle = muted; g.font = '11px sans-serif'; g.textAlign = 'center';
    g.fillText('No cumulus', (x0 + x1) / 2, a.top + (a.bottom - a.top) / 2); g.restore(); }} }};
  var band = {{ id: 'band', beforeDatasetsDraw: function (c) {{ if (!d.up) return; var x = c.scales.x, a = c.chartArea, g = c.ctx;
    g.save(); g.fillStyle = 'rgba(137,135,129,0.14)';
    g.fillRect(x.getPixelForValue(d.up[0]), a.top, x.getPixelForValue(d.up[1]) - x.getPixelForValue(d.up[0]), a.bottom - a.top); g.restore(); }} }};
  // Landmarks on the slope (Sam, 10-31): dashed lines across the chart.
  var marks = {{ id: 'marks', beforeDatasetsDraw: function (c) {{ var y = c.scales.y, a = c.chartArea, g = c.ctx;
    [[4600, 'Treeline'], [6200, 'Ferns']].forEach(function (m) {{
      if (m[0] < y.min || m[0] > y.max) return; var py = y.getPixelForValue(m[0]);
      g.save(); g.strokeStyle = muted; g.lineWidth = 1; g.setLineDash([4, 4]);
      g.beginPath(); g.moveTo(a.left, py); g.lineTo(a.right, py); g.stroke();
      g.setLineDash([]); g.fillStyle = muted; g.font = '11px sans-serif'; g.textAlign = 'right';
      g.fillText(m[1], a.right - 4, py - 4); g.restore(); }}); }} }};
  var hm = function (m) {{ return String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0'); }};
  var ys = d.derived.map(function (a) {{ return a[1]; }}).concat(d.forecast.map(function (a) {{ return a[1]; }})).concat(d.camera.map(function (a) {{ return a[1]; }})).concat(d.camsub.map(function (a) {{ return a[1]; }})).concat(d.proj.map(function (a) {{ return a[1]; }})).filter(function (v) {{ return v !== null; }});
  var xs = [540, 960];
  var ymin = Math.min(3500, Math.floor(Math.min.apply(null, ys) / 500) * 500);
  new Chart(document.getElementById('{cid}'), {{
    type: 'line',
    data: {{ datasets: [
      {{ label: 'Derived', data: d.derived.map(pt), borderColor: '#2a78d6', borderWidth: 2, pointRadius: 0, tension: 0.3 }},
      {{ label: 'Forecast', data: d.forecast.map(pt), borderColor: '#eb6834', borderWidth: 2, borderDash: [6, 4], pointRadius: 3, pointBackgroundColor: '#eb6834', tension: 0.3 }},
      {{ label: 'Forecast (sounding)', data: d.proj.map(pt), borderColor: '#8a5cd6', borderWidth: 2, borderDash: [3, 4], pointRadius: 0, tension: 0.3 }},
      {{ label: 'Kekoa camera', data: d.camera.map(pt), borderColor: '#3f9d5a', borderWidth: 2, pointRadius: 0, tension: 0.3 }},
      {{ label: 'Cumulus seen, no camera height yet', data: d.camsub.map(pt), borderColor: '#3f9d5a', borderWidth: 2, borderDash: [5, 4], pointRadius: 0, tension: 0.3 }},
      {{ label: 'Latest frame', data: d.latest.map(pt), showLine: false, pointRadius: 5, pointHoverRadius: 6,
         pointBackgroundColor: '#3f9d5a', pointBorderColor: dark ? '#1a1a19' : '#ffffff', pointBorderWidth: 2 }},
      {{ label: 'Camera hidden', data: d.hidden.map(function (m) {{ return {{x: m, y: ymin}}; }}), showLine: false, clip: false,
         pointRadius: 3, pointBackgroundColor: '#e0a100', borderColor: '#e0a100' }},
      {{ label: 'Camera, no call', data: d.nocall.map(function (m) {{ return {{x: m, y: ymin}}; }}), showLine: false, clip: false,
         pointRadius: 3, pointBorderWidth: 1.5, pointBackgroundColor: 'rgba(0,0,0,0)', borderColor: muted }}
    ] }},
    options: {{ responsive: true, maintainAspectRatio: false, interaction: {{ mode: 'nearest', axis: 'x', intersect: false }},
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{
        title: function (i) {{ return hm(i[0].parsed.x); }},
        label: function (i) {{ return i.dataset.label === 'Camera hidden' ? 'Camera hidden: cloud or rain at the camera'
          : i.dataset.label === 'Camera, no call' ? 'Camera: no call'
          : i.dataset.label + ': ' + Math.round(i.parsed.y).toLocaleString() + ' ft'; }} }} }} }},
      scales: {{
        x: {{ type: 'linear', min: xs[0], max: xs[1], ticks: {{ stepSize: 60, color: muted, callback: function (v) {{ return hm(v); }} }}, grid: {{ display: false }} }},
        y: {{ min: ymin,
              max: Math.max(7000, Math.ceil(Math.max.apply(null, ys) / 500) * 500),
              ticks: {{ stepSize: 500, color: muted, callback: function (v) {{ return v.toLocaleString(); }} }}, grid: {{ color: grid }} }}
      }} }},
    plugins: [nocu, marks]
  }});
}})();
</script>"""




def _hm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


FLAT_RANGE_FT = 300
FLAT_TREND_FT_H = 75


# An unusual afternoon fall (Sam, 11-16: "does the recap cite the obvious
# anomaly" -- the base fell ~2,300 ft after 12:00, bottom 3% of 60 November
# days). The fall from the late-morning high (10:00-12:30) to the lowest base
# after it, to 16:00, against the same measure on the month's history days;
# noted only when it is past the month's 90th percentile. Says what happened,
# not why (the valley-flow theory waits for more cases; Sam: "leave it"),
# beyond Sam's line (11-16): "We have ideas about why this happened."
FALL_PCT = 90


def _fall(vals: list):
    """(high, its minute, low after it, its minute, fall) from [minute, ft] points."""
    am = [(m, v) for m, v in vals if 600 <= m <= 750]
    if not am:
        return None
    hm, hv = max(am, key=lambda q: q[1])
    after = [(m, v) for m, v in vals if hm < m <= 960]
    if not after:
        return None
    lm, lv = min(after, key=lambda q: q[1])
    return hv, hm, lv, lm, hv - lv


def afternoon_fall_note(derived: list, month: int):
    got = _fall(sorted(derived))
    if not got:
        return None
    hv, hm, lv, lm, fall = got
    d = pd.read_csv(HERE / "history" / "days.csv", parse_dates=["date"])
    d = d[d.date.dt.month == month].dropna(subset=[f"b{h}" for h in range(10, 17)])
    hist = [f[4] for f in (_fall([[h * 60, r[f"b{h}"]] for h in range(10, 17)]) for _, r in d.iterrows()) if f]
    if len(hist) < 20 or fall < np.percentile(hist, FALL_PCT):
        return None
    name = datetime(2000, month, 1).strftime("%B")
    return (f"Base fell about {round(fall, -2):,.0f} ft from about {_hm(hm)} to {_hm(lm)} "
            f"({round(hv, -2):,.0f} to {round(lv, -2):,.0f} ft); a usual {name} afternoon falls about "
            f"{round(float(np.median(hist)), -2):,.0f} ft. We have ideas about why this happened.")


def day_notes(derived: list, forecast: list, inv, phase: dict, fired: dict, decay=None) -> list:
    """What the day did, for the review (Sam, 2026-10-17: "The daily recap can
    include such observations"). Fixed rules on the saved data, one per kind
    of observation; an ordinary day gives few or none."""
    notes = []
    if phase.get("wet"):
        start2 = phase["intervals"][0][0] if phase.get("intervals") else None
        notes.append((f"Saturated morning after {WET_CAUSE}" if WET_CAUSE else "Saturated, dew-fed morning")
                     + (f": low cloud until about {start2}." if start2 else "."))
    pts = sorted(derived)
    # the biggest 30-minute rise of the base
    best = None
    for (m0, v0), (m1, v1) in zip(pts, pts[2:]):
        if m1 - m0 == 30 and (best is None or v1 - v0 > best[2]):
            best = (m0, m1, v1 - v0)
    if best and best[2] >= 700:
        notes.append(f"Base stepped up about {round(best[2], -2):,.0f} ft between {_hm(best[0])} and "
                     f"{_hm(best[1])} as mixing took over.")
    # a plateau: the base held flat for 2 h or more -- the stations'
    # own sign of a cap, with no model lid needed (Sam, 2026-10-17: the
    # Kahului inversion is useless for our purposes)
    # Flat means not changing (Sam, 2026-10-18: "Held flat has nothing to do
    # with the height of the base. It has to do with change in height"): the
    # 400 ft band alone called a steady 150 ft/h climb (4,920 -> 5,510,
    # 11:30-15:30) "held flat". Now within 300 ft AND a fitted trend under
    # 75 ft an hour.
    def _flat(r):
        if max(x for _, x in r) - min(x for _, x in r) > FLAT_RANGE_FT:
            return False
        ms, vs = np.array([m for m, _ in r], float), np.array([x for _, x in r], float)
        return abs(np.polyfit(ms, vs, 1)[0] * 60) <= FLAT_TREND_FT_H if len(r) >= 3 else True
    run, longest = [], []
    for m, v in pts:
        run = run + [(m, v)] if run and m - run[-1][0] == 15 else [(m, v)]
        while len(run) > 1 and not _flat(run):
            run = run[1:]
        longest = run if len(run) > len(longest) else longest
    if len(longest) >= 9:
        mean = sum(v for _, v in longest) / len(longest)
        hrs = (longest[-1][0] - longest[0][0]) / 60
        held = (f"Base held flat at about {round(mean, -2):,.0f} ft from {_hm(longest[0][0])} "
                f"for about {hrs:.0f} hour{'s' if round(hrs) != 1 else ''}")
        # The late-day decay (Sam, 2026-10-17: "dissipating, from base up"):
        # the stations' sky clearing while the base held.
        notes.append(held + (f", then the cloud decayed from the base up from about {decay}." if decay else "."))
    elif decay:
        notes.append(f"The cloud decayed from the base up from about {decay}.")
    # (The "forecast peaked at X" note went with the hourly forecast, 2026-10-20.)
    if fired:
        parts = []
        # Named, not just numbered (Sam, 2026-10-17: "p3 and p4 are claimed
        # but not defined"): the ID stays for finding it in patterns.py.
        names = {q["id"]: q["name"] for q in patterns.PATTERNS if q["active"]}
        for pid in sorted({k.rstrip("c") for k in fired} & set(names)):
            t = fired.get(pid)
            c = fired.get(pid + "c")
            parts.append(f"{names[pid]} ({pid})" + (f" from {t}" if t else "") + (f", confirmed {c}" if c else ""))
        if parts:
            notes.append("Watched for: " + "; ".join(parts) + ".")
    return notes


# Which surface air feeds Kula's thermals (Sam, 11-11: "lower elevation
# stations may be more appropriate when taking upslope drift into account";
# "log it"). Each afternoon, 10:00-14:00, each slope station's own air released
# at its own height through the sounding: Kula Ag (the page's rating), the
# lower stations' average (Pulehu to Lower Kimo Dr) and the strongest station
# below Kula Ag. Kept for pilot reports to judge; the page is unchanged.
THERMAL_SOURCES_LOG = HERE / "docs" / "thermal_sources.json"
THERMAL_LOWER = ("Pulehu", "MECO Naalaea Rd", "Kaonoulu 1", "MECO Kula", "MECO Kaamana St", "MECO Lower Kimo Dr")
THERMAL_BELOW_KA = THERMAL_LOWER + ("Keokea",)


# The slope's heating, measured, for the thermal call (Sam, 12-13:
# "radiometers may be useful for thermal calls?" -> "log it. but keep the log
# at 3 months. No telling when the road might open"). Logging only; checked
# later against pilot climbs (IGC) -- Sam's day calls are webcam looks and not
# ground truth for strength. Kula Ag and Keokea, 10:00-14:00 means: net
# radiation (Rnet), ground heat flux (SHF), the energy left for the air and
# for evaporation (Rnet - SHF), soil moisture (SM_1), ground surface minus air
# temperature (the direct sign of the ground heating the air), sunlight as a
# share of clear sky. Plus the day's measured thermal word, thermal.py's lift
# top (Kula Ag air through the midday run), and a Deardorff w* with half the
# available energy heating the air -- a placeholder share (Kula Ag is
# irrigated; Keokea drier), to be fitted to climbs.
THERMAL_ENERGY_LOG = HERE / "docs" / "thermal_energy_log.csv"
THERMAL_ENERGY_KEEP_DAYS = 92
ENERGY_STATIONS = {"0119": "kula_ag", "0116": "keokea"}
SENSIBLE_SHARE = 0.5


def log_thermal_energy(obs, now: datetime, cap, word) -> None:
    day = f"{now:%Y-%m-%d}"
    rows = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids=",".join(ENERGY_STATIONS),
                       var_ids="Rnet_1_Avg,SHF_1_Avg,SM_1_Avg,Tsrf_1_Avg,Tair_1_Avg,SWin_1_Avg",
                       start_date=f"{day}T10:00:00-10:00", end_date=f"{day}T14:00:00-10:00", row_mode="json", limit=100000)
    if not rows:
        return
    x = pd.DataFrame(rows)
    x["t"] = pd.to_datetime(x.timestamp).dt.tz_convert(HST)
    x["value"] = pd.to_numeric(x.value, errors="coerce")
    p = x.pivot_table(index=["t", "station_id"], columns="variable", values="value").reset_index()
    p["clear"] = mesonet.clear_sky(pd.DatetimeIndex(p.t))
    row = {"date": day, "word": word or ""}
    got = safely(thermal_today, obs, now, cap) if len(obs) else None
    top = None
    if got is not None and len(got):
        mid = got[got.index.isin(range(10, 15))] if "hour" not in got else got[got.hour.between(10, 14)]
        if len(mid) and "top_ft" in mid:
            top = float(mid.top_ft.mean())
    row["lift_top_ft"] = round(top, -1) if top else ""
    depth_m = (top - RELEASE_FT) / 3.281 if top and top > RELEASE_FT else None
    for sid, name in ENERGY_STATIONS.items():
        q = p[p.station_id == sid]
        if q.empty:
            continue
        m = lambda c: float(q[c].mean()) if c in q and q[c].notna().any() else None
        rnet, shf = m("Rnet_1_Avg"), m("SHF_1_Avg")
        avail = rnet - shf if rnet is not None and shf is not None else None
        tsrf, tair = m("Tsrf_1_Avg"), m("Tair_1_Avg")
        sun = float((q.SWin_1_Avg / q.clear.where(q.clear > 50)).mean()) if "SWin_1_Avg" in q else None
        w = None
        if avail is not None and avail > 0 and depth_m:
            w = (9.81 / ((tair or 20) + 273.15) * SENSIBLE_SHARE * avail / (1.05 * 1005) * depth_m) ** (1 / 3)
        r = lambda v, k=0: "" if v is None or v != v else round(v, k)
        row.update({f"{name}_rnet": r(rnet), f"{name}_shf": r(shf), f"{name}_avail": r(avail),
                    f"{name}_soil_moist": r(m("SM_1_Avg"), 3), f"{name}_srf_minus_air_c": r(None if tsrf is None or tair is None else tsrf - tair, 1),
                    f"{name}_sun": r(sun, 2), f"{name}_wstar_fpm": r(None if w is None else w * 196.85)})
    old = pd.read_csv(THERMAL_ENERGY_LOG, dtype=str) if THERMAL_ENERGY_LOG.exists() else pd.DataFrame(columns=list(row))
    allr = pd.concat([old[old.date != day], pd.DataFrame([row])], ignore_index=True).sort_values("date")
    cut = f"{now - timedelta(days=THERMAL_ENERGY_KEEP_DAYS):%Y-%m-%d}"
    allr[allr.date >= cut].to_csv(THERMAL_ENERGY_LOG, index=False)


def log_thermal_sources(obs, now: datetime, cap) -> None:
    if cap is None or not len(obs):
        return
    day = f"{now:%Y-%m-%d}"
    o = obs[obs.observed.dt.date == now.date()].dropna(subset=["temp_f", "dew_f"])
    o = o[o.observed.dt.hour.between(10, 14) & o.name.isin(THERMAL_BELOW_KA + ("Kula Ag",))]
    per = {}
    for name, g in o.groupby("name"):
        hrs = g.groupby(g.observed.dt.hour).agg(temp_f=("temp_f", "mean"), dewpoint_f=("dew_f", "mean")).reset_index()
        hrs = hrs.rename(columns={"observed": "hour"}).assign(day=day)
        got = th.assess(hrs, float(g.elev_ft.iloc[0]), window=(10, 14), path=cap)
        if not got.empty:
            ti = float(got.ti_c.mean())
            per[name] = {"elev_ft": float(g.elev_ft.iloc[0]), "ti_c": round(ti, 2), "word": th.describe(ti),
                         "hours": int(len(got))}
    if not per:
        return
    rec = {"made": f"{now:%Y-%m-%d %H:%M}", "sounding": f"{sd.run_time(cap):%Y-%m-%d %HZ}", "stations": per}
    if "Kula Ag" in per:
        rec["kula_ag"] = per["Kula Ag"]
    low = [per[n]["ti_c"] for n in THERMAL_LOWER if n in per]
    if low:
        m = sum(low) / len(low)
        rec["lower_mean"] = {"ti_c": round(m, 2), "word": th.describe(m), "stations": len(low)}
    below = [(per[n]["ti_c"], n) for n in THERMAL_BELOW_KA if n in per]
    if below:
        ti, n = min(below)
        rec["strongest_below"] = {"station": n, "ti_c": round(ti, 2), "word": th.describe(ti)}
    try:
        log = json.loads(THERMAL_SOURCES_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    log[day] = rec
    keep = sorted(log)[-200:]
    THERMAL_SOURCES_LOG.write_text(json.dumps({k: log[k] for k in keep}, indent=0), encoding="utf-8")


def day_review(obs, now, up, evening, rnet, word, model, fc_today, fc_pair, entries, inv=None) -> dict:
    """The whole flying day, for the Today panel after the upslope ends."""
    day = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    end = upslope_end(rnet, evening) if up is not None else None
    fc_word = strength_word(fc_today["thermal"]) if fc_today is not None else None
    said = []

    therm = "Unavailable"
    if word:
        therm = (f"<strong>{word}</strong> for the day, 10:00–14:00<div class=\"sub\">Kula Ag's measured "
                 f"air through the {model} sounding (thermal.py)"
                 + (f"; forecast was {fc_word}" if fc_word else "") + "</div>")
        said.append(f"A {word.lower()} day" + (f" (forecast {fc_word.lower()})" if fc_word else "") + ".")
        tm = safely(thermal_moves, THERM_HOURS)
        if tm:
            said.append(tm)

    if up is not None:
        up_html = (f'<span class="num">{up:%H:%M}</span> to about <span class="num">{end:%H:%M}</span>'
                   if end is not None else f'From about <span class="num">{up:%H:%M}</span>')
        if evening and evening[0] == "drain":
            up_html += f'<div class="sub">Drainage from about {evening[1]:%H:%M}</div>'
        said.append(f"The upslope ran from about {up:%H:%M}"
                    + (f" to about {end:%H:%M}." if end is not None else "."))
    else:
        up_html = "No clear upslope today"
        said.append("No clear upslope today.")

    chart_html = "Not derived<div class=\"sub\">No upslope, so no slope air to derive it from</div>"
    derived, forecast = [], []
    if up is not None and len(obs):
        got = safely(base_chart, obs, now, up, end, "basechart", "Cloudbase", False, None, True)
        if got and got[1]:
            chart, derived, forecast = got
            dv = [v for _, v in derived]
            lo_m, hi_m = up.hour * 60 + up.minute, (end or obs.observed.max()).hour * 60 + (end or obs.observed.max()).minute
            fv = [v for m, v in forecast if lo_m <= m <= hi_m]
            # Not repeated in words (Sam, 2026-10-17: "since derived cloudbase is
            # charted it does not need to be repeated in text"): no "Cloudbase
            # held X-Y" sentence and no Cloudbase row in the review.
            chart_html = ""
            # But say what kind of day it was for the month, and what the call
            # the evening before said (Sam, 2026-10-20: "daily wrap up ignores
            # the fact that base was high, very high").
            mid = [v for m, v in derived if 11 * 60 <= m <= 14 * 60]
            cam_mid = [v for m, v in (safely(camera_points, now) or []) if 11 * 60 <= m <= 14 * 60]
            by_cam = len(cam_mid) >= CAMERA_BASE_DAYS
            if by_cam:
                mid = cam_mid
            cat = rules.category(sum(mid) / len(mid), now.month) if mid else None
            if cat in ("high", "low"):
                lo, hi = MONTH_BASE_RANGE[now.month]
                said.append(f"A {cat} day for {now:%B}: the base reached about {ft(round(max(dv), -2))} ft "
                            f"(normal {lo:,}–{hi:,} ft)." if cat == "high" else
                            f"A low day for {now:%B}: the base stayed down near {ft(round(sum(mid) / len(mid), -2))} ft "
                            f"(normal {lo:,}–{hi:,} ft).")
            try:
                call = json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(f"{now:%Y-%m-%d}") or {}
            except Exception:
                call = {}
            if cat and call.get("base"):
                want = {"low": ("Low",), "high": ("May be high", "Leaning high")}.get(cat, ("Normal",))
                said.append(f"Yesterday evening, the page called it {call['base'].lower()}"
                            + (f", about {call['ft']:,.0f} ft" if call.get("ft") else "")
                            + (", a hit." if call["base"] in want else ", a miss."))
            # The numbers too, once the page gives one (Sam, 10-23: "Since a
            # cloudbase number is being provided the recap needs to reflect it").
            if mid and (call.get("ft") or call.get("ft_am") or call.get("ft_9")):
                m = round(sum(mid) / len(mid), -2)
                vs = lambda v: ("right on" if abs(m - v) < 100 else
                                f"{abs(m - v):,.0f} ft {'higher' if m > v else 'lower'} than")
                said.append(f"Midday the base averaged about {m:,.0f} ft" + (" by the Kekoa camera" if by_cam else "")
                            + (f", {vs(call['ft'])} yesterday evening's number" if call.get("ft") else "")
                            + (f"; the morning update said about {call['ft_am']:,.0f} ft"
                               + (" and was right on" if abs(m - call["ft_am"]) < 100 else
                                  f", off by {abs(m - call['ft_am']):,.0f} ft")
                               if call.get("ft_am") else "")
                            # The 10:00 number from the 09:00 base (Sam, 11-09: "use the 10:00 for the wrapup").
                            + (f"; at 10:00, from the 09:00 base, about {call['ft_9']:,.0f} ft"
                               + (" and was right on" if abs(m - call["ft_9"]) < 100 else
                                  f", off by {abs(m - call['ft_9']):,.0f} ft")
                               if call.get("ft_9") else "") + ".")

    ld = line_day(entries)
    if ld:
        common, far = ld
        line_html = (f"{esc(_cap(common))}<div class=\"sub\">Most of the day, {len(entries)} updates"
                     + (f". Furthest south about {far[1]}: {esc(_cap(far[0]))}" if far else "") + "</div>")
        said.append(line_moves(entries))
    else:
        line_html = "Not located<div class=\"sub\">No readings logged during the upslope</div>"

    lw = (safely(lower_wind, obs, up, end if end is not None else obs.observed.max())
          if up is not None and len(obs) else None)
    wind_html = ((f'<span class="num">{lw["avg"]:.0f} mph</span>'
                  + (f', gusts to {lw["gust"]:.0f}' if lw["gust"] is not None else "")
                  + '<div class="sub">Lower elevations, during the upslope</div>')
                 if lw else "Unavailable")

    _day0 = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    decay = safely(decay_time, _day0, derived) if derived else None
    notes = (safely(day_notes, derived, forecast, inv, PHASE, _patterns_today(f"{now:%Y-%m-%d}"), decay) or []
             if up is not None and len(obs) and got and got[1] else [])
    # In "What the day did" (Sam, 11-16: tried as its own paragraph, "worked
    # better in 'what the day did'").
    fall = safely(afternoon_fall_note, derived, now.month) if notes or (up is not None and derived) else None
    if fall:
        notes = notes + [fall]
    trend = safely(camera_trend, derived, safely(camera_points, now) or []) if derived else None
    if trend:
        notes = notes + [trend]
    notes_html =('<div class="watch"><div class="kind">What the day did</div><ul>'
                  + "".join(f"<li>{esc(n)}</li>" for n in notes) + "</ul></div>") if notes else ""
    gaps = safely(dropout_sentence, now)
    if gaps:
        said.append(gaps)
    if now.hour >= 16:
        safely(log_fuzzy_outcome, now)
    return {"date": f"{now:%Y-%m-%d}", "word": word, "summary": " ".join(said),
            "therm": therm, "base": chart_html, "notes": notes,
            # The variance chart left the wrap-up for the Forecast panel's recent
            # average (Sam, 11-10: "Drop the variance chart from the daily wrap up.
            # Put the average variance chart on Tomorrow").
            "chart": notes_html + (chart if up is not None and len(obs) and got and got[1] else ""),
            "line": line_html,
            "up": up_html, "wind": wind_html}


def build() -> str:
    now = datetime.now(HST)
    global FORECAST_AIR_WARM_F
    FORECAST_AIR_WARM_F = safely(air_warm, now) or 0.0
    obs = safely(observations, now)
    obs = obs if obs is not None else pd.DataFrame()
    cap = safely(sd.fetch, cap_model(now))

    # today
    base = safely(cloudbase_now, obs) if len(obs) else None
    therm = safely(thermal_today, obs, now, cap) if len(obs) else None
    global THERM_HOURS
    THERM_HOURS = therm
    up, last_drain = safely(upslope_since, obs) or (None, None) if len(obs) else (None, None)
    rnet = safely(net_radiation, now) if now.hour >= 15 and up is not None and len(obs) else None
    evening = safely(evening_state, obs, rnet) if up is not None and len(obs) else None
    down = safely(sundown, now) if now.hour >= 15 else None
    if up is not None and down is not None and not (evening and evening[0] in ("over", "drain")):
        evening = ("over", evening[1] if evening else down)     # it's dark, whatever reported
    # Night (Sam: the page should know): from the end of the upslope -- or 18:00
    # on a day without one -- until the next upslope, the Today panel shows the
    # day in review and the Forecast panel the next flying day.
    day_over = ((up is not None and evening is not None and evening[0] in ("over", "drain"))
                or (up is None and (now.hour >= 18 or down is not None)))
    before_up = up is None and now.hour < 12
    ladder_start = ladder_or_last(now)
    ladder, sun_hour = ladder_start if ladder_start else ([], None)
    # Haleakala's shadow: direct sun reaches Kula Ag 07:15-08:45 by season (SUN_ON),
    # so before the first full sunlit hour the stations get only skylight and read as
    # if under cloud -- 26% at Kula Ag with a clear sky on 2026-10-14 (Sam).
    sun_on, first_hr = SUN_ON[now.month], first_sun_hour(now.month)
    sun_on_at = now.replace(tzinfo=None, hour=int(sun_on[:2]), minute=int(sun_on[3:]),
                            second=0, microsecond=0)
    # The window must start after the sun is on Kula; with the Mesonet's lag
    # the first one lands about 75 minutes after.
    first_at = f"{sun_on_at + timedelta(minutes=75):%H:%M}"
    in_shadow = sun_hour is None or sun_hour < sun_on_at
    if in_shadow:
        ladder = []
    global SHADOWED
    SHADOWED = ({n for n, late in LATE_SUN_MIN.items() if sun_hour < sun_on_at + timedelta(minutes=late)}
                if ladder and sun_hour is not None else set())
    ladder = [(n, e, None if n in SHADOWED else v) for n, e, v in ladder]
    night = now.hour >= 19 or down is not None   # sun down: no sunlight ladder
    if night:
        ladder = []
    pos_lad = safely(line_now, obs, now)
    pos, lad = pos_lad if pos_lad else (None, pd.DataFrame())
    week, hours, inv_today, inv_tom, fc_made = unpack(forecast(now, cap), now)
    # Today's forecast, shown in place of each measured item until its gate
    # opens (Sam: "I'm drinking my coffee and thinking about going flying").
    fc_today = week.loc[now.date()] if week is not None and now.date() in week.index else None
    fc_pair = hours.get(now.date()) if hours else None

    ka_sun = next((s for n, e, s in ladder if n == "Kula Ag"), None)
    # The Kula side of the slope, Keokea to Park HQ (Sam, 2026-10-14): Kula Ag
    # alone sat in a gap at 83% while the side averaged 56%. Each station is
    # capped at 100% so cumulus-edge spikes don't lift the average. Pulehu and
    # Piiholo (trade air) and Nene/Summit (above the cumulus) stay out.
    side = [min(s, 1.0) for n, e, s in ladder if n in KULA_SIDE and s is not None]
    side_best = max(side) if side else None              # for the Flat check
    # The Sun row averages the Kula-side stations BELOW the cloudbase -- Kula
    # Ag and Keokea (Sam, 2026-10-14): the upper ones (Kula 1, Kamehamenui,
    # Park HQ, 6,550-6,930 ft) sit up among the cumulus, and their shade is
    # not the ground pilots thermal from.
    # Pulehu joins when its wind was upslope through that hour (Sam): it is
    # Kula-side terrain below the base, but trade air pulses round it.
    sun_names, pulehu_out = ["Kula Ag", "Keokea"], False
    if sun_hour is not None and len(obs):
        pu = obs[(obs.station_id == "042HI") & obs.wind_dir.notna()
                 & obs.observed.between(sun_hour, sun_hour + timedelta(hours=1))]
        if len(pu) >= 3 and FIT_UP_FROM <= cv.mean_direction(pu.wind_dir) <= 320:
            sun_names.append("Pulehu")
        elif len(pu) >= 3:
            pulehu_out = True
    low_sun = [(n, min(s, 1.0)) for n, e, s in ladder if n in sun_names and s is not None]
    side_sun = sum(v for _, v in low_sun) / len(low_sun) if low_sun else None
    latest = None if therm is None else therm.iloc[-1]
    verdict_now = None if latest is None else latest["verdict"]

    # cloudbase text -- an estimate from ground stations, never stated as seen
    if base:
        mid = round(base["mid"], -2)
        if base["hi"] - base["lo"] > 1000:
            base_html = (f'<span class="num">{ft(round(base["lo"], -2))}–{ft(round(base["hi"], -2))} ft</span>'
                         f'<div class="sub">Stations disagree; middle about {ft(mid)} ft '
                         f'({base["n"]} stations, {base["at"]:%H:%M})</div>')
        else:
            base_html = (f'<span class="num">About {ft(mid)} ft</span>'
                         f'<div class="sub">Station estimate, {ft(round(base["lo"], -2))}–'
                         f'{ft(round(base["hi"], -2))} ft ({base["n"]} stations, {base["at"]:%H:%M})</div>')
    else:
        base_html = "Unavailable"
    # Before the upslope the slope's air is the night's drainage layer and the
    # stations disagree wildly (3,000-7,900 ft at 07:17 on 2026-10-14); Sam:
    # "absurd". The derived base starts once the upslope sets in.
    base_label = "Derived<br>Cloudbase"
    cu = safely(first_cumulus, now) if up is not None else None
    cu_clear = bool(cu) and cu[0] == "clear"
    # Never "No cumulus yet" while the camera sees cloud along the ridge (Sam,
    # 2026-10-22: "What I want to avoid is the report saying no clouds yet
    # when they are clearly visible"): the camera called first cloud within
    # 8-17 min of Sam on 10-20/21/22; the stations' sky readings can lag.
    safely(log_ridge, now)
    safely(fill_camera_derived, now)
    cam_now = safely(camera_recent, now) if 7 <= now.hour < 18 else None
    if cam_now:
        stations = (f"about {ft(round(base['mid'], -2))} ft ({base['n']} stations, {base['at']:%H:%M})"
                    if base else "unavailable")
        if cam_now.get("hidden"):
            base_html = (f'<span class="num">Slope hidden</span>'
                         f'<div class="sub">Kekoa camera, the last 30 minutes to {cam_now["at"]}: '
                         f'cloud or rain at the camera. Stations: {stations}.</div>')
        elif cam_now["clear"] and base and safely(camera_sees_cloud, now):
            # Cumulus in view but none over the read box yet (Sam, 11-10:
            # "clouds away from the slope can't be measured ... find visible
            # cumies and assume the station call is correct until a definitive
            # cam call"): 11-10 the ridge log saw cloud from 11:33, the box
            # first read a base at 12:24.
            _first = (json.loads(RIDGE_FILE.read_text(encoding="utf-8")).get("first_cloud") or "")
            base_html = (f'<span class="num">About {ft(round(base["mid"], -2))} ft</span>'
                         f'<div class="sub">Cumulus in view{" since " + _first if _first else ""}, not yet over the '
                         f"camera's slope: the stations' estimate ({base['n']} stations, {base['at']:%H:%M}) "
                         f'until the Kekoa camera reads a base.</div>')
        elif cam_now["clear"]:
            # No number: a clear slope says no cloud sits ON it up to the
            # skyline (~7,300 ft), not that every cloud is above that.
            base_html = (f'<span class="num">No cloud on the slope</span>'
                         f'<div class="sub">Kekoa camera, the last 30 minutes to {cam_now["at"]}. '
                         f'Stations: {stations}.</div>')
        else:
            base_html = (f'<span class="num">About {ft(cam_now["ft"])} ft</span>'
                         f'<div class="sub">Kekoa camera, median of the last hour to {cam_now["at"]}. '
                         f'Stations: {stations}.</div>')
        base_label = "Cloudbase"
    if cu_clear and safely(camera_sees_cloud, now):
        cu_clear = False
    if cu:
        cu_clear = settle("cu_clear", cu_clear, now)
    # "No cumulus over the slope YET" only until the day's first cumulus is
    # logged (Sam, 12-13: "Current app says no cumulus. That's wrong" -- the
    # sunlight-based call came back at 09:54, 10:46 and 11:27 after Kekoa's
    # ridge log had first cloud at 09:58 and Puunianiau's Kula band at 09:52;
    # small cumulus don't shade the stations and come and go in the frames).
    if cu_clear and safely(cumulus_seen_today, now):
        cu_clear = False
    # Cameras first (Sam, 12-13: "So it was based only on radiometers. Now we
    # know better"): while Kekoa's frames are being read today, cumulus is what
    # the cameras have seen (Kekoa's ridge or Puunianiau's Kula band), and the
    # sunlight readings only stand in when they aren't.
    global CU_BY_CAMERA
    CU_BY_CAMERA = False
    if up is not None and safely(cameras_reading_today, now):
        seen = safely(cumulus_seen_today, now)
        if seen is not None:
            cu_clear, CU_BY_CAMERA = not seen, True
    global WET_CAUSE
    WET_CAUSE = safely(wet_cause, now)
    mc = safely(morning_cloud, obs, now) if up is None and 6 <= now.hour < 12 and len(obs) else None
    # The sky radiometers can't tell a mid-level deck from low cloud: 10-31 a
    # grey layer well above the crest read 0.99 and the page said "Low cloud is
    # down to about 3,500 ft" over a clear slope (Sam: "a mistaken
    # observation?"). The camera seeing the slope clear overrules them.
    # The upper stations placing the layer above the slope count the same way
    # (11-01 07:40: "Low cloud down to about 3,700 ft" under a deck based near
    # 7,000 ft, the camera's last reading too old to overrule it).
    deck = safely(upper_deck, obs, now) if up is None and 6 <= now.hour < 12 and len(obs) else None
    if mc and mc.get("overhead") and cam_now and cam_now["clear"]:
        mc.update(overhead=False, aloft="camera")
    elif mc and mc.get("overhead") and deck:
        mc.update(overhead=False, aloft="stations")
    global PHASE
    # Dew-morning phases: the base is always all stations; in phase 2 the
    # highest stations forecast how far it lifts once the dew dries (Sam,
    # 2026-10-18: "It was used to provide forecast of lifting").
    PHASE = safely(update_phase, obs, now, bool(mc and mc.get("dewy")), up, day_over, bool(mc)) or {}
    if PHASE.get("phase") == 2 and base and len(obs):
        _c = _core(obs)
        _c = _c[_c.observed >= obs.observed.max() - STALE]
        _lat = _c.sort_values("observed").groupby("station_id").tail(1)
        if len(_lat) >= 3:
            _up, _names = _upper_pair(_lat)
            # After rain no lift is predicted (Sam, 10-29: "drop the prediction. If and
            # when it lifts the report will change"): on 10-28/29 it rained on and off
            # for two days and the base never lifted.
            if rained(now):
                base_html = (f'<span class="num">About {ft(round(base["mid"], -2))} ft</span>'
                             f'<div class="sub">The lower slope is wet from the rain</div>')
            else:
                _cause = wet_cause(now)
                wet = (f"The lower slope is still wet from {_cause}" if _cause
                       else "The lower slope is still damp from the dew overnight")
                # No sun, no drying (Sam, 10-31: "it's too wet to dry with no
                # sun"; "wet ground = less sun"): no lift prediction.
                if side_sun is not None and side_sun < DRY_SUN_MIN:
                    sub = wet
                else:
                    sub = (f'{wet}. The highest station ({", ".join(_names)}) is at about '
                           f'{ft(round(_up, -2))} ft: the base should lift toward that as it dries')
                base_html = (f'<span class="num">About {ft(round(base["mid"], -2))} ft</span>'
                             f'<div class="sub">{sub}</div>')
    if mc:
        base_label = "Morning<br>cloud" if mc.get("overhead") else "First<br>clouds"
        dew = (f"; Kula Ag {mc['ka_t']:.0f}/{mc['ka_td']:.0f} °F ({mc['ka_rh']:.0f}%)"
               + (f", dew point up {mc['rise']:.0f} °F since {mc['since']:%H:%M}"
                  + ((" as the wet ground dries" if WET_CAUSE else " as the night's dew evaporates")
                     if mc.get("dewy") else "")
                  if mc.get("rise", 0) >= 1.5 else "") if "ka_t" in mc else "")
        # No hourly forecast feet here (Sam, 2026-10-18: Today showed 5,600 -> 5,400
        # while the Forecast panel's category said 4,500-5,400); the Forecast
        # panel carries today's call until the upslope.
        base_html = (f'Low cloud down to about <span class="num">{ft(round(mc["base"], -2))} ft</span>'
                     f'<div class="sub">{mc["n_wet"]} of {mc["n"]} slope stations near saturation{dew}</div>'
                     if mc.get("overhead") else
                     f'About <span class="num">{ft(round(mc["base"], -2))} ft</span>'
                     f'<div class="sub">{mc["n_wet"]} of {mc["n"]} slope stations near saturation; '
                     + (f'Kekoa camera sees the slope clear under a cloud layer overhead{dew}</div>'
                        if mc.get("aloft") == "camera" else
                        f'a cloud layer is overhead, above the slope{dew}</div>'
                        if mc.get("aloft") else f'no cloud overhead yet{dew}</div>'))
    elif up is None and now.hour < 12 and PHASE.get("morning") and (_fc := safely(slope_lcl, obs)):
        # The morning line has fired today but the slope has dried below it in
        # the sun, before the upslope registers (Sam, 2026-10-18: "latest
        # update lost the low cloud call" just as the first wisps formed).
        base_label = "First<br>clouds"
        warm = "The slope is drying as it warms; the" if safely(slope_warming, obs) else "The"
        base_html = (f'About <span class="num">{ft(round(_fc, -2))} ft</span>'
                     f'<div class="sub">{warm} derived base takes over once the upslope sets in</div>')
    elif up is None and now.hour < 12:
        base_html = (f'Not yet<div class="sub">Derived once the upslope sets in, '
                     f"usually about {UPSLOPE_TYPICAL[now.month]}. Today's call is in the Forecast panel</div>")
    elif base and cu_clear:
        # Sam, 12-15 ("No Kula cumulus"): on 12-15, a cloudless day, the page
        # had said "About 5,300 ft ... Cumulus in view since 07:58".
        seen_by = ("the cameras have seen none over the slope today" if CU_BY_CAMERA
                   else "no cloud over the slope in the sunlight readings")
        base_html = (f'<span class="num">No Kula cumulus</span><div class="sub">They would form near about '
                     f'{ft(round(base["mid"], -2))} ft, the condensation level derived from '
                     f'the stations ({base["n"]} stations, {base["at"]:%H:%M}); {seen_by}</div>')
    elif evening and evening[0] in ("over", "drain"):
        # Same for the evening: once the slope is losing heat the stations
        # read the drainage layer, not a cloudbase (Sam: gate the evening).
        base_html = ('Done for the day<div class="sub">The upslope is over; the derived '
                     "base returns with tomorrow's upslope</div>")
    # The midday number from the 09:00 base (Sam, 11-09: "use 1"), under the
    # measured base from 10:00 until the midday readings take over at noon.
    if 10 <= now.hour < 12 and up is not None and base_html.endswith("</div>"):
        noon_ft = safely(midday_from_nine, now, cap)
        if noon_ft:
            safely(log_call_ft, now.date(), "ft_9", noon_ft)
            base_html += (f'<div class="sub">Midday (11:00–14:00): probably about {ft(noon_ft)} ft, '
                          f'from the 09:00 base</div>')

    # No Ceiling row (Sam, 2026-10-17: "Kahului inversion is useless for our
    # purposes"): too low on 9/21 (the slope broke through), and on 10-17 it
    # came and went run to run while Kula sat capped at ~5,000 ft. The
    # inversion is still logged (scorecard inv_base/inv_top) to keep checking.
    ceil_html = ""

    # upslope text
    if evening and up is not None:
        kind, since = evening
        up_html = {
            # In time order (Sam): when it began, then how it is ending.
            "drain": f'Began about <span class="num">{up:%H:%M}</span>, now over'
                     f'<div class="sub">Drainage since about {since:%H:%M}</div>',
            "over": f'Began about <span class="num">{up:%H:%M}</span>, now over'
                    f'<div class="sub">Slope losing heat since about {since:%H:%M}</div>',
            "ending": f'Began about <span class="num">{up:%H:%M}</span>, now ending'
                      f'<div class="sub">Slope heating nearly stopped about {since:%H:%M}</div>',
        }[kind]
    elif up is not None:
        up_html = f'On since about <span class="num">{up:%H:%M}</span>'
        if last_drain is not None:
            up_html += f'<div class="sub">Drainage ended about {last_drain:%H:%M}</div>'
        tl = safely(station_upslope_on, obs, LAUNCH_STATION["Treeline"])
        if tl:
            up_html += f'<div class="sub">First upslope near Treeline about {tl} (Waipoli Rd)</div>'
        elif now.hour < 13:                        # station_upslope_on looks until 13:00
            up_html += '<div class="sub">Not yet near Treeline (Waipoli Rd)</div>'
    elif before_up:
        # Until noon (12-27): it said "No clear upslope today" from 09:00, before
        # December's usual 09:15 start -- on 12-26 for 90 minutes until 10:38.
        up_html = "Not yet" + upslope_expected_sub(now)
    else:
        up_html = "No clear upslope today"

    # line text
    if pos and pos.get("found"):
        line_html = (f"{esc(_cap(line_text(pos)))}"
                     + (f"<div class=\"sub\">Fitted to the station map: flow from the north at {esc(pos['north_of'])}, "
                        f"upslope at {esc(pos['south_of'])} nearest the line</div>" if pos.get("fit") else
                        f"<div class=\"sub\">Traced from the backwind at {esc(pos['south_of'])} "
                        f"up to the north-side flow at {esc(pos['north_of'])}</div>" if pos.get("traced") else
                        f"<div class=\"sub\">Last hour: flow from the north at {esc(pos['north_of'])}, "
                        f"upslope at {esc(pos['south_of'])}</div>"))
        if pos["north_lat"] <= NOT_FLYABLE_LAT:
            line_html += f'<div class="alert">{esc(NOT_FLYABLE)}</div>'
        paia = lad[lad.name == "Paia"]
        if len(paia):
            p = paia.iloc[0]
            line_html += (f"<div class=\"sub\">At the coast: Paia "
                          f"{p.wind_dir:03.0f}° at {p.wind_mph:.0f} mph</div>")
    elif pos:
        line_html = (f"{'No call' if pos.get('no_call') else 'Not found'}"
                     f"<div class=\"sub\">{esc(pos.get('why', ''))}</div>")
    else:
        line_html = "Unavailable"
    if pos and pos.get("silent_note"):
        line_html += (f'<div class="alert">{esc(pos["silent_note"])}: the line is less certain'
                      + (" than usual" if pos.get("found") else "") + "</div>")
    west = safely(west_intrusion, obs) if len(obs) else None
    if west:
        # Only beside a line: under "Not found" it read as if one were shown (Sam, 11-01).
        line_html += (f'<div class="alert">{esc(west)}'
                      + ("; the line may be further south than shown" if pos and pos.get("found") else "")
                      + "</div>")
    # Like the base, the line only means something while the upslope runs:
    # before it the slope stations read the night's drainage, which the ladder
    # took for trades (07:55 on 2026-10-14 put the line "north of Pukalani").
    line_on = up is not None and not (evening and evening[0] in ("over", "drain"))
    # Before the upslope the measured line is shown only when the south side
    # already reads upslope -- at least two rungs south of the line, Kula Ag
    # among them (Sam, 2026-10-17: trades north of Red Hill, faint WSW-WNW
    # south of it). On a drainage morning the slope reads easterly, nothing
    # reads upslope, and the forecast line stays (07:55 on 2026-10-14).
    early_line = False
    if (not line_on and up is None and now.hour >= 6 and pos and pos.get("found")
            and isinstance(lad, pd.DataFrame) and len(lad)):
        south = lad[lad.lat <= pos["south_lat"]]
        ups = south[south.side == "upslope"]
        early_line = len(ups) >= 2 and "Kula Ag" in set(ups.name)
    if early_line:
        line_html = line_html.replace("</div>", " (before the upslope)</div>", 1)
    if not line_on and not early_line:
        pos, west = None, None
        line_html = 'Done for the day<div class="sub">The upslope is over</div>'
        if up is None:
            line_html = 'Not yet<div class="sub">Located once the upslope sets in</div>'
            if fc_today is not None:
                name = fc_today["shear_location"]
                lat = dict(cv.LANDMARKS).get(name) if isinstance(name, str) else None
                where = _cap(line_at(lat)) if lat else "No shear line (no flow from the north side)"
                trades = ("" if pd.isna(fc_today["dir_deg"]) else
                          f"Offshore wind {cv.compass(fc_today['dir_deg'])} ({fc_today['dir_deg']:03.0f}°). ")
                line_html = (f"{esc(where)} (forecast)<div class=\"sub\">{trades}"
                             "Measured once the upslope sets in</div>")
                if lat and lat <= NOT_FLYABLE_LAT:
                    line_html += f'<div class="alert">{esc(NOT_FLYABLE)}</div>'

    # lower-slope wind and gusts
    lw = safely(lower_wind, obs) if len(obs) else None
    if lw:
        wind_html = (f'<span class="num">{lw["avg"]:.0f} mph</span>'
                     + (f', gusts to {lw["gust"]:.0f}' if lw["gust"] is not None else "")
                     + f'<div class="sub">Lower elevations, {lw["n"]} stations, last hour</div>'
                     + ('<div class="alert">Gustier than usual</div>' if lw["gusty"] else ""))
    else:
        wind_html = "Unavailable"

    # thermals text
    thermal_word, day_word = None, None
    rated = therm[therm.index >= 10] if therm is not None else None
    model = cap_model(now)
    # The day's rating (10:00-14:00) is for the day in review; the live row
    # keeps the current call until the upslope ends (Sam: at 16:07 it said
    # "10:00-14:00" beside the newest readings).
    noon_run = safely(midday_run, now.date()) if now.hour >= 15 and len(obs) else None
    if rated is not None and len(rated) and now.hour >= 15:
        # Against the run current at midday, not the newest (see midday_run).
        noon = safely(thermal_today, obs, now, noon_run) if noon_run else None
        rated = noon[noon.index >= 10] if noon is not None else rated.iloc[0:0]
        mid = rated[(rated.index >= 10) & (rated.index <= 14)]
        day_word = strength_word(th.describe(mid.ti_c.mean())) if len(mid) else None
        day_sun = safely(window_sun, now)
        if day_sun is not None and day_sun < 0.40:      # broad overcast all day
            day_word = "Flat"
    if rated is not None and len(rated):
        hour = int(rated.index[-1])
        thermal_word = strength_word(rated.iloc[-1]["verdict"])
        newest = None
        tn = safely(thermal_now, obs, cap)
        if tn is not None:
            thermal_word, newest = strength_word(tn[0]["verdict"]), tn[1]
        # Flat only when NO part of the Kula side is in sun: under broken cloud,
        # differential heating still makes thermals where the sun hits (Sam).
        shaded = side_best is not None and not in_shadow and side_best < 0.55
        if shaded:
            thermal_word = "Flat"
        thermal_word = settle("thermal", thermal_word, now)
        therm_html = ((f"Seem <strong>{thermal_word.lower()}</strong> as of {newest:%H:%M}" if newest is not None
                       else f"Seem <strong>{thermal_word.lower()}</strong> at {hour:02d}:00")
                      + f"<div class=\"sub\">Kula Ag's last hour of air through the {model} sounding (thermal.py)"
                      + (f"; no sun anywhere on the Kula side (best {pct(side_best)})" if shaded else "")
                      + "</div>")
    if thermal_word:
        pass
    elif now.hour < 10:
        word = strength_word(fc_today["thermal"]) if fc_today is not None else "--"
        therm_html = (f"Probably <strong>{word.lower()}</strong> (forecast)<div class=\"sub\">thermal.py on the forecast "
                      "air; measured rating just after 10:00</div>"
                      if word in ("Flat", "Light", "Moderate", "Strong") else
                      "Not yet<div class=\"sub\">First rating just after 10:00, for 09:00–10:00</div>")
    else:
        therm_html = "Unavailable<div class=\"sub\">Kula Ag's readings did not come through this update</div>"

    fc_sun = fc_today["sun"] if fc_today is not None else None
    sun_html = ((f'<span class="num">{pct(fc_sun)}</span> of clear sky forecast, 10:00–14:00 (GFS)'
                 f"<div class=\"sub\">Measured from about {first_at}; Kula is in "
                 f"Haleakala's shadow until about {sun_on}</div>")
                if in_shadow and fc_sun is not None and not pd.isna(fc_sun) else
                f"Not yet<div class=\"sub\">Kula is in Haleakala's shadow until about {sun_on}; "
                f"first reading about {first_at}</div>" if in_shadow else
                f'<span class="num">{pct(side_sun)}</span> of clear sky, lower Kula slope'
                f'<div class="sub">Last hour, as of {sun_hour + timedelta(hours=1):%H:%M}; average of '
                + ", ".join(f"{n} {pct(v)}" for n, v in low_sun)
                + ("; Pulehu left out, in trade air" if pulehu_out else "")
                + '</div>'
                if side_sun is not None else
                f'<span class="num">{pct(ka_sun)}</span> of clear sky at Kula Ag'
                f'<div class="sub">Last hour, as of {sun_hour + timedelta(hours=1):%H:%M}</div>'
                if ka_sun is not None else "Unavailable")

    today_chip = rating_chip(thermal_word or (strength_word(fc_today["thermal"])
                                              if fc_today is not None and now.hour < 10 else None))
    said = safely(summary, obs, ladder, up, thermal_word, pos, west, now,
                  None if now.hour < first_hr + 1 else safely(sun_trend, now), evening,
                  cu_clear) if len(obs) else None
    # Mornings: the forecast, first clouds and low cloud are in their own
    # rows; the paragraph keeps only the deck aloft and wet ground, which
    # no row shows (Sam, 2026-11-01).
    if WET_CAUSE and now.hour < 12 and not (mc and mc.get("dewy")) and PHASE.get("phase") != 2:
        said = f"The ground is still wet from {WET_CAUSE}." + (f" {said}" if said else "")
    if deck:
        said = f'{deck["text"]} ({deck["why"]}).' + (f" {said}" if said else "")
    night = safely(overnight_line, now) if up is None or now.hour < 12 else None
    if night:
        said = night + (f" {said}" if said else "")
    summary_html = f'<p class="summary">{esc(said)}</p>' if said else ""
    # The pattern vocabulary (patterns.py): situations the page recognises,
    # each shown with its ID so it can be found, changed or dropped there.
    ka = obs[obs.station_id == "001HI"].sort_values("observed") if len(obs) else obs
    recent = ka[ka.observed >= ka.observed.max() - pd.Timedelta("30min")] if len(ka) else ka
    ctx = {"now": now, "up": up, "morning": mc, "base": base["mid"] if base else None,
           "ka_td_trend": float(recent.dew_f.iloc[-1] - recent.dew_f.iloc[0]) if len(recent) >= 2 else None,
           "ka_sun": ka_sun, "inv": next((i for i in inv_today if i), None),
           "upslope_typical": UPSLOPE_TYPICAL[now.month], "wet_cause": WET_CAUSE}
    _core_now = _core(obs) if len(obs) else obs
    _end = obs.observed.max() if len(obs) else None
    ctx["base_hist"] = ([v for v in (_derived_at(_core_now, _end - pd.Timedelta(minutes=m)) for m in (0, 15, 30, 45))
                         if v is not None] if _end is not None else [])
    _sun = {n: min(v, 1.0) for n, e, v in ladder if v is not None}
    _low = [_sun[n] for n in ("Kula Ag", "Keokea") if n in _sun]
    _high = [_sun[n] for n in ("Kula 1", "Kamehamenui 1", "Park HQ") if n in _sun]
    ctx["low_sun"] = sum(_low) / len(_low) if _low else None
    ctx["high_sun"] = max(_high) if _high else None
    ctx["p4_since"] = _patterns_today(f"{now:%Y-%m-%d}").get("P4c")
    ctx["rh_5_7k"] = ((safely(airmass_noon, cap, now.date()) or {}).get("rh_5_7k")
                      if cap and 11 <= now.hour < 13 else None)
    ctx["sky"] = safely(sky_now, now) if up is not None else None
    ctx["spill"] = safely(summit_spill, now, obs) if len(obs) else None
    fired = (safely(patterns.watch, ctx) or []) if not day_over else []
    safely(log_patterns, now, fired)
    if fired:
        summary_html += ('<div class="watch"><div class="kind">What to watch</div><ul>'
                         + "".join(f'<li>{esc(t)} <span class="pid">{pid} · {esc(n)}</span></li>'
                                   for pid, n, t in fired) + "</ul></div>")
    # The day so far against the morning's forecast (Sam): the review's chart,
    # drawn live from the upslope to the newest reading.
    if up is not None and len(obs) and not day_over:
        # The sounding forecast's own values, all day (Sam, 10-31: a projection
        # from the latest call "defeats the purpose" -- it cannot be judged).
        safely(save_sounding_base, now)
        live = safely(base_chart, obs, now, up, None, "livechart", "Cloudbase so far", False, None, True)
        if live and live[1]:
            summary_html += live[0]

    safely(write_station_map, obs, lad if isinstance(lad, pd.DataFrame) else pd.DataFrame(), now, pos, west,
           {n: v for n, _, v in ladder})
    safely(write_details, now, obs)
    safely(write_camera_hours, now)
    if 6 <= now.hour < 19:
        safely(log_dropouts, now)
    badge_html = safely(data_badge) or ""
    safely(log_trace, now, pos)

    entries = safely(log_line, now, pos) or []
    safely(log_cameras, now)
    safely(log_kekoa_light, now)
    safely(log_puun_frames, now, obs)
    if TRI_ON and 7 <= now.hour < 18:
        safely(log_triangulation, now)
    safely(log_soil, now)
    if len(obs):
        safely(log_north_push, obs, now)
    safely(log_valley, now)
    safely(log_forecast_latest, now)
    safely(review_summary, now)
    review, today_kind, today_title = None, f"Measured today · {now:%H:%M} HST", "Today"
    if day_over:
        review = safely(day_review, obs, now, up, evening, rnet, day_word, model,
                        fc_today, fc_pair, entries, next((i for i in inv_today if i), None))
        if review:
            safely(REVIEW_FILE.write_text, json.dumps(review), "utf-8")
            end_t = upslope_end(rnet, evening) if up is not None else None
            safely(write_scorecard, obs, now, up, end_t, day_word, entries)
            safely(log_thermal_sources, obs, now, noon_run)
            safely(log_thermal_energy, obs, now, noon_run, day_word)
    elif before_up and now.hour < 6:            # live from 06:00 (Sam)
        try:
            saved = json.loads(REVIEW_FILE.read_text(encoding="utf-8"))
            if saved.get("date") == f"{now.date() - timedelta(days=1):%Y-%m-%d}":
                review = saved
        except Exception:
            pass
    if review:
        rd = datetime.strptime(review["date"], "%Y-%m-%d").date()
        today_kind = "The day in review"
        today_title = f"{'Today' if rd == now.date() else 'Yesterday'} · {rd:%a %d %b}"
        today_chip = rating_chip(review["word"])
        badge_html = ""                                   # the wrap-up lists the day's gaps
        summary_html =f'<p class="summary">{esc(review["summary"])}</p>' + review.get("chart", "")
        therm_html, line_html = review["therm"], review["line"]
        up_html, wind_html = review["up"], review["wind"]
        base_label, base_html, ceil_html = "Cloudbase", review.get("base", ""), ""
        sun_html = None                                   # in the history

    # tomorrow + outlook
    if before_up:
        safely(save_morning_forecast, now)
    if 5 <= now.hour < 16:
        safely(save_sounding_base, now)
    # The next flying day: today until its upslope begins, then tomorrow.
    tom = now.date() + timedelta(days=0 if before_up else 1)
    t_html = "<p>Forecast unavailable.</p>"
    rows_html = ""
    tom_chip = ""
    if week is not None and tom in week.index:
        r = week.loc[tom]
        inv_t = next((i for i in (inv_tom if tom > now.date() else inv_today) if i), None)
        line_t = r["shear_location"]
        line_t = ("No shear line (no flow from the north side)" if line_t is None or pd.isna(line_t) else
                  _cap(line_at(dict(cv.LANDMARKS)[line_t])) if line_t in dict(cv.LANDMARKS)
                  else f"Near {line_t}")
        line_alert = (f'<div class="alert">{esc(NOT_FLYABLE)}</div>'
                      if dict(cv.LANDMARKS).get(r["shear_location"], 99) <= NOT_FLYABLE_LAT else "")
        wind_t = "--" if pd.isna(r["dir_deg"]) else f"{cv.compass(r['dir_deg'])} ({r['dir_deg']:03.0f}°)"
        tom_chip = rating_chip(strength_word(r["thermal"]))
        prev = tom - timedelta(days=1)
        said_t = safely(forecast_summary, r, hours.get(tom), hours.get(prev), inv_t,
                        "today" if prev == now.date() else "yesterday")
        # The summit-cloud push-over alert (P1) is retired (Sam, 12-12: "ditch the
        # summit-cloud alert"): 9 alerts 10-18..12-12, cloud came over on none,
        # no intrusion came without one. summit_push() and log_alert() are kept
        # in the file, uncalled.
        push_html = ""
        # The hourly forecast chart is gone (Sam, 2026-10-17): over 32 days its
        # afternoon shape was right less often than "always flat", and its
        # level lost to the season average. The base is a category instead.
        fc_hours = safely(forecast_base_hours, tom) or {}
        lvl = safely(today_level, now) if tom > now.date() else None
        cb_head, cb_sub = (safely(settled_call, tom, cap, fc_hours, lvl, True)
                           or (f"{am_pm(hours.get(tom))} ft", ""))
        cat_head = cb_head
        morning = tom == now.date()
        blend_in = (tom, safely(airmass_noon, cap, tom) if cap else None,
                    safely(yesterday_level, now) if morning else lvl, morning,
                    safely(kula_ag_dew6, now) if morning else None)
        blend = plain = safely(base_blend, *blend_in)
        jump = safely(piiholo_jump, now) if morning else None
        if plain and jump is not None:
            blend = safely(base_blend, *blend_in, jump) or plain
        # The number is the headline (Sam, 10-23: "The verbal calls are not what
        # I want. I want the number."); the rule, when one fires, becomes the
        # chance of a low or high day under it. The category is still settled
        # and logged for the week table and the scorecard.
        # The blend leads again (Sam, 12-21: "switch to the blend"): over the
        # three-day call's 31 days it missed the midday base by 417 ft against
        # 497, and over 1,053 history days (each year held out) 428 against 509,
        # ahead in all three years -- the three-day call lags when the base
        # turns. The three-day call stands in when the blend can't be made (no
        # model run, or before 11:00 for tomorrow) and is logged (ft_three).
        three = safely(three_day_level, tom)
        but, rh_jump = safely(synoptic_but, tom) or (None, None)
        call_ft = blend[0] if blend else three
        if morning and call_ft:
            safely(log_call_ft, tom, "ft_am", call_ft)
            safely(log_call_ft, tom, "but_am", but)
            safely(log_call_ft, tom, "ft_am_blend", plain[0] if plain else None)   # before the Piiholo rule
            safely(log_call_ft, tom, "pi_jump", jump)
            safely(log_call_ft, tom, "ft_am_three", three)
        if call_ft:
            lo_m, hi_m = MONTH_BASE_RANGE[tom.month]
            cb_sub = CALL_CHANCE.get(CALL_RULE.get(f"{tom}")) or f"Normal for {tom:%B} is {lo_m:,}–{hi_m:,} ft."
            if CALL_RULE.get(f"{tom}") == "B4" and (tom - now.date()).days > 1:
                cb_sub = cb_sub.replace("About 45%", "About 40%")
            cb_sub = (blend_text(tom.month, morning, plain[0] - blend[0]) if blend else three_day_text(three)) + " " + cb_sub
            cb_head = f"About {call_ft:,.0f} ft"
        # No summary paragraph (Sam, 2026-10-17: "the whole summary paragraph
        # is unnecessary"): the rows below say it. said_t is still worked out
        # but not shown.
        mf = safely(maui_front, now)
        fo = safely(front_outlook, week, now, mf) or ""
        # Tomorrow only: this morning's sits in the Today panel's Upslope row.
        tl = safely(treeline_upslope_usual, tom) if tom > now.date() else None
        tl_row = (f'<dt>First upslope</dt><dd>About <span class="num">{_hm(tl[0])}</span> near Treeline'
                  f'<div class="sub">The middle of the last {tl[3]} days at Waipoli Rd '
                  f'({_hm(tl[1])}–{_hm(tl[2])})</div></dd>\n        ' if tl else "")
        t_html = push_html + (f'<p class="summary"><strong>Outlook.</strong> {esc(fo)}</p>' if fo else "") + f"""<dl>
        <dt><a href="details.html#t-thermal">Thermals</a></dt><dd>Probably {esc(strength_word(r['thermal']).lower())}<div class="sub">thermal.py on the forecast air ({esc(air_note())}); within one category of the measured rating on every test day</div></dd>
        <dt><a href="details.html#t-thermal">Cloudbase</a></dt><dd>{esc(cb_head)}<div class="sub">{esc(cb_sub)}</div>{safely(recent_variance_html, tom) or ""}</dd>
        <dt>Sun</dt><dd><span class="num">{pct(r['sun'])}</span> of clear sky, 10:00–14:00 (GFS)<div class="sub">The model can't see the slope's own cumulus: when it says 90% or more, Kula has measured about 80%. Good flying days measure about 80%, overcast about 50%, socked in 20%.</div></dd>
        {tl_row}<dt>Shear line</dt><dd>{esc(line_t)}<div class="sub">Offshore wind {esc(wind_t)}</div>{line_alert}</dd>
      </dl>
      <div class="sub">Forecast as of {fc_made.astimezone(HST):%H:%M} HST</div>{rules_line()}{safely(accuracy_line, now) or ""}{FORECAST_CAVEAT}"""
        if tom > now.date():
            safely(log_call, tom, ("Low" if cat_head.startswith("Probably a low") else
                                   "May be high" if cat_head.startswith("May be a high") else
                                   "Leaning high" if cat_head == "Leaning high" else "Normal"),
                   strength_word(r["thermal"]), now, call_ft,
                   {"but": but, "rh_jump": rh_jump, "ft_blend": blend[0] if blend else None,
                    "ft_three": three, "three_day": bool(three and not blend)})
            safely(log_fuzzy_inputs, now, tom, cap, blend[0] if blend else None)
        for day, w in week.iterrows():
            if day < tom:
                continue
            lt = w["shear_location"]
            lt = "--" if lt is None or pd.isna(lt) else esc(line_short(lt))
            # The base as the same category as the Forecast panel (Sam,
            # 2026-10-17: "categorize The Week"). Beyond the model run's reach
            # there is no air aloft to check, so it can only say Normal.
            cat = safely(settled_call, day, cap, safely(forecast_base_hours, day) or {},
                         safely(today_level, now) if day == now.date() + timedelta(days=1) else None,
                         True)
            # "Normal" again (Sam, 2026-10-18), after a day of "--"; "--" only
            # when there is no call at all.
            cat = ("Low" if cat and cat[0].startswith("Probably a low") else
                   "May be high" if cat and cat[0].startswith("May be a high") else
                   "Leaning high" if cat and cat[0] == "Leaning high" else
                   "Normal" if cat else "--")
            # The front in the week too (Sam, 11-24): its day's base is Low
            # (past fronts ~850 ft under the usual), and both days are marked.
            fday = mf[0] if mf else None
            tag = ""
            if fday and day == fday:
                cat, tag = "Low", " · front"
            elif fday and day == fday + timedelta(days=1):
                tag = " · after front"
            rows_html += (f"<tr><td>{day:%a %d}{tag}</td><td class=\"n\">{pct(w['sun'])}</td>"
                          f"<td>{cat}</td>"
                          f"<td>{esc(strength_word(w['thermal']))}</td><td>{lt}</td></tr>")

    ladder_html = ""
    for name, elev, share in ladder:
        w = 0 if share is None else max(0, min(1, share)) * 100
        cls = "shaded" if share is not None and share < 0.55 else ""
        # Clear-sky is computed for Kula Ag's height; higher stations exceed 100%.
        shown = None if share is None else min(share, 1.0)
        ladder_html += (f'<div class="row"><span>{esc(name)}</span><span class="elev">{elev:,}</span>'
                        f'<div class="bar {cls}"><span style="width:{w:.0f}%"></span></div>'
                        f'<span class="pct">{"in shadow" if name in SHADOWED else pct(shown)}</span></div>')
    if base and ladder:
        b = round(base["mid"], -2)
        rows = ladder_html.split('<div class="row">')
        out, placed = "", False
        for chunk in rows[1:]:
            elev = int(chunk.split('class="elev">')[1].split("<")[0].replace(",", ""))
            if not placed and elev < b:
                out += (f'<div class="base"><span class="lbl">Cloudbase now</span>'
                        f'<span class="elev">{ft(b)}</span><div class="line"></div><span></span></div>')
                placed = True
            out += '<div class="row">' + chunk
        ladder_html = out

    # NWS watches, warnings and advisories for Kula Ag's area (Sam, 10-27: "build alerts").
    import nwsalerts
    nws_html = safely(nwsalerts.line_html, cv.KULA_AG_LAT, cv.KULA_AG_LON) or ""
    icons = safely(nwsalerts.day_icons, "kula") or {}         # every day
    nws_html += nwsalerts.today_html(icons.get(now.date())) if today_kind.startswith("Measured") else ""
    # The week's icons in a column of their own at the right, the row's height
    # (Sam, 10-27: "too small ... Move them to the right side and fit height").
    rows_html = re.sub(r"<tr><td>(\w{3} (\d{2}))</td>(.*?)</tr>",
                       lambda m: f"<tr><td>{m.group(1)}</td>{m.group(3)}<td class=\"wx\">"
                                 + next((nwsalerts.icon_html(g, 40) for d, g in icons.items()
                                         if d.day == int(m.group(2))), "") + "</td></tr>", rows_html)
    v = dict(
        updated=f"{now:%a %d %b %Y · %H:%M} HST", today_kind=today_kind, today_title=today_title,
        built=f"{now:%Y-%m-%dT%H:%M}",
        cover=(safely(home_camera_url, 931, HOME_CAMERA) if HOME_CAMERA else None) or "",
        today_chip=today_chip, data_badge=nws_html + badge_html, summary=summary_html, base_label=base_label,
        therm=therm_html, base=base_html, up=up_html, line=line_html,
        base_row=(f'<dt><a href="details.html#t-thermal">{base_label}</a></dt><dd>{base_html}</dd>' if base_html else ""),
        sun_row=(f'<dt><a href="details.html#t-ladder">Sun</a></dt><dd>{sun_html}</dd>' if sun_html is not None else ""),
        wind=wind_html,
        ceil_row=(f'<dt><a href="details.html#t-thermal">Ceiling</a></dt><dd>{ceil_html}</dd>' if ceil_html else ""),
        tom_title=f"{'Tomorrow' if tom > now.date() else 'Today'} · {tom:%a %d %b}", tom_chip=tom_chip + nwsalerts.icon_html(icons.get(tom)), tomorrow=t_html,
        rows=rows_html, ladder=ladder_html or (f"<p>Night. First reading tomorrow about {first_at}.</p>"
                                               if night else
                                               f"<p>Not yet: the slope is in Haleakala's shadow until "
                                               f"about {sun_on}. First reading about {first_at}.</p>"
                                               if in_shadow else "<p>Unavailable.</p>"),
        ladder_hour=(f"as of {sun_hour + timedelta(hours=1):%H:%M}"
                     if sun_hour and not in_shadow and not night else "not yet"),
        # From 15:00 the sun is 40 deg up in the WSW and its path crosses a
        # 4,500 ft base 0.4 mi or more downslope -- usually the deck's edge.
        ladder_note=(" Late in the day the sun is low in the west, so a station under the deck "
                     "can read full sun coming in under the deck's edge."
                     if sun_hour and sun_hour.hour >= 15 else ""),
        webcam=WEBCAM,
        diag=("; ".join(PROBLEMS) or "none").replace("--", "-").replace(">", ")"))
    DETAILS_PARTS.update(v)
    safely(write_summary, v, now)
    return PAGE.substitute(**v)


# The site's card for the Hawaiʻi Free Flight home page (Sam, 2026-10-25,
# option 1: a home page at aukaka-9898.github.io, one card per site). Each
# site writes docs/summary.json; the home page reads it from the same origin.
# The card's camera frame is the one direction Sam picks (HOME_CAMERA, an FAA
# camera id; None = no picture). The FAA image's own address, not a copy: a
# copy committed every build put ~3 MB a day into the repo's history (Sam,
# 2026-11-07: "do 1"). FAA keeps ~5 hours of frames, so overnight the cover and
# the card can go blank until the morning build; the cover hides itself then.
SUMMARY_FILE = HERE / "docs" / "summary.json"
HOME_CAMERA = 13417          # Kekoa South (Sam, 2026-10-25)


def write_summary(v: dict, now: datetime) -> None:
    import re
    summ = re.search(r'<p class="summary">(.*?)</p>', v.get("summary", ""), re.S)
    chip_m = re.search(r'class="chip (\w+)">([^<]*)<', v.get("today_chip", ""))
    camera = v.get("cover") or None
    out = {"site": "Kula", "title": "Kula Today", "page": "kula-today/", "built": v.get("built"),
           "updated": v.get("updated"), "kind": v.get("today_kind"), "heading": v.get("today_title"),
           "chip": None if not chip_m else {"class": chip_m.group(1), "word": chip_m.group(2)},
           "summary": re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", summ.group(1)))).strip() if summ else "",
           "limited": bool(v.get("data_badge")), "camera": camera,
           "alerts": list(sys.modules["nwsalerts"].LAST_TEXTS) if "nwsalerts" in sys.modules else []}
    SUMMARY_FILE.write_text(json.dumps(out), encoding="utf-8")


def home_camera_url(site: int, camera: int) -> str | None:
    """The newest frame's address on the FAA image server."""
    j = requests.get(KEKOA_URL, params={"siteId": site}, timeout=30,
                     headers={"Referer": f"https://weathercams.faa.gov/cameras/state/HI/cameraSite/{site}/summary"}).json()
    cam = next(c for c in j["payload"]["site"]["cameras"] if c["cameraId"] == camera)
    return max(cam["currentImages"], key=lambda x: x["imageDatetime"])["imageUri"]


PAGE = Template((HERE / "template.html").read_text(encoding="utf-8"))
# The Details page shares the main page's look: its <style> blocks are lifted
# from template.html rather than copied, so the two cannot drift.
DETAILS_PAGE = Template((HERE / "details_template.html").read_text(encoding="utf-8"))
DETAILS_PARTS: dict = {}


def details_page() -> str:
    raw = (HERE / "template.html").read_text(encoding="utf-8")
    style = "".join("<style>" + part.split("</style>")[0] + "</style>" for part in raw.split("<style>")[1:])
    v = DETAILS_PARTS
    return DETAILS_PAGE.substitute(style=style, updated=v.get("updated", ""), built=v.get("built", ""),
                                   ladder=v.get("ladder", "<p>Unavailable.</p>"),
                                   ladder_hour=v.get("ladder_hour", "not yet"), ladder_note=v.get("ladder_note", ""))

if __name__ == "__main__":
    out = HERE / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print("wrote", out)
    (HERE / "docs" / "details.html").write_text(details_page(), encoding="utf-8")
    # The second site, its own module (Sam, 2026-10-25); a failure there must
    # never cost Kula its page.
    try:
        import makapuu
        makapuu.write(datetime.now(HST))
    except Exception as e:
        print("makapuu:", type(e).__name__, e)
