"""Makapuʻu Today: the second site page (Sam, 2026-10-25: "start building
Makapu'u"). Written by the Kula build each run into docs/makapuu/, but its own
module: nothing here touches Kula's logic, and the shared parts get pulled out
once a third site shows what is really shared (multi-site plan).

Makapuʻu is a ridge site with thermal elements; flyability is the wind on the
ridge -- direction, speed and gusts against Weather Guesser's table -- and the
cloudbase only matters downrange along the Koʻolau ("base does not define
flyability, just downrange potential", Sam 10-21).

Wind now: Bellows (BELH1). While the NWS mesonet feed is frozen (since
2026-10-22) the NWS forecast grid's current hour stands in, labelled as such
(Sam, 10-25: "Forecast grid, labelled"). The crest base comes from Kaneohe's
METAR air (PHNG, open windward coast: the inflow, not the dead air at the foot
of the pali -- Sam 10-21), with its ceilometer as the upwind reference.
"""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "docs" / "makapuu"
HST = ZoneInfo("Pacific/Honolulu")
HEAD = {"User-Agent": "KulaToday (Makapuu page)", "Accept": "application/geo+json"}

LAUNCH_FT = 1200
BELLOWS = "BELH1"                    # Bellows AFS (HADS), 4.9 mi NW: "pretty good" for surface wind (Sam)
GRID = "https://api.weather.gov/gridpoints/HFO/162,145"
METAR = "https://aviationweather.gov/api/data/metar?ids=PHNG&format=json&hours=3"
OBS_MAX_AGE = timedelta(minutes=90)
# Waimanalo (NW), the card's view (Sam). The /map/... address opened on North.
# Main picture: the Kāneʻohe Bay SE camera, sharp and wide over the range
# toward Makapuʻu; the Makapuʻu NW camera (closer, but its lens needs
# cleaning) is linked under it (Sam, 10-25: option 2).
WEBCAM = "https://weathercams.faa.gov/cameras/state/HI/cameraSite/760/details/camera/12783/full"
CAMERA = (760, 12783)
WEBCAM_LAUNCH = "https://weathercams.faa.gov/cameras/state/HI/cameraSite/588/details/camera/12153/full"

# Weather Guesser's Sites.xml for Makapu'u, mph, wind FROM: (from, to, safe
# max, caution max). 66-70 is caution only. 71 and round: not flyable --
# turbulence off Rabbit Island reaches launch (Sam, 10-12).
SECTORS = ((0, 19, 15, 17), (20, 60, 16, 20), (61, 65, 12, 15), (66, 70, None, 10))
GUST_FACTOR_MAX = 10                 # gust - speed over 10 mph is not green (Sam, 10-29; WG averaging kept)
LIGHT_MPH = 10                       # Sam: "Put it at 10. On that ridge even that provides some lift"
BALANCE_DIR = 50                     # Sam 10-21: "sort of ideal. but there are those who will say different";
                                     # 10-31: never call it "ideal" on the page
DAY_HOURS = range(8, 19)
# The Koʻolau crest downrange behind Waimānalo and on to Kāneʻohe (550 m grid
# and 10 m checks, 10-12): 2,100-2,800 ft, ~1,200-1,500 at the Makapuʻu end.
CREST_LOW_FT, CREST_HIGH_FT = 2100, 2800

RATING_CLASS = {"Flyable": "good", "Caution": "fair", "Light": "fair", "Not flyable": "warn"}


def compass(d: float) -> str:
    pts = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
    return pts[int((d % 360) / 22.5 + 0.5) % 16]


def rate(dir_deg, mph, gust=None) -> tuple[str, str]:
    """(word, why) by WG's WindCellColor, plus Sam's light-wind rule."""
    if mph is None:
        return "Unknown", "no wind reading"
    avg = (mph + gust) / 2 if gust is not None else mph
    factor = (gust - mph) if gust is not None else 0
    if dir_deg is None:                                  # variable: WG matches any row
        row = SECTORS[0]
    else:
        d = round(dir_deg) % 360
        row = next((r for r in SECTORS if r[0] <= d <= r[1]), None)
        if row is None:
            if 71 <= d <= 180:
                return "Not flyable", f"from {d:03d}°: east of 070°, turbulence off Rabbit Island reaches launch"
            return "Not flyable", f"from {d:03d}°: not onto the ridge (0–70°)"
    if mph < LIGHT_MPH:
        return "Light", "under 10 mph: run-off launch only, not recommended"
    _, _, safe, caution = row
    if safe is not None and avg <= safe and factor <= GUST_FACTOR_MAX:
        return "Flyable", ""
    if avg <= caution:
        why = (f"gusts {factor:.0f} mph over the wind speed" if safe is not None and avg <= safe else
               "this direction is caution only" if safe is None else
               f"wind and gusts average {avg:.0f} mph, over the {safe} mph safe limit for this direction")
        return "Caution", why
    return "Not flyable", f"wind and gusts average {avg:.0f} mph, over the {caution} mph limit for this direction"


def return_note(dir_deg) -> str:
    if dir_deg is None:
        return ""
    d = dir_deg % 360
    if d > 180:
        return ""
    if abs(d - BALANCE_DIR) <= 10:
        return "Near 050°: a fair balance between going downrange and getting back."
    if d < BALANCE_DIR:
        return "North of 050°: easier to get back from downrange, the primary LZ less favourable."
    return "East of 050°: easier going downrange, harder getting back."


# Northerly days (Sam, 10-26): the Waimānalo Bowl -- Ironwoods to Puʻu o Kona --
# faces ~340-020 deg, so a northerly hits it square: "a bunch of small bowls
# which provide blasts of ridge lift", getting back is easy, the LZ may not be.
BOWL_DIRS = (0, 30)


def bowl_note(dir_deg, word: str) -> str:
    if dir_deg is None or word not in ("Flyable", "Caution"):
        return ""
    return ("Northerly: good day for the Waimānalo Bowl. Beach landing may be required."
            if BOWL_DIRS[0] <= dir_deg % 360 <= BOWL_DIRS[1] else "")


def _intervals(series: dict, conv) -> dict:
    """NWS grid values ('2026-10-25T10:00:00+00:00/PT2H') to {HST hour: value}."""
    out = {}
    for v in series.get("values", []):
        start, dur = v["validTime"].split("/")
        t = datetime.fromisoformat(start).astimezone(HST)
        hours = int(re.search(r"(\d+)H", dur).group(1)) if "H" in dur else 0
        hours += 24 * int(re.search(r"(\d+)D", dur).group(1)) if "D" in dur else 0
        for k in range(max(hours, 1)):
            out[(t + timedelta(hours=k)).replace(minute=0, second=0, microsecond=0)] = \
                None if v["value"] is None else conv(v["value"])
    return out


def grid_hours(url: str = None) -> dict:
    p = requests.get(url or GRID, headers=HEAD, timeout=60).json()["properties"]
    kmh = lambda v: v * 0.621371
    d, s, g, sky = (_intervals(p["windDirection"], float), _intervals(p["windSpeed"], kmh),
                    _intervals(p["windGust"], kmh), _intervals(p["skyCover"], float))
    out = {t: {"dir": d.get(t), "mph": s.get(t), "gust": g.get(t), "sky": sky.get(t)} for t in sorted(s)}
    # A hole in the NWS grid comes through as direction 0 and speed 0 (12-14
    # 00-06Z: 0 deg / 0 km/h / gust 7 between 30 and 39 km/h ENE) and read as
    # a calm northerly, "Light: run-off launch only" (Sam, 12-12: "makapuu
    # forecast for tomorrow seems very odd"). Exactly 0 deg and 0 mph is taken
    # as missing; those hours show "-" and the day is rated without them.
    for t, w in out.items():
        if w["dir"] == 0 and w["mph"] == 0:
            out[t] = {"dir": None, "mph": None, "gust": None, "sky": w["sky"]}
    return out


# Bellows also reaches NOAA's HADS (its GOES relay) directly, and HADS kept
# it when the NWS API froze (Sam noticed Weather Guesser still reading it,
# 2026-10-25). SHEF codes, English units, UTC: US wind mph, UD direction
# degrees, UP peak wind mph, TA air F. No dew point. Posts in GOES batches,
# so the newest value can be most of an hour old.
HADS_BELLOWS = ("https://hads.ncep.noaa.gov/nexhads2/servlet/DecodedData"
                "?sinceday=1&hsa=nil&state=nil&nesdis_ids=B14036D2&of=1")   # 1: since 00Z yesterday, the whole HST day


def bellows_hads() -> dict | None:
    vals: dict = {}
    # HADS sometimes answers GitHub with an empty page (12:22 10-25): three tries.
    for attempt in range(3):
        r = requests.get(HADS_BELLOWS, timeout=40, headers={"User-Agent": "KulaToday (Makapuu page)"})
        if r.ok and BELLOWS in r.text:
            break
        import time
        time.sleep(5 * (attempt + 1))
    else:
        raise ValueError(f"HADS answered without Bellows: {r.text[:80]!r}")
    for line in r.text.splitlines():
        f = line.split("|")
        if len(f) > 4 and f[1] == BELLOWS and f[2] in ("US", "UD", "UP", "TA"):
            try:
                t = datetime.strptime(f[3], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(HST)
                vals.setdefault(t, {})[f[2]] = float(f[4])
            except ValueError:
                continue
    BELLOWS_DAY.clear()
    BELLOWS_DAY.update(vals)                     # the wrap-up's day of wind, without a second fetch
    full = [t for t, v in vals.items() if "US" in v]
    if not full:
        return None
    t = max(full)
    v = vals[t]
    return {"dir": v.get("UD"), "mph": v["US"], "gust": v.get("UP"), "temp_f": v.get("TA"), "at": t}


BELLOWS_PROBLEMS: list = []
BELLOWS_LAST = OUT / "bellows_last.json"
BELLOWS_DAY: dict = {}                     # {time: {SHEF code: value}}, the last HADS fetch


def bellows_now(now: datetime):
    """(reading, time of the newest one): NWS API first, then HADS."""
    t = None
    try:
        r = requests.get(f"https://api.weather.gov/stations/{BELLOWS}/observations/latest", headers=HEAD, timeout=30)
        p = r.json()["properties"]
        t = datetime.fromisoformat(p["timestamp"]).astimezone(HST)
        if now - t <= OBS_MAX_AGE and p["windSpeed"]["value"] is not None:
            mph = p["windSpeed"]["value"] * 0.621371
            gust = None if p["windGust"]["value"] is None else p["windGust"]["value"] * 0.621371
            return {"dir": p["windDirection"]["value"], "mph": mph, "gust": gust, "at": t, "via": "NWS"}, t
    except Exception:
        pass
    h = None
    try:
        h = bellows_hads()
        if h:
            BELLOWS_LAST.write_text(json.dumps({**h, "at": h["at"].isoformat()}), encoding="utf-8")
    except Exception as e:
        BELLOWS_PROBLEMS.append(f"HADS Bellows: {type(e).__name__}: {e}")
        try:                                             # the last good HADS reading
            c = json.loads(BELLOWS_LAST.read_text(encoding="utf-8"))
            h = {**c, "at": datetime.fromisoformat(c["at"])}
        except Exception:
            pass
    if h and now - h["at"] <= OBS_MAX_AGE:
        return {**h, "via": "HADS"}, h["at"]
    return None, max(x for x in (t, h["at"] if h else None) if x) if (t or h) else None


def kaneohe() -> dict | None:
    rows = requests.get(METAR, timeout=30).json()
    if not rows:
        return None
    m = max(rows, key=lambda r: r["obsTime"])
    return {"t_c": m.get("temp"), "td_c": m.get("dewp"), "clouds": m.get("clouds") or [], "cover": m.get("cover"),
            "at": datetime.fromtimestamp(m["obsTime"], timezone.utc).astimezone(HST)}


# One more HADS station for the air (Sam, 2026-10-25): Heʻeia NERR on the
# shore of Kāneʻohe Bay -- "useful for dewpoint and temp. useless for wind",
# so its wind is neither used nor shown. The Oʻahu Forest NWR RAWS (OFRH1,
# ~1,550 ft above Kahaluʻu) was tried and dropped the same day: "behind the
# ridge. Not usable" (it read the base 3,500 ft). (nesdis, name, elevation ft)
HADS_AIR = {"HRRH1": ("3B052656", "Heʻeia (Kāneʻohe Bay shore)", 0)}


def hads_air(nwsli: str) -> list:
    """[(time HST, T F, RH %)] for the last day, oldest first."""
    nesdis = HADS_AIR[nwsli][0]
    vals: dict = {}
    for line in requests.get(HADS_BELLOWS.replace("B14036D2", nesdis), timeout=40).text.splitlines():
        f = line.split("|")
        if len(f) > 4 and f[1] == nwsli and f[2] in ("TA", "XR"):
            try:
                t = datetime.strptime(f[3], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(HST)
                vals.setdefault(t, {})[f[2]] = float(f[4])
            except ValueError:
                continue
    return [(t, v["TA"], v["XR"]) for t, v in sorted(vals.items()) if "TA" in v and 0 < v.get("XR", 0) <= 100]


def dew_f(t_f: float, rh: float) -> float:
    import math
    tc = (t_f - 32) / 1.8
    g = math.log(rh / 100) + 17.625 * tc / (243.04 + tc)
    return 243.04 * g / (17.625 - g) * 1.8 + 32


def lcl_msl(t_f: float, td_f: float, elev_ft: float) -> int:
    return int(round((t_f - td_f) / 1.8 * 125 * 3.28084 + elev_ft, -2))


# The Koʻolau seen from the Kāneʻohe Bay camera (FAA site 760, SW view;
# tools/koolaubase.py). Cloud ON the crest is a solid reading; a cloud bottom
# above the crest is placed at the crest's distance, and cumulus drift in front
# of the range, so it is an upper limit. Sam's wording, 10-25: "Clouds are
# above the ridge and below about 3,300".
CEIL_SHOW_FT = 5000
CAP_SHARE = 0.3                # a stretch counts as capped with this share of its columns
CAMERA_MAX_AGE = timedelta(minutes=40)
AVERAGE_MIN = 30
CAMERA_HOURS = ("08:00", "16:45")


def crest_camera(now: datetime) -> dict | None:
    import sys
    from io import BytesIO
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(HERE / "tools"))
    import koolaubase
    j = requests.get("https://weathercams.faa.gov/api/summary", params={"siteId": 760}, timeout=30,
                     headers={"Referer": "https://weathercams.faa.gov/cameras/state/HI/cameraSite/760/summary"}).json()
    cam = next(c for c in j["payload"]["site"]["cameras"] if c["cameraId"] == 12784)
    ims = sorted(cam["currentImages"], key=lambda x: x["imageDatetime"])
    newest = datetime.fromisoformat(ims[-1]["imageDatetime"].replace("Z", "+00:00")).astimezone(HST)
    if now - newest > CAMERA_MAX_AGE:
        return None
    # The frames of the last AVERAGE_MIN minutes, averaged (Sam, 10-25: "It's
    # not unusual for a variance of a couple of hundred feet"): capped shares
    # by mean, the base bound by median of the frames' bounds.
    reads = []
    for im in ims:
        t = datetime.fromisoformat(im["imageDatetime"].replace("Z", "+00:00")).astimezone(HST)
        if newest - t > timedelta(minutes=AVERAGE_MIN):
            continue
        rgb = np.asarray(Image.open(BytesIO(requests.get(im["imageUri"], timeout=30).content)).convert("RGB"), float)
        if rgb.mean() >= 60:                           # skip frames too dark to read
            reads.append(koolaubase.read(rgb))
    if not reads:
        return None
    segs = {}
    for name in reads[-1]["segments"]:
        got = [r["segments"][name] for r in reads if name in r["segments"]]
        bases = [g["base_ft"] for g in got if g["base_ft"]]
        segs[name] = {"capped": round(float(np.mean([g["capped"] for g in got])), 2),
                      "hidden": round(float(np.mean([g.get("hidden", 0) for g in got])), 2),
                      "base_ft": round(float(np.median(bases)), -1) if bases else None,
                      "crest_ft": got[-1]["crest_ft"], "crest_max_ft": got[-1].get("crest_max_ft")}
    bases = [r["base_ft"] for r in reads if r["base_ft"]]
    return {"segments": segs, "capped": round(float(np.mean([r["capped"] for r in reads])), 2),
            "hidden": round(float(np.mean([r.get("hidden", 0) for r in reads])), 2),
            "base_ft": round(float(np.median(bases)), -1) if bases else None,
            "at": newest, "frames": len(reads)}


OUTLIER_FT = 400   # a stretch this far below the others' median is left out


def drop_outliers(cam: dict) -> list:
    """Stretches whose bound sits OUTLIER_FT below the median of the others --
    left out of the lead and the verdicts (Sam, 10-25: the Kāneʻohe crest at
    2,010 against 2,600-2,710 elsewhere "is an obvious outlier"; through the
    Pali gap the camera sees cloud far beyond the crest and places it too low)."""
    import numpy as np
    out = []
    segs = {n: s for n, s in cam["segments"].items() if s.get("base_ft") and n != "Pali gap"}
    if len(segs) < 3:
        return out
    # Both ways, against the median of ALL the stretches (17:53 10-25: two
    # sunset-lit stretches read 5,200-8,400 and the low-only rule dropped the
    # two good ones).
    med = float(np.median([s["base_ft"] for s in segs.values()]))
    return [n for n, s in segs.items() if abs(s["base_ft"] - med) > OUTLIER_FT]


GAP_LOG = HERE / "docs" / "makapuu_gap.csv"


def log_gap(now: datetime, cam: dict) -> None:
    """The Pali gap's reading beside the shown stretches', for tracking only."""
    import csv
    import numpy as np
    gap = cam["segments"].get("Pali gap", {})
    shown = [s["base_ft"] for n, s in cam["segments"].items() if n != "Pali gap" and s.get("base_ft")]
    new = not GAP_LOG.exists()
    with open(GAP_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "time", "gap_bound_ft", "gap_capped", "others_median_ft"])
        w.writerow([f"{now:%Y-%m-%d}", f"{cam['at']:%H:%M}", gap.get("base_ft"), gap.get("capped"),
                    round(float(np.median(shown)), -1) if shown else None])


HIDDEN_SHARE = 0.5     # a stretch whose crest is out of sight this much of the time


def cam_text(cam: dict, ceil_ft=None, ceil_clear=False) -> str:
    # The crest out of sight -- cloud on the ridge, or rain or cloud between it
    # and the camera (10-28) -- is said as such, never read as "clear".
    hidden = [n for n, s in cam["segments"].items() if s.get("hidden", 0) >= HIDDEN_SHARE and n != "Pali gap"]
    shown = [n for n in cam["segments"] if n != "Pali gap"]
    if hidden and len(hidden) >= len(shown) - 1:
        return "The ridge is hidden: cloud or rain over the Koʻolau."
    if hidden:
        cam = {**cam, "segments": {n: s for n, s in cam["segments"].items() if n not in hidden}}
        rest = cam_text(cam, ceil_ft, ceil_clear)
        return rest + " " + _cap(f"{_and(hidden)} {'is' if len(hidden) == 1 else 'are'} hidden by cloud or rain.")
    capped = [n for n, s in cam["segments"].items() if s["capped"] >= CAP_SHARE and n != "Pali gap"]
    if capped:
        # The base with it (Sam, 10-29): at or below the lowest capped crest,
        # or lower where the camera saw cloud bottoms under the rest.
        tops = [cam["segments"][n]["crest_ft"] for n in capped if cam["segments"][n].get("crest_ft")]
        b = min([v for v in (cam.get("base_ft"), min(tops) if tops else None) if v] or [None])             if (cam.get("base_ft") or tops) else None
        lead = f"Cloud base at or below about {round(b, -2):,.0f} ft" if b else "Cloud on the Koʻolau"
        # The camera can't see under a capped crest; Kāneʻohe's lowest
        # ceilometer layer gives the number when it is under the crest (Sam,
        # 11-18: "use the lower ceilometer readings"; on the 11-15..18 capped
        # hours it read 1,900-2,600 ft, steadier than the runway's condensation
        # level, which dropped to 1,100). Any cover counts, FEW included.
        if ceil_ft is not None and (b is None or ceil_ft < b):
            lead = f"Cloud base about {round(ceil_ft, -2):,.0f} ft by Kāneʻohe's ceilometer"
        named = [n for n in ("Greenwall", "Konahuanui") if n in capped]
        tail = (f"{_and(named)} {'is' if len(named) == 1 else 'are'} in clouds" if named
                else "the crest is in clouds")
        return f"{lead}. {_cap(tail)}."
    # No cloud on the crest: the camera can't tell how far above it the base
    # is (cloud beyond the ridge reads low), so the number is the ceilometer's
    # (Sam, 11-22: "Trying to call 3900 from the cam would be very difficult.
    # If contact with the ridge cannot be determined use the ceilometer").
    # The camera-only wording below stays for the logs and when the
    # ceilometer has nothing.
    if ceil_ft is not None:
        return f"Cloud base about {round(ceil_ft, -2):,.0f} ft by Kāneʻohe's ceilometer; the ridge is clear."
    if ceil_clear:
        return "No cloud below 12,000 ft over Kāneʻohe (ceilometer); the ridge is clear."
    if cam["base_ft"]:
        # Each stretch's own cloud bottoms against its own tops (terrain model)
        # -- Sam, 10-25: "Above the ridge in places ... Use the DEM to provide a
        # better blurb". Clear above = bottoms 200 ft or more over the tops.
        b = round(cam["base_ft"], -2)
        clear, down = [], []
        for n, s in cam["segments"].items():
            if s.get("base_ft") and s.get("crest_max_ft"):
                (clear if s["base_ft"] >= s["crest_max_ft"] + 200 else down).append(n)
        # Plain wording (Sam, 10-25: "down to the tops" was "very awkward"), and
        # the lead from the stretches' own bounds, the same numbers the verdicts
        # use -- a frame-wide median beside per-stretch verdicts contradicted
        # itself ("below about 2,400 ft, clear of the whole ridge").
        odd = drop_outliers(cam) + ["Pali gap"]          # the gap is tracked, never shown
        cam = {**cam, "segments": {n: s for n, s in cam["segments"].items() if n not in odd}}
        own = sorted(round(s["base_ft"], -2) for s in cam["segments"].values() if s.get("base_ft"))
        if own:
            lo, hi = own[0], own[-1]
            span = f"{lo:,.0f} ft" if lo == hi else f"{lo:,.0f}–{hi:,.0f} ft"
            text = f"Cloud base no higher than about {span} along the ridge"
        else:
            text = f"Cloud base no higher than about {b:,.0f} ft"
        # Sam, 10-25: "'Greenwall is clear' is sufficient", "Keep Konahuanui as
        # a landmark", then: "don't refer to 'lower peaks' it's confusing.
        # Konahuanui is sufficient" -- only Greenwall and Konahuanui are named.
        named = [n for n in ("Greenwall", "Konahuanui") if n in cam["segments"]]
        cl = [n for n in named if n in clear]
        dn = [n for n in named if n in down]
        if clear and not down:
            return text + "; the whole ridge is clear."
        # "In clouds" only when the camera sees cloud ON the crest (the capped
        # branch above); a bottom within 200 ft of the top here is cloud just
        # above it (Sam, 11-22: "konhuanui is not in the clouds" -- a deck sat
        # just above and behind the peak, read at 2,850-3,000 against 3,046,
        # ceilometer FEW 3,900). Cloud beyond the crest is placed at the crest's
        # distance and reads LOW (Sam: "it may be reading clouds behind the
        # ridge resulting in a lower call. I don't know what can be done about
        # that") -- so these bounds lean low; not corrected.
        parts = []
        if cl:
            parts.append(f"{_and(cl)} {'is' if len(cl) == 1 else 'are'} clear")
        if dn:
            parts.append(f"{_and(dn)} {'is' if len(dn) == 1 else 'are'} clear, with cloud just above "
                         + ("it" if len(dn) == 1 else "them"))
        return text + (". " + _cap("; ".join(parts)) + "." if parts else ".")
    return "The ridge is clear, with no cloud base in view above it."


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:]


def _and(names: list) -> str:
    names = [f"the {x}" if x.endswith("crest") else x for x in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


MOKU_MAX_AGE = timedelta(hours=3)        # PacIOOS posts hourly, ~2 h behind
# NOAA's tide gauge on Moku o Loʻe (CO-OPS 1612480) first: air temperature every
# 6 minutes, current to the minute -- the reading Weather Guesser shows (Sam,
# 10-29, when PacIOOS's HIMB station had stopped posting at 22:00). PacIOOS
# stays as the fallback.
COOPS_MOKU = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?station=1612480"
              "&product=air_temperature&date=latest&units=metric&time_zone=gmt&format=json")


def moku_temp(now: datetime):
    """(air temperature C, time) at Moku o Loʻe, or None if over MOKU_MAX_AGE old."""
    try:
        d = requests.get(COOPS_MOKU, timeout=30).json()["data"][-1]
        t = datetime.strptime(d["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(HST)
        if d.get("v") not in (None, "") and now - t <= MOKU_MAX_AGE:
            return float(d["v"]), t
    except Exception:
        pass
    r = requests.get("https://pae-paha.pacioos.hawaii.edu/erddap/tabledap/aws_himb.json"
                     "?time,air_temperature&time%3E=now-6hours", timeout=45).json()["table"]["rows"]
    rows = [x for x in r if x[1] is not None]
    if not rows:
        return None
    t = datetime.fromisoformat(rows[-1][0].replace("Z", "+00:00")).astimezone(HST)
    return (rows[-1][1], t) if now - t <= MOKU_MAX_AGE else None


# The base at launch, apart from downrange (Sam, 10-29: "base at [launch] is
# often lower than downrange"; "Nonokio and Mokuhano seem effective for
# launch"; rows "Cloudbase at..." for both). Mokuhano sits at Makapuʻu Point;
# Nonokio, in Waimānalo, is the backup.
LAUNCH_AIR = (("065HE", "HECO Mokuhano", 60), ("067HE", "HECO Nonokio", 42))


def launch_base(now: datetime):
    """(base ft MSL, station name, time) from the first launch station reporting, or None."""
    for sid, name, elev in LAUNCH_AIR:
        try:
            p = requests.get(f"https://api.weather.gov/stations/{sid}/observations/latest", headers=HEAD,
                             timeout=30).json()["properties"]
            t = datetime.fromisoformat(p["timestamp"]).astimezone(HST)
            tc, dc = p["temperature"]["value"], p["dewpoint"]["value"]
            if now - t <= OBS_MAX_AGE and tc is not None and dc is not None:
                return lcl_msl(tc * 1.8 + 32, dc * 1.8 + 32, elev), name, t
        except Exception:
            continue
    return None


def crest_base(k: dict) -> int | None:
    """Condensation level of Kaneohe's open-coast air: where the trades
    lifted over the Koʻolau condense. 125 m per degree C of spread."""
    if not k or k["t_c"] is None or k["td_c"] is None:
        return None
    return int(round((k["t_c"] - k["td_c"]) * 125 * 3.28084, -2))


def esc(s) -> str:
    return html.escape(str(s))


def chip(word: str) -> str:
    return f'<span class="chip {RATING_CLASS.get(word, "fair")}">{esc(word)}</span>'


def wind_text(w) -> str:
    if not w or w.get("mph") is None:
        return "–"
    d = "variable" if w.get("dir") is None else f'{compass(w["dir"])} ({w["dir"]:03.0f}°)'
    g = f', gusts {w["gust"]:.0f}' if w.get("gust") is not None else ""
    return f'{d} {w["mph"]:.0f} mph{g}'


def spans(hours: list) -> str:
    """'09:00–15:00' runs of flyable (or caution) hours."""
    runs, start, prev = [], None, None
    for h in hours:
        if start is None:
            start = prev = h
        elif h == prev + 1:
            prev = h
        else:
            runs.append((start, prev)); start = prev = h
    if start is not None:
        runs.append((start, prev))
    return ", ".join(f"{a:02d}:00–{b + 1:02d}:00" for a, b in runs)


def day_line(rows: list) -> tuple[str, str]:
    """(best word, sentence) for a day's daylight hours."""
    fly = [t.hour for t, w in rows if w == "Flyable"]
    cau = [t.hour for t, w in rows if w == "Caution"]
    light = [t.hour for t, w in rows if w == "Light"]
    unk = [t.hour for t, w in rows if w == "Unknown"]
    gap = f" No forecast {spans(unk)} (gap in the NWS grid)." if unk else ""
    if fly:
        return "Flyable", f"Flyable {spans(fly)}" + (f"; caution {spans(cau)}" if cau else "") + "." + gap
    if cau:
        return "Caution", f"Caution {spans(cau)}." + (f" Light {spans(light)}." if light else "") + gap
    if light:
        return "Light", f"Light {spans(light)}: run-off launch only." + gap
    if unk and len(unk) == len(rows):
        return "Unknown", "No wind forecast (gap in the NWS grid)."
    return "Not flyable", ("Not flyable in the forecast hours." + gap if unk else "Not flyable in daylight.")


# Front outlook (Sam, 11-24: "With frontal conditions, I wonder if 'tomorrow'
# might include longer term notes"; "both sites, front days only"). A front
# day = the NWS grid's midday wind swings into the north sector (290-030) at
# 15 mph or more after a day that wasn't; looked for over the next 4 days.
# Each day's words come from the same ratings as the week; the cold-air note
# from RRFS where it reaches.
FRONT_SECTOR = (290, 30)
FRONT_MPH = 15


def _north(d) -> bool:
    return d is not None and (d % 360 >= FRONT_SECTOR[0] or d % 360 <= FRONT_SECTOR[1])


def _midday(grid: dict, days: list) -> dict:
    mid = {}
    for d in days:
        rows = [v for t, v in grid.items() if t.date() == d and 10 <= t.hour <= 15 and v.get("mph") is not None]
        if rows:
            mid[d] = (_mean_dir([v.get("dir") for v in rows]), sum(v["mph"] for v in rows) / len(rows),
                      max((v.get("gust") or v["mph"]) for v in rows))
    return mid


def front_day(grid: dict, now: datetime):
    """(front date, first hour the wind swings north) over the next 4 days, or (None, None).
    Also used by Kula's page with the Maui grid."""
    days = [now.date() + timedelta(days=k) for k in range(0, 5)]
    mid = _midday(grid, days)
    front = next((d for d in days[1:] if d in mid and _north(mid[d][0]) and mid[d][1] >= FRONT_MPH
                  and not (d - timedelta(days=1) in mid and _north(mid[d - timedelta(days=1)][0]))), None)
    if front is None:
        return None, None
    start = datetime.combine(front - timedelta(days=1), datetime.min.time()).replace(tzinfo=HST)
    swing = next((t for t in sorted(grid) if t >= start and _north(grid[t].get("dir")) and (grid[t].get("mph") or 0) >= 12), None)
    return front, swing


def front_outlook(now: datetime, grid: dict, air: dict | None) -> str:
    days = [now.date() + timedelta(days=k) for k in range(0, 5)]
    mid = _midday(grid, days)
    front, swing = front_day(grid, now)
    if front is None:
        return ""
    out = [f"A cold front: the wind swings to the {compass(grid[swing]['dir'])} from about "
           f"{swing:%a} {swing:%H}:00 (NWS grid)." if swing else "A cold front in the forecast."]
    last = min(front + timedelta(days=2), days[-1])
    d = now.date() + timedelta(days=1)
    while d <= last:
        if d in mid:
            rows = [(t, grid[t]) for t in sorted(grid) if t.date() == d and t.hour in DAY_HOURS]
            word, _ = day_line([(t, rate(v["dir"], v["mph"], v["gust"])[0]) for t, v in rows])
            dd, mph, gust = mid[d]
            tag = " (front day)" if d == front else " (day after)" if d == front + timedelta(days=1) else ""
            bit = f"{d:%a}{tag}: {compass(dd) if dd is not None else 'variable'} {mph:.0f}, gusts {gust:.0f}, {word.lower()}"
            ca = cold_air(air, d) if air else None
            if ca and ca["cold"] and word in ("Flyable", "Caution"):
                bit += "; cold air low down: possible best day"
            out.append(bit + ".")
        d += timedelta(days=1)
    return " ".join(out)


def short_wind(w) -> str:
    """'NNE 15 g21' for the hour tables, narrow enough for a phone."""
    if not w or w.get("mph") is None:
        return "–"
    d = "var" if w.get("dir") is None else compass(w["dir"])
    return f'{d} {w["mph"]:.0f}' + (f' g{w["gust"]:.0f}' if w.get("gust") is not None else "")


def hour_table(rows) -> str:
    out = ""
    for t, w in rows:
        out += (f'<tr><td>{t:%H}:00</td><td class="n">{esc(short_wind(w))}</td>'
                f'<td>{chip(rate(w["dir"], w["mph"], w["gust"])[0])}</td></tr>')
    return (f'<div class="tablewrap"><table class="hist"><thead><tr><th>Hour</th><th class="n">Wind, mph</th>'
            f'<th>Ridge</th></tr></thead><tbody>{out}</tbody></table></div>')


def save_camera() -> str | None:
    """The newest frame's address on the FAA image server -- not a copy in the
    repo (Kula's build.home_camera_url, 2026-11-07)."""
    site, cam_id = CAMERA
    j = requests.get("https://weathercams.faa.gov/api/summary", params={"siteId": site}, timeout=30,
                     headers={"Referer": f"https://weathercams.faa.gov/cameras/state/HI/cameraSite/{site}/summary"}).json()
    cam = next(c for c in j["payload"]["site"]["cameras"] if c["cameraId"] == cam_id)
    return max(cam["currentImages"], key=lambda x: x["imageDatetime"])["imageUri"]


# The air aloft (Sam, 10-25: yes to RRFS): the RRFS BUFKIT point at Kaneohe
# (phng, windward, Penn State, ~3.5 days). Thermals by thermal.py as for Kula:
# a parcel of SURFACE air lifted dry through the sounding, Weather Guesser's
# words from the peak index. The parcel is Open-Meteo's surface forecast at
# Kaneohe, as Kula's is Open-Meteo at Kula Ag -- not the sounding's own lowest
# level, which is the air it is compared with (index 0 by construction; the
# first run read Flat every day). The same surface air gives the forecast
# crest base, the way the measured one uses Kaneohe's METAR. The inversion
# is the sounding's (sounding.inversion), at 14:00.
THERMAL_HOURS = (10, 14)
# A base under launch is not a number to fly by: on rainy days Open-Meteo's
# near-saturated surface air gave 200-400 ft (Sam, 10-25: "Need to gate
# absurd base calls"). Shown as "Low" instead.
BASE_FLOOR_FT = LAUNCH_FT


# Light days are often thermal days at Makapuʻu (Sam, 10-25: "Rare, but we are
# coming into the season"), so a Light rating carries the thermal call when it
# is better than Flat. (The thermal call also hints at bumpiness -- Sam: for
# pilots to weigh, not to display.)
def thermal_day(ridge_word: str, thermal_word: str | None) -> str:
    if ridge_word == "Light" and thermal_word and thermal_word not in ("Flat", "unknown"):
        return f"Thermals probably {thermal_word.lower()}: possibly a thermal day."
    return ""


def base_label(ft) -> str:
    if ft is None:
        return "–"
    return "Low" if ft < BASE_FLOOR_FT else f"{ft:,}"

INVERSION_BAND = (1000, 12000)
SURFACE_POINT = (21.45, -157.763)    # Kaneohe (PHNG): open windward coast, the inflow
RELEASE_FT = 20


# Open-Meteo timed out on the 11:44 build (10-25) and the Details page lost
# every forecast hour (Sam: "Makapu'u soundings are blank"). So: three tries,
# and the last good answer kept beside the page as the fallback.
SURFACE_CACHE = OUT / "surface_cache.json"


def _surface_fetch() -> dict:
    last = None
    for attempt in range(3):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
                "latitude": SURFACE_POINT[0], "longitude": SURFACE_POINT[1],
                "hourly": "temperature_2m,dew_point_2m", "temperature_unit": "fahrenheit",
                "timezone": "Pacific/Honolulu", "forecast_days": 5})
            return r.json()["hourly"]
        except Exception as e:
            last = e
    raise last


def surface_hours() -> dict:
    try:
        h = _surface_fetch()
        SURFACE_CACHE.write_text(json.dumps(h), encoding="utf-8")
    except Exception:
        h = json.loads(SURFACE_CACHE.read_text(encoding="utf-8"))   # the last good forecast
    return {datetime.fromisoformat(t).replace(tzinfo=HST): (a, b)
            for t, a, b in zip(h["time"], h["temperature_2m"], h["dew_point_2m"]) if a is not None and b is not None}


def rrfs() -> dict:
    import sounding as sd
    path = sd.fetch("RRFS", station="phng")
    return {"run": sd.run_time(path), "profiles": sd.profiles(path, "RRFS"), "path": path}


# RRFS's own cloud forecast, logged to see how it tracks (Sam, 11-18: "Let's
# just dive into RRFS and see how it tracks going forward"; the aim is the
# exceptional high-base day). The "downrange base" on the page is Open-Meteo's
# surface air, not RRFS; here RRFS speaks for itself. Per run, for 11:00-14:00
# of the target day: CDBP, the model's cloud-base pressure (BUFKIT surface
# section), as feet; the lowest saturated level of its profile (T - Td <= 1 C);
# its 2 m air's condensation level; its strongest inversion base. Logged once
# each evening (first build from 18:00, for tomorrow) and morning (first build
# from 07:00, for today); the day's midday ceilometer (lowest layer, clear =
# 12,000) is logged from 15:00 as the outcome. Logging only; nothing on the page.
RRFS_LOG = HERE / "docs" / "makapuu_rrfs.csv"
RRFS_HOURS = (11, 14)
RRFS_FIELDS = ["logged", "kind", "day", "run", "hour", "cdb_ft", "sat_ft", "lcl2m_ft", "inv_ft", "ceil_ft", "clear_share",
               "t4k_c", "t4k_anom", "cold", "fly_fc", "fly_obs"]


def rrfs_surface(path) -> dict:
    """{UTC time: {field: value}} from a BUFKIT file's surface section."""
    import pandas as pd
    text = Path(path).read_text(errors="replace")
    i = text.find("STN YYMMDD/HHMM")
    if i < 0:
        return {}
    toks = text[i:].split()
    j = next(k for k, t in enumerate(toks) if re.fullmatch(r"-?\d+", t) and k > 2)
    fields, out = toks[:j], {}
    for k in range(j, len(toks) - len(fields) + 1, len(fields)):
        rec = dict(zip(fields, toks[k:k + len(fields)]))
        st = re.fullmatch(r"(\d{6})/(\d{4})", rec.get("YYMMDD/HHMM", ""))
        if not st:
            break
        d, hm = st.groups()
        t = pd.Timestamp(f"20{d[:2]}-{d[2:4]}-{d[4:]} {hm[:2]}:{hm[2:]}", tz="UTC")
        out[t] = {f: float(v) for f, v in rec.items() if f not in ("STN", "YYMMDD/HHMM")}
    return out


def _rrfs_rows(now: datetime, air: dict, day, kind: str, grid: dict | None = None) -> list:
    import numpy as np
    import pandas as pd
    import sounding as sd
    sfc = rrfs_surface(air["path"])
    rows = []
    for h in range(RRFS_HOURS[0], RRFS_HOURS[1] + 1):
        when = datetime.combine(day, datetime.min.time()).replace(hour=h, tzinfo=HST)
        prof = _profile(air, when)
        s = sfc.get(pd.Timestamp(when).tz_convert("UTC"))
        if prof is None:
            continue
        pr = prof.sort_values("pres")
        cdb = None
        if s and 300 < s.get("CDBP", -1) < 1100 and s["CDBP"] != 999:
            cdb = float(np.interp(-np.log(s["CDBP"]), -np.log(pr.pres), pr.height_ft))
        up = prof[(prof.height_ft >= 300) & (prof.height_ft <= 12000)].sort_values("height_ft")
        wet = up[(up.temp_c - up.dewpoint_c) <= 1.0]
        sat = float(wet.height_ft.iloc[0]) if len(wet) else None
        lcl = None
        if s and s.get("T2MS", -9999) > -100 and s.get("TD2M", -9999) > -100:
            lcl = (s["T2MS"] - s["TD2M"]) * 125 * 3.28084
        inv = sd.inversion(prof, floor_ft=INVERSION_BAND[0], ceiling_ft=INVERSION_BAND[1])
        r = lambda v: "" if v is None else round(float(v), -1)
        # "none" = the model has no cloud / no saturated level / no inversion
        # there (the high-day signal); blank = no data for that field.
        rows.append([f"{now:%Y-%m-%d %H:%M}", kind, f"{day}", f"{air['run']:%Y-%m-%d %H}Z", h,
                     r(cdb) if cdb is not None else ("none" if s else ""), r(sat) if sat is not None else "none",
                     r(lcl), r(inv["base_ft"]) if inv else "none", "", ""])
    ca = cold_air(air, day)
    fc = fly_hours([(t, v) for t, v in (grid or {}).items() if t.date() == day])
    for row in rows:
        row += [ca["t4k"] if ca else "", ca["anom"] if ca else "", int(ca["cold"]) if ca else "", fc, ""]
    return rows


# Cold low-level air: the best-day signal (Sam, 11-18: "Let's go wild and use
# it at the first opportunity. And track it."). History (Lihue 14:00 balloon,
# Bellows, PHNG ceilometer, 2021-2026): Makapuʻu's best days -- flyable, good
# thermals from the surface to 4,000 ft (Sam: "realistically we are looking at
# surface to 4000"), high base -- are rare (14 in five years), mostly in winter
# and ~10x likelier just after a front, when cool air sits low under a ~6,000 ft
# inversion (Sam: "inversion base at 6000 is not a problem"). GFS's 4,000 ft
# temperature tracked the balloon (corr 0.79): 2 C+ colder than usual -> high
# base 79% (vs 24%), good thermals 50% (vs 15%); it says nothing about wind,
# so flyability comes from the wind forecast. Usual = Lihue 14:00 4,000 ft
# median by month, 2021-2026 (GFS ran 0.5 C cooler than the balloon; RRFS
# untested -- refit from the log).
T4K_USUAL_C = {1: 15.1, 2: 14.1, 3: 14.6, 4: 14.5, 5: 15.0, 6: 15.9, 7: 16.2, 8: 16.7,
               9: 17.0, 10: 16.9, 11: 16.0, 12: 15.5}
COLD_4K_C = -2.0


def cold_air(air: dict | None, day) -> dict | None:
    """{t4k, anom, cold} from RRFS's 4,000 ft temperature, 12:00-14:00, at Kaneohe."""
    import numpy as np
    if not air:
        return None
    ts = []
    for h in (12, 13, 14):
        prof = _profile(air, datetime.combine(day, datetime.min.time()).replace(hour=h, tzinfo=HST))
        if prof is not None:
            p = prof.sort_values("height_ft")
            ts.append(float(np.interp(4000, p.height_ft, p.temp_c)))
    if not ts:
        return None
    t = float(np.mean(ts))
    a = t - T4K_USUAL_C[day.month]
    return {"t4k": round(t, 1), "anom": round(a, 1), "cold": a <= COLD_4K_C}


def best_note(ca: dict | None, fly_hours: int, day) -> str:
    if not ca or not ca["cold"]:
        return ""
    month = datetime(2000, day.month, 1).strftime("%B")
    why = f"the air at 4,000 ft about {-ca['anom']:.0f} °C colder than usual for {month} (RRFS)"
    # Only flyable forecasts are flagged (Sam, 11-18: "skip the not flyable
    # days. Just flag good flying forecasts"); the log keeps every cold day.
    if fly_hours >= 2:
        return f"Possible best day: {why}. Days like this usually bring a high base and good thermals."
    return ""


def fly_hours(rows: list) -> int:
    """Forecast hours 10:00-15:00 rated Flyable or Caution."""
    return sum(1 for t, v in rows if 10 <= t.hour <= 15
               and rate(v["dir"], v["mph"], v["gust"])[0] in ("Flyable", "Caution"))


def log_rrfs(now: datetime, air: dict | None, grid: dict | None = None) -> None:
    import csv
    import pandas as pd
    have = pd.read_csv(RRFS_LOG, dtype=str) if RRFS_LOG.exists() else pd.DataFrame(columns=RRFS_FIELDS)
    if RRFS_LOG.exists() and list(have.columns) != RRFS_FIELDS:            # new columns: pad the old rows
        have.reindex(columns=RRFS_FIELDS).to_csv(RRFS_LOG, index=False)
    done = set(zip(have.day, have.kind))
    rows = []
    if air and now.hour >= 18 and (f"{now.date() + timedelta(days=1)}", "evening") not in done:
        rows += _rrfs_rows(now, air, now.date() + timedelta(days=1), "evening", grid)
    if air and 7 <= now.hour < 11 and (f"{now.date()}", "morning") not in done:
        rows += _rrfs_rows(now, air, now.date(), "morning", grid)
    if now.hour >= 15 and (f"{now.date()}", "ceilometer") not in done:
        ceil = [ft for m, ft in ceilometer_day(now.date()) if 660 <= m <= 900]
        rows_all = requests.get(METAR.replace("hours=3", "hours=30"), timeout=30).json()
        mid = [m for m in rows_all if 11 <= datetime.fromtimestamp(m["obsTime"], timezone.utc).astimezone(HST).hour <= 14
               and datetime.fromtimestamp(m["obsTime"], timezone.utc).astimezone(HST).date() == now.date()]
        clear = sum(1 for m in mid if (m.get("cover") or "").startswith(("CLR", "SKC")) and not any(
            c.get("base") for c in m.get("clouds") or []))
        lows = ceil + [12000] * clear
        if lows:
            import numpy as np
            obs = bellows_day(now.date()) or []
            flown = sum(1 for h, wv in obs if 10 <= h <= 15
                        and rate(wv.get("dir"), wv.get("mph"), wv.get("gust"))[0] in ("Flyable", "Caution"))
            rows.append([f"{now:%Y-%m-%d %H:%M}", "ceilometer", f"{now.date()}", "", "", "", "", "", "",
                         round(float(np.median(lows)), -1), round(clear / max(len(lows), 1), 2), "", "", "", "", flown])
    if not rows:
        return
    new = not RRFS_LOG.exists()
    with open(RRFS_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RRFS_FIELDS)
        w.writerows(rows)


def _profile(air: dict, when: datetime):
    import pandas as pd
    t = pd.Timestamp(when).tz_convert("UTC")
    near = min(air["profiles"], key=lambda k: abs((k - t).total_seconds()))
    return air["profiles"][near] if abs((near - t).total_seconds()) <= 5400 else None


def air_day(air: dict, surf: dict, day) -> dict | None:
    """{word, ti, usable_ft, base_ft, inv} for a day: the RRFS profiles with
    Open-Meteo's surface air at Kaneohe as the parcel."""
    import numpy as np
    import sounding as sd
    import thermal as th
    at = lambda h: datetime.combine(day, datetime.min.time()).replace(hour=h, tzinfo=HST)
    peaks, usable = [], []
    for h in range(THERMAL_HOURS[0], THERMAL_HOURS[1] + 1):
        prof, sa = _profile(air, at(h)), surf.get(at(h))
        if prof is None or sa is None:
            continue
        c = th.parcel_curve(sa[0], sa[1], RELEASE_FT, prof, top_ft=12000)
        top = th.thermal_top(c, RELEASE_FT)
        work = c[c.height_ft <= top]
        peaks.append(float(work.ti_c.min()))
        soar = work[work.ti_c <= th.TI_BANDS[0][0]]
        usable.append(float(soar.height_ft.iloc[-1]) if len(soar) else RELEASE_FT)
    if not peaks:
        return None
    aft, noon = _profile(air, at(14)), surf.get(at(12))
    ti = float(np.mean(peaks))
    return {"word": th.describe(ti), "ti": ti, "usable_ft": float(np.median(usable)),
            "base_ft": None if noon is None else int(round((noon[0] - noon[1]) / 1.8 * 125 * 3.28084, -2)),
            "inv": None if aft is None else sd.inversion(aft, floor_ft=INVERSION_BAND[0], ceiling_ft=INVERSION_BAND[1])}


def inv_text(inv) -> str:
    if not inv:
        return f"None between {INVERSION_BAND[0]:,} and {INVERSION_BAND[1]:,} ft"
    return f'About {round(inv["base_ft"], -2):,.0f} ft (+{inv["warming_f"]:.1f} °F)'


# ---------------------------------------------------------------- Wind barbs
# The day's wind as barbs against the hour (Sam, 10-27: "Makapuu needs a chart.
# Use wind symbols against time, forecast and observed across the day" -- "Use
# wind barb notation"): the NWS grid's forecast in one row, Bellows' hourly
# means in the other. Standard notation, knots: the staff points to where the
# wind comes from, feathers on the clockwise side (northern hemisphere), short
# 5, long 10, flag 50; calm is a circle. Coloured by the ridge rating; the
# number under each barb is mph, as on the rest of the page.
# The badge's own colours (Sam, 11-01: "match badge colors").
BARB_CLASS = {"good": "var(--chip-go)", "fair": "var(--chip-caution)", "warn": "var(--chip-stop)"}


def _barb(cx: float, cy: float, dir_deg, mph, colour: str) -> str:
    import math
    kt = (mph or 0) / 1.15078
    if dir_deg is None or kt < 2.5:
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="none" stroke="{colour}" stroke-width="1.6"/>'
    b = math.radians(dir_deg)
    vx, vy = math.sin(b), -math.cos(b)              # toward the source, screen y down
    px, py = math.sin(b + math.pi / 2), -math.cos(b + math.pi / 2)   # the clockwise side
    L = 30
    ex, ey = cx + vx * L, cy + vy * L
    out = [f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}"/>',
           f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2" fill="{colour}" stroke="none"/>']
    n = int(round(kt / 5.0))
    flags, n = divmod(n, 10)
    longs, shorts = divmod(n, 2)
    pos = 0.0                                       # distance in from the staff's end
    for _ in range(flags):
        ax, ay = ex - vx * pos, ey - vy * pos
        bx, by = ex - vx * (pos + 6), ey - vy * (pos + 6)
        tx, ty = ax + px * 12 - vx * 3, ay + py * 12 - vy * 3
        out.append(f'<polygon points="{ax:.1f},{ay:.1f} {tx:.1f},{ty:.1f} {bx:.1f},{by:.1f}" fill="{colour}"/>')
        pos += 8
    if flags == 0 and longs == 0 and shorts:
        pos = 4                                     # a lone short barb sits in from the end
    for k in range(longs + shorts):
        size = 13 if k < longs else 7
        ax, ay = ex - vx * pos, ey - vy * pos
        out.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{ax + (px * .9 + vx * .45) * size:.1f}" '
                   f'y2="{ay + (py * .9 + vy * .45) * size:.1f}"/>')
        pos += 4.5
    return f'<g stroke="{colour}" stroke-width="1.8" stroke-linecap="round">{"".join(out)}</g>'


def barb_chart(fc: dict, ob: dict) -> str:
    """fc and ob: {hour: {dir, mph, gust}} for the day's hours."""
    hours = list(DAY_HOURS)
    col, left, top, row = 56, 84, 34, 100
    W, H = left + col * len(hours) + 10, top + 2 * row + 16
    parts = []
    for r, (label, data) in enumerate((("Forecast", fc), ("Bellows", ob))):
        cy = top + r * row + 28
        parts.append(f'<text x="4" y="{cy + 4}" class="lbl">{label}</text>')
        for i, h in enumerate(hours):
            w = data.get(h)
            if not w or w.get("mph") is None:
                continue
            cx = left + col * i + col / 2
            word = rate(w["dir"], w["mph"], w.get("gust"))[0]
            colour = BARB_CLASS[RATING_CLASS.get(word, "fair")]
            g = f'g{w["gust"]:.0f}' if w.get("gust") is not None else ""
            parts.append(_barb(cx, cy, w["dir"], w["mph"], colour)
                         + f'<text x="{cx:.1f}" y="{cy + 44}" class="num" text-anchor="middle">{w["mph"]:.0f}{g}</text>'
                         + (f'<text x="{cx:.1f}" y="{cy + 64}" class="num" text-anchor="middle">{w["dir"]:03.0f}°</text>'
                            if w.get("dir") is not None else ""))
    for i, h in enumerate(hours):
        x = left + col * i + col / 2
        parts.append(f'<text x="{x:.1f}" y="{H - 4}" class="lbl" text-anchor="middle">{h:02d}</text>')
    return (f'<div style="width:100%;overflow:hidden;margin:6px 0 2px">'
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Wind barbs by hour, forecast and Bellows">'
            '<style>.lbl{font:600 15px var(--display);fill:var(--muted)}.num{font:14px var(--mono);fill:var(--muted)}</style>'
            + "".join(parts) + '</svg></div>'
            '<div class="sub">Wind barbs in knots (short 5, long 10, flag 50; circle calm), pointing to where the wind '
            'comes from; numbers are mph and gusts, then the direction in degrees. Coloured like the badge: green flyable, orange caution or light, red not flyable.</div>')


# ---------------------------------------------------------------- The day's wrap-up
# Like Kula's (Sam, 2026-10-26: "Build it. Include thermal call just for the
# hell of it"): from WRAP_FROM, the day as measured -- Bellows' hours rated,
# the downrange base by the Kāneʻohe Bay camera, and the thermal call from
# the Kaneohe runway's air against the RRFS profile. All from the parcel log
# the builds already write. Moku o Loʻe measures no humidity, so it gives no
# condensation level or thermal index (Sam, 10-29: drop its borrowed dew point).
WRAP_FROM = 17
WRAP_CAMERA_MIN = 3        # midday camera readings needed to lead with the camera (Kula's rule)
# The chart spans the camera's hours only (Sam, 10-26: "clip the chart to match cam obs").
WRAP_SPAN = tuple(int(t[:2]) * 60 + int(t[3:]) for t in CAMERA_HOURS)


def bellows_day(day) -> list:
    """[(hour, {dir, mph, gust})] for the day's daylight hours, from HADS."""
    import numpy as np
    if not BELLOWS_DAY:
        bellows_hads()
    by: dict = {}
    for t, v in BELLOWS_DAY.items():
        if t.date() == day and t.hour in DAY_HOURS and "US" in v:
            by.setdefault(t.hour, []).append(v)
    out = []
    for h in sorted(by):
        vs = by[h]
        dirs = [v["UD"] for v in vs if v.get("UD") is not None]
        d = None
        if dirs:
            r = np.radians(dirs)
            d = float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)
        gusts = [v["UP"] for v in vs if v.get("UP") is not None]
        out.append((h, {"dir": d, "mph": float(np.mean([v["US"] for v in vs])),
                        "gust": max(gusts) if gusts else None}))
    return out


def _wrap_log(day: str):
    import pandas as pd
    try:
        p = pd.read_csv(PARCEL_LOG)
    except Exception:
        return None
    p = p[p.date == day].copy()
    if p.empty:
        return None
    p["m"] = p.time.map(lambda s: int(s[:2]) * 60 + int(s[3:5]))
    p["om"] = p.obs_time.map(lambda s: int(s[:2]) * 60 + int(s[3:5]))
    return p


def cam_state(text) -> str:
    """"capped", "hidden" or "bound" from a logged camera line."""
    t = str(text)
    if t.startswith("Cloud base at or below") or t.startswith("Cloud on the Koʻolau"):
        return "capped"
    if t.startswith("The ridge is hidden"):
        return "hidden"
    return "bound"


def wrap_chart(camera: list, lost: list | None = None, ceil: list | None = None) -> str:
    """The day's downrange base: camera ceilings over the camera's hours; frames
    with the crest in cloud at Kāneʻohe's lowest ceilometer layer (blue) where it
    is under the crest; the rest of the crest-in-cloud or hidden frames as amber
    dots on the axis (no height)."""
    lost, ceil = lost or [], ceil or []
    data = json.dumps({"camera": camera, "lost": lost, "ceil": ceil})
    return f"""<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem;color:var(--muted);margin:2px 0 4px">
<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#3f9d5a;vertical-align:middle"></span> Kāneʻohe Bay camera (base no higher than)</span>
{'<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#3b7dd8;vertical-align:middle"></span> Kāneʻohe ceilometer, lowest layer</span>' if ceil else ''}
{'<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#e0a100;vertical-align:middle"></span> Crest in cloud or hidden</span>' if lost else ''}</div>
<div style="position:relative;width:100%;min-width:0;height:220px"><canvas id="wrapchart" role="img" aria-label="Downrange cloud base through the day"></canvas></div>
<script>
(function () {{
  var d = {data}, pt = function (a) {{ return {{x: a[0], y: a[1]}}; }};
  var dark = matchMedia('(prefers-color-scheme: dark)').matches, muted = '#898781', grid = dark ? '#2c2c2a' : '#e1e0d9';
  var hm = function (m) {{ return String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0'); }};
  var ys = d.camera.concat(d.ceil).map(function (a) {{ return a[1]; }});
  if (!ys.length) ys = [2000];
  var ymin = Math.min(1500, Math.floor(Math.min.apply(null, ys) / 500) * 500);
  new Chart(document.getElementById('wrapchart'), {{
    type: 'line',
    data: {{ datasets: [
      {{ label: 'Camera', data: d.camera.map(pt), showLine: false, pointRadius: 3, pointBackgroundColor: '#3f9d5a', borderColor: '#3f9d5a' }},
      {{ label: 'Ceilometer', data: d.ceil.map(pt), showLine: false, pointRadius: 3, pointBackgroundColor: '#3b7dd8', borderColor: '#3b7dd8' }},
      {{ label: 'Lost', data: d.lost.map(function (a) {{ return {{x: a[0], y: ymin, t: a[1]}}; }}), showLine: false, clip: false,
         pointRadius: 3, pointBackgroundColor: '#e0a100', borderColor: '#e0a100' }}
    ] }},
    options: {{ responsive: true, maintainAspectRatio: false, interaction: {{ mode: 'nearest', axis: 'x', intersect: false }},
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{
        title: function (i) {{ return hm(i[0].parsed.x); }},
        label: function (i) {{ return i.dataset.label === 'Lost' ? i.raw.t
          : i.dataset.label === 'Ceilometer' ? 'Ceilometer, lowest layer ' + Math.round(i.parsed.y).toLocaleString() + ' ft'
          : 'Base no higher than ' + Math.round(i.parsed.y).toLocaleString() + ' ft'; }} }} }} }},
      scales: {{
        x: {{ type: 'linear', min: {WRAP_SPAN[0]}, max: {WRAP_SPAN[1]}, ticks: {{ stepSize: 60, color: muted, callback: function (v) {{ return hm(v); }} }}, grid: {{ display: false }} }},
        y: {{ min: ymin,
              max: Math.max(4000, Math.ceil(Math.max.apply(null, ys) / 500) * 500),
              ticks: {{ stepSize: 500, color: muted, callback: function (v) {{ return v.toLocaleString(); }} }}, grid: {{ color: grid }} }}
      }} }}
  }});
}})();
</script>"""


# The evening's forecast for the next day, kept for the wrap-up (Sam, 11-10:
# "makapu'u wrapup needs more detail"): the one standing at 18:00 the evening
# before, as Kula scores its calls.
CALLS_LOG = HERE / "docs" / "makapuu_calls.json"


def log_call(now: datetime, day, trows: list, word: str, base_ft) -> None:
    try:
        log = json.loads(CALLS_LOG.read_text(encoding="utf-8"))
    except Exception:
        log = {}
    old = log.get(f"{day}") or {}
    if str(old.get("made", "")) >= f"{day - timedelta(days=1)} 18:00":
        return
    log[f"{day}"] = {"made": f"{now:%Y-%m-%d %H:%M}", "word": word, "base_ft": base_ft,
                     "hours": {f"{t.hour}": [w.get("dir"), w.get("mph"), w.get("gust")] for t, w in trows}}
    keep = sorted(log)[-60:]
    CALLS_LOG.write_text(json.dumps({k: log[k] for k in keep}, indent=0), encoding="utf-8")


def _mean_dir(ds):
    import numpy as np
    ds = [d for d in ds if d is not None]
    if not ds:
        return None
    r = np.radians(ds)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def _hr(h):
    return f"{h:02d}:00"


def wind_wrap(hours: list) -> list:
    """(label, text) paragraphs from Bellows' hours: the wind, the best window,
    direction, gusts."""
    rated = [(h, w, *rate(w["dir"], w["mph"], w["gust"])) for h, w in hours if w.get("mph") is not None]
    if not rated:
        return []
    out = []
    word_of = {h: wd for h, _, wd, _ in rated}
    good = {k: [h for h, wd in word_of.items() if wd == k] for k in ("Flyable", "Caution", "Light")}
    head = []
    for k in ("Flyable", "Caution", "Light"):
        if good[k]:
            n = len(good[k])
            first = spans(good[k]) if n > 1 else _hr(good[k][0])
            head.append(f"{'one' if n == 1 else n} {k.lower()} hour{'s' if n > 1 else ''}, {first}")
    speed = [(h, w) for h, w, wd, why in rated if wd == "Not flyable" and "average" in why]
    dirn = [(h, w, why) for h, w, wd, why in rated if wd == "Not flyable" and "average" not in why]
    # How far each hour was over its own direction's caution limit (20 mph at
    # 020-060, 15 at 061-065, 10 at 066-070).
    over = []
    for _, w in speed:
        avg = (w["mph"] + (w["gust"] if w["gust"] is not None else w["mph"])) / 2
        row = next((r for r in SECTORS if w["dir"] is not None and r[0] <= round(w["dir"]) % 360 <= r[1]), SECTORS[0])
        over.append((avg - row[3], row))
    s1 = "; ".join(head)
    s1 = s1[:1].upper() + s1[1:]
    if good["Caution"] and len(head) == 1 and len(good["Caution"]) == 1:
        h = good["Caution"][0]
        w = dict(rated[[x[0] for x in rated].index(h)][1])
        s1 += f" ({wind_text(w)})"
    if speed:
        lo, hi = min(o for o, _ in over), max(o for o, _ in over)
        lot = "under 1" if lo < 1 else f"{lo:.0f}"
        by = f"by {lot} to {hi:.0f} mph" if round(lo) != round(hi) or lo < 1 <= hi else f"by about {hi:.0f} mph"
        strict = sorted({r for _, r in over if r[3] < 20}, key=lambda r: r[0])
        note = "".join(f"; the limit drops to {r[3]} mph at {r[0]:03d}–{r[1]:03d}°" for r in strict)
        txt = f"over the caution limit, {by} on the average of wind and gust{note}"
        if not head and not dirn:
            s1 = f"Not flyable all day: {txt}."
        elif not dirn:
            s1 += f". Every other hour was {txt}."
        else:
            s1 += (". " if s1 else "") + f"{', '.join(_hr(h) for h, _ in speed)} were {txt}."
    elif s1:
        s1 += "."
    for h, w, why in dirn:
        s1 += f" Not flyable at {_hr(h)}, {why}."
    mph = [w["mph"] for _, w, _, _ in rated]
    gst = [w["gust"] for _, w, _, _ in rated if w["gust"] is not None]
    md = _mean_dir([w["dir"] for _, w, _, _ in rated])
    s1 += (f" Steady {compass(md) if md is not None else 'variable'} all day, {min(mph):.0f}–{max(mph):.0f} mph"
           + (f", gusts {min(gst):.0f}–{max(gst):.0f}." if gst else "."))
    out.append(("The wind", s1.strip()))
    # Best window (Sam, 11-10: "add best window")
    order = {"Flyable": 0, "Caution": 1, "Light": 2, "Not flyable": 3, "Unknown": 4}
    bw = min(order[wd] for _, _, wd, _ in rated)
    best = [(h, w) for h, w, wd, _ in rated if order[wd] == bw]
    if bw >= 3:
        h, w = min(best, key=lambda x: (x[1]["mph"] + (x[1]["gust"] or x[1]["mph"])) / 2)
        out.append(("Closest to flyable", f"{_hr(h)}, {wind_text(w)}."))
    else:
        word = [wd for _, _, wd, _ in rated if order[wd] == bw][0].lower()
        bh = [h for h, _ in best]
        when = spans(bh) if len(bh) > 1 else _hr(bh[0])
        bm = [w["mph"] for _, w in best]
        bg = [w["gust"] for _, w in best if w["gust"] is not None]
        bd = [round(w["dir"]) for _, w in best if w["dir"] is not None]
        t = f"{when} ({word}), " + (f"{min(bm):.0f}–{max(bm):.0f}" if round(min(bm)) != round(max(bm)) else f"{bm[0]:.0f}") + " mph"
        t += f", gusts {max(bg):.0f}" if bg else ""
        if bd:
            t += f", {min(bd):03d}–{max(bd):03d}°" if min(bd) != max(bd) else f", {bd[0]:03d}°"
        out.append(("Best window", t + "."))
    # Direction
    ds = sorted(round(w["dir"]) % 360 for _, w, _, _ in rated if w["dir"] is not None)
    if ds:
        q1, q3 = ds[len(ds) // 4], ds[max(0, (3 * len(ds) + 3) // 4 - 1)]
        t = f"{ds[0]:03d}–{ds[-1]:03d}°" if ds[0] != ds[-1] else f"{ds[0]:03d}°"
        if (q1, q3) != (ds[0], ds[-1]) and q1 != q3:
            t += f", mostly {q1:03d}–{q3:03d}°"
        t += "."
        east = [h for h, w, _, _ in rated if w["dir"] is not None and 60 < round(w["dir"]) % 360 <= 70]
        if east:
            ed = max(round(w["dir"]) for h, w, _, _ in rated if h in east)
            t += f" East of 060° at {', '.join(_hr(h) for h in east)} ({ed:03d}°), close to the 070° Rabbit Island cutoff."
        last_h, last_w = rated[-1][0], rated[-1][1]
        if last_w["dir"] is not None and md is not None:
            diff = ((last_w["dir"] - md + 540) % 360) - 180
            if abs(diff) >= 10:
                t += f" Swung {'north' if diff < 0 else 'east'} to {round(last_w['dir']):03d}° by {_hr(last_h)}."
        out.append(("Direction", t))
    # Gusts
    fac = [w["gust"] - w["mph"] for _, w, _, _ in rated if w["gust"] is not None]
    if fac:
        hi = max(fac)
        t = f"{min(fac):.0f}–{hi:.0f} mph over the steady wind" if round(min(fac)) != round(hi) else f"{hi:.0f} mph over the steady wind"
        if hi <= 7:
            t += f", well inside the {GUST_FACTOR_MAX} mph limit: smooth air" + (", just too much of it" if len(speed) >= len(rated) / 2 else "")
        elif hi <= GUST_FACTOR_MAX:
            t += f", near the {GUST_FACTOR_MAX} mph limit"
        else:
            over_h = [h for h, w, _, _ in rated if w["gust"] is not None and w["gust"] - w["mph"] > GUST_FACTOR_MAX]
            t += f", over the {GUST_FACTOR_MAX} mph limit at {', '.join(_hr(h) for h in over_h)}"
        out.append(("Gusts", t + "."))
    return out


def forecast_wrap(day, hours: list):
    """Last evening's call against Bellows, or None when none was logged."""
    try:
        call = json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(f"{day}")
    except Exception:
        return None
    if not call or not call.get("hours"):
        return None
    fc = {int(h): v for h, v in call["hours"].items()}
    pairs = [(fc[h], w) for h, w in hours
             if h in fc and 9 <= h <= 16 and w.get("mph") is not None and fc[h][1] is not None]
    if not pairs:
        return None
    fm = sum(f[1] for f, _ in pairs) / len(pairs)
    om = sum(w["mph"] for _, w in pairs) / len(pairs)
    fg = [f[2] for f, _ in pairs if f[2] is not None]
    og = [w["gust"] for _, w in pairs if w["gust"] is not None]
    fd = _mean_dir([f[0] for f, _ in pairs])
    od = _mean_dir([w["dir"] for _, w in pairs])
    word = (call.get("word") or "").lower()
    t = (f"It said {word}" + (" all day" if word == "not flyable" else "") + ", "
         + (f"{compass(fd)} {fd:03.0f}° " if fd is not None else "") + f"{fm:.0f} mph"
         + (f", gusts {sum(fg) / len(fg):.0f}" if fg else "")
         + f". Bellows came in at about {om:.0f} mph" + (f" with gusts {sum(og) / len(og):.0f}" if og else ""))
    dm = fm - om
    if abs(dm) >= 2:
        t += f", so the forecast ran {abs(dm):.0f} mph {'high' if dm > 0 else 'low'}"
        if fg and og:
            dg = sum(fg) / len(fg) - sum(og) / len(og)
            if abs(dg) >= 2:
                t += f" and {abs(dg):.0f} {'high' if dg > 0 else 'low'} on gusts"
    else:
        t += ", about as forecast"
    t += "."
    if fd is not None and od is not None:
        dd = ((fd - od + 540) % 360) - 180
        if abs(dd) >= 5:
            t += f" It had the direction {abs(dd):.0f}° too far {'east' if dd > 0 else 'north'}."
    return t


PEAK = r"([A-Z][^\s;,.]*)"


def peaks_wrap(texts: list) -> str:
    """'Konahuanui was in cloud all day; Greenwall stayed clear.' from the camera lines."""
    clear, cloud, n = {}, {}, len(texts)
    for t in texts:
        for name in set(re.findall(PEAK + r" is clear", str(t))):
            clear[name] = clear.get(name, 0) + 1
        for name in set(re.findall(PEAK + r"(?: and lower peaks)? (?:is|are) in clouds?", str(t))):
            cloud[name] = cloud.get(name, 0) + 1
    bits = [f"{k} was in cloud all day" for k, v in cloud.items() if v >= 0.9 * n]
    bits += [f"{k} stayed clear" for k, v in clear.items() if v >= 0.9 * n]
    return ("; ".join(bits) + ".") if bits and n >= 3 else ""


def day_wrap(now: datetime, forecast_word: str | None, problems: list) -> str:
    """(the Today tile's body, the day's best word) from WRAP_FROM, else None.
    It replaces the tile, as Kula's day in review does (Sam, 10-26)."""
    import numpy as np
    import thermal as th
    if not WRAP_FROM <= now.hour:
        return None
    said, best = [], None
    hours = _try(bellows_day, now.date(), problems=problems) or []
    if hours:
        best, _ = day_line([(datetime.combine(now.date(), datetime.min.time()).replace(hour=h), rate(w["dir"], w["mph"], w["gust"])[0])
                            for h, w in hours])
        # More of the day (Sam, 11-10: "makapu'u wrapup needs more detail to be
        # interesting"; on the draft: "good as is, add best window").
        said += _try(wind_wrap, hours, problems=problems) or []
        fw = _try(forecast_wrap, now.date(), hours, problems=problems)
        if fw:
            said.append(("Against last evening's forecast", fw))
    p = _wrap_log(f"{now:%Y-%m-%d}")
    chart = ""
    if p is not None:
        # One row per build; the camera's line says what it saw (Sam, 10-29: the
        # wrap "averaged about 2,700 ft" from ceilings while cloud sat on the crest).
        runway = p[p.station == "Kaneohe runway"]
        rows = p.dropna(subset=["camera"]).groupby("m").agg(camera=("camera", "first"),
                                                            bound=("camera_bound_ft", "first"))
        rows["state"] = rows.camera.map(cam_state)
        camera_pts = [[int(m), float(r.bound)] for m, r in rows.iterrows()
                      if r.state == "bound" and r.bound == r.bound]
        # Capped frames at Kāneʻohe's lowest ceilometer layer when it is under
        # the crest (Sam, 11-18: "add it to the chart"), as the page line does;
        # the report at or before the frame, within an hour.
        ceil = _try(ceilometer_day, now.date(), problems=problems) or []
        ceil_pts = []
        for m, r in rows.iterrows():
            if r.state != "capped":
                continue
            got = [ft for cm, ft in ceil if int(m) - 60 <= cm <= int(m)]
            top = re.search(r"at or below about ([\d,]+) ft", str(r.camera))
            top = int(top.group(1).replace(",", "")) if top else None
            if got and (top is None or got[-1] < top):
                ceil_pts.append([int(m), float(got[-1])])
        on_ceil = {m for m, _ in ceil_pts}
        lost = [[int(m), "Crest in cloud" if r.state == "capped" else "Hidden: cloud or rain"]
                for m, r in rows.iterrows() if r.state != "bound" and int(m) not in on_ceil]
        mid = rows[(rows.index >= 660) & (rows.index <= 840)]
        air = runway[(runway.m >= 660) & (runway.m <= 840)].lcl_ft.dropna()
        air_txt = f" Kaneohe's air would condense at about {round(float(air.median()), -2):,.0f} ft." if len(air) else ""
        if len(mid) >= WRAP_CAMERA_MIN:
            share = mid.state.value_counts(normalize=True)
            if share.get("capped", 0) >= 0.5:
                at = [int(x.replace(",", "")) for x in mid.camera.str.extract(r"at or below about ([\d,]+) ft")[0].dropna()]
                cm = [ft for m, ft in ceil_pts if 660 <= m <= 840]
                said.append("Midday cloud sat on the Koʻolau crest" +
                            (f": base about {round(float(np.median(cm)), -2):,.0f} ft by Kāneʻohe's ceilometer." if cm else
                             f": base at or below about {round(float(np.median(at)), -2):,.0f} ft (Kāneʻohe Bay camera)." if at else ".")
                            + air_txt)
            elif share.get("hidden", 0) >= 0.5:
                said.append("Midday the Koʻolau was hidden by cloud or rain." + air_txt)
            else:
                v = sorted(b for m, b in camera_pts)
                if v:
                    lo, hi = v[len(v) // 10], v[min(len(v) - 1, (9 * len(v)) // 10)]
                    rng = (f"{round(lo, -2):,.0f}–{round(hi, -2):,.0f}" if round(lo, -2) != round(hi, -2)
                           else f"{round(lo, -2):,.0f}")
                    cl = (f"Downrange base no higher than about {rng} ft along the ridge, by the Kāneʻohe Bay camera. "
                          + peaks_wrap(list(rows.camera)))
                    la = p[(p.station == "Mokuhano") & (p.m >= 480) & (p.m <= 1050)].lcl_ft.dropna()
                    if len(la):
                        llo, lhi = round(float(la.quantile(0.1)), -2), round(float(la.quantile(0.9)), -2)
                        cl += (f" At launch, Mokuhano's air would condense at about {llo:,.0f}–{lhi:,.0f} ft"
                               + (", well above launch." if llo > 1700 else "."))
                    try:
                        fb = (json.loads(CALLS_LOG.read_text(encoding="utf-8")).get(f"{now:%Y-%m-%d}") or {}).get("base_ft")
                    except Exception:
                        fb = None
                    if fb:
                        cl += f" The forecast said about {fb:,.0f} ft downrange."
                    said.append(("Cloud", cl.strip()))
        ti = runway[(runway.m >= 600) & (runway.m < 840)].ti_c.dropna()
        if len(ti):
            peak = float(ti.median())
            word = th.describe(peak)
            said.append(("Thermals", f"{word} (index {peak:.1f} °C, the Kaneohe runway's air against the RRFS profile, "
                         "10:00–14:00)" + (", as forecast." if forecast_word and forecast_word.lower() == word.lower()
                                           else f"; the forecast said {forecast_word.lower()}." if forecast_word else ".")))
        # (A runway condensation-level line was tried on the chart and dropped,
        # Sam 11-18: "ceilometer jibes with cam pretty well. LCL seems useless"
        # -- trade cumulus arrive from the ocean; the runway's heated air
        # swings by the hour and in 400 ft steps from whole-degree reports.)
        if camera_pts or lost or ceil_pts:
            # Every ceilometer report on the chart, at its own time (Sam, 11-18:
            # "show all ceilometer points on the chart"); the matched ones still
            # drive the midday line and leave the amber row.
            all_ceil = [[m, float(ft)] for m, ft in ceil if WRAP_SPAN[0] <= m <= WRAP_SPAN[1]]
            chart = wrap_chart(camera_pts, lost, all_ceil)
    if not said and not chart:
        return None
    return "".join(f'<p class="summary"><strong>{esc(s[0])}.</strong> {esc(s[1])}</p>' if isinstance(s, tuple)
                   else f'<p class="summary">{esc(s)}</p>' for s in said) + chart, best


def _try(fn, *a, problems: list):
    try:
        return fn(*a)
    except Exception as e:
        problems.append(f"{fn.__name__}: {type(e).__name__}: {e}")
        return None


def write(now: datetime) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    problems: list = []
    grid = _try(grid_hours, problems=problems) or {}
    got = _try(bellows_now, now, problems=problems)
    problems += BELLOWS_PROBLEMS
    obs, obs_t = got if got else (None, None)
    k = _try(kaneohe, problems=problems)
    air = _try(rrfs, problems=problems)
    surf = _try(surface_hours, problems=problems) or {}
    hour_now = now.replace(minute=0, second=0, microsecond=0)

    # --- Today: the ridge now
    if obs:
        w, src = obs, f'Bellows, {obs["at"]:%H:%M}' + (" (via NOAA HADS)" if obs.get("via") == "HADS" else "")
    elif grid.get(hour_now):
        w = grid[hour_now]
        # Say what actually failed: Bellows itself, or only the feeds this update.
        src = ("NWS forecast for this hour: no Bellows reading came through this update"
               if obs_t and now - obs_t <= timedelta(hours=6) or BELLOWS_PROBLEMS else
               "NWS forecast for this hour: Bellows not reporting" + (f" since {obs_t:%d %b %H:%M}" if obs_t else ""))
    else:
        w, src = None, "No wind available"
    word = rate(w["dir"], w["mph"], w["gust"])[0] if w else "Unknown"
    # Night by the sun at launch, not the clock (Sam, 10-26: "Use local sunset"):
    # below -0.833 deg is sunset with refraction and the sun's half-width.
    import sampler
    night = sampler.solar_elevation(now.astimezone(timezone.utc), 21.3204, -157.6788) < -0.833
    today_chip = chip(word) if w and not night else ""
    wind_html = (f'<span class="num">{esc(wind_text(w))}</span><div class="sub">{esc(src)}</div>') if w else "Unavailable"
    bowl = bowl_note(w["dir"], word) if w and not night else ""
    if bowl:
        wind_html += f'<div class="alert">{esc(bowl)}</div>'
    dir_html = esc(return_note(w["dir"])) if w and w.get("dir") is not None else ""

    # Kāneʻohe's ceilometer, lowest layer, for the number under the camera line
    # and as the number when there is no camera (Sam, 11-18: "ceilometer jibes
    # with cam pretty well. LCL seems useless" -> "switch both to the
    # ceilometer"). Trade cumulus come in off the ocean; the runway's heated
    # air swung 1,850-2,750 ft against a ceilometer steady at 2,500-2,900.
    # (Earlier: the runway LCL led, 10-25..11-18; Heʻeia's shore air dropped
    # 10-25; Moku o Loʻe's borrowed dew point dropped 10-29.)
    lows = sorted((c for c in (k or {}).get("clouds") or [] if c.get("base") is not None), key=lambda c: c["base"])
    low = lows[0] if lows else None
    clear_sky = bool(k) and not low and (k.get("cover") or "").startswith(("CLR", "SKC"))
    cover = {"FEW": "few", "SCT": "scattered", "BKN": "broken", "OVC": "overcast"}
    ceil_txt = (f'Kāneʻohe ceilometer: lowest layer {cover.get(low["cover"], low["cover"].lower())} {low["base"]:,} ft ({k["at"]:%H:%M}).'
                if low else f'Kāneʻohe ceilometer: clear below 12,000 ft ({k["at"]:%H:%M}).' if clear_sky else "")
    # Daylight only: from ~17:15 the low sun turns cloud and sky golden and the
    # colour test breaks (10-25: 5,200-8,400 ft at sunset); early frames have
    # the same trouble. Outside CAMERA_HOURS the ceilometer stands alone.
    in_hours = CAMERA_HOURS[0] <= f"{now:%H:%M}" <= CAMERA_HOURS[1]
    cam = _try(crest_camera, now, problems=problems) if in_hours else None
    cam_line = cam_text(cam, low["base"] if low else None, clear_sky) if cam else ""
    if cam:
        problems += [f"camera outlier left out: {n} {cam['segments'][n]['base_ft']:,.0f} ft"
                     for n in drop_outliers(cam) if n != "Pali gap"]
        if 8 <= now.hour <= 17:
            _try(log_gap, now, cam, problems=problems)
    if cam_line:
        base_html = (f'{esc(cam_line)}'
                     f'<div class="sub">Kāneʻohe Bay camera, looking at the Koʻolau, the last 30 minutes to {cam["at"]:%H:%M}.'
                     + (f" {esc(ceil_txt)}" if ceil_txt else "") + "</div>")
    elif low and low["base"] < BASE_FLOOR_FT:
        base_html = f'<strong>Low</strong><div class="sub">{esc(ceil_txt)} Under launch height.</div>'
    elif low:
        ft = low["base"]
        if ft < CREST_LOW_FT:
            cap = f"below the crest behind Waimānalo ({CREST_LOW_FT:,}–{CREST_HIGH_FT:,} ft): cloud on the Koʻolau likely"
        elif ft < CREST_HIGH_FT:
            cap = "cloud likely on the higher crest downrange"
        else:
            cap = "above the crest downrange"
        base_html = f'<span class="num">About {ft:,} ft</span>, {esc(cap)}<div class="sub">{esc(ceil_txt)}</div>'
    elif clear_sky:
        base_html = f'<span class="num">Clear</span> over Kāneʻohe<div class="sub">{esc(ceil_txt)}</div>'
    else:
        base_html = "Unavailable"

    lb = _try(launch_base, now, problems=problems)
    if lb is None:
        launch_html = "Unavailable"
    elif lb[0] < LAUNCH_FT:
        launch_html = (f'<strong>Below launch</strong> (about {lb[0]:,} ft)'
                       f'<div class="sub">Condensation level of the air at {esc(lb[1])}, {lb[2]:%H:%M}.</div>')
    else:
        launch_html = (f'<span class="num">About {lb[0]:,} ft</span>'
                       f'<div class="sub">Condensation level of the air at {esc(lb[1])}, {lb[2]:%H:%M}.</div>')

    today_air = _try(air_day, air, surf, now.date(), problems=problems) if air else None
    if today_air:
        therm_html = (f'Probably <strong>{esc(today_air["word"].lower())}</strong> (forecast)'
                      f'<div class="sub">RRFS at Kaneohe, run {air["run"]:%d %H}Z: thermal index '
                      f'{today_air["ti"]:.1f} °C, 10:00–14:00 (surface air: Open-Meteo at Kaneohe); '
                      + (f'useable lift to about {round(today_air["usable_ft"], -2):,.0f} ft. '
                         if today_air["usable_ft"] > RELEASE_FT + 300 else "no useable lift. ")
                      + 'Useful, not critical, at Makapuʻu.</div>')
        inv_html = f'{esc(inv_text(today_air["inv"]))}<div class="sub">RRFS at Kaneohe, 14:00: the trade lid</div>'
    else:
        therm_html = inv_html = "Unavailable"

    # No "On the ridge" row (Sam, 10-31: "the badge is sufficient"): the rating
    # is the Today chip; its occasional thermal note sits under Wind.
    note = thermal_day(word, today_air["word"] if today_air else None) if w else ""
    if note:
        wind_html += f'<div class="alert">{esc(note)}</div>'
    if not night and now.hour < 15:
        today_rows = [(t, v) for t, v in (grid or {}).items() if t.date() == now.date()]
        bnote = best_note(_try(cold_air, air, now.date(), problems=problems), fly_hours(today_rows), now.date())
        if bnote:
            wind_html += f'<div class="alert">{esc(bnote)}</div>'


    # --- Forecast: tomorrow, then the week
    _try(log_rrfs, now, air, grid, problems=problems)
    tom = now.date() + timedelta(days=1)
    trows = [(t, grid[t]) for t in sorted(grid) if t.date() == tom and t.hour in DAY_HOURS]
    tword, tline = day_line([(t, rate(v["dir"], v["mph"], v["gust"])[0]) for t, v in trows]) if trows else ("", "")
    noon = grid.get(datetime.combine(tom, datetime.min.time()).replace(hour=12, tzinfo=HST))
    ta = _try(air_day, air, surf, tom, problems=problems) if air else None
    aloft = ""
    if ta:
        aloft = ((f' Downrange base low (under launch)' if ta["base_ft"] < BASE_FLOOR_FT else
                  f' Downrange base about {ta["base_ft"]:,} ft (Open-Meteo surface air)') if ta["base_ft"] is not None else " ") +                 f', thermals {ta["word"].lower()}, inversion {inv_text(ta["inv"])[0].lower() + inv_text(ta["inv"])[1:]} (RRFS).'
    if trows and now.hour < 18:
        _try(log_call, now, tom, trows, tword, ta["base_ft"] if ta else None, problems=problems)
    tnote = thermal_day(tword, ta["word"] if ta else None)
    tline = f"{tline} {tnote}" if tnote else tline
    tbest = best_note(_try(cold_air, air, tom, problems=problems), fly_hours(trows), tom)
    tline = f"{tline} {tbest}" if tbest else tline
    outlook = _try(front_outlook, now, grid, air, problems=problems) or ""
    tom_html = (f'<p class="summary">{esc(tline)} Midday: {esc(wind_text(noon))}. '
                f'{esc(return_note(noon["dir"]) if noon and noon.get("dir") is not None else "")}'
                f'{esc(aloft)}</p>'
                + (f'<p class="summary"><strong>Outlook.</strong> {esc(outlook)}</p>' if outlook else "")
                + hour_table(trows)) if trows else "<p>No forecast available.</p>"

    import nwsalerts                                            # NWS alerts for launch's area (Sam, 10-27)
    alerts = _try(nwsalerts.line_html, 21.3204, -157.6788, problems=problems) or ""
    icons = _try(nwsalerts.day_icons, "makapuu", problems=problems) or {}   # every day
    week = ""
    wk_front = (_try(front_day, grid, now, problems=problems) or (None, None))[0]
    for k_day in range(1, 7):
        d = now.date() + timedelta(days=k_day)
        rows = [(t, grid[t]) for t in sorted(grid) if t.date() == d and t.hour in DAY_HOURS]
        if not rows:
            continue
        bw, line = day_line([(t, rate(v["dir"], v["mph"], v["gust"])[0]) for t, v in rows])
        mid = grid.get(datetime.combine(d, datetime.min.time()).replace(hour=12, tzinfo=HST))
        da = _try(air_day, air, surf, d, problems=problems) if air else None
        dnote = thermal_day(bw, da["word"] if da else None)
        line = f"{line} {dnote}" if dnote else line
        # The front in the week too (Sam, 11-24: '"Week" should also be adjusted').
        if wk_front and d == wk_front:
            line += " Front day."
        elif wk_front and d == wk_front + timedelta(days=1):
            line += " Day after the front."
        wb = best_note(_try(cold_air, air, d, problems=problems), fly_hours(rows), d) if air else ""
        if wb:
            line += " Possible best day: cold air low down."
        # Phone width (Sam, 10-25: "the Week requires side scroll"): compact
        # midday wind, the hours on their own full-width line under the day.
        aloft_d = ""
        if da:
            b = base_label(da["base_ft"])
            aloft_d = (f" Base {'low' if b == 'Low' else b + ' ft'}" if da["base_ft"] is not None else "") +                       f"{',' if da['base_ft'] is not None else ''} thermals {da['word'].lower()}."
        week += (f'<tr class="wk"><td>{d:%a %d}</td><td class="n">{esc(short_wind(mid))}</td><td>{chip(bw)}</td>'
                 f'<td class="wx" rowspan="2">{nwsalerts.icon_html(icons.get(d), 46)}</td></tr>'
                 f'<tr class="wkh"><td colspan="3">{esc(line + aloft_d)}</td></tr>')

    summary = (f"Now: {word.lower() if w else 'no wind reading'}"
               + (f", {wind_text(w)}" if w else "") + (" (forecast, Bellows out)." if w and not obs else ".")
               + (f" Tomorrow: {tline}" if tline else ""))

    _try(log_parcels, now, k, air, cam, problems=problems)      # before the page, so its problems show
    problems += [f"parcel {p}" for p in PARCEL_PROBLEMS]
    wrap = _try(day_wrap, now, today_air["word"] if today_air else None, problems, problems=problems)
    if not wrap and not night:
        alerts += nwsalerts.today_html(icons.get(now.date()))
    fc = {t.hour: v for t, v in grid.items() if t.date() == now.date() and t.hour in DAY_HOURS}
    ob = dict(_try(bellows_day, now.date(), problems=problems) or [])
    barbs = barb_chart(fc, ob) if fc or ob else ""
    # Full width under Today and Tomorrow (Sam, 10-31: "the wind barbs are not full width").
    barbs = (f'<section class="block" aria-labelledby="t-wind"><h2 id="t-wind">Wind by the hour</h2>{barbs}</section>'
             if barbs else "")
    if wrap:
        today_body, kind, today_title = wrap[0], "The day in review", f"Today · {now:%a %d %b}"
        today_chip = chip(wrap[1]) if wrap[1] else ""
    else:
        today_body = f"""<dl>
        <dt>Wind</dt><dd>{wind_html}</dd>
        <dt>Cloudbase at launch</dt><dd>{launch_html}</dd>
        <dt>Cloudbase at Kāneʻohe</dt><dd>{base_html + (f'<div class="downret">{dir_html}</div>' if dir_html else "")}</dd>
        <dt>Thermals</dt><dd>{therm_html}</dd>
        <dt>Inversion</dt><dd>{inv_html}</dd>
      </dl>"""
        kind, today_title = f"Now · {now:%H:%M} HST", "Today"
    raw = (HERE / "template.html").read_text(encoding="utf-8")
    style = "".join("<style>" + part.split("</style>")[0] + "</style>" for part in raw.split("<style>")[1:])
    built = f"{now:%Y-%m-%dT%H:%M}"
    camera = _try(save_camera, problems=problems)
    page = PAGE.format(cover=camera or "", style=style, updated=f"{now:%a %d %b %Y · %H:%M} HST", webcam=WEBCAM, webcam_launch=WEBCAM_LAUNCH,
                       kind=kind, chip=today_chip, today_title=today_title, today_body=today_body,
                       tom_title=f"Tomorrow · {tom:%a %d %b}",
                       tom_chip=(chip(tword) if tword else "") + nwsalerts.icon_html(icons.get(tom)), tomorrow=tom_html, barbs=barbs, week=week, built=built, alerts=alerts,
                       diag=esc("; ".join(problems) or "none").replace("--", "-"))
    # IBM Plex has no ʻokina (U+02BB); its fallback glyph stands apart from the
    # letters, so the visible text uses the left quote instead.
    page = page.replace("ʻ", "&#8216;")
    (OUT / "index.html").write_text(page, encoding="utf-8")
    _try(write_station_map, now, k, problems=problems)
    _try(write_details, now, problems=problems)
    (OUT / "details.html").write_text(details_page(now, built), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({
        "site": "Makapuu", "title": "Makapu‘u Today", "page": "kula-today/makapuu/", "built": built,
        "updated": f"{now:%a %d %b %Y · %H:%M} HST", "kind": kind,
        "chip": {"class": RATING_CLASS.get(word, "fair"), "word": word} if w and not night else None,
        "summary": summary, "limited": not obs, "camera": camera,
        "alerts": list(nwsalerts.LAST_TEXTS)}), encoding="utf-8")


# ---------------------------------------------------------------- Details page
# Like Kula's (Sam, 2026-10-25: "detail page for Makapuu"): the thermal
# conditions section -- the same page code as Kula Details, fed by this site's
# details.json -- and a station map. RRFS and GFS at Kaneohe (phng), and the
# Lihue balloon, which Weather Guesser uses for Oʻahu sites. The viewer picks
# the temperature; the dew point is Kaneohe's: measured for hours gone,
# Open-Meteo's forecast for hours ahead.
DETAILS_HOURS = range(8, 17)
DETAILS_MAX_AGE = timedelta(minutes=60)
LIHUE_RAOB = ("https://weather.uwyo.edu/wsgi/sounding?datetime={t:%Y-%m-%d %H}:00:00"
              "&id=91165&type=TEXT:CSV&src=BUFR")
# The map's stations: (feed, id, name, lat, lon, elev ft). The NWS mesonet
# ones (Bellows and the HECO stations) are frozen since 2026-10-22.
MAP_STATIONS = [("bellows", "BELH1", "Bellows", 21.3667, -157.7167, 39),
                ("nws", "065HE", "HECO Mokuhano", 21.2963, -157.66798, 60),
                ("nws", "067HE", "HECO Nonokio", 21.33861, -157.71167, 42),
                ("nws", "134HE", "HECO Kuluanui Rd", 21.30071, -157.70012, 580),
                ("metar", "PHNG", "Kaneohe (PHNG)", 21.45389, -157.76556, 16),
                ("moku", "1612480", "Moku o Loʻe", 21.4331, -157.79, 5),
                ("hads-air", "HRRH1", "Heʻeia NERR", 21.4314, -157.8153, 0),
                ("hcdp", "0531", "Kaluanui Ridge", 21.30491, -157.70302, 784),
                ("hcdp", "0533", "Maunawili", 21.36827, -157.76272, 46)]


def _levels(prof, top_ft=20000) -> list:
    p = prof[prof.height_ft <= top_ft].sort_values("height_ft")
    return [[round(float(r.height_ft)), round(float(r.pres), 1), round(float(r.temp_c), 2), round(float(r.dewpoint_c), 2),
             None if r.wind_dir != r.wind_dir else round(float(r.wind_dir)),
             None if r.wind_kt != r.wind_kt else round(float(r.wind_kt))]
            for r in p.itertuples() if r.dewpoint_c > -100]


def lihue_raob(now: datetime):
    """The newest 00Z Lihue ascent, every 100 ft: (UTC time, levels)."""
    from io import StringIO
    import numpy as np
    import pandas as pd
    day = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for back in range(3):
        t = day - timedelta(days=back)
        r = requests.get(LIHUE_RAOB.format(t=t), timeout=60)
        if r.status_code != 200 or not r.text.startswith("time,"):
            continue
        d = pd.read_csv(StringIO(r.text), skipinitialspace=True)
        d.columns = ["time", "lon", "lat", "pres", "z_m", "temp_c", "dewpoint_c", "ice", "rh", "rhi",
                     "w", "wind_dir", "wind_ms"][:len(d.columns)]
        d = d.dropna(subset=["z_m", "temp_c", "dewpoint_c"]).sort_values("z_m").drop_duplicates("z_m")
        if len(d) < 50:
            continue
        z = d.z_m.to_numpy() * 3.28084
        hts = np.arange(0, min(20000, z.max()) + 1, 100.0)
        idx = np.clip(np.searchsorted(z, hts), 0, len(z) - 1)
        prof = pd.DataFrame({"height_ft": hts,
                             **{c: np.interp(hts, z, d[c].to_numpy()) for c in ("pres", "temp_c", "dewpoint_c")},
                             "wind_dir": d.wind_dir.to_numpy()[idx], "wind_kt": d.wind_ms.to_numpy()[idx] * 1.94384})
        return t, _levels(prof)
    return None, []


def ceilometer_day(day) -> list:
    """Kāneʻohe's lowest ceilometer layer through a day: [(minute, ft)], any cover."""
    rows = requests.get(METAR.replace("hours=3", "hours=30"), timeout=30).json()
    out = []
    for m in rows:
        t = datetime.fromtimestamp(m["obsTime"], timezone.utc).astimezone(HST)
        bases = [c["base"] for c in m.get("clouds") or [] if c.get("base") is not None]
        if t.date() == day and bases:
            out.append((t.hour * 60 + t.minute, min(bases)))
    return sorted(out)


def metar_hours(hours: int = 40) -> dict:
    """Kaneohe's measured air by HST hour: {hour: (T F, Td F)}, hourly means."""
    rows = requests.get(METAR.replace("hours=3", f"hours={hours}"), timeout=30).json()
    out: dict = {}
    for m in rows:
        if m.get("temp") is None or m.get("dewp") is None:
            continue
        t = datetime.fromtimestamp(m["obsTime"], timezone.utc).astimezone(HST)
        out.setdefault(t.replace(minute=0, second=0, microsecond=0), []).append(
            (m["temp"] * 9 / 5 + 32, m["dewp"] * 9 / 5 + 32))
    return {k: (sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)) for k, v in out.items()}


def write_details(now: datetime) -> None:
    import pandas as pd
    import sounding as sd
    import thermal as th
    f = OUT / "details.json"
    try:
        old = json.loads(f.read_text(encoding="utf-8"))
        gaps = any("temp_f" not in v for k, v in old["surface"].items() if k >= f"{now:%Y-%m-%dT%H}")
        if now - datetime.fromisoformat(old["made"]) < DETAILS_MAX_AGE and not gaps:
            return                                       # fresh and complete; a gap refetches next build
    except Exception:
        pass
    days = [now.date(), now.date() + timedelta(days=1)]
    wanted = [datetime.combine(d, datetime.min.time()).replace(hour=h, tzinfo=HST) for d in days for h in DETAILS_HOURS]
    out = {"made": now.isoformat(), "release_ft": RELEASE_FT, "launch_ft": LAUNCH_FT, "top_ft": 18000,
           "chart_top": 10000, "surface_label": "Kaneohe", "raob_label": "Lihue balloon",
           "bands": [[None if lim == float("-inf") else lim, w] for lim, w in th.TI_BANDS],
           "sources": {}, "surface": {}}
    for model in ("RRFS", "GFS"):
        try:
            path = sd.fetch(model, station="phng")
            got = sd.profiles(path, model)
        except Exception:
            continue
        hours = {}
        for w in wanted:
            t = pd.Timestamp(w).tz_convert("UTC")
            near = min(got, key=lambda k: abs((k - t).total_seconds()))
            if abs((near - t).total_seconds()) <= 5400:
                hours[f"{w:%Y-%m-%dT%H}"] = _levels(got[near])
        out["sources"][model] = {"run": f"{sd.run_time(path):%Y-%m-%d %H}Z", "where": "Kaneohe (PHNG) BUFKIT",
                                 "hours": hours}
    try:
        t, lv = lihue_raob(now)
        if lv:
            out["sources"]["RAOB"] = {"run": f"{t:%Y-%m-%d %H}Z", "where": "Lihue (LIH) balloon, 91165", "levels": lv}
    except Exception:
        pass
    try:
        meas = metar_hours()
    except Exception:
        meas = {}
    meas_from = {h: "Kaneohe, measured" for h in meas}
    try:
        fc = surface_hours()
    except Exception:
        fc = {}
    for w in wanted:
        row = {}
        if w + timedelta(hours=1) <= now and w in meas:
            row = {"temp_f": round(meas[w][0], 1), "dew_f": round(meas[w][1], 1), "from": meas_from[w]}
        elif w in fc:
            row = {"temp_f": round(fc[w][0], 1), "dew_f": round(fc[w][1], 1), "from": "Kaneohe forecast (Open-Meteo)"}
        y = w - timedelta(days=1)
        if w.date() == now.date() and y in meas:
            row["yesterday_f"] = round(meas[y][0], 1)
        out["surface"][f"{w:%Y-%m-%dT%H}"] = row
    f.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


def _lcl_ft(t_f, td_f) -> float:
    return round((t_f - td_f) / 1.8 * 125 * 3.28084, -1)


# Which surface air makes the right parcel? (Sam, 10-25: Kaneohe "is in the
# middle of a runway"; Moku o Loʻe "probably cooler than thermal sources at the
# base of the ridge"; "HRRH1 may be a good station for temps as well. 078HI,
# 067HE as well".) Each daytime build logs every candidate's air, and the base
# and thermal index it gives through the Kaneohe RRFS sounding, beside the
# camera's reading -- docs/makapuu_parcels.csv -- to be scored against the
# camera and Sam's calls. Nonokio (067HE) and Mokuhano (065HE) from the NWS feed.
PARCEL_LOG = HERE / "docs" / "makapuu_parcels.csv"
PARCEL_PROBLEMS: list = []              # why a candidate's air was missing, into the page's problems


def _parcel_candidates(now: datetime, k: dict | None) -> dict:
    """{name: (T F, Td F or None, time)}"""
    out = {}
    if k and k.get("t_c") is not None:
        out["Kaneohe runway"] = (k["t_c"] * 1.8 + 32, k["td_c"] * 1.8 + 32 if k.get("td_c") is not None else None, k["at"])
    try:
        got = hads_air("HRRH1")
        if got:
            t, tf, rh = got[-1]
            out["Heeia"] = (tf, dew_f(tf, rh), t)
    except Exception as e:
        PARCEL_PROBLEMS.append(f"{type(e).__name__}: {str(e)[:60]}")
    try:
        h = _hcdp_latest(now)
        if "0533" in h:
            t, v = h["0533"]
            if "Tair_1_Avg" in v and 0 < v.get("RH_1_Avg", 0) <= 100:
                tf = v["Tair_1_Avg"] * 1.8 + 32
                out["Maunawili"] = (tf, dew_f(tf, v["RH_1_Avg"]), t)
    except Exception as e:
        PARCEL_PROBLEMS.append(f"{type(e).__name__}: {str(e)[:60]}")
    # HECO Mokuhano at Makapuʻu Point too (Sam, 10-29: "Nonokio and Mokuhano
    # seem effective for launch" -- for the base).
    for sid, name in (("067HE", "Nonokio"), ("065HE", "Mokuhano")):
        try:
            p = requests.get(f"https://api.weather.gov/stations/{sid}/observations/latest", headers=HEAD,
                             timeout=30).json()["properties"]
            t = datetime.fromisoformat(p["timestamp"]).astimezone(HST)
            if now - t <= OBS_MAX_AGE and p["temperature"]["value"] is not None:
                tf = p["temperature"]["value"] * 1.8 + 32
                td = None if p["dewpoint"]["value"] is None else p["dewpoint"]["value"] * 1.8 + 32
                out[name] = (tf, td, t)
        except Exception as e:
            PARCEL_PROBLEMS.append(f"{name}: {type(e).__name__}: {str(e)[:60]}")
    try:
        mk = moku_temp(now)
        if mk:
            out["Moku o Loe"] = (mk[0] * 1.8 + 32, None, mk[1])
    except Exception as e:
        PARCEL_PROBLEMS.append(f"{type(e).__name__}: {str(e)[:60]}")
    return out


def log_parcels(now: datetime, k: dict | None, air: dict | None, cam: dict | None) -> None:
    import csv
    import thermal as th
    if not 8 <= now.hour <= 17:
        return
    cands = _parcel_candidates(now, k)
    prof = _profile(air, now.replace(minute=0, second=0, microsecond=0)) if air else None
    new = not PARCEL_LOG.exists()
    with open(PARCEL_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "time", "station", "obs_time", "temp_f", "dew_f", "dew_from", "lcl_ft", "ti_c", "word",
                        "camera", "camera_bound_ft"])
        cam_txt = cam_text(cam) if cam else ""
        bound = cam.get("base_ft") if cam else None
        for name, (tf, td, t) in cands.items():
            if td is None:                         # Moku o Loʻe: no humidity, temperature only
                w.writerow([f"{now:%Y-%m-%d}", f"{now:%H:%M}", name, f"{t:%H:%M}", round(tf, 1), "", "",
                            "", "", "", cam_txt, bound])
                continue
            dew_from = "own"
            lcl = round((tf - td) / 1.8 * 125 * 3.28084, -1)
            ti = word = ""
            if prof is not None:
                c = th.parcel_curve(tf, td, RELEASE_FT, prof, top_ft=12000)
                top = th.thermal_top(c, RELEASE_FT)
                peak = float(c[c.height_ft <= top].ti_c.min())
                ti, word = round(peak, 2), th.describe(peak)
            w.writerow([f"{now:%Y-%m-%d}", f"{now:%H:%M}", name, f"{t:%H:%M}", round(tf, 1), round(td, 1), dew_from,
                        lcl, ti, word, cam_txt, bound])


def _hcdp_latest(now: datetime) -> dict:
    """{station id: (time, {variable: value})} for the map's Mesonet stations."""
    import mesonet
    got = mesonet.get("/mesonet/db/measurements", location="hawaii", station_ids="0531,0533",
                      var_ids="Tair_1_Avg,RH_1_Avg,WS_1_Avg,WS_1_Max,WDrs_1_Avg",
                      start_date=(now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S-10:00"),
                      row_mode="json", limit=5000)
    by: dict = {}
    for r in got:
        if r.get("value") is None:
            continue
        t = datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")).astimezone(HST)
        by.setdefault(r["station_id"], {}).setdefault(t, {})[r["variable"]] = float(r["value"])
    return {sid: (max(v), v[max(v)]) for sid, v in by.items()}


def write_station_map(now: datetime, k: dict | None) -> None:
    import math
    try:
        hcdp = _hcdp_latest(now)
    except Exception:
        hcdp = {}
    try:
        metar = max(requests.get(METAR, timeout=30).json(), key=lambda r: r["obsTime"])
    except Exception:
        metar = None

    def air(row, tf, df, t):
        row.update(temp_f=round(tf, 1), dew_f=round(df, 1), lcl_ft=_lcl_ft(tf, df) + row["elev_ft"],   # above sea level
                   air_at=f"{t:%H:%M}")

    rows = []
    for feed, sid, name, lat, lon, elev in MAP_STATIONS:
        row = {"name": name, "lat": lat, "lon": lon, "elev_ft": elev, "dir": None, "mph": None, "at": None}
        try:
            if feed == "nws":
                p = requests.get(f"https://api.weather.gov/stations/{sid}/observations/latest",
                                 headers=HEAD, timeout=30).json()["properties"]
                t = datetime.fromisoformat(p["timestamp"]).astimezone(HST)
                v = lambda key: p[key]["value"]
                if now - t > OBS_MAX_AGE:
                    row["last"] = f"{t:%d %b %H:%M}"
                else:
                    if v("windSpeed") is not None:
                        row.update(dir=v("windDirection"), mph=round(v("windSpeed") * 0.621371), at=f"{t:%H:%M}")
                        if v("windGust") is not None:
                            row["gust"] = round(v("windGust") * 0.621371)
                    if v("temperature") is not None and v("dewpoint") is not None:
                        air(row, v("temperature") * 1.8 + 32, v("dewpoint") * 1.8 + 32, t)
            elif feed == "bellows":
                b, last = bellows_now(now)
                if b:
                    row.update(dir=None if b["dir"] is None else round(b["dir"]), mph=round(b["mph"]), at=f'{b["at"]:%H:%M}')
                    if b.get("gust") is not None:
                        row["gust"] = round(b["gust"])
                    if b.get("temp_f") is not None:
                        row["temp_f_only"] = round(b["temp_f"], 1)
                elif last:
                    row["last"] = f"{last:%d %b %H:%M}"
            elif feed == "hads-air":
                got = hads_air(sid)
                if got:
                    t, tf, rh = got[-1]
                    air(row, tf, dew_f(tf, rh), t)
                    row["no_wind"] = True
            elif feed == "metar" and metar:
                t = datetime.fromtimestamp(metar["obsTime"], timezone.utc).astimezone(HST)
                if metar.get("wspd") is not None:
                    row.update(dir=None if metar.get("wdir") in (None, "VRB") else metar["wdir"],
                               mph=round(metar["wspd"] * 1.15078), at=f"{t:%H:%M}")
                if metar.get("wgst"):
                    row["gust"] = round(metar["wgst"] * 1.15078)
                if metar.get("temp") is not None and metar.get("dewp") is not None:
                    air(row, metar["temp"] * 1.8 + 32, metar["dewp"] * 1.8 + 32, t)
            elif feed == "moku":
                # NOAA's tide gauge (Sam, 10-29: "It does not appear on the map at all"):
                # wind and air temperature. No humidity, so no dew point (Sam, 10-29: drop it).
                w = requests.get(COOPS_MOKU.replace("air_temperature", "wind"), timeout=30).json()["data"][-1]
                t = datetime.strptime(w["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(HST)
                if now - t <= OBS_MAX_AGE and w.get("s") not in (None, ""):
                    row.update(dir=round(float(w["d"])), mph=round(float(w["s"]) * 2.23694), at=f"{t:%H:%M}")
                    if w.get("g") not in (None, ""):
                        row["gust"] = round(float(w["g"]) * 2.23694)
                mk = moku_temp(now)
                if mk:
                    row["temp_f_only"] = round(mk[0] * 1.8 + 32, 1)
            elif feed == "hcdp" and sid in hcdp:
                t, v = hcdp[sid]
                if "WS_1_Avg" in v:
                    row.update(dir=None if "WDrs_1_Avg" not in v else round(v["WDrs_1_Avg"] % 360),
                               mph=round(v["WS_1_Avg"] * 2.23694), at=f"{t:%H:%M}")
                    if "WS_1_Max" in v:
                        row["gust"] = round(v["WS_1_Max"] * 2.23694)
                if "Tair_1_Avg" in v and 0 < v.get("RH_1_Avg", 0) <= 100:
                    tc, rh = v["Tair_1_Avg"], v["RH_1_Avg"]
                    g = math.log(rh / 100) + 17.625 * tc / (243.04 + tc)
                    dc = 243.04 * g / (17.625 - g)
                    air(row, tc * 1.8 + 32, dc * 1.8 + 32, t)
        except Exception:
            pass
        if row.get("temp_f") is not None:
            a, b = (row["temp_f"] - 32) / 1.8, (row["dew_f"] - 32) / 1.8
            row["rh"] = round(100 * math.exp(17.625 * b / (243.04 + b) - 17.625 * a / (243.04 + a)))
        rows.append(row)
    (OUT / "stations.json").write_text(json.dumps({"built": f"{now:%Y-%m-%dT%H:%M}", "stations": rows}),
                                       encoding="utf-8")


def details_page(now: datetime, built: str) -> str:
    raw = (HERE / "template.html").read_text(encoding="utf-8")
    style = "".join("<style>" + part.split("</style>")[0] + "</style>" for part in raw.split("<style>")[1:])
    kd = (HERE / "details_template.html").read_text(encoding="utf-8")
    a = kd.index('  <section class="block" aria-labelledby="t-thermal">')
    b = kd.index('  <section class="block" aria-labelledby="t-ladder">')
    intro = ("<p>The air over Makapuʻu from a forecast sounding at Kaneohe or the Lihue balloon, with a parcel "
             "of Kaneohe's surface air lifted dry through it: the arithmetic behind the Thermals row on the main "
             "page. Pick the source and hour, then dial in the temperature you expect. The dew point is not a "
             "choice: Kaneohe measured for hours already gone, its forecast for hours ahead.</p>")
    thermal = re.sub(r"<p>The air above Kula.*?</p>", lambda m: intro, kd[a:b], count=1, flags=re.S)
    thermal = thermal.replace('<span id="raoblbl">Hilo balloon</span>', '<span id="raoblbl">Lihue balloon</span>')
    page = (HERE / "makapuu_details.html").read_text(encoding="utf-8").replace("{style}", style).replace("{updated}", f"{now:%a %d %b %Y · %H:%M} HST") \
        .replace("<!--THERMAL-->", thermal)
    return page.replace("ʻ", "&#8216;")



PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta http-equiv="refresh" content="900">
<title>Makapuʻu Today</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
{style}
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>.back {{ color: var(--sky); text-decoration: none; font: 600 .95rem var(--display); }} .downret {{ margin-top: 6px; }}
tr.wk td {{ border-bottom: 0; padding-bottom: 2px; }} tr.wkh td {{ white-space: normal; color: var(--muted); font-size: .84rem; padding-top: 0; }}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><a class="homebtn" href="/">&larr; Home</a><div class="tag">Makapu&#8216;u soaring briefing</div><h1>Makapu&#8216;u Today</h1></div>
    <div class="date">Updated {updated}</div>
  </header>
  <div>
    <div class="cam"><iframe src="{webcam}" title="Kāneʻohe Bay webcam, live, looking southeast down the Koʻolau toward Makapuʻu" onload="setTimeout(function(){{var c=document.getElementById('camcover');if(c){{c.style.opacity=0;setTimeout(function(){{c.remove()}},700)}}}},3500)"></iframe><img id="camcover" src="{cover}" alt="" onerror="this.remove()"></div>
    <div class="camcap">Kāneʻohe Bay webcam, live, looking southeast down the Koʻolau to Makapuʻu. FAA WeatherCam. <a href="{webcam}" target="_blank" rel="noopener">Open full size</a> · <a href="{webcam_launch}" target="_blank" rel="noopener">Makapuʻu camera, at the point</a></div>
  </div>
  <div class="cols">
    <section class="panel today" aria-labelledby="t-today">
      <div class="kind">{kind}</div>
      <div class="head"><h2 id="t-today">{today_title}</h2>{chip}</div>
      {alerts}
      {today_body}
    </section>
    <section class="panel tomorrow" aria-labelledby="t-tomorrow">
      <div class="kind">Forecast</div>
      <div class="head"><h2 id="t-tomorrow">{tom_title}</h2>{tom_chip}</div>
      {tomorrow}
    </section>
  </div>
  {barbs}
  <section class="block" aria-labelledby="t-week">
    <h2 id="t-week">The week</h2>
    <div class="tablewrap"><table>
      <thead><tr><th>Day</th><th class="n">Midday, mph</th><th>Best</th><th></th></tr></thead>
      <tbody>{week}</tbody>
    </table></div>
    <p>Rated hour by hour, 08:00–19:00, from the NWS forecast grid at Makapuʻu: wind from 0–70° only (east of 070° turbulence off Rabbit Island reaches launch), speed and gusts against the site's limits, under 10 mph is a run-off launch. Downrange base and thermals from the RRFS sounding at Kaneohe, as far as it runs (about three days).</p>
  </section>
  <a class="detailslink" href="details.html">Details: thermal profile and station map &rarr;</a>
  <div class="notes">
    <p><strong>Where the numbers come from.</strong> Wind: Bellows (BELH1) via api.weather.gov, or the NWS forecast grid for the hour when Bellows is not reporting. Cloudbase at launch: HECO Mokuhano at Makapuʻu Point (HECO Nonokio as backup) temperature and dew point via api.weather.gov. Cloudbase at Kāneʻohe: the Kāneʻohe Bay camera's view of the Koʻolau, and the Kaneohe (PHNG) ceilometer's lowest cloud layer via aviationweather.gov. Thermals and inversion: RRFS forecast soundings at Kaneohe (BUFKIT, Penn State), with Open-Meteo's surface air at Kaneohe as the parcel. Forecast downrange base: Open-Meteo's surface air at Kaneohe (its temperature and dew point). Limits: the Makapuʻu site table.</p>
    <p><strong>Notice.</strong> Information only, provided as is, with no guarantee of accuracy or availability. This is not an official forecast. Every pilot is responsible for their own decision to fly.</p>
  </div>
</div>
<!-- build problems: {diag} -->
<script>
(function () {{
  var built = "{built}";
  function check() {{
    fetch("summary.json?" + Date.now(), {{cache: "no-store"}}).then(function (r) {{ return r.json(); }})
      .then(function (j) {{ if (j && j.built && j.built > built) location.replace(location.pathname + "?v=" + Date.now()); }})
      .catch(function () {{}});
  }}
  setInterval(check, 120000);
  document.addEventListener("visibilitychange", function () {{ if (!document.hidden) {{ check(); }} }});
}})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.environ.get("KULAMODEL", str(HERE.parent / "KulaModel")))
    write(datetime.now(HST))
    print("wrote", OUT / "index.html")
