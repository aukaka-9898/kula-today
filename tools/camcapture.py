"""Save the FAA Kekoa south camera's frames before the feed drops them.

The feed holds only the last ~36 frames (about 5 hours), so a Windows task on
Sam's PC ("Kula camera capture") runs this at 10:00, 14:00 and 18:30 (dark by 19:00),
waking the PC if needed -- every 4 hours keeps an hour of overlap (Sam,
2026-10-18; on his PC, not in the page's repo).
Frames land in E:/dev/WX/KulaModel/review/camera_archive/<date>/<HHMM>.jpg
(HST), for the blind camera tests (camtest.py). Standard library only.
"""
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ARCHIVE = Path("E:/dev/WX/KulaModel/review/camera_archive")
# (site, camera, archive folder): Kekoa South for the slope near Kula; Kaheawa
# Southeast (West Maui, 2026-10-20) sees Haleakala side-on, shoreline to summit.
CAMS = ((931, 13417, "camera_archive"), (881, 13230, "camera_archive_kaheawa"),
        (760, 12784, "camera_archive_kaneohe_sw"),   # the Koʻolau for Makapuʻu's crest base (Sam, 2026-10-25)
        (850, 13104, "camera_archive_puun_west"))    # Puunianiau West, cloud lying on the slope (Sam, 2026-12-13)
URL = "https://weathercams.faa.gov/api/summary?siteId={site}"
PAGE = "https://weathercams.faa.gov/cameras/state/HI/cameraSite/{site}/summary"
HST = timezone(timedelta(hours=-10))


def get(url: str, referer: str | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (KulaToday camera archive)",
                                               **({"Referer": referer} if referer else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def capture() -> int:
    new = 0
    for site, cam_id, folder in CAMS:
        try:
            new += _capture(site, cam_id, ARCHIVE.parent / folder)
        except Exception as e:
            print(f"site {site}: {type(e).__name__}: {e}")
    return new


def _capture(site: int, cam_id: int, archive: Path) -> int:
    j = json.loads(get(URL.format(site=site), PAGE.format(site=site)))
    cam = next(c for c in j["payload"]["site"]["cameras"] if c["cameraId"] == cam_id)
    new = 0
    for im in cam["currentImages"]:
        t = datetime.fromisoformat(im["imageDatetime"].replace("Z", "+00:00")).astimezone(HST)
        f = archive / f"{t:%Y-%m-%d}" / f"{t:%H%M}.jpg"
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(get(im["imageUri"]))
        new += 1
    return new


# Keep a few days only (Sam, 2026-10-23: "lets not store a bunch of images.
# Keep a few days at most for blind testing"). Dated archive folders older
# than this go; so do the pictures in old test folders -- their keys and
# answers stay, and the scores are in docs/camera_tests.csv.
KEEP_DAYS = 4
# Case days kept past KEEP_DAYS (Sam, 11-24: "pay close attention to the next
# 4 days" -- the 11-25/26 front, Friday's first "Possible best day" test).
# Delete by hand when done with them.
KEEP_ALWAYS = {"2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28"}


def prune(today=None) -> int:
    import re, shutil
    cut = f"{(today or datetime.now(HST).date()) - timedelta(days=KEEP_DAYS - 1)}"
    gone = 0
    for _, _, folder in CAMS:
        for d in (ARCHIVE.parent / folder).glob("????-??-??"):
            if d.is_dir() and re.fullmatch(r"\d{4}-\d\d-\d\d", d.name) and d.name < cut and d.name not in KEEP_ALWAYS:
                shutil.rmtree(d)
                gone += 1
    for d in ARCHIVE.parent.glob("????-??-??_*"):
        if d.is_dir() and d.name[:10] < cut:
            for f in d.glob("*.jpg"):
                f.unlink()
                gone += 1
    return gone


if __name__ == "__main__":
    n = capture()
    print(f"{datetime.now(HST):%Y-%m-%d %H:%M} saved {n} new frames, pruned {prune()}")
