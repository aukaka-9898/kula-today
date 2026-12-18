"""Cloud triangulation between Kekoa South and Puunianiau West (Sam, 2026-12-17:
"build the triangulation log").

The two cameras see the Kula slope from 4.5 mi apart (Kekoa from below at
2,726 ft, Puunianiau from above at 6,854 ft). A cloud picked out in both frames
gives two sight lines; where they cross is the cloud's position, and each
camera's angle up or down to its base gives a height. The two heights agree
when the pairing is right and the geometry holds.

What the 12-16/12-17 work showed (review/triangulation in KulaModel):
- Both cameras' geometry had to be corrected first: Puunianiau's FAA clear-day
  Kahoolawe label is ~55 px misplaced, and Kekoa sits ~90 m from FAA's listed
  spot (Sam's pins). With both fixed, three of the four pairs Sam accepted in
  the blind test agree within 160 ft (C +160, I +133, the round cloud -128).
- Agreement rules out the gross mismatches (every decoy was 800-1,650 ft
  apart) but not near-misses: two pairs Sam rejected (B +60, D -161) also
  agreed. So each logged pair says how many OTHER pairings would also agree
  ("alternatives"); 0 is the cleanest case, and the saved frames let Sam
  confirm pairs one at a time.
- Puunianiau's exposure flips frame to frame (bright state: lower sky clipped
  white). Its cloud mask needs a sunlit-white core for that reason.

numpy + PIL only (the build has no scipy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = 6371000.0
GK = json.loads((HERE / "tri_kekoa_geom.json").read_text())
GP = json.loads((HERE / "tri_puun_geom.json").read_text())
_SKY = {int(k): v for k, v in json.loads((HERE / "kekoa_skyline.json").read_text()).items()}
_SKX = np.array(sorted(_SKY))
SKYLINE = np.interp(np.arange(1920), _SKX, [_SKY[x] for x in _SKX])     # Kekoa ridge row per column
_DEM = json.loads((HERE / "tri_dem.json").read_text())
_DG = np.array(_DEM["ft"], float)

MAX_DIFF_FT = 200          # the two heights must agree this well to be logged
MAX_DT_MIN = 4             # frames paired only this close in time; the two cameras step every
                          # ~8.6 and ~8.8 min with gaps, so most offsets are 3-4 min (12-17: 3 of
                          # 36 frames within 2 min). The offset is logged (dt_min) to split by later.
KEKOA_BOX = (120, 760, 300, 1900)     # rows, columns searched for cloud in Kekoa
PUUN_BOX = (294, 452, 0, 640)         # Puunianiau: from just above its horizon down over Kula
PUUN_CLIP_ROWS, PUUN_BRIGHT_CLIP = (230, 290), 0.25
# Puunianiau's bright exposure: on 12-17 the lower sky (rows 230-290) was clipped
# white in 0.43-0.50 of its pixels in the bright frames and 0.00-0.05 in the normal
# ones (12-16/17, 80 frames: nothing between 0.11 and 0.29).


# ---- geometry -------------------------------------------------------------
def project(az: float, ang: float, g: dict) -> tuple[float, float]:
    W, H = g["width"], g["height"]
    f = (W / 2) / math.tan(math.radians(g["hfov"] / 2))
    x = f * math.tan(math.radians(az - g["bearing"]))
    y = -f * math.tan(math.radians(ang - g["tilt"])) / math.cos(math.radians(az - g["bearing"]))
    r2 = (x * x + y * y) / (W / 2) ** 2
    s = 1 + g["k1"] * r2 + g.get("k2", 0.0) * r2 * r2
    x, y = x * s, y * s
    c, sn = math.cos(math.radians(g["roll"])), math.sin(math.radians(g["roll"]))
    return W / 2 + g.get("cx", 0.0) + c * x - sn * y, H / 2 + g.get("cy", 0.0) + sn * x + c * y


def invert(x: float, y: float, g: dict) -> tuple[float, float]:
    """Pixel -> (bearing, angle above level), by Newton steps on project()."""
    az, ang = g["bearing"], g["tilt"]
    for _ in range(50):
        x0, y0 = project(az, ang, g)
        e = 1e-3
        xa, ya = project(az + e, ang, g)
        xe, ye = project(az, ang + e, g)
        J = np.array([[(xa - x0) / e, (xe - x0) / e], [(ya - y0) / e, (ye - y0) / e]])
        d = np.linalg.solve(J, [x - x0, y - y0])
        az += d[0]
        ang += d[1]
        if abs(d).max() < 1e-7:
            break
    return az, ang


def ground_ft(lat: float, lon: float) -> float:
    i = int(round((lat - _DEM["lat0"]) / _DEM["step"]))
    j = int(round((lon - _DEM["lon0"]) / _DEM["step"]))
    return float(_DG[i, j]) if 0 <= i < _DG.shape[0] and 0 <= j < _DG.shape[1] else 0.0


def height_ft(h0: float, d: float, ang: float) -> float:
    return (h0 + d * math.tan(math.radians(ang)) + d * d / (2 * R) * 0.87) * 3.281


_LA0 = math.radians(GK["lat"])
_PE = (GP["lon"] - GK["lon"]) * 111320 * math.cos(_LA0)      # Puunianiau from Kekoa, metres east
_PN = (GP["lat"] - GK["lat"]) * 110540                         # and north


# ---- cloud pieces ---------------------------------------------------------
def components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected pieces of a boolean mask, each an array of row runs (y, x0, x1 exclusive)."""
    H, W = mask.shape
    pad = np.zeros((H, W + 2), np.int8)
    pad[:, 1:-1] = mask
    d = np.diff(pad, axis=1)
    ys, xs = np.nonzero(d == 1)
    _, xe = np.nonzero(d == -1)
    runs = np.column_stack([ys, xs, xe])
    n = len(runs)
    if not n:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = np.searchsorted(ys, np.arange(H + 1)).tolist()
    r = runs.tolist()
    for y in range(1, H):
        i, i1, j, j1 = start[y - 1], start[y], start[y], start[y + 1]
        while i < i1 and j < j1:
            if r[i][1] < r[j][2] and r[j][1] < r[i][2]:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
            if r[i][2] < r[j][2]:
                i += 1
            else:
                j += 1
    groups: dict[int, list[int]] = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)
    return [runs[idx] for idx in groups.values()]


def _size(rr: np.ndarray) -> int:
    return int((rr[:, 2] - rr[:, 1]).sum())


def describe(rr: np.ndarray, y0: int, x0: int) -> dict | None:
    """Base row (lowest row with >= 3 px), top, sides, and the base's middle column."""
    y, a, b = rr[:, 0] + y0, rr[:, 1] + x0, rr[:, 2] + x0
    ln = b - a
    cnt = np.bincount(y, weights=ln)
    rows = np.nonzero(cnt >= 3)[0]
    if not len(rows):
        return None
    base = int(rows.max())
    sel = y >= base - 3
    bx = float((ln[sel] * (a[sel] + b[sel] - 1) / 2).sum() / ln[sel].sum())
    return dict(n=int(ln.sum()), base=base, top=int(y.min()), x0=int(a.min()), x1=int((b - 1).max()), bx=bx)


def kekoa_blobs(a: np.ndarray) -> list[dict]:
    """White-grey (not blue) cloud above the ridge line, x 300-1900."""
    y0, y1, x0, x1 = KEKOA_BOX
    z = a[y0:y1, x0:x1].astype(float)
    mx, mn, m = z.max(2), z.min(2), z.mean(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    mask = (m >= 105) & (sat <= 0.20) & (z[..., 2] - z[..., 0] <= 30)
    mask &= np.arange(y0, y1)[:, None] < SKYLINE[x0:x1][None, :] - 2
    out = []
    for rr in components(mask):
        if _size(rr) < 120:
            continue
        b = describe(rr, y0, x0)
        if b is None:
            continue
        bx = min(max(int(round(b["bx"])), 0), 1919)
        b["on_skyline"] = b["base"] >= SKYLINE[bx] - 6       # base hidden behind / touching the ridge
        b["edge"] = b["x0"] <= x0 + 1 or b["x1"] >= x1 - 2 or b["top"] <= y0 + 1
        out.append(b)
    return out


def puun_blobs(a: np.ndarray) -> list[dict]:
    """Sunlit-white cores (min channel >= 215, >= 12 px), grown into neighbouring
    low-colour pixels no darker than 60% of the core (exposure flips, so no fixed grey)."""
    y0, y1, x0, x1 = PUUN_BOX
    z = a[y0:y1, x0:x1].astype(float)
    m, sp, mn = z.mean(2), z.max(2) - z.min(2), z.min(2)
    core = (mn >= 215) & (sp <= 30)
    out = []
    for c in components(core):
        if _size(c) < 12:
            continue
        lvl = float(sum(m[y, s:e].sum() for y, s, e in c.tolist()) / _size(c))
        grow = (m >= 0.6 * lvl) & (sp <= 35)
        y, s, _ = c[0].tolist()
        piece = next(rr for rr in components(grow)
                     if any(yy == y and ss <= s < ee for yy, ss, ee in rr.tolist()))
        b = describe(piece, y0, x0)
        if b is None or any(b["x0"] == o["x0"] and b["base"] == o["base"] and b["n"] == o["n"] for o in out):
            continue
        b["horizon"] = b["x1"] - b["x0"] > 300            # haze strip along the horizon
        b["edge"] = b["x0"] <= 1 or b["x1"] >= 638 or b["base"] >= y1 - 2
        out.append(b)
    return out


def puun_clip(a: np.ndarray) -> float:
    """Share of the lower sky clipped white: Puunianiau's bright exposure state."""
    return float((a[PUUN_CLIP_ROWS[0]:PUUN_CLIP_ROWS[1]].min(axis=2) >= 250).mean())


# ---- pairing --------------------------------------------------------------
def tri(kb: dict, pb: dict) -> dict | None:
    kaz, kel = invert(kb["bx"], kb["base"], GK)
    paz, pel = invert(pb["bx"], pb["base"], GP)
    dk = np.array([math.sin(math.radians(kaz)), math.cos(math.radians(kaz))])
    dp = np.array([math.sin(math.radians(paz)), math.cos(math.radians(paz))])
    try:
        tk, tp = np.linalg.solve(np.column_stack([dk, -dp]), np.array([_PE, _PN]))
    except np.linalg.LinAlgError:
        return None
    if not (800 < tk < 25000 and 800 < tp < 25000):
        return None
    e, n = dk * tk
    lat, lon = GK["lat"] + n / 110540, GK["lon"] + e / (111320 * math.cos(_LA0))
    wk = (invert(kb["x1"], kb["base"], GK)[0] - invert(kb["x0"], kb["base"], GK)[0]) * math.pi / 180 * tk
    wp = (invert(pb["x1"], pb["base"], GP)[0] - invert(pb["x0"], pb["base"], GP)[0]) * math.pi / 180 * tp
    return dict(lat=lat, lon=lon, kekoa_mi=tk / 1609.34, puun_mi=tp / 1609.34,
                kekoa_ft=height_ft(GK["cam_m"], tk, kel), puun_ft=height_ft(GP["cam_m"], tp, pel),
                width_kekoa_m=wk, width_puun_m=wp, ground_ft=ground_ft(lat, lon))


def agrees(r: dict | None) -> bool:
    if r is None:
        return False
    # No width test: widths are logged, not used. On the blind test the width ratio
    # dropped pair I (Sam: "close enough", 3.4) and kept B (Sam: "nope", 2.4).
    mid = (r["kekoa_ft"] + r["puun_ft"]) / 2
    return abs(r["kekoa_ft"] - r["puun_ft"]) <= MAX_DIFF_FT and 2000 <= mid <= 7500 and mid - r["ground_ft"] >= 300


def match(kekoa_rgb: np.ndarray, puun_rgb: np.ndarray) -> dict:
    """Every Kekoa cloud x every Puunianiau cloud; the pairings whose heights agree.
    'alternatives' = other agreeing pairings that share either cloud."""
    kb = [b for b in kekoa_blobs(kekoa_rgb) if not b["on_skyline"] and not b["edge"]]
    pb = [b for b in puun_blobs(puun_rgb) if not b["horizon"] and not b["edge"]]
    found = {}
    for i, a in enumerate(kb):
        for j, b in enumerate(pb):
            r = tri(a, b)
            if agrees(r):
                found[(i, j)] = r
    pairs = []
    for (i, j), r in found.items():
        alt = sum(1 for (a, b) in found if (a == i) != (b == j))
        pairs.append(dict(r, alternatives=alt, k=kb[i], p=pb[j]))
    return dict(kekoa_clouds=len(kb), puun_clouds=len(pb), pairs=pairs)
