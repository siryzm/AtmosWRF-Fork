"""Rotation detections like the NEXRAD algorithms GR2Analyst draws: mesocyclones (MDA, yellow circles sized and
thickened by strength rank) and tornado vortex signatures (red triangles: filled once the tracker has confirmed
the tornado, outlined before), from the model's own winds around each storm the warnings assess.  Local addition, 2026-12-11.

* Mesocyclone: at each level up to MESO_TOP, the strongest rotational velocity on mesocyclone-sized discs
  (MESO_RADIUS: Vrot = mean vorticity x R / 2, what a radar's couplet reads at that scale) near the storm's
  updraft.  Its base and top are where that profile stays at MESO_VROT_MIN or more (contiguous about its peak); a
  detection needs MESO_DEPTH_MIN of depth.  The strength rank (1-25) follows the MDA's idea: the stronger the
  rotation, the higher, ~6 kt of Vrot a rank (rank 5, ~30 kt, is where the MDA's circles turn thick -- "meso").
* TVS: every tornado the run's tornado tracker has found (radar.TornadoTracker: the same detection that draws the
  tornado tracks and their EF estimates), where it is -- so the triangles sit on the tracks.
* The mesocyclone is centred on the storm's rotating updraft (2-5 km rotation where the updraft is MESO_W or more,
  as updraft helicity finds it), so gust-front and inflow shear are not taken for one.
"""
from __future__ import annotations

import math

import numpy as np

MESO_RADIUS = 2500.0       # m: the disc a mesocyclone's Vrot is read on (cores 2-5 km across)
MESO_TOP = 9000.0          # m: the highest level looked at
MESO_SEARCH = 8000.0       # m from the storm's updraft
MESO_VROT_MIN = 8.0        # m/s: rotation this strong or more counts toward the depth
MESO_DEPTH_MIN = 2000.0    # m of depth for a detection
MESO_RANK_MIN = 3          # weaker circulations (under ~18 kt) are not shown
MESO_LAYER = (2000.0, 5000.0)   # m: where the rotating updraft is looked for (as updraft helicity)
MESO_W = 5.0               # m/s of updraft for a rotating updraft
KT = 1.943844
RANK_KT = 6.0              # kt of Vrot a strength rank


def _discmax(z2d, rad: float, dx: float):
    import cupy as cp
    from cupyx.scipy import ndimage
    n = max(int(math.ceil(rad / dx - 1e-6)), 1)
    j, i = np.mgrid[-n:n + 1, -n:n + 1]
    d = ((i * i + j * j) * dx * dx <= rad * rad * (1.0 + 1e-6)).astype(np.float32)
    disc = cp.asarray(d / d.sum())
    return ndimage.convolve(z2d, disc, mode="nearest") * (0.5 * max(rad, dx))


def detect(f, z_h, x: float, y: float, storm: int, t: float) -> dict | None:
    """One storm's mesocyclone (or None) from its radar fields ``f`` (radar.PatchRadarFields) near its updraft at
    world (x, y).  As the MDA looks for a rotating updraft, not any shear: the circulation's centre is where the
    2-5 km rotation (mesocyclone-sized discs) and the updraft (MESO_W) coincide -- not gust-front or inflow
    shear -- and its base, top and strength come from the rotation profile over that spot."""
    import cupy as cp
    dx = float(f.dx)
    cyc = float(getattr(f, "cyc", 1.0))
    i, j = int((x - f.x0) / dx), int((y - f.y0) / dx)
    n = int(MESO_SEARCH / dx) + int(math.ceil(MESO_RADIUS / dx)) + 2
    sl = (slice(max(j - n, 0), j + n + 1), slice(max(i - n, 0), i + n + 1))
    z = np.asarray(z_h, float)
    ktop = min(int(np.searchsorted(z, MESO_TOP)) + 1, f.uc.shape[0])
    rad = max(MESO_RADIUS, 2.5 * dx)
    ny_, nx_ = f.uc[0][sl].shape
    jj, ii = np.mgrid[0:ny_, 0:nx_]
    cj, ci = j - sl[0].start, i - sl[1].start
    inside = cp.asarray(((jj - cj) ** 2 + (ii - ci) ** 2) * dx * dx <= MESO_SEARCH ** 2)
    wc = getattr(f, "wc", None)
    vr = []
    score = cp.zeros((ny_, nx_), dtype=cp.float32)
    for k in range(ktop):
        u, v = f.uc[k][sl], f.vc[k][sl]
        zeta = cyc * (cp.gradient(v, dx, axis=1) - cp.gradient(u, dx, axis=0))
        vk = _discmax(zeta, rad, dx)
        vr.append(vk)
        if MESO_LAYER[0] <= z[k] <= MESO_LAYER[1]:
            up = (wc[k][sl] >= MESO_W) if wc is not None else True
            score += cp.where(up & inside, cp.maximum(vk, 0.0), 0.0)
    kb = int(cp.argmax(score))
    if float(score.ravel()[kb]) <= 0.0:
        return None                                  # no rotating updraft
    wj, wi = divmod(kb, nx_)
    # the rotation profile over the rotating updraft (the strongest within a disc's radius of it)
    m = max(int(math.ceil(rad / dx)), 1)
    blk = (slice(max(wj - m, 0), wj + m + 1), slice(max(wi - m, 0), wi + m + 1))
    prof = np.array([float(vk[blk].max()) for vk in vr])
    lay = [k for k in range(ktop) if MESO_LAYER[0] <= z[k] <= MESO_LAYER[1]]
    kp = max(lay, key=lambda k: prof[k]) if lay else int(np.argmax(prof))
    if prof[kp] < MESO_VROT_MIN:
        return None
    k0 = kp
    while k0 > 0 and prof[k0 - 1] >= MESO_VROT_MIN:
        k0 -= 1
    k1 = kp
    while k1 < ktop - 1 and prof[k1 + 1] >= MESO_VROT_MIN:
        k1 += 1
    base, top = float(z[k0]), float(z[k1])
    vmax = float(prof[k0:k1 + 1].max())
    rank = min(int(vmax * KT / RANK_KT), 25)
    if top - base < MESO_DEPTH_MIN or rank < MESO_RANK_MIN:
        return None
    mx = f.x0 + (sl[1].start + wi + 0.5) * dx
    my = f.y0 + (sl[0].start + wj + 0.5) * dx
    return dict(kind="meso", storm=storm, t=t, x=float(mx), y=float(my), tvs=None, rank=rank,
                vrot_kt=round(vmax * KT), base_km=round(base / 1000.0, 1), top_km=round(top / 1000.0, 1),
                depth_km=round((top - base) / 1000.0, 1))


def tvs_list(sim, t: float) -> list:
    """TVS icons: the tornadoes the run's tornado tracker has found right now (radar.TornadoTracker, the same
    detection that draws the tornado tracks and their EF estimates), each where it is."""
    from . import radar as rd
    out = []
    for c in getattr(sim.tornadoes, "items", []):
        if not getattr(c, "found", False):
            continue
        wind = c.wm if c.wm is not None else c.ve
        out.append(dict(kind="tvs", storm=None, t=t, x=float(c.x), y=float(c.y), tvs="TVS", rank=0,
                        tor=int(c.id), vrot_kt=round(float(c.vrot or 0.0) * KT),
                        wind_mph=round(float(wind) * 2.23694) if wind else None,
                        confirmed=bool(c.seen >= rd.TORNADO_CONFIRM)))
    return out


def placefile(items: list, proj, refresh: int = 15) -> str:
    """GRLevelX placefile: yellow MDA circles (thick from rank 5, bigger with rank) and red TDA triangles (TVS
    filled, ETVS outlined), with their numbers on hover."""
    L = ["Title: Atmos-WRF rotation (MDA mesocyclones, TDA TVS)", f"RefreshSeconds: {refresh}", "Threshold: 999", ""]
    for r in items:
        lat, lon = (float(v) for v in proj.inv(r["x"], r["y"]))
        dlat = 1.0 / 111.0
        dlon = dlat / max(math.cos(math.radians(lat)), 0.2)
        hover = hover_text(r).replace('"', "'").replace("\n", "\\n")
        if r.get("rank", 0) >= MESO_RANK_MIN:
            km = 2.5 + 0.25 * min(r["rank"], 20)
            w = 4 if r["rank"] >= 5 else 2
            L += ["Color: 255 255 0", f'Line: {w}, 0, "{hover}"']
            for a in range(0, 361, 15):
                L.append(f"{lat + km * dlat * math.cos(math.radians(a)):.4f},"
                         f"{lon + km * dlon * math.sin(math.radians(a)):.4f}")
            L += ["End:", ""]
        if r.get("tvs"):
            km = 3.0
            pts = [(lat - km * dlat, lon), (lat + 0.6 * km * dlat, lon - km * dlon), (lat + 0.6 * km * dlat, lon + km * dlon)]
            L.append("Color: 255 0 0")
            if r.get("confirmed", True):
                L.append("Triangles:")
                L += [f"{a:.4f},{b:.4f}" for a, b in pts]
                L.append("End:")
            L.append(f'Line: 2, 0, "{hover}"' if r.get("confirmed", True) else f'Line: 3, 0, "{hover}"')
            L += [f"{a:.4f},{b:.4f}" for a, b in pts + pts[:1]]
            L += ["End:", ""]
    return "\n".join(L) + "\n"


def hover_text(r: dict) -> str:
    if r.get("tvs"):
        lines = [f"TVS: tornado T{r.get('tor')}" + ("" if r.get("confirmed") else " (not yet confirmed)")]
        lines.append(f"Low-level Vrot {r.get('vrot_kt', 0)} kt" +
                     (f", est. wind {r['wind_mph']} mph" if r.get("wind_mph") else ""))
        return "\n".join(lines)
    return "\n".join([f"Mesocyclone (storm {r['storm']}), strength rank {r['rank']}{' (meso)' if r['rank'] >= 5 else ''}",
                      f"Vrot {r['vrot_kt']} kt; base {r['base_km']} km, top {r['top_km']} km ({r['depth_km']} km deep)"])
