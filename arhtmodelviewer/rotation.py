"""Rotation detections like the NEXRAD algorithms GR2Analyst draws: mesocyclones (MDA, yellow circles sized and
thickened by strength rank) and tornado vortex signatures (TDA: TVS red filled triangles, elevated ETVS hollow
ones), from the model's own winds around each storm the warnings assess.  Local addition, 2026-12-11.

* Mesocyclone: at each level up to MESO_TOP, the strongest rotational velocity on mesocyclone-sized discs
  (MESO_RADIUS: Vrot = mean vorticity x R / 2, what a radar's couplet reads at that scale) near the storm's
  updraft.  Its base and top are where that profile stays at MESO_VROT_MIN or more (contiguous about its peak); a
  detection needs MESO_DEPTH_MIN of depth.  The strength rank (1-25) follows the MDA's idea: the stronger the
  rotation, the higher, ~6 kt of Vrot a rank (rank 5, ~30 kt, is where the MDA's circles turn thick -- "meso").
* TVS: the gate-to-gate scale circulation (radar.lowlevel_vrot, TVS_RADIUS discs in the lowest km): a TVS when its
  delta-V (2 Vrot) reaches TVS_DV (TDA's 36 m/s) and the rotation is deep (the mesocyclone reaches 3 km or the
  gate-scale rotation 2-4 km up is half as strong), or a tornado the tracker has confirmed is there; an ETVS when
  the gate-scale rotation 2-4 km up reaches TVS_DV but the lowest km's is under TVS_LL_DV (TDA's 25 m/s).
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
KT = 1.943844
RANK_KT = 6.0              # kt of Vrot a strength rank
TVS_DV = 36.0              # m/s of gate-to-gate delta-V (2 Vrot): TDA's TVS threshold
TVS_LL_DV = 25.0           # m/s in the lowest km: under this with TVS_DV aloft it is an ETVS


def _discmax(z2d, rad: float, dx: float):
    import cupy as cp
    from cupyx.scipy import ndimage
    n = max(int(math.ceil(rad / dx - 1e-6)), 1)
    j, i = np.mgrid[-n:n + 1, -n:n + 1]
    d = ((i * i + j * j) * dx * dx <= rad * rad * (1.0 + 1e-6)).astype(np.float32)
    disc = cp.asarray(d / d.sum())
    return ndimage.convolve(z2d, disc, mode="nearest") * (0.5 * max(rad, dx))


def detect(f, z_h, x: float, y: float, vrot_ll: float, tornado: bool, storm: int, t: float) -> dict | None:
    """One storm's rotation detection (or None) from its radar fields ``f`` (radar.PatchRadarFields) around its
    updraft at world (x, y); ``vrot_ll``: its lowest-km gate-scale Vrot (m/s, radar.lowlevel_vrot)."""
    import cupy as cp
    from . import radar as rd
    dx = float(f.dx)
    cyc = float(getattr(f, "cyc", 1.0))
    i, j = int((x - f.x0) / dx), int((y - f.y0) / dx)
    n = int(MESO_SEARCH / dx) + int(math.ceil(MESO_RADIUS / dx)) + 2
    sl = (slice(max(j - n, 0), j + n + 1), slice(max(i - n, 0), i + n + 1))
    z = np.asarray(z_h, float)
    ktop = min(int(np.searchsorted(z, MESO_TOP)) + 1, f.uc.shape[0])
    rad = max(MESO_RADIUS, 2.5 * dx)
    gate = max(rd.TVS_RADIUS, 2.5 * dx)
    ny_, nx_ = f.uc[0][sl].shape
    jj, ii = np.mgrid[0:ny_, 0:nx_]
    cj, ci = j - sl[0].start, i - sl[1].start
    inside = cp.asarray(((jj - cj) ** 2 + (ii - ci) ** 2) * dx * dx <= MESO_SEARCH ** 2)
    prof = np.zeros(ktop)
    where = [None] * ktop
    gate_aloft = 0.0
    for k in range(ktop):
        u, v = f.uc[k][sl], f.vc[k][sl]
        zeta = cyc * (cp.gradient(v, dx, axis=1) - cp.gradient(u, dx, axis=0))
        vr = cp.where(inside, _discmax(zeta, rad, dx), -1.0e9)
        kb = int(cp.argmax(vr))
        prof[k] = float(vr.ravel()[kb])
        where[k] = divmod(kb, nx_)
        if 2000.0 <= z[k] <= 4000.0:
            gv = cp.where(inside, _discmax(zeta, gate, dx), -1.0e9)
            gate_aloft = max(gate_aloft, float(gv.max()))
    kp = int(np.argmax(prof))
    if prof[kp] < MESO_VROT_MIN:
        meso = None
    else:
        k0 = kp
        while k0 > 0 and prof[k0 - 1] >= MESO_VROT_MIN:
            k0 -= 1
        k1 = kp
        while k1 < ktop - 1 and prof[k1 + 1] >= MESO_VROT_MIN:
            k1 += 1
        base, top = float(z[k0]), float(z[k1])
        rank = min(int(prof[kp] * KT / RANK_KT), 25)
        meso = dict(base=base, top=top, depth=top - base, rank=rank, vrot=float(prof[kp]),
                    vrot_ll=float(prof[:max(int(np.searchsorted(z, 1000.0)), 1)].max()))
        if meso["depth"] < MESO_DEPTH_MIN or rank < MESO_RANK_MIN:
            meso = None
    # where to draw it: the mesocyclone's centre at its lowest strong level (or the storm's updraft)
    if meso is not None:
        kl = next((k for k in range(ktop) if prof[k] >= MESO_VROT_MIN), kp)
        wj, wi = where[kl]
        mx, my = f.x0 + (sl[1].start + wi + 0.5) * dx, f.y0 + (sl[0].start + wj + 0.5) * dx
    else:
        mx, my = x, y
    dv_ll, dv_up = 2.0 * vrot_ll, 2.0 * gate_aloft
    tvs = None
    deep = (meso is not None and meso["top"] >= 3000.0) or gate_aloft >= 0.5 * vrot_ll
    if tornado or (dv_ll >= TVS_DV and deep):
        tvs = "TVS"
    elif dv_up >= TVS_DV and dv_ll < TVS_LL_DV:
        tvs = "ETVS"
    if meso is None and tvs is None:
        return None
    out = dict(storm=storm, t=t, x=float(mx), y=float(my), tvs=tvs, dv_ll=round(dv_ll * KT), dv_up=round(dv_up * KT))
    if meso is not None:
        out.update(rank=meso["rank"], vrot_kt=round(meso["vrot"] * KT), base_km=round(meso["base"] / 1000.0, 1),
                   top_km=round(meso["top"] / 1000.0, 1), depth_km=round(meso["depth"] / 1000.0, 1))
    else:
        out.update(rank=0, vrot_kt=0, base_km=None, top_km=None, depth_km=None)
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
            if r["tvs"] == "TVS":
                L.append("Triangles:")
                L += [f"{a:.4f},{b:.4f}" for a, b in pts]
                L.append("End:")
            L.append(f'Line: 2, 0, "{hover}"' if r["tvs"] == "TVS" else f'Line: 3, 0, "{hover}"')
            L += [f"{a:.4f},{b:.4f}" for a, b in pts + pts[:1]]
            L += ["End:", ""]
    return "\n".join(L) + "\n"


def hover_text(r: dict) -> str:
    lines = [f"Storm {r['storm']}"]
    if r.get("rank", 0):
        lines.append(f"Mesocyclone, strength rank {r['rank']}{' (meso)' if r['rank'] >= 5 else ''}")
        lines.append(f"Vrot {r['vrot_kt']} kt; base {r['base_km']} km, top {r['top_km']} km ({r['depth_km']} km deep)")
    if r.get("tvs"):
        lines.append(f"{r['tvs']}: low-level dV {r['dv_ll']} kt, 2-4 km dV {r['dv_up']} kt")
    return "\n".join(lines)
