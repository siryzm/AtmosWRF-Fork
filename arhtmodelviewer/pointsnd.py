"""Point soundings: the model's own column anywhere on the map, now, as a Skew-T with its parameters (sounding.py's
diagnostics: SB / ML / MU CAPE and CIN, LCL, LFC, EL, SRH, shear, lapse rates, PWAT, DCAPE, STP, SCP).  Local
addition, 2026-12-12.

Inside a patch (a nest wins over its parent) the column is the storm grid's own -- the cold pool, the inflow, the
air under the anvil; outside the patches it is the environment's: the reference column with the run's air masses
(fronts, drylines, outflow boundaries) and sounding pockets at that place, as the METARs read it.  Heights follow
the ground (the model's levels are squeezed over terrain).  Winds are ground-relative.
"""
from __future__ import annotations

import math

import numpy as np

from . import sounding as snd

P0, KAPPA = snd.P0, snd.KAPPA


def _patch_at(sim, x: float, y: float):
    """(patch, j, i) of the finest grid with (x, y) in it, or None."""
    eng = sim.engine
    hit = None
    for p in list(eng.patches) + list(eng.nest_patches()):      # nests after their parents: the finest wins
        if p.state is None:
            continue
        dx = p.env.grid.dx
        i, j = int((x - p.world_x0()) // dx), int((y - p.world_y0()) // dx)
        if 0 <= i < p.rect.nx and 0 <= j < p.rect.ny:
            hit = (p, j, i)
    return hit


def _ground(sim, x: float, y: float) -> float:
    ter = getattr(sim.env, "terrain", None)
    if ter is None:
        return 0.0
    try:
        return float(np.asarray(ter.height(np.array([x]), np.array([y])), float).ravel()[0])
    except Exception:
        return 0.0


def _grid_column(p, j: int, i: int):
    """(z_h, u, v, theta, qv, p) of patch p's column at cell (j, i), numpy."""
    import cupy as cp
    st, env = p.state, p.env
    zh = np.asarray(env.z_h, float)
    nz = int(st.thp.shape[0])
    a = lambda arr: np.asarray(cp.asnumpy(arr), float)
    mx, my = env.motion
    u = 0.5 * (a(st.u[:nz, j, i]) + a(st.u[:nz, j, i + 1])) + mx
    v = 0.5 * (a(st.v[:nz, j, i]) + a(st.v[:nz, j + 1, i])) + my
    thb = getattr(st, "thb", None)
    if thb is not None and getattr(thb, "ndim", 0) == 3:
        base = a(thb[:nz, j, i])
    else:
        base = np.asarray(env.base.thb, float)[:nz]
    th = a(st.thp[:nz, j, i]) + base
    qv = a(st.qv[:nz, j, i])
    pp = a(st.p[:nz, j, i])
    return zh[:nz], u, v, th, qv, pp, float(env.z_w[-1])


def _env_column(sim, x: float, y: float):
    """(z_h, u, v, theta, qv, p) of the environment at (x, y): the reference column, the air masses, the pockets."""
    import cupy as cp
    eng, env = sim.engine, sim.env
    ref = eng._ref
    zh = np.asarray(env.z_h, float)
    nz = len(zh)
    prof = lambda arr: np.asarray(cp.asnumpy(arr[:nz].mean(axis=(1, 2))), float)
    mx, my = env.motion
    u = prof(0.5 * (ref.u[:, :, :-1] + ref.u[:, :, 1:])) + mx
    v = prof(0.5 * (ref.v[:, :-1, :] + ref.v[:, 1:, :])) + my
    th = np.asarray(env.base.thb, float)[:nz] + prof(ref.thp)
    qv = prof(ref.qv)
    pp = prof(ref.p)
    if env.airmass is not None:
        X, Y = np.array([x]), np.array([y])
        try:
            m = env.airmass.maps(X, Y, env.clock)
            dT, qf, du, dv = env.airmass.fields_3d(m, env.z_h)
            col = lambda q: np.asarray(cp.asnumpy(q), float).reshape(nz, -1)[:, 0]
            th, qv, u, v = th + col(dT), qv * col(qf), u + col(du), v + col(dv)
            pk = env._pockets(X, Y)
            if pk is not None:
                th, qv = th + col(pk[0]), qv * col(pk[1])
                u, v = u + col(pk[2]), v + col(pk[3])
        except Exception:
            pass
    return zh, u, v, th, qv, pp, float(env.z_w[-1])


def column(sim, x: float, y: float) -> tuple[snd.Sounding, str]:
    """The model's sounding at (x, y) (run metres) now, and where it came from ("storm grid" or "environment")."""
    hit = _patch_at(sim, x, y)
    if hit is not None:
        zh, u, v, th, qv, pp, zt = _grid_column(*hit)
        where = "storm grid" if hit[0] in list(sim.engine.patches) else "storm grid (nest)"
    else:
        zh, u, v, th, qv, pp, zt = _env_column(sim, x, y)
        where = "environment"
    hg = _ground(sim, x, y)
    z = hg + zh * (1.0 - hg / zt)
    T = th * (pp / P0) ** KAPPA
    s = snd.Sounding(z, pp, T, np.maximum(qv, 1e-7), u, v, "point sounding", where).cleaned()
    return s, where


def _place(sim, x: float, y: float) -> str:
    rep = getattr(sim, "reports", None)
    try:
        rep._geo()
        name, st = rep._city(x, y)
        return f"{name}, {st}" if st else name
    except Exception:
        return ""


def point(sim, x: float, y: float) -> dict:
    """Everything the viewer's point sounding shows, for (x, y) in run metres."""
    s, where = column(sim, x, y)
    lat, lon = (float(v) for v in sim.proj.inv(x, y))
    t = float(sim.engine.t) if sim.engine is not None else 0.0
    place = _place(sim, x, y)
    stamp = sim.start_ms / 1000.0 + t
    import datetime as _dt
    utc = _dt.datetime.fromtimestamp(stamp, _dt.timezone.utc)
    s.title = f"ATMOS {utc:%y%m%d/%H%M} {lat:.2f},{lon:.2f} ({place or where})"
    diag = snd.diagnostics(s, south=bool(getattr(sim, "south", False)))
    try:
        trace = snd.parcel_trace(s)
    except Exception:
        trace = None
    out = dict(sounding=s.to_json(), diag=diag, parcel=trace, sharppy=s.to_sharppy(),
               info=dict(x=round(x / 1000.0, 3), y=round(y / 1000.0, 3), lat=round(lat, 4), lon=round(lon, 4),
                         place=place, where=where, t=t, utc=utc.strftime("%Y-%m-%d %H:%MZ"),
                         zsfc=round(float(s.z[0]), 1)))
    return out
