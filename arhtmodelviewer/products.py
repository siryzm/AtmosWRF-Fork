"""Map products of the ArWen patches, packed as 8-bit codes for the browser.

Every product is a (ny, nx) uint8 array per patch; ``CODECS`` gives the
value of a code (value = (code - offset) / scale, code 0 = no data), the
same convention the Level II moments use.
"""
from __future__ import annotations

import logging
import zlib

import numpy as np

log = logging.getLogger(__name__)

# name: (scale, offset, units, label)
CODECS = {
    "cref": (2.0, 66.0, "dBZ", "Composite reflectivity"),
    "ref1km": (2.0, 66.0, "dBZ", "1 km AGL reflectivity"),
    "reflow": (2.0, 66.0, "dBZ", "Lowest-level reflectivity"),
    "thp": (8.0, 128.0, "K", "Surface theta' (cold pools)"),
    "wmax": (2.0, 1.0, "m/s", "Max updraft"),
    "uh25": (0.1, 1.0, "m2/s2", "2-5 km updraft helicity"),
    "wspd": (2.0, 1.0, "m/s", "Lowest-level wind speed"),
    "vort": (500.0, 128.0, "1/s", "Lowest-level vertical vorticity"),    # +-0.254: tornado-like vortices fit
    "rain": (8.0, 1.0, "mm", "Accumulated rain (log2 scale)"),
    "uhtrack": (0.1, 1.0, "m2/s2", "Run-max 2-5 km UH (storm tracks)"),
    "windtrack": (2.0, 1.0, "m/s", "Run-max lowest-level wind (wind swaths)"),
    "efswath": (2.0, 1.0, "m/s", "EF swath: the tornadoes' run-max wind (grids of 200 m or finer)"),
    # hurricane runs (hurricane.py)
    "ir": (1.5, 166.0, "C", "Simulated IR satellite (10.3 um)"),
    "sst": (7.0, 1.0, "C", "Sea-surface temperature"),
    "slp": (1.6, -1407.0, "hPa", "Sea-level pressure"),
    "wind10": (2.0, 1.0, "m/s", "10 m wind (1-min sustained)"),
    # GR2Analyst-style derived products (local addition, 2026-12-09)
    "mesh": (50.0, 1.0, "in", "MESH: maximum estimated size of hail"),
    "vil": (2.0, 1.0, "kg/m2", "Vertically integrated liquid"),
    "et": (10.0, 1.0, "km", "Echo tops (18 dBZ)"),
    "kdp": (25.0, 41.0, "deg/km", "1 km AGL specific differential phase (KDP)"),
}

TRACK_TILE = 64


class TrackStore:
    """Run-max swaths on world-anchored tiles (they outlive the patches)."""

    def __init__(self):
        self.tiles = {}   # (name, ti, tj) -> uint8 (T, T)

    def update(self, name: str, rect, codes: np.ndarray) -> None:
        T = TRACK_TILE
        i0, j0, ny, nx = rect.i0, rect.j0, codes.shape[0], codes.shape[1]
        for tj in range(j0 // T, (j0 + ny - 1) // T + 1):
            for ti in range(i0 // T, (i0 + nx - 1) // T + 1):
                a0, a1 = max(ti * T, i0), min((ti + 1) * T, i0 + nx)
                b0, b1 = max(tj * T, j0), min((tj + 1) * T, j0 + ny)
                sub = codes[b0 - j0:b1 - j0, a0 - i0:a1 - i0]
                if not sub.any():
                    continue
                key = (name, ti, tj)
                tile = self.tiles.get(key)
                if tile is None:
                    tile = self.tiles[key] = np.zeros((T, T), np.uint8)
                view = tile[b0 - tj * T:b1 - tj * T, a0 - ti * T:a1 - ti * T]
                np.maximum(view, sub, out=view)

    def pack(self, t: float, name: str, dx: float) -> bytes | None:
        T = TRACK_TILE
        items = [((ti, tj), a) for (n, ti, tj), a in self.tiles.items() if n == name]
        if not items:
            return None
        lst = [({"x0": ti * T * dx, "y0": tj * T * dx, "x1": (ti + 1) * T * dx, "y1": (tj + 1) * T * dx,
                 "nx": T, "ny": T}, a.copy()) for (ti, tj), a in items]
        return pack_frame_product(t, name, lst)

class RainStore:
    """The run's accumulated surface rain (mm) on world-anchored tiles: it outlives the patches.  Every update
    each patch cell's rain (the microphysics' own accumulation, mp_rainnc) is compared with what that grid cell had
    at the last update, and only the new rain is added at the cell's ground position -- patches that grow, shrink,
    merge or retire take nothing away, and on a moving grid the rain lands where it fell.  A cell whose rain went
    down (a patch rebuilt there from the environment) counts what it has as new.  Rollbacks: save() at the engine's
    checkpoint, restore() and update(..., rollback=True) after one."""

    def __init__(self):
        self.acc = {}       # (ti, tj) world tiles -> float32 (T, T) mm
        self.seen = {}      # (ti, tj) grid-frame tiles -> float32 (T, T): each grid cell's rain at the last update
        self.version = 0
        self.saved_t = None
        self._saved = None

    @staticmethod
    def _spans(i0, j0, ny, nx):
        """(tile key, slices in the tile, slices in the (ny, nx) array) over the cells [i0, i0+nx) x [j0, j0+ny)."""
        T = TRACK_TILE
        for tj in range(j0 // T, (j0 + ny - 1) // T + 1):
            for ti in range(i0 // T, (i0 + nx - 1) // T + 1):
                a0, a1 = max(ti * T, i0), min((ti + 1) * T, i0 + nx)
                b0, b1 = max(tj * T, j0), min((tj + 1) * T, j0 + ny)
                yield ((ti, tj), (slice(b0 - tj * T, b1 - tj * T), slice(a0 - ti * T, a1 - ti * T)),
                       (slice(b0 - j0, b1 - j0), slice(a0 - i0, a1 - i0)))

    def update(self, rect, rain: np.ndarray, ox: int, oy: int, rollback: bool = False) -> None:
        """One patch's rain now (host (ny, nx), mm since its cells were built) on grid rectangle ``rect``; ox, oy:
        the grid's offset from the ground in whole cells.  ``rollback``: only note it (the run went back)."""
        T = TRACK_TILE
        rain = np.maximum(rain, 0.0).astype(np.float32)
        i0, j0, ny, nx = rect.i0, rect.j0, rain.shape[0], rain.shape[1]
        dep = np.zeros_like(rain)
        for key, ts, rs in self._spans(i0, j0, ny, nx):
            tile = self.seen.get(key)
            if tile is None:
                tile = self.seen[key] = np.zeros((T, T), np.float32)
            r = rain[rs]
            if not rollback:
                d = r - tile[ts]
                dep[rs] = np.where(d >= 0.0, d, r)
            tile[ts] = r
        if rollback or not dep.any():
            return
        for key, ts, rs in self._spans(i0 + ox, j0 + oy, ny, nx):
            sub = dep[rs]
            if not sub.any():
                continue
            tile = self.acc.get(key)
            if tile is None:
                tile = self.acc[key] = np.zeros((T, T), np.float32)
            tile[ts] += sub
        self.version += 1

    def save(self, t: float) -> None:
        self._saved = {k: v.copy() for k, v in self.acc.items()}
        self.saved_t = t

    def restore(self) -> None:
        if self._saved is not None:
            self.acc = {k: v.copy() for k, v in self._saved.items()}
            self.version += 1

    def pack(self, t: float, dx: float) -> bytes | None:
        """The whole run's rain as the "rain" map product (log2(1 + mm), as before), one patch per tile."""
        T = TRACK_TILE
        scale, offset = CODECS["rain"][:2]
        lst = []
        for (ti, tj), a in self.acc.items():
            code = np.where(a > 0.05, np.clip(np.rint(np.log2(1.0 + a) * scale + offset), 1, 255), 0).astype(np.uint8)
            if code.any():
                lst.append(({"x0": ti * T * dx, "y0": tj * T * dx, "x1": (ti + 1) * T * dx, "y1": (tj + 1) * T * dx,
                             "nx": T, "ny": T}, code))
        return pack_frame_product(t, "rain", lst) if lst else None


def _encode(val, name, mask=None):
    import cupy as cp
    scale, offset, _, _ = CODECS[name]
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return cp.asnumpy(code.astype(cp.uint8))


def updraft_helicity(patch):
    """2-5 km updraft helicity (m2/s2, WRF's definition: the integral of w * zeta, >= 0), (ny, nx)."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh, dx = env.z_h, env.grid.dx
    k2 = int(np.searchsorted(zh, 2000.0))
    k5 = int(np.searchsorted(zh, 5000.0))
    dz = cp.asarray(np.diff(env.z_w)[k2:k5], dtype=cp.float32)[:, None, None]
    u = st.u[k2:k5]
    v = st.v[k2:k5]
    # vorticity at cell centres from the C-grid winds
    um = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vm = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(vm, dx, axis=2) - cp.gradient(um, dx, axis=1))   # cyclonic +
    wm = 0.5 * (st.w[k2:k5] + st.w[k2 + 1:k5 + 1])
    return cp.maximum((wm * zeta * dz).sum(axis=0), 0.0)


def low_wind(patch):
    """Lowest-level ground-relative wind speed (m/s) and the cell-centre grid-relative winds."""
    import cupy as cp
    st = patch.state
    u0 = 0.5 * (st.u[0, :, 1:] + st.u[0, :, :-1])
    v0 = 0.5 * (st.v[0, 1:, :] + st.v[0, :-1, :])
    mx, my = patch.env.motion
    return cp.sqrt((u0 + mx) ** 2 + (v0 + my) ** 2), u0, v0


def swath_codes(patch):
    """One patch's part of the run-max swaths now: ({"uhtrack": codes, "windtrack": codes}, the
    2-5 km UH itself, on the GPU)."""
    uh = updraft_helicity(patch)
    return {"uhtrack": _encode(uh, "uhtrack"), "windtrack": _encode(low_wind(patch)[0], "windtrack")}, uh


def patch_products(patch, fields=None) -> dict:
    """{name: uint8 (ny, nx)} for one patch.  ``fields`` (radar.PatchRadarFields)
    supplies the ArWen reflectivity if it is already computed."""
    import cupy as cp
    from .radar import PatchRadarFields

    env, st = patch.env, patch.state
    if fields is None or fields.patch_id != patch.id or fields.nx != patch.rect.nx:
        fields = PatchRadarFields(patch)
    dbz = fields.dbz
    out = {}
    out["cref"] = _encode(dbz.max(axis=0), "cref", dbz.max(axis=0) > -30)
    zh = env.z_h
    k1 = int(np.clip(np.searchsorted(zh, 1000.0) - 1, 0, len(zh) - 2))
    t1 = float((1000.0 - zh[k1]) / (zh[k1 + 1] - zh[k1]))
    d1 = dbz[k1] * (1 - t1) + dbz[k1 + 1] * t1
    out["ref1km"] = _encode(d1, "ref1km", d1 > -30)
    out["reflow"] = _encode(dbz[0], "reflow", dbz[0] > -30)
    out["thp"] = _encode(st.thp[0], "thp")
    out["wmax"] = _encode(cp.maximum(st.w.max(axis=0), 0.0), "wmax")
    out["uh25"] = _encode(updraft_helicity(patch), "uh25")
    dx = env.grid.dx
    wspd, u0, v0 = low_wind(patch)
    out["wspd"] = _encode(wspd, "wspd")
    z0 = cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0)
    out["vort"] = _encode(z0, "vort")
    try:                                                 # MESH, VIL, echo tops, KDP (never no frame over them)
        out.update(derived_products(fields, zh))
    except Exception:
        log.debug("no derived products for patch %s", patch.id, exc_info=True)
    from . import hurricane
    # the simulated IR satellite in every run (its anvils, overshooting tops and cold rings), not only hurricanes
    try:
        out["ir"] = _encode(hurricane.ir_brightness(patch), "ir")
    except Exception:                                    # a state without what it needs: no IR, never no frame
        log.debug("no IR for patch %s", patch.id, exc_info=True)
    ocean = getattr(env, "ocean", None)
    if ocean is not None:
        sst, water = ocean.maps(patch, env.clock)
        out["sst"] = _encode(sst - 273.15, "sst", water)
        out["slp"] = _encode(hurricane.surface_pressure(env, st) / 100.0, "slp")
        out["wind10"] = _encode(hurricane.ten_metre_wind(env, st), "wind10")
    return out


def _layer_edges(z):
    """Layer thicknesses (m) of levels at heights z (host array)."""
    z = np.asarray(z, dtype=float)
    zw = np.empty(len(z) + 1)
    zw[1:-1] = 0.5 * (z[1:] + z[:-1])
    zw[0] = z[0] - 0.5 * (z[1] - z[0])
    zw[-1] = z[-1] + 0.5 * (z[-1] - z[-2])
    return np.diff(zw)


def derived_products(fields, z_h) -> dict:
    """GR2Analyst-style derived products from a patch's 3-D reflectivity (dBZ), temperature (K) and KDP:
    MESH (in, Witt et al. 1998, after warnings_auto.MESH_DBZ_BIAS), VIL (kg/m2, Greene & Clark 1972, dBZ capped at
    56), 18 dBZ echo tops (km above the ground) and the 1 km AGL KDP (deg/km, where the echo is 20+ dBZ)."""
    import cupy as cp
    from .warnings_auto import MESH_DBZ_BIAS
    dbz = fields.dbz
    nz = dbz.shape[0]
    z = np.asarray(z_h, dtype=float)[:nz]
    dh = _layer_edges(z)
    dhc = cp.asarray(dh, dtype=cp.float32)[:, None, None]
    out = {}
    # VIL
    zc = cp.minimum(dbz, 56.0)
    zlin = cp.where(dbz > 0.0, 10.0 ** (0.1 * zc), 0.0)
    vil = (3.44e-6 * zlin ** (4.0 / 7.0) * dhc).sum(axis=0)
    out["vil"] = _encode(vil, "vil", vil >= 0.5)
    # echo tops: the highest level at 18+ dBZ, interpolated to the 18 dBZ crossing above it
    hit = dbz >= 18.0
    anyhit = hit.any(axis=0)
    ktop = (nz - 1) - cp.argmax(hit[::-1], axis=0)
    zt = cp.asarray(z, dtype=cp.float32)
    k1 = cp.minimum(ktop + 1, nz - 1)
    d0 = cp.take_along_axis(dbz, ktop[None], axis=0)[0]
    d1 = cp.take_along_axis(dbz, k1[None], axis=0)[0]
    frac = cp.where((k1 > ktop) & (d0 > d1), cp.clip((d0 - 18.0) / cp.maximum(d0 - d1, 1e-3), 0.0, 1.0), 0.0)
    top = zt[ktop] + frac * (zt[k1] - zt[ktop])
    out["et"] = _encode(top / 1000.0, "et", anyhit)
    # MESH, with the freezing and -20 C heights from the patch's mean temperature profile
    T = getattr(fields, "T", None)
    if T is not None:
        tm = cp.asnumpy(T.mean(axis=(1, 2))).astype(float) - 273.15
        def height_of(tc):
            below = np.nonzero(tm <= tc)[0]
            if not len(below):
                return None
            k = int(below[0])
            return float(z[0]) if k == 0 else float(np.interp(tc, [tm[k], tm[k - 1]], [z[k], z[k - 1]]))
        h0, h20 = height_of(0.0), height_of(-20.0)
        if h0 is not None and h20 is not None and h20 > h0:
            wt = np.clip((z - h0) / (h20 - h0), 0.0, 1.0)
            use = np.nonzero(wt > 0.0)[0]
            if len(use):
                zz = dbz[use] - cp.float32(MESH_DBZ_BIAS)
                e = 5.0e-6 * 10.0 ** (0.084 * zz) * cp.clip((zz - 40.0) / 10.0, 0.0, 1.0)
                shi = 0.1 * (e * cp.asarray((wt[use] * dh[use])[:, None, None], dtype=cp.float32)).sum(axis=0)
                mesh = 2.54 * cp.sqrt(cp.maximum(shi, 0.0)) / 25.4
                out["mesh"] = _encode(mesh, "mesh", mesh >= 0.1)
    # KDP at 1 km above the ground
    kdp = getattr(fields, "kdp", None)
    if kdp is not None:
        k1k = int(np.clip(np.searchsorted(z, 1000.0) - 1, 0, nz - 2))
        t1 = float((1000.0 - z[k1k]) / (z[k1k + 1] - z[k1k]))
        kd = kdp[k1k] * (1 - t1) + kdp[k1k + 1] * t1
        d1k = dbz[k1k] * (1 - t1) + dbz[k1k + 1] * t1
        out["kdp"] = _encode(kd, "kdp", d1k >= 20.0)
    return out


def pack_frame_product(t: float, name: str, patches: list) -> bytes:
    """Binary payload: u32 header length, JSON header, then each patch's codes.
    ``patches``: list of (rect_json, uint8 array)."""
    import json
    header = {"t": t, "product": name, "codec": CODECS[name][:3], "patches": []}
    blobs = []
    off = 0
    for meta, arr in patches:
        m = dict(meta)
        m["offset"] = off
        header["patches"].append(m)
        b = np.ascontiguousarray(arr).tobytes()
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode()
    pad = (-(4 + len(hj))) % 4
    return len(hj + b" " * pad).to_bytes(4, "little") + hj + b" " * pad + b"".join(blobs)


def compress(b: bytes) -> bytes:
    return zlib.compress(b, 1)
