"""Automatic warnings, the way a forecaster would issue them on the run's storms: a polygon downstream
along each storm's motion, valid for a while, for

* SPS  special weather statement: strong, not yet severe (40+ mph wind, half-inch hail)
* SVR  severe thunderstorm warning: 58+ mph wind or 1"+ hail; Considerable from 70 mph / 1.75",
       Destructive from 80 mph / 2.75"
* TOR  tornado warning: radar indicated (strong low-level rotation under a mature storm) or observed
       (a confirmed tornado); PDS (considerable damage) for an EF2+ tornado; a tornado emergency for
       an EF3+ one heading into a town, or EF4+ anywhere

All of it from the model, every WARN_EVERY s, for storms followed at least MIN_AGE: the lowest level's
peak wind, the 0-3 km reflectivity for hail (Thompson's graupel reads 66-69 dBZ aloft in most storms,
which would make every one a baseball-hail storm), the low-level rotation (radar.lowlevel_vrot) and the tornado tracker's confirmed tornadoes, within
STORM_R of each followed updraft.  A storm keeps its warning while it stays inside the polygon; once it
leaves it, or the warning runs out while it still qualifies, a new one is issued ahead of it.  A tornado
warning is upgraded to PDS / emergency in place, as a severe weather statement would.  Drawn in
GR2Analyst's NWS colours (a colour line in a black casing, heavier as the product escalates) as a
placefile with a TimeRange per warning in the polling feed's clock.

Local changes (2026-12-08), on unless ARHT_WARN_CLASSIC=1 is set before Atmos-WRF starts:
* hail from MESH (Witt et al. 1998): reflectivity weighted by height above the freezing level, up to the
  -20 C level, instead of the 0-3 km maximum.  The model's reflectivity is lowered by MESH_DBZ_BIAS first
  (Thompson's graupel reads hot aloft)
* wind from the storm's gust over the background: how much faster the lowest level's wind is than the
  ambient wind around the storm, counted only in the storm's echo or its cold outflow
* persistence: a storm has to meet a product's threshold PERSIST[kind] looks in a row (one per model minute)
  before it is issued; an observed tornado is warned at once
"""
from __future__ import annotations

import datetime as dt
import math
import random
import time

import numpy as np

WARN_EVERY = 60.0           # s of model time between looks at the storms
STORM_R = 12000.0           # m around each updraft
MS_MPH = 2.23694
MIN_AGE = 600.0             # s a storm has been followed before it is warned
# hail size (in) from the 0-3 km maximum reflectivity (dBZ)
HAIL = ((70.0, 2.75), (67.0, 2.50), (65.0, 1.75), (62.0, 1.25), (60.0, 1.00), (57.0, 0.75), (53.0, 0.50))
RANK = {"SPS": 0, "SVR": 1, "TOR": 2}
# (minutes valid, back half width km, front half width km, km behind the anchor): SPS / SVR around the
# storm's forward-flank precipitation, TOR around the tornado or the low-level rotation
SHAPE = {"SPS": (30, 14.0, 22.0, 12.0), "SVR": (30, 14.0, 24.0, 12.0), "TOR": (20, 5.0, 10.0, 4.0)}
TOR_LEN = (12000.0, 22000.0)    # m: a tornado warning's length ahead of the tornado, whatever the storm's speed
TOR_R = 5000.0              # m: a storm's own low-level rotation, around its updraft (a left split next to a
                            # rotating right mover must not take the neighbour's meso for its own)
TOR_SAME = 10000.0          # m: a tornado warning this close to the circulation already covers it
FFD_R = 25000.0             # m around the updraft where its forward flank's echo is looked for
FFD_DBZ = 40.0              # dBZ at the lowest level: the forward flank's core
TOR_EXTEND = 0.6            # chance a still-tornadic storm's warning is extended in its last 5 minutes
TOR_EXTEND_LEFT = 300.0     # s
TOR_VROT = 12.0             # m/s of low-level Vrot for a radar-indicated tornado warning
TOR_W = 20.0                # m/s: under a mature updraft
TOR_AGE = 1200.0            # s
EMERGENCY_TOWN = 2500       # people: a town an EF3+ tornado is heading into
COLORS = {"SPS": (255, 228, 181), "SVR": (255, 255, 0), "TOR": (255, 0, 0), "TORR": (255, 0, 255),
          # flood products (flood.py), in the NWS's colours
          "FFW": (139, 0, 0), "FLW": (0, 255, 0), "FA": (0, 255, 127)}
# ---- local: MESH hail, gust over background, persistence (ARHT_WARN_CLASSIC=1 restores the original rules)
import os as _os
CLASSIC = _os.environ.get("ARHT_WARN_CLASSIC", "").strip() not in ("", "0")
from .hailcalc import DBZ_BIAS as MESH_DBZ_BIAS    # dB taken off the reflectivity before MESH (hailcalc.py)
MESH_SPS, MESH_SVR = 0.5, 1.0                   # in: special statement, severe
MESH_CONSIDERABLE, MESH_DESTRUCTIVE = 1.75, 2.75
GUST_ADD_MPH = 40.0         # mph the storm must add over the ambient wind for any wind product (SPS / SVR) ...
GUST_ECHO_DBZ = 30.0        # dBZ at the lowest level: inside the storm's echo ...
GUST_COLD_K = -1.0          # ... or in its outflow (lowest level theta' below this, K)
BG_R = 30000.0              # m: the ring around the updraft the ambient wind is taken from
BG_QUIET_DBZ = 15.0         # dBZ: quiet air for the ambient wind (no echo, no outflow)
PERSIST = {"SPS": 3, "SVR": 3, "TOR": 2}        # looks in a row (minutes) before a product is issued
SPS_MAX_MPH, SPS_MAX_HAIL = 55.0, 0.75          # what a special weather statement can say (below severe)
VORTEX_R = 3000.0           # m: winds this close to a tornado or strong near-ground vortex are the TOR's, not a gust
VORTEX_VROT = 25.0          # m/s of low-level Vrot: a near-ground vortex (tornado-strength rotation), detected or not
LAND_MIN = 0.10             # a new polygon needs this share of land (lakes and sea: a marine warning's job, not ours)
WARN_OVER_WATER = _os.environ.get("ARHT_WARN_WATER", "") == "1"     # 1: warn over water too, as before
ROT_SEP = 6000.0            # m: rotation detections closer than this are one circulation
HAIL_SEP = 10000.0          # m: hail icons closer than this are one hail core (the biggest MESH is kept)
PLACEFILE_TEXT = True       # GR2Analyst: the full WarnGen text as each polygon's hover label (warntext.py)
TITLES = {"SPS": "SPECIAL WEATHER STATEMENT", "SVR": "SEVERE THUNDERSTORM WARNING", "TOR": "TORNADO WARNING",
          "FFW": "FLASH FLOOD WARNING", "FLW": "FLOOD WARNING", "FA": "FLOOD ADVISORY"}


def hail_size(dbz: float) -> float:
    return next((s for d, s in HAIL if dbz >= d), 0.0)


def hail_name(inch: float) -> str:
    return {0.5: "half inch", 0.75: "penny size", 1.0: "quarter size", 1.25: "half dollar size", 1.75: "golf ball size",
            2.5: "tennis ball size", 2.75: "baseball size"}.get(inch, f"{inch:.2f} inch")


def mesh_inches(dbz, T, z_h) -> float:
    """Largest MESH (in) over the columns of a (nz, ny, nx) reflectivity box (dBZ) with its temperature (K) on
    levels z_h (m): Witt et al. 1998, SHI = 0.1 * sum W_T(H) E(Z) dH above the freezing level, MESH = 2.54 SHI^0.5 mm.
    The freezing and -20 C heights come from the box's mean temperature profile (the storm's environment)."""
    import cupy as cp
    z = np.asarray(z_h, dtype=float)
    tm = cp.asnumpy(T.mean(axis=(1, 2))).astype(float) - 273.15
    def height_of(tc):
        below = np.nonzero(tm <= tc)[0]
        if not len(below):
            return None
        k = int(below[0])
        if k == 0:
            return float(z[0])
        return float(np.interp(tc, [tm[k], tm[k - 1]], [z[k], z[k - 1]]))
    h0, h20 = height_of(0.0), height_of(-20.0)
    if h0 is None or h20 is None or h20 <= h0:
        return 0.0
    zw = np.empty(len(z) + 1)                      # layer edges for dH
    zw[1:-1] = 0.5 * (z[1:] + z[:-1]); zw[0] = z[0] - 0.5 * (z[1] - z[0]); zw[-1] = z[-1] + 0.5 * (z[-1] - z[-2])
    dh = np.diff(zw)
    wt = np.clip((z - h0) / (h20 - h0), 0.0, 1.0)  # 0 at the freezing level, 1 from -20 C up
    use = np.nonzero(wt > 0.0)[0]
    if not len(use):
        return 0.0
    zz = dbz[use].astype(cp.float32) - cp.float32(MESH_DBZ_BIAS)
    wz = cp.clip((zz - 40.0) / 10.0, 0.0, 1.0)
    e = 5.0e-6 * 10.0 ** (0.084 * zz) * wz          # hail kinetic energy flux (J m-2 s-1)
    shi = 0.1 * (e * cp.asarray((wt[use] * dh[use])[:, None, None], dtype=cp.float32)).sum(axis=0)
    mesh_mm = 2.54 * cp.sqrt(cp.maximum(shi, 0.0))
    return float(mesh_mm.max()) / 25.4


def mesh_name(inch: float) -> str:
    """The NWS size name for a MESH value (rounded down to the nearest standard size)."""
    sizes = ((2.75, 2.75), (2.5, 2.5), (1.75, 1.75), (1.25, 1.25), (1.0, 1.0), (0.75, 0.75), (0.5, 0.5))
    return hail_name(next((v for t_, v in sizes if inch >= t_), 0.0)) if inch >= 0.5 else ""


def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    n, c = len(poly), False
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


class WarningCenter:
    def __init__(self, sim):
        self.sim = sim
        self.items: list[dict] = []
        self.floods: list[dict] = []    # flash flood warnings, flood advisories, flood warnings (flood.py)
        self._etns: dict = {}           # (office, kind) -> its last number (etn)
        self._next = 1
        self._last = -1e9
        self._rng = random.Random(int(sim.settings.get("seed", 1) or 1) * 31 + 7)
        self.rm = None              # the Bunkers right mover: a storm's motion until its track gives one
        self._streak: dict = {}     # (storm, kind) -> looks in a row at that product or higher (PERSIST)
        self._text = None           # warntext.WarnText: each product's WarnGen-style text (made on first use)
        self._marine: set = set()   # storms already noted as over water (_issue)
        self.rot: dict = {}         # storm -> its latest rotation detection (rotation.py: MDA circle, TDA TVS)
        self.hail: dict = {}        # storm -> its latest hail detection (POH, POSH, MESH; hail_json, the hail icons)
        self._announced = CLASSIC    # the run log's one line about the local warning rules (first step)

    def _motion_default(self):
        if self.rm is None:
            try:
                from .sounding import diagnostics
                self.rm = tuple(diagnostics(self.sim.sounding, south=getattr(self.sim, "south", False))["rm"])
            except Exception:
                self.rm = (10.0, 5.0)
        return self.rm

    # ------------------------------------------------------------ the storms
    def _assess(self, fields: dict, t: float) -> list[dict]:
        import cupy as cp
        from . import radar as rd
        sim, eng = self.sim, self.sim.engine
        self._motion_default()
        z_h = np.asarray(sim.env.z_h)
        k2, k7 = 0, int(np.searchsorted(z_h, 3000.0))
        vrots = {}
        out = []
        tors = [c for c in sim.tornadoes.items if c.found and c.seen >= rd.TORNADO_CONFIRM]
        live = [tr for tr in eng.tracks.live if t - tr.last[0] <= 180.0]
        # each tornado belongs to the nearest storm only
        owner = {}
        for c in tors:
            near = min(live, key=lambda tr: math.hypot(c.x - tr.last[1], c.y - tr.last[2]), default=None)
            if near is not None and math.hypot(c.x - near.last[1], c.y - near.last[2]) < STORM_R:
                owner.setdefault(near.id, []).append(c)
        for tr in eng.tracks.live:
            lt, x, y, w = tr.last
            if t - lt > 180.0 or t - tr.born < MIN_AGE:
                continue
            f = next((q for q in fields.values() if q.x0 <= x < q.x0 + q.nx * q.dx and q.y0 <= y < q.y0 + q.ny * q.dx), None)
            if f is None:
                continue
            dx = f.dx
            i, j, n = int((x - f.x0) / dx), int((y - f.y0) / dx), int(STORM_R / dx)
            sl = (slice(max(j - n, 0), j + n + 1), slice(max(i - n, 0), i + n + 1))
            wind = float(cp.hypot(f.uc[0][sl], f.vc[0][sl]).max())
            dbz = float(f.dbz[k2:k7 + 1][(slice(None),) + sl].max())
            gust, gust_total, mesh = wind, wind, 0.0
            if not CLASSIC:
                # the ambient wind: the lowest level's median wind over quiet air in a ring around the storm
                nb = int(BG_R / dx)
                sb = (slice(max(j - nb, 0), j + nb + 1), slice(max(i - nb, 0), i + nb + 1))
                u0, v0, d0 = f.uc[0][sb], f.vc[0][sb], f.dbz[0][sb]
                quiet = d0 < BG_QUIET_DBZ
                th0 = getattr(f, "thp0", None)
                if th0 is not None:
                    quiet = quiet & (th0[sb] > GUST_COLD_K)
                if int(quiet.sum()) >= 20:
                    ub, vb = float(cp.median(u0[quiet])), float(cp.median(v0[quiet]))
                else:
                    env = sim.env
                    ub, vb = float(np.asarray(env.u_ground)[0]), float(np.asarray(env.v_ground)[0])
                bg = math.hypot(ub, vb)
                spd = cp.hypot(f.uc[0][sl], f.vc[0][sl])
                storm = f.dbz[0][sl] >= GUST_ECHO_DBZ
                if th0 is not None:
                    storm = storm | (th0[sl] <= GUST_COLD_K)
                # not the tornado's own winds: leave out VORTEX_R around every tornado the tracker has found
                # (confirmed or not) and around tornado-strength near-ground rotation (an SVR is for outflow)
                try:
                    if id(f) not in vrots:
                        vrots[id(f)] = rd.lowlevel_vrot(f.uc, f.vc, z_h, dx, getattr(f, "cyc", 1.0))
                    vr = vrots[id(f)][sl]
                    ny_, nx_ = spd.shape
                    xs = f.x0 + (sl[1].start + cp.arange(nx_) + 0.5) * dx
                    ys = f.y0 + (sl[0].start + cp.arange(ny_) + 0.5) * dx
                    near = cp.zeros(spd.shape, dtype=bool)
                    for c in sim.tornadoes.items:
                        if getattr(c, "found", False):
                            near |= ((xs[None, :] - c.x) ** 2 + (ys[:, None] - c.y) ** 2) <= VORTEX_R ** 2
                    strong = vr >= VORTEX_VROT
                    if bool(strong.any()):
                        n_ = max(int(math.ceil(VORTEX_R / dx)), 1)
                        try:                                    # GPU: dilate by a disc of VORTEX_R
                            from cupyx.scipy import ndimage as _nd
                            yy, xx = np.mgrid[-n_:n_ + 1, -n_:n_ + 1]
                            disc = cp.asarray((xx * xx + yy * yy) * dx * dx <= VORTEX_R ** 2)
                            near |= _nd.binary_dilation(strong, structure=disc)
                            strong = None
                        except Exception:
                            pass
                    if strong is not None and bool(strong.any()):
                        js, is_ = (a_.tolist() for a_ in cp.nonzero(strong))
                        step_ = max(len(js) // 200, 1)          # a few hundred cells at most
                        for jv, iv in list(zip(js, is_))[::step_]:
                            near |= ((cp.arange(nx_)[None, :] - iv) ** 2 + (cp.arange(ny_)[:, None] - jv) ** 2) * dx * dx \
                                <= VORTEX_R ** 2
                    storm = storm & ~near
                except Exception:
                    pass
                excess = cp.where(storm, spd - bg, -1e9)
                k_best = int(cp.argmax(excess))
                gust = max(float(excess.ravel()[k_best]), 0.0)          # the storm's own gust over the ambient
                gust_total = float(spd.ravel()[k_best]) if gust > 0.0 else bg
                try:
                    from . import hailcalc
                    blk, zz = f.dbz[(slice(None),) + sl], z_h[:f.dbz.shape[0]]
                    h0, h20 = hailcalc.levels(f.T[(slice(None),) + sl], zz)
                    s_ = hailcalc.shi(blk, zz, h0, h20)
                    kb = int(cp.argmax(s_))
                    mesh = float(hailcalc.mesh(s_).ravel()[kb])
                    posh_ = float(hailcalc.posh(s_, h0).ravel()[kb])
                    poh_ = float(hailcalc.poh(blk, zz, h0).max())
                    jj, ii = divmod(kb, s_.shape[1])
                    hx = f.x0 + (sl[1].start + ii + 0.5) * dx
                    hy = f.y0 + (sl[0].start + jj + 0.5) * dx
                    self.hail[tr.id] = dict(storm=tr.id, t=t, x=hx, y=hy, poh=poh_, posh=posh_, mesh=mesh)
                except Exception:
                    mesh = 0.0
            if id(f) not in vrots:
                vrots[id(f)] = rd.lowlevel_vrot(f.uc, f.vc, z_h, dx, getattr(f, "cyc", 1.0))
            nr = max(int(TOR_R / dx), 1)
            vrot = float(vrots[id(f)][max(j - nr, 0):j + nr + 1, max(i - nr, 0):i + nr + 1].max())   # cyclonic only
            tor = owner.get(tr.id, [])
            try:                                            # MDA / TDA-style rotation icons (rotation.py)
                from . import rotation
                rdet = rotation.detect(f, z_h, x, y, tr.id, t)
                if rdet is not None:
                    self.rot[tr.id] = rdet
                else:
                    self.rot.pop(tr.id, None)
            except Exception:
                pass
            twind = max((c.ve if c.ve is not None else rd.DEBRIS_V0 + c.s * (rd.DEBRIS_V1 - rd.DEBRIS_V0)) for c in tor) if tor else 0.0
            vx, vy = tr.velocity(default=self.rm)
            # the forward flank: the reflectivity-weighted middle of the lowest level's 40+ dBZ echo near it
            nf = int(FFD_R / dx)
            j0, i0 = max(j - nf, 0), max(i - nf, 0)
            low = f.dbz[0][j0:j + nf + 1, i0:i + nf + 1]
            zl = cp.where(low >= FFD_DBZ, 10.0 ** (0.1 * low), 0.0)
            tot = float(zl.sum())
            if tot > 0.0:
                jj, ii = cp.mgrid[0:low.shape[0], 0:low.shape[1]]
                cx = f.x0 + (i0 + float((zl * ii).sum()) / tot + 0.5) * dx
                cy = f.y0 + (j0 + float((zl * jj).sum()) / tot + 0.5) * dx
            else:
                cx, cy = x, y
            # a tornado warning sits on the tornado, else on the storm's updraft and its rotation
            best = max(tor, key=lambda c: c.s) if tor else None
            tx, ty = (best.x, best.y) if best is not None else (x, y)
            out.append(dict(storm=tr.id, x=x, y=y, vx=vx, vy=vy, w=w, age=t - tr.born, wind=wind, dbz=dbz,
                            gust=gust, gust_total=gust_total, mesh=mesh,
                            hail=hail_size(dbz), vrot=vrot, tornado=bool(tor), twind=twind, cx=cx, cy=cy,
                            tx=float(tx), ty=float(ty)))
        return out

    # ------------------------------------------------------------ products
    def _product(self, s: dict) -> tuple[str, list] | None:
        k = self.sim.storm_scale(s["x"], s["y"])          # low-CAPE storms: sim.STORM_W_GAIN
        if s["tornado"] or (s["vrot"] >= TOR_VROT and s["w"] >= TOR_W * k and s["age"] >= TOR_AGE * k):
            tags = ["observed" if s["tornado"] else "radar indicated"]
            if s["tornado"] and s["twind"] >= 50.0:
                tags.append("PDS")
            return "TOR", tags
        if not CLASSIC:
            # winds: the total gust a station would feel (the same number the text gives), counted only when the
            # storm itself adds GUST_ADD_MPH or more over the ambient wind (strong ambient flow alone warns nothing)
            mph = s["gust_total"] * MS_MPH if s["gust"] * MS_MPH >= GUST_ADD_MPH else 0.0
            hail = s["mesh"]
            if mph >= 58 or hail >= MESH_SVR:
                tag = ("destructive" if (mph >= 80 or hail >= MESH_DESTRUCTIVE) else
                       "considerable" if (mph >= 70 or hail >= MESH_CONSIDERABLE) else "")
                return "SVR", [tag] if tag else []
            if mph >= 40 or hail >= MESH_SPS:
                return "SPS", []
            return None
        mph, hail = s["wind"] * MS_MPH, s["hail"]
        if mph >= 58 or hail >= 1.0:
            tag = "destructive" if (mph >= 80 or hail >= 2.75) else "considerable" if (mph >= 70 or hail >= 1.75) else ""
            return "SVR", [tag] if tag else []
        if mph >= 40 or hail >= 0.5:
            return "SPS", []
        return None

    def _polygon(self, kind: str, s: dict) -> np.ndarray:
        minutes, hb, hf, behind = SHAPE[kind]
        ax, ay = (s["tx"], s["ty"]) if kind == "TOR" else (s["cx"], s["cy"])
        sp = math.hypot(s["vx"], s["vy"])
        ux, uy = (s["vx"] / sp, s["vy"] / sp) if sp > 1.0 else (self.rm[0] / max(math.hypot(*self.rm), 1e-6),
                                                                self.rm[1] / max(math.hypot(*self.rm), 1e-6))
        if kind == "TOR":
            L = min(max(0.7 * max(sp, 8.0) * minutes * 60.0, TOR_LEN[0]), TOR_LEN[1])
        else:
            L = max(sp, 8.0) * minutes * 60.0 + 10000.0
        nx, ny = -uy, ux
        bx, by = ax - ux * behind * 1000.0, ay - uy * behind * 1000.0
        fx, fy = ax + ux * L, ay + uy * L
        return np.array([[bx + nx * hb * 1e3, by + ny * hb * 1e3], [fx + nx * hf * 1e3, fy + ny * hf * 1e3],
                         [fx - nx * hf * 1e3, fy - ny * hf * 1e3], [bx - nx * hb * 1e3, by - ny * hb * 1e3]])

    def _emergency(self, poly: np.ndarray, s: dict) -> bool:
        if s["twind"] >= 74.0:
            return True
        if s["twind"] < 61.0:
            return False
        towns = getattr(self.sim.env, "towns", None)
        if towns is None or not len(towns):
            return False
        big = towns[towns[:, 2] >= EMERGENCY_TOWN]
        return any(_inside(poly, float(tx), float(ty)) for tx, ty, _ in big)

    def step(self, fields: dict, t: float) -> None:
        if t - self._last < WARN_EVERY:
            return
        self._last = t
        now = time.time()
        if not self._announced:
            self._announced = True
            self.sim.engine.note("warning", f"warnings: MESH hail (reflectivity -{MESH_DBZ_BIAS:g} dB), gust over "
                                            f"background, persistence {PERSIST['SPS']}/{PERSIST['SVR']}/{PERSIST['TOR']} min")
        for w in self.items:                              # run out
            if w["active"] and t >= w["t1"]:
                w["active"], w["wall1"] = False, now
        try:
            storms = self._assess(fields, t)
        except Exception as exc:                          # never stop a run over a warning
            self.sim.engine.note("warning", f"warnings skipped this minute: {exc}")
            return
        seen = {s["storm"] for s in storms}
        if not CLASSIC:
            self._streak = {k: v for k, v in self._streak.items() if k[0] in seen}
        for s in storms:
            got = self._product(s)
            if not CLASSIC:
                raw = got
                got = self._persist(s, got)
                if got is not None and got[0] == "SPS" and raw is not None and raw[0] != "SPS":
                    # held at SPS while it builds (PERSIST): it says what an SPS says, not the severe numbers
                    cap = SPS_MAX_MPH / MS_MPH
                    s = dict(s, gust_total=min(s["gust_total"], cap), mesh=min(s["mesh"], SPS_MAX_HAIL),
                             hail=min(s.get("hail", 0.0), SPS_MAX_HAIL), wind=min(s["wind"], cap))
            if got is None:
                continue
            kind, tags = got
            px, py = (s["tx"], s["ty"]) if kind == "TOR" else (s["cx"], s["cy"])
            mine = [w for w in self.items if w["active"] and w["storm"] == s["storm"] and w["kind"] == kind]
            # a storm already inside a warning of this kind (or a higher one, for SPS / SVR) is covered by
            # it, whichever storm it was issued for: one polygon for a cluster, as forecasters draw them
            cover = [w for w in self.items if w["active"] and (_inside(w["poly"], px, py) or (
                         kind == "TOR" and w["kind"] == "TOR"
                         and math.hypot(w["anchor"][0] - px, w["anchor"][1] - py) < TOR_SAME))
                     and (w["kind"] == kind or (kind != "TOR" and RANK[w["kind"]] > RANK[kind]))]
            home = self._home(mine, px, py)
            if cover and home is None:
                if kind == "TOR":
                    mine = [w for w in cover if w["kind"] == "TOR"]
                else:
                    continue
            # an upgrade ends the storm's lower products (its SPS once it is warned, both once a tornado is)
            for low in self.items:
                if low["active"] and low["storm"] == s["storm"] and RANK[low["kind"]] < RANK[kind]:
                    self._end(low, now)
            home = self._home(mine, px, py)
            if home is not None:
                w = home
                new_tags = self._merged_tags(kind, w["tags"], tags, w["poly"], s)
                if kind == "TOR" and w["t1"] - t <= TOR_EXTEND_LEFT and self._rng.random() < TOR_EXTEND:
                    self._issue(kind, sorted(set(new_tags) | {"extended"}), s, t, now, replaces=w)
                elif self._rank_tags(kind, new_tags) > self._rank_tags(kind, w["tags"]):
                    # a higher tag (considerable, destructive, observed, PDS, emergency) is a new warning on
                    # the same polygon until the old one's end; the old one disappears
                    self._issue(kind, new_tags, s, t, now, replaces=w, poly=w["poly"], t1=w["t1"])
                # else: the product stands as issued (its text and summary), like a real one until its next statement
                continue
            for old in mine:                            # left its polygon: a new one ahead of it
                self._end(old, now)
            if kind == "TOR" and self._emergency(self._polygon(kind, s), s):
                tags = tags + ["emergency"]
            self._issue(kind, tags, s, t, now)

    def _persist(self, s: dict, got):
        """A product only after PERSIST[kind] looks in a row at it or higher; else the highest that has
        persisted (a storm at SVR for 1 minute but SPS-level for 3 gets the SPS).  An observed tornado at once."""
        sid = s["storm"]
        raw = RANK[got[0]] if got is not None else -1
        for kind, r in RANK.items():
            key = (sid, kind)
            self._streak[key] = self._streak.get(key, 0) + 1 if raw >= r else 0
        if got is not None and got[0] == "TOR" and s["tornado"]:
            return got
        for kind in ("TOR", "SVR", "SPS"):
            if RANK[kind] <= raw and self._streak[(sid, kind)] >= PERSIST[kind]:
                if kind == got[0]:
                    return got
                if kind == "SVR":           # persisted as severe, momentarily more: its severe product
                    mph = s["gust_total"] * MS_MPH if s["gust"] * MS_MPH >= GUST_ADD_MPH else 0.0
                    hail = s["mesh"]
                    tag = ("destructive" if (mph >= 80 or hail >= MESH_DESTRUCTIVE) else
                           "considerable" if (mph >= 70 or hail >= MESH_CONSIDERABLE) else "")
                    return "SVR", [tag] if tag else []
                return kind, []
        return None

    # ------------------------------------------------------------ issuing
    @staticmethod
    def _end(w: dict, now: float) -> None:
        w["active"], w["wall1"] = False, now

    def _land_share(self, poly: np.ndarray) -> float:
        """Share of the polygon over land: the land cover's water and lake (MODIS 17, 21) and, in hurricane
        runs, the sea are water; outside the land-cover data (outside the US) everything counts as land."""
        x0, y0 = poly.min(axis=0); x1, y1 = poly.max(axis=0)
        gx, gy = np.meshgrid(np.linspace(x0, x1, 24), np.linspace(y0, y1, 24))
        px, py = gx.ravel(), gy.ravel()
        ins = np.array([_inside(poly, float(a), float(b)) for a, b in zip(px, py)])
        if not ins.any():
            return 1.0
        px, py = px[ins], py[ins]
        water = np.zeros(px.shape, bool)
        env = self.sim.env
        lc = getattr(env, "landcover", None)
        if lc is not None:
            lat, lon = self.sim.proj.inv(px, py)
            water |= np.isin(lc.category(lat, lon), (17, 21))
        ocean = getattr(env, "ocean", None)
        if ocean is not None:
            try:
                water |= np.asarray(ocean.water(px, py), bool)
            except Exception:
                pass
        return float(1.0 - water.mean())

    def _issue(self, kind: str, tags: list, s: dict, t: float, now: float, replaces: dict | None = None,
               poly=None, t1: float | None = None) -> None:
        fresh = poly is None
        poly = self._polygon(kind, s) if poly is None else poly
        if fresh and not CLASSIC and not WARN_OVER_WATER:
            try:
                land = self._land_share(poly)
            except Exception:
                land = 1.0
            if land < LAND_MIN:                 # over open water: no land warning (marine products are not made)
                if replaces is not None and "extended" in tags:
                    return                      # the old one runs out on its own
                if replaces is not None:
                    self._end(replaces, now)
                if s["storm"] not in self._marine:
                    self._marine.add(s["storm"])
                    self.sim.engine.note("warning", f"storm {s['storm']}: {kind} not issued, its polygon is over "
                                                    f"water ({land:.0%} land)")
                return
        if replaces is not None:
            self._end(replaces, now)
            if fresh:                           # a new polygon: the old one's pieces in other offices go too
                for o in self.items + self.floods:
                    if o["active"] and o.get("family") == replaces.get("family"):
                        self._end(o, now)
        t1 = t + SHAPE[kind][0] * 60.0 if t1 is None else t1
        anchor = (s["tx"], s["ty"]) if kind == "TOR" else (s["cx"], s["cy"])
        if fresh:                               # one warning per office whose area it covers (cwa.py)
            pieces = self.split_cwa(poly, anchor)
        else:                                   # the same polygon: the same office
            pieces = [(replaces.get("office") if replaces is not None else None, poly)]
        family = None
        for n_piece, (office, piece) in enumerate(pieces):
            w = dict(id=self._next, kind=kind, tags=list(tags), storm=s["storm"], t0=t, t1=t1, wall0=now,
                     wall1=None, active=True, poly=piece, anchor=anchor, hazard=self._hazard(kind, s, tags),
                     office=office, etn=self.etn(office, kind))
            if family is None:                  # the storm's own piece keeps the whole polygon for _home
                w["outer"] = poly if fresh else (replaces.get("outer") if replaces is not None else None)
            if family is None:                  # a new polygon starts a family; the same polygon stays in its own
                family = replaces.get("family", w["id"]) if (replaces is not None and not fresh) else w["id"]
            w["family"] = family
            self.items.append(w)
            self._next += 1
            self._write_text(w, s, "svs" if (replaces is not None and "extended" not in tags
                                              and poly is replaces.get("poly")) else "new")
            how = ""
            if replaces is not None and n_piece == 0:
                how = f" (extends #{replaces['id']})" if "extended" in tags else f" (replaces #{replaces['id']})"
            elif n_piece > 0:
                how = f" (its part in another office's area, with #{family})"
            who = f" {office[1]}" if office else ""
            self.sim.engine.note("warning", f"{self.code(w)} #{w['id']}{who} for storm {s['storm']}{how} "
                                            f"({w['hazard']})")

    @staticmethod
    def _home(mine: list, px: float, py: float):
        """The storm's warning it is in: a piece whose polygon has it, or the piece it was issued in while it is
        still inside the polygon as drawn (before the cut at the offices' borders), so a storm in a sliver that
        was cut off is not warned for again every minute."""
        for w in reversed(mine):
            if _inside(w["poly"], px, py):
                return w
        for w in reversed(mine):
            if w.get("outer") is not None and _inside(w["outer"], px, py):
                return w
        return None

    # ------------------------------------------------------------ County Warning Areas (cwa.py)
    def split_cwa(self, poly, home) -> list:
        """[(office (name, id) or None, piece), ...]: a polygon cut along the CWA borders, home's office first."""
        try:
            from . import cwa
            m = cwa.get(self.sim)
            if m is not None:
                return [((m.office(k) if k is not None else None), p) for k, p in m.split(poly, home)]
        except Exception as exc:
            if not getattr(self, "_cwa_failed", False):
                self._cwa_failed = True
                self.sim.engine.note("error", f"County Warning Areas: {exc}")
        return [(None, poly)]

    def etn(self, office, kind: str) -> int:
        """Each office's own number for its products of a kind, counting up through the run (as VTEC's ETN)."""
        key = ((office[1] if office else "---"), kind)
        self._etns[key] = self._etns.get(key, 0) + 1
        return self._etns[key]

    # ------------------------------------------------------------ for flood.py's products
    def new_id(self) -> int:
        self._next += 1
        return self._next - 1

    @staticmethod
    def now() -> float:
        return time.time()

    def end(self, w: dict) -> None:
        self._end(w, time.time())

    def save_text(self, w: dict) -> None:
        try:
            d = getattr(self.sim, "run_dir", None)
            if d is not None and w.get("text"):
                d = d / "warnings"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{w['id']:04d}_{self.code(w)}.txt").write_text(w["text"], encoding="utf-8")
        except Exception:
            pass

    def _write_text(self, w: dict, s: dict, how: str) -> None:
        """The product's WarnGen-style text (warntext.py) on the warning, and as a file in the run's warnings/."""
        try:
            if self._text is None:
                try:
                    from .warntext import WarnText
                except ImportError:
                    # a module added while Atmos-WRF ran: Python's cached list of the folder may not have it yet
                    import importlib
                    importlib.invalidate_caches()
                    from .warntext import WarnText
                self._text = WarnText(self.sim)
            w["text"] = self._text.product(w, s, how)
            w["headline"] = next((ln for ln in w["text"].splitlines()
                                  if ln and not ln.startswith("BULLETIN")), self.code(w))
            d = getattr(self.sim, "run_dir", None)
            if d is not None:
                d = d / "warnings"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{w['id']:04d}_{self.code(w)}.txt").write_text(w["text"], encoding="utf-8")
        except Exception as exc:                          # never stop a run over the wording
            self.sim.engine.note("warning", f"no text for warning #{w['id']}: {exc}")

    def hail_json(self, t: float | None = None) -> list:
        """The hail detections of the storms looked at in the last 3 minutes (km, like the warnings' polygons):
        the map's and GR2Analyst's hail icons.  Only storms with a 10 %+ POH."""
        t = self._last if t is None else t
        recent = sorted((h for h in self.hail.values() if t - h["t"] <= 180.0 and h["poh"] >= 10.0),
                        key=lambda h: (-h["mesh"], -h["posh"], -h["poh"]))
        kept = []
        for h in recent:            # one icon per hail core: split / overlapping storm tracks share theirs (HAIL_SEP)
            if all(math.hypot(h["x"] - k["x"], h["y"] - k["y"]) >= HAIL_SEP for k in kept):
                kept.append(h)
        return [dict(storm=h["storm"], x=round(h["x"] / 1000, 2), y=round(h["y"] / 1000, 2), poh=h["poh"],
                     posh=h["posh"], mesh=round(h["mesh"], 2)) for h in kept]

    def _rot_recent(self, t: float | None = None) -> list:
        """The rotation detections of the storms looked at in the last 2 minutes, one per circulation (split
        storm tracks share one: the strongest within ROT_SEP)."""
        t = self._last if t is None else t
        recent = sorted((r for r in self.rot.values() if t - r["t"] <= 120.0), key=lambda r: -r["rank"])
        kept = []
        for r in recent:                               # mesocyclones: one per circulation
            if all(math.hypot(r["x"] - k["x"], r["y"] - k["y"]) >= ROT_SEP for k in kept):
                kept.append(r)
        try:                                           # TVS: the tornado tracker's tornadoes (rotation.tvs_list)
            from . import rotation
            kept += rotation.tvs_list(self.sim, t)
        except Exception:
            pass
        return kept

    def rot_json(self, t: float | None = None) -> list:
        """The rotation icons (km, like the hail icons): the map's and GR2Analyst's MDA circles and TVS triangles."""
        return [dict(r, x=round(r["x"] / 1000, 2), y=round(r["y"] / 1000, 2)) for r in self._rot_recent(t)]

    def rot_placefile(self, proj, refresh: int = 15) -> str:
        from . import rotation
        return rotation.placefile(self._rot_recent(), proj, refresh)

    def hail_placefile(self, proj, refresh: int = 15) -> str:
        """GRLevelX placefile: the HDA's hail icons -- an upright triangle (flat side over the MESH) at each hail cell, outlined below 50 %
        POSH and filled from 50 %, sized by MESH, with POH / POSH / MESH on hover, as GR2Analyst draws its own."""
        lines = ["; Atmos-WRF: hail detection (POH, POSH, MESH; hailcalc.py)", "Title: Atmos-WRF hail",
                 f"RefreshSeconds: {int(refresh)}", "Threshold: 999", 'Font: 1, 12, 1, "Arial"']
        for h in self.hail_json():
            lat, lon = (float(v) for v in proj.inv(h["x"] * 1000, h["y"] * 1000))
            r = 2.0 + 1.6 * min(h["mesh"], 4.0)                     # km: the triangle's half width
            dlat = r / 111.0
            dlon = r / (111.0 * max(np.cos(np.radians(lat)), 0.2))
            pts = [(lat - 0.6 * dlat, lon - dlon), (lat - 0.6 * dlat, lon + dlon), (lat + dlat, lon)]
            label = (f"Hail - storm {h['storm']}\\nPOH {h['poh']:.0f}%  POSH {h['posh']:.0f}%\\n"
                     f"MESH {h['mesh']:.2f} in")
            col = "0 255 0" if h["posh"] >= 50 else "255 255 255"
            if h["posh"] >= 50:
                lines.append(f"Color: {col}")
                lines.append("Polygon:")
                lines += [f"{a:.4f},{b:.4f},{col},255" for a, b in pts]
                lines.append("End:")
            lines.append("Color: 0 0 0")
            lines.append(f'Line: 4, 0, "{label}"')
            lines += [f"{a:.4f},{b:.4f}" for a, b in pts + pts[:1]]
            lines.append("End:")
            lines.append(f"Color: {col}")
            lines.append(f'Line: 2, 0, "{label}"')
            lines += [f"{a:.4f},{b:.4f}" for a, b in pts + pts[:1]]
            lines.append("End:")
            if h["mesh"] >= 0.5:
                lines.append(f'Text: {lat - 0.6 * dlat - 1.4 / 111.0:.4f},{lon:.4f}, 1, "{h["mesh"]:.2f}"')
        return "\n".join(lines) + "\n"

    def text_of(self, wid: int) -> str | None:
        w = next((w for w in self.items + self.floods if w["id"] == wid), None)
        return None if w is None else w.get("text")

    def _merged_tags(self, kind: str, old: list, new: list, poly, s: dict) -> list:
        up = set(old) | set(new)
        up.discard("extended")
        if kind == "TOR":
            if "observed" in up:
                up.discard("radar indicated")
            if self._emergency(poly, s):
                up.add("emergency")
        elif kind == "SVR" and "destructive" in up:
            up.discard("considerable")
        return sorted(up)

    @staticmethod
    def _rank_tags(kind: str, tags: list) -> int:
        if kind == "TOR":
            return 3 if "emergency" in tags else 2 if "PDS" in tags else 1 if "observed" in tags else 0
        if kind == "SVR":
            return 2 if "destructive" in tags else 1 if "considerable" in tags else 0
        return 0

    @staticmethod
    def _hazard(kind: str, s: dict, tags: list) -> str:
        if CLASSIC:
            mph = int(round(s["wind"] * MS_MPH / 5.0) * 5)
            hail = hail_name(s["hail"]) + " hail" if s["hail"] else ""
        else:
            # the gust a station would feel (ambient + the storm's own), if the storm adds 40+ mph-worth; MESH hail
            mph = int(round(s["gust_total"] * MS_MPH / 5.0) * 5) if s["gust"] * MS_MPH >= 40 else 0
            name = mesh_name(s["mesh"])
            hail = f"{name} hail (MESH {s['mesh']:.2f} in)" if name else ""
        if kind == "TOR":
            return ("tornado" + (" (observed)" if "observed" in tags else " (radar indicated rotation)")
                    + (f", {hail}" if hail else ""))
        parts = []
        if mph >= 40:
            parts.append(f"{mph} mph wind gusts")
        if hail:
            parts.append(hail)
        return " and ".join(parts) or "strong winds"

    @staticmethod
    def code(w: dict) -> str:
        if w["kind"] == "FFW":
            return "FFWE" if "catastrophic" in w["tags"] else "FFWC" if "considerable" in w["tags"] else "FFW"
        if w["kind"] in ("FLW", "FA"):
            return w["kind"]
        if w["kind"] == "TOR":
            return "TORE" if "emergency" in w["tags"] else "TORP" if "PDS" in w["tags"] else \
                "TORR" if "observed" in w["tags"] else "TOR"
        if w["kind"] == "SVR":
            return "SVRD" if "destructive" in w["tags"] else "SVRC" if "considerable" in w["tags"] else "SVR"
        return "SPS"

    # ------------------------------------------------------------ output
    def to_json(self) -> list:
        return [dict(id=w["id"], code=self.code(w), kind=w["kind"], tags=w["tags"], storm=w["storm"], t0=w["t0"],
                     t1=w["t1"], active=w["active"], hazard=w["hazard"], has_text="text" in w,
                     headline=w.get("headline", ""), office=(w["office"][1] if w.get("office") else None),
                     etn=w.get("etn"),
                     poly=[[round(float(x) / 1000, 2), round(float(y) / 1000, 2)] for x, y in w["poly"]])
                for w in self.items + self.floods]

    def placefile(self, proj, start_epoch: float, speed: float, refresh: int = 15) -> str:
        """GRLevelX placefile: every warning of the run, each shown only while it was valid."""
        now = time.time()
        at = lambda e: dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=float(e))   # before 1970 too
        iso = lambda e: at(e).strftime("%Y-%m-%dT%H:%M:%SZ")
        hhmm = lambda tm: at(start_epoch + tm).strftime("%H%MZ")
        sim_t = float(getattr(self.sim.engine, "t", 0.0)) if self.sim.engine else 0.0
        lines = ["; Atmos-WRF: automatic warnings (SPS, SVR, TOR, PDS, tornado emergency; FFW, flood warning, advisory)",
                 "Title: Atmos-WRF warnings", f"RefreshSeconds: {int(refresh)}", "Threshold: 999"]
        order = {"FA": -3, "FLW": -2, "FFW": -1, "SPS": 0, "SVR": 1, "TOR": 2}
        for w in sorted(self.items + self.floods, key=lambda w: order[w["kind"]]):
            code = self.code(w)
            if w["active"]:
                end = now + max(w["t1"] - sim_t, 0.0) / (speed if speed > 0 else 1.0) + 5.0
            else:
                end = w["wall1"] or now
            tier = {"SPS": 0, "SVR": 1, "SVRC": 2, "SVRD": 3, "TOR": 1, "TORR": 2, "TORP": 3, "TORE": 4,
                    "FA": 0, "FLW": 1, "FFW": 1, "FFWC": 2, "FFWE": 4}[code]
            color = COLORS["TORR" if code in ("TORR", "TORP", "TORE") else w["kind"]]
            width, casing = (2, 1) if tier == 0 else (3, tier if tier < 4 else 3)
            if code in ("TORE", "FFWE"):
                width = 4
            label = (f"{TITLES[w['kind']]}" + (" (EXTENDED)" if "extended" in w["tags"] else "")
                     + (" - PARTICULARLY DANGEROUS SITUATION" if code == "TORP" else "")
                     + (" - TORNADO EMERGENCY" if code == "TORE" else "")
                     + (f" ({w['tags'][0].upper()})" if code in ("SVRC", "SVRD") else "")
                     + (f"\\n{w['office'][1]} " if w.get("office") else "\\n")
                     + (f"Storm {w['storm']}" if w["storm"] is not None else "Flooding")
                     + f", #{w['id']}  {hhmm(w['t0'])} - {hhmm(w['t1'])}\\nHAZARD...{w['hazard']}")
            if PLACEFILE_TEXT and w.get("text"):
                body = w["text"].split("$$")[0].rstrip().replace('"', "'").replace("\\", "/")
                label = "\\n".join(ln.rstrip() for ln in body.splitlines())
            lat, lon = proj.inv(w["poly"][:, 0], w["poly"][:, 1])
            pts = [f"{float(a):.4f},{float(b):.4f}" for a, b in zip(lat, lon)] + [f"{float(lat[0]):.4f},{float(lon[0]):.4f}"]
            lines.append(f"TimeRange: {iso(w['wall0'])} {iso(end)}")
            lines.append("Color: 0 0 0")
            lines.append(f'Line: {width + 2 * casing}, 0, "{label}"')
            lines += pts + ["End:"]
            lines.append(f"Color: {color[0]} {color[1]} {color[2]}")
            lines.append(f'Line: {width}, 0, "{label}"')
            lines += pts + ["End:"]
        return "\n".join(lines) + "\n"
