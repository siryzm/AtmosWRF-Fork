"""Flash flood warnings, flood advisories and areal flood warnings from the run's rain against local flash flood
guidance, as an NWS office issues them.  Local addition, 2026-12-11.

Flash flood guidance (FFG) is the rain in 1, 3 or 6 hours that floods small streams and streets at a place.  Real
FFG comes from the River Forecast Centers each day, so the run makes its own on its rain tiles (2 km cells):

* a regional base (1 h): ~1.9" on the Plains and in the Midwest, up to ~2.7" on the humid Gulf Coast and in the
  Southeast, ~1.6" in the Appalachians and the Northeast, ~1.0" in the arid West
* lower over cities (land cover urban: x0.65) and on slopes (terrain: steeper runs off faster)
* lower with wetter soil (Physics tab soil moisture) and a little lower for rain that soaked the ground 6-24
  hours before (8 % an inch, at most 25 %; rain older than a day has drained)
* 3 h guidance = 1.35 x the 1 h, 6 h = 1.65 x (the usual ratios); none over water

Every FLOOD_EVERY s of model time the run's rain over the last 1, 3 and 6 hours (snapshots of sim.rain) is set
against it (the ratio R = the largest of rain / guidance over the three windows) and its current rate:

* Flash flooding is about how fast it falls: the 1 h and 3 h windows decide, the 6 h one only with intense rain in
  the last hour (A1 at 60 %+ of the 1 h guidance and 1"+ an hour falling).  The same rain spread over a day is
  not a flash flood.
* Flash Flood Warning: R >= 1 with heavy rain still falling (RATE_FFW in/h), two looks in a row; a polygon round the
  area (not along a storm's path), 3 h (4 h considerable).  Damage threat CONSIDERABLE at R >= 2 (or 3"+ in an hour,
  or observed flooding at R >= 1.5); a FLASH FLOOD EMERGENCY (CATASTROPHIC) at R >= 3.5 over a town of 2500+
  with flooding observed, or R >= 4.5.  SOURCE "radar indicated", or "observed" once a flash flood storm report
  (reports.py) comes in inside it, which also re-issues it as a Flash Flood Statement.  Still flooding with rain
  falling near its end: a new warning replaces it.
* Flood Advisory: minor urban and small-stream flooding, 0.6 <= R < 1 with 1"+ an hour falling over a town; 90 min.
  A flash flood warning over it ends it.
* Flood Warning (areal): long-duration rain, 12 h of it at 1.5x the 6 h guidance or more with moderate rain still
  falling (a quarter inch an hour, and the last 3 h at 40 % of their guidance) outside any flash flood warning; 6 h.  River flood warnings are not made (no rivers in the model).

The products join the run's warnings (warnings_auto.WarningCenter.floods): the map, the Warnings window, the files
in the run's warnings folder and the warnings.txt placefile.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

MM_IN = 25.4
FLOOD_EVERY = 300.0        # s of model time between looks
SNAP_EVERY = 600.0         # s between rain snapshots
CELL = 2000.0              # m: the guidance's and the checks' cells
RATE_FFW = 0.75            # in/h still falling for a new flash flood warning
RATE_FA = 1.0              # in/h for a flood advisory
PERSIST = 2                # looks in a row before a product
MATCH = 15000.0            # m: the same flooding area from one look to the next
BUF = 4000.0               # m round the flooding cells
MIN_CELLS = 2
MAX_SPAN = 40000.0         # m: a flooding area wider than this is warned in pieces (FFWs are county-sized)
PIECE = 30000.0            # m: the pieces' size
STREAK_W = 6000.0          # m: narrower than this and 4x as long: a seam (_streak)
FFW_MIN = 180.0
FA_MIN = 90.0
FLW_MIN = 360.0
EXTEND_LEFT = 1200.0       # s: still flooding this close to its end, a new warning replaces it


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def base_ffg1(lat, lon):
    """A regional 1 h flash flood guidance (in) before the local adjustments."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    f = 1.9 + 0.8 * _sig((33.5 - lat) / 1.5) * _sig((lon + 99.0) / 2.0)       # Gulf Coast / Southeast: higher
    f -= 0.3 * _sig((lon + 84.0) / 1.5) * _sig((lat - 35.0) / 1.5)            # Appalachians / Northeast
    f -= 0.9 * _sig((-104.0 - lon) / 1.5)                                     # the arid West
    return np.clip(f, 0.7, 3.2)


def _hull(pts: np.ndarray) -> np.ndarray:
    p = sorted(set(map(tuple, pts)))
    if len(p) < 3:
        return np.array(p, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return np.array(lo[:-1] + hi[:-1], float)


def _simplify(poly: np.ndarray, most: int = 10) -> np.ndarray:
    poly = [tuple(p) for p in poly]
    while len(poly) > most:
        n = len(poly)
        areas = []
        for k in range(n):
            a, b, c = poly[k - 1], poly[k], poly[(k + 1) % n]
            areas.append(abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])))
        poly.pop(int(np.argmin(areas)))
    return np.array(poly, float)


def _polygon(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """A warning polygon round flooding cells (their centres): the hull of the cells' corners, BUF further out."""
    h = CELL / 2.0
    pts = np.concatenate([np.stack([xs + a, ys + b], axis=1) for a in (-h, h) for b in (-h, h)])
    hull = _hull(pts)
    cx, cy = float(xs.mean()), float(ys.mean())
    if len(hull) < 3:
        ang = np.radians(np.arange(0, 360, 45))
        return np.stack([cx + 6000 * np.sin(ang), cy + 6000 * np.cos(ang)], axis=1)
    d = hull - [cx, cy]
    r = np.hypot(d[:, 0], d[:, 1])[:, None]
    hull = hull + d / np.maximum(r, 1.0) * BUF
    return _simplify(hull, 10)


class FloodCenter:
    def __init__(self, sim):
        self.sim = sim
        self.snaps: list = []              # (t, {tile: float16 coarse mm}, hourly)
        self._last = -1.0e9
        self._ffg = {}                     # tile -> 1 h guidance (in) before soil / antecedent factors
        self._pending: list = []           # {kind, x, y, n, t}
        self._noted = False
        self._failed = False

    # ------------------------------------------------------------ cells
    def _cfac(self) -> int:
        dx = float(self.sim.env.grid.dx)
        from .products import TRACK_TILE
        c = 1
        while c * 2 * dx <= CELL + 1.0 and TRACK_TILE % (c * 2) == 0:
            c *= 2
        return c

    def _coarse(self, a: np.ndarray, c: int) -> np.ndarray:
        n = a.shape[0] // c
        return a.reshape(n, c, n, c).mean(axis=(1, 3)).astype(np.float32)

    def _centres(self, key, c: int):
        from .products import TRACK_TILE
        dx = float(self.sim.env.grid.dx)
        n = TRACK_TILE // c
        ii = (key[0] * TRACK_TILE + (np.arange(n) + 0.5) * c) * dx
        jj = (key[1] * TRACK_TILE + (np.arange(n) + 0.5) * c) * dx
        return np.meshgrid(ii, jj)

    def _guidance(self, key, c: int) -> np.ndarray:
        """1 h guidance (in) of a tile's cells: region, land cover, slope (cached)."""
        g = self._ffg.get(key)
        if g is not None:
            return g
        sim = self.sim
        X, Y = self._centres(key, c)
        lat, lon = (np.asarray(v, float) for v in sim.proj.inv(X.ravel(), Y.ravel()))
        f = base_ffg1(lat, lon)
        env = sim.env
        lc = getattr(env, "landcover", None)
        if lc is not None:
            try:
                cat = np.asarray(lc.category(lat, lon)).ravel()
                f = np.where(cat == 13, f * 0.65, f)                       # cities: pavement runs off
                f = np.where(np.isin(cat, (17, 21)), np.inf, f)          # open water, lakes: none
            except Exception:
                pass
        ter = getattr(env, "terrain", None)
        if ter is not None:
            try:
                h = 0.5 * CELL
                Xs, Ys = X.ravel(), Y.ravel()
                gx = (ter.msl(Xs + h, Ys) - ter.msl(Xs - h, Ys)) / (2 * h)
                gy = (ter.msl(Xs, Ys + h) - ter.msl(Xs, Ys - h)) / (2 * h)
                slope = np.hypot(np.asarray(gx, float), np.asarray(gy, float))
                f = f * np.clip(1.0 / (1.0 + 8.0 * slope), 0.5, 1.0)     # steep ground: quicker runoff
            except Exception:
                pass
        g = self._ffg[key] = f.reshape(X.shape).astype(np.float32)
        return g

    def _soil(self) -> float:
        ph = (getattr(self.sim, "settings", None) or {}).get("physics", {}) or {}
        sm = float(ph.get("soil_moisture", 0.25) or 0.25)
        return float(np.clip(1.0 + (0.25 - sm) * 1.8, 0.7, 1.25))

    def ffg_at(self, x: float, y: float):
        """(1 h, 3 h, 6 h) guidance (in) at a world point, with today's soil and the run's rain (reports.py)."""
        from .products import TRACK_TILE
        c = self._cfac()
        dx = float(self.sim.env.grid.dx)
        ci, cj = int(x // dx), int(y // dx)
        key = (ci // TRACK_TILE, cj // TRACK_TILE)
        g = self._guidance(key, c)
        n = TRACK_TILE // c
        i, j = min((ci % TRACK_TILE) // c, n - 1), min((cj % TRACK_TILE) // c, n - 1)
        f1 = float(g[j, i]) * self._soil()
        if not math.isfinite(f1):
            return math.inf, math.inf, math.inf
        older = self._older_in(key, j, i)
        f1 *= float(np.clip(1.0 - 0.08 * older, 0.75, 1.0))
        return f1, 1.35 * f1, 1.65 * f1

    def _older_in(self, key, j, i) -> float:
        store = getattr(self.sim, "rain", None)
        if store is None or key not in store.acc or not self.snaps:
            return 0.0
        t = self.snaps[-1][0]
        a6, a24 = self._at(t - 6 * 3600.0, key), self._at(t - 24 * 3600.0, key)
        if a6 is None:
            return 0.0
        return max(float(a6[j, i]) - (float(a24[j, i]) if a24 is not None else 0.0), 0.0) / MM_IN

    # ------------------------------------------------------------ the rain's history
    def _at(self, tau: float, key):
        """A tile's coarse accumulation (mm) as it was at model time tau (the last snapshot at or before it; the
        first one before them all)."""
        best = None
        for t, d, _ in self.snaps:
            if t <= tau + 1.0:
                best = d
            else:
                break
        if best is None and self.snaps:
            best = self.snaps[0][1]
        if best is None:
            return None
        a = best.get(key)
        return None if a is None else a.astype(np.float32)

    def _snapshot(self, t: float, cur: dict) -> None:
        hourly = not self.snaps or int(t // 3600) != int(self.snaps[-1][0] // 3600)
        if not self.snaps or t - self.snaps[-1][0] >= SNAP_EVERY - 1.0:
            self.snaps.append((t, {k: v.astype(np.float16) for k, v in cur.items()}, hourly))
        # 6 h at full rate, then hourly to 24 h
        self.snaps = [s for s in self.snaps if s[0] >= t - 6 * 3600.0 - SNAP_EVERY
                      or (s[2] and s[0] >= t - 24 * 3600.0 - 3600.0)]

    # ------------------------------------------------------------ each look
    def step(self, t: float) -> None:
        if self.snaps and t < self.snaps[-1][0] - 1.0:          # a rollback: the rain's history after it goes
            self.snaps = [s for s in self.snaps if s[0] <= t]
            self._pending = []
            self._last = t - FLOOD_EVERY
        if t - self._last < FLOOD_EVERY:
            return
        self._last = t
        try:
            self._look(t)
        except Exception as exc:                              # never stop a run over a flood product
            if not self._failed:
                self._failed = True
                try:
                    self.sim.engine.note("error", f"flood products: {exc}")
                except Exception:
                    pass

    def _look(self, t: float) -> None:
        sim = self.sim
        wc = sim.warnings
        for w in wc.floods:                                   # run out
            if w["active"] and t >= w["t1"]:
                wc.end(w)
        store = getattr(sim, "rain", None)
        if store is None:
            return
        c = self._cfac()
        cur = {k: self._coarse(a, c) for k, a in store.acc.items() if float(a.max()) >= 0.5}
        self._snapshot(t, cur)
        wet = [k for k, a in cur.items() if float(a.max()) >= 12.7]           # half an inch somewhere
        if not wet:
            return
        if not self._noted:
            self._noted = True
            sim.engine.note("warning", "flood products: flash flood guidance from the region, land cover, slope and "
                                       f"soil moisture (x{self._soil():.2f}); FFW / flood advisory / flood warning")
        from .products import TRACK_TILE
        n = TRACK_TILE // c
        dx = float(sim.env.grid.dx)
        ti0 = min(k[0] for k in wet) - 1; ti1 = max(k[0] for k in wet) + 1
        tj0 = min(k[1] for k in wet) - 1; tj1 = max(k[1] for k in wet) + 1
        W, H = (ti1 - ti0 + 1) * n, (tj1 - tj0 + 1) * n
        A = {w: np.zeros((H, W), np.float32) for w in ("now", "1", "3", "6", "12", "rate")}
        F1 = np.full((H, W), np.inf, np.float32)
        OLD = np.zeros((H, W), np.float32)
        rate_dt = None
        for tj in range(tj0, tj1 + 1):
            for ti in range(ti0, ti1 + 1):
                key = (ti, tj)
                a = cur.get(key)
                if a is None:
                    continue
                sl = (slice((tj - tj0) * n, (tj - tj0 + 1) * n), slice((ti - ti0) * n, (ti - ti0 + 1) * n))
                A["now"][sl] = a
                for wname, hrs in (("1", 1), ("3", 3), ("6", 6), ("12", 12)):
                    old = self._at(t - hrs * 3600.0, key)
                    A[wname][sl] = a - (old if old is not None else 0.0)
                prev_t = max((s[0] for s in self.snaps if s[0] <= t - 540.0), default=None)
                if prev_t is not None:
                    old = self._at(prev_t, key)
                    A["rate"][sl] = a - (old if old is not None else 0.0)
                    rate_dt = t - prev_t
                F1[sl] = self._guidance(key, c)
                old6, old24 = self._at(t - 6 * 3600.0, key), self._at(t - 24 * 3600.0, key)
                if old6 is not None:                       # rain 6-24 h ago (older has drained away)
                    OLD[sl] = old6 - (old24 if old24 is not None else 0.0)
        if rate_dt is None or rate_dt <= 0:
            return
        for k in A:
            A[k] = np.maximum(A[k], 0.0) / MM_IN
        OLD = np.maximum(OLD, 0.0) / MM_IN
        rate = A["rate"] * 3600.0 / rate_dt
        f1 = F1 * self._soil() * np.clip(1.0 - 0.08 * OLD, 0.75, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r1 = np.nan_to_num(A["1"] / f1, nan=0.0, posinf=0.0)
            r3 = np.nan_to_num(A["3"] / (1.35 * f1), nan=0.0, posinf=0.0)
            r6 = np.nan_to_num(A["6"] / (1.65 * f1), nan=0.0, posinf=0.0)
            r3_now = r3
            R12 = np.nan_to_num(A["12"] / (1.65 * f1), nan=0.0, posinf=0.0)
        # flash flooding is about rate: the 6 h window only counts with intense rain in the last hour
        intense = (r1 >= 0.6) & (rate >= 1.0)
        R = np.maximum(np.maximum(r1, r3), np.where(intense, r6, 0.0))
        X = (ti0 * TRACK_TILE + (np.arange(W) + 0.5) * c) * dx
        Y = (tj0 * TRACK_TILE + (np.arange(H) + 0.5) * c) * dx
        grid = dict(R=R, rate=rate, A1=A["1"], A3=A["3"], A6=A["6"], A12=A["12"], X=X, Y=Y)
        self._products(t, grid, "FFW", (R >= 1.0) & (rate >= RATE_FFW))
        self._products(t, grid, "FA", (R >= 0.6) & (R < 1.0) & (rate >= RATE_FA))
        self._products(t, grid, "FLW", (R12 >= 1.5) & (rate >= 0.25) & (r3_now >= 0.4) & (R < 1.0))

    # ------------------------------------------------------------ products
    def _products(self, t: float, g: dict, kind: str, mask: np.ndarray) -> None:
        wc = self.sim.warnings
        mask = _opening(mask)                  # one-cell-wide streaks are not flooding areas (rain seams)
        lab, nlab = _label(mask)
        seen = []
        XX, YY = np.meshgrid(g["X"], g["Y"])
        # cells an active product of this kind or above already covers are not warned again
        cover = np.zeros(mask.shape, bool)
        for w in wc.floods:
            if w["active"] and RANKF[w["kind"]] >= RANKF[kind]:
                cover |= _inside_many(w["poly"], XX, YY)
        groups = []
        for k in range(1, nlab + 1):
            m = (lab == k) & mask
            if int(m.sum()) < MIN_CELLS:
                continue
            jj, ii = np.nonzero(m)
            xs, ys = g["X"][ii], g["Y"][jj]
            if max(np.ptp(xs), np.ptp(ys)) <= MAX_SPAN:
                groups.append((jj, ii))
                continue
            # a big area: county-sized pieces
            bx = np.floor((xs - xs.min()) / PIECE).astype(int)
            by = np.floor((ys - ys.min()) / PIECE).astype(int)
            for key in set(zip(bx.tolist(), by.tolist())):
                sel = (bx == key[0]) & (by == key[1])
                if int(sel.sum()) >= MIN_CELLS:
                    groups.append((jj[sel], ii[sel]))
        for jj, ii in groups:
            if _streak(g["X"][ii], g["Y"][jj]):
                continue                               # long and a few km wide: a rain seam, not a flood
            m = np.zeros(mask.shape, bool)
            m[jj, ii] = True
            xs, ys = g["X"][ii], g["Y"][jj]
            cx, cy = float(xs.mean()), float(ys.mean())
            fresh = m & ~cover
            if kind == "FA" and not self._has_town(xs, ys):
                continue                                       # an advisory is for towns' streets and ditches
            seen.append((cx, cy))
            act = [w for w in wc.floods if w["active"] and w["kind"] == kind and _inside(w["poly"], cx, cy)]
            bigger = [w for w in wc.floods if w["active"] and RANKF[w["kind"]] > RANKF[kind]
                      and _inside(w["poly"], cx, cy)]
            if bigger:
                continue
            stats = dict(R=float(g["R"][m].max()), rate=float(g["rate"][m].max()),
                         rate_med=float(np.median(g["rate"][m])), A1=float(g["A1"][m].max()),
                         A3=(float(np.percentile(g["A3"][m], 25)), float(g["A3"][m].max())),
                         A12=(float(np.percentile(g["A12"][m], 25)), float(g["A12"][m].max())))
            if act:
                w = act[-1]
                if kind == "FFW":
                    obs = self._observed(w["poly"], t)
                    tags = self._ffw_tags(stats, w["poly"], obs)
                    if RANKT(tags) > RANKT(w["tags"]):
                        self._issue(kind, tags, w["poly"], stats, t, replaces=w, t1=w["t1"], statement=True, obs=obs)
                    elif w["t1"] - t <= EXTEND_LEFT and stats["rate"] >= RATE_FFW:
                        self._issue(kind, sorted(set(tags) | {"extended"}), _polygon(xs, ys), stats, t, replaces=w,
                                    obs=obs)
                continue
            if int(fresh.sum()) < MIN_CELLS:
                continue                               # already warned
            jf, if_ = np.nonzero(fresh)
            xs, ys = g["X"][if_], g["Y"][jf]
            cx, cy = float(xs.mean()), float(ys.mean())
            # persistence
            p = next((p for p in self._pending if p["kind"] == kind and math.hypot(p["x"] - cx, p["y"] - cy) < MATCH),
                     None)
            if p is None:
                self._pending.append(dict(kind=kind, x=cx, y=cy, n=1, t=t))
                continue
            p.update(x=cx, y=cy, n=p["n"] + 1, t=t)
            if p["n"] < PERSIST:
                continue
            poly = _polygon(xs, ys)
            try:
                if wc._land_share(poly) < 0.10:
                    continue
            except Exception:
                pass
            obs = self._observed(poly, t)
            tags = self._ffw_tags(stats, poly, obs) if kind == "FFW" else []
            if kind == "FFW":                                  # a warning ends the advisories it covers
                for w in wc.floods:
                    if w["active"] and w["kind"] == "FA" and _inside(poly, *np.asarray(w["poly"]).mean(axis=0)):
                        wc.end(w)
            self._issue(kind, tags, poly, stats, t, obs=obs)
            self._pending.remove(p)
        self._pending = [p for p in self._pending if p["kind"] != kind or t - p["t"] <= FLOOD_EVERY * 1.5]

    def _has_town(self, xs, ys) -> bool:
        wt = self._wt()
        x0, x1, y0, y1 = xs.min() - CELL, xs.max() + CELL, ys.min() - CELL, ys.max() + CELL
        return any(x0 <= c["x"] <= x1 and y0 <= c["y"] <= y1 and c["pop"] >= 500 for c in wt._cities)

    def _wt(self):
        wc = self.sim.warnings
        if wc._text is None:
            from .warntext import WarnText
            wc._text = WarnText(self.sim)
        wc._text._load()
        return wc._text

    def _observed(self, poly, t: float):
        rp = getattr(self.sim, "reports", None)
        if rp is None:
            return None
        hits = [r for r in rp.items if r["code"] == "FFLD" and r["t_arr"] <= t and _inside(poly, r["x"], r["y"])]
        return hits[-1] if hits else None

    def _ffw_tags(self, st: dict, poly, obs) -> list:
        tags = ["observed"] if obs is not None else ["radar indicated"]
        towns = self._wt().towns_in(np.asarray(poly, float), most=40)
        big = any(c["pop"] >= 2500 for c in self._wt()._cities if c["name"] in towns)
        if (st["R"] >= 3.5 and big and obs is not None) or st["R"] >= 4.5:
            tags.append("catastrophic")
        elif st["R"] >= 2.0 or st["A1"] >= 3.0 or (obs is not None and st["R"] >= 1.5):
            tags.append("considerable")
        return tags

    def _issue(self, kind: str, tags: list, poly, st: dict, t: float, replaces=None, t1=None,
               statement: bool = False, obs=None) -> None:
        wc = self.sim.warnings
        if replaces is not None:
            wc.end(replaces)
        mins = {"FFW": FFW_MIN + (60.0 if "considerable" in tags or "catastrophic" in tags else 0.0),
                "FA": FA_MIN, "FLW": FLW_MIN}[kind]
        poly = np.asarray(poly, float)
        if replaces is not None and not statement:            # a new polygon: the old one's other pieces go too
            for o in wc.floods:
                if o["active"] and o.get("family") == replaces.get("family"):
                    wc.end(o)
        home = tuple(poly.mean(axis=0))
        pieces = ([(replaces.get("office"), poly)] if statement and replaces is not None
                  else wc.split_cwa(poly, home))                  # one product per office (cwa.py)
        family = None
        for n_piece, (office, piece) in enumerate(pieces):
            piece = np.asarray(piece, float)
            w = dict(id=wc.new_id(), kind=kind, tags=sorted(set(tags)), storm=None, t0=t,
                     t1=t1 if t1 is not None else t + mins * 60.0, wall0=wc.now(), wall1=None, active=True,
                     poly=piece, anchor=tuple(piece.mean(axis=0)), hazard=self._hazard(kind, tags, st),
                     office=office, etn=wc.etn(office, kind))
            if family is None:
                family = replaces.get("family", w["id"]) if (statement and replaces is not None) else w["id"]
            w["family"] = family
            w["text"] = self._text(w, st, statement, obs)
            w["headline"] = next((ln for ln in w["text"].splitlines() if ln and not ln.startswith("BULLETIN")), kind)
            wc.floods.append(w)
            wc.save_text(w)
            how = f" (replaces #{replaces['id']})" if replaces is not None and n_piece == 0 else ""
            who = f" {office[1]}" if office else ""
            self.sim.engine.note("warning", f"{wc.code(w)} #{w['id']}{who}{how} ({w['hazard']})")

    @staticmethod
    def _hazard(kind: str, tags: list, st: dict) -> str:
        if kind == "FFW":
            what = ("flash flood emergency" if "catastrophic" in tags else
                    "considerable flash flooding" if "considerable" in tags else "flash flooding")
            return f"{what}, {st['rate']:.1f} in/h, {st['R']:.1f}x guidance" + (" (observed)" if "observed" in tags else "")
        if kind == "FA":
            return f"minor urban and small stream flooding, {st['rate']:.1f} in/h"
        return f"areal flooding, up to {st['A12'][1]:.1f} in in 12 h"

    # ------------------------------------------------------------ the text
    def _text(self, w: dict, st: dict, statement: bool, obs) -> str:
        from .warntext import _wrap, _join
        wt = self._wt()
        poly = w["poly"]
        ax, ay = w["anchor"]
        lat_a, lon_a = (float(v) for v in self.sim.proj.inv(ax, ay))
        here = wt._county_of(ax, ay)
        state = here["state"] if here is not None else (
            min(wt._cities, key=lambda c: math.hypot(c["x"] - ax, c["y"] - ay))["state"] if wt._cities else "")
        office, oid = w["office"] if w.get("office") else wt.office(ax, ay)
        words = office.split("/")[0].split()
        while len(words) > 1 and len(words[-1]) == 2 and words[-1].isupper():
            words.pop()
        office_city = " ".join(words)
        issued = wt._clock(w["t0"], state, lon_a)
        until = wt._clock(w["t1"], state, lon_a)
        stamp = f"{wt._hm(issued)} {issued:%a %b} {issued.day} {issued.year}"
        counties = wt.counties_in(poly, w["office"][1] if w.get("office") else None)
        towns = wt.towns_in(poly, most=10)
        kind, tags = w["kind"], set(w["tags"])
        cty_lines = [f"  {(p + ' ') if p else ''}{lab} in {reg}..." for p, lab, reg in counties[:8]] or \
            ["  the area outlined below..."]
        cnames = _join([f"{(p + ' ') if p else ''}{lab}" for p, lab, _ in counties[:6]]) or "the area outlined below"

        def amt(lo, hi):
            lo, hi = math.floor(lo * 2) / 2, math.ceil(hi * 2) / 2
            lo = min(lo, hi - 0.5) if hi >= 1.0 else 0.25
            f = lambda v: f"{v:g}"
            return f"{f(max(lo, 0.25))} and {f(max(hi, 0.5))}"
        fallen = f"Between {amt(*st['A3'])} inches of rain have fallen."
        r = st["rate"]
        rr = "4-6" if r >= 4 else "3-4" if r >= 3 else "2-3" if r >= 2 else "1-2" if r >= 1 else "0.5-1"
        more_hi = max(round(st["rate_med"] * 2.0) / 2.0, 0.5)
        more = (f"Additional rainfall amounts of {max(more_hi - 0.5, 0.5):g} to {more_hi + 0.5:g} inches are possible "
                "in the warned area.")
        src_name = ({"LAW ENFORCEMENT": "Law enforcement", "EMERGENCY MNGR": "Emergency management",
                     "PUBLIC": "The public", "TRAINED SPOTTER": "Trained spotters", "AMATEUR RADIO": "Amateur radio"}
                    .get(obs["source"], obs["source"].capitalize()) if obs is not None else None)
        L = []
        if kind == "FFW":
            L.append("BULLETIN - EAS ACTIVATION REQUESTED")
            L.append("Flash Flood Statement" if statement else "Flash Flood Warning")
        elif kind == "FLW":
            L.append("BULLETIN - IMMEDIATE BROADCAST REQUESTED")
            L.append("Flood Warning")
        else:
            L.append("Flood Advisory")
        L.append(f"National Weather Service {office}")
        L.append(stamp)
        L.append("")
        if kind == "FFW":
            if "catastrophic" in tags:
                where = _join(towns[:3]) or cnames
                L.append(_wrap(f"...FLASH FLOOD EMERGENCY FOR {where.upper()}..."))
                L.append("")
            if statement:
                L.append(_wrap(f"...THE FLASH FLOOD WARNING REMAINS IN EFFECT UNTIL {wt._hm(until).upper()} FOR "
                               f"{cnames.upper()}..."))
                L.append("")
            else:
                L.append(f"The National Weather Service in {office_city} has issued a")
                L.append("")
                L.append("* Flash Flood Warning for...")
                L += cty_lines
                L.append("")
                L.append(f"* Until {wt._hm(until)}.")
                L.append("")
            if obs is not None:
                lead = (f"At {wt._hm(issued)}, {src_name.lower()} reported flash flooding in the warned area. "
                        f"{fallen} {more} Flash flooding is ongoing.")
            else:
                lead = (f"At {wt._hm(issued)}, Doppler radar indicated thunderstorms producing heavy rain across the "
                        f"warned area. {fallen} {more} Flash flooding is ongoing or expected to begin shortly.")
            if "catastrophic" in tags:
                lead += (" This is a FLASH FLOOD EMERGENCY for " + (_join(towns[:3]) or "the warned area") +
                         ". This is a PARTICULARLY DANGEROUS SITUATION. SEEK HIGHER GROUND NOW!")
            L.append(("" if statement else "* ") + _wrap(lead, indent="  " if not statement else ""))
            L.append("")
            L.append("  HAZARD...Flash flooding caused by thunderstorms.")
            L.append("")
            L.append(f"  SOURCE...{(src_name + ' reported.') if obs is not None else 'Radar indicated.'}")
            L.append("")
            if "catastrophic" in tags:
                imp = ("This is a PARTICULARLY DANGEROUS SITUATION. SEEK HIGHER GROUND NOW! Life threatening flash "
                       "flooding. Water rescues and evacuations are ongoing.")
            elif "considerable" in tags:
                imp = ("Life threatening flash flooding of creeks and streams, urban areas, highways, streets and "
                       "underpasses.")
            else:
                imp = ("Flooding of small creeks and streams, urban areas, highways, streets and underpasses as well "
                       "as other poorly drained and low-lying areas.")
            L.append("  " + _wrap(f"IMPACT...{imp}", indent="  "))
            L.append("")
            if towns:
                L.append("* Some locations that will experience flash flooding include...")
                L.append("  " + _wrap(", ".join(towns) + ".", indent="  "))
                L.append("")
        else:
            title = "FLOOD WARNING" if kind == "FLW" else "FLOOD ADVISORY"
            L.append(f"...{title} IN EFFECT UNTIL {wt._hm(until).upper()}...")
            L.append("")
            if kind == "FLW":
                L.append("* WHAT...Flooding caused by excessive rainfall continues.")
            else:
                L.append("* WHAT...Urban and small stream flooding caused by excessive rainfall is expected.")
            L.append("")
            L.append("* " + _wrap(f"WHERE...{cnames}.", indent="  "))
            L.append("")
            L.append(f"* WHEN...Until {wt._hm(until)}.")
            L.append("")
            if kind == "FLW":
                imp = ("Flooding of rivers, creeks, streams, and other low-lying and flood-prone locations is imminent "
                       "or occurring.")
                det = (f"At {wt._hm(issued)}, Doppler radar and automated rain gauges indicated that between "
                       f"{amt(*st['A12'])} inches of rain have fallen over the past 12 hours. Flooding is ongoing or "
                       "expected to begin shortly.")
            else:
                imp = "Minor flooding in low-lying and poorly drained areas."
                det = (f"At {wt._hm(issued)}, Doppler radar indicated heavy rain due to thunderstorms. Minor flooding "
                       f"is ongoing or expected to begin shortly in the advisory area. {fallen}")
            L.append("* " + _wrap(f"IMPACTS...{imp}", indent="  "))
            L.append("")
            L.append("* ADDITIONAL DETAILS...")
            L.append("  - " + _wrap(det, indent="    "))
            if towns:
                L.append("  - Some locations that will experience flooding include...")
                L.append("    " + _wrap(", ".join(towns) + ".", indent="    "))
            L.append("")
        L.append("PRECAUTIONARY/PREPAREDNESS ACTIONS...")
        L.append("")
        L.append(_wrap("Turn around, don't drown when encountering flooded roads. Most flood deaths occur in "
                       "vehicles."))
        if kind == "FFW" and ("considerable" in tags or "catastrophic" in tags):
            L.append("")
            L.append(_wrap("Move to higher ground now. Act quickly to protect your life."))
        L.append("")
        L.append("&&")
        L.append("")
        lat, lon = self.sim.proj.inv(poly[:, 0], poly[:, 1])
        pairs = [wt._ll(float(a), float(b)) for a, b in zip(lat, lon)]
        rows = [pairs[i:i + 4] for i in range(0, len(pairs), 4)]
        L.append("LAT...LON " + " ".join(rows[0]))
        for row in rows[1:]:
            L.append("          " + " ".join(row))
        L.append("")
        if kind == "FFW":
            L.append("FLASH FLOOD..." + ("OBSERVED" if "observed" in tags else "RADAR INDICATED"))
            if "catastrophic" in tags:
                L.append("FLASH FLOOD DAMAGE THREAT...CATASTROPHIC")
            elif "considerable" in tags:
                L.append("FLASH FLOOD DAMAGE THREAT...CONSIDERABLE")
            L.append(f"EXPECTED RAINFALL RATE...{rr} INCHES IN 1 HOUR")
            L.append("")
        L.append("$$")
        L.append("")
        return "\n".join(L)


RANKF = {"FA": 0, "FLW": 1, "FFW": 2}


def RANKT(tags) -> int:
    tags = set(tags)
    return (3 if "catastrophic" in tags else 2 if "considerable" in tags else 0) + (1 if "observed" in tags else 0)


def _label(mask: np.ndarray):
    """Connected flooding areas (cells a cell apart joined): (labels, count), on scipy or the GPU's cupyx."""
    if not mask.any():
        return np.zeros(mask.shape, int), 0
    try:
        from scipy import ndimage as nd
        lab, n = nd.label(nd.binary_dilation(mask), structure=np.ones((3, 3)))
        return lab, int(n)
    except ImportError:
        import cupy as cp
        from cupyx.scipy import ndimage as nd
        m = cp.asarray(mask)
        lab, n = nd.label(nd.binary_dilation(m), structure=cp.ones((3, 3)))
        return cp.asnumpy(lab), int(n)


def _streak(xs: np.ndarray, ys: np.ndarray) -> bool:
    """A long, narrow line of cells (under STREAK_W across, 4+ times longer than wide): the kind of straight seam
    the rain totals can get along a grid's edge, which no real flash flood looks like."""
    if len(xs) < 4:
        return False
    c = np.cov(np.stack([xs, ys]))
    lo, hi = np.sqrt(np.maximum(np.linalg.eigvalsh(c), 0.0))
    width, length = 3.46 * lo + CELL, 3.46 * hi + CELL
    return width < STREAK_W and length > 4.0 * width


def _opening(mask: np.ndarray) -> np.ndarray:
    """The mask without features one cell wide (a 2x2 opening)."""
    if not mask.any():
        return mask
    try:
        from scipy import ndimage as nd
        return nd.binary_opening(mask, structure=np.ones((2, 2)))
    except ImportError:
        import cupy as cp
        from cupyx.scipy import ndimage as nd
        return cp.asnumpy(nd.binary_opening(cp.asarray(mask), structure=cp.ones((2, 2))))


def _inside_many(poly, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Which of the points (arrays) lie inside the polygon (ray casting, vectorised)."""
    P = np.asarray(poly, float)
    inside = np.zeros(X.shape, bool)
    n = len(P)
    for k in range(n):
        x1, y1 = P[k]
        x2, y2 = P[(k + 1) % n]
        cond = (y1 > Y) != (y2 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = (x2 - x1) * (Y - y1) / (y2 - y1) + x1
        inside ^= cond & (X < xin)
    return inside


def _inside(poly, x: float, y: float) -> bool:
    from .warnings_auto import _inside as ins
    return ins(np.asarray(poly, float), float(x), float(y))
