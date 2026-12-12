"""County Warning Areas: which NWS office (WFO) is responsible for a place, and warning polygons clipped to the
offices' borders, as WarnGen clips them.  Local addition, 2026-12-12.

data/cwa.npz is NWS GIS's CWA shapefile (w_16ap26, valid 16 April 2026), simplified to ~300 m, plus the same areas
reaching out over the sea, the Great Lakes and the borders (each outside place to the nearest office, ~130 km out;
built offline) -- lookups and cutting use those, so warnings are only cut where two offices meet.  For a run it is
projected once into the run's map metres (CWAMap, cached on the sim).

* office lookup: locate(x, y) -> the CWA a point is in (warntext.WarnText.office asks this first, so warnings,
  flood products, storm reports and the PNS name the office whose area it is)
* split(poly, home): a warning polygon cut along the CWA borders -- the piece in the CWA of ``home`` (the storm)
  first, then any other office's piece large enough to be its own warning (MIN_SHARE of the polygon and MIN_KM2);
  smaller slivers are just clipped off.  Each piece is simplified to at most MAX_VERTS vertices.
* lines(): the borders for the map and the cwa.txt placefile
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "cwa.npz"
MIN_SHARE = 0.20           # of the polygon's area: a neighbouring office's piece big enough for its own warning
MIN_KM2 = 100.0
MAX_VERTS = 20             # WarnGen's polygon limit
SIMPLIFY_M = 800.0         # m: the pieces' border detail
REACH_M = 2500e3           # m from the run's centre: CWAs further away are not loaded


def get(sim):
    """The run's CWAMap (None without data/cwa.npz)."""
    m = sim.__dict__.get("_cwa_map", False)
    if m is False:
        try:
            m = CWAMap(sim.proj) if DATA.exists() else None
        except Exception:
            m = None
        sim.__dict__["_cwa_map"] = m
    return m


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _hull(pts: np.ndarray) -> np.ndarray:
    p = sorted(set(map(tuple, np.asarray(pts, float))))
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
    return np.array(lo[:-1] + hi[:-1], float)          # counter-clockwise


def _clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: the part of polygon ``subject`` inside the convex, counter-clockwise ``clipper``."""
    out = [tuple(p) for p in subject]
    n = len(clipper)
    for k in range(n):
        if not out:
            break
        ax, ay = clipper[k]
        bx, by = clipper[(k + 1) % n]
        inp, out = out, []

        def side(p):
            return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
        s = inp[-1]
        for e in inp:
            se, ss = side(e), side(s)
            if se >= 0:
                if ss < 0:
                    t = ss / (ss - se)
                    out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
                out.append(e)
            elif ss >= 0:
                t = ss / (ss - se)
                out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            s = e
    return np.array(out, float)


def _dp(p: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on a closed ring (without its closing point)."""
    if len(p) <= 4:
        return p

    def rec(a: np.ndarray) -> list:
        if len(a) <= 2:
            return [a[0]]
        s, e = a[0], a[-1]
        d = e - s
        L = math.hypot(*d)
        if L == 0.0:
            dist = np.hypot(*(a - s).T)
        else:
            dist = np.abs(d[0] * (a[:, 1] - s[1]) - d[1] * (a[:, 0] - s[0])) / L
        i = int(np.argmax(dist))
        if dist[i] <= tol:
            return [s]
        return rec(a[:i + 1]) + rec(a[i:])
    k = int(np.argmax(np.hypot(*(p - p[0]).T)))             # split the ring at its farthest point
    a = rec(np.concatenate([p[:k + 1]]))
    b = rec(np.concatenate([p[k:], p[:1]]))
    return np.array(a + b, float)


def _tidy(p: np.ndarray) -> np.ndarray:
    """A piece without repeated points, simplified to MAX_VERTS vertices or fewer."""
    if len(p) == 0:
        return p
    keep = [p[0]]
    for q in p[1:]:
        if math.hypot(q[0] - keep[-1][0], q[1] - keep[-1][1]) > 50.0:
            keep.append(q)
    p = np.array(keep, float)
    tol = SIMPLIFY_M
    q = _dp(p, tol)
    while len(q) > MAX_VERTS and tol < 50e3:
        tol *= 1.5
        q = _dp(p, tol)
    return q


class CWAMap:
    def __init__(self, proj):
        d = np.load(DATA)
        self.ids = [str(s) for s in d["ids"]]
        self.names = [str(s) for s in d["names"]]
        self._json = self._place = None
        # the offices' areas as drawn (the coasts are their edges) ...
        self.rings, self.ll, self.ring_cwa, self.rbox = self._load(proj, d["xy"], d["off"], d["ring_cwa"])
        # ... and reaching out over the sea, the lakes and the border (each outside place to the nearest office):
        # who is responsible, and where warnings are cut -- only where two offices meet, never at the coast
        if "exy" in d:
            self.erings, _, self.ering_cwa, self.erbox = self._load(proj, d["exy"], d["eoff"], d["ering_cwa"])
        else:
            self.erings, self.ering_cwa, self.erbox = self.rings, self.ring_cwa, self.rbox

    @staticmethod
    def _load(proj, xy, off, ring_cwa):
        lonlat = xy.astype(float)
        X, Y = proj.fwd(lonlat[:, 1], lonlat[:, 0])
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        rings, ll, rc, box = [], [], [], []
        for r in range(len(ring_cwa)):
            xs, ys = X[off[r]:off[r + 1]], Y[off[r]:off[r + 1]]
            if not np.isfinite(xs).all() or min(np.hypot(xs, ys)) > REACH_M:
                continue
            ring = np.stack([xs, ys], axis=1)
            if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
                ring = ring[:-1]
            rings.append(ring)
            ll.append(lonlat[off[r]:off[r + 1]])
            rc.append(int(ring_cwa[r]))
            box.append((xs.min(), xs.max(), ys.min(), ys.max()))
        return rings, ll, np.array(rc, int), np.array(box, float).reshape(-1, 4)
        self.lat, self.lon = d["center"][:, 1].astype(float), d["center"][:, 0].astype(float)
        cx, cy = proj.fwd(d["center"][:, 1].astype(float), d["center"][:, 0].astype(float))
        self.center = np.stack([np.asarray(cx, float), np.asarray(cy, float)], axis=1)

    # ------------------------------------------------------------ lookups
    def locate(self, x: float, y: float):
        """The index of the CWA (x, y) is in, or None (outside the US or the loaded area)."""
        b = self.erbox
        cand = np.nonzero((b[:, 0] <= x) & (x <= b[:, 1]) & (b[:, 2] <= y) & (y <= b[:, 3]))[0]
        inside = {}
        for r in cand:
            ring = self.erings[r]
            xs, ys = ring[:, 0], ring[:, 1]
            xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
            cond = (ys > y) != (ys2 > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                xin = (xs2 - xs) * (y - ys) / (ys2 - ys) + xs
            if int(np.count_nonzero(cond & (x < xin))) % 2:
                k = int(self.ering_cwa[r])
                inside[k] = not inside.get(k, False)         # even-odd over a CWA's rings (holes)
        hits = [k for k, v in inside.items() if v]
        return hits[0] if hits else None

    def office(self, k: int) -> tuple[str, str]:
        return self.names[k], self.ids[k]

    def split(self, poly, home) -> list:
        """[(cwa index, piece), ...] of a warning polygon: the piece in home's CWA first (or the largest), then
        other offices' pieces of MIN_SHARE and MIN_KM2 or more.  [(None, poly)] if no CWA covers it."""
        poly = np.asarray(poly, float)
        clipper = _hull(poly)
        if len(clipper) < 3:
            return [(None, poly)]
        total = abs(_area(clipper))
        x0, y0 = clipper.min(axis=0)
        x1, y1 = clipper.max(axis=0)
        b = self.erbox
        cand = np.nonzero((b[:, 1] >= x0) & (b[:, 0] <= x1) & (b[:, 3] >= y0) & (b[:, 2] <= y1))[0]
        best = {}
        for r in cand:
            piece = _clip(self.erings[r], clipper)
            if len(piece) < 3:
                continue
            a = abs(_area(piece))
            k = int(self.ering_cwa[r])
            if a > best.get(k, (0.0, None))[0]:
                best[k] = (a, piece)
        if not best:
            return [(None, poly)]
        home_k = self.locate(*home) if home is not None else None
        order = sorted(best, key=lambda k: (k != home_k, -best[k][0]))
        main = order[0]
        out = [(main, _tidy(best[main][1]))]
        for k in order[1:]:
            a = best[k][0]
            if a >= MIN_SHARE * total and a >= MIN_KM2 * 1e6:
                out.append((k, _tidy(best[k][1])))
        return [(k, p) for k, p in out if len(p) >= 3]

    def to_json(self) -> dict:
        """The map's layer (km): {"lines": [{"id", "ring"}], "labels": [{"id", "name", "x", "y"}]} within 1500 km."""
        if self._json is None:
            R = 1500e3
            lines = [dict(id=d["id"], ring=np.round(d["ring"] / 1000.0, 2).tolist())
                     for d in self.lines(-R, R, -R, R)]
            used = sorted({int(k) for k in self.ring_cwa})
            labels = [dict(id=self.ids[k], name=self.names[k], x=round(self.center[k, 0] / 1000, 1),
                           y=round(self.center[k, 1] / 1000, 1)) for k in used
                      if abs(self.center[k, 0]) < R and abs(self.center[k, 1]) < R]
            self._json = dict(lines=lines, labels=labels)
        return self._json

    def placefile(self) -> str:
        """GRLevelX placefile of the CWA borders with each office's id."""
        if self._place is None:
            L = ["; Atmos-WRF: NWS County Warning Areas (w_16ap26)", "Title: Atmos-WRF CWA borders",
                 "RefreshSeconds: 3600", "Threshold: 999", 'Font: 1, 13, 1, "Arial"', "Color: 255 255 255"]
            for r, ll in enumerate(self.ll):
                if abs(_area(self.rings[r])) < 4e6:
                    continue
                L.append('Line: 2, 0, "CWA ' + self.ids[int(self.ring_cwa[r])] + '"')
                pts = _dp(ll.astype(float), 0.01)
                L += [f"{b:.4f},{a:.4f}" for a, b in np.vstack([pts, pts[:1]])]
                L.append("End:")
            L.append("Color: 255 255 255")
            seen = set()
            for k in sorted({int(k) for k in self.ring_cwa}):
                if k in seen:
                    continue
                seen.add(k)
                L.append(f'Text: {self.lat[k]:.4f},{self.lon[k]:.4f}, 1, "{self.ids[k]}", "{self.names[k]}"')
            self._place = "\n".join(L) + "\n"
        return self._place

    def lines(self, x0, x1, y0, y1, tol: float = 1500.0) -> list:
        """The CWA rings (simplified) inside a box, for the map: [{"id", "ring": [[x, y], ...]}]."""
        out = []
        b = self.rbox
        for r in np.nonzero((b[:, 1] >= x0) & (b[:, 0] <= x1) & (b[:, 3] >= y0) & (b[:, 2] <= y1))[0]:
            ring = _dp(self.rings[r], tol)
            if len(ring) >= 3 and abs(_area(ring)) > 4e6:
                out.append({"id": self.ids[int(self.ring_cwa[r])], "ring": ring})
        return out
