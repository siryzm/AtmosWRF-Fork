"""WarnGen-style text for the automatic warnings (warnings_auto.py): the product a forecaster's WarnGen would
send for each SPS, SVR and TOR, worded the way NWS offices word them, from the model's storm (its place, motion,
hazards) and real geography (counties from data/counties.npz, towns from data/cities.csv, the issuing office
from the nearest WSR-88D in data/radars.csv).  Local addition, 2026-12-09.

  WarnText(sim).product(w, s, kind="new" | "svs")  ->  str

``w``: the warning dict of warnings_auto (kind, tags, poly in world m, t0, t1, id, storm); ``s``: the storm
assessment it was issued on (x, y, vx, vy, tx, ty, gust_total, mesh, hail, twind, tornado, vrot).  "svs": a
severe weather statement that continues / upgrades a warning in place.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

from . import geo

MS_MPH, MS_KT, M_MI = 2.23694, 1.94384, 1609.344
COUNTIES = geo.DATA / "counties.npz"
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "the District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "PR": "Puerto Rico",
}
# the WFO a few radars' names differ from (else the radar list's own name and state)
OFFICES = {"KTLX": "Norman OK", "KOUN": "Norman OK", "KFWS": "Fort Worth TX", "KOKX": "Upton NY", "KBOX": "Boston/Norton MA",
           "KDVN": "Quad Cities IA IL", "KLSX": "St. Louis MO", "KLOT": "Chicago IL", "KENX": "Albany NY",
           "KHGX": "Houston/Galveston TX", "KBMX": "Birmingham AL", "KGYX": "Gray ME", "KCXX": "Burlington VT",
           "KILN": "Wilmington OH", "KIND": "Indianapolis IN", "KICT": "Wichita KS", "KINX": "Tulsa OK",
           "KHTX": "Huntsville AL", "KGWX": "Memphis TN", "KNQA": "Memphis TN", "KOHX": "Nashville TN",
           "KMRX": "Morristown TN", "KFFC": "Peachtree City GA", "KLWX": "Sterling VA", "KDIX": "Mount Holly NJ",
           "KBGM": "Binghamton NY", "KBUF": "Buffalo NY", "KTYX": "Buffalo NY", "KCLE": "Cleveland OH",
           "KPBZ": "Pittsburgh PA", "KCCX": "State College PA", "KOAX": "Omaha/Valley NE", "KUEX": "Hastings NE",
           "KDMX": "Des Moines IA", "KMPX": "Twin Cities/Chanhassen MN", "KARX": "La Crosse WI", "KGRB": "Green Bay WI",
           "KMKX": "Milwaukee/Sullivan WI", "KGRR": "Grand Rapids MI", "KDTX": "Detroit/Pontiac MI",
           "KIWX": "Northern Indiana", "KILX": "Lincoln IL", "KEAX": "Kansas City/Pleasant Hill MO",
           "KSGF": "Springfield MO", "KLZK": "Little Rock AR", "KSHV": "Shreveport LA", "KLCH": "Lake Charles LA",
           "KLIX": "New Orleans LA", "KJAN": "Jackson MS", "KMOB": "Mobile AL", "KTLH": "Tallahassee FL",
           "KAMA": "Amarillo TX", "KLBB": "Lubbock TX", "KMAF": "Midland/Odessa TX", "KFDR": "Norman OK",
           "KVNX": "Norman OK", "KDDC": "Dodge City KS", "KGLD": "Goodland KS", "KTWX": "Topeka KS",
           "KABR": "Aberdeen SD", "KFSD": "Sioux Falls SD", "KUDX": "Rapid City SD", "KBIS": "Bismarck ND",
           "KMVX": "Grand Forks ND", "KFTG": "Denver/Boulder CO", "KPUX": "Pueblo CO", "KCYS": "Cheyenne WY"}
# standard UTC offsets (h); states split between zones go by longitude (below)
ZONE = {"CT": -5, "DE": -5, "DC": -5, "GA": -5, "ME": -5, "MD": -5, "MA": -5, "NH": -5, "NJ": -5, "NY": -5,
        "NC": -5, "OH": -5, "PA": -5, "RI": -5, "SC": -5, "VT": -5, "VA": -5, "WV": -5, "AL": -6, "AR": -6,
        "IL": -6, "IA": -6, "LA": -6, "MN": -6, "MS": -6, "MO": -6, "OK": -6, "WI": -6, "MT": -7, "CO": -7, "UT": -7,
        "WY": -7, "NM": -7, "AZ": -7, "CA": -8, "WA": -8, "NV": -8, "AK": -9, "HI": -10, "PR": -4}
SPLIT = {"FL": (-85.0, -5, -6), "IN": (-87.1, -5, -6), "KY": (-86.0, -5, -6), "TN": (-85.6, -5, -6),
         "MI": (-87.6, -5, -6), "TX": (-104.9, -6, -7), "KS": (-101.6, -6, -7), "NE": (-101.0, -6, -7),
         "SD": (-100.5, -6, -7), "ND": (-101.0, -6, -7), "ID": (-115.0, -7, -8), "OR": (-117.5, -8, -7)}
NO_DST = ("AZ", "HI", "PR")
ZONE_ABBR = {-4: "A", -5: "E", -6: "C", -7: "M", -8: "P", -9: "AK", -10: "H"}
COMPASS16 = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast",
             "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west",
             "west-northwest", "northwest", "north-northwest"]
PART8 = ["Northern", "Northeastern", "Eastern", "Southeastern", "Southern", "Southwestern", "Western",
         "Northwestern"]
WHOLE_COUNTY = 0.8          # share of a county covered for it to be named whole, not "Northeastern ..."


def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_sunday(year: int, month: int) -> dt.date:
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() + 1) % 7)


def _dst(local_std: dt.datetime) -> bool:
    """US daylight time (the 2007 rules, the 1987-2006 ones before), from the standard local time."""
    y = local_std.year
    if y >= 2007:
        a, b = _nth_sunday(y, 3, 2), _nth_sunday(y, 11, 1)
    else:
        a, b = _nth_sunday(y, 4, 1), _last_sunday(y, 10)
    start = dt.datetime(a.year, a.month, a.day, 2)
    end = dt.datetime(b.year, b.month, b.day, 1)            # 2 am daylight = 1 am standard
    return start <= local_std.replace(tzinfo=None) < end


def _points_in(px: np.ndarray, py: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Which of the points (px, py) are inside polygon ``ring`` (n, 2) (even-odd rule)."""
    inside = np.zeros(px.shape, bool)
    x1, y1 = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for a, b, c, d in zip(x1, y1, x2, y2):
        cond = (b > py) != (d > py)
        if cond.any():
            xc = (c - a) * (py - b) / np.where(d != b, d - b, 1e-12) + a
            inside ^= cond & (px < xc)
    return inside


def _area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _wrap(text: str, width: int = 68, indent: str = "") -> str:
    """Word-wrap like the NWS products (68 columns), later lines indented by ``indent``."""
    out, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            out.append(line)
            line = indent + word
        else:
            line = (line + " " + word) if line else word
    if line:
        out.append(line)
    return "\n".join(out)


def _join(items: list) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


class WarnText:
    def __init__(self, sim):
        self.sim = sim
        self.proj = sim.proj
        self._counties = None
        self._cities = None
        self._radars = None

    # ------------------------------------------------------------ geography
    def _load(self):
        if self._cities is not None:
            return
        cs = geo.cities()
        lat = np.array([c["lat"] for c in cs]); lon = np.array([c["lon"] for c in cs])
        x, y = self.proj.fwd(lat, lon)
        keep = np.hypot(x, y) < 2.5e6                       # within ~2500 km of the map centre
        self._cities = [dict(c, name=_town(c["name"]), x=float(a), y=float(b)) for c, a, b, k in zip(cs, x, y, keep) if k]
        self._radars = [r for r in geo.radar_sites() if r["type"] == 1]
        for r in self._radars:
            r["x"], r["y"] = (float(v) for v in self.proj.fwd(r["lat"], r["lon"]))
        self._counties = []
        try:
            d = np.load(COUNTIES)
        except OSError:
            return
        sc = float(d["scale"])
        pts, rl, rings = d["pts"], d["ring_len"], d["rings"]
        k = 0
        o = 0
        for i in range(len(d["name"])):
            rr = []
            for _ in range(int(rings[i])):
                n = int(rl[k]); a = pts[o:o + n].astype(float) * sc; o += n; k += 1
                rr.append(a)
            allp = np.concatenate(rr)
            cx, cy = self.proj.fwd(allp[:, 1].mean(), allp[:, 0].mean())
            if math.hypot(float(cx), float(cy)) > 2.5e6:
                continue
            wr = []
            for a in rr:
                x, y = self.proj.fwd(a[:, 1], a[:, 0])
                wr.append(np.column_stack([x, y]))
            xy = np.concatenate(wr)
            self._counties.append(dict(name=str(d["name"][i]), kind=str(d["kind"][i]), state=str(d["state"][i]),
                                       rings=wr, box=(xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()),
                                       area=sum(_area(r) for r in wr)))
        # each state's extent, for "in western Massachusetts"
        self._states = {}
        for c in self._counties:
            b = self._states.get(c["state"])
            x0, y0, x1, y1 = c["box"]
            self._states[c["state"]] = (x0, y0, x1, y1) if b is None else (min(b[0], x0), min(b[1], y0),
                                                                          max(b[2], x1), max(b[3], y1))

    def _county_of(self, x: float, y: float):
        for c in self._counties:
            x0, y0, x1, y1 = c["box"]
            if x0 <= x <= x1 and y0 <= y <= y1 and any(
                    _points_in(np.array([x]), np.array([y]), r)[0] for r in c["rings"]):
                return c
        return None

    @staticmethod
    def _county_label(c: dict) -> str:
        kind = c["kind"]
        if kind in ("city", "City"):
            return f"the City of {c['name']}"
        return f"{c['name']} {kind}" if kind else c["name"]

    def _region(self, state: str, x: float, y: float) -> str:
        b = self._states.get(state)
        name = STATE_NAMES.get(state, state)
        if b is None:
            return name
        fx = (x - b[0]) / max(b[2] - b[0], 1.0)
        fy = (y - b[1]) / max(b[3] - b[1], 1.0)
        ns = "northern" if fy > 0.66 else "southern" if fy < 0.33 else ""
        ew = "eastern" if fx > 0.66 else "western" if fx < 0.33 else ""
        part = (ns[:-3] + ew if ns and ew else ns or ew or "central")    # north(ern)+eastern -> northeastern
        return f"{part} {name}"

    def counties_in(self, poly: np.ndarray, oid: str | None = None) -> list[tuple[str, str, str]]:
        """(part, county label, region) of each county the polygon covers, biggest share first.  With an office
        id: only that office's counties (a piece cut at a CWA border can graze the next county over)."""
        x0, y0 = poly.min(axis=0); x1, y1 = poly.max(axis=0)
        step = max((x1 - x0), (y1 - y0)) / 60.0
        gx, gy = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
        px, py = gx.ravel(), gy.ravel()
        ins = _points_in(px, py, poly)
        px, py = px[ins], py[ins]
        out = []
        for c in self._counties:
            cx0, cy0, cx1, cy1 = c["box"]
            if cx1 < x0 or cx0 > x1 or cy1 < y0 or cy0 > y1:
                continue
            m = np.zeros(px.shape, bool)
            for r in c["rings"]:
                m |= _points_in(px, py, r)
            n = int(m.sum())
            if n == 0:
                continue
            if oid is not None and n < 3:
                continue                        # a border county grazed by the CWA file's simplified line
            if oid is not None and self._cwa_of(float(px[m].mean()), float(py[m].mean())) not in (None, oid):
                continue
            share = n * step * step / max(c["area"], 1.0)
            ccx = np.mean(np.concatenate([r[:, 0] for r in c["rings"]]))
            ccy = np.mean(np.concatenate([r[:, 1] for r in c["rings"]]))
            part = ""
            if share < WHOLE_COUNTY:
                dx, dy = float(px[m].mean() - ccx), float(py[m].mean() - ccy)
                scale = math.sqrt(c["area"])
                if math.hypot(dx, dy) < 0.12 * scale:
                    part = "Central"
                else:
                    ang = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
                    part = PART8[int((ang + 22.5) // 45) % 8]
            out.append((n, part, self._county_label(c), self._region(c["state"], ccx, ccy), c["state"]))
        out.sort(key=lambda t: -t[0])
        return [(p, l, r) for _, p, l, r, _ in out]

    def _cwa_of(self, x: float, y: float):
        try:
            from . import cwa
            m = cwa.get(self.sim)
            k = m.locate(x, y) if m is not None else None
            return m.ids[k] if k is not None else None
        except Exception:
            return None

    def towns_in(self, poly: np.ndarray, most: int = 12) -> list[str]:
        x0, y0 = poly.min(axis=0); x1, y1 = poly.max(axis=0)
        cand = [c for c in self._cities if x0 <= c["x"] <= x1 and y0 <= c["y"] <= y1]
        if not cand:
            return []
        ins = _points_in(np.array([c["x"] for c in cand]), np.array([c["y"] for c in cand]), poly)
        got = sorted((c for c, k in zip(cand, ins) if k), key=lambda c: -c["pop"])
        return [c["name"] for c in got[:most]]

    def near(self, x: float, y: float) -> str:
        """'near Westfield', 'over Springfield' or '8 miles northwest of Westfield'."""
        best, bd = None, 1e18
        for c in self._cities:
            if c["pop"] < 1000:
                continue
            d = math.hypot(c["x"] - x, c["y"] - y)
            score = d / (1.0 + 0.15 * math.log10(max(c["pop"], 1.0)))      # bigger towns a little preferred
            if score < bd:
                best, bd = c, score
        if best is None:
            return "over open country"
        d = math.hypot(best["x"] - x, best["y"] - y)
        if d < 2500.0:
            return f"over {best['name']}"
        if d < 6000.0:
            return f"near {best['name']}"
        ang = (math.degrees(math.atan2(x - best["x"], y - best["y"])) + 360.0) % 360.0
        lon = float(self.proj.inv(best["x"], best["y"])[1])
        ang = (ang + float(self.proj.north_angle(lon))) % 360.0         # grid bearing -> true bearing
        return f"{round(d / M_MI):.0f} miles {COMPASS16[int((ang + 11.25) // 22.5) % 16]} of {best['name']}"

    def office(self, x: float, y: float) -> tuple[str, str]:
        """(the issuing office's name, its 3-letter id): the County Warning Area the point is in (cwa.py), or
        outside the CWAs the nearest WSR-88D's office."""
        try:
            from . import cwa
            m = cwa.get(self.sim)
            k = m.locate(x, y) if m is not None else None
            if k is not None:
                return m.office(k)
        except Exception:
            pass
        if not self._radars:
            return "the Storm Prediction Center", "XXX"
        r = min(self._radars, key=lambda r: math.hypot(r["x"] - x, r["y"] - y))
        name = OFFICES.get(r["icao"], f"{r['name']} {r['state']}")
        return name, r["icao"][1:]

    # ------------------------------------------------------------ time
    def _zone(self, state: str, lon: float) -> tuple[int, bool]:
        if state in SPLIT:
            cut, east, west = SPLIT[state]
            off = east if lon >= cut else west
        else:
            off = ZONE.get(state, int(round(lon / 15.0)))
        return off, state not in NO_DST

    def _clock(self, t: float, state: str, lon: float) -> dt.datetime:
        utc = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(milliseconds=self.sim.start_ms + t * 1000.0)
        off, uses_dst = self._zone(state, lon)
        std = utc + dt.timedelta(hours=off)
        dst = uses_dst and _dst(std)
        local = std + dt.timedelta(hours=1) if dst else std
        local = local.replace(tzinfo=dt.timezone(dt.timedelta(hours=off + (1 if dst else 0)),
                                                 ZONE_ABBR.get(off, "") + ("DT" if dst else "ST")))
        return local

    @staticmethod
    def _hm(d: dt.datetime) -> str:
        h = d.hour % 12 or 12
        return f"{h}{d.minute:02d} {'AM' if d.hour < 12 else 'PM'} {d.tzname()}"

    @staticmethod
    def _ll(lat: float, lon: float) -> str:
        return f"{int(round(abs(lat) * 100)):4d} {int(round(abs(lon) * 100)):4d}"

    # ------------------------------------------------------------ the product
    def product(self, w: dict, s: dict, kind: str = "new") -> str:
        self._load()
        sim = self.sim
        poly = np.asarray(w["poly"], float)
        ax, ay = w["anchor"]
        lat_a, lon_a = (float(v) for v in self.proj.inv(ax, ay))
        here = self._county_of(ax, ay) or self._county_of(*poly.mean(axis=0))
        if here is not None:
            state = here["state"]
        elif self._cities:
            state = min(self._cities, key=lambda c: math.hypot(c["x"] - ax, c["y"] - ay))["state"]
        else:
            state = ""
        office, oid = w["office"] if w.get("office") else self.office(ax, ay)   # the CWA's office (its piece)
        words = office.split("/")[0].split()
        while len(words) > 1 and len(words[-1]) == 2 and words[-1].isupper():     # drop the state(s)
            words.pop()
        office_city = " ".join(words)
        issued = self._clock(w["t0"], state, lon_a)
        until = self._clock(w["t1"], state, lon_a)
        utc0 = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(milliseconds=sim.start_ms + w["t0"] * 1000.0)
        # motion: earth-relative, the direction it comes FROM (as TIME...MOT...LOC gives it)
        ue, ve = self.proj.to_earth(float(s["vx"]), float(s["vy"]), lon_a)
        spd = math.hypot(float(ue), float(ve))
        toward = (math.degrees(math.atan2(float(ue), float(ve))) + 360.0) % 360.0
        frm = (toward + 180.0) % 360.0
        mph = int(round(spd * MS_MPH / 5.0) * 5)
        moving = (f"moving {COMPASS16[int((toward + 11.25) // 22.5) % 16]} at {mph} mph" if spd > 2.0
                  else "nearly stationary")
        counties = self.counties_in(poly, w["office"][1] if w.get("office") else None)
        towns = self.towns_in(poly)
        where = self.near(ax, ay)
        code = w["kind"]
        tags = set(w["tags"])
        hail = float(s.get("mesh") or s.get("hail") or 0.0)
        gust = int(round(float(s.get("gust_total", s.get("wind", 0.0))) * MS_MPH / 5.0) * 5)
        if "gust" in s and float(s["gust"]) * MS_MPH < 40.0:
            gust = 0                # the storm adds too little over the ambient wind: no wind hazard (warnings_auto)
        stamp = f"{self._hm(issued)} {issued:%a %b} {issued.day} {issued.year}"

        title = {"TOR": "Tornado Warning", "SVR": "Severe Thunderstorm Warning",
                 "SPS": "Special Weather Statement"}[code]
        L = []
        if code == "TOR" or (code == "SVR" and "destructive" in tags):
            L.append("BULLETIN - EAS ACTIVATION REQUESTED")
        elif code == "SVR":
            L.append("BULLETIN - IMMEDIATE BROADCAST REQUESTED")
        L.append("Severe Weather Statement" if kind == "svs" else title)
        L.append(f"National Weather Service {office}")
        L.append(stamp)
        L.append("")

        def county_lines():
            out = []
            for i, (part, label, region) in enumerate(counties[:8]):
                out.append(f"  {(part + ' ') if part else ''}{label} in {region}...")
            return out or ["  the area outlined below..."]

        torn = s.get("tornado")
        if code == "SPS":
            cnames = _join([lab for _, lab, _ in counties[:4]]) or "the area"
            L.append(_wrap(f"...A STRONG THUNDERSTORM WILL IMPACT PORTIONS OF {cnames.upper()} THROUGH "
                           f"{self._hm(until).upper()}..."))
            L.append("")
            L.append(_wrap(f"At {self._hm(issued)}, Doppler radar was tracking a strong thunderstorm {where}, "
                           f"{moving}."))
            L.append("")
            haz = [f"Winds {gust} mph" if gust >= 40 else "", (_hail_size(hail) + " hail") if hail >= 0.5 else ""]
            L.append(_wrap("HAZARD..." + (" and ".join(h for h in haz if h) or "Gusty winds") + ".", indent="          "))
            L.append("")
            L.append("SOURCE...Radar indicated.")
            L.append("")
            L.append(_wrap("IMPACT..." + ("Gusty winds could knock down tree limbs and blow around unsecured "
                                          "objects. " if gust >= 40 else "") +
                           ("Minor hail damage to outdoor objects is possible." if hail >= 0.5 else ""),
                           indent="         "))
        else:
            if kind == "svs":
                cnames = _join([f"{(p + ' ') if p else ''}{lab}" for p, lab, _ in counties[:6]])
                L.append(_wrap(f"...A {title.upper()} REMAINS IN EFFECT UNTIL {self._hm(until).upper()} FOR "
                               f"{cnames.upper()}..."))
                L.append("")
            else:
                if code == "TOR" and "emergency" in tags:
                    big = towns[0] if towns else (where.split(" of ")[-1] if " of " in where else "the warned area")
                    L.append(f"...TORNADO EMERGENCY FOR {big.upper()}...")
                    L.append("")
                L.append(f"The National Weather Service in {office_city} has issued a")
                L.append("")
                L.append(f"* {title} for...")
                L += county_lines()
                L.append("")
                L.append(f"* Until {self._hm(until)}.")
                L.append("")
            if code == "TOR":
                if torn:
                    what = ("a confirmed large and destructive tornado" if "PDS" in tags or "emergency" in tags
                            else "a confirmed tornado")
                else:
                    what = "a severe thunderstorm capable of producing a tornado"
            else:
                what = "a severe thunderstorm"
            lead, ind = ("* ", "  ") if kind != "svs" else ("", "")
            L.append(_wrap(f"{lead}At {self._hm(issued)}, {what} was located {where}, {moving}.", indent=ind))
            L.append("")
            if "PDS" in tags or "emergency" in tags:
                L.append(_wrap("This is a PARTICULARLY DANGEROUS SITUATION. TAKE COVER NOW!", indent="  "))
                L.append("")
            if code == "TOR":
                haz = "Tornado" + (f" and {_hail_size(hail)} hail" if hail >= 0.75 else "")
                src = "Radar confirmed tornado." if torn else "Radar indicated rotation."
                if "emergency" in tags:
                    imp = ("You are in a life-threatening situation. Flying debris may be deadly to those caught "
                           "without shelter. Mobile homes will be destroyed. Considerable damage to homes, businesses, "
                           "and vehicles is likely and complete destruction is possible.")
                elif "PDS" in tags:
                    imp = ("You are in a life-threatening situation. Flying debris may be deadly to those caught "
                           "without shelter. Mobile homes will be destroyed. Considerable damage to homes, businesses, "
                           "and vehicles is likely.")
                else:
                    imp = ("Flying debris will be dangerous to those caught without shelter. Mobile homes will be "
                           "damaged or destroyed. Damage to roofs, windows, and vehicles will occur. Tree damage is "
                           "likely.")
            else:
                parts = []
                if gust >= 58:
                    parts.append(f"{gust} mph wind gusts")
                if hail >= 0.75:
                    parts.append(f"{_hail_size(hail)} hail")
                haz = " and ".join(parts) or "Damaging winds"
                haz = haz[0].upper() + haz[1:]
                src = "Radar indicated."
                if "destructive" in tags:
                    imp = ("Flying debris will be dangerous to those caught without shelter. Mobile homes will be "
                           "heavily damaged. Expect considerable damage to roofs, windows, and vehicles. Extensive "
                           "tree damage and power outages are likely.")
                elif "considerable" in tags:
                    imp = ("People and animals outdoors will be injured. Expect hail damage to roofs, siding, "
                           "windows, and vehicles. Expect wind damage to roofs, siding, and trees.")
                else:
                    imp = ("Hail damage to vehicles is expected. Expect wind damage to roofs, siding, and trees."
                           if hail >= 1.0 else "Expect damage to roofs, siding, and trees.")
            L.append(f"  HAZARD...{haz}.")
            L.append("")
            L.append(f"  SOURCE...{src}")
            L.append("")
            L.append("  " + _wrap(f"IMPACT...{imp}", indent="           "))
        L.append("")
        if towns:
            L.append("* Locations impacted include..." if code != "SPS" and kind != "svs" else "Locations impacted include...")
            L.append("  " + _wrap(", ".join(towns) + ".", indent="  "))
            L.append("")
        L.append("PRECAUTIONARY/PREPAREDNESS ACTIONS...")
        L.append("")
        if code == "TOR":
            L.append(_wrap("TAKE COVER NOW! Move to a basement or an interior room on the lowest floor of a sturdy "
                           "building. Avoid windows. If you are outdoors, in a mobile home, or in a vehicle, move to "
                           "the closest substantial shelter and protect yourself from flying debris."))
        elif code == "SVR":
            L.append(_wrap("For your protection move to an interior room on the lowest floor of a building."))
        else:
            L.append(_wrap("If outdoors, consider seeking shelter inside a building."))
        L.append("")
        L.append("&&")
        L.append("")
        lat, lon = self.proj.inv(poly[:, 0], poly[:, 1])
        pairs = [self._ll(float(a), float(b)) for a, b in zip(lat, lon)]
        rows = [pairs[i:i + 4] for i in range(0, len(pairs), 4)]
        L.append("LAT...LON " + " ".join(rows[0]))
        for r in rows[1:]:
            L.append("          " + " ".join(r))
        L.append(f"TIME...MOT...LOC {utc0:%H%M}Z {int(round(frm)) % 360:03d}DEG {int(round(spd * MS_KT))}KT "
                 f"{self._ll(lat_a, lon_a)}")
        L.append("")
        if code == "TOR":
            L.append("TORNADO..." + ("OBSERVED" if torn else "RADAR INDICATED"))
            if "emergency" in tags:
                L.append("TORNADO DAMAGE THREAT...CATASTROPHIC")
            elif "PDS" in tags:
                L.append("TORNADO DAMAGE THREAT...CONSIDERABLE")
            L.append(f"MAX HAIL SIZE...{_nws_hail(hail):.2f} IN" if hail >= 0.75 else "MAX HAIL SIZE...<.75 IN")
        elif code == "SVR":
            if float(s.get("vrot", 0.0)) >= 9.0:
                L.append("TORNADO...POSSIBLE")
            if "destructive" in tags:
                L.append("THUNDERSTORM DAMAGE THREAT...DESTRUCTIVE")
            elif "considerable" in tags:
                L.append("THUNDERSTORM DAMAGE THREAT...CONSIDERABLE")
            L.append("HAIL THREAT...RADAR INDICATED")
            L.append(f"MAX HAIL SIZE...{_nws_hail(hail):.2f} IN" if hail >= 0.75 else "MAX HAIL SIZE...<.75 IN")
            L.append("WIND THREAT...RADAR INDICATED")
            L.append(f"MAX WIND GUST...{gust} MPH" if gust >= 58 else
                     "MAX WIND GUST...50 MPH" if gust >= 50 else "MAX WIND GUST...<50 MPH")
        else:
            L.append(f"MAX HAIL SIZE...{_nws_hail(hail):.2f} IN" if hail >= 0.5 else "MAX HAIL SIZE...<.50 IN")
            L.append(f"MAX WIND GUST...{gust} MPH" if gust >= 40 else "MAX WIND GUST...<40 MPH")
        L.append("")
        L.append("$$")
        L.append("")
        L.append(f"ATMOS-WRF {oid}  (simulated product {w['id']}, {oid} {w['kind']} #{w.get('etn') or w['id']}, "
                 f"storm {w['storm']})")
        return "\n".join(L) + "\n"


# WarnGen's MAX HAIL SIZE choices (in): a size is given as the largest of these it reaches
NWS_HAIL = (0.25, 0.50, 0.75, 0.88, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00, 4.50)


def _nws_hail(inch: float) -> float:
    return max((v for v in NWS_HAIL if inch + 1e-6 >= v), default=0.0)


def _town(name: str) -> str:
    """The census place name as a warning names it: 'West Springfield Town' -> 'West Springfield'."""
    for suf in (" Town", " town", " village", " Village", " CDP", " borough", " city"):
        if name.endswith(suf) and len(name) > len(suf) + 2:
            return name[: -len(suf)]
    return name


def _hail_size(inch: float) -> str:
    """'quarter size', 'golf ball size' ..., 'half inch'."""
    w = _hail_words(inch)
    return w if w in ("half inch", "small") else w + " size"


def _hail_words(inch: float) -> str:
    """The NWS hail words for a size: quarter, golf ball ... (rounded down to a standard size)."""
    for size, name in ((4.5, "grapefruit"), (4.0, "softball"), (3.0, "teacup"), (2.75, "baseball"), (2.5, "tennis ball"), (2.0, "hen egg"),
                       (1.75, "golf ball"), (1.5, "ping pong ball"), (1.25, "half dollar"), (1.0, "quarter"),
                       (0.88, "nickel"), (0.75, "penny"), (0.5, "half inch")):
        if inch >= size:
            return name
    return "small"
