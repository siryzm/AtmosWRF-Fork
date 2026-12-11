"""Storm reports: the Local Storm Reports (LSRs) a National Weather Service office would get from the run's
storms, and the Public Information Statement (PNS) it writes once they are over.  Local addition, 2026-12-11.

Reports come from people and stations, so they are realistic rather than complete:

* where the model's hazard reaches a town (towns from data/cities.csv, each covering a radius that grows with its
  population) it is reported with a chance that grows with the population (fewer at night), once the event there is
  over; out in the country only now and then, by trained spotters following the strongest storms
* each report has a source (trained spotter, amateur radio, emergency manager, law enforcement, ASOS/AWOS, public)
  and arrives a random few minutes after the event, as each source's reports do
* measured gusts ("M" magnitudes) come only from the METAR stations (metars.py, real ASOS or placed AWOS, 50 kt+);
  damage reports carry estimated winds ("E") from the model's near-ground wind where the storm made it
* hail: the model's MESH (hailcalc.py, as the warnings and hail icons use it) where hail reaches the ground, as an
  observer sizes it -- usually a bit under MESH, rounded down to a standard size (quarter, golf ball ...)
* tornadoes: the model's tornado tracks (sim.tor_paths): the first sighting, then damage in each town it crosses
* flash flooding: the run's accumulated rain (sim.rain) at the towns, 2"+ in an hour (1.5" in cities) or 3"+ in
  three; heavy rain reports from rain observers as storm totals pass whole inches

Each report is issued as its own LSR product (WFO from the nearest WSR-88D, local time, the "N.N DIR TOWN"
location), saved in the run's folder (reports/lsr_log.txt, reports/reports.csv), drawn on the map and in the
GR2Analyst placefile /poll/lsr.txt.  The PNS (peak measured gusts and rainfall totals, with a summary of the
reports) is written when the storms have been quiet for an hour of model time, when the run stops, or on demand.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import random
import struct
import zlib
from pathlib import Path

import numpy as np

from . import hailcalc

MS_MPH = 2.23694
MM_IN = 25.4
EVERY = 60.0                 # s of model time between looks
EVENT_GAP = 240.0            # s without the hazard at a town: its event is over (and may be reported)
EVENT_MAX = 1200.0           # s: a longer event at one town is reported in parts
HAIL_MIN = 0.60              # in of MESH at the ground for a hail event (reported sizes from 0.50)
WIND_MIN = 52.0              # mph near the ground for a wind event (damage reports from 50 mph estimated)
WIND_ADD = 11.0              # m/s the storm adds over the patch's quiet-air wind (outflow, not the gradient)
VORTEX_R = 5000.0            # m around tornadoes and tornado-strength rotation: the vortex and its inflow are the
                             # tornado's (rear-flank downdraft damage beyond this is still a wind report)
VORTEX_VROT = 25.0           # m/s of low-level Vrot: a near-ground vortex, confirmed as a tornado or not (as the SVRs)
RURAL_HAIL, RURAL_WIND = 1.0, 58.0      # in, mph: what a spotter in the country stops to report
RURAL_RATE = 0.002           # rural reports per km2 of such hazard per minute
FF_1H, FF_1H_CITY, FF_3H = 2.0, 1.5, 3.0     # in: flash flooding at a town
QUIET_PNS = 3600.0           # s without a new report: the event is over, the PNS goes out
MEASURED_KT = 50.0           # kt: a METAR gust this strong is an LSR

SOURCES = {     # report kind -> ((source, weight), ...)
    "TOR": (("TRAINED SPOTTER", 35), ("LAW ENFORCEMENT", 22), ("EMERGENCY MNGR", 15), ("PUBLIC", 16),
            ("AMATEUR RADIO", 12)),
    "TORDMG": (("LAW ENFORCEMENT", 35), ("EMERGENCY MNGR", 35), ("PUBLIC", 20), ("TRAINED SPOTTER", 10)),
    "HAIL": (("PUBLIC", 40), ("TRAINED SPOTTER", 30), ("AMATEUR RADIO", 14), ("LAW ENFORCEMENT", 10),
             ("EMERGENCY MNGR", 6)),
    "WDMG": (("LAW ENFORCEMENT", 30), ("PUBLIC", 30), ("EMERGENCY MNGR", 20), ("TRAINED SPOTTER", 14),
             ("AMATEUR RADIO", 6)),
    "FFLD": (("LAW ENFORCEMENT", 38), ("EMERGENCY MNGR", 30), ("PUBLIC", 22), ("TRAINED SPOTTER", 10)),
    "HRAIN": (("TRAINED SPOTTER", 55), ("PUBLIC", 25), ("AMATEUR RADIO", 20)),
}
DELAY = {       # minutes after the event, earliest .. latest (skewed early)
    "TRAINED SPOTTER": (2, 10), "AMATEUR RADIO": (3, 14), "EMERGENCY MNGR": (8, 40), "LAW ENFORCEMENT": (5, 30),
    "PUBLIC": (8, 55), "ASOS": (3, 12), "AWOS": (3, 12),
}
EVENT = {"TOR": "TORNADO", "HAIL": "HAIL", "WDMG": "TSTM WND DMG", "WGST": "TSTM WND GST",
         "NWGST": "NON-TSTM WND GST", "FFLD": "FLASH FLOOD", "HRAIN": "HEAVY RAIN"}
GROUP = {"TOR": "tornado", "HAIL": "hail", "WDMG": "wind", "WGST": "wind", "NWGST": "wind", "FFLD": "flood",
         "HRAIN": "flood"}
DIR16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
HAIL_SIZES = (0.50, 0.75, 0.88, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00, 4.25, 4.50)
HAIL_WORDS = {0.50: "HALF INCH", 0.75: "PENNY", 0.88: "NICKEL", 1.00: "QUARTER", 1.25: "HALF DOLLAR",
              1.50: "PING PONG BALL", 1.75: "GOLF BALL", 2.00: "HEN EGG", 2.50: "TENNIS BALL", 2.75: "BASEBALL",
              3.00: "TEACUP", 4.00: "SOFTBALL", 4.25: "SOFTBALL", 4.50: "GRAPEFRUIT"}
# ---------------------------------------------------------------- the reports' wording (more variety)
DIR8 = ["NORTH", "NORTHEAST", "EAST", "SOUTHEAST", "SOUTH", "SOUTHWEST", "WEST", "NORTHWEST"]

WIND = {   # tier (estimated mph) -> main lines, details; {in} = " IN TOWN" or "", {d} a diameter, {n} a count
    1: (["LARGE TREE LIMBS DOWN{in}.", "SEVERAL {d} INCH DIAMETER TREE LIMBS DOWN{in}.",
         "TREE LIMBS DOWN ACROSS THE ROAD.", "LARGE LIMBS DOWN ON A HOUSE.", "SMALL TREES AND LARGE LIMBS DOWN{in}.",
         "A FEW TREES DOWN{in}.", "POWER LINE DOWN{in}."],
        ["SOME SHINGLES BLOWN OFF.", "TRASH CANS AND OUTDOOR FURNITURE TOSSED.", "A FENCE BLOWN DOWN.",
         "SCATTERED POWER OUTAGES.", "A SIGN BLOWN OVER.", "DEBRIS ON THE ROADWAY."]),
    2: (["SEVERAL TREES AND POWER LINES DOWN{in}.", "TREES DOWN{in}. ONE ON A HOUSE.",
         "A {d} INCH DIAMETER TREE UPROOTED.", "NUMEROUS LARGE LIMBS AND A FEW TREES DOWN{in}.",
         "POWER POLES LEANING AND LINES DOWN{in}.", "TREE DOWN ON A VEHICLE.",
         "SHINGLES AND SIDING TORN OFF SEVERAL HOMES{in}."],
        ["A CARPORT DESTROYED.", "PART OF A BARN ROOF REMOVED.", "A TRAMPOLINE THROWN INTO A NEIGHBORS YARD.",
         "POWER OUTAGES ACROSS TOWN.", "SEVERAL ROADS BLOCKED BY TREES.", "A STORAGE SHED DESTROYED.",
         "BUSINESS SIGN DAMAGED.", "WINDOWS BLOWN OUT OF A BUSINESS."]),
    3: (["NUMEROUS TREES AND POWER LINES DOWN{in}.", "LARGE TREES UPROOTED{in}. SEVERAL ON HOMES.",
         "WIDESPREAD TREE DAMAGE{in}. MANY ROADS BLOCKED.", "SEVERAL POWER POLES SNAPPED{in}.",
         "ROOF DAMAGE TO SEVERAL HOMES AND BUSINESSES{in}.", "SEMI TRUCK BLOWN OVER ON THE HIGHWAY.",
         "MOBILE HOME ROLLED ONTO ITS SIDE."],
        ["A BARN DESTROYED.", "METAL ROOFING WRAPPED AROUND POWER LINES.", "GARAGE DOOR BLOWN IN.",
         "A CHURCH STEEPLE DAMAGED.", "TRAFFIC SIGNALS DOWN.", "MUCH OF TOWN WITHOUT POWER.",
         "A GAS STATION CANOPY COLLAPSED.", "OUTBUILDINGS DESTROYED."]),
    4: (["WIDESPREAD WIND DAMAGE{in}. NUMEROUS TREES SNAPPED.", "LARGE TREES SNAPPED AND UPROOTED THROUGHOUT TOWN.",
         "ROOFS PEELED OFF SEVERAL HOMES{in}.", "NUMEROUS POWER POLES SNAPPED{in}.",
         "METAL BUILDING DESTROYED. DEBRIS SCATTERED ACROSS FIELDS.", "SEVERAL MOBILE HOMES OVERTURNED{in}."],
        ["A SEMI TRUCK OVERTURNED.", "TRAIN CARS BLOWN OVER ON THE TRACKS.", "A SCHOOL GYMNASIUM ROOF DAMAGED.",
         "EXTENSIVE POWER OUTAGES.", "WALLS OF A WAREHOUSE COLLAPSED.", "HUNDREDS OF TREES DOWN."]),
    5: (["EXTENSIVE STRAIGHT LINE WIND DAMAGE{in}.", "WIDESPREAD DESTRUCTION OF TREES AND POWER LINES{in}.",
         "MANY HOMES WITH MAJOR ROOF DAMAGE{in}. LARGE TREES SNAPPED.",
         "STRAIGHT LINE WIND DAMAGE ACROSS A WIDE SWATH{in}."],
        ["HIGH TENSION POWER TOWERS DOWN.", "MOST OF THE TREES IN TOWN DAMAGED.", "SEVERAL BUSINESSES DESTROYED.",
         "EMERGENCY CREWS STILL CLEARING ROADS.", "DAMAGE PATH SEVERAL MILES WIDE."]),
}
WIND_RURAL = ["AN IRRIGATION PIVOT OVERTURNED.", "HAY BALES ROLLED ACROSS A FIELD.", "A GRAIN BIN BLOWN OFF ITS PAD.",
              "BARN DOORS BLOWN IN.", "FENCE LINES DOWN AND CATTLE LOOSE.", "POWER POLES DOWN ALONG A COUNTY ROAD."]
WIND_PLAINS = ["DUST REDUCED VISIBILITY TO NEAR ZERO.", "BLOWING DUST AND DIRT."]
WIND_PLAINS_RURAL = ["A CENTER PIVOT IRRIGATION SYSTEM FLIPPED.", "A GRAIN BIN CRUSHED.", "A WINDMILL BENT OVER."]
TOWNISH = ("TOWN", "BUSINESS", "SCHOOL", "TRAFFIC", "GAS STATION", "NEIGHBOR", "WAREHOUSE", "MAIN STREET")
WIND_SOUTHEAST = ["SEVERAL PINE TREES SNAPPED.", "A CHICKEN HOUSE DAMAGED.", "TREES DOWN ON SEVERAL VEHICLES.",
                  "LARGE OAK TREE UPROOTED."]

TOR_SEEN = {  # first sightings: weak / middling / strong, night, any
    "weak": ["BRIEF TORNADO TOUCHDOWN IN AN OPEN FIELD.", "ROPE TORNADO OBSERVED.",
             "FUNNEL BRIEFLY TOUCHED DOWN. DIRT AND DEBRIS KICKED UP.", "SMALL TORNADO OBSERVED UNDER THE WALL CLOUD.",
             "BRIEF SPIN UP UNDER THE LEADING EDGE OF THE STORM.", "TORNADO ON THE GROUND. DUST WHIRL BENEATH A FUNNEL."],
    "mid": ["CONE TORNADO ON THE GROUND.", "TORNADO ON THE GROUND WITH DEBRIS IN THE AIR.", "TORNADO CROSSING A ROAD.",
            "STOVEPIPE TORNADO OBSERVED.", "TORNADO MOVING ACROSS OPEN COUNTRY. NO DAMAGE KNOWN YET.",
            "TORNADO ON THE GROUND. TREES BEING SNAPPED.", "ELEPHANT TRUNK TORNADO ON THE GROUND."],
    "strong": ["LARGE WEDGE TORNADO ON THE GROUND.", "LARGE AND DESTRUCTIVE TORNADO ON THE GROUND.",
               "MULTIPLE VORTEX TORNADO ON THE GROUND.", "LARGE TORNADO WITH LOFTED DEBRIS. POWER FLASHES REPORTED.",
               "VIOLENT TORNADO ON THE GROUND. LARGE DEBRIS CLOUD.", "HALF MILE WIDE TORNADO ON THE GROUND."],
    "night": ["TORNADO CONFIRMED BY POWER FLASHES.", "TORNADO VISIBLE IN LIGHTNING.",
              "DEBRIS SEEN IN LIGHTNING. TORNADO ON THE GROUND.", "TORNADO ON THE GROUND. SEEN BY STREET LIGHTS AND LIGHTNING."],
    "wrapped": ["RAIN WRAPPED TORNADO. DIFFICULT TO SEE.", "TORNADO PARTIALLY HIDDEN IN RAIN.",
                "TORNADO EMBEDDED IN HEAVY RAIN. DEBRIS IN THE AIR."],
}
TOR_TOWN = {   # damage in a town by EF: details
    0: ["SHINGLES OFF ROOFS AND TREES DOWN", "TREE LIMBS DOWN AND MINOR ROOF DAMAGE", "A CARPORT DESTROYED AND FENCES DOWN",
        "TRAMPOLINES AND OUTDOOR FURNITURE TOSSED", "GUTTERS AND SIDING TORN OFF HOMES"],
    1: ["ROOF DAMAGE TO SEVERAL HOMES", "A MOBILE HOME ROLLED OVER", "SEVERAL TREES SNAPPED AND UPROOTED",
        "GARAGE DOORS BLOWN IN", "BUSINESS SIGNS DESTROYED", "POWER POLES SNAPPED", "A METAL SHED DESTROYED"],
    2: ["ROOFS REMOVED FROM SEVERAL HOMES", "MOBILE HOMES DESTROYED", "LARGE TREES SNAPPED", "A CHURCH HEAVILY DAMAGED",
        "METAL BUILDINGS DESTROYED", "VEHICLES MOVED AND FLIPPED", "EXTERIOR WALLS DAMAGED ON SOME HOMES"],
    3: ["SEVERAL HOMES DESTROYED", "EXTERIOR WALLS COLLAPSED ON WELL BUILT HOMES", "TREES DEBARKED",
        "VEHICLES TOSSED", "A SCHOOL HEAVILY DAMAGED", "BUSINESSES ALONG MAIN STREET DESTROYED"],
    4: ["MULTIPLE HOMES LEVELED", "A NEIGHBORHOOD DEVASTATED", "VEHICLES THROWN HUNDREDS OF YARDS",
        "ONLY INTERIOR WALLS LEFT STANDING ON SOME HOMES", "TREES COMPLETELY DEBARKED"],
    5: ["WELL BUILT HOMES SWEPT FROM THEIR FOUNDATIONS", "ENTIRE NEIGHBORHOODS LEVELED",
        "CONCRETE BLOCK BUILDINGS LEVELED", "A NEIGHBORHOOD DEVASTATED"],
}
TOR_RURAL = {
    0: ["TREES SNAPPED ALONG A NARROW PATH", "A FEW TREES AND A FENCE DOWN", "OUTBUILDING DAMAGED",
        "CROPS FLATTENED IN A NARROW PATH"],
    1: ["A BARN DESTROYED AT A FARMSTEAD", "POWER POLES SNAPPED ALONG A COUNTY ROAD", "A MOBILE HOME ROLLED",
        "TREES SNAPPED IN A SHELTERBELT", "A MACHINE SHED DESTROYED"],
    2: ["OUTBUILDINGS DESTROYED AND A HOME UNROOFED", "HIGH TENSION POWER LINES DOWN", "A HOME LOST ITS ROOF",
        "LARGE TREES SNAPPED AND A BARN SWEPT AWAY", "A CHICKEN HOUSE DESTROYED"],
    3: ["A HOME DESTROYED. TREES DEBARKED", "A FARMSTEAD DESTROYED", "A CHURCH DESTROYED IN THE COUNTRY",
        "TRANSMISSION TOWERS DOWN"],
    4: ["A HOME SWEPT AWAY", "HOMES SWEPT AWAY BY A VIOLENT TORNADO", "GROUND SCOURING AND DEBARKED TREES"],
}
TOR_TAIL = ["EMERGENCY CREWS RESPONDING.", "ROADS BLOCKED BY DEBRIS.", "GAS LEAKS REPORTED.", "POWER OUT ACROSS THE AREA.",
            "SEARCH AND RESCUE UNDER WAY."]

HAIL_LEAD = ["{w} SIZE HAIL.", "HAIL UP TO {w} SIZE.", "{w} SIZED HAIL REPORTED.", "{s} INCH HAIL.",
             "{w} SIZE HAIL FELL FOR SEVERAL MINUTES.", "HAIL TO {w} SIZE{in}.", "PEA TO {w} SIZE HAIL."]
HAIL_MEAS = ["MEASURED {s} INCH HAIL.", "LARGEST STONE MEASURED {s} INCHES.", "MEASURED {s} INCH HAILSTONE.",
             "HAIL MEASURED AT {s} INCHES WITH A RULER."]
HAIL_SMALL = ["HAIL LASTED {n} MINUTES.", "GROUND COVERED WITH HAIL.", "MOSTLY SMALLER HAIL MIXED IN.",
              "WIND DRIVEN HAIL.", "HAIL STRIPPED LEAVES FROM TREES.", "HAIL ACCUMULATING ON ROADS.",
              "HAIL WITH HEAVY RAIN.", "HAIL BOUNCING OFF THE STREETS."]
HAIL_BIG = ["WINDSHIELDS BROKEN.", "DENTS IN VEHICLES AND DAMAGED SIDING.", "WINDOWS BROKEN ON THE WEST SIDE OF HOMES.",
            "SKYLIGHTS BROKEN.", "ROOF DAMAGE REPORTED.", "HOLES IN VINYL SIDING.", "HAIL DAMAGE TO CARS IN A DEALERSHIP LOT."]
HAIL_RURAL = ["CROP DAMAGE REPORTED.", "HAIL SHREDDED A CORN FIELD.", "HAIL DRIFTS ALONG A COUNTY ROAD."]
TAIL = {
    "PUBLIC": ["RELAYED BY SOCIAL MEDIA.", "PHOTO VIA SOCIAL MEDIA.", "TIME ESTIMATED FROM RADAR.", "DELAYED REPORT."],
    "AMATEUR RADIO": ["REPORT RELAYED BY AMATEUR RADIO NET.", "VIA SKYWARN NET."],
    "LAW ENFORCEMENT": ["TIME ESTIMATED FROM RADAR.", "VIA 911 DISPATCH.", "REPORTED BY COUNTY SHERIFF."],
    "EMERGENCY MNGR": ["TIME ESTIMATED FROM RADAR.", "COUNTY ROAD CREWS CLEARING DEBRIS.", "DAMAGE ASSESSMENT ONGOING."],
    "TRAINED SPOTTER": ["SPOTTER ESTIMATE.", ""],
}

ICON = {"TOR": 1, "HAIL": 2, "HAILSIG": 3, "WDMG": 4, "WGST": 5, "WSIG": 6, "FFLD": 7, "HRAIN": 8}


def icon_of(r: dict) -> int:
    c = r["code"]
    if c == "HAIL":
        return ICON["HAILSIG"] if r["mag"] >= 2.0 else ICON["HAIL"]
    if c in ("WGST", "NWGST"):
        return ICON["WSIG"] if r["mag"] >= 75 else ICON["WGST"]
    if c == "WDMG":
        return ICON["WSIG"] if r["mag"] >= 75 else ICON["WDMG"]
    return ICON.get(c, 4)


def _wrap(text: str, width: int = 60) -> list[str]:
    out, line = [], ""
    for w in text.split():
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return out


def _ll(lat: float, lon: float, sep: str = " ") -> str:
    return f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'}{sep}{abs(lon):.2f}{'W' if lon < 0 else 'E'}"


class StormReports:
    def __init__(self, sim):
        self.sim = sim
        self.items: list = []          # issued reports (dicts), in the order they arrived
        self.pending: list = []        # made, not arrived yet (t_arr in the future)
        self.pns: list = []            # {"n", "t", "final", "text"}
        self.version = 0
        self._rng = random.Random(zlib.crc32(str(getattr(sim, "run_id", "run")).encode()))
        self._last = -1.0e9           # the last tick's look (gusts, rain, events)
        self._last_f = -1.0e9         # the last look at the storms (step)
        self._next_id = 1
        self._wt = None
        self._towns = None             # arrays: x, y, pop, r (m), p (chance), name, state
        self._events = {}              # (town, "hail" | "wind") -> {peak, t, x, y, start, last}
        self._tor = {}                 # tornado id -> {"tlast", "reported", "towns", "try", "rural"}
        self._gusts_seen = set()       # (icao, obs_t) of METAR gusts made into reports
        self._rain = {}                # town -> [(t, mm)] of the last 3 h
        self._rain_total = {}          # town -> mm (the storm total so far)
        self._ff = {}                  # town -> t of its last flash flood report
        self._hr_done = {}             # town -> inches already reported as heavy rain
        self._last_new = None          # t of the newest arrival (QUIET_PNS)
        self._pns_at = 0               # len(items) at the last PNS
        self._failed = set()
        self._dirty = False

    # ------------------------------------------------------------ geography
    def _geo(self):
        if self._wt is None:
            from .warntext import WarnText
            self._wt = WarnText(self.sim)
            self._wt._load()
            cs = self._wt._cities or []
            pop = np.array([max(c["pop"], 1.0) for c in cs], float)
            self._towns = {
                "x": np.array([c["x"] for c in cs], float), "y": np.array([c["y"] for c in cs], float),
                "pop": pop, "name": [c["name"] for c in cs], "state": [c["state"] for c in cs],
                # the area a town's people see (m) and how likely they are to report what hits it
                "r": 1500.0 + 1350.0 * np.log10(np.maximum(pop, 100.0) / 100.0),
                "p": np.clip(0.12 + 0.21 * np.log10(np.maximum(pop, 10.0) / 10.0)
                             + np.where(pop >= 10000.0, 0.08, 0.0), 0.15, 0.97),
            }
        return self._wt

    def _city(self, x: float, y: float) -> tuple[str, str]:
        """('2 SSW BINGER', state) the way an LSR places a point: miles and direction from the nearest town."""
        T = self._towns
        if T is None or not len(T["x"]):
            return "OPEN COUNTRY", ""
        d = np.hypot(T["x"] - x, T["y"] - y)
        # the nearest town, small places (under 200 people) only when much closer than a real one
        score = d / np.where(T["pop"] >= 200.0, 1.0, 0.6)
        k = int(np.argmin(score))
        name, dm = T["name"][k].upper(), float(d[k])
        miles = dm / 1609.344
        if miles < 0.5:
            return name, T["state"][k]
        ang = (math.degrees(math.atan2(x - T["x"][k], y - T["y"][k])) + 360.0) % 360.0
        lon = float(self.sim.proj.inv(T["x"][k], T["y"][k])[1])
        ang = (ang + float(self.sim.proj.north_angle(lon))) % 360.0
        dist = f"{miles:.0f}" if miles >= 2.0 else f"{miles:.1f}"
        return f"{dist} {DIR16[int((ang + 11.25) // 22.5) % 16]} {name}", T["state"][k]

    def _local_hour(self, t: float, lon: float) -> float:
        h = ((self.sim.start_ms / 1000.0 + t) / 3600.0) % 24.0
        return (h + lon / 15.0) % 24.0

    def _night(self, t: float, x: float, y: float) -> float:
        lon = float(self.sim.proj.inv(x, y)[1])
        h = self._local_hour(t, lon)
        return 0.55 if (h >= 22.0 or h < 6.0) else 0.8 if (h >= 20.5 or h < 7.0) else 1.0

    # ------------------------------------------------------------ making reports
    def _source(self, kind: str) -> str:
        opts = SOURCES[kind]
        k = self._rng.uniform(0, sum(w for _, w in opts))
        for s, w in opts:
            k -= w
            if k <= 0:
                return s
        return opts[-1][0]

    def _delay(self, source: str) -> float:
        lo, hi = DELAY.get(source, (5, 30))
        return 60.0 * (lo + (hi - lo) * self._rng.random() ** 1.6)

    def _water(self, x: float, y: float) -> bool:
        """Open water or a lake at a point (the land cover's water and lakes, the hurricane run's sea)."""
        env = self.sim.env
        try:
            lc = getattr(env, "landcover", None)
            if lc is not None:
                lat, lon = self.sim.proj.inv(np.array([x]), np.array([y]))
                if int(np.asarray(lc.category(lat, lon)).ravel()[0]) in (17, 21):
                    return True
            ocean = getattr(env, "ocean", None)
            if ocean is not None and bool(np.asarray(ocean.water(np.array([x]), np.array([y]))).ravel()[0]):
                return True
        except Exception:
            pass
        return False

    def _make(self, code: str, t_ev: float, t_arr: float, x: float, y: float, mag: float, magtxt: str,
              source: str, remarks: str, home=None, **extra) -> dict | None:
        """A report, unless it would be on water: people report from land (a town's report goes to the town then);
        the stations' measured gusts are where the stations are."""
        if code not in ("WGST", "NWGST") and self._water(x, y):
            if home is None or self._water(*home):
                return None
            x, y = home
        wt = self._geo()
        lat, lon = (float(v) for v in self.sim.proj.inv(x, y))
        c = wt._county_of(x, y) if wt._counties else None
        city, st = self._city(x, y)
        county = c["name"].upper() if c is not None else ""
        state = c["state"] if c is not None else st
        r = dict(id=self._next_id, code=code, event=EVENT[code], group=GROUP[code], t=float(t_ev), t_arr=float(t_arr),
                 x=float(x), y=float(y), lat=round(lat, 4), lon=round(lon, 4), mag=mag, magtxt=magtxt,
                 source=source, remarks=remarks.upper(), city=city, county=county, st=state, text=None, **extra)
        self._next_id += 1
        self.pending.append(r)
        return r

    def _near_report(self, group: str, x: float, y: float, t: float, km: float, minutes: float) -> bool:
        return any(r["group"] == group and abs(r["t"] - t) <= minutes * 60.0
                   and math.hypot(r["x"] - x, r["y"] - y) <= km * 1000.0 for r in self.pending + self.items)

    # ------------------------------------------------------------ the run's hazards
    def step(self, fields: dict, t: float) -> None:
        """With the run's radar fields (under the run's lock): the storms' hail, winds and tornadoes, once a model
        minute."""
        if t < self._last_f - 1.0:
            self._rollback(t)
        if t - self._last_f < EVERY:
            return
        self._last_f = t
        self._geo()
        self._guard("storms", lambda: self._hazards(fields, t))
        self._guard("tornadoes", lambda: self._tornadoes(t))

    def tick(self, t: float) -> None:
        """Every model step (under the run's lock): measured gusts, rain and flooding once a model minute, the
        events that are over, the reports that have come in, and the PNS once the storms have been quiet."""
        if t < self._last - 1.0:
            self._rollback(t)
        if t - self._last >= EVERY:
            self._last = t
            self._geo()
            self._guard("gusts", lambda: self._measured(t))
            self._guard("rain", lambda: self._flooding(t))
            self._guard("events", lambda: self._close_events(t, False))
        self._deliver(t)
        if (self._last_new is not None and len(self.items) > self._pns_at and not self.pending
                and not self._events and t - self._last_new >= QUIET_PNS):
            self.issue_pns(t, final=False, auto=True)

    def _guard(self, name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:               # a report must never stop the run
            if name not in self._failed:
                self._failed.add(name)
                try:
                    self.sim.engine.note("error", f"storm reports ({name}): {exc}")
                except Exception:
                    pass

    def _rollback(self, t: float) -> None:
        self.items = [r for r in self.items if r["t_arr"] <= t]
        self.pending = [r for r in self.pending if r["t"] <= t]
        self.pns = [p for p in self.pns if p["t"] <= t]
        self._pns_at = min(self._pns_at, len(self.items))
        self._events = {}
        for k, v in self._tor.items():
            v["tlast"] = min(v["tlast"], t)
        for k in list(self._rain):
            self._rain[k] = [q for q in self._rain[k] if q[0] <= t]
        self._ff = {k: v for k, v in self._ff.items() if v <= t}
        self._last = t - EVERY
        self._last_f = t - EVERY
        self._last_new = max((r["t_arr"] for r in self.items), default=None)
        self._dirty = True
        self.version += 1

    def _hazards(self, fields: dict, t: float) -> None:
        """Hail at the ground and storm winds near it, at the towns (events) and out in the country (spotters)."""
        import cupy as cp
        sim = self.sim
        z_h = np.asarray(sim.env.z_h, float)
        T = self._towns
        tors = [c for c in getattr(sim.tornadoes, "items", []) if getattr(c, "found", False)]
        coarse = max((f.dx for f in fields.values()), default=0.0)
        town_val = {}                                  # (town, kind) -> (value, x, y)
        for f in fields.values():
            dbz = f.dbz
            if float(dbz[0].max()) < 30.0:
                continue
            h0, h20 = hailcalc.levels(f.T, z_h)
            hail = hailcalc.mesh(hailcalc.shi(dbz, z_h, h0, h20))
            hail = cp.where((dbz[0] - hailcalc.DBZ_BIAS) >= 45.0, hail, 0.0)       # hail reaching the ground
            spd = cp.hypot(f.uc[0], f.vc[0])
            th0 = getattr(f, "thp0", None)
            storm = dbz[0] >= 30.0
            quiet = dbz[0] < 15.0
            if th0 is not None:
                storm = storm | (th0 <= -1.0)
                quiet = quiet & (th0 > -1.0)
            bg = float(cp.median(spd[quiet])) if int(quiet.sum()) >= 50 else 0.0
            wind = cp.where(storm & (spd >= bg + WIND_ADD), spd * MS_MPH, 0.0)
            hail_h, wind_h = cp.asnumpy(hail).astype(np.float32), cp.asnumpy(wind).astype(np.float32)
            xs = f.x0 + (np.arange(f.nx) + 0.5) * f.dx
            ys = f.y0 + (np.arange(f.ny) + 0.5) * f.dx
            if (wind_h >= WIND_MIN).any():             # the tornadoes' own winds and inflow are tornado reports
                self._clear_vortices(wind_h, f, xs, ys, z_h, tors)
            for kind, grid, thr in (("hail", hail_h, HAIL_MIN), ("wind", wind_h, WIND_MIN)):
                jj, ii = np.nonzero(grid >= thr)
                if not len(jj):
                    continue
                cx, cy, cv = xs[ii], ys[jj], grid[jj, ii]
                # towns within reach of any of these cells
                x0, x1, y0, y1 = cx.min(), cx.max(), cy.min(), cy.max()
                cand = np.nonzero((T["x"] >= x0 - T["r"]) & (T["x"] <= x1 + T["r"])
                                  & (T["y"] >= y0 - T["r"]) & (T["y"] <= y1 + T["r"]))[0]
                covered = np.zeros(len(cv), bool)
                for k in cand:
                    d2 = (cx - T["x"][k]) ** 2 + (cy - T["y"][k]) ** 2
                    m = d2 <= T["r"][k] ** 2
                    if not m.any():
                        continue
                    covered |= m
                    q = int(np.argmax(np.where(m, cv, -1.0)))
                    best = town_val.get((int(k), kind))
                    if best is None or cv[q] > best[0]:
                        town_val[(int(k), kind)] = (float(cv[q]), float(cx[q]), float(cy[q]))
                # out in the country: trained spotters with the strongest storms, now and then
                if f.dx >= coarse - 1e-6:
                    rural = ~covered & (cv >= (RURAL_HAIL if kind == "hail" else RURAL_WIND))
                    n = int(rural.sum())
                    if n:
                        area = n * f.dx * f.dx / 1.0e6
                        q = int(self._rng.choice(np.nonzero(rural)[0]))
                        p = (1.0 - math.exp(-RURAL_RATE * area)) * self._night(t, cx[q], cy[q])
                        if self._rng.random() < p and not self._near_report(kind, cx[q], cy[q], t, 8.0, 15.0):
                            self._rural(kind, float(cv[q]), float(cx[q]), float(cy[q]), t)
        for (k, kind), (v, x, y) in town_val.items():
            e = self._events.get((k, kind))
            if e is None:
                self._events[(k, kind)] = dict(peak=v, t=t, x=x, y=y, start=t, last=t)
            else:
                e["last"] = t
                if v > e["peak"]:
                    e.update(peak=v, t=t, x=x, y=y)

    def _clear_vortices(self, wind_h: np.ndarray, f, xs: np.ndarray, ys: np.ndarray, z_h, tors) -> None:
        """Zero the winds within VORTEX_R of every tornado the tracker has found and of tornado-strength
        low-level rotation (VORTEX_VROT, confirmed or not), as the SVR warnings leave them out."""
        near = np.zeros(wind_h.shape, bool)
        for c in tors:
            near |= ((xs[None, :] - c.x) ** 2 + (ys[:, None] - c.y) ** 2) <= VORTEX_R ** 2
        try:
            import cupy as cp
            from . import radar as rd
            vr = rd.lowlevel_vrot(f.uc, f.vc, z_h, f.dx, getattr(f, "cyc", 1.0))
            jj, ii = (np.asarray(cp.asnumpy(a)) for a in cp.nonzero(vr >= VORTEX_VROT))
            if len(jj):
                step = max(len(jj) // 150, 1)              # a vortex is a few cells: a sample of them is enough
                for j, i in zip(jj[::step], ii[::step]):
                    near |= ((xs[None, :] - xs[i]) ** 2 + (ys[:, None] - ys[j]) ** 2) <= VORTEX_R ** 2
        except Exception:
            pass
        wind_h[near] = 0.0

    def _close_events(self, t: float, all_: bool) -> None:
        T = self._towns
        for key in list(self._events):
            e = self._events[key]
            if not (all_ or t - e["last"] >= EVENT_GAP or e["last"] - e["start"] >= EVENT_MAX):
                continue
            del self._events[key]
            k, kind = key
            pop = float(T["pop"][k])
            tries = 1 + (pop >= 20000) + (pop >= 100000) + (pop >= 400000)     # cities: several reporters
            p = float(T["p"][k]) * self._night(e["t"], e["x"], e["y"])
            for n in range(tries):
                if self._rng.random() >= p:
                    continue
                if n:                                  # another report from elsewhere in a big city
                    a, rr = self._rng.uniform(0, 2 * math.pi), self._rng.uniform(0.3, 1.0) * float(T["r"][k])
                    x, y = e["x"] + rr * math.sin(a), e["y"] + rr * math.cos(a)
                else:
                    x, y = e["x"], e["y"]
                home = (float(T["x"][k]), float(T["y"][k]))
                if kind == "hail":
                    self._hail_report(e["peak"], x, y, e["t"], e["last"], town=T["name"][k], home=home)
                else:
                    self._wind_report(e["peak"], x, y, e["t"], e["last"], town=T["name"][k], home=home)

    # ------------------------------------------------------------ hail and wind
    # ------------------------------------------------------------ wording helpers
    def _region(self, x: float, y: float) -> str:
        lat, lon = (float(v) for v in self.sim.proj.inv(x, y))
        if -104.0 <= lon <= -95.0 and 30.0 <= lat <= 46.0:
            return "plains"
        if -95.0 < lon < -76.0 and lat < 36.5:
            return "southeast"
        return ""

    def _side(self, x: float, y: float, home) -> str:
        """Which side of a town (x, y) is on: NORTH ... NORTHWEST, or CENTRAL near its middle."""
        if home is None:
            return ""
        dx, dy = x - home[0], y - home[1]
        if math.hypot(dx, dy) < 800.0:
            return "CENTRAL"
        lon = float(self.sim.proj.inv(home[0], home[1])[1])
        ang = (math.degrees(math.atan2(dx, dy)) + float(self.sim.proj.north_angle(lon)) + 360.0) % 360.0
        return DIR8[int((ang + 22.5) // 45) % 8]

    def _tail(self, source: str, p: float = 0.45, hail: bool = False) -> str:
        opts = [s for s in TAIL.get(source, []) if s and not (hail and ("DEBRIS" in s or "DAMAGE" in s))]
        return self._rng.choice(opts) if opts and self._rng.random() < p else ""

    @staticmethod
    def _join(parts) -> str:
        return " ".join(s for s in parts if s)

    # ------------------------------------------------------------ hail and wind
    def _hail_report(self, mesh: float, x: float, y: float, t_ev: float, t_end: float, town: str | None = None,
                     home=None):
        source = self._source("HAIL")
        size = mesh * min(max(self._rng.triangular(0.55, 1.05, 0.82), 0.5), 1.05)
        size = max((s for s in HAIL_SIZES if size + 1e-6 >= s), default=0.0)
        if size < 0.5:
            return
        measured = source == "TRAINED SPOTTER" and self._rng.random() < 0.5
        word = "MARBLE" if size < 0.75 else HAIL_WORDS[size]
        kw = dict(w=word, s=f"{size:.2f}", n=self._rng.randint(2, 15), **{"in": f" IN {town.upper()}" if town else ""})
        rem = [self._rng.choice(HAIL_MEAS if measured else HAIL_LEAD).format(**kw)]
        if size >= 1.75 and self._rng.random() < 0.55:
            rem.append(self._rng.choice(HAIL_BIG))
        elif self._rng.random() < 0.4:
            rem.append(self._rng.choice(HAIL_SMALL).format(**kw))
        if town is None and self._rng.random() < 0.3:
            rem.append(self._rng.choice(HAIL_RURAL))
        if not measured:
            rem.append(self._tail(source, 0.4, hail=True))
        self._make("HAIL", t_ev, t_end + self._delay(source), x, y, size, f"{'M' if measured else 'E'}{size:.2f} INCH",
                   source, self._join(rem), home=home)

    def _wind_report(self, mph: float, x: float, y: float, t_ev: float, t_end: float, town: str | None = None,
                     home=None):
        source = self._source("WDMG")
        est = int(round(mph * self._rng.uniform(0.85, 1.08) / 5.0) * 5)
        if est < 50:
            return
        tier = 1 if est < 60 else 2 if est < 70 else 3 if est < 80 else 4 if est < 95 else 5
        leads, details = WIND[tier]
        if town is None:                                   # out in the country: no "in town", no businesses
            leads = [s for s in leads if not any(w in s for w in TOWNISH)] or leads
            details = [s for s in details if not any(w in s for w in TOWNISH)] or details
        kw = {"in": f" IN {town.upper()}" if town else "",
              "d": self._rng.choice({1: (4, 6, 8), 2: (8, 10, 12, 14), 3: (12, 18, 24), 4: (18, 24, 30),
                                     5: (24, 30, 36)}[tier]), "n": self._rng.randint(3, 12)}
        rem = [self._rng.choice(leads).format(**kw)]
        pool = details + ([s for s in WIND[tier - 1][1] if town or not any(w in s for w in TOWNISH)]
                          if tier > 1 else [])
        for d in self._rng.sample(pool, min(len(pool), 1 + (tier >= 3 and self._rng.random() < 0.4))):
            if self._rng.random() < 0.65:
                rem.append(d)
        region = self._region(x, y)
        if self._rng.random() < 0.3:
            extra = (WIND_PLAINS if region == "plains" else WIND_SOUTHEAST if region == "southeast" else []) + \
                ((WIND_RURAL + (WIND_PLAINS_RURAL if region == "plains" else [])) if town is None else [])
            if extra:
                rem.append(self._rng.choice(extra))
        side = self._side(x, y, home)
        if town and side and side != "CENTRAL" and self._rng.random() < 0.3:
            rem.append(f"DAMAGE MAINLY ON THE {side} SIDE OF TOWN.")
        rem.append(self._tail(source))
        self._make("WDMG", t_ev, t_end + self._delay(source), x, y, est, f"E{est} MPH", source, self._join(rem),
                   home=home)

    def _rural(self, kind: str, v: float, x: float, y: float, t: float) -> None:
        # a spotter in the country: right as it happens, a few minutes on the radio
        if kind == "hail":
            self._hail_report(v, x, y, t, t + 120.0)
        else:
            self._wind_report(v, x, y, t, t + 60.0)

    # ------------------------------------------------------------ tornadoes
    def _tornadoes(self, t: float) -> None:
        paths = getattr(self.sim, "tor_paths", None) or {}
        T = self._towns
        for tid, pts in list(paths.items()):
            st = self._tor.setdefault(tid, {"tlast": -1.0e9, "reported": False, "towns": set(), "try": -1.0e9,
                                             "rural": -1.0e9})
            for p in pts:
                tp, x, y = p[0], p[1], p[2]
                ef = p[7] if len(p) > 7 and p[7] is not None else 0
                if tp <= st["tlast"] or tp > t:
                    continue
                if "px" in st and math.hypot(x - st["px"], y - st["py"]) > 300.0:      # its motion, for the wording
                    lon_ = float(self.sim.proj.inv(x, y)[1])
                    ang = (math.degrees(math.atan2(x - st["px"], y - st["py"])) + float(self.sim.proj.north_angle(lon_))
                           + 360.0) % 360.0
                    st["dir"] = DIR8[int((ang + 22.5) // 45) % 8]
                st["px"], st["py"] = x, y
                st["tlast"] = tp
                if ef < 0:
                    continue
                d = np.hypot(T["x"] - x, T["y"] - y)
                k = int(np.argmin(d)) if len(d) else -1
                dk = float(d[k]) if k >= 0 else 1e9
                night = self._night(tp, x, y)
                if not st["reported"] and tp - st["try"] >= 60.0:
                    st["try"] = tp
                    p_rep = (0.30 + 0.45 * math.exp(-dk / 8000.0) + 0.08 * ef) * (0.7 if night < 1.0 else 1.0)
                    if self._rng.random() < min(p_rep, 0.95):
                        st["reported"] = True
                        src = self._source("TOR")
                        band = "night" if night < 1.0 else "weak" if ef <= 0 else "mid" if ef <= 2 else "strong"
                        if self._rng.random() < 0.15:
                            band = "wrapped"
                        rem = self._rng.choice(TOR_SEEN[band])
                        mv = st.get("dir")
                        if mv and self._rng.random() < 0.5:
                            rem += f" MOVING {mv}."
                        rem = self._join([rem, self._tail(src, 0.25)])
                        jx, jy = self._rng.gauss(0, 300.0), self._rng.gauss(0, 300.0)
                        self._make("TOR", tp, tp + self._delay(src) * 0.6, x + jx, y + jy, 0.0, "", src, rem,
                                   ef=int(ef), tor=int(tid))
                # damage in the towns it crosses
                inside = np.nonzero(d <= np.maximum(T["r"] * 0.8, 1200.0))[0]
                for k2 in inside:
                    k2 = int(k2)
                    if k2 in st["towns"]:
                        continue
                    st["towns"].add(k2)
                    if self._rng.random() < (0.9 if T["pop"][k2] >= 200 else 0.55):
                        self._tor_damage(tid, ef, x, y, tp, T["name"][k2],
                                         home=(float(T["x"][k2]), float(T["y"][k2])))
                # damage out in the country, now and then along a strong one
                if ef >= 1 and tp - st["rural"] >= 360.0 and dk > 4000.0:
                    st["rural"] = tp
                    if self._rng.random() < 0.25 + 0.1 * ef:
                        self._tor_damage(tid, ef, x, y, tp, None)

    def _tor_damage(self, tid, ef: int, x: float, y: float, tp: float, town: str | None, home=None) -> None:
        src = self._source("TORDMG")
        e = max(int(ef), 0)
        if town is None:
            own = list(TOR_RURAL[min(e, 4)])
            region = self._region(x, y)
            if region == "southeast" and e >= 1:
                own += ["CHICKEN HOUSES DESTROYED", "PINE TREES SNAPPED IN A WIDE PATH"]
            if region == "plains" and 1 <= e <= 3:
                own += ["AN IRRIGATION PIVOT FLIPPED", "GRAIN BINS DESTROYED"]
            picks = [self._rng.choice(own)]
            more = [s for s in own + (TOR_RURAL[min(e, 4) - 1] if e >= 1 else []) if s not in picks]
            if more and self._rng.random() < 0.4:
                picks.append(self._rng.choice(more))
            lead = self._rng.choice(["TORNADO DAMAGE IN OPEN COUNTRY.", "", "TORNADO CROSSED A COUNTY ROAD.", ""])
            if "COUNTY ROAD" in lead and any("COUNTY ROAD" in p for p in picks):
                lead = ""
            rem = [lead] + [p + "." for p in picks]
        else:
            T_ = town.upper()
            side = self._side(x, y, home)
            leads = [f"TORNADO DAMAGE IN {T_}.", f"TORNADO MOVED THROUGH {T_}.", f"TORNADO DAMAGE REPORTED IN {T_}."]
            if side and side != "CENTRAL":
                leads += [f"TORNADO STRUCK THE {side} SIDE OF {T_}.", f"TORNADO DAMAGE ON THE {side} SIDE OF {T_}."]
            elif side == "CENTRAL":
                leads += [f"TORNADO MOVED THROUGH THE MIDDLE OF {T_}."]
            picks = [self._rng.choice(TOR_TOWN[min(e, 5)])]
            more = [s for s in TOR_TOWN[min(e, 5)] + (TOR_TOWN[min(e, 5) - 1] if e >= 1 else []) if s not in picks]
            if more and self._rng.random() < 0.55:
                picks.append(self._rng.choice(more))
            rem = [self._rng.choice(leads),
                   (" AND ".join(picks) if not any(" AND " in p for p in picks) else ". ".join(picks)) + "."]
            if e >= 2 and self._rng.random() < 0.4:
                rem.append(self._rng.choice(TOR_TAIL if e >= 3 else TOR_TAIL[:4]))
            elif self._rng.random() < 0.25:
                rem.append(self._rng.choice(TOR_TAIL[:2]))
        rem.append(self._tail(src, 0.35))
        jx, jy = self._rng.gauss(0, 400.0), self._rng.gauss(0, 400.0)
        self._make("TOR", tp, tp + self._delay(src), x + jx, y + jy, 0.0, "", src, self._join(rem), ef=int(ef),
                   tor=int(tid), damage=True)

    # ------------------------------------------------------------ measured gusts (METARs)
    def _measured(self, t: float) -> None:
        net = getattr(self.sim, "metars", None)
        if net is None:
            return
        for g in list(net.gusts):
            key = (g["icao"], g["obs_t"])
            if key in self._gusts_seen or g["kt"] < MEASURED_KT or g["obs_t"] > t:
                continue
            self._gusts_seen.add(key)
            src = "AWOS" if g.get("placed") else "ASOS"
            code = "WGST" if g.get("ts") else "NWGST"
            mph = int(g["mph"])
            name = str(g.get("name") or g["icao"]).upper()
            rem = f"MEASURED BY THE {name} {src} ({g['icao']})."
            x, y = g["x"], g["y"]
            self._make(code, g["t"], g["obs_t"] + self._delay(src), x, y, mph, f"M{mph} MPH", src, rem,
                       icao=g["icao"])

    # ------------------------------------------------------------ rain
    def _rain_at(self, acc: dict, x: float, y: float, r: float, dx: float, tile: int) -> float:
        i0, i1 = int((x - r) // dx), int((x + r) // dx)
        j0, j1 = int((y - r) // dx), int((y + r) // dx)
        best = 0.0
        for tj in range(j0 // tile, j1 // tile + 1):
            for ti in range(i0 // tile, i1 // tile + 1):
                a = acc.get((ti, tj))
                if a is None:
                    continue
                sub = a[max(j0 - tj * tile, 0):min(j1 - tj * tile + 1, tile),
                        max(i0 - ti * tile, 0):min(i1 - ti * tile + 1, tile)]
                if sub.size:
                    best = max(best, float(sub.max()))
        return best

    def _flooding(self, t: float) -> None:
        from .products import TRACK_TILE
        store = getattr(self.sim, "rain", None)
        if store is None or not store.acc:
            return
        dx = float(self.sim.env.grid.dx)
        tile = TRACK_TILE
        wet = {k for k, a in store.acc.items() if float(a.max()) >= 6.0}      # quarter inch somewhere in the tile
        if not wet:
            return
        T = self._towns
        ti = np.floor(T["x"] / dx / tile).astype(np.int64)
        tj = np.floor(T["y"] / dx / tile).astype(np.int64)
        wx = np.array([k[0] for k in wet]); wy = np.array([k[1] for k in wet])
        near = np.zeros(len(ti), bool)
        for a, b in zip(wx, wy):
            near |= (np.abs(ti - a) <= 1) & (np.abs(tj - b) <= 1)
        for k in np.nonzero(near)[0]:
            k = int(k)
            mm = self._rain_at(store.acc, T["x"][k], T["y"][k], min(float(T["r"][k]), 3000.0), dx, tile)
            if mm < 2.0 and k not in self._rain:
                continue
            hist = self._rain.setdefault(k, [])
            hist.append((t, mm))
            while hist and hist[0][0] < t - 3 * 3600.0 - 60.0:
                hist.pop(0)
            self._rain_total[k] = mm

            def ago(s):
                old = [q for q in hist if q[0] <= t - s]
                return mm - (old[-1][1] if old else hist[0][1])
            h1, h3 = ago(3600.0) / MM_IN, ago(3 * 3600.0) / MM_IN
            pop = float(T["pop"][k])
            thr1, thr3 = (FF_1H_CITY if pop >= 20000 else FF_1H), FF_3H
            fl = getattr(self.sim, "flood", None)
            if fl is not None:                       # the same local guidance as the flash flood warnings (flood.py)
                try:
                    g1, g3, _ = fl.ffg_at(float(T["x"][k]), float(T["y"][k]))
                    if math.isfinite(g1):
                        thr1, thr3 = g1, g3
                except Exception:
                    pass
            if (h1 >= thr1 or h3 >= thr3) and t - self._ff.get(k, -1.0e9) >= 3 * 3600.0:
                self._ff[k] = t                                  # one look per flood at a town
                if self._rng.random() < min(0.5 + 0.5 * float(T["p"][k]), 0.97):
                    self._flood_report(k, h1, h3, t)
            # heavy rain: an observer's storm total as it passes each whole inch from 2"
            tot = mm / MM_IN
            done = self._hr_done.get(k, 1)
            if tot >= done + 1 and tot >= 2.0:
                self._hr_done[k] = int(tot)
                if self._observer(k) and self._rng.random() < 0.35:
                    src = self._source("HRAIN")
                    a, rr = self._rng.uniform(0, 2 * math.pi), self._rng.uniform(0.0, 0.8) * float(T["r"][k])
                    x, y = T["x"][k] + rr * math.sin(a), T["y"][k] + rr * math.cos(a)
                    self._make("HRAIN", t, t + self._delay(src), x, y, round(tot, 2), f"M{tot:.2f} INCH", src, home=(float(T["x"][k]), float(T["y"][k])), remarks=
                               self._rng.choice(["STORM TOTAL RAINFALL SO FAR.", "RAIN GAUGE STORM TOTAL.",
                                                 f"{h1:.2f} INCHES IN THE LAST HOUR."]))

    def _observer(self, k: int) -> bool:
        """Whether a town has a rain observer (a fixed draw per town: ~40 % of towns of 300+)."""
        T = self._towns
        if T["pop"][k] < 300:
            return False
        return zlib.crc32(f"{T['name'][k]}|{T['state'][k]}".encode()) % 100 < 40

    def _flood_report(self, k: int, h1: float, h3: float, t: float) -> None:
        T = self._towns
        src = self._source("FFLD")
        town = T["name"][k].upper()
        heavy = max(h1, h3 / 1.5)
        if heavy < 2.5:
            rem = self._rng.choice([f"WATER OVER ROADWAYS IN {town}.", f"SEVERAL STREETS FLOODED IN {town}.",
                                    "WATER OVER THE ROAD AT A LOW WATER CROSSING."])
        elif heavy < 3.5:
            rem = self._rng.choice([f"SEVERAL ROADS CLOSED DUE TO FLASH FLOODING IN {town}.",
                                    "CREEK OUT OF ITS BANKS. ROADS CLOSED.", "VEHICLE STALLED IN FLOOD WATERS."])
        else:
            rem = self._rng.choice([f"WATER ENTERING HOMES IN {town}. WATER RESCUES UNDER WAY.",
                                    "MAJOR FLASH FLOODING. CARS SWEPT OFF A ROAD.",
                                    f"FLASH FLOOD EMERGENCY CONDITIONS IN {town}. MULTIPLE WATER RESCUES."])
        if src == "TRAINED SPOTTER":
            rem += f" {h1:.2f} INCHES OF RAIN IN THE PAST HOUR."
        a, rr = self._rng.uniform(0, 2 * math.pi), self._rng.uniform(0.0, 0.7) * float(T["r"][k])
        self._make("FFLD", t, t + self._delay(src), T["x"][k] + rr * math.sin(a), T["y"][k] + rr * math.cos(a),
                   round(h1, 2), "", src, rem, home=(float(T["x"][k]), float(T["y"][k])))

    # ------------------------------------------------------------ issuing
    def _deliver(self, t: float, everything: bool = False) -> None:
        due = [r for r in self.pending if everything or r["t_arr"] <= t]
        if not due:
            if self._dirty:
                self._save()
            return
        due.sort(key=lambda r: r["t_arr"])
        ids = {r["id"] for r in due}
        self.pending = [r for r in self.pending if r["id"] not in ids]
        for r in due:
            r["text"] = self._lsr(r)
            self.items.append(r)
        self._last_new = max(r["t_arr"] for r in due)
        self.version += 1
        self._save()
        try:                                   # the Log: tornadoes and measured severe gusts only
            for r in due:
                if r["code"] == "TOR" and not r.get("damage"):
                    self.sim.engine.note("storm", f"LSR: tornado reported {r['city']} {r['st']} ({r['source'].lower()})")
                elif r["code"] in ("WGST", "NWGST"):
                    self.sim.engine.note("storm", f"LSR: {r['mag']} mph gust measured at {r.get('icao', r['city'])}")
        except Exception:
            pass

    def _lsr(self, r: dict) -> str:
        wt = self._wt
        office, oid = wt.office(r["x"], r["y"])
        issued = wt._clock(r["t_arr"], r["st"], r["lon"])
        ev = wt._clock(r["t"], r["st"], r["lon"])
        ampm = lambda d: "AM" if d.hour < 12 else "PM"
        hdr = f"{issued.hour % 12 or 12}{issued.minute:02d} {ampm(issued)} {issued.tzname()} " \
              f"{issued:%a %b} {issued.day} {issued.year}".upper()
        L = ["PRELIMINARY LOCAL STORM REPORT", f"NATIONAL WEATHER SERVICE {office.upper()}", hdr, "",
             "..TIME...   ...EVENT...      ...CITY LOCATION...     ...LAT.LON...",
             "..DATE...   ....MAG....      ..COUNTY LOCATION..ST.. ...SOURCE....",
             "            ..REMARKS..", ""]
        L.append(f"{ev:%I%M} {ampm(ev)}".ljust(12) + r["event"].ljust(17) + r["city"][:23].ljust(24)
                 + _ll(r["lat"], r["lon"]))
        L.append(f"{ev:%m/%d/%Y}".ljust(12) + r["magtxt"].ljust(17) + r["county"][:18].ljust(19)
                 + r["st"].ljust(5) + r["source"])
        L.append("")
        L += ["            " + s for s in _wrap(r["remarks"], 60)]
        L += ["", "", "&&", "", f"EVENT NUMBER {oid}{ev:%y%m%d}{r['id']:04d}", "", "$$", ""]
        return "\n".join(L)

    def _dir(self) -> Path | None:
        d = getattr(self.sim, "run_dir", None)
        if d is None:
            return None
        p = Path(d) / "reports"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return p

    def _save(self) -> None:
        self._dirty = False
        d = self._dir()
        if d is None:
            return
        try:
            (d / "lsr_log.txt").write_text("\n".join(r["text"] for r in self.items if r["text"]), encoding="utf-8")
            cols = ["id", "event", "magtxt", "city", "county", "st", "lat", "lon", "source", "remarks"]
            with open(d / "reports.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time_utc", "issued_utc"] + cols)
                for r in self.items:
                    w.writerow([self._utc(r["t"]), self._utc(r["t_arr"])] + [r[c] for c in cols])
        except OSError:
            pass

    def _utc(self, t: float) -> str:
        u = dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=self.sim.start_ms + t * 1000.0)
        return u.strftime("%Y-%m-%d %H:%MZ")

    # ------------------------------------------------------------ the PNS
    def issue_pns(self, t: float, final: bool = False, auto: bool = False) -> str:
        self._geo()
        text = self._pns_text(t, final)
        n = len(self.pns) + 1
        self.pns.append({"n": n, "t": float(t), "final": final, "text": text})
        self._pns_at = len(self.items)
        d = self._dir()
        if d is not None:
            try:
                (d / f"pns_{n:02d}.txt").write_text(text, encoding="utf-8")
            except OSError:
                pass
        self.version += 1
        try:
            self.sim.engine.note("storm", f"Public Information Statement #{n} issued"
                                          f"{' (storms quiet for an hour)' if auto else ''}")
        except Exception:
            pass
        return text

    def finish(self, t: float) -> None:
        """The run stopped: what was still coming in arrives, and the final PNS goes out (if there was weather)."""
        try:
            self._geo()
            self._close_events(t, True)
            self._deliver(t, everything=True)
            if self.items or self._peaks(40.0) or self._rain_list():
                if not self.pns or len(self.items) > self._pns_at or not self.pns[-1]["final"]:
                    self.issue_pns(t, final=True)
        except Exception:
            pass

    def _peaks(self, min_mph: float) -> list:
        """Each METAR station's run-max measured gust (mph) of min_mph or more."""
        net = getattr(self.sim, "metars", None)
        if net is None:
            return []
        S = net.table()
        out = []
        for s in net.st.values():
            if s.best is None:
                continue
            mph = s.best[0] * MS_MPH
            if mph < min_mph:
                continue
            out.append(dict(name=S["name"][s.i], icao=s.icao, x=s.x, y=s.y, lat=float(S["lat"][s.i]),
                            lon=float(S["lon"][s.i]), val=int(round(mph)), t=float(s.best[2]),
                            source="AWOS" if net.placed(s) else "ASOS"))
        return out

    def _rain_list(self) -> list:
        out = []
        net = getattr(self.sim, "metars", None)
        if net is not None:
            S = net.table()
            for s in net.st.values():
                v = s.rain_total / MM_IN
                if v >= 0.10:
                    out.append(dict(name=f"{S['name'][s.i]} ({s.icao})", x=s.x, y=s.y, lat=float(S["lat"][s.i]),
                                    lon=float(S["lon"][s.i]), val=round(v, 2),
                                    source="AWOS" if net.placed(s) else "ASOS"))
        T = self._towns
        for k, mm in self._rain_total.items():
            v = mm / MM_IN
            if v >= 0.25 and self._observer(k):
                lat, lon = (float(q) for q in self.sim.proj.inv(T["x"][k], T["y"][k]))
                out.append(dict(name=T["name"][k], x=float(T["x"][k]), y=float(T["y"][k]), lat=lat, lon=lon,
                                val=round(v, 2), source="TRAINED SPOTTER" if k % 3 else "PUBLIC"))
        out.sort(key=lambda q: -q["val"])
        return out[:60]

    def _pns_text(self, t: float, final: bool) -> str:
        wt = self._wt
        pts = [(r["x"], r["y"]) for r in self.items] or [(0.0, 0.0)]
        cx, cy = float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts]))
        office, oid = wt.office(cx, cy)
        lat_c, lon_c = (float(v) for v in self.sim.proj.inv(cx, cy))
        here = wt._county_of(cx, cy) if wt._counties else None
        st0 = here["state"] if here is not None else (self._city(cx, cy)[1])
        now = wt._clock(t, st0, lon_c)
        t0 = min([r["t"] for r in self.items], default=0.0)
        start = wt._clock(t0, st0, lon_c)
        ampm = lambda d: "AM" if d.hour < 12 else "PM"
        hm = lambda d: f"{d:%I%M} {ampm(d)}"
        span = (f"{start:%B} {start.day} {start.year}" if start.date() == now.date()
                else f"{start:%B} {start.day} TO {now:%B} {now.day} {now.year}")
        L = ["PUBLIC INFORMATION STATEMENT", f"NATIONAL WEATHER SERVICE {office.upper()}",
             f"{now.hour % 12 or 12}{now.minute:02d} {ampm(now)} {now.tzname()} {now:%a %b} {now.day} {now.year}".upper(),
             "", f"...{'' if final else 'PRELIMINARY '}PEAK WIND GUSTS AND RAINFALL TOTALS FROM {span.upper()}...", "",
             "THE FOLLOWING ARE THE HIGHEST MEASURED WIND GUSTS AND RAINFALL TOTALS",
             "FROM THE EVENT, FROM AUTOMATED STATIONS AND WEATHER OBSERVERS.",
             "ALL DATA ARE PRELIMINARY AND SUBJECT TO CHANGE.", ""]

        def grouped(rows, unit, fmt):
            # by state, then county, the largest first within a county
            bucket = {}
            for q in rows:
                c = wt._county_of(q["x"], q["y"]) if wt._counties else None
                st = c["state"] if c is not None else self._city(q["x"], q["y"])[1]
                cn = c["name"] if c is not None else "Unknown"
                kind = (c["kind"] if c is not None else "County") or "County"
                bucket.setdefault(st, {}).setdefault(f"{cn} {kind}", []).append(q)
            out = []
            from .warntext import STATE_NAMES
            for st in sorted(bucket):
                out += [f"...{STATE_NAMES.get(st, st).upper()}...", ""]
                for cn in sorted(bucket[st]):
                    out.append(f"...{cn.upper()}...")
                    for q in sorted(bucket[st][cn], key=lambda q: -q["val"]):
                        out.append(fmt(q))
                    out.append("")
            return out

        gusts = sorted(self._peaks(40.0), key=lambda q: -q["val"])
        L += ["**************** PEAK WIND GUSTS ****************", "",
              "LOCATION                          SPEED    TIME/DATE       LAT/LON          SOURCE", ""]
        if gusts:
            def gfmt(q):
                d = wt._clock(q["t"], self._city(q["x"], q["y"])[1], q["lon"])
                name = f"{q['name']} ({q['icao']})"
                return (f"{name[:32]:<34}{q['val']:>3} MPH  {hm(d)} {d:%m/%d}   "
                        f"{_ll(q['lat'], q['lon'], '/'):<16} {q['source']}")
            L += grouped(gusts, "MPH", gfmt)
        else:
            L += ["NO MEASURED GUSTS OF 40 MPH OR MORE.", ""]
        rain = self._rain_list()
        L += ["**************** RAINFALL TOTALS ****************", "",
              "LOCATION                          AMOUNT   TIME/DATE       LAT/LON          SOURCE", ""]
        if rain:
            def rfmt(q):
                return (f"{q['name'][:32]:<34}{q['val']:>5.2f} IN  {hm(now)} {now:%m/%d}   "
                        f"{_ll(q['lat'], q['lon'], '/'):<16} {q['source']}")
            L += grouped(rain, "IN", rfmt)
        else:
            L += ["NO RAINFALL TOTALS OF 0.10 INCH OR MORE.", ""]
        # what came in as storm reports
        by = {}
        for r in self.items:
            by.setdefault(r["code"], []).append(r)
        L += ["**************** STORM REPORT SUMMARY ****************", ""]
        tors = by.get("TOR", [])
        nt = len({r.get("tor") for r in tors})
        L.append(f"TORNADO REPORTS ............ {len(tors):3d}" + (f"  ({nt} TORNADO{'ES' if nt != 1 else ''})" if tors else ""))
        hail = by.get("HAIL", [])
        big = max(hail, key=lambda r: r["mag"], default=None)
        L.append(f"HAIL REPORTS ............... {len(hail):3d}" +
                 (f"  (LARGEST {big['mag']:.2f} IN, {big['city']} {big['st']})" if big else ""))
        wd = by.get("WDMG", [])
        L.append(f"WIND DAMAGE REPORTS ........ {len(wd):3d}")
        mg = by.get("WGST", []) + by.get("NWGST", [])
        top = max(mg, key=lambda r: r["mag"], default=None)
        L.append(f"MEASURED SEVERE GUSTS ...... {len(mg):3d}" +
                 (f"  (HIGHEST {top['mag']} MPH, {top.get('icao', top['city'])})" if top else ""))
        L.append(f"FLASH FLOOD REPORTS ........ {len(by.get('FFLD', [])):3d}")
        L.append(f"HEAVY RAIN REPORTS ......... {len(by.get('HRAIN', [])):3d}")
        L += ["", "$$", ""]
        return "\n".join(L)

    # ------------------------------------------------------------ for the page and GR2Analyst
    def to_json(self) -> list:
        return [{k: (round(v / 1000.0, 2) if k in ("x", "y") else v) for k, v in r.items() if k != "text"}
                for r in self.items]

    def text_of(self, rid: int) -> str | None:
        r = next((r for r in self.items if r["id"] == rid), None)
        return r["text"] if r else None

    def placefile(self, icon_url: str, refresh: int = 15) -> str:
        L = ["Title: Atmos-WRF storm reports (LSR)", f"RefreshSeconds: {refresh}", "Threshold: 999",
             f'IconFile: 1, 24, 24, 12, 12, "{icon_url}"', ""]
        wt = self._wt
        for r in self.items:
            try:
                ev = wt._clock(r["t"], r["st"], r["lon"])
                when = f"{ev:%I%M} {'AM' if ev.hour < 12 else 'PM'} {ev.tzname()} {ev:%m/%d/%Y}"
            except Exception:
                when = self._utc(r["t"])
            mag = f" {r['magtxt']}" if r["magtxt"] else ""
            hover = (f"{r['event']}{mag}\\n{when}\\n{r['city']}, {r['county'].title()} Co. {r['st']}"
                     f"\\nSource: {r['source']}\\n" + "\\n".join(_wrap(r["remarks"], 48)))
            hover = hover.replace('"', "'")
            L.append(f'Icon: {r["lat"]:.4f},{r["lon"]:.4f},0,1,{icon_of(r)},"{hover}"')
        return "\n".join(L) + "\n"


# ---------------------------------------------------------------- the placefile's icons
_SHEET = None
SIZE = 24


def _shape(kind: str, ss: int = 4) -> np.ndarray:
    n = SIZE * ss
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / ss - SIZE / 2.0
    if kind == "circle":
        d = np.hypot(xx, yy) - 7.0
    elif kind == "square":
        d = np.maximum(np.abs(xx), np.abs(yy)) - 6.5
    elif kind == "diamond":
        d = (np.abs(xx) + np.abs(yy)) / 1.2 - 6.5
    else:                                              # triangle, point up
        d = np.maximum.reduce([yy - 5.5, -0.866 * xx - 0.5 * yy - 4.0, 0.866 * xx - 0.5 * yy - 4.0])
    return d


def _icon(kind: str, fill, edge=(0, 0, 0)) -> np.ndarray:
    ss = 4
    d = _shape(kind, ss)
    inner = (d <= -1.6).astype(float)
    whole = (d <= 0.0).astype(float)
    a = whole.reshape(SIZE, ss, SIZE, ss).mean(axis=(1, 3))
    fi = inner.reshape(SIZE, ss, SIZE, ss).mean(axis=(1, 3))
    img = np.zeros((SIZE, SIZE, 4), np.float64)
    for c in range(3):
        img[..., c] = np.where(a > 0, (fi * fill[c] + (a - fi) * edge[c]) / np.maximum(a, 1e-6), 0)
    img[..., 3] = a * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def icon_sheet() -> bytes:
    """The LSR placefile's icons (PNG, 24 px, one row): 1 tornado, 2 hail, 3 hail 2"+, 4 wind damage,
    5 measured gust, 6 wind 75 mph+, 7 flash flood, 8 heavy rain -- SPC's report colours."""
    global _SHEET
    if _SHEET is None:
        icons = [_icon("circle", (255, 0, 0)), _icon("circle", (0, 200, 0)), _icon("triangle", (0, 0, 0), (0, 230, 0)),
                 _icon("circle", (30, 100, 255)), _icon("square", (30, 100, 255)), _icon("square", (0, 0, 0), (60, 140, 255)),
                 _icon("diamond", (0, 150, 120)), _icon("diamond", (120, 230, 120))]
        sheet = np.concatenate(icons, axis=1)
        h, w = sheet.shape[:2]
        raw = np.zeros((h, 1 + 4 * w), np.uint8)
        raw[:, 1:] = sheet.reshape(h, 4 * w)

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        _SHEET = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                  + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))
    return _SHEET


def empty_placefile(icon_url: str) -> str:
    return (f"Title: Atmos-WRF storm reports (LSR)\nRefreshSeconds: 15\nThreshold: 999\n"
            f'IconFile: 1, 24, 24, 12, 12, "{icon_url}"\n')
