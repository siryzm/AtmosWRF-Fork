"""The NEXRAD Hail Detection Algorithm's three numbers, on the model's 3-D reflectivity (Witt et al. 1998;
Waldvogel et al. 1979 for POH).  Local addition, 2026-12-09.

* SHI  severe hail index (J m-1 s-1): reflectivity's hail kinetic energy flux above the freezing level, weighted
       up to the -20 C level
* MESH maximum estimated size of hail (in) = 2.54 SHI^0.5 mm
* POSH probability of severe (0.75"+) hail (%) = 29 ln(SHI / WT) + 50, WT = 57.5 H0 - 121 (H0: the freezing
       level in km above the ground), rounded to 10 %
* POH  probability of hail (%): from how far the 45 dBZ echo top reaches above the freezing level (the HDA's
       table, 1.625 km -> 0 %, 5.5 km -> 100 %)

The model's reflectivity is lowered by DBZ_BIAS first (Thompson's graupel reads hot aloft), so these agree with
the warnings (warnings_auto.py) and the MESH / POSH map products (products.py).  All work on any (nz, ...) block
of reflectivity with the matching heights; the GPU (cupy) or numpy, whichever the arrays are.
"""
from __future__ import annotations

import numpy as np

DBZ_BIAS = 8.0              # dB taken off the model's reflectivity (see warnings_auto.MESH_DBZ_BIAS)
# POH: (45 dBZ top minus freezing level, km) -> %
POH_TABLE = ((1.625, 0.0), (1.875, 10.0), (2.125, 20.0), (2.375, 30.0), (2.625, 40.0), (2.925, 50.0),
             (3.3, 60.0), (3.75, 70.0), (4.5, 80.0), (5.5, 90.0))


def _xp(a):
    try:
        import cupy as cp
        if isinstance(a, cp.ndarray):
            return cp
    except Exception:
        pass
    return np


def levels(T, z) -> tuple[float | None, float | None]:
    """(freezing level, -20 C level) in m on the heights z, from the mean temperature profile (K) of block T."""
    xp = _xp(T)
    tm = T.reshape(T.shape[0], -1).mean(axis=1)
    tm = (xp.asnumpy(tm) if xp is not np else tm).astype(float) - 273.15
    z = np.asarray(z, dtype=float)[: len(tm)]

    def height_of(tc):
        below = np.nonzero(tm <= tc)[0]
        if not len(below):
            return None
        k = int(below[0])
        return float(z[0]) if k == 0 else float(np.interp(tc, [tm[k], tm[k - 1]], [z[k], z[k - 1]]))
    return height_of(0.0), height_of(-20.0)


def _dh(z):
    z = np.asarray(z, dtype=float)
    zw = np.empty(len(z) + 1)
    zw[1:-1] = 0.5 * (z[1:] + z[:-1])
    zw[0] = z[0] - 0.5 * (z[1] - z[0])
    zw[-1] = z[-1] + 0.5 * (z[-1] - z[-2])
    return np.diff(zw)


def shi(dbz, z, h0: float, h20: float):
    """Severe hail index (J m-1 s-1) of each column of dbz (nz, ...)."""
    xp = _xp(dbz)
    z = np.asarray(z, dtype=float)[: dbz.shape[0]]
    if h0 is None or h20 is None or h20 <= h0:
        return xp.zeros(dbz.shape[1:], dtype=xp.float32)
    wt = np.clip((z - h0) / (h20 - h0), 0.0, 1.0)
    use = np.nonzero(wt > 0.0)[0]
    if not len(use):
        return xp.zeros(dbz.shape[1:], dtype=xp.float32)
    zz = dbz[use].astype(xp.float32) - xp.float32(DBZ_BIAS)
    e = 5.0e-6 * 10.0 ** (0.084 * zz) * xp.clip((zz - 40.0) / 10.0, 0.0, 1.0)
    w = xp.asarray((wt[use] * _dh(z)[use]).reshape((-1,) + (1,) * (dbz.ndim - 1)), dtype=xp.float32)
    return 0.1 * (e * w).sum(axis=0)


def mesh(shi_):
    """Maximum estimated size of hail (in)."""
    xp = _xp(shi_)
    return 2.54 * xp.sqrt(xp.maximum(shi_, 0.0)) / 25.4


def posh(shi_, h0: float):
    """Probability of severe hail (%, 0-100 in steps of 10)."""
    xp = _xp(shi_)
    if h0 is None:
        return xp.zeros_like(shi_)
    wt = max(57.5 * (h0 / 1000.0) - 121.0, 20.0)          # the warning threshold (J m-1 s-1), floored as the HDA does
    p = 29.0 * xp.log(xp.maximum(shi_, 1e-6) / wt) + 50.0
    return xp.clip(xp.rint(p / 10.0) * 10.0, 0.0, 100.0)


def poh(dbz, z, h0: float):
    """Probability of hail (%, 0-100 in steps of 10) of each column: its 45 dBZ top over the freezing level."""
    xp = _xp(dbz)
    if h0 is None:
        return xp.zeros(dbz.shape[1:], dtype=xp.float32)
    z = np.asarray(z, dtype=float)[: dbz.shape[0]]
    hit = (dbz - DBZ_BIAS) >= 45.0
    anyhit = hit.any(axis=0)
    ktop = (dbz.shape[0] - 1) - xp.argmax(hit[::-1], axis=0)
    top = xp.asarray(z, dtype=xp.float32)[ktop]
    dh = (top - h0) / 1000.0
    out = xp.zeros(dh.shape, dtype=xp.float32)
    for d, p in POH_TABLE:
        out = xp.where(dh >= d, xp.float32(p + 10.0), out)
    return xp.where(anyhit, xp.minimum(out, 100.0), 0.0)
