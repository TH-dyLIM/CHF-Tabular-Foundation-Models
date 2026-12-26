"""Physics helpers for phase 3: Bowring prior, HBM error-amplification factor, tube-truncation augmentation."""
from __future__ import annotations
import numpy as np, pandas as pd
import chf_lib as C


def bowring(D, L, P, G, DHin):
    """Bowring (1972) round-tube CHF [kW/m2]. D,L [m], P [kPa], G [kg/m2s], DHin [kJ/kg] (<0: two-phase inlet)."""
    D, L, P, G, DHin = (np.asarray(a, float) for a in (D, L, P, G, DHin))
    pr = 0.145 * P / 1000.0
    lo = pr <= 1
    e = lambda a, b: pr ** a * np.exp(b * (1 - pr))
    F1 = np.where(lo, (e(18.942, 20.89) + 0.917) / 1.917, e(-0.368, 0.648))
    F2 = np.where(lo, 1.309 * F1 / (e(1.316, 2.444) + 0.309), F1 / e(-0.448, 0.245))
    F3 = np.where(lo, (e(17.023, 16.658) + 0.667) / 1.667, pr ** 0.219)
    F4 = F3 * pr ** 1.649
    n = 2 - 0.5 * pr
    A = 2.317 * (C.hfg(P) * D * G / 4) * F1 / (1 + 0.0143 * F2 * np.sqrt(D) * G)
    B = D * G / 4
    Cc = 0.077 * F3 * D * G / (1 + 0.347 * F4 * (G / 1356.0) ** n)
    return np.maximum((A + B * DHin) / (Cc + L), 1.0)


def hbm_amplification(D, L, P, G, x_in, dx=0.01):
    """d ln q_HBM / d ln q_LUT at the HBM solution: 1 / (1 - c dLUT/dx).  ~1: a table error passes straight
    through (as in DSM); <<1: the heat balance damps it."""
    D, L, P, G, x_in = (np.asarray(a, float) for a in (D, L, P, G, x_in))
    q = C.lut_hbm(D, L, P, G, x_in); c = 4 * L / (G * D * C.hfg(P)); x = x_in + c * q
    slope = (C.lut_dsm(D, P, G, x + dx) - C.lut_dsm(D, P, G, x - dx)) / (2 * dx)
    return 1 / (1 - c * np.minimum(slope, 0))


def truncate(df, rng, frac, saturated_only=True, min_LD=20.0):
    """Tube-truncation augmentation.  A uniformly heated tube that reaches CHF at its exit is cut at z>0 and the
    downstream part is a valid experiment with a shorter length, a hotter inlet and the SAME CHF and exit quality,
    provided upstream history is negligible.  saturated_only: cut past the bulk-saturation point (x_in' > 0)."""
    n = int(frac * len(df)); h = C.hfg(df.P)
    c = 4 * df.CHF.values / (df.G.values * df.D.values * h)          # dx/dz
    z0 = np.maximum(-df.x_in.values / c, 0) if saturated_only else np.zeros(len(df))
    z1 = df.L.values - min_LD * df.D.values
    ok = np.flatnonzero(z1 > z0)
    pick = rng.choice(ok, size=min(n, len(ok)), replace=False)
    z = z0[pick] + rng.random(len(pick)) * (z1 - z0)[pick]
    a = df.iloc[pick].copy()
    a["L"] = a.L.values - z; a["x_in"] = a.x_in.values + c[pick] * z
    a["DHin"] = -a.x_in.values * h[pick]
    return a
