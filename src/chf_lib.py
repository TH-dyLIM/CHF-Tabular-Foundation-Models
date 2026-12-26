"""CHF phase-1 library: water properties, 2006 LUT (DSM/HBM), data loading, metrics, splits."""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
LUT_TXT = ROOT / "data" / "raw_lut" / "2006LUTdata.txt"

# ---------------------------------------------------------------- properties
@lru_cache(maxsize=None)
def _sat(p_kpa_rounded: float):
    from iapws import IAPWS97
    p = min(max(p_kpa_rounded / 1000.0, 0.001), 22.0)  # MPa, below critical
    f, g = IAPWS97(P=p, x=0), IAPWS97(P=p, x=1)
    return f.h, g.h - f.h  # kJ/kg


def hfg(p_kpa):
    return np.array([_sat(round(float(p), 1))[1] for p in np.atleast_1d(p_kpa)])


# ---------------------------------------------------------------- 2006 LUT
P_GRID = np.array([100, 300, 500] + [1000 * i for i in range(1, 22)], float)  # kPa
G_GRID = np.array([0, 50, 100, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000,
                   4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000], float)
X_GRID = np.array([-0.5, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25,
                   0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


@lru_cache(maxsize=1)
def _lut():
    raw = np.loadtxt(LUT_TXT)  # rows: pressure-major, mass-flux-minor; cols: quality; kW/m2
    assert raw.shape == (len(P_GRID) * len(G_GRID), len(X_GRID)), raw.shape
    q = raw.reshape(len(P_GRID), len(G_GRID), len(X_GRID))
    return RegularGridInterpolator((P_GRID, G_GRID, X_GRID), q, bounds_error=False, fill_value=None)


def lut_dsm(D, P, G, X):
    """Local-condition LUT prediction [kW/m2]; inputs clipped to the table range."""
    D, P, G, X = (np.asarray(a, float) for a in (D, P, G, X))
    pts = np.stack([np.clip(P, P_GRID[0], P_GRID[-1]), np.clip(G, G_GRID[0], G_GRID[-1]),
                    np.clip(X, X_GRID[0], X_GRID[-1])], -1)
    k = np.sqrt(0.008 / np.clip(D, 0.003, 0.025))  # diameter correction, frozen beyond 3-25 mm
    return _lut()(pts) * k


def lut_hbm(D, L, P, G, x_in, n_iter=60):
    """Inlet-condition LUT prediction: solve q = LUT(x_in + 4 q L / (G D hfg)) by bisection."""
    D, L, P, G, x_in = (np.asarray(a, float) for a in (D, L, P, G, x_in))
    c = 4.0 * L / (np.maximum(G, 1e-6) * D * hfg(P))  # dx per kW/m2
    lo = np.zeros_like(D)
    hi = np.maximum(lut_dsm(D, P, G, x_in), 1.0) * 1.0  # f(q)=LUT(x(q))-q is decreasing in q
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f = lut_dsm(D, P, G, x_in + c * mid) - mid
        lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- data
COLS = ["D", "L", "P", "G", "X", "DHin", "CHF", "Tin", "source"]


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", "").str.replace("−", "-"), errors="coerce")


def load_nrc(path: Path) -> pd.DataFrame:
    """Load the NRC 'CHF Data for 2006 LUT' table from xls/xlsx/csv or the PDF attachment.
    Columns: No, D[m], L[m], P[kPa], G[kg/m2s], Xchf, DHin[kJ/kg], CHF[kW/m2], Tin[C], Reference."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pdfplumber
        pat = re.compile(r"^\s*(\d[\d,]*)\s+" + r"(-?[\d,]*\.?\d+)\s+" * 8 + r"(.+?)\s*$")
        rows = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                for line in (page.extract_text() or "").splitlines():
                    m = pat.match(line)
                    if m:
                        rows.append(m.groups()[1:])
        df = pd.DataFrame(rows, columns=COLS)
    else:
        raw = pd.read_csv(path, header=None) if path.suffix.lower() == ".csv" else pd.read_excel(path, header=None)
        # keep rows whose first 9 cells are numeric
        num = raw.iloc[:, :9].apply(_num)
        keep = num.notna().all(axis=1)
        df = pd.concat([num[keep].iloc[:, 1:], raw.loc[keep, 9].astype(str)], axis=1)
        df.columns = COLS
    for c in COLS[:-1]:
        df[c] = _num(df[c]).values
    df["source"] = df["source"].astype(str).str.strip()
    return add_derived(df.dropna().reset_index(drop=True))


def add_derived(df):
    df = df.copy()
    df["x_in"] = -df["DHin"] / hfg(df["P"])  # inlet equilibrium quality (>0: two-phase inlet)
    df["LD"] = df["L"] / df["D"]
    # heat-balance outlet quality, to audit the tabulated X
    df["x_hb"] = df["x_in"] + 4 * df["CHF"] * df["L"] / (df["G"] * df["D"] * hfg(df["P"]))
    return df


def make_synthetic(n=6000, n_src=30, seed=0) -> pd.DataFrame:
    """SMOKE-TEST DATA ONLY: LUT surface + per-source bias + noise. Not experimental data."""
    r = np.random.default_rng(seed)
    src = r.integers(0, n_src, n)
    bias = r.normal(0, 0.06, n_src)[src]
    D = np.exp(r.normal(np.log(0.008), 0.35, n_src))[src]
    L = D * np.exp(r.uniform(np.log(30), np.log(400), n))
    P = np.exp(r.normal(np.log(7000), 0.8, n_src))[src].clip(150, 20000) * r.uniform(0.9, 1.1, n)
    G = np.exp(r.uniform(np.log(300), np.log(6000), n))
    x_in = r.uniform(-0.6, 0.02, n)
    x_in[r.random(n) < 0.02] = r.uniform(0.0, 0.3, (r.random(n) < 0.02).sum() or 1)[0]
    q = lut_hbm(D, L, P, G, x_in) * np.exp(bias + r.normal(0, 0.04, n))
    q = np.where(x_in > 0, q * np.exp(r.normal(0, 0.25, n)), q)  # extra scatter for two-phase inlet
    df = pd.DataFrame(dict(D=D, L=L, P=P, G=G, DHin=-x_in * hfg(P), CHF=q, Tin=np.nan,
                           source=[f"S{i:02d}" for i in src]))
    df["X"] = x_in + 4 * q * L / (G * D * hfg(P))
    return add_derived(df[df["X"] < 0.98].reset_index(drop=True))


# ---------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = (p - y) / y
    a = np.abs(e)
    if len(y) == 0:
        return dict(n=0)
    return dict(n=len(y), rRMSE=100 * np.sqrt(np.mean(e ** 2)), MAPE=100 * a.mean(),
                median=100 * np.median(a), bias=100 * e.mean(), F10=100 * (a > 0.10).mean(),
                F25=100 * (a > 0.25).mean(), max=100 * a.max())


STRATA = {
    "all": lambda d: np.ones(len(d), bool),
    "x_in<=0": lambda d: (d.x_in <= 0).values,
    "x_in>0": lambda d: (d.x_in > 0).values,
    "x_in<=0 & L/D<50": lambda d: ((d.x_in <= 0) & (d.LD < 50)).values,
    "X<0 (subcooled CHF)": lambda d: (d.X < 0).values,
    "X>=0.5": lambda d: (d.X >= 0.5).values,
}
