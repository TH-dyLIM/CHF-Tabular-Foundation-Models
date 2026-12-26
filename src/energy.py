"""Adapter for the released CHF-PT database/code (Zhou et al., Energy 370 (2027) 143542). Shared by all phase-4 scripts."""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; REL = R / "external" / "CHF-PT"
sys.path.append(str(REL / "train"))
import train_chfpt as T
import chf_lib as C

def load():
    fn = R / "data" / "chfpt_masked.pkl"
    if not fn.exists():
        T.load_dataset(verbose=True).to_pickle(fn)      # their default policy: CHF-derived surrogate cells masked
    d = pd.read_pickle(fn); d["y"] = np.log(d.CHF_kW_m2); d["dom"] = d.fluid + "|" + d.geometry_type
    fn = R / "data" / "chfpt_lut.npy"                   # 2006 LUT (inlet form) where it is defined: water, round smooth tube, known L
    if not fn.exists():
        m = ((d.geometry_type == "tube") & d.heated_length_m.notna() & (d.G_kg_m2s > 0)).values; q = np.full(len(d), np.nan); t = d[m]
        q[m] = np.log(np.maximum(C.lut_hbm(t.tube_Di_mm / 1e3, t.heated_length_m, t.P_kPa, t.G_kg_m2s, -t.DH_norm), 1e-3)); np.save(fn, q)
    d["lut"] = np.load(fn); return d

FAM = {"pin_fin": ["pin_fin_surface"], "spray": ["spray_flat_surface"], "rect": ["rectangular_channel"], "helical": ["helical_coil", "helical_minichannel"],
       "annulus": ["annulus"], "plate": ["plate"], "rod": ["rod_bundle"]}
ANC = T.ANCHOR_FILE_COLS

def X(d, anchors=True, lut=False, drop=()):
    """numeric columns with the paper's own log transforms (NaN = absent), categoricals as strings"""
    o = {}
    for c in T.NUM_COLS + (ANC if anchors else []):
        if c not in drop: o[c] = T._apply_transform(d[c].to_numpy(float), "log" if c in T.LOG_COLS else "log1p" if c in T.LOG1P_COLS else "id")
    if lut: o["lut"] = d.lut.values
    o = pd.DataFrame(o).astype(np.float32)
    for c in T.CAT_COLS:
        if c not in drop: o[c] = d[c].astype(object).where(d[c].notna(), "absent").astype(str).values
    return o

def icl(Xc, yc, Xt, seed=0, q=(.05, .5, .95), **kw):
    from tabicl import TabICLRegressor
    keep = [c for c in Xc if Xc[c].nunique() > 1]
    r = TabICLRegressor(random_state=seed, device="cuda", **kw).fit(Xc[keep], np.asarray(yc, np.float32)).predict(Xt[keep], output_type=["mean", "quantiles"], alphas=list(q))
    return r["mean"], r["quantiles"]

def xgb(Xc, yc, Xt, seed=0, w=None, **p):
    import xgboost as xg
    a = pd.concat([Xc, Xt]);
    for c in a.columns[[not pd.api.types.is_numeric_dtype(t) for t in a.dtypes]]: a[c] = a[c].astype("category")
    n = len(Xc); p = {**dict(max_depth=4, learning_rate=.05, n_estimators=1000, subsample=1., colsample_bytree=.85), **p}   # paper's selected XGBoost setting
    return xg.XGBRegressor(**p, device="cuda", enable_categorical=True, random_state=seed).fit(a[:n], yc, sample_weight=w).predict(a[n:])

def ape(d, p): return 100 * np.abs(p / d.CHF_kW_m2.values - 1)
def macro(d, p): return pd.Series(ape(d, p)).groupby(d.dom.values).mean()
