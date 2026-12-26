"""Phase 3e: predict two-phase-inlet CHF without ever having seen a two-phase inlet.
Train: x_in<=0 rows only.  'strict' additionally removes every row of the three CISE sources that hold most x_in>0 data.
Augmentations: none | sat (cut past saturation, x_in'>0) | sub (control: cut before saturation, x_in'<=0, same number of rows)."""
import warnings, sys
from pathlib import Path
import numpy as np, pandas as pd
import chf_lib as C, physics as F
from common import DF, features
from run_validate import icl
import xgboost as xg
warnings.filterwarnings("ignore")
out = Path("results/phase3_unseen"); out.mkdir(parents=True, exist_ok=True)
te = DF[DF.x_in > 0]; CISE = ["ref07", "ref14", "ref26"]; rows = []


def cut(d, seed, frac, kind, min_LD=20.):
    r = np.random.default_rng(seed)
    if kind == "sat":
        return F.truncate(d, r, frac, True, min_LD)
    h = C.hfg(d.P); c = 4 * d.CHF.values / (d.G.values * d.D.values * h); z1 = np.minimum(d.L.values - min_LD * d.D.values, -d.x_in.values / c)
    ok = np.flatnonzero(z1 > 0); p = r.choice(ok, min(int(frac * len(d)), len(ok)), replace=False); z = r.random(len(p)) * z1[p]
    a = d.iloc[p].copy(); a["L"] -= z; a["x_in"] += c[p] * z; a["DHin"] = -a.x_in.values * h[p]
    return a


def rec(split, model, prior, aug, seed, p):
    for g, m in [("all", np.ones(len(te), bool))] + [(s, (te.source == s).values) for s in CISE]:
        rows.append(dict(split=split, model=model, prior=prior, aug=aug, seed=seed, group=g, **C.metrics(te.CHF[m], p[m])))
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


rec("-", "LUT", "-", "-", 0, C.lut_hbm(te.D, te.L, te.P, te.G, te.x_in)); rec("-", "Bowring", "-", "-", 0, F.bowring(te.D, te.L, te.P, te.G, te.DHin))
SET = [("none", 0, 20)] + [("sat", f, 20) for f in (.05, .2, .5)] + [("sat", .2, 100), ("sub", .2, 20)]
for split in ("unseen", "strict"):
    d0 = DF[(DF.x_in <= 0) & (~DF.source.isin(CISE) if split == "strict" else True)]
    for kind, fr, ld in SET:
        for seed in range(1 if kind == "none" else 3):
            d = d0 if kind == "none" else pd.concat([d0, cut(d0, seed, fr, kind, ld)])
            for prior in ("none", "Bow", "LUT"):
                X, o = features(d, prior); Xt, ot = features(te, prior); y = (np.log(d.CHF.values) - o).astype(np.float32); nm = f"{kind}-{fr}-LD{ld}"
                rec(split, "XGB", prior, nm, seed, np.exp(xg.XGBRegressor(n_estimators=1500, learning_rate=.03, max_depth=8, subsample=.8, colsample_bytree=.8, min_child_weight=2, device="cuda", random_state=seed).fit(X, y).predict(Xt) + ot))
                rec(split, "TabICL", prior, nm, seed, np.exp(icl(X, y, Xt)[0] + ot))
            print(split, kind, fr, ld, seed, flush=True)
R = pd.DataFrame(rows); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
T = R[R.group == "all"].groupby(["split", "model", "prior", "aug"]).rRMSE.agg(["mean", "std"]).round(2)
print(T["mean"].unstack("aug").to_string()); print(T["std"].unstack("aug").to_string())
