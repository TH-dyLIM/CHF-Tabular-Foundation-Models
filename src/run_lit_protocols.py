"""TabICL re-run under the data filters, inputs and split ratios of published CHF studies (random splits, ten seeds each).
The published test indices are not available, so seeds give the split-to-split spread.  Variant chosen on the validation part; test part used once."""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split, GroupKFold
import chf_lib as C, physics as F, run_phase1 as P
from common import DF
warnings.filterwarnings("ignore"); torch.cuda.set_per_process_memory_fraction(.42); out = Path("results/lit"); out.mkdir(parents=True, exist_ok=True)
L = lambda v: np.log(np.maximum(v, 1e-3)).astype(np.float32)
DF["bow"] = L(F.bowring(DF.D, DF.L, DF.P, DF.G, DF.DHin)); DF["lh"] = L(C.lut_hbm(DF.D, DF.L, DF.P, DF.G, DF.x_in)); DF["ld"] = L(C.lut_dsm(DF.D, DF.P, DF.G, DF.X)); src = DF.source
A = np.ones(len(DF), bool); dry = (DF.X >= .2) & DF.D.between(.003, .0375) & DF.L.between(.2, 3.7) & DF.P.between(270, 14000) & DF.G.between(136, 6000)
PR = dict(  # mask, inputs, prior column, train/val/test, stratify by source
    full_inlet=(A, "inlet", "bow", (.8, .1, .1), 0), dryout_inlet=(dry, "inlet", "bow", (.8, .1, .1), 0), dryout_inlet9=(dry, "inlet", "bow", (.8, .1, .1), 0),
    full_xout=(A, "xL", "ld", (.8, .1, .1), 0), cea_xout=((DF.DHin > 0) & ~src.isin(["ref07", "ref53", "ref56"]), "xL", "ld", (.8, .1, .1), 1),
    sub_local=(DF.DHin >= 0, "x", "ld", (.9, .05, .05), 0), sub_semilocal=(DF.DHin >= 0, "xL", "ld", (.9, .05, .05), 0))
def X(d, form): l = [np.log(d.D), np.log(d.P), np.log(d.G)]; return np.column_stack(l + ([np.log(d.L), d.DHin] if form == "inlet" else [d.X] if form == "x" else [np.log(d.L), d.X])).astype(np.float32)
def variants(d, form, pr): x, b = X(d, form), d[pr].values; return dict(raw=(x, 0 * b), inp=(np.column_stack([x, b]), 0 * b), res=(np.column_stack([x, b]), b))
if __name__ == "__main__":
    for k, (m, *_r) in PR.items():
        d = DF[m]; e = lambda c: f"{c} MAPE {100*abs(np.exp(d[c])/d.CHF-1).mean():.2f} rRMSE {100*np.sqrt(((np.exp(d[c])/d.CHF-1)**2).mean()):.2f} | "; print(k, len(d), e("bow"), e("lh"), e("ld"), flush=True)
    if len(sys.argv) < 2: sys.exit()
    for s in range(int(sys.argv[1])):
        for k, (m, form, pr, fr, strat) in PR.items():
            fn = out / f"{k}_s{s}.parquet"
            if fn.exists(): continue
            t = time.time(); d = DF[m].reset_index(); g = d.source.where(d.source.map(d.source.value_counts()) >= 20, "small") if strat else None; I = np.arange(len(d))
            tr, r = train_test_split(I, train_size=fr[0], random_state=s, stratify=g); va, te = train_test_split(r, test_size=.5, random_state=s, stratify=g.iloc[r] if strat else None)
            if k.endswith("9"): tr = np.random.default_rng(s).choice(tr, 9, replace=False)
            y = np.log(d.CHF.values).astype(np.float32); q = np.r_[va, te]; R = pd.DataFrame(dict(idx=d["index"].values[q], part=["val"] * len(va) + ["test"] * len(te), seed=s))
            for v, (x, o) in variants(d, form, pr).items():
                R["TabICL|" + v] = np.exp(P.m_tabicl(x[tr], (y - o)[tr], x[q], s) + o[q])
                if len(tr) > 9: R["XGB|" + v] = np.exp(P.m_xgb(x[tr], (y - o)[tr], x[q], s) + o[q])
            R.to_parquet(fn); z = R[R.part == "test"]; yy = DF.CHF.values[z.idx]; print(k, s, {c: round(100 * abs(z[c] / yy - 1).mean(), 2) for c in R.columns[3:]}, f"{time.time()-t:.0f}s", flush=True)
    for s in range(5):   # source-out with the Bowring correlation in place of the LUT (independent of the tested data)
        fn = out / f"sourceout_bow_s{s}.parquet"
        if fn.exists(): continue
        t = time.time(); y = np.log(DF.CHF.values).astype(np.float32); V = variants(DF, "inlet", "bow"); R = {}; g = DF.source.astype("category").cat.codes.values
        for v in ("inp", "res"):
            x, o = V[v]; R[v] = np.full(len(y), np.nan)
            for j, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=s).split(x, groups=g)): R[v][te] = np.exp(P.m_tabicl(x[tr], (y - o)[tr], x[te], 10 * s + j) + o[te])
        pd.DataFrame(R).to_parquet(fn); print("sourceout_bow", s, {v: round(100 * abs(p / DF.CHF.values - 1).mean(), 2) for v, p in R.items()}, f"{time.time()-t:.0f}s", flush=True)
