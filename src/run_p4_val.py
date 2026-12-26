"""Phase 4d: tuned extra baselines in the leave-one-source-out few-shot protocol (identical pools, shots, tests and augmentation draws as run_validate.py)."""
import json, time, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xg, physics as F
from common import DF, features
from mlp import fit_predict
warnings.filterwarnings("ignore"); KS = [0, 5, 20, 50]; out = Path("results/phase4_val"); out.mkdir(parents=True, exist_ok=True)
src = DF.source.values; ly = np.log(DF.CHF.values); T = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/phase3_tune/p4.json")); H = json.load(open("results/phase3_tune/xgb.json"))["half"]; C_ = {}
fe = lambda k: C_.setdefault(k, features(DF, k)); sz = pd.Series(src).value_counts(); S = [s for s in sz.index if sz[s] >= 100]
if len(sys.argv) > 2: S = S[-int(sys.argv[2]):]
for s in S:
    fn = out / f"{s}.parquet"
    if fn.exists(): continue
    t0 = time.time(); R = []; h = str(H[s]); oth = src != s; D = []
    for d in range(5):
        i = np.random.default_rng([d, int(s[3:])]).permutation(np.flatnonzero(~oth)); n = len(i) // 2; D.append((i[:n], np.sort(i[n:]), F.truncate(DF.iloc[np.flatnonzero(oth)], np.random.default_rng(d), .2)))
    def add(m, d, k, te, p): R.append(pd.DataFrame(dict(source=s, draw=d, k=k, model=m, idx=te, pred=np.exp(p).astype(np.float32))))
    for name in ("xgb_nolut", "mlp_nolut", "mlp_lut"):
        bp = dict(T[name][h]["params"]); kind = bp.pop("kind"); sw = bp.pop("shot_w"); X, o = fe(kind); y = ly - o
        for aug in ((0, 1) if (DF.x_in.values[~oth] > 0).sum() >= 5 else (0,)):      # augmentation only where two-phase inlets are evaluated
            m = name + ("+trunc" if aug else ""); N = len(X); W = np.zeros((20, N), np.float32)
            for d, (pool, te, A) in enumerate(D):
                for j, k in enumerate(KS): W[4 * d + j, oth] = 1; W[4 * d + j, pool[:k]] = sw
            if name.startswith("xgb"):
                for d, (pool, te, A) in enumerate(D):
                    Xa, oa = features(A, kind); ya = np.log(A.CHF.values) - oa
                    for j, k in enumerate(KS):
                        w = W[4 * d + j]; i = w > 0; XX, yy, ww = (np.r_[X[i], Xa], np.r_[y[i], ya], np.r_[w[i], np.ones(len(A))]) if aug else (X[i], y[i], w[i])
                        add(m, d, k, te, xg.XGBRegressor(**bp, device="cuda", random_state=d).fit(XX, yy, sample_weight=ww).predict(X[te]) + o[te])
            else:
                XX, yy, WW = X, y, W
                if aug:
                    f = [features(A, kind) for _, _, A in D]; n = [len(A) for _, _, A in D]; WA = np.zeros((20, sum(n)), np.float32); c = np.r_[0, np.cumsum(n)]
                    for d in range(5): WA[4 * d:4 * d + 4, c[d]:c[d + 1]] = 1
                    XX = np.r_[X, np.concatenate([a for a, _ in f])]; yy = np.r_[y, np.concatenate([np.log(A.CHF.values) - oa for (_, _, A), (_, oa) in zip(D, f)])]; WW = np.c_[W, WA]
                P = fit_predict(XX, yy, WW, X, **bp)
                for d, (_, te, _) in enumerate(D):
                    for j, k in enumerate(KS): add(m, d, k, te, P[4 * d + j][te] + o[te])
    R = pd.concat(R); R.to_parquet(fn); R["e"] = (R.pred / DF.CHF.values[R.idx] - 1) ** 2; print(s, len(DF[~oth]), f"{time.time()-t0:.0f}s"); print((100 * np.sqrt(R.groupby(["model", "k"]).e.mean())).unstack().round(1).to_string(), flush=True)
