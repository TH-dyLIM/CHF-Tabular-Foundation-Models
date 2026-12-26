"""Random against source-held-out splits for tube CHF.
  main SEEDS : random vs source-held-out 5-fold, inlet and local inputs, XGBoost / MLP / TabICL, plain and LUT-residual
  hpo  SEEDS : XGBoost settings chosen by a random inner split or a source-held-out inner split, tested on held-out sources
Every file is one seed (resumable)."""
import sys, time, warnings, itertools
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xg
from sklearn.model_selection import GroupKFold, KFold
import run_phase1 as P
from common import DF
warnings.filterwarnings("ignore"); out = Path("results/splits"); out.mkdir(parents=True, exist_ok=True)
mode, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]; y = np.log(DF.CHF.values).astype(np.float32); g = DF.source.astype("category").cat.codes.values
rr = lambda p, i: 100 * np.sqrt(np.mean((np.exp(p - y[i]) - 1) ** 2))
split = lambda kind, n, s, i: list((KFold(n, shuffle=True, random_state=s).split(i) if kind == "random" else GroupKFold(n, shuffle=True, random_state=s).split(i, groups=g[i])))
IN = {f: (P.feats(DF, f), np.log(np.maximum(P.lut_pred(DF, f), 1e-3)).astype(np.float32)) for f in ("inlet", "local")}; ALL = np.arange(len(DF))
if mode == "main":
    for s, kind, form, name, hyb in itertools.product(seeds, ("random", "source"), ("inlet", "local"), ("TabICLv2", "XGBoost", "MLP"), (0, 1)):
        fn = out / f"main_{kind}_{form}_{name}_{hyb}_s{s}.parquet"
        if fn.exists(): continue
        t = time.time(); X, b = IN[form]; o = b if hyb else 0 * b; X = np.column_stack([X, b]) if hyb else X; p = np.full(len(y), np.nan); f_ = np.zeros(len(y), int)
        for k, (tr, te) in enumerate(split(kind, 5, s, ALL)): p[te] = P.MODELS[name](X[tr], (y - o)[tr], X[te], seed=10 * s + k) + o[te]; f_[te] = k
        pd.DataFrame(dict(pred=np.exp(p), fold=f_)).to_parquet(fn); print(kind, form, name, hyb, s, f"{rr(p, ALL):.2f}% {time.time()-t:.0f}s", flush=True)
else:
    GRID = [dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=m, subsample=.8, colsample_bytree=.8) for d in (3, 5, 8) for n, lr in ((500, .05), (2000, .05)) for m in (2, 20)]
    fit = lambda c, X, t, a, b, s: xg.XGBRegressor(**c, device="cuda", random_state=s).fit(X[a], t[a]).predict(X[b])
    for s, form in itertools.product(seeds, ("inlet", "local")):
        fn = out / f"hpo_{form}_s{s}.parquet"
        if fn.exists(): continue
        t = time.time(); X = IN[form][0]; R = []
        for k, (tr, te) in enumerate(split("source", 5, s, ALL)):
            test = [fit(c, X, y, tr, te, s) for c in GRID]
            for inner in ("random", "source"):
                E = np.zeros(len(GRID)); S = split(inner, 3, s, tr)
                for j, c in enumerate(GRID): q = np.full(len(tr), np.nan); [q.__setitem__(v, fit(c, X, y, tr[u], tr[v], s)) for u, v in S]; E[j] = rr(q, tr)
                j = int(E.argmin()); R.append(pd.DataFrame(dict(inner=inner, fold=k, idx=te, pred=np.exp(test[j]), cfg=j, inner_err=E[j]))); print(form, s, k, inner, GRID[j], f"inner {E[j]:.2f} outer {rr(test[j], te):.2f} best possible {min(rr(q, te) for q in test):.2f} {time.time()-t:.0f}s", flush=True)
        pd.concat(R).to_parquet(fn)
