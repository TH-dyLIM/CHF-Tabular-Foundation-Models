"""Learning curves on the full inlet-condition set: fixed random test part (10 %), training subsets of n rows, five seeds."""
import warnings, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
import run_lit_protocols as R, run_phase1 as P, mlp
from common import DF
warnings.filterwarnings("ignore"); out = Path("results/lit"); y = np.log(DF.CHF.values).astype(np.float32); V = R.variants(DF, "inlet", "bow")
for s in range(5):
    tr, te = train_test_split(np.arange(len(DF)), test_size=.1, random_state=100 + s); tr = np.random.default_rng(s).permutation(tr)
    for n in (10, 30, 100, 300, 1000, 3000, 10000, len(tr)):
        fn = out / f"curve_n{n}_s{s}.parquet"
        if fn.exists(): continue
        t = time.time(); a = tr[:n]; Q = pd.DataFrame(dict(idx=te))
        for v in ("raw", "res"):
            x, o = V[v]; z = (y - o)
            Q["TabICL|" + v] = np.exp(P.m_tabicl(x[a], z[a], x[te], s) + o[te]); Q["XGB|" + v] = np.exp(P.m_xgb(x[a], z[a], x[te], s) + o[te])
            b = min(1024, max(8, n // 8)); Q["MLP|" + v] = np.exp(mlp.fit_predict(x[a], z[a], np.ones((3, n)), x[te], epochs=max(150, min(2000, 20000 * b // n)) if n < 3000 else 300, bs=b, seed=s).mean(0) + o[te])
        Q.to_parquet(fn); print(n, s, {c: round(100 * abs(Q[c] / DF.CHF.values[te] - 1).mean(), 2) for c in Q.columns[1:]}, f"{time.time()-t:.0f}s", flush=True)
