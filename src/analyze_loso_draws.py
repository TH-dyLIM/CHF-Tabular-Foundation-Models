"""All source-out truncation draws (k=0): every source with draws 1-4, and overall error with and without truncation."""
import glob, numpy as np, pandas as pd
from common import DF
y, x = DF.CHF.values, DF.x_in.values; rm = lambda e: 100 * np.sqrt((e ** 2).mean())
A = pd.concat([pd.read_parquet(p).assign(d=int(p[:-8].split("_")[-1])) for p in glob.glob("results/phase4_aug/loso_*.parquet")]); print(A.columns.tolist(), DF.source.iloc[A.idx.unique()].nunique(), "sources")
M = pd.concat([pd.read_parquet(p, columns=["draw", "k", "model", "idx", "pred"]) for p in glob.glob("results/phase3_validate/main_d*.parquet")]); M = M[M.k == 0].drop_duplicates(["model", "idx"])
n = A[A.d.between(1, 4)].groupby("idx").d.nunique(); ok = set(n.index[n == 4]); print("points with draws 1-4:", len(ok), "x_in>0:", sum(x[i] > 0 for i in ok))
for nm, sel in (("all", lambda i: np.ones(len(i), bool)), ("x_in<=0", lambda i: x[i] <= 0), ("x_in>0", lambda i: x[i] > 0)):
    q = A[A.idx.isin(ok) & A.d.between(1, 4)]; q = q[sel(q.idx.values)]
    for c in ("none", "LUT"): v = [rm(g[c] / y[g.idx] - 1) for _, g in q.groupby("d")]; print(nm, c, "trunc draws 1-4 mean", round(np.mean(v), 2), "range", np.round([min(v), max(v)], 2))
    for m in ("LUT", "TabICL", "TabICL+LUT", "TabICL+trunc", "TabICL+LUT+trunc"): r = M[(M.model == m) & M.idx.isin(ok)]; r = r[sel(r.idx.values)]; print("   ", m, len(r), round(rm(r.pred / y[r.idx] - 1), 2))
