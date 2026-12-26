"""Phase 4: tuned LUT-free/MLP baselines against the phase 3 models (same pools, shots, tests), and the independent tube sources."""
import glob, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import DF
warnings.filterwarnings("ignore"); pd.set_option("display.width", 200); y, xin = DF.CHF.values, DF.x_in.values
M = pd.concat([pd.read_parquet(f, columns=["source", "draw", "k", "model", "idx", "pred"]) for f in glob.glob("results/phase3_validate/main_d*.parquet")])
T = M[(M.model == "LUT") & (M.k == 0)][["draw", "idx"]]; i0 = (M.k == 0) & M.model.str.startswith("TabICL")
M = pd.concat([M[~i0], M[i0].drop(columns="draw").merge(T, on="idx")]); V = pd.concat(map(pd.read_parquet, glob.glob("results/phase4_val/*.parquet") + glob.glob("results/phase4_val2/*.parquet")))
a, b = (set(map(tuple, q[["draw", "idx"]].drop_duplicates().values)) for q in (V, T)); assert a == b, "test rows differ"
M = pd.concat([M, V]); M["e"] = (M.pred / y[M.idx] - 1) * 100; M["pos"] = xin[M.idx] > 0; rm = lambda e: np.sqrt((e ** 2).mean())
pool = lambda m: m.groupby(["model", "k", "draw"]).e.apply(rm).groupby(["model", "k"]).mean().unstack("k").round(2)
print("rRMSE all\n", pool(M)); print("\nrRMSE x_in>0 (rows per draw", M[M.pos & (M.model == "LUT") & (M.k == 0)].groupby("draw").size().tolist(), ")\n", pool(M[M.pos]))
s = M.groupby(["source", "model", "k", "draw"]).e.apply(rm).groupby(["source", "model", "k"]).mean()
print("\nmedian over sources\n", s.groupby(["model", "k"]).median().unstack("k").round(2)); Q = []
for x, z in [("TabICL", "xgb_nolut"), ("TabICL", "xgb_nolut2"), ("TabICL+LUT", "xgb_nolut2"), ("xgb_nolut2", "LUT"), ("TabICL", "mlp_nolut"), ("TabICL+LUT", "mlp_lut"), ("TabICL+LUT", "XGB+prior"), ("mlp_lut", "LUT"), ("xgb_nolut", "LUT"), ("mlp_nolut", "LUT")]:
    for k in (0, 5, 20, 50):
        p = pd.concat([s.xs((x, k), level=("model", "k")), s.xs((z, k), level=("model", "k"))], axis=1).dropna(); d = np.log(p.iloc[:, 0] / p.iloc[:, 1]).values
        bt = np.exp(np.quantile(d[np.random.default_rng(0).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975])); Q.append((x, z, k, len(d), np.exp(d.mean()), *bt, (d < 0).sum(), wilcoxon(d).pvalue))
print("\npaired ratio of per-source rRMSE (<1: a better)\n", pd.DataFrame(Q, columns="a b k n ratio lo hi wins p".split()).round(4).to_string(index=False))
t = pd.read_parquet("results/phase4_aug/ext_rows.parquet"); R = pd.read_parquet("results/phase4_aug/ext_pred.parquet"); assert (t.row_id.values == R.row_id.values).all()
c = [q for q in R if q != "row_id"]; E = 100 * (R[c].div(t.CHF.values, axis=0) - 1); m = ~(t.zero_inlet | t.dup_nrc | t.dup_self).values
O = {f"{g} n={i.sum()}": E[i].pow(2).mean().pow(.5) for g, i in [("all", m)] + [(q, m & (t.set == q).values) for q in t.set.unique()]}; O["all MAPE"] = E[m].abs().mean(); O["all median"] = E[m].abs().median()
print("\nindependent tube rows (no NRC near-duplicate)\n", pd.DataFrame(O).round(2).to_string()); r = np.random.default_rng(0); I = r.integers(0, m.sum(), (3000, m.sum())); e2 = (E[m] ** 2)
for x, z in [("TabICL LUT", "LUT"), ("TabICL LUT", "xgb_lut h0"), ("TabICL LUT", "xgb_lut h1"), ("TabICL LUT", "mlp_lut h1"), ("TabICL none", "xgb_nolut h1"), ("TabICL none", "mlp_nolut h1")]:
    q = np.sqrt(e2[x].values[I].mean(1) / e2[z].values[I].mean(1)); print(f"{x} / {z}: {np.sqrt(e2[x].mean()/e2[z].mean()):.3f} [{np.quantile(q,.025):.3f}, {np.quantile(q,.975):.3f}]")
