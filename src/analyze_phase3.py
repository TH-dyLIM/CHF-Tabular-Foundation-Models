"""Phase 3 analysis: source-level paired bootstrap, UQ, shot selection, fine-tuning.  Writes results/phase3_summary/."""
import glob, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from common import DF
warnings.filterwarnings("ignore"); pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
out = Path("results/phase3_summary"); out.mkdir(parents=True, exist_ok=True); D = "results/phase3_validate/"
y, xin = DF.CHF.values, DF.x_in.values
load = lambda m: pd.concat(map(pd.read_parquet, glob.glob(f"{D}{m}_d*.parquet")))
M = load("main"); draws = sorted(M.draw.unique()); full = M.groupby("draw").source.nunique()
draws = [d for d in draws if full[d] == full.max()]; M = M[M.draw.isin(draws)]; print("complete draws", draws, "sources", full.max())
# test rows per draw; reuse draw-0 ICL k=0 predictions for every draw
T = M[(M.model == "LUT") & (M.k == 0)][["draw", "idx"]]
z = M[(M.k == 0) & M.model.str.startswith("TabICL")].drop(columns="draw").merge(T, on="idx")
M = pd.concat([M[~((M.k == 0) & M.model.str.startswith("TabICL"))], z]); M["e"] = (M.pred / y[M.idx] - 1) * 100; M["pos"] = xin[M.idx] > 0
rm = lambda e: np.sqrt((e ** 2).mean())


def table(m, name):
    a = m.groupby(["model", "k", "draw"]).e.apply(rm).groupby(["model", "k"]).agg(["mean", "std"]).round(2)
    t = (a["mean"].map("{:.2f}".format) + "±" + a["std"].map("{:.2f}".format)).unstack("k"); t.to_csv(out / f"{name}.csv"); print(f"\n== {name} (rRMSE %, mean±sd over draws)\n{t}")


table(M, "pooled"); table(M[M.pos], "xin_pos"); table(M[~M.pos], "xin_neg")
S = M.groupby(["source", "model", "k", "draw"]).e.apply(rm).groupby(["source", "model", "k"]).mean().unstack(["model", "k"])
md = S.median().unstack("k").round(2); md.to_csv(out / "median_source.csv"); print("\n== median over sources\n", md)


def boot(a, b, m=M, n=5000):
    """paired bootstrap over sources of mean log ratio of per-source rRMSE (a/b)"""
    s = m.groupby(["source", "model", "k", "draw"]).e.apply(rm).groupby(["source", "model", "k"]).mean()
    p = pd.concat([s.xs(a, level=("model", "k")), s.xs(b, level=("model", "k"))], axis=1).dropna(); d = np.log(p.iloc[:, 0] / p.iloc[:, 1]).values
    r = np.random.default_rng(0); b_ = d[r.integers(0, len(d), (n, len(d)))].mean(1); lo, hi = np.exp(np.quantile(b_, [.025, .975]))
    from scipy.stats import wilcoxon
    return dict(a=f"{a[0]} k={a[1]}", b=f"{b[0]} k={b[1]}", n=len(d), ratio=np.exp(d.mean()).round(3), lo=lo.round(3), hi=hi.round(3), wins=f"{(d < 0).sum()}/{len(d)}", p=round(wilcoxon(d).pvalue, 4))


Q = []
for k in (0, 5, 20, 50):
    for a, b in [("TabICL+LUT", "LUT"), ("XGB+prior", "LUT"), ("TabICL+LUT", "XGB+prior"), ("TabICL+LUT", "TabICL"), ("TabICL+LUT+trunc", "TabICL+LUT"), ("XGB+prior+trunc", "XGB+prior"),
                 ("TabICL+trunc", "TabICL"), ("TabICL+LUT", "LUT+GP(shots)")] + ([("TabICL+LUT", "TabICL shots-only")] if k >= 20 else []):
        Q.append(boot((a, k), (b, k)))
B = pd.DataFrame(Q); B.to_csv(out / "paired_tests.csv", index=False); print("\n== paired tests (ratio<1: a better)\n", B.to_string())
Qx = pd.DataFrame([boot((a, k), (b, k), M[M.pos & M.source.isin(["ref07", "ref14", "ref26", "ref21"])]) for k in (0, 5, 20, 50) for a, b in [("TabICL+trunc", "TabICL"), ("TabICL+LUT+trunc", "TabICL+LUT"), ("TabICL+LUT+trunc", "LUT")]]); print("\n== x_in>0, 4 sources\n", Qx.to_string())
# --- UQ
U = M[M["q0.5"].notna()]; r = []
for (m, k), g in U.groupby(["model", "k"]):
    for nm, h in [("all", g), ("x_in>0", g[g.pos])]:
        t = y[h.idx]; r.append(dict(model=m, k=k, stratum=nm, cov90=100 * ((t >= h["q0.05"]) & (t <= h["q0.95"])).mean(), cov80=100 * ((t >= h["q0.1"]) & (t <= h["q0.9"])).mean(), width90=100 * ((h["q0.95"] - h["q0.05"]) / h["q0.5"]).median(), below5=100 * (t < h["q0.05"]).mean()))
U = pd.DataFrame(r).round(1); U.to_csv(out / "uq.csv", index=False); print("\n== UQ (nominal 90/80)\n", U[U.stratum == "all"].pivot(index="model", columns="k", values=["cov90", "width90"]), "\n", U[U.stratum == "x_in>0"].pivot(index="model", columns="k", values=["cov90", "width90"]))
# --- fine-tuning and selection
for mode, ref in (("ft", "TabICL+LUT"), ("select", "TabICL+LUT")):
    try: X = load(mode)
    except ValueError: continue
    X["e"] = (X.pred / y[X.idx] - 1) * 100; X["pos"] = xin[X.idx] > 0
    c = M[(M.model == ref) & M.k.isin(X.k.unique()) & M.draw.isin(X.draw.unique())]; J = pd.concat([X, c]); J = J.merge(X[["source", "draw"]].drop_duplicates(), on=["source", "draw"])
    print(f"\n== {mode}: sources {X.source.nunique()}"); table(J, mode); table(J[J.pos], mode + "_xin_pos")
    W = pd.DataFrame([boot((m, k), (ref, k), J) for m in X.model.unique() for k in sorted(X.k.unique())]); W.to_csv(out / f"{mode}_tests.csv", index=False); print(W.to_string())
