"""ate/tab_bench.tex, and the checks quoted with it: variant choice on validation, near-duplicates, two-phase inlet rows, source-out with Bowring."""
import glob, warnings, numpy as np, pandas as pd, make_ate_figs2 as M, run_lit_protocols as L
from sklearn.model_selection import train_test_split
from scipy.spatial import cKDTree
from common import DF
warnings.filterwarnings("ignore"); y = DF.CHF.values; mp = lambda p, i: 100 * abs(p / y[i] - 1).mean()
R = M.litnum()
Q = []                                                    # Nori 1.5 on the same splits (run_lit_fm.py)
for p in glob.glob("results/lit/fm_Nori_*_s*.parquet"):
    import re; k, s = re.match(r".*fm_Nori_(.+)_s(\d+)\.parquet", p).groups(); q = pd.read_parquet(p)
    for part in ("val", "test"): z = q[q.part == part]; e = abs(z.pred.values / y[z.idx] - 1); t = np.sort(e)[:-12]; Q.append((k, "Nori", part, int(s), 100 * e.mean(), M.rm(e), 100 * np.median(e), M.rm(t), 100 * t.mean(), len(z)))
R = pd.concat([R[~R.k.str.startswith("fm_")], pd.DataFrame(Q, columns="k model part s MAPE rRMSE med rRMSE_trim12 MAPE_trim12 n".split())]); print(R[R.part == "test"].groupby(["k", "model"]).MAPE.agg(["mean", "std", "count"]).round(2).unstack()["mean"].to_string())
S = R.groupby(["k", "part", "model"])[["MAPE", "rRMSE", "MAPE_trim12", "rRMSE_trim12"]].agg(["mean", "std"])
print("variant with lowest validation MAPE:", {k: S.loc[(k, "val")]["MAPE"]["mean"].filter(like="TabICL").idxmin() for k in L.PR})
ROW = [("dryout_inlet", "Dryout subset$^{a}$; inlet conditions", "\\cite{furlong25}", "DNN ensemble, Biasi residual", 1.846, 2.793), ("full_inlet", "Full set; inlet conditions", "\\cite{furlong26a}", "DNN, Bowring residual$^{b}$", 2.90, 4.28), ("cea_xout", "Three sources and $\\dhin\\le0$ removed; $L$, $\\xout$", "\\cite{cazzola}", "Residual network$^{c}$", 6.6, 10.1),
  ("full_xout", "Full set; $L$, $\\xout$", "\\cite{zhou24}", "Transformer$^{d}$", 7.22, 12.3), ("sub_semilocal", "$\\dhin<0$ removed$^{e}$; $L$, $\\xout$", "\\cite{furlong26c}", "DNN, LUT residual", 8.29, None), ("sub_local", "$\\dhin<0$ removed$^{e}$; $\\xout$ without $L$", "\\cite{furlong26c}", "DNN, LUT residual", 12.68, None)]
o = ["\\begin{tabularx}{\\textwidth}{@{}YrP{3.1cm}ccccc@{}}\\toprule", " & & \\multicolumn{3}{c}{Published} & \\multicolumn{2}{c}{Nori 1.5, own splits} & XGBoost \\\\ \\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-8}", "Data set; inputs besides $D$, $P$, $G$ & $N$ & Best model & MAPE & rRMSE & MAPE & rRMSE & MAPE \\\\ \\midrule"]
for k, d, c, m, a, b in ROW:
    t = S.loc[(k, "test", "Nori")]; x = S.loc[(k, "test", "XGB|raw")]; pm = lambda t, z, f: f"${t[z]['mean']:{f}}\\pm{t[z]['std']:{f}}$"
    print(k, "Nori MAPE relative to the published value %.0f%%" % (100 * (t["MAPE"]["mean"] / a - 1)))
    o.append(f"{d} & {L.PR[k][0].sum():,} & {m} {c} & {a:.2f} & {'--' if b is None else f'{b:.2f}'.rstrip('0') if b<10 else f'{b:.1f}'} & {pm(t,'MAPE','.2f')} & {pm(t,'rRMSE','.1f' if t['rRMSE']['mean']>5 else '.2f')} & {pm(x,'MAPE','.2f')} \\\\")
T12 = (S.loc[("full_inlet", "test", "Nori"), ("MAPE_trim12", "mean")], S.loc[("full_inlet", "test", "Nori"), ("rRMSE_trim12", "mean")])
o.append("\\bottomrule\\end{tabularx}\\\\[3pt]\\begin{minipage}{\\textwidth}\\footnotesize $N$: points in our reconstruction. Our splits: 80/10/10\\%% for the first four rows and 90/5/5\\%% for the last two. The exit quality is that of the database, which was obtained from the measured CHF, so the last four rows are not predictions from inlet conditions alone. $^{a}$\\,Criteria of Table 2 in Ref.~\\cite{furlong25}. That study used 7,350 training points (80\\%%), which corresponds to about 9,190 points in total. $^{b}$\\,The published errors were calculated for the cases that converged in the CTF code and exclude the 12 largest errors. With the latter exclusion only, Nori gave a MAPE of %.2f\\%% and an rRMSE of %.2f\\%%. $^{c}$\\,Stratified by source, as in our splits. $^{d}$\\,The published errors refer to all 24,579 points, including the 64\\%% used for training, whereas our values refer to the 10\\%% test parts. $^{e}$\\,The study reports 24,320 points.\\end{minipage}" % T12); open("ate/tab_bench.tex", "w").write("\n".join(o) + "\n"); print("\n".join(o))
Z = np.column_stack([np.log(DF[c]) for c in ("D", "L", "P", "G", "CHF")] + [DF.DHin / 500]); C = []
for p in glob.glob("results/lit/full_inlet_s*.parquet"):
    q = pd.read_parquet(p); s = q.seed[0]; I = np.arange(len(DF)); tr, _ = train_test_split(I, train_size=.8, random_state=s); assert not set(tr) & set(q.idx); z = q[q.part == "test"]; i = z.idx.values; dd = cKDTree(Z[tr]).query(Z[i], p=np.inf)[0]; h = DF.x_in.values[i] > 0
    for n, m in (("all", dd >= 0), ("no neighbour<0.01", dd > .01), ("no neighbour<0.03", dd > .03), ("no neighbour<0.1", dd > .1), ("x_in>0", h)): C.append((n, m.sum(), *[mp(z[c].values[m], i[m]) for c in ("TabICL|raw", "XGB|raw")]))
print(pd.DataFrame(C, columns=["test rows", "n", "TabICL", "XGB"]).groupby("test rows").mean().round(2))
B = [pd.read_parquet(p) for p in glob.glob("results/lit/sourceout_bow_s*.parquet")]; g = lambda e: (100 * abs(e).mean(), M.rm(e))
for v in ("inp", "res"): print("source-out 5-fold TabICL+Bowring", v, "MAPE, rRMSE", np.round([g(b[v].values / y - 1) for b in B], 2).tolist(), "mean", np.mean([g(b[v].values / y - 1) for b in B], 0).round(2))
for t in ("random", "source"):
    for h in (0, 1): e = [g(pd.read_parquet(p).pred.values / y - 1) for p in glob.glob(f"results/splits/main_{t}_inlet_TabICLv2_{h}_s*.parquet")]; print(t, "TabICL" + "+LUT" * h, np.mean(e, 0).round(2))
