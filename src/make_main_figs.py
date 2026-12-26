"""Main figures of the ATE manuscript: every model on the full multi-fluid benchmark (Zhou et al. 2027 partitions)."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import analyze_bench_all as A, energy as E
from make_ate_figs2 import save, B, O, GR, INK, Y, V
AQ = "#00b894"; h = A.h
NAME = {"TabICLv2": "TabICLv2", "TabPFN-3": "TabPFN-3", "TabPFN-v2": "TabPFN v2", "Kumo": "Kumo Tabular", "TabFM": "TabFM 1.1", "EXAONE": "EXAONE Tabular", "Nori": "Nori 1.5", "Mitra-2": "Mitra-2", "TabDPT": "TabDPT 1.3", "CHF-PT": "CHF-PT", "ExtraTrees": "Extra trees", "RandomForest": "Random forest", "kNN": "k-nearest neighbors", "SVR": "Support vector regression", "GP": "Gaussian process", "Ridge": "Ridge regression", "FTTransformer": "FT-Transformer", "MLP": "MLP", "ResNet": "ResNet"}
FMS = ["TabPFN-3", "TabICLv2", "Kumo", "TabFM", "EXAONE", "Nori", "Mitra-2", "TabPFN-v2", "TabDPT"]; NN = ["MLP", "ResNet", "FTTransformer", "TabM", "RealMLP"]
PUB = {"ANN": (11.1, 3.2, 25.9, 9.1), "Transformer": (14.3, 2.4, 28.6, 1.4), "XGBoost": (12.9, .4, 40.3, .6), "LightGBM": (11.8, .5, 40.4, 4.7), "XGBoost, Zuber residual": (10.7, .4, 29.3, 1.6)}   # Tables 7 and 11 of the Energy paper, test partition
kind = lambda n: "fm" if n in FMS else "pt" if n == "CHF-PT" else "nn" if n in NN else "ml"; COL = dict(fm=B, pt=O, nn=V, ml="#8d949c", pub="#c9ced4")
GEO = [("tube", "round tube", "#9db4cf"), ("rod_bundle", "rod bundle", "#ec4647"), ("annulus", "annulus", "#008a17"), ("helical", "helical coil", "#f2a600"), ("pin_fin", "pin fin", "#6a4ce2"), ("spray", "spray", "#ee7fac"), ("enh", "enhanced tube", "#191919"), ("other", "plate, rectangular", "#00b894")]
def gname(g): return "tube" if g == "tube" else "rod_bundle" if g == "rod_bundle" else "annulus" if g == "annulus" else "helical" if "helical" in g else "pin_fin" if "pin_fin" in g else "spray" if "spray" in g else "other" if g in ("plate", "rectangular_channel") else "enh"
gg = h.geometry_type.map(gname).values
def parity(names=None, fn="main_parity"):
    D = A.preds(); names = names or ["CHF-PT", "Nori", "Kumo", "EXAONE", "XGBoost", "ExtraTrees", "RealMLP", "GP"]; names = [n for n in names if n in D][:8]; l = np.array([8, 6e4]); y = A.y
    f, ax = plt.subplots(2, 4, figsize=(7.2, 4.35), sharex=True, sharey=True); ax = ax.ravel()
    for j, (a, n) in enumerate(zip(ax, names)):
        P = D[n]; p = P[int(np.argsort([A.met(q, A.te | ~A.te)["micro"] for q in P])[len(P) // 2])]; a.fill_between(l, l / 2, l * 1.5, color="#f1f3f5", lw=0); a.fill_between(l, l * .8, l * 1.2, color="#dde3e9", lw=0); a.plot(l, l, color=INK, lw=.7)
        for g, _, c in GEO: m = gg == g; a.scatter(y[m], p[m], s=2 if g == "tube" else 9, c=c, lw=0 if g == "tube" else .25, ec="w", alpha=.35 if g == "tube" else 1, rasterized=True, zorder=2 + (g != "tube"))
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*l); a.set_ylim(*l); a.set_xticks([10, 100, 1e3, 1e4], ["10", "100", "10$^3$", "10$^4$"]); a.set_yticks([10, 100, 1e3, 1e4], ["10", "100", "10$^3$", "10$^4$"]); a.minorticks_off(); a.set_aspect("equal"); k = kind(n); a.set_title(f"({'abcdefgh'[j]}) {NAME.get(n, n)}", color={"fm": "#1757ac", "pt": "#b8480f"}.get(k, INK), fontweight="bold" if k in ("fm", "pt") else "normal")
        q = [A.met(z, A.te | ~A.te) for z in P]; a.text(.97, .04, f"MAPE {np.mean([z['micro'] for z in q]):.1f}%\nby domain {np.mean([z['macro'] for z in q]):.1f}%\nwithin 20%: {np.mean([z['in20'] for z in q]):.1f}%", transform=a.transAxes, ha="right", va="bottom", fontsize=7, linespacing=1.2, zorder=9)
    f.supxlabel("Measured CHF (kW m$^{-2}$)", fontsize=8.5, y=.012); f.supylabel("Predicted CHF (kW m$^{-2}$)", fontsize=8.5, x=.008); f.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=c, label=t) for _, t, c in GEO], loc="upper center", ncol=8, handletextpad=0, columnspacing=.9, fontsize=7.6); f.tight_layout(rect=(.015, .015, 1, .955), w_pad=.3, h_pad=1.3); save(f, fn)
def ranking(m=None, fn="main_ranking"):
    D = A.preds(); m = A.te if m is None else m
    if m is A.te: D["CHF-PT"] = [pd.read_csv(E.REL / f"test/results/chfpt/predictions_test_seed{s}.csv").set_index("row_id").y_pred_kW_m2.reindex(h.index).values for s in range(5)]      # released test predictions (slightly better than re-running the weights on the v1.1 table)
    T = {n: ([A.met(p, m)["micro"] for p in P], [A.met(p, m)["macro"] for p in P], kind(n)) for n, P in D.items()}; L = [(NAME.get(n, n), np.mean(a), np.std(a, ddof=1) if len(a) > 1 else 0, np.mean(b), np.std(b, ddof=1) if len(b) > 1 else 0, k) for n, (a, b, k) in T.items()] + [(n + " [published]", *v, "pub") for n, v in PUB.items()]; L.sort(key=lambda r: r[1])
    f, ax = plt.subplots(1, 2, figsize=(6.6, .185 * len(L) + .95), sharey=True); yy = np.arange(len(L))
    for a, i, t in ((ax[0], 1, "(a) All test points"), (ax[1], 3, "(b) Mean of 19 fluid–geometry domains")):
        a.barh(yy, [r[i] for r in L], color=[COL[r[5]] for r in L], height=.68); a.errorbar([r[i] for r in L], yy, xerr=[r[i + 1] for r in L], fmt="none", ecolor=INK, elinewidth=.7, capsize=1.6); r0 = next(r for r in L if r[5] == "pt"); a.axvline(r0[i], color=O, lw=.9, ls="--", zorder=0)
        for j, r in enumerate(L): a.text(r[i] + r[i + 1] + .012 * max(q[i] for q in L), j, f"{r[i]:.1f}", va="center", fontsize=7.3, bbox=dict(fc="w", ec="none", pad=.6))
        a.set_title(t); a.set_xlabel("MAPE (%)"); a.grid(axis="y", visible=False); a.set_xlim(0, max(q[i] + q[i + 1] for q in L) * 1.1)
    ax[0].set_yticks(yy, [r[0] for r in L], fontsize=7.8); ax[0].invert_yaxis(); [t.set_fontweight("bold") for t, r in zip(ax[0].get_yticklabels(), L) if r[5] in ("fm", "pt")]; [a.tick_params(axis="y", length=0) for a in ax]
    f.legend(handles=[Patch(color=COL[k], label=t) for k, t in (("fm", "general-purpose foundation model"), ("pt", "CHF-specific foundation model"), ("nn", "deep network"), ("ml", "conventional model"), ("pub", "baseline published with CHF-PT"))], loc="upper center", ncol=3, fontsize=7.6, handlelength=1, columnspacing=1.2); f.tight_layout(rect=(0, 0, 1, 1 - .42 / (.185 * len(L) + .95))); save(f, fn)
def heat(fn="main_domains"):
    D = A.preds(); n = sorted(D, key=lambda k: np.mean([A.met(p, A.te | ~A.te)["micro"] for p in D[k]])); G = pd.DataFrame({k: pd.Series(np.mean([100 * abs(p / A.y - 1) for p in D[k]], 0)).groupby(A.dom).mean() for k in n}); c = pd.Series(A.dom).value_counts(); G = G.loc[c.index]; R = G.div(G["CHF-PT"], axis=0)
    import re; low = lambda t: t if re.match(r"(FC|PF|R\d|nPFH)", t) else t.lower(); lab = [low(re.sub("_", " ", k.split("|")[0])) + ", " + re.sub("_", " ", k.split("|")[1]).lower().replace(" surface", "").replace(" flat", "").replace("ext fin", "finned,").replace("internal fin", "internally finned") + f" ({c[k]:,})" for k in G.index]; f, a = plt.subplots(figsize=(7, 4.6)); cm = mpl.colors.LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#f3f3f3", "#f6b48f", "#c4501a"]); im = a.imshow(np.log2(R.values), cmap=cm, vmin=-2, vmax=2, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]): v = G.values[i, j]; a.text(j, i, f"{v:.1f}" if v < 99.5 else f"{v:.0f}", ha="center", va="center", fontsize=6.3, color="w" if abs(np.log2(max(R.values[i, j], 1e-3))) > 1.45 else INK)
    a.set_xticks(range(len(n)), [NAME.get(k, k) for k in n], rotation=40, ha="right", fontsize=7.3); a.set_yticks(range(len(lab)), lab, fontsize=7.3); a.grid(False); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; [t.set_fontweight("bold") for t, k in zip(a.get_xticklabels(), n) if kind(k) in ("fm", "pt")]
    cb = f.colorbar(im, ax=a, fraction=.025, pad=.012, ticks=[-2, -1, 0, 1, 2]); cb.ax.set_yticklabels(["1/4", "1/2", "1", "2", "4"], fontsize=7); cb.set_label("error relative to CHF-PT", fontsize=7.6); cb.outline.set_visible(False); f.tight_layout(); save(f, fn); W = (R < 1).sum(); print("domains better than CHF-PT", W.to_dict())
FN = dict(rect="Rectangular, nPFH", helical="Helical, R123/R134a", spray="Spray, 4 fluids", pin_fin="Pin fin, FC-72/water", annulus="Annulus, water", plate="Plate, water", rod="Rod bundle, water")
PT0 = dict(rect=34, helical=83, spray=79, pin_fin=218, annulus=61, plate=29, rod=19); PT20 = dict(rect=6, helical=28, pin_fin=40, annulus=35, plate=5, rod=0)      # Table 10 of the Energy paper
def fam():
    import glob, re; y = E.load().set_index("row_id").CHF_kW_m2; R = []
    for p in glob.glob(str(E.R / "results/bench_transfer/family_*.parquet")) + glob.glob(str(E.R / "results/phase4_energy/family_*.parquet")):
        b = re.match(r".*family_(?:(.+?)_)??(rect|helical|spray|pin_fin|annulus|plate|rod)_s(\d)\.parquet", p.replace("\\", "/")); q = pd.read_parquet(p); q = q if b[1] else q[q.model == "TabICL zuber sub"]   # the XGBoost of run_p4_energy used the settings of the Energy paper; the tuned one is in bench_transfer
        q["ape"] = 100 * abs(q.pred / y.loc[q.row_id].values - 1); g = q.groupby(["model", "k"], as_index=False).ape.mean(); g["i"] = g.groupby("model").cumcount(); g["f"], g["s"] = b[2], int(b[3]); R.append(g)
    R = pd.concat(R); R["model"] = R.model.replace({"TabICL zuber sub": "TabICLv2"}); return R
def k20(R):                                             # first target count at which the five-division mean curve is at or below 20% (linear interpolation, Eq. 13 of the Energy paper)
    o = {}
    for (m, f), g in R.groupby(["model", "f"]):
        t = g.groupby("i")[["k", "ape"]].mean(); k, a = t.k.values, t.ape.values; j = np.where(a <= 20)[0]; o[m, f] = np.nan if not len(j) else k[0] if j[0] == 0 else k[j[0] - 1] + (a[j[0] - 1] - 20) / (a[j[0] - 1] - a[j[0]]) * (k[j[0]] - k[j[0] - 1])
    return pd.Series(o).unstack()
def transfer(fn="main_transfer"):
    R = fam(); M = R.groupby(["f", "model", "i"])[["k", "ape"]].mean(); f, ax = plt.subplots(2, 4, figsize=(7, 3.8), sharey=True); ax = ax.ravel(); have = [m for m in ("GP", "ExtraTrees", "CatBoost", "XGBoost", "TabICLv2", "TabPFN-3", "Kumo", "Nori") if m in R.model.unique()]; ST = dict(Nori=(B, "o", 2, "-"), Kumo=("#84b9f3", "o", 1.4, "-"), **{"TabPFN-3": ("#1757ac", "s", 1.2, "--"), "TabICLv2": (AQ, "^", 1.4, "-")}, XGBoost=("#8d949c", "D", 1.2, "-"), ExtraTrees=("#5c636a", "v", 1.2, "--"), CatBoost=("#c0c5ca", "P", 1.2, "--"), GP=("#1f2327", "h", 1.2, "-."))
    for j, (a, (k, n)) in enumerate(zip(ax, FN.items())):
        for m in have: t = M.loc[(k, m)]; c, mk, lw, ls = ST[m]; a.plot(t.k, t.ape, color=c, marker=mk, ms=3.6, lw=lw, ls=ls, mec="w", mew=.35, label=NAME.get(m, m), zorder=5 if m == "Nori" else 3)
        if k in PT0: a.plot(0, PT0[k], marker="*", ms=9, color=O, mec="w", mew=.5, ls="", zorder=9, clip_on=False)
        if k in PT20: a.plot(PT20[k], 20, marker="X", ms=6.5, color=O, mec="w", mew=.5, ls="", zorder=9)
        a.axhline(20, color=INK, ls=":", lw=.8, zorder=1); a.set_title(f"({'abcdefg'[j]}) {n}", fontsize=8); a.set_yscale("log"); a.set_yticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"]); a.minorticks_off(); a.set_ylim(4, 700)
    H = ax[0].get_legend_handles_labels(); ax[7].axis("off"); ax[7].legend(H[0][::-1] + [Line2D([], [], marker="*", ls="", ms=9, color=O), Line2D([], [], marker="X", ls="", ms=6.5, color=O)], H[1][::-1] + ["CHF-PT, no target data\n(published)", "CHF-PT, points to\nreach 20% (published)"], loc="center", fontsize=7.2, labelspacing=.45); [a.set_ylabel("MAPE (%)") for a in ax[[0, 4]]]; f.supxlabel("Points supplied from the unseen geometry", fontsize=8.5); f.tight_layout(w_pad=.4); save(f, fn)
    z = R[R.i == 0].groupby(["model", "f"]).ape.mean().unstack(); z["mean"] = z.mean(axis=1); e = R[R.i == R.groupby("model").i.transform("max")].groupby(["model", "f"]).ape.mean().unstack(); e["mean"] = e.mean(axis=1); q = k20(R); q["reach"] = q[list(FN)].notna().sum(axis=1); q["mean5"] = q[["helical", "pin_fin", "annulus", "plate", "rod"]].mean(axis=1, skipna=False); print("k=0\n", z.round(1).to_string(), "\nall pool\n", e.round(1).to_string(), "\npoints to 20%\n", q.round(1).to_string()); print(R.groupby("model").s.nunique().to_dict())
def loso():
    import glob, re; d = E.load().set_index("row_id"); y = d.CHF_kW_m2; T = {}
    for p in glob.glob(str(E.R / "results/bench_transfer/loso5_*.parquet")):
        m, s = re.match(r".*loso5_([^_]+)_(.+)\.parquet", p.replace("\\", "/")).groups(); q = pd.read_parquet(p).set_index("row_id").pred; T.setdefault(m, {})[s] = 100 * abs(q / y.loc[q.index] - 1)
    for m, D in T.items(): T[m] = {**{s: v.mean() for s, v in D.items()}, "all": pd.concat(D.values()).mean() if len(D) == 5 else np.nan, "median": pd.concat(D.values()).median() if len(D) == 5 else np.nan, "n": sum(len(v) for v in D.values())}
    print(pd.DataFrame(T).T.sort_values("all").round(1).to_string())
if __name__ == "__main__": [globals()[n]() for n in (sys.argv[1:] or ["parity", "ranking", "heat"])]
