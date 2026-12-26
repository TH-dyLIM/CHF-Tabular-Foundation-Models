"""All result figures of the ATE manuscript in one style.  usage: make_ate_figs2.py [names]"""
import sys, glob, re, warnings
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import DF
import physics as F
warnings.filterwarnings("ignore"); y, xin = DF.CHF.values, DF.x_in.values; rm = lambda e: 100 * np.sqrt((np.asarray(e) ** 2).mean())
B, O, A, Y, GR, INK, V = "#257de0", "#f47230", "#00b894", "#f2a600", "#666666", "#191919", "#6a4ce2"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a",
    "axes.linewidth": .7, "xtick.color": "#444", "ytick.color": "#444", "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlelocation": "left", "lines.solid_capstyle": "round", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
def save(f, n): [f.savefig(f"figures/{n}.{x}", dpi=300) for x in ("pdf", "png")]; plt.close(f); print("saved", n)

def data():
    f, ax = plt.subplots(1, 3, figsize=(6.5, 2.35)); h = xin > 0; kw = dict(s=2.5, lw=0, alpha=.35, rasterized=True)
    a = ax[0]; a.scatter(DF.G / 1e3, DF.P / 1e3, c="#9aa3ad", **kw); a.scatter(DF.G[h] / 1e3, DF.P[h] / 1e3, s=9, c=O, lw=.3, ec="w"); a.set_xlabel("Mass flux (Mg m$^{-2}$ s$^{-1}$)"); a.set_ylabel("Pressure (MPa)"); a.set_title("(a) Operating range")
    a = ax[1]; a.scatter(DF.X, xin, c="#9aa3ad", **kw); a.scatter(DF.X[h], xin[h], s=9, c=O, lw=.3, ec="w"); a.axhline(0, color=INK, lw=.8); a.set_xlabel("Exit quality"); a.set_ylabel("Inlet quality"); a.set_ylim(-2.7, 1); a.set_title("(b) Inlet and exit quality")
    a.scatter([], [], c="#9aa3ad", s=12, label="$x_{in}\\leq 0$ (24,321)"); a.scatter([], [], c=O, s=12, label="$x_{in}>0$ (258)"); a.legend(loc="lower right", handletextpad=.1, borderpad=0)
    strict = DF[(~h) & ~DF.source.isin(["ref07", "ref26", "ref14"])]; t = F.truncate(strict, np.random.default_rng(0), .2); b = np.linspace(-1, 1, 41); a = ax[2]
    a.hist(strict.x_in, b, color="#c3c9cf", label="training rows"); a.hist(t.x_in, b, color=B, alpha=.85, label="truncated rows"); a.hist(xin[h], b, histtype="step", color=O, lw=1.4, label="test, $x_{in}>0$"); a.set_yscale("log"); a.set_ylim(.7, 3e4); a.set_xlabel("Inlet quality"); a.set_ylabel("Points per bin"); a.set_title("(c) Effect of truncation"); a.legend(loc="upper right", handlelength=1, borderpad=0, labelspacing=.25)
    f.tight_layout(w_pad=1); save(f, "ate_data"); print("truncated rows", len(t), "strict rows", len(strict), "x_in' range", t.x_in.min().round(3), t.x_in.max().round(3))

def frames():
    c = ["source", "draw", "k", "model", "idx", "pred"]; M = pd.concat([pd.read_parquet(p, columns=c) for p in glob.glob("results/phase3_validate/main_d*.parquet")] + [pd.read_parquet(p, columns=c) for p in glob.glob("results/phase4_val/*.parquet") + glob.glob("results/phase4_val2/*.parquet")])
    k0 = (M.k == 0) & M.model.str.startswith("TabICL"); M = pd.concat([M[~k0], M[k0].drop(columns="draw").merge(M[(M.model == "LUT") & (M.k == 0)][["draw", "idx"]], on="idx")])  # k=0 context runs are stored once for all rows; restrict to each draw's test half
    M["e"] = M.pred / y[M.idx] - 1; return M

def fewshot():
    M = frames(); T = M.groupby(["model", "k", "draw"]).e.apply(rm).groupby(["model", "k"]).agg(["mean", "std"]); P = {k: i for i, k in enumerate((0, 5, 20, 50))}
    f, ax = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.15])); lut = T.loc["LUT"]["mean"].mean()
    for a, L, t in ((ax[0], [("TabICL", "TabICL", B, "o"), ("mlp_nolut", "MLP", Y, "^"), ("xgb_nolut2", "XGBoost", O, "D")], "(a) Without the LUT"), (ax[1], [("LUT+GP(shots)", "LUT+GP", GR, "v"), ("mlp_lut", "MLP+LUT", Y, "^"), ("XGB+prior", "XGBoost+LUT", O, "D"), ("TabICL+LUT", "TabICL+LUT", B, "o")], "(b) With the LUT")):
        for m, l, c, mk in L: r = T.loc[m]; a.errorbar([P[k] for k in r.index], r["mean"], r["std"], color=c, marker=mk, ms=4.5, lw=1.6, capsize=2, elinewidth=.8, label=l, mec="w", mew=.5)
        a.axhline(lut, color=INK, ls="--", lw=1); a.text(3.1, lut + .12, "2006 LUT", ha="right", fontsize=7.5); a.set_xticks(range(4), P); a.set_xlabel("Points from the new source, $k$"); a.set_title(t); a.legend(loc="upper right" if a is ax[0] else "lower left", handlelength=1.6, borderpad=0, labelspacing=.3)
    ax[0].set_ylim(0, 13.5); ax[1].set_ylim(0, 7.5); ax[0].set_ylabel("rRMSE (%)")
    S = M.groupby(["model", "source", "k", "draw"]).e.apply(rm).groupby(["model", "source", "k"]).mean(); R = (S.loc["TabICL+LUT"] / S.loc["LUT"]).unstack("k"); a = ax[2]; g = np.random.default_rng(1)
    for k, i in P.items(): v = R[k].values; a.scatter(i + g.uniform(-.17, .17, len(v)), v, s=11, c=np.where(v < 1, B, "#c0392b"), lw=.3, ec="w", alpha=.9); a.plot([i - .28, i + .28], [np.median(v)] * 2, color=INK, lw=1.6); a.text(i, .185, f"{(v<1).sum()}/{len(v)}", ha="center", fontsize=8)
    a.axhline(1, color=INK, ls="--", lw=1); a.set_yscale("log"); a.set_yticks([.25, .5, 1, 2], ["0.25", "0.5", "1", "2"]); a.minorticks_off(); a.set_ylim(.165, 3); a.set_xticks(range(4), P); a.set_xlabel("Points from the new source, $k$"); a.set_ylabel("Error relative to LUT"); a.set_title("(c) TabICL+LUT, each source")
    f.tight_layout(w_pad=.8); save(f, "ate_fewshot"); print(R.describe().round(2), (R < 1).sum())

def hot():
    import energy as E
    U = []
    for s in range(10):
        r = pd.read_parquet(f"results/phase4_aug/unseen_strict_{s}.parquet")
        for c in r.columns.drop("idx"): m, p, k = c.split("|"); U.append((m[:3], "none" if p == "none" else "LUT", k, s, rm(r[c].values / y[r.idx] - 1)))
    d = E.load().set_index("row_id")
    for p in glob.glob("results/phase4_chfpt/trunc_*"):
        k, s = re.search(r"trunc_(\w+)_s(\d)", p).groups(); r = pd.read_parquet(p); e = r.pred.values / d.CHF_kW_m2.loc[r.row_id].values - 1; h = r.hot.values; U.append(("PT", "none", k, int(s), rm(e[h]))); lh = rm(np.exp(d.lut.loc[r.row_id[h]].values) / d.CHF_kW_m2.loc[r.row_id[h]].values - 1); print("CHF-PT", k, s, h.sum(), "hot rRMSE", round(rm(e[h]), 1), "rest MAPE", round(100 * abs(e[~h]).mean(), 2), "rest median", round(100 * np.median(abs(e[~h])), 2), "LUT on the same hot points", round(lh, 1))
    U = pd.DataFrame(U, columns="m p k s v".split()).groupby(["m", "p", "k", "s"]).v.mean().groupby(["m", "p", "k"]).agg(["mean", "std", "count"]); print(U.round(1))
    f, ax = plt.subplots(figsize=(6.3, 2.75)); L = [("PT", "none", "CHF-PT, retrained"), ("Tab", "none", "TabICL"), ("XGB", "LUT", "XGBoost+LUT"), ("Tab", "LUT", "TabICL+LUT")]
    for j, (v, lab, c, mk) in enumerate([("none", "no augmentation", "#a9adb3", "o"), ("sub", "cut before saturation (control)", O, "D"), ("sat", "cut after saturation (proposed)", B, "s")]):
        for i, (m, q, _) in enumerate(L):
            r = U.loc[(m, q, v)]; sd = np.nan_to_num(r["std"]); yy = i + (j - 1) * .26; ax.errorbar(r["mean"], yy, xerr=[[min(sd, r["mean"] * .6)], [sd]], fmt=mk, color=c, ms=6, lw=1.3, capsize=2, mec="w", mew=.5, label=lab if i == 0 else None); a = r["mean"] + sd; ax.text(*((r["mean"] - sd) / 1.06, yy) if r["mean"] < 12.5 else (a * 1.06, yy), f"{r['mean']:.1f}", va="center", ha="right" if r["mean"] < 12.5 else "left", fontsize=8)
    ax.axvline(12.55, color=INK, ls="--", lw=1); ax.text(12.35, -.62, "2006 LUT (12.6)", ha="right", va="center", fontsize=8); ax.set_xscale("log"); ax.set_xlim(7, 260); ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"]); ax.minorticks_off(); ax.grid(axis="y", visible=False); ax.set_yticks(range(4), [l[2] for l in L]); ax.set_ylim(3.55, -.85); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("rRMSE at two-phase inlets (%), log scale"); f.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, columnspacing=1.4, handletextpad=.3); f.tight_layout(rect=(0, 0, 1, .93)); save(f, "ate_withheld")

def parity():
    r = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("results/phase4_aug/unseen_strict_*.parquet"))]).groupby("idx").agg(lambda v: np.exp(np.log(v).mean())); r0 = pd.read_parquet("results/phase4_aug/unseen_strict_0.parquet").set_index("idx"); from chf_lib import lut_hbm
    i = r0.index.values; t = DF.iloc[i]; P = [("(a) 2006 LUT", lut_hbm(t.D, t.L, t.P, t.G, t.x_in)), ("(b) TabICL+LUT", r0["TabICL|LUT|none"].values), ("(c) TabICL+LUT, truncation", r0["TabICL|LUT|sat"].values)]
    S = {"ref07": ("Alessandrini 1963", B, "o"), "ref26": ("Era 1966", O, "D"), "ref14": ("Peterlongo 1966", A, "s")}; f, ax = plt.subplots(1, 3, figsize=(6.5, 2.95), sharey=True)
    for a, (n, p) in zip(ax, P):
        l = np.array([.07, 3.2]); a.fill_between(l, l * .8, l * 1.2, color="#eceff2", lw=0); a.plot(l, l, color=INK, lw=.8)
        for s, (nm, c, mk) in S.items(): m = (t.source == s).values; a.scatter(y[i][m] / 1e3, p[m] / 1e3, s=11, c=c, marker=mk, lw=.3, ec="w", label=nm)
        m = ~t.source.isin(S).values; a.scatter(y[i][m] / 1e3, p[m] / 1e3, s=13, c=Y, marker="^", lw=.3, ec="w", label="other sources"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*l); a.set_ylim(*l); a.set_xticks([.1, .3, 1, 3], ["0.1", "0.3", "1", "3"]); a.set_yticks([.1, .3, 1, 3], ["0.1", "0.3", "1", "3"]); a.minorticks_off(); a.set_title(n); a.set_xlabel("Measured CHF (MW m$^{-2}$)"); e = p / y[i] - 1
        a.text(.96, .05, f"rRMSE {rm(e):.1f}%\nbias {100*e.mean():+.1f}%\nwithin 20%: {100*(abs(e)<.2).mean():.0f}%", transform=a.transAxes, ha="right", fontsize=7.6, linespacing=1.25); a.set_aspect("equal")
    ax[0].set_ylabel("Predicted CHF (MW m$^{-2}$)"); f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, handletextpad=.1, columnspacing=1.2); f.tight_layout(rect=(0, 0, 1, .92), w_pad=.6); save(f, "ate_parity")

def domains():
    import energy as E
    d = E.load().set_index("row_id"); h = d[d.split != "train"]; P5 = np.load("results/chfpt_heldout_pred.npy"); ape = lambda p: 100 * abs(np.asarray(p) / h.CHF_kW_m2.values - 1)
    t = np.mean([ape(pd.read_parquet(f"results/phase4_energy/bench_s{s}.parquet")["TabICL raw"].reindex(h.index)) for s in range(5)], 0); c = np.mean([ape(p) for p in P5], 0); G = pd.DataFrame(dict(t=t, c=c, dom=h.dom.values)).groupby("dom").agg(t=("t", "mean"), c=("c", "mean"), n=("t", "size")).sort_values("n", ascending=False); print(G.round(1), (G.t < G.c).sum())
    f, a = plt.subplots(figsize=(6.3, 4.1)); nm = [re.sub(r"_", " ", k.replace("|", ", ")).replace(" surface", "").replace("Ext Fin", "ext. fin").replace("Internal Fin", "int. fin") .replace("Smooth Tube", "smooth tube (fusion)").replace("Screw Tube", "screw tube").replace("Tube", "tube").replace("Swirl", "swirl").replace("Smooth", "smooth").replace("Hypervapotron", "hypervapotron") + f"  ({n:,})" for k, n in G.n.items()]
    for i, (_, r) in enumerate(G.iterrows()): a.plot([r.t, r.c], [i, i], color=B if r.t < r.c else "#c9a08c", lw=1.6, alpha=.45, zorder=1)
    a.scatter(G.c, range(len(G)), c=O, marker="D", s=24, ec="w", lw=.5, label="CHF-PT (trained on CHF data)", zorder=2); a.scatter(G.t, range(len(G)), c=B, s=30, ec="w", lw=.5, label="TabICL (frozen, CHF data as context)", zorder=3); a.axvline(20, color=INK, ls=":", lw=.8)
    a.set_yticks(range(len(G)), nm); a.invert_yaxis(); a.set_xscale("log"); a.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"]); a.minorticks_off(); a.set_xlim(2.8, 60); a.set_xlabel("MAPE on held-out points (%), log scale"); a.grid(axis="y", visible=False); a.tick_params(axis="y", length=0); f.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, handletextpad=.2); f.tight_layout(rect=(0, 0, 1, .955)); save(f, "ate_domains")

def transfer():
    import energy as E
    d = E.load().set_index("row_id"); R = []
    for p in glob.glob("results/phase4_energy/family_*"):
        b = re.match(r".*family_(\w+)_s(\d)", p.replace("\\", "/")); q = pd.read_parquet(p); q["ape"] = 100 * abs(q.pred / d.CHF_kW_m2.loc[q.row_id].values - 1); g = q.groupby(["model", "k"]).ape.mean().reset_index(); g["f"], g["s"] = b[1], b[2]; g["i"] = g.groupby("model").cumcount(); R.append(g)
    R = pd.concat(R).groupby(["f", "model", "i"])[["k", "ape"]].mean(); N = dict(rect="Rectangular, nPFH", helical="Helical, R123/R134a", spray="Spray", pin_fin="Pin-fin", annulus="Annulus", plate="Plate", rod="Rod bundle")
    f, ax = plt.subplots(2, 4, figsize=(6.5, 3.5), sharey=True); ax = ax.ravel()
    for j, (a, (k, n)) in enumerate(zip(ax, N.items())):
        for m, lab, c, mk in [("XGB-Zuber", "XGBoost\n(Zuber residual)", O, "D"), ("TabICL zuber shots", "TabICL, target\npoints only", A, "^"), ("TabICL zuber full", "TabICL\n(Zuber residual)", B, "o")]: t = R.loc[(k, m)]; a.plot(t.k, t.ape, color=c, marker=mk, ms=4, lw=1.5, mec="w", mew=.4, label=lab)
        a.axhline(20, color=INK, ls="--", lw=.8); a.set_title(f"({'abcdefg'[j]}) {n}", fontsize=8); a.set_yscale("log"); a.set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"]); a.minorticks_off(); a.set_ylim(5, 260)
    ax[7].axis("off"); ax[7].legend(*ax[0].get_legend_handles_labels(), loc="center", labelspacing=.8); [a.set_ylabel("MAPE (%)") for a in ax[[0, 4]]]; f.supxlabel("Points supplied from the unseen geometry", fontsize=8.5); f.tight_layout(w_pad=.4); save(f, "ate_transfer")

LIT = [  # key, set-up, published best and others: (label, MAPE)
    ("dryout_inlet", "Dryout subset\n$D, L, P, G, \\Delta h_{in}$", [("Furlong 2025, Biasi-hybrid DNN", 1.846), ("DNN", 1.947)]),
    ("full_inlet", "Full set\n$D, L, P, G, \\Delta h_{in}$", [("Furlong 2026a, Bowring-hybrid DNN", 2.90), ("DNN", 3.31)]),
    ("cea_xout", "Filtered set (22,872)\n$D, L, P, G, x_{out}$", [("Cazzola 2026, ResNet", 6.6)]),
    ("full_xout", "Full set\n$D, L, P, G, x_{out}$", [("Zhou 2024, Transformer", 7.22), ("Alsafadi 2025, CVAE", 7.26), ("Alsafadi 2025, DNN", 7.94), ("Ahmed 2025, PINN", 10.09)]),
    ("sub_semilocal", "Subcooled inlets\n$D, L, P, G, x_{out}$", [("Furlong 2026c, LUT-hybrid DNN", 8.29), ("DNN", 8.84)]),
    ("sub_local", "Subcooled inlets\n$D, P, G, x_{out}$", [("Furlong 2026c, LUT-hybrid DNN", 12.68), ("DNN", 13.77)])]
def bench():
    R = litnum(); T = R[R.part == "test"].groupby(["k", "model"]).MAPE.agg(["mean", "std", "count"]); f, a = plt.subplots(figsize=(6.3, 3.7))
    for i, (k, lab, pub) in enumerate(LIT):
        t, x = T.loc[(k, "TabICL|raw")], T.loc[(k, "XGB|raw")]; b = pub[0][1]; a.plot([t["mean"], b], [i, i], color=B, alpha=.35, lw=2, zorder=1); a.scatter([v for _, v in pub[1:]], [i] * (len(pub) - 1), marker="D", s=22, fc="w", ec=O, lw=1.1, zorder=2, label="other published models" if i == 0 else None); a.scatter(b, i, marker="D", s=34, c=O, ec="w", lw=.5, zorder=3, label="best published model" if i == 0 else None)
        a.scatter(x["mean"], i + .24, marker="s", s=16, c="#a9adb3", ec="w", lw=.4, zorder=2, label="XGBoost, default settings, our splits" if i == 0 else None); a.errorbar(t["mean"], i, xerr=t["std"], fmt="o", ms=6, color=B, mec="w", mew=.5, capsize=2, lw=1.2, zorder=4, label="TabICL, no tuning, our splits" if i == 0 else None)
        a.text(t["mean"] - max(t["std"], .02) - .035 * t["mean"], i, f"{t['mean']:.2f}", ha="right", va="center", fontsize=8.2, color=B, fontweight="bold"); a.text(b, i - .3, f"{pub[0][0]}: {b:.3g}  ({100*(t['mean']/b-1):+.0f}%)".replace("-", "\u2212") if 0 else f"{pub[0][0]}: {b:.3g}", ha="center", fontsize=7.5, color="#333"); print(k, "TabICL", t.round(2).to_dict(), "best published", b, f"change {100*(t['mean']/b-1):.0f}%  sd-distance {(b-t['mean'])/t['std']:.1f}")
    a.set_yticks(range(len(LIT)), [l[1] for l in LIT]); a.set_ylim(len(LIT) - .45, -.65); a.set_xscale("log"); a.set_xlim(.95, 24); a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a.minorticks_off(); a.grid(axis="y", visible=False); a.tick_params(axis="y", length=0); a.set_xlabel("MAPE on random test splits (%), log scale"); h, l = a.get_legend_handles_labels(); o = [l.index(z) for z in ("TabICL, no tuning, our splits", "XGBoost, default settings, our splits", "best published model", "other published models")]; f.legend([h[j] for j in o], [l[j] for j in o], loc="upper center", ncol=2, handletextpad=.3, columnspacing=1.6); f.tight_layout(rect=(0, 0, 1, .9)); save(f, "ate_bench")
def litnum():
    R = []
    for p in glob.glob("results/lit/*_s*.parquet"):
        k, s = re.match(r".*[\\/](.+)_s(\d+)\.parquet", p).groups()
        if k.startswith(("curve", "sourceout", "fm_")): continue
        q = pd.read_parquet(p)
        for part in ("val", "test"):
            z = q[q.part == part]
            for c in q.columns[3:]: e = z[c].values / y[z.idx] - 1; R.append((k, c, part, int(s), 100 * abs(e).mean(), rm(e), 100 * np.median(abs(e)), rm(np.sort(abs(e))[:-12]), 100 * np.sort(abs(e))[:-12].mean(), len(z)))
    R = pd.DataFrame(R, columns="k model part s MAPE rRMSE med rRMSE_trim12 MAPE_trim12 n".split()); T = R.groupby(["k", "model", "part"])[["MAPE", "rRMSE", "med", "rRMSE_trim12", "MAPE_trim12", "n"]].agg(["mean", "std"]).round(2); T.columns = [a if b == "mean" else a + "_sd" for a, b in T.columns]; T["seeds"] = R.groupby(["k", "model", "part"]).s.nunique(); print(T.drop(columns="n_sd").to_string()); T.to_csv("results/lit/summary.csv"); return R
def curve():
    R = []
    for p in glob.glob("results/lit/curve_*"):
        n, s = map(int, re.search(r"n(\d+)_s(\d)", p).groups()); q = pd.read_parquet(p)
        for c in q.columns[1:]: R.append((n, s, c, 100 * abs(q[c].values / y[q.idx] - 1).mean()))
    R = pd.DataFrame(R, columns="n s m v".split()).groupby(["m", "n"]).v.agg(["mean", "std", "count"]); print(R["mean"].unstack().round(2).to_string()); print(R["count"].unstack().to_string())
    f, ax = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True)
    for a, v, t in zip(ax, ("raw", "res"), ("(a) Operating conditions only", "(b) Residual to the Bowring correlation")):
        for m, c, mk in (("XGB", O, "D"), ("MLP", Y, "^"), ("TabICL", B, "o")): r = R.loc[f"{m}|{v}"]; a.errorbar(r.index, r["mean"], r["std"], color=c, marker=mk, ms=4.5, lw=1.6, capsize=2, elinewidth=.8, mec="w", mew=.5, label=dict(XGB="XGBoost").get(m, m))
        a.set_xscale("log"); a.set_yscale("log"); a.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.set_xlabel("Training points"); a.set_title(t); a.axhline(9.67, color=INK, ls="--", lw=.8)
    ax[1].text(2.4e4, 10.3, "Bowring correlation", ha="right", fontsize=7.6); ax[0].set_ylabel("MAPE (%)"); ax[0].legend(loc="lower left"); f.tight_layout(w_pad=1); save(f, "ate_curve")
if __name__ == "__main__": [globals()[n]() for n in (sys.argv[1:] or ["data", "fewshot", "hot", "parity", "domains", "transfer"])]
