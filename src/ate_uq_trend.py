"""Predictive intervals and parametric trends for the ATE paper -> figures/ate_uq, figures/ate_trends, figures/ate_conditions and printed numbers.  usage: ate_uq_trend.py [uq] [trend] [cond]"""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, energy as E
from make_ate_figs2 import save, B, O, GR, INK, Y, V, A
R = E.R / "results/ate_extra"; d = E.load().reset_index(drop=True); te = d[d.split != "train"].set_index("row_id"); shift = pd.read_pickle(R / "shift.pkl").row_id.values; QS = [.025, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .75, .8, .85, .9, .95, .975]
def bad(h): return h.index.isin(shift) | ((h.DH_in_kJ_kg.abs() < 1e-9) & h.source_dataset.astype(str).str.contains("OECD")).values | ((h.CHF_kW_m2 < 45) & (h.geometry_type == "rod_bundle") & (h.G_kg_m2s < 40)).values
def uq():
    n = pd.read_parquet(R / "quant.parquet").set_index("row_id").loc[te.index]; y = te.CHF_kW_m2.values; ok = ~bad(te); cal, ts = (te.split == "cal").values, (te.split == "test").values; tube = (te.geometry_type == "tube").values
    L, U = np.log(n["q0.05"].values), np.log(n["q0.95"].values); ly = np.log(y); print("mean prediction check: test MAPE", E.ape(te[ts], n.pred.values[ts]).mean().round(2))
    def cqr(m): s = np.maximum(L - ly, ly - U)[m]; k = int(np.ceil((m.sum() + 1) * .9)); return np.sort(s)[k - 1]
    P = [pd.read_csv(E.REL / f"test/results/chfpt/predictions_test_seed{s}.csv").set_index("row_id").loc[te.index[ts]] for s in range(5)]; o = {}
    for lab, f in (("all", np.ones(len(te), bool)), ("clean", ok)):
        c = cqr(cal & f); m = ts & f; S = {"Nori raw": (np.exp(L), np.exp(U)), "Nori conformal": (np.exp(L - c), np.exp(U + c))}; print(lab, "n", m.sum(), "offset %.4f" % c)
        for k, (a, b) in S.items():
            g = lambda z: "cov %.3f below-lower %.3f width/meas median %.3f ratio U/L %.3f" % (((y >= a) & (y <= b))[z].mean(), (y < a)[z].mean(), np.median(((b - a) / y)[z]), np.median((b / a)[z])); print("  ", k, "| all", g(m), "| tube", g(m & tube), "| other", g(m & ~tube))
        w = f[ts]; yt = y[ts]; tb = tube[ts]
        for t, z in (("all", w), ("tube", w & tb), ("other", w & ~tb)): print("   CHF-PT", t, "cov %.3f below-lower %.3f width/meas %.3f" % tuple(np.mean([[((yt >= p.q_LCB_kW_m2) & (yt <= p.q_UCB_kW_m2))[z].mean(), (yt < p.q_LCB_kW_m2)[z].mean(), np.median(((p.q_UCB_kW_m2 - p.q_LCB_kW_m2) / yt)[z])] for p in P], 0)))
    lv = [(.45, .55)] if 0 else [(.4, .6), (.3, .7), (.25, .75), (.2, .8), (.15, .85), (.1, .9), (.05, .95), (.025, .975)]; cv = lambda z: [((y >= n[f"q{a}"].values) & (y <= n[f"q{b}"].values))[z].mean() for a, b in lv]; nom = [b - a for a, b in lv]
    f, ax = plt.subplots(1, 3, figsize=(6.5, 2.45), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15])); a = ax[0]; a.plot([0, 1], [0, 1], color=INK, lw=.9, ls="--")
    for z, c, l, mk in ((ts & ok & tube, B, "round tube", "o"), (ts & ok & ~tube, O, "other geometries", "D")): a.plot(nom, cv(z), color=c, marker=mk, ms=4, lw=1.5, mec="w", mew=.4, label=l); print("reliability", l, z.sum(), np.round(cv(z), 3))
    a.set_xlabel("Nominal coverage"); a.set_ylabel("Observed coverage"); a.set_title("(a) Nori 1.5, released output"); a.legend(loc="lower right", handlelength=1.6, borderpad=0); a.set_xlim(0, 1.02); a.set_ylim(0, 1.02)
    c = cqr(cal & ok); s = P[int(np.argsort([E.ape(te[ts], p.y_pred_kW_m2.values).mean() for p in P])[2])]
    for a, t, lo, hi, pr, col in ((ax[1], "(b) Nori 1.5, calibrated 90%", np.exp(L - c)[ts], np.exp(U + c)[ts], n.pred.values[ts], B), (ax[2], "(c) CHF-PT, released 90%", s.q_LCB_kW_m2.values, s.q_UCB_kW_m2.values, s.y_pred_kW_m2.values, O)):
        k = np.flatnonzero(ok[ts]); k = k[np.argsort((hi / lo)[k])]; x = np.linspace(0, 100, len(k)); r = lambda v: y[ts][k] / v[k]; g = lambda v: pd.Series((v / pr)[k]).rolling(61, center=True, min_periods=10).median().values; a.fill_between(x, g(lo), g(hi), color=col, alpha=.25, lw=0); a.plot(x, g(lo), color=col, lw=.9); a.plot(x, g(hi), color=col, lw=.9); a.scatter(x, r(pr), s=1.2, color=col, lw=0, rasterized=True); a.axhline(1, color=INK, lw=.9); a.set_yscale("log"); a.set_ylim(.4, 2.5); a.set_yticks([.5, .75, 1, 1.5, 2], ["0.5", "0.75", "1", "1.5", "2"]); a.minorticks_off(); a.set_xlabel("Test points by interval width (%)"); a.set_title(t)
    ax[1].set_ylabel("Measured / predicted"); f.tight_layout(w_pad=.8); save(f, "ate_uq")
def trend():
    q = pd.read_pickle(R / "queries.pkl").set_index("row_id"); n = pd.read_parquet(R / "quant.parquet").set_index("row_id"); c = pd.read_parquet(R / "conv.parquet").set_index("row_id"); q["Nori"], q["lo"], q["hi"] = (n.loc[q.index, k] for k in ("pred", "q0.05", "q0.95")); q["CHF-PT"] = np.exp(np.log(c[[f"CHF-PT_{s}" for s in range(5)]]).mean(axis=1)).loc[q.index]; q["XGBoost"] = c.XGBoost.loc[q.index]; q["ExtraTrees"] = c.ExtraTrees.loc[q.index]; q["LUT"] = np.exp(q.lut)
    S = [("G", "G_kg_m2s", 1e-3, "Mass flux (Mg m$^{-2}$ s$^{-1}$)", dict(P_kPa=(17600, .03), tube_Di_mm=(10, .03), heated_length_m=(4.97, .03), DH_in_kJ_kg=(150, 25)), "17.6 MPa, $D$ = 10 mm, $L$ = 4.97 m,\n$\\Delta h_{in}$ = 150 kJ kg$^{-1}$"), ("P", "P_kPa", 1e-3, "Pressure (MPa)", dict(tube_Di_mm=(13.4, .03), heated_length_m=(3.66, .03), G_kg_m2s=(2000, .04), DH_in_kJ_kg=(200, 25)), "$D$ = 13.4 mm, $L$ = 3.66 m, $G$ = 2 Mg m$^{-2}$ s$^{-1}$,\n$\\Delta h_{in}$ = 200 kJ kg$^{-1}$"),
         ("L", "heated_length_m", 1, "Heated length (m)", dict(P_kPa=(9800, .03), tube_Di_mm=(8, .03), G_kg_m2s=(1000, .04), DH_in_kJ_kg=(150, 25)), "9.8 MPa, $D$ = 8 mm, $G$ = 1 Mg m$^{-2}$ s$^{-1}$,\n$\\Delta h_{in}$ = 150 kJ kg$^{-1}$"), ("dh", "DH_in_kJ_kg", 1, "Inlet subcooling (kJ kg$^{-1}$)", dict(P_kPa=(13700, .03), tube_Di_mm=(8, .03), heated_length_m=(3, .03), G_kg_m2s=(2000, .04)), "13.7 MPa, $D$ = 8 mm, $L$ = 3 m,\n$G$ = 2 Mg m$^{-2}$ s$^{-1}$")]
    f, ax = plt.subplots(2, 2, figsize=(6.5, 4.9)); t = d[(d.geometry_type == "tube") & ~d.row_id.isin(shift)]
    for a, (k, v, u, xl, fx, tt), let in zip(ax.flat, S, "abcd"):
        z = q[q.kind == k].sort_values(v); X = z[v] * u; a.fill_between(X, z.lo / 1e3, z.hi / 1e3, color=B, alpha=.18, lw=0, label="Nori 1.5, 90% interval"); a.plot(X, z.LUT / 1e3, color=INK, ls="--", lw=1.1, label="2006 LUT"); a.plot(X, z["XGBoost"] / 1e3, color=GR, lw=1.1, label="XGBoost"); a.plot(X, z["CHF-PT"] / 1e3, color=O, lw=1.3, label="CHF-PT"); a.plot(X, z.Nori / 1e3, color=B, lw=1.9, label="Nori 1.5")
        m = np.ones(len(t), bool)
        for c_, (x0, tol) in fx.items(): m &= (np.abs(t[c_] - x0) <= (tol if tol > 1 else tol * x0)).values
        w = t[m & t[v].between(z[v].min(), z[v].max()).values]; tr = w.split == "train"; a.scatter(w[v][tr] * u, w.CHF_kW_m2[tr] / 1e3, s=11, fc="none", ec="#444", lw=.6, zorder=5, label="measured, in context"); a.scatter(w[v][~tr] * u, w.CHF_kW_m2[~tr] / 1e3, s=15, color=INK, lw=.4, ec="w", zorder=6, label="measured, held out"); print(k, "measured", tr.sum(), (~tr).sum())
        a.set_xlabel(xl); a.set_title(f"({let}) {tt}", fontsize=7.6); a.set_ylim(0, None); a.set_ylabel("CHF (MW m$^{-2}$)")
    H, La = ax[0, 0].get_legend_handles_labels(); f.legend(H, La, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.0), columnspacing=1.2); f.tight_layout(rect=(0, 0, 1, .91), w_pad=1, h_pad=.9); save(f, "ate_trends")
    p = q[q.kind.str.startswith("p_")]; T = []
    for v, l in (("G_kg_m2s", "G"), ("heated_length_m", "L"), ("DH_in_kJ_kg", "dh"), ("tube_Di_mm", "D")):
        a, b = (p[p.kind == f"p_{v}_{z}"].set_index("base") for z in (.9, 1.1)); s = {m: np.log(b[m] / a[m]) / np.log(1.1 / .9) for m in ("LUT", "Nori", "CHF-PT", "XGBoost", "ExtraTrees")}; L = s["LUT"]; big = L.abs() > .05
        for m in s: T.append(dict(var=l, model=m, median=s[m].median(), q25=s[m].quantile(.25), q75=s[m].quantile(.75), same_sign=100 * (np.sign(s[m]) == np.sign(L))[big].mean(), zero=100 * (s[m].abs() < 1e-6).mean(), mad=(s[m] - L).abs().median(), n=big.sum(), pos=100 * (s[m] > 0).mean()))
    print(pd.DataFrame(T).round(2).to_string())
def cond():
    import ate_conditions as C; f, ax = plt.subplots(1, 4, figsize=(6.5, 2.5), sharey=True); u = C.t & ~C.zero & ~np.isin(C.h.index if "row_id" not in C.h else C.h.row_id, shift)
    print("points", u.sum()); LB = dict(P=["<1", "1–4", "4–7.5", "7.5–11", "11–15", ">15"], G=["<0.5", "0.5–1", "1–1.5", "1.5–2.5", "2.5–4", ">4"], x=["<0", "0–0.15", "0.15–0.3", "0.3–0.5", "0.5–0.7", ">0.7"], LD=["<60", "60–120", "120–200", "200–300", "300–500", ">500"]); XL = dict(P="Pressure (MPa)", G="Mass flux\n(Mg m$^{-2}$ s$^{-1}$)", x="Exit quality", LD="$L/D$")
    for a, (k, (v, b, _)), let in zip(ax, C.V.items(), "abcd"):
        g = pd.cut(v[u], [-9 if b[0] == 0 else b[0]] + b[1:-1] + [1e9])
        for m, c, mk, l in (("LUT", INK, "s", "2006 LUT"), ("CHF-PT", O, "D", "CHF-PT"), ("XGBoost", GR, "^", "XGBoost"), ("Nori", B, "o", "Nori 1.5")): r = pd.Series(C.e[m][u]).groupby(g, observed=False).mean(); a.plot(range(6), r.values, color=c, marker=mk, ms=4, lw=1.4, mec="w", mew=.4, label=l, ls="--" if m == "LUT" else "-"); print(k, m, r.round(2).tolist())
        print(k, "n", pd.Series(1, range(u.sum())).groupby(g.codes).size().tolist()); a.set_xticks(range(6), LB[k], rotation=50, ha="right", fontsize=7.2); a.set_title(f"({let})"); a.set_xlabel(XL[k]); a.set_ylim(0, None)
    ax[0].set_ylabel("MAPE (%)"); H, La = ax[0].get_legend_handles_labels(); f.legend(H, La, loc="upper center", ncol=4, bbox_to_anchor=(.53, 1.01)); f.tight_layout(rect=(0, 0, 1, .93), w_pad=.5); save(f, "ate_conditions")
if __name__ == "__main__": [globals()[k]() for k in (sys.argv[1:] or ["uq", "trend", "cond"])]
