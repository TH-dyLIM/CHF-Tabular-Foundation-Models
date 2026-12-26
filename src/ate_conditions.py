"""Error against operating conditions for the held-out water-tube points, and where the largest errors are.  -> figures/ate_conditions, printed numbers"""
import numpy as np, pandas as pd, analyze_bench_all as A
h, y, D = A.h, A.y, A.preds(); t = ((h.fluid == "water") & (h.geometry_type == "tube") & (h.G_kg_m2s > 0) & h.heated_length_m.notna()).values; zero = ((h.DH_in_kJ_kg.abs() < 1e-9) & h.source_dataset.astype(str).str.contains("OECD")).values
x = (-h.DH_norm + 4 * h.CHF_kW_m2 * h.heated_length_m / (h.G_kg_m2s * h.tube_Di_mm / 1e3 * h.P_hfg)).values
M = ["Nori", "Kumo", "ExtraTrees", "XGBoost", "CHF-PT"]; e = {m: np.mean([100 * np.abs(p / y - 1) for p in D[m]], 0) for m in M}; e["LUT"] = 100 * np.abs(np.exp(h.lut.values) / y - 1)
V = dict(P=(h.P_kPa.values / 1e3, [0, 1, 4, 7.5, 11, 15, 21], "Pressure (MPa)"), G=(h.G_kg_m2s.values, [0, 500, 1000, 1500, 2500, 4000, 1e5], "Mass flux (kg m$^{-2}$ s$^{-1}$)"), x=(x, [-9, 0, .15, .3, .5, .7, 1.01], "Exit quality"), LD=(h.L_over_D.values, [0, 60, 120, 200, 300, 500, 1e5], "$L/D$"))
if __name__ == "__main__":
    print("tube points", t.sum(), "with LUT", (t & np.isfinite(e["LUT"])).sum(), "x range", np.nanpercentile(x[t], [0, 1, 50, 99, 100]).round(2))
    for k, (v, b, l) in V.items():
        g = pd.cut(v[t], b); print("\n" + l); print(pd.concat([pd.Series(e[m][t]).groupby(g, observed=False).mean().rename(m) for m in e] + [pd.Series(e["Nori"][t]).groupby(g, observed=False).size().rename("n")], axis=1).round(1).to_string())
    for m in ("Nori", "ExtraTrees", "CHF-PT"):
        q = e[m]; o = np.argsort(-q); print(m, "all held-out: >20%%: %d (%.1f%%), >50%%: %d; share of total abs error in worst 1%%: %.0f%%; MAPE without worst 1%%: %.2f" % ((q > 20).sum(), 100 * (q > 20).mean(), (q > 50).sum(), 100 * q[o[:97]].sum() / q.sum(), q[o[97:]].mean()))
    o = np.where(e["Nori"] > 50)[0]; print(pd.DataFrame(dict(dom=A.dom[o], src=h.source_dataset.astype(str).values[o], zero=zero[o], G=h.G_kg_m2s.values[o], P=h.P_kPa.values[o], q=y[o], e=e["Nori"][o].round(0))).sort_values("e", ascending=False).to_string())
    z = pd.Series(e["Nori"] > 20).groupby(A.dom).agg(["sum", "size"]); print(z[z["sum"] > 0].to_string())
