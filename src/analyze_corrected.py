"""Database errors, input ablation and local sensitivities on the held-out points (printed as tables): released database, without the displaced / doubtful rows, and corrected database."""
import glob, numpy as np, pandas as pd, energy as E, make_main_table as T, analyze_bench_all as A
R = E.R / "results/ate_extra"; ids = np.asarray(A.h.index); c = pd.read_pickle(E.R / "data/chfpt_corrected.pkl").set_index("row_id").loc[ids]; yc = c.CHF_kW_m2.values; al, k96 = T.al, T.k33
shift = np.isin(ids, pd.read_pickle(R / "shift.pkl").row_id); keep = k96 | shift; tube = A.dom == "water|tube"      # after the correction only the doubtful rows are left out
rd = lambda f, col="pred": pd.read_parquet(f).set_index("row_id").loc[ids, col].values
def met(P, y, m): e = [100 * np.abs(q / y - 1) for q in P]; return round(np.mean([x[m].mean() for x in e]), 1), round(np.mean([pd.Series(x[m]).groupby(A.dom[m]).mean().mean() for x in e]), 1)
fx = {"Nori": [rd(R / "fixall.parquet")], "CHF-PT": [rd(f) for f in sorted(glob.glob(str(R / "chfptfix_s*.parquet")))], **{n: [rd(R / "convfix.parquet", f"{n}_{s}") for s in range(5)] for n in ("ExtraTrees", "XGBoost")}}
print("MAPE (micro, macro)\n", pd.DataFrame({n: {"released, all %d" % al.sum(): met(T.D[n], A.y, al), "63 rows out": met(T.D[n], A.y, al & ~shift), "96 rows out": met(T.D[n], A.y, k96), "corrected": met(fx[n], yc, keep), "corrected, 63 rows only": met(fx[n], yc, shift)} for n in fx}).T.to_string())
ab = {"all columns": T.D["Nori"], **{l: [rd(R / f"{j}.parquet")] for j, l in (("noprop", "without properties and derived quantities"), ("nolabel", "without labels"), ("nodims", "without geometry-specific dimensions"))}}
print("\nNori, inputs removed, 96 rows out (micro, macro) | tubes | others"); [print(f"{l:45s}", met(P, A.y, k96), met(P, A.y, k96 & tube)[0], met(P, A.y, k96 & ~tube)[0]) for l, P in ab.items()]
q = pd.read_pickle(R / "queries.pkl").set_index("row_id"); k = pd.read_parquet(R / "conv.parquet").set_index("row_id"); q["Nori"] = pd.read_parquet(R / "quant.parquet").set_index("row_id").loc[q.index, "pred"]
q["CHF-PT"] = np.exp(np.log(k[[f"CHF-PT_{s}" for s in range(5)]]).mean(axis=1)).loc[q.index]; q["LUT"] = np.exp(q.lut); q[["XGBoost", "ExtraTrees"]] = k[["XGBoost", "ExtraTrees"]].loc[q.index]; o = {}
for z in ("LUT", "Nori", "CHF-PT", "ExtraTrees", "XGBoost"):
    for v in ("G_kg_m2s", "heated_length_m", "DH_in_kJ_kg", "tube_Di_mm"):
        a, b = (q[q.kind == f"p_{v}_{x}"].set_index("base") for x in (.9, 1.1)); s = lambda m: np.log(b[m] / a[m]) / np.log(1.1 / .9); t, L = s(z), s("LUT")
        o.setdefault(z, {})[v] = f"{t.median():.2f} ({t.quantile(.25):.2f}, {t.quantile(.75):.2f}) sign {100 * (np.sign(t) == np.sign(L))[L.abs() > .05].mean():.0f}%"
print("\nd ln q / d ln x, median (quartiles), sign agreement with the LUT\n", pd.DataFrame(o).T.to_string())
