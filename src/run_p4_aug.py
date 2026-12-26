"""Phase 4e: more augmentation seeds. (1) leave-one-source-out k=0 for TabICL(+LUT)+trunc, draws 1-4 for all sources and 1-9 for sources with x_in>0;
(2) withheld two-phase inlet, seeds 3-9 (sat, sub) incl. tuned XGB; (3) independent tube sources from the CHF-PT database."""
import json, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xg, physics as F, chf_lib as C
from common import DF, features
from run_validate import icl
warnings.filterwarnings("ignore"); out = Path("results/phase4_aug"); out.mkdir(parents=True, exist_ok=True); src = DF.source.values; ly = np.log(DF.CHF.values); part = sys.argv[1]
if part == "loso":
    n = pd.Series(src).value_counts(); hot = DF[DF.x_in > 0].source.value_counts(); S = [s for s in n.index if n[s] >= 100]; S = sorted(S, key=lambda s: -hot.get(s, 0)); fe = {k: features(DF, k) for k in ("none", "LUT")}
    for s in S:
        for d in range(1, 10 if hot.get(s, 0) >= 5 else 5):
            fn = out / f"loso_{s}_{d}.parquet"
            if fn.exists(): continue
            tr, te = np.flatnonzero(src != s), np.flatnonzero(src == s); A = F.truncate(DF.iloc[tr], np.random.default_rng(d), .2); o = dict(idx=te)
            for k, (X, b) in fe.items(): Xa, ba = features(A, k); o[k] = np.exp(icl(np.r_[X[tr], Xa], np.r_[ly[tr] - b[tr], np.log(A.CHF.values) - ba].astype(np.float32), X[te])[0] + b[te])
            pd.DataFrame(o).to_parquet(fn); h = DF.x_in.values[te] > 0; print(s, d, {k: np.round(100 * np.sqrt(((o[k][h] / DF.CHF.values[te][h] - 1) ** 2).mean()), 1) for k in fe} if h.any() else "", flush=True)
if part == "unseen":
    src_code = open("src/run_unseen_xin.py", encoding="utf-8").read().split("def rec(")[0]; exec(src_code[src_code.index("def cut("):], globals())
    B = json.load(open("results/phase3_tune/xgb.json"))["best"]; CISE = ["ref07", "ref14", "ref26"]; te = DF[DF.x_in > 0]
    for split in ("unseen", "strict"):
        d0 = DF[(DF.x_in <= 0) & (~DF.source.isin(CISE) if split == "strict" else True)]
        for seed in range(10):
            fn = out / f"unseen_{split}_{seed}.parquet"
            if fn.exists(): continue
            o = dict(idx=te.index.values)
            for kind in ("none", "sat", "sub"):
                if kind == "none" and seed: continue
                d = d0 if kind == "none" else pd.concat([d0, cut(d0, seed, .2, kind)])
                for pr in ("none", "LUT"):
                    X, b = features(d, pr); Xt, bt = features(te, pr); o[f"TabICL|{pr}|{kind}"] = np.exp(icl(X, (np.log(d.CHF.values) - b).astype(np.float32), Xt)[0] + bt)
                for h, v in B.items():
                    p = {a: c for a, c in v["params"].items() if a != "shot_w"}; k = p.pop("kind"); X, b = features(d, k); Xt, bt = features(te, k)
                    o[f"XGBtuned{h}|{k}|{kind}"] = np.exp(xg.XGBRegressor(**p, device="cuda", random_state=seed).fit(X, np.log(d.CHF.values) - b).predict(Xt) + bt)
            R = pd.DataFrame(o); R.to_parquet(fn); print(split, seed, {c: round(100 * np.sqrt(((R[c].values / te.CHF.values - 1) ** 2).mean()), 1) for c in R if c != "idx"}, flush=True)
if part == "ext":
    import energy as E
    e = E.load(); e = e[e.source_dataset.isin(["Li_2026_Compiled", "Zhao_2020", "OECD_NEA_Phase2_Uniform"]) & e.lut.notna()]
    t = pd.DataFrame(dict(row_id=e.row_id, set=e.source_dataset, D=e.tube_Di_mm / 1e3, L=e.heated_length_m, P=e.P_kPa, G=e.G_kg_m2s, DHin=e.DH_in_kJ_kg, CHF=e.CHF_kW_m2)).reset_index(drop=True); t["x_in"] = -t.DHin / C.hfg(t.P); t["zero_inlet"] = t.DHin.abs() < .05
    def dup(a, b, same=False):
        from sklearn.neighbors import NearestNeighbors; L = lambda q: np.log(q[["D", "L", "P", "G"]].values); I = NearestNeighbors(radius=.02, metric="chebyshev").fit(L(b)).radius_neighbors(L(a), return_distance=False)
        return np.array([any((abs(b.DHin.values[i] - h) < 10) & (~same | (i < j))) for j, (i, h) in enumerate(zip(I, a.DHin.values))])
    t["dup_nrc"] = dup(t, DF); t["dup_self"] = dup(t, t, True); t.to_parquet(out / "ext_rows.parquet"); print(t.groupby("set")[["zero_inlet", "dup_nrc", "dup_self"]].sum(), len(t)); o = dict(row_id=t.row_id.values, LUT=C.lut_hbm(t.D, t.L, t.P, t.G, t.x_in), Bowring=F.bowring(t.D, t.L, t.P, t.G, t.DHin))
    A = F.truncate(DF, np.random.default_rng(0), .2)
    for nm, dd in (("", DF), ("+trunc", pd.concat([DF, A]))):
        for pr in ("none", "LUT"): X, b = features(dd, pr); Xt, bt = features(t, pr); o[f"TabICL {pr}{nm}"] = np.exp(icl(X, (np.log(dd.CHF.values) - b).astype(np.float32), Xt)[0] + bt)
    from mlp import fit_predict
    J = json.load(open("results/phase3_tune/p4.json")); J["xgb_lut"] = json.load(open("results/phase3_tune/xgb.json"))["best"]
    for name, v in J.items():
        q = []
        for h in v:
            p = {a: c for a, c in v[h]["params"].items() if a != "shot_w"}; k = p.pop("kind"); X, b = features(DF, k); Xt, bt = features(t, k); y = ly - b
            q.append((xg.XGBRegressor(**p, device="cuda", random_state=0).fit(X, y).predict(Xt) if name.startswith("xgb") else fit_predict(X, y, np.ones((1, len(X))), Xt, **p)[0]) + bt)
        o[name + " h0"], o[name + " h1"] = np.exp(q[0]), np.exp(q[1])
    R = pd.DataFrame(o); R.to_parquet(out / "ext_pred.parquet"); m = ~(t.zero_inlet | t.dup_nrc | t.dup_self).values; print(m.sum())
    for g, i in [("all", m)] + [(s, m & (t.set == s).values) for s in t.set.unique()]: print(g, i.sum(), {c: round(100 * np.sqrt(((R[c].values[i] / t.CHF.values[i] - 1) ** 2).mean()), 1) for c in R if c != "row_id"})
