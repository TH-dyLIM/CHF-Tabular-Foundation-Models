"""Phase 4a: general tabular FM on the CHF-PT benchmark (Zhou et al. 2027).  modes: bench | loso5 | family.  Resumable per unit."""
import sys, warnings, time
import numpy as np, pandas as pd, energy as E
warnings.filterwarnings("ignore"); mode = sys.argv[1]; SEEDS = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2,3,4").split(",")]
out = E.R / "results" / "phase4_energy"; out.mkdir(parents=True, exist_ok=True); d = E.load(); KW = dict(batch_size=1)
V = {"raw": (False, False, 0), "zuber": (True, False, 1), "zuber+lut": (True, True, 1)}      # anchors as inputs, LUT as input, residual target

def save(fn, te, rows):
    p = pd.DataFrame(rows, index=te.row_id.values).rename_axis("row_id"); p.to_parquet(fn); print(fn.name, {c: (round(E.macro(te, p[c].values).mean(), 1), round(E.ape(te, p[c].values).mean(), 1)) for c in p if "@" not in c}, flush=True)

def tab(tr, te, v, seed, tag, o):
    a, l, r = V[v]; mu, q = E.icl(E.X(tr, a, l), tr.y - r * tr._log_anchor, E.X(te, a, l), seed, **KW); b = r * te._log_anchor.values
    o[tag] = np.exp(mu + b); o[tag + "@lo"], o[tag + "@md"], o[tag + "@hi"] = (np.exp(q[:, i] + b) for i in range(3))

def tree(tr, te, seed, tag, o, r=1):
    o[tag] = np.exp(E.xgb(E.X(tr, bool(r)), tr.y - tr._log_anchor, E.X(te, bool(r)), seed) + te._log_anchor.values) if r else E.xgb(E.X(tr, False), tr.CHF_kW_m2, E.X(te, False), seed)

if mode == "bench":
    tr, te = d[d.split == "train"], d[d.split != "train"]
    for s in SEEDS:
        fn = out / f"bench_s{s}.parquet"
        if fn.exists(): continue
        o = {}
        for v in V: tab(tr, te, v, s, f"TabICL {v}", o)
        tree(tr, te, s, "XGB", o, 0); tree(tr, te, s, "XGB-Zuber", o); save(fn, te, o)
if mode == "loso5":
    w = d[(d.geometry_type == "tube") & (d.split != "train")]
    for s in SEEDS:
        for src in w.source_dataset.unique():
            fn = out / f"loso5_{src}_s{s}.parquet"
            if fn.exists(): continue
            tr, te, o = d[(d.split == "train") & (d.source_dataset != src)], w[w.source_dataset == src], {}
            for v in V: tab(tr, te, v, s, f"TabICL {v}", o)
            tree(tr, te, s, "XGB-Zuber", o); save(fn, te, o)
if mode == "family":
    key = ["fluid", "geometry_type", "P_kPa", "G_kg_m2s", "DH_in_kJ_kg", "char_length_m", "fin_width_um", "fin_height_um", "fin_spacing_um", "surface_material"]
    for s in SEEDS:
        for f, gs in E.FAM.items():
            fn = out / f"family_{f}_s{s}.parquet"
            if fn.exists(): continue
            t0 = time.time(); F, B = d[d.geometry_type.isin(gs)], d[~d.geometry_type.isin(gs)]; r = np.random.default_rng([s, len(F)])
            g = F.groupby([F[c].map(lambda x: f"{x:.5g}" if isinstance(x, float) else str(x)) for c in key]).ngroup().values
            od = r.permutation(np.unique(g)); cum = np.cumsum([np.sum(g == u) for u in od]); nt = max(1, int(np.argmin(abs(cum - .4 * len(F)))) + 1)
            T = np.isin(g, od[:nt]); te, pool = F[T], F[~T].iloc[r.permutation((~T).sum())]; R = []
            tube = B[B.geometry_type == "tube"]; sub = pd.concat([B[B.geometry_type != "tube"], tube.iloc[r.choice(len(tube), 3000, replace=False)]])
            def add(m, k, p): R.append(pd.DataFrame(dict(row_id=te.row_id.values, k=k, frac=q, model=m, pred=np.asarray(p, float))))
            def fit(ctx, v, te=te): o = {}; tab(ctx, te, v, s, "p", o); return o["p"]
            for q in (0, .1, .2, .3, .4, .5, .6):
                k = min(len(pool), round(q * len(F))) if q < .6 else len(pool); sh = pool[:k]
                add("Zuber", k, np.exp(te._log_anchor))
                for v in ("raw", "zuber"): add(f"TabICL {v} full", k, fit(pd.concat([B, sh]), v))
                add("TabICL zuber sub", k, a := fit(pd.concat([sub, sh]), "zuber")); sel = a
                if k >= 5:
                    b = fit(sh, "zuber"); add("TabICL zuber shots", k, b)
                    if k >= 10:                                   # context chosen by 3-fold CV on the shots only
                        c = np.arange(k) % 3; e = np.zeros(2)
                        for j in range(3):
                            i, v = sh[c != j], sh[c == j]; e += [E.ape(v, fit(pd.concat([sub, i]), "zuber", v)).sum(), E.ape(v, fit(i, "zuber", v)).sum()]
                        sel = [a, b][int(e.argmin())]
                add("TabICL zuber CV", k, sel)
                for m, rr in (("XGB", 0), ("XGB-Zuber", 1)): o = {}; tree(pd.concat([B, sh]), te, s, "p", o, rr); add(m, k, o["p"])
            R = pd.concat(R); R.to_parquet(fn); y = te.set_index("row_id").CHF_kW_m2
            R["ape"] = 100 * abs(R.pred.values / y.loc[R.row_id].values - 1); print(f, s, len(te), f"{time.time()-t0:.0f}s"); print(R.groupby(["model", "k"]).ape.mean().unstack().round(1).to_string(), flush=True)
