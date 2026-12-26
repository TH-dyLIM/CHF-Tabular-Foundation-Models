"""Transfer tests with more models, on exactly the divisions of run_p4_energy.py.   usage: <model> family|loso5
family: seven geometry families held out, target points returned in steps; context = all other geometries + 3000 tube rows + target points (as 'TabICL zuber sub')
loso5 : each of the five water-tube data sets held out, full context, target form chosen on the validation partition of the main benchmark"""
import sys, json, time, warnings
import numpy as np, pandas as pd, energy as E
warnings.filterwarnings("ignore"); name, mode = sys.argv[1:3]; out = E.R / "results" / "bench_transfer"; out.mkdir(exist_ok=True); d = E.load()
CONV = name in ("XGBoost", "CatBoost", "ExtraTrees", "LightGBM", "RandomForest", "GP", "RealMLP", "TabM")
h30 = E.R / "results" / "bench_hpo30" / f"tune_{name}.json"; P = json.load(open(h30 if h30.exists() else E.R / "results" / "bench_all" / f"tune_{name}.json"))["params"]   # settings of the main benchmark (30 distinct trials for networks and GP)
if name == "RealMLP" and "n_hidden_layers" in P: P["hidden_sizes"] = "rectangular"
if CONV: import run_bench_all as BA
else: import run_bench_fm as BF
def fit(tr, te, s, zuber=True, va=None):
    """va: rows for early stopping of the networks; never contains the withheld source or geometry"""
    if not CONV: return BF.predict(name, tr, te, "zuber" if zuber else P["form"], s)
    nv = 0 if va is None else len(va); q = pd.concat([tr] + ([va] if nv else []) + [te]).reset_index(drop=True); BA.d = q; BA.XA = {a: E.X(q, bool(a)) for a in (0, 1)}; a, b = q.iloc[:len(tr)], q.iloc[len(tr):]; BA.va = b.iloc[:nv]
    return np.exp(BA.M[name][1]({**P, "r": 1} if zuber else P, a, b, s))[nv:]
if mode == "loso5":
    w = d[(d.geometry_type == "tube") & (d.split != "train")]
    for src in w.source_dataset.unique():
        fn = out / f"loso5_{name}_{src}.parquet"
        if fn.exists(): continue
        tr, te = d[(d.split == "train") & (d.source_dataset != src)], w[w.source_dataset == src]; va = d[(d.split == "val") & (d.source_dataset != src)] if name in ("RealMLP", "TabM") else None; p = fit(tr, te, 0, False, va); pd.DataFrame(dict(row_id=te.row_id.values, pred=p)).to_parquet(fn); print(name, src, round(E.ape(te, p).mean(), 1), flush=True)
else:
    key = ["fluid", "geometry_type", "P_kPa", "G_kg_m2s", "DH_in_kJ_kg", "char_length_m", "fin_width_um", "fin_height_um", "fin_spacing_um", "surface_material"]
    assert name not in ("RealMLP", "TabM"), "family test needs an early-stopping split for networks"
    for s in range(5):
        for f, gs in E.FAM.items():
            fn = out / f"family_{name}_{f}_s{s}.parquet"
            if fn.exists(): continue
            t0 = time.time(); F, B = d[d.geometry_type.isin(gs)], d[~d.geometry_type.isin(gs)]; r = np.random.default_rng([s, len(F)])
            g = F.groupby([F[c].map(lambda x: f"{x:.5g}" if isinstance(x, float) else str(x)) for c in key]).ngroup().values
            od = r.permutation(np.unique(g)); cum = np.cumsum([np.sum(g == u) for u in od]); nt = max(1, int(np.argmin(abs(cum - .4 * len(F)))) + 1); T = np.isin(g, od[:nt]); te, pool = F[T], F[~T].iloc[r.permutation((~T).sum())]; tube = B[B.geometry_type == "tube"]; sub = pd.concat([B[B.geometry_type != "tube"], tube.iloc[r.choice(len(tube), 3000, replace=False)]]); R = []
            ref = pd.read_parquet(E.R / "results" / "phase4_energy" / f"family_{f}_s{s}.parquet"); assert set(ref.row_id) == set(te.row_id), "test division differs from run_p4_energy"
            for q in (0, .1, .2, .3, .4, .6):
                k = min(len(pool), round(q * len(F))) if q < .6 else len(pool); p = fit(pd.concat([sub, pool[:k]]), te, s); R.append(pd.DataFrame(dict(row_id=te.row_id.values, k=k, frac=q, model=name, pred=p)))
            R = pd.concat(R); R.to_parquet(fn); y = te.set_index("row_id").CHF_kW_m2; print(name, f, s, (100 * abs(R.pred.values / y.loc[R.row_id].values - 1)).reshape(6, -1).mean(1).round(1), f"{time.time()-t0:.0f}s", flush=True)
