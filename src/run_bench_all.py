"""All models on the CHF-PT partitions (22,600 train; val+cal+test held out).  One file per model and seed: results/bench_all/<name>_s<seed>.parquet
stage 'tune' : 30 TPE trials per model on validation macro-MAPE (the budget and objective of Zhou et al.), incl. the target form: ln CHF or Zuber residual
stage 'fit'  : five seeds with the chosen settings
Input table is the same for every model (numeric columns with the paper's transforms, categoricals); models that need it get imputation + scaling + one-hot."""
import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, energy as E
warnings.filterwarnings("ignore"); out = E.R / "results" / "bench_all"; out.mkdir(parents=True, exist_ok=True); d = E.load().reset_index(drop=True)
tr, va, te = (d[d.split == "train"], d[d.split == "val"], d[d.split != "train"]); Y = lambda a, r: a.y.values - r * a._log_anchor.values
XA = {a: E.X(d, bool(a)) for a in (0, 1)}
def table(i, a): return XA[a].loc[i.index]
def dense(a, b, anc):                                    # median imputation + missing flags + scaling + one-hot, fitted on the training rows
    A, B = table(a, anc), table(b, anc); num = [c for c in A if pd.api.types.is_numeric_dtype(A[c]) and A[c].nunique() > 1]; cat = [c for c in A if c not in A.select_dtypes("number")]; m = A[num].median(); o = []
    mu, sd = A[num].fillna(m).mean(), A[num].fillna(m).std() + 1e-9; miss = [c for c in num if A[c].isna().any()]; lv = {c: sorted(A[c].unique()) for c in cat}
    for Z in (A, B): o.append(np.column_stack([((Z[num].fillna(m) - mu) / sd).values, Z[miss].isna().values] + [(np.asarray(Z[c], object)[:, None] == np.asarray(lv[c], object)[None]).astype(np.float32) for c in cat]).astype(np.float32).clip(-10, 10))
    return o
def catframe(a, b, anc):
    q = pd.concat([table(a, anc), table(b, anc)]); 
    for c in q.columns: q[c] = q[c] if pd.api.types.is_numeric_dtype(q[c]) else q[c].astype("category")
    return q.iloc[:len(a)], q.iloc[len(a):]
# ---- model definitions: space(trial) -> dict ; fit(p, a, b, seed) -> prediction of ln CHF at b
def sk(cls, **fx):
    def f(p, a, b, s):
        A, B = dense(a, b, 1); q = {k: v for k, v in p.items() if k != "r"}; q.update(fx)
        if "random_state" in cls().get_params(): q["random_state"] = s
        return cls(**q).fit(A, Y(a, p["r"])).predict(B) + p["r"] * b._log_anchor.values
    return f
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV
def f_xgb(p, a, b, s):
    import xgboost as xg
    A, B = catframe(a, b, 1); q = {k: v for k, v in p.items() if k != "r"}; return xg.XGBRegressor(**q, device="cuda", enable_categorical=True, random_state=s).fit(A, Y(a, p["r"])).predict(B) + p["r"] * b._log_anchor.values
def f_lgb(p, a, b, s):
    import lightgbm as lg
    A, B = catframe(a, b, 1); q = {k: v for k, v in p.items() if k != "r"}; return lg.LGBMRegressor(**q, subsample_freq=1, random_state=s, n_jobs=8, verbose=-1).fit(A, Y(a, p["r"])).predict(B) + p["r"] * b._log_anchor.values
def f_cat(p, a, b, s):
    import catboost as cb
    A, B = (Z.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else c.astype(str)) for Z in catframe(a, b, 1)); q = {k: v for k, v in p.items() if k != "r"}; c = [k for k in A if not pd.api.types.is_numeric_dtype(A[k])]
    return cb.CatBoostRegressor(**q, cat_features=c, random_seed=s, verbose=0, thread_count=8, allow_writing_files=False).fit(A, Y(a, p["r"])).predict(B) + p["r"] * b._log_anchor.values
def f_gp(p, a, b, s):                                    # exact GP on a GPU: ARD Matern-5/2 (marginal likelihood on a 3000-row subset, then all rows)
    import torch; torch.manual_seed(s); A, B = (torch.tensor(z, dtype=torch.float64, device="cuda") for z in dense(a, b, 1)); y = torch.tensor(Y(a, p["r"]), device="cuda"); m = y.mean(); y = y - m; r = np.random.default_rng(s); i = r.choice(len(A), 3000, replace=False)
    w = torch.zeros(A.shape[1] + 2, dtype=torch.float64, device="cuda"); w[:-2] = np.log(p["ls"]); w[-2] = torch.log(y.std()); w[-1] = np.log(p["noise"]); w.requires_grad_()
    def K(u, v, w): D = torch.cdist(u * torch.exp(-w[:-2]), v * torch.exp(-w[:-2])) * 5 ** .5; return torch.exp(2 * w[-2]) * (1 + D + D * D / 3) * torch.exp(-D)
    opt = torch.optim.Adam([w], .05)
    for _ in range(150): opt.zero_grad(); L = torch.linalg.cholesky(K(A[i], A[i], w) + (torch.exp(2 * w[-1]) + 1e-6) * torch.eye(len(i), dtype=torch.float64, device="cuda")); z = torch.cholesky_solve(y[i, None], L); (.5 * (y[i, None] * z).sum() + torch.log(L.diagonal()).sum()).backward(); opt.step()
    with torch.no_grad():
        k = K(A, A, w); k.diagonal().add_(torch.exp(2 * w[-1]) + 1e-6); L = torch.linalg.cholesky_ex(k).L; del k; z = torch.cholesky_solve(y[:, None], L); del L; torch.cuda.empty_cache(); return torch.cat([(K(c, A, w) @ z)[:, 0] for c in B.split(1000)]).cpu().numpy() + float(m) + p["r"] * b._log_anchor.values
def ptk(name, **fx):                                     # deep tabular networks with the library's tuned defaults; ln CHF or Zuber residual chosen on validation
    def f(p, a, b, s):
        import pytabkit, torch; A, B = catframe(a, b, 1); A, B = A.copy(), B.copy()
        for c in A.columns:
            if pd.api.types.is_numeric_dtype(A[c]): m = A[c].median(); [Z.__setitem__(c, Z[c].fillna(0 if np.isnan(m) else m).astype(np.float32)) for Z in (A, B)]
        keep = [c for c in A if A[c].nunique() > 1]; m = getattr(pytabkit, name)(random_state=s, device="cuda", **fx, **{k: v for k, v in p.items() if k != "r"}); v = va.index.intersection(b.index); V = None
        X, y = A[keep], Y(a, p["r"]); vX, vy = B.loc[va.index, keep], Y(va, p["r"])     # early stopping on the validation part, as in Zhou et al.
        m.fit(X, y.astype(np.float32), vX, vy.astype(np.float32)); return m.predict(B[keep]).ravel() + p["r"] * b._log_anchor.values
    return f
R = lambda t: t.suggest_categorical("r", [0, 1])
tree = lambda t: dict(r=R(t), max_depth=t.suggest_int("max_depth", 4, 10), learning_rate=t.suggest_float("learning_rate", .01, .2, log=True), n_estimators=t.suggest_int("n_estimators", 300, 3000, log=True), subsample=t.suggest_float("subsample", .6, 1), colsample_bytree=t.suggest_float("colsample_bytree", .5, 1), reg_lambda=t.suggest_float("reg_lambda", 1e-2, 20, log=True))
forest = lambda t: dict(r=R(t), n_estimators=t.suggest_categorical("n_estimators", [300]), max_features=t.suggest_float("max_features", .15, 1), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 5))
M = dict(  # name: (space, fit, trials)
    Ridge=(lambda t: dict(r=R(t)), sk(RidgeCV, alphas=np.logspace(-4, 4, 17)), 2),
    kNN=(lambda t: dict(r=R(t), n_neighbors=t.suggest_int("n_neighbors", 1, 20), weights=t.suggest_categorical("weights", ["uniform", "distance"]), p=t.suggest_categorical("p", [1, 2])), sk(KNeighborsRegressor, n_jobs=8), 30),
    SVR=(lambda t: dict(r=R(t), C=t.suggest_float("C", .3, 300, log=True), gamma=t.suggest_float("gamma", 1e-3, .3, log=True), epsilon=t.suggest_float("epsilon", 1e-3, .1, log=True)), sk(SVR, cache_size=4000), 30),
    RandomForest=(forest, sk(RandomForestRegressor, n_jobs=8), 30), ExtraTrees=(forest, sk(ExtraTreesRegressor, n_jobs=8), 30),
    XGBoost=(tree, f_xgb, 30), LightGBM=(lambda t: {**tree(t), "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True)}, f_lgb, 30),
    CatBoost=(lambda t: dict(r=R(t), depth=t.suggest_int("depth", 4, 9), learning_rate=t.suggest_float("learning_rate", .02, .3, log=True), iterations=t.suggest_int("iterations", 500, 3000, log=True), l2_leaf_reg=t.suggest_float("l2_leaf_reg", .5, 20, log=True)), f_cat, 30),
    GP=(lambda t: dict(r=R(t), ls=t.suggest_float("ls", 1, 10, log=True), noise=t.suggest_float("noise", .01, .2, log=True)), f_gp, 6),
    MLP=(lambda t: dict(r=R(t)), ptk("MLP_RTDL_D_Regressor"), 2), ResNet=(lambda t: dict(r=R(t)), ptk("Resnet_RTDL_D_Regressor"), 2), RealMLP=(lambda t: dict(r=R(t)), ptk("RealMLP_TD_Regressor", n_cv=1, n_refit=0), 2),
    FTTransformer=(lambda t: dict(r=R(t)), ptk("FTT_D_Regressor"), 2), TabM=(lambda t: dict(r=R(t)), ptk("TabM_D_Regressor", n_cv=1, n_refit=0), 2))
def main(names):
    import optuna; optuna.logging.set_verbosity(optuna.logging.ERROR)
    for n in names:
        sp, fit, nt = M[n]; js = out / f"tune_{n}.json"; t0 = time.time()
        if not js.exists():
            def obj(t): p = sp(t); q = fit(p, tr, va, 0); v = E.macro(va, np.exp(q)).mean(); return v if np.isfinite(v) else 1e6
            st = optuna.create_study(direction="minimize", sampler=optuna.samplers.GridSampler(dict(r=[0, 1])) if nt == 2 else optuna.samplers.TPESampler(seed=42)); st.optimize(obj, nt); json.dump(dict(params=st.best_params, val_macro=st.best_value, trials=[(t.params, t.value) for t in st.trials], s=time.time() - t0), open(js, "w")); print(n, "tuned", round(st.best_value, 2), st.best_params, f"{time.time()-t0:.0f}s", flush=True)
        p = json.load(open(js))["params"]
        for s in range(1 if n in ("Ridge", "kNN", "SVR") else 5):
            fn = out / f"{n}_s{s}.parquet"
            if fn.exists(): continue
            t1 = time.time(); q = np.exp(fit(p, tr, te, s)); pd.DataFrame(dict(row_id=te.row_id.values, pred=q, sec=time.time() - t1)).to_parquet(fn); x = (te.split == "test").values; print(n, s, "test micro %.2f macro %.2f | held-out micro %.2f macro %.2f  %.0fs" % (E.ape(te[x], q[x]).mean(), E.macro(te[x], q[x]).mean(), E.ape(te, q).mean(), E.macro(te, q).mean(), time.time() - t1), flush=True)
if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        try: main([n])
        except Exception as e: import traceback; print("FAIL", n, traceback.format_exc()[-900:], flush=True)
