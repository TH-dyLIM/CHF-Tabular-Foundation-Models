"""Phase 4c: same cross-fitted tuning as run_tune.py for the missing baselines: XGBoost without LUT, MLP without LUT, MLP+LUT."""
import json, sys, warnings
import numpy as np, optuna, xgboost as xg
from sklearn.model_selection import GroupKFold
from common import DF, features
from mlp import fit_predict
warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
src = DF.source.values; ly = np.log(DF.CHF.values); H = json.load(open("results/phase3_tune/xgb.json"))["half"]; half = np.array([H[s] for s in src]); N = dict(xgb_nolut=60, mlp_nolut=40, mlp_lut=40)
KIND = dict(xgb_nolut=["none", "Bow"], mlp_nolut=["none", "Bow"], mlp_lut=["LUT", "LUT+Bow", "LUT+phys", "LUT+Bow+phys"]); FE = {k: features(DF, k) for v in KIND.values() for k in v}; out = {}
if len(sys.argv) > 1: N = {k: int(sys.argv[1]) for k in N}
from pathlib import Path
if len(sys.argv) == 1 and Path("results/phase3_tune/p4.json").exists(): out = json.load(open("results/phase3_tune/p4.json"))      # resume
for name in N:
    if name in out: continue
    res = {}
    for h in (0, 1):
        rows = np.flatnonzero(half == h); folds = []
        for f, (tr, te) in enumerate(GroupKFold(4).split(rows, groups=src[rows])):
            tr, te = rows[tr], rows[te]; r = np.random.default_rng(f); sh = np.concatenate([r.permutation(te[src[te] == s])[:20] for s in np.unique(src[te]) if (src[te] == s).sum() >= 60])
            folds.append((tr, sh, np.setdiff1d(te[np.isin(src[te], np.unique(src[sh]))], sh)))
        def obj(t):
            kind = t.suggest_categorical("kind", KIND[name]); X, o = FE[kind]; o = o if kind != "none" else 0 * o; y = ly - o; w = t.suggest_float("shot_w", 1, 200, log=True); Q = []
            if name.startswith("xgb"):
                p = dict(n_estimators=t.suggest_int("n_estimators", 200, 3000, log=True), learning_rate=t.suggest_float("learning_rate", .01, .2, log=True), max_depth=t.suggest_int("max_depth", 3, 12), min_child_weight=t.suggest_float("min_child_weight", .5, 50, log=True),
                         subsample=t.suggest_float("subsample", .5, 1), colsample_bytree=t.suggest_float("colsample_bytree", .4, 1), reg_lambda=t.suggest_float("reg_lambda", .1, 50, log=True))
                for tr, sh, te in folds: i = np.r_[tr, sh]; Q.append(xg.XGBRegressor(**p, device="cuda", random_state=0).fit(X[i], y[i], sample_weight=np.r_[np.ones(len(tr)), np.full(len(sh), w)]).predict(X[te]))
            else:
                p = dict(width=t.suggest_categorical("width", [64, 128, 256, 512]), depth=t.suggest_int("depth", 2, 5), lr=t.suggest_float("lr", 3e-4, 1e-2, log=True), wd=t.suggest_float("wd", 1e-6, 1e-1, log=True), drop=t.suggest_float("drop", 0, .2), epochs=t.suggest_int("epochs", 50, 200, log=True), bs=t.suggest_categorical("bs", [1024, 2048]))
                W = np.zeros((4, len(rows)), np.float32)
                for j, (tr, sh, te) in enumerate(folds): W[j, np.searchsorted(rows, tr)] = 1; W[j, np.searchsorted(rows, sh)] = w
                P = fit_predict(X[rows], y[rows], W, X[rows], **p); Q = [P[j][np.searchsorted(rows, te)] for j, (_, _, te) in enumerate(folds)]
            E = []
            for (tr, sh, te), q in zip(folds, Q): e = np.nan_to_num((q - y[te]) ** 2, nan=9.); E += [np.sqrt(e[src[te] == s].mean()) for s in np.unique(src[te])]
            return float(np.mean(E))
        st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(obj, n_trials=N[name], callbacks=[lambda s, t: print(name, h, t.number, round(t.value, 4), "best", round(s.best_value, 4), f"{t.duration.seconds}s", flush=True)])
        res[str(1 - h)] = dict(params=st.best_params, value=st.best_value); print(res, flush=True)
    out[name] = res; json.dump(out, open("results/phase3_tune/p4.json" if len(sys.argv) == 1 else "results/phase3_tune/p4_smoke.json", "w"), indent=1)
