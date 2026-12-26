"""Phase 3b: cross-fitted tuning of XGBoost+prior for the few-shot protocol.
Sources are split in two halves; parameters used on half A are tuned on half B only, so no evaluated source influences its own
hyper-parameters.  Tuning objective: mean over held-out sources of per-source log-RMSE with 20 shots."""
import json, sys, warnings
from pathlib import Path
import numpy as np, optuna, xgboost as xg
from sklearn.model_selection import GroupKFold
from common import DF, features
warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
out = Path("results/phase3_tune"); out.mkdir(parents=True, exist_ok=True)
src = DF.source.values; ly = np.log(DF.CHF.values)
names = np.array(sorted(np.unique(src))); half = np.random.default_rng(0).permutation(len(names)) % 2
FE = {k: features(DF, k) for k in ("LUT", "LUT+Bow", "LUT+phys", "LUT+Bow+phys")}
res = {}
for h in (0, 1):                      # tune on half h -> used for the sources in half 1-h
    rows = np.flatnonzero(np.isin(src, names[half == h])); folds = []
    for f, (tr, te) in enumerate(GroupKFold(4).split(rows, groups=src[rows])):
        tr, te = rows[tr], rows[te]; r = np.random.default_rng(f); sh = []
        for s in np.unique(src[te]):
            i = r.permutation(te[src[te] == s])
            if len(i) >= 60: sh.append(i[:20])
        sh = np.concatenate(sh); folds.append((tr, sh, np.setdiff1d(te[np.isin(src[te], np.unique(src[sh]))], sh)))

    def obj(t):
        kind = t.suggest_categorical("kind", list(FE)); X, o = FE[kind]; y = ly - o
        w = t.suggest_float("shot_w", 1, 200, log=True); E = []
        p = dict(n_estimators=t.suggest_int("n_estimators", 200, 3000, log=True), learning_rate=t.suggest_float("learning_rate", .01, .2, log=True),
                 max_depth=t.suggest_int("max_depth", 3, 12), min_child_weight=t.suggest_float("min_child_weight", .5, 50, log=True),
                 subsample=t.suggest_float("subsample", .5, 1), colsample_bytree=t.suggest_float("colsample_bytree", .4, 1),
                 reg_lambda=t.suggest_float("reg_lambda", .1, 50, log=True))
        for tr, sh, te in folds:
            q = xg.XGBRegressor(**p, device="cuda", random_state=0).fit(X[np.r_[tr, sh]], y[np.r_[tr, sh]], sample_weight=np.r_[np.ones(len(tr)), np.full(len(sh), w)]).predict(X[te])
            e = (q - y[te]) ** 2; E += [np.sqrt(e[src[te] == s].mean()) for s in np.unique(src[te])]
        return float(np.mean(E))
    st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    st.enqueue_trial(dict(kind="LUT", shot_w=20, n_estimators=1500, learning_rate=.03, max_depth=8, min_child_weight=2, subsample=.8, colsample_bytree=.8, reg_lambda=1.))
    st.optimize(obj, n_trials=N, callbacks=[lambda s, t: print(h, t.number, round(t.value, 4), "best", round(s.best_value, 4), flush=True)])
    res[str(1 - h)] = dict(params=st.best_params, value=st.best_value, untuned=st.trials[0].value); print(res[str(1 - h)], flush=True)
json.dump(dict(half={n: int(v) for n, v in zip(names, half)}, best=res), open(out / "xgb.json", "w"), indent=1)
