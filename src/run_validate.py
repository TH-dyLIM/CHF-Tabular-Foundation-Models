"""Phase 3d: repeated leave-one-source-out few-shot validation.
Per draw: half of the held-out source = shot pool, other half = test (never used for anything else).  Shots are nested in k.
Point predictions for every method, 9 predictive quantiles for the TabICL methods.  Resumable per (draw, source)."""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import physics as F
from common import DF, features
warnings.filterwarnings("ignore")
KS = [0, 5, 20, 50]; AL = [.025, .05, .1, .25, .5, .75, .9, .95, .975]
src = DF.source.values; ly = np.log(DF.CHF.values)


def icl(X, y, Xt, ckpt=None):
    from tabicl import TabICLRegressor
    kw = dict(model_path=ckpt, allow_auto_download=False) if ckpt else {}
    r = TabICLRegressor(random_state=0, device="cuda", **kw).fit(X, y).predict(Xt, output_type=["mean", "quantiles"], alphas=AL)
    return r["mean"], r["quantiles"]


def gp(X, r, Xt, mu, sd):
    """GP on the k shots only: LUT residual, global standardisation."""
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as K
    k = K(.01, (1e-4, 1)) * RBF(1., (.1, 20)) + K(.01, (1e-4, 1)) + WhiteKernel(.002, (1e-5, .1))
    return GP(k, n_restarts_optimizer=2, random_state=0).fit((X - mu) / sd, r).predict((Xt - mu) / sd)


def coverage_order(X, pool, first, n):
    """greedy maximin design in standardised input space"""
    Z = (X[pool] - X[pool].mean(0)) / (X[pool].std(0) + 1e-6); s = [first]; d = ((Z - Z[first]) ** 2).sum(1)
    while len(s) < min(n, len(pool)):
        j = int(d.argmax()); s.append(j); d = np.minimum(d, ((Z - Z[j]) ** 2).sum(1))
    return pool[s]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", default="0,1,2,3,4"); ap.add_argument("--out", default="results/phase3_validate")
    ap.add_argument("--best", default="LUT"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--mode", default="main"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sz = pd.Series(src).value_counts(); S = [s for s in sz.index if sz[s] >= 100]; S = S[-a.limit:] if a.limit else S
    FE = {k: features(DF, k) for k in {"none", "Bow", "LUT", "LUT+Bow", "LUT+phys", "LUT+Bow+phys", a.best}}
    lut = FE["LUT"][1]; T = json.load(open("results/phase3_tune/xgb.json")); gmu, gsd = FE["none"][0].mean(0), FE["none"][0].std(0)
    ftfold = {}
    if a.mode == "ft":
        from sklearn.model_selection import GroupKFold
        for f, (_, te) in enumerate(GroupKFold(5).split(src, groups=src)): ftfold.update({s: f for s in np.unique(src[te])})
    for d in map(int, a.draws.split(",")):
        for s in S:
            fn = out / f"{a.mode}_d{d}_{s}.parquet"
            if fn.exists(): continue
            t0 = time.time(); rng = np.random.default_rng([d, int(s[3:])]); idx = rng.permutation(np.flatnonzero(src == s)); h = len(idx) // 2
            pool, te = idx[:h], np.sort(idx[h:]); oth = np.flatnonzero(src != s); R = []

            def add(m, k, p, o, q=None):
                r = pd.DataFrame(dict(source=s, draw=d, k=k, model=m, idx=te, pred=np.exp(p + o).astype(np.float32)))
                if q is not None:
                    for j, al in enumerate(AL): r[f"q{al}"] = np.exp(q[:, j] + o).astype(np.float32)
                R.append(r)

            def run(m, kind, k, sh, extra=None, ckpt=None, ctx=oth):
                X, o = FE[kind]; tr = np.r_[ctx, sh].astype(int); Xc, yc = X[tr], ly[tr] - o[tr]
                if extra is not None:
                    Xe, oe = extra[kind]; Xc, yc = np.r_[Xc, Xe], np.r_[yc, extra["y"] - oe]
                p, q = icl(Xc, yc.astype(np.float32), X[te], ckpt); add(m, k, p, o[te], q)
            if a.mode == "main":
                # k=0 does not depend on the draw: draw 0 predicts the whole source and later draws reuse it
                A = F.truncate(DF.iloc[oth], np.random.default_rng(d), .2); yA = np.log(A.CHF.values)
                bp = T["best"][str(T["half"][s])]["params"]; xk = {q: v for q, v in bp.items() if q not in ("kind", "shot_w")}
                ex = {q: features(A, q) for q in {"none", "LUT", bp["kind"]}}; ex["y"] = yA; r = ly - lut
                import xgboost as xg
                for k in KS:
                    sh = pool[:k]
                    add("LUT", k, 0 * te, lut[te]); add("LUT-cal", k, 0 * te + (r[sh].mean() if k else 0), lut[te])
                    add("LUT+GP(shots)", k, gp(FE["none"][0][sh], r[sh], FE["none"][0][te], gmu, gsd) if k else 0 * te, lut[te])
                    X, o = FE[bp["kind"]]; tr = np.r_[oth, sh].astype(int); Xe, oe = ex[bp["kind"]]; w = np.r_[np.ones(len(oth)), np.full(k, bp["shot_w"])]
                    mk = lambda: xg.XGBRegressor(**xk, device="cuda", random_state=d)
                    add("XGB+prior", k, mk().fit(X[tr], (ly - o)[tr], sample_weight=w).predict(X[te]), o[te])
                    add("XGB+prior+trunc", k, mk().fit(np.r_[X[tr], Xe], np.r_[(ly - o)[tr], yA - oe], sample_weight=np.r_[w, np.ones(len(A))]).predict(X[te]), o[te])
                    if k == 0 and d > 0: continue        # ICL k=0: taken from draw 0 predictions at analysis time
                    tk = te
                    if k == 0: te = np.sort(idx)          # whole source once
                    run("TabICL", "none", k, sh); run("TabICL+trunc", "none", k, sh, extra=ex)
                    run("TabICL+LUT", "LUT", k, sh); run("TabICL+LUT+trunc", "LUT", k, sh, extra=ex)
                    te = tk
                    if k >= 20: run("TabICL shots-only", "LUT", k, sh, ctx=np.array([], int))
            elif a.mode == "select":
                X, o = FE[a.best]; tr = oth
                _, q = icl(X[tr], (ly - o)[tr].astype(np.float32), X[pool]); unc = q[:, 7] - q[:, 1]
                cov = coverage_order(FE["none"][0], pool, 0, 20); xi = pool[np.argsort(-unc)]
                for k in (5, 20):
                    run("coverage", a.best, k, cov[:k]); run("uncertainty", a.best, k, xi[:k])
            elif a.mode == "ft":
                for k in (0, 20):
                    for m in ("lora", "full", "full-rand"): run(m, "LUT", k, pool[:k], ckpt=f"results/phase3_ft/{m}_f{ftfold[s]}.ckpt")
            pd.concat(R).to_parquet(fn); print(f"{a.mode} d{d} {s} n={len(idx)} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
