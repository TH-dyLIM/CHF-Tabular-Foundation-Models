"""Phase 1: baselines vs tabular foundation models (in-context), random vs leave-source-out,
stratified by inlet quality.  Usage:
  python src/run_phase1.py --data data/raw_nrc/<file>      (real NRC data)
  python src/run_phase1.py --synthetic                      (pipeline smoke test only)
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
import chf_lib as C

warnings.filterwarnings("ignore")
FORMS = {  # leakage-safe feature sets: never inlet enthalpy and outlet quality together
    "inlet": ["D", "L", "P", "G", "DHin"],
    "local": ["D", "L", "P", "G", "X"],
}


def feats(df, form):
    X = df[FORMS[form]].copy()
    for c in ("D", "L", "P", "G"):
        X[c] = np.log(X[c])
    return X.values.astype(np.float32)


# ------------------------------------------------------------------ models (target: log CHF)
def m_xgb(Xtr, ytr, Xte, seed):
    import xgboost as xgb
    m = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=8, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=2, device="cuda", random_state=seed)
    return m.fit(Xtr, ytr).predict(Xte)


def m_mlp(Xtr, ytr, Xte, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda"
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ym, ys = ytr.mean(), ytr.std()
    X = torch.tensor((Xtr - mu) / sd, device=dev); y = torch.tensor((ytr - ym) / ys, device=dev, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
    epochs = 300
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(X) // 256 + 1))
    for _ in range(epochs):
        for idx in torch.randperm(len(X), device=dev).split(256):
            opt.zero_grad(); loss = nn.functional.mse_loss(net(X[idx]).squeeze(-1), y[idx]); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return net(torch.tensor((Xte - mu) / sd, device=dev)).squeeze(-1).cpu().numpy() * ys + ym


def m_tabicl(Xtr, ytr, Xte, seed):
    from tabicl import TabICLRegressor
    return TabICLRegressor(random_state=seed, device="cuda").fit(Xtr, ytr).predict(Xte)


def m_tabpfn(Xtr, ytr, Xte, seed, cap=10000):
    from tabpfn import TabPFNRegressor
    if len(Xtr) > cap:  # documented context cap: subsample
        i = np.random.default_rng(seed).choice(len(Xtr), cap, replace=False); Xtr, ytr = Xtr[i], ytr[i]
    return TabPFNRegressor(random_state=seed, device="cuda", ignore_pretraining_limits=True).fit(Xtr, ytr).predict(Xte)


MODELS = {"XGBoost": m_xgb, "MLP": m_mlp, "TabICLv2": m_tabicl, "TabPFN": m_tabpfn}


def lut_pred(df, form):
    return C.lut_hbm(df.D, df.L, df.P, df.G, df.x_in) if form == "inlet" else C.lut_dsm(df.D, df.P, df.G, df.X)


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--models", default="XGBoost,MLP,TabICLv2,TabPFN")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--hybrid", action="store_true", help="also fit ML on log(CHF/LUT) residual")
    a = ap.parse_args()
    df = C.make_synthetic() if a.synthetic else (pd.read_csv(a.data) if a.data.endswith('chf_tube_nrc.csv') else C.load_nrc(Path(a.data)))
    df = df[(df.CHF > 0) & (df.G > 0) & (df.D > 0) & (df.L > 0)].reset_index(drop=True)
    out = Path(a.out + ("_SMOKE" if a.synthetic else "")); out.mkdir(parents=True, exist_ok=True)
    print(f"n={len(df)}  sources={df.source.nunique()}  x_in>0: {(df.x_in > 0).sum()}")
    y = np.log(df.CHF.values).astype(np.float32)
    groups = df.source.astype("category").cat.codes.values
    splits = {"random": list(KFold(a.folds, shuffle=True, random_state=0).split(df)),
              "source-out": list(GroupKFold(a.folds).split(df, groups=groups))}
    preds = {}  # (split, form, model) -> out-of-fold prediction of CHF
    for form in FORMS:
        X = feats(df, form); base = np.log(np.maximum(lut_pred(df, form), 1e-3)).astype(np.float32)
        for sname, folds in splits.items():
            preds[(sname, form, "LUT-2006")] = np.exp(base)
            variants = [(n, False) for n in a.models.split(",")] + ([(n, True) for n in a.models.split(",")] if a.hybrid else [])
            for name, hyb in variants:
                oof = np.full(len(df), np.nan); t0 = time.time()
                try:
                    for k, (tr, te) in enumerate(folds):
                        tgt = y - base if hyb else y
                        Xk = np.column_stack([X, base]) if hyb else X
                        p = MODELS[name](Xk[tr], tgt[tr], Xk[te], seed=k)
                        oof[te] = np.exp(p + (base[te] if hyb else 0))
                except Exception as e:  # e.g. gated weights; report and continue
                    print(f"  !! {name} failed: {type(e).__name__}: {str(e)[:200]}"); continue
                key = name + ("+LUT" if hyb else "")
                preds[(sname, form, key)] = oof
                print(f"  {sname:10s} {form:5s} {key:14s} rRMSE={C.metrics(df.CHF, oof)['rRMSE']:.2f}%  ({time.time() - t0:.0f}s)")
    rows = []
    for (sname, form, model), p in preds.items():
        for st, fn in C.STRATA.items():
            m = fn(df)
            rows.append(dict(split=sname, form=form, model=model, stratum=st, **C.metrics(df.CHF[m], p[m])))
    res = pd.DataFrame(rows); res.to_csv(out / "metrics.csv", index=False)
    pd.concat([df, pd.DataFrame({f"{s}|{f}|{m}": p for (s, f, m), p in preds.items()})], axis=1).to_csv(out / "oof_predictions.csv", index=False)
    # where do the x_in>0 points come from?
    src = df.groupby("source").agg(n=("CHF", "size"), n_xin_pos=("x_in", lambda s: int((s > 0).sum())),
                                   LD_min=("LD", "min"), LD_max=("LD", "max")).sort_values("n_xin_pos", ascending=False)
    src.to_csv(out / "sources.csv")
    pd.set_option("display.width", 250)
    for st in ("all", "x_in<=0", "x_in>0"):
        t = res[res.stratum == st].pivot_table(index=["form", "model"], columns="split", values=["rRMSE", "MAPE", "F25", "max"]).round(2)
        print(f"\n=== stratum: {st}  (n={int(res[res.stratum == st].n.iloc[0])})\n{t}")
    print("\nSources holding x_in>0 points:\n", src[src.n_xin_pos > 0].head(15))
    json.dump(dict(n=len(df), synthetic=a.synthetic), open(out / "run.json", "w"))


if __name__ == "__main__":
    main()
