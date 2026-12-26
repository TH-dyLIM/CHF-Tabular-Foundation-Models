"""Phase 4b: retrain CHF-PT with its released code and settings.  modes: trunc (withheld two-phase inlet, +/- truncation) | family0 (zero-shot)."""
import sys, copy, time
import numpy as np, pandas as pd, torch, energy as E, physics as F, chf_lib as C
from iapws import IAPWS97
import importlib.util
_s = importlib.util.spec_from_file_location("chfpt_physics", E.REL / "demo" / "physics.py"); RP = importlib.util.module_from_spec(_s); sys.modules["chfpt_physics"] = RP; _s.loader.exec_module(RP)

def t_liq(p_kpa, h):
    sat = IAPWS97(P=p_kpa / 1e3, x=0).T - .01; lo, hi = 273.2, sat          # bisection; enthalpy of the liquid rises with T
    for _ in range(40):
        m = (lo + hi) / 2; lo, hi = (m, hi) if IAPWS97(P=p_kpa / 1e3, T=m).h < h else (lo, m)
    return m - 273.15

torch.cuda.set_per_process_memory_fraction(.4); T = E.T; T.predict_batched.__defaults__ = (("mu",), 512); mode = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(",")]; out = E.R / "results" / "phase4_chfpt"; out.mkdir(parents=True, exist_ok=True); d = E.load()

def cut(tr, kind, frac, seed):
    """truncate water-tube rows and recompute every length- and inlet-dependent input"""
    t = tr[(tr.geometry_type == "tube") & tr.heated_length_m.notna() & (tr.G_kg_m2s > 0) & (tr.source_dataset != "OECD_NEA_Phase2_NonUniform")]
    r = np.random.default_rng(seed); D, L = t.tube_Di_mm.values / 1e3, t.heated_length_m.values; x = -t.DH_norm.values; c = 4 * t.CHF_kW_m2.values / (t.G_kg_m2s.values * D * t.P_hfg.values)
    z0 = np.maximum(-x / c, 0) if kind == "sat" else np.zeros(len(t)); z1 = L - 20 * D
    if kind == "sub": z1 = np.minimum(z1, -x / c)
    ok = np.flatnonzero(z1 > z0); p = r.choice(ok, min(int(frac * len(tr)), len(ok)), replace=False); z = z0[p] + r.random(len(p)) * (z1 - z0)[p]
    return derive(t.iloc[p].copy(), L[p] - z, x[p] + c[p] * z)

def derive(a, L, x):
    a["heated_length_m"] = L; a["L_over_D"] = L / a.char_length_m; a["DH_norm"] = -x; a["DH_in_kJ_kg"] = -x * a.P_hfg; a["DT_sub_K"] = a.DH_in_kJ_kg / a.P_cp_l
    a["T_in_C"] = [IAPWS97(P=p / 1e3, x=0).T - 273.15 if q >= 0 else t_liq(p, max(IAPWS97(P=p / 1e3, x=0).h - h, 1.)) for p, q, h in zip(a.P_kPa.clip(upper=22000), x, a.DH_in_kJ_kg)]
    b = [RP.bowring_kW_m2(p, g, D / 1e3, l, h) for p, g, D, l, h in zip(a.P_kPa, a.G_kg_m2s, a.tube_Di_mm, L, a.DH_in_kJ_kg)]; a["anchor_bowring_kW_m2"] = np.array([np.nan if v is None else v for v in b]); return a

def fit(tr, va, te, seed, drop=()):
    fr = {k: v.drop(columns=list(drop)).reset_index(drop=True) for k, v in dict(train=tr, val=va, test=te).items()}
    cfg = copy.deepcopy(T.DEFAULT_CFG); cfg["loss_mode"] = "composite"; pp = T.Preprocessor().fit(fr["train"], 300, 6.); T.set_seed(seed); m = T.build_model(cfg, pp); dev = torch.device("cuda")
    r = T.fit_neural(m, "chfpt", cfg, pp, fr, dev, verbose=False); p = T.reconstruct_chf(T.predict_batched(m, "chfpt", T.make_tensors(pp, fr["test"], dev))["mu"], fr["test"]); return p, r

if __name__ == "__main__" and mode == "check":
    t = d[(d.source_dataset == "NRC_Groeneveld_2006")].dropna(subset=["heated_length_m"]).sample(500, random_state=0); a = derive(t.copy(), t.heated_length_m.values, -t.DH_norm.values)
    for c in ("L_over_D", "DT_sub_K", "T_in_C", "anchor_bowring_kW_m2"): print(c, "max rel diff", (a[c] / t[c] - 1).abs().quantile([.5, .99, 1]).values, "nan mismatch", (a[c].isna() != t[c].isna()).sum())
if __name__ == "__main__" and mode == "trunc":
    hot = d.DH_norm < -1e-6; te = d[hot]; ho = d[~hot & (d.split == "test")]
    for s in SEEDS:
        for kind in ("none", "sat", "sub"):
            fn = out / f"trunc_{kind}_s{s}.parquet"
            if fn.exists(): continue
            t0 = time.time(); tr = d[~hot & (d.split == "train")]; va = d[~hot & (d.split == "val")]
            if kind != "none": tr = pd.concat([tr, cut(tr, kind, .2, s)])
            tt = pd.concat([te, ho]); p, r = fit(tr, va, tt, s); pd.DataFrame(dict(row_id=tt.row_id.values, pred=p, hot=np.r_[np.ones(len(te), bool), np.zeros(len(ho), bool)])).to_parquet(fn)
            e = p / tt.CHF_kW_m2.values - 1; n = len(te); print(kind, s, len(tr), "x_in>0 rRMSE", round(100 * np.sqrt((e[:n] ** 2).mean()), 1), "| rest MAPE", round(100 * abs(e[n:]).mean(), 2), "epochs", r["epochs_run"], f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__" and mode == "family0":
    for s in SEEDS:
        for f, gs in E.FAM.items():
            fn = out / f"family0_{f}_s{s}.parquet"
            if fn.exists(): continue
            t0 = time.time(); m = d.geometry_type.isin(gs); B, Fm = d[~m], d[m]; r = np.random.default_rng(s); v = r.random(len(B)) < .1        # base validation split: 10 % random, not specified in the paper
            drop = [c for c in T.NUM_GEOMETRY + T.CAT_GEOMETRY if B[c].isna().all()]; p, h = fit(B[~v], B[v], Fm, s, drop)
            pd.DataFrame(dict(row_id=Fm.row_id.values, pred=p)).to_parquet(fn); print(f, s, "zero-shot MAPE", round(E.ape(Fm, p).mean(), 1), "epochs", h["epochs_run"], f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__" and mode == "fix":                       # corrected database (282 shifted rows, 76 diameters), published partitions
    c = pd.read_pickle(E.R / "data/chfpt_corrected.pkl"); te = c[c.split != "train"]; v = (te.split == "test").values
    for s in SEEDS:
        fn = E.R / f"results/ate_extra/chfptfix_s{s}.parquet"
        if fn.exists(): continue
        t0 = time.time(); p, r = fit(c[c.split == "train"], c[c.split == "val"], te, s); pd.DataFrame(dict(row_id=te.row_id.values, pred=p)).to_parquet(fn)
        print("chfptfix", s, "test %.2f %.2f held-out %.2f %.2f" % (E.ape(te[v], p[v]).mean(), E.macro(te[v], p[v]).mean(), E.ape(te, p).mean(), E.macro(te, p).mean()), "epochs", r["epochs_run"], f"{time.time()-t0:.0f}s", flush=True)
