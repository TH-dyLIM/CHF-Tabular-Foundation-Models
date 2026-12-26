"""Extra Nori / comparison runs for the ATE paper on the CHF-PT partitions.  usage: run_ate_extra.py <job>  -> results/ate_extra/<job>.parquet
quant: held-out points and trend queries with the predictive distribution | fixall / convfix: corrected database, Nori / XGBoost and extra trees | noprop, nolabel, nodims: inputs removed | conv: XGBoost, extra trees and CHF-PT on the trend queries"""
import sys, time, json, warnings, numpy as np, pandas as pd, energy as E
warnings.filterwarnings("ignore"); out = E.R / "results/ate_extra"; job = sys.argv[1]; d = E.load().reset_index(drop=True)
if job in ("fixall", "convfix"): d = pd.read_pickle(E.R / "data/chfpt_corrected.pkl").reset_index(drop=True)      # 282 NRC rows with shifted columns and 76 fusion-tube diameters corrected
tr, te = d[d.split == "train"], d[d.split != "train"]; q = pd.read_pickle(out / "queries.pkl") if job in ("quant", "conv") else None
DROP = dict(noprop=["P_red", "P_rho_l", "P_rho_v", "P_hfg", "P_sigma", "P_mu_l", "P_cp_l", "P_k_l", "rho_ratio", "Pr_l", "capillary_length_m", "DH_norm", "gravity_ratio", "Re_l", "We_l", "L_over_D", "Bond", "confinement_Co", "helical_Dean"],
            nolabel=["fluid", "fluid_family", "geometry_type", "orientation", "fin_shape", "fin_array", "surface_material"],
            nodims=[c for c in d if c.startswith(("tube_", "annulus_", "plate_", "rect_", "rod_", "helical_", "fin_", "spray_"))]).get(job, [])
def report(p, n=""): v = (te.split == "test").values; print(job, n, "test %.2f %.2f held-out %.2f %.2f" % (E.ape(te[v], p[v]).mean(), E.macro(te[v], p[v]).mean(), E.ape(te, p).mean(), E.macro(te, p).mean()), flush=True)
if job == "convfix":
    import run_bench_all as BA; BA.XA = {a: E.X(d, bool(a)) for a in (0, 1)}; O = pd.DataFrame(dict(row_id=te.row_id.values))
    for n in ("XGBoost", "ExtraTrees"):
        pr = json.load(open(BA.out / f"tune_{n}.json"))["params"]
        for s in range(5): O[f"{n}_{s}"] = np.exp(BA.M[n][1](pr, tr, te, s)); report(O[f"{n}_{s}"].values, f"{n} {s}")
    O.to_parquet(out / "convfix.parquet"); sys.exit()
if job == "conv":
    import torch, run_bench_all as BA; T = E.T; O = pd.DataFrame(dict(row_id=q.row_id.values))
    BA.XA = {a: pd.concat([E.X(d, bool(a)), E.X(q, bool(a)).set_axis(range(len(d), len(d) + len(q)))]) for a in (0, 1)}; Q = q.set_axis(range(len(d), len(d) + len(q)))
    for n in ("XGBoost", "ExtraTrees"): pr = json.load(open(BA.out / f"tune_{n}.json"))["params"]; O[n] = np.exp(np.mean([BA.M[n][1](pr, BA.tr, Q, s) for s in range(3)], 0))
    import glob; fs = [f for f in glob.glob(str(E.REL / "**/*seed*.pt"), recursive=True)] or glob.glob(str(E.REL / "**/*.pt"), recursive=True); print(fs)
    P = []
    for f in sorted(fs):
        ck = torch.load(f, map_location="cpu", weights_only=True); pp = T.Preprocessor.from_dict(ck["preprocessor"]); m = T.build_model(ck["config"], pp); m.load_state_dict(ck["state_dict"]); m = m.cuda().eval()
        t = T.make_tensors(pp, q, torch.device("cuda")); mu = T.predict_batched(m, "chfpt", t, ("mu",), 512)["mu"]; P.append(T.reconstruct_chf(np.asarray(mu).ravel(), q))
    for i, p in enumerate(P): O[f"CHF-PT_{i}"] = p
    O.to_parquet(out / "conv.parquet"); print(O.describe().T.to_string()); sys.exit()
from synthefy_nori import NoriRegressor
F = [E.X(z, False, drop=DROP) for z in ((tr, te) if q is None else (tr, pd.concat([te, q])))]; k = [c for c in F[0] if F[0][c].nunique() > 1]; cat = [c for c in k if not pd.api.types.is_numeric_dtype(F[0][c])]; t0 = time.time(); np.random.seed(0)
m = NoriRegressor(model_path=str(E.R / "models_fm/Synthefy__Nori-1-5/nori.pt"), device="cuda", categorical_columns=cat, large_context_seed=0); m.fit(F[0][k].reset_index(drop=True), tr.y.values.astype(np.float32)); X = F[1][k].reset_index(drop=True); ids = te.row_id.tolist() + ([] if q is None else q.row_id.tolist()); O = pd.DataFrame(dict(row_id=ids))
if job == "quant":
    r = m.predict(X, output_type="full"); Z, tau = np.asarray(r["quantiles"]), np.asarray(r["taus"]); O["pred"] = np.exp(np.asarray(r["mean"]))
    for a in (.025, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .75, .8, .85, .9, .95, .975): O[f"q{a}"] = np.exp([np.interp(a, tau, z) for z in Z])
else: O["pred"] = np.exp(np.asarray(m.predict(X)).ravel())
O.to_parquet(out / f"{job}.parquet"); report(O.pred.values[:len(te)], f"{time.time()-t0:.0f}s, {len(k)} columns")
