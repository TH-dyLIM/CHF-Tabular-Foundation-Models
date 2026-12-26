"""Deep networks and the GP with 30 DISTINCT TPE configurations on validation macro-MAPE (the budget of Zhou et al.); the library defaults with both target forms are the first two trials.
-> results/bench_hpo30/<name>_s<seed>.parquet, tune_<name>.json; resumable (optuna sqlite).
Version 1 (run_bench_hpo_v1.py, results/bench_hpo) let the sampler return to the library defaults, so MLP saw only 8 distinct settings; its distinct non-default trials are reused here."""
import sys, json, time, numpy as np, pandas as pd, optuna, energy as E, run_bench_all as BA
optuna.logging.set_verbosity(optuna.logging.ERROR); old = E.R / "results/bench_hpo"; out = E.R / "results/bench_hpo30"; out.mkdir(exist_ok=True); f, i, c = "suggest_float", "suggest_int", "suggest_categorical"
def sp(t, D): return {k: getattr(t, s)(k, *a, **(dict(log=True) if lg else {})) for k, (s, a, lg) in D.items()}
S = dict(
    MLP=({"module_n_layers": (i, (2, 8), 0), "module_d_layers": (i, (64, 768), 1), "module_dropout": (f, (0, .4), 0), "lr": (f, (1e-4, 5e-3), 1), "optimizer_weight_decay": (f, (1e-6, 1e-3), 1), "module_d_embedding": (i, (4, 64), 0)}, None),
    ResNet=({"module_n_layers": (i, (1, 8), 0), "module_d": (i, (64, 512), 1), "module_d_hidden_factor": (f, (1, 4), 0), "module_hidden_dropout": (f, (0, .5), 0), "module_residual_dropout": (f, (0, .3), 0), "lr": (f, (1e-4, 5e-3), 1), "optimizer_weight_decay": (f, (1e-6, 1e-3), 1), "module_d_embedding": (i, (4, 64), 0)}, None),
    FTTransformer=({"module_n_layers": (i, (1, 6), 0), "module_d_token": (c, ([64, 128, 192, 256],), 0), "module_attention_dropout": (f, (0, .4), 0), "module_ffn_dropout": (f, (0, .4), 0), "module_residual_dropout": (f, (0, .2), 0), "lr": (f, (3e-5, 1e-3), 1), "optimizer_weight_decay": (f, (1e-6, 1e-3), 1)}, None),
    TabM=({"n_blocks": (i, (1, 5), 0), "d_block": (i, (128, 1024), 1), "dropout": (f, (0, .5), 0), "lr": (f, (3e-4, 5e-3), 1), "weight_decay": (f, (1e-5, 1e-1), 1), "num_emb_type": (c, (["none", "pwl"],), 0)}, None),
    RealMLP=({"n_hidden_layers": (i, (2, 6), 0), "hidden_width": (i, (128, 768), 1), "p_drop": (f, (0, .4), 0), "lr": (f, (.01, .2), 1), "wd": (f, (1e-4, 1e-1), 1), "plr_sigma": (f, (.02, 1), 1)}, None),
    GP=({"ls": (f, (1, 10), 1), "noise": (f, (.01, .2), 1)}, [dict(r=1, ls=2.7036160666620015, noise=.023927528765580644)]))
def fix(n, p):
    p = dict(p)
    if n == "RealMLP" and "n_hidden_layers" in p: p["hidden_sizes"] = "rectangular"
    if n == "MLP" and "module_d_layers" in p: p["module_d_first_layer"] = p["module_d_last_layer"] = p["module_d_layers"]
    return p
def dists(n, D): 
    F, I, C = optuna.distributions.FloatDistribution, optuna.distributions.IntDistribution, optuna.distributions.CategoricalDistribution
    return dict(r=C([0, 1]), **{k: C(a[0]) if w == c else (F if w == f else I)(*a, log=bool(lg)) for k, (w, a, lg) in D.items()})
key = lambda p: json.dumps(p, sort_keys=True)
for n in sys.argv[1].split(","):
    D, first = S[n]; fit = BA.M[n][1]; js = out / f"tune_{n}.json"; DS = dists(n, D)
    st = optuna.create_study(study_name=n, storage=f"sqlite:///{out.as_posix()}/{n}.db", load_if_exists=True, direction="minimize", sampler=optuna.samplers.TPESampler(seed=43))
    def score(p):
        t0 = time.time()
        try: v = E.macro(BA.va, np.exp(fit(fix(n, p), BA.tr, BA.va, 0))).mean()
        except Exception as e: print(n, "trial failed", repr(e)[:160], flush=True); v = 1e6
        print(n, round(v, 2), p, f"{time.time()-t0:.0f}s", flush=True); return float(v) if np.isfinite(v) else 1e6
    df = {int(k): v for k, v in st.user_attrs.get("defaults", {}).items()}                 # library defaults: scored once per target form, outside the sampler
    if n != "GP" and not st.trials and not df and (old / f"{n}.db").exists():              # reuse version 1
        seen = set()
        for t in optuna.load_study(study_name=n, storage=f"sqlite:///{old.as_posix()}/{n}.db").trials:
            p = t.user_attrs.get("p")
            if not t.state.is_finished() or p is None or t.value is None or key(p) in seen: continue
            seen.add(key(p))
            if len(p) == 1: df[p["r"]] = t.value
            else: st.add_trial(optuna.trial.create_trial(params=p, distributions=DS, value=t.value, user_attrs=dict(p=p)))
    if n != "GP":
        for r in (0, 1):
            if r not in df: df[r] = score(dict(r=r))
        st.set_user_attr("defaults", df)
    elif not st.trials: [st.enqueue_trial(q) for q in first]
    def obj(t): p = dict(r=t.suggest_categorical("r", [0, 1]), **sp(t, D)); t.set_user_attr("p", p); return score(p)
    ok = lambda: [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE and "p" in t.user_attrs]
    distinct = lambda: len({key(t.user_attrs["p"]) for t in ok()}) + len(df); print(n, "start with", distinct(), "distinct settings", flush=True)
    while distinct() < 30: st.optimize(obj, 1)
    allt = [(dict(r=r), v) for r, v in df.items()] + [(t.user_attrs["p"], t.value) for t in ok()]; p, best = min(allt, key=lambda z: z[1]); json.dump(dict(params=p, val_macro=best, distinct=distinct(), trials=allt), open(js, "w")); print("BEST", n, best, p, flush=True)
    for s in range(5):
        fn = out / f"{n}_s{s}.parquet"
        if fn.exists(): continue
        if (old / f"tune_{n}.json").exists() and key(json.load(open(old / f"tune_{n}.json"))["params"]) == key(p) and (old / fn.name).exists(): fn.write_bytes((old / fn.name).read_bytes()); print(n, s, "same settings as version 1, reused", flush=True); continue
        q = np.exp(fit(fix(n, p), BA.tr, BA.te, s)); pd.DataFrame(dict(row_id=BA.te.row_id.values, pred=q)).to_parquet(fn); x = (BA.te.split == "test").values; print(n, s, "test %.2f %.2f held-out %.2f %.2f" % (E.ape(BA.te[x], q[x]).mean(), E.macro(BA.te[x], q[x]).mean(), E.ape(BA.te, q).mean(), E.macro(BA.te, q).mean()), flush=True)
