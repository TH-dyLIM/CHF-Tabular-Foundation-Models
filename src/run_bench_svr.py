"""SVR with the same 30 TPE trials, spread over CPU processes (optuna sqlite, resumable) -> results/bench_all/SVR_s0.parquet, tune_SVR_par.json.  Usage: run_bench_svr.py <worker id>"""
import sys, json, time, numpy as np, pandas as pd, optuna, energy as E, run_bench_all as BA
optuna.logging.set_verbosity(optuna.logging.ERROR); out = BA.out; w = int(sys.argv[1]); sp, fit, _ = BA.M["SVR"]; DONE = optuna.trial.TrialState.COMPLETE
st = optuna.create_study(study_name="SVR", storage=f"sqlite:///{out.as_posix()}/SVR.db", load_if_exists=True, direction="minimize", sampler=optuna.samplers.TPESampler(seed=100 + w, constant_liar=True))
def obj(t): t0 = time.time(); p = sp(t); v = E.macro(BA.va, np.exp(fit(p, BA.tr, BA.va, 0))).mean(); print("SVR", t.number, round(v, 2), p, f"{time.time()-t0:.0f}s", flush=True); return v
st.optimize(obj, callbacks=[optuna.study.MaxTrialsCallback(30, states=(DONE, optuna.trial.TrialState.RUNNING))]) if len(st.trials) < 30 else None
if w == 0:
    while sum(t.state == DONE for t in st.trials) < 30: time.sleep(30)
    p = st.best_params; json.dump(dict(params=p, val_macro=st.best_value, trials=[(t.params, t.value) for t in st.trials]), open(out / "tune_SVR_par.json", "w")); print("BEST SVR", st.best_value, p, flush=True)
    q = np.exp(fit(p, BA.tr, BA.te, 0)); pd.DataFrame(dict(row_id=BA.te.row_id.values, pred=q)).to_parquet(out / "SVR_s0.parquet"); x = (BA.te.split == "test").values; print("SVR test %.2f %.2f held-out %.2f %.2f" % (E.ape(BA.te[x], q[x]).mean(), E.macro(BA.te[x], q[x]).mean(), E.ape(BA.te, q).mean(), E.macro(BA.te, q).mean()), flush=True)
