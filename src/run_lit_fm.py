"""Published water-tube set-ups with another frozen foundation model (operating conditions only, as chosen for TabICL).  usage: <model> [splits]; same splits as run_lit_protocols.py (asserted)."""
import sys, time, numpy as np, pandas as pd, run_lit_core as K, run_bench_fm as BF
n = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 10; DF = K.DF
for s in range(S):
    for k, (m, form, pr, fr, strat) in K.PR.items():
        if k.endswith("9"): continue
        fn = K.out / f"fm_{n}_{k}_s{s}.parquet"
        if fn.exists(): continue
        t = time.time(); d = DF[m].reset_index(); g = d.source.where(d.source.map(d.source.value_counts()) >= 20, "small") if strat else None; I = np.arange(len(d))
        tr, r = K.split(I, train_size=fr[0], random_state=s, stratify=g); va, te = K.split(r, test_size=.5, random_state=s, stratify=g.iloc[r] if strat else None); q = np.r_[va, te]
        ref = pd.read_parquet(K.out / f"{k}_s{s}.parquet"); assert (ref.idx.values == d["index"].values[q]).all()
        x = K.X(d, form); y = np.log(d.CHF.values).astype(np.float32); c = [f"f{i}" for i in range(x.shape[1])]; A, B = pd.DataFrame(x[tr], columns=c), pd.DataFrame(x[q], columns=c)
        p = np.exp(np.asarray(BF.FM[n](x[tr], y[tr], x[q], s, [], (A, B)), float)); pd.DataFrame(dict(idx=ref.idx, part=ref.part, seed=s, pred=p)).to_parquet(fn); z = (ref.part == "test").values
        print(n, k, s, "MAPE %.2f" % (100 * abs(p[z] / DF.CHF.values[ref.idx[z]] - 1)).mean(), f"{time.time()-t:.0f}s", flush=True)
