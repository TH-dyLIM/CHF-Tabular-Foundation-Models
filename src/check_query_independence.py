"""Does a prediction depend on which other query rows are sent with it?  Predict 400 held-out rows alone and compare with the stored full run; report context size used."""
import sys, warnings, numpy as np, pandas as pd, energy as E, run_bench_fm as BF
n=sys.argv[1]; d=E.load().reset_index(drop=True); tr,te=d[d.split=="train"],d[d.split!="train"]
q=te.groupby("dom",group_keys=False).apply(lambda g:g.sample(min(len(g),25),random_state=1)); a=BF.predict(n,tr,q,"raw",0); b=pd.read_parquet(BF.out/f"{n}@raw_s0.parquet").set_index("row_id").pred.reindex(q.row_id).values
r=100*abs(a/b-1); print(n,len(q),"rows alone vs in the full query set: |diff| median %.4f%% 99th %.3f%% max %.3f%%; MAPE alone %.3f, full %.3f"%(np.median(r),np.percentile(r,99),r.max(),E.ape(q,a).mean(),E.ape(q,b).mean()),flush=True)
