"""TabPFN-v2: the 22,600-row context does not fit in 24 GB, so each run uses a random 10,000-row context (the size limit the model was released for)."""
import json, time, numpy as np, pandas as pd, energy as E, run_bench_fm as BF
import torch; torch.cuda.set_per_process_memory_fraction(.85)
n="TabPFN-v2"; d=E.load().reset_index(drop=True); tr,te=d[d.split=="train"],d[d.split!="train"]; v=(te.split=="val").values; out=BF.out
def run(form,s):
    fn=out/f"{n}@{form}_s{s}.parquet"
    if not fn.exists(): t=time.time(); p=BF.predict(n,tr.sample(10000,random_state=s),te,form,s); pd.DataFrame(dict(row_id=te.row_id.values,pred=p,sec=time.time()-t)).to_parquet(fn)
    p=pd.read_parquet(fn).pred.values; print(n,form,s,"val macro %.2f held-out %.2f %.2f"%(E.macro(te[v],p[v]).mean(),E.ape(te,p).mean(),E.macro(te,p).mean()),flush=True); return E.macro(te[v],p[v]).mean()
r={f:run(f,0) for f in BF.FORM}; b=min(r,key=r.get); json.dump(dict(params=dict(form=b,context=10000),val_macro=r),open(out/f"tune_{n}.json","w"))
for s in range(5): run(b,s); pd.read_parquet(out/f"{n}@{b}_s{s}.parquet").to_parquet(out/f"{n}_s{s}.parquet")
