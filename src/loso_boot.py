"""Nori against each model on the unseen-data-set benchmark: bootstrap over references, and errors without the faulty rows."""
import glob,re,pandas as pd,numpy as np,energy as E
d=E.load().set_index("row_id"); y=d.CHF_kW_m2; P={}
for f in glob.glob("results/bench_transfer/loso5_*"): P.setdefault(re.match(r".*loso5_([^_]+)_",f)[1],[]).append(pd.read_parquet(f).set_index("row_id").pred)
P={k:100*abs(pd.concat(v)/y.loc[pd.concat(v).index]-1) for k,v in P.items() if len(v)==5}; ix=P["Nori"].index; q=d.loc[ix]; rc=[c for c in d if c.lower().startswith("ref")]; print(rc)
import refkey; c,u=pd.factorize(refkey.key(q)); n=len(u); S={k:np.bincount(c,v.loc[ix].values) for k,v in P.items()}; r=np.random.default_rng(0); W=np.stack([np.bincount(r.integers(0,n,n),minlength=n) for _ in range(5000)]); print("references",n)
for m in P:
    if m!="Nori": z=100*((W@S["Nori"])/(W@S[m])-1); print("Nori vs",m,round(100*(S["Nori"].sum()/S[m].sum()-1)),np.percentile(z,[2.5,97.5]).round(0))
b=q.index.isin(pd.read_pickle("results/ate_extra/shift.pkl").row_id.values)|((q.DH_in_kJ_kg.abs()<1e-9)&q.source_dataset.astype(str).str.contains("OECD")).values
print("faulty rows",b.sum(),{m:round(float(v.loc[ix][~b].mean()),1) for m,v in P.items()})
