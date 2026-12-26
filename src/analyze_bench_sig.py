"""Validation-chosen model, ensembles, domain wins, cluster bootstrap over references, robustness without 33 doubtful rows."""
import numpy as np, pandas as pd, energy as E, analyze_bench_all as A
D=A.preds(); FM=[m for m in ("Nori","Kumo","EXAONE","TabPFN-3","TabFM","TabDPT","TabICLv2","Mitra-2","TabPFN-v2") if m in D and len(D[m])==5]; CV=[m for m in D if m not in FM and m!="CHF-PT"]
y,dom,te,va=A.y,A.dom,A.te,A.va; al=te|~te; ev=~va
S={m:A.geo(D[m]) for m in D}                     # seed-averaged
def greedy(names,k=12):                           # Caruana selection on validation macro-MAPE only
    L={m:np.log(np.maximum(S[m],1e-3)) for m in names}; pick=[]; best=9e9
    for _ in range(k):
        c={m:A.met(np.exp(np.mean([L[q] for q in pick+[m]],0)),va)["macro"] for m in names}; m=min(c,key=c.get)
        if c[m]>=best-1e-6: break
        best=c[m]; pick.append(m)
    return pick,np.exp(np.mean([L[q] for q in pick],0))
for lab,n in (("FM",FM),("conv",CV)):
    p,q=greedy(n); S["ens-"+lab]=q; S["mean-"+lab]=np.exp(np.mean([np.log(np.maximum(S[m],1e-3)) for m in n if m not in("Ridge","kNN")],0)); print(lab,p)
print("val+cal are not used by FMs except for form choice; 'cal+test' excludes the partition used for choosing")
for nm,m in (("test",te),("cal+test",ev),("held-out",al)):
    t=pd.DataFrame({k:A.met(S[k],m) for k in S}).T.sort_values("micro"); print("\n",nm,m.sum()); print(t.round(2).to_string())
dm=pd.DataFrame({k:pd.Series(100*abs(S[k]/y-1)).groupby(dom).mean() for k in S}); n=pd.Series(dom).value_counts(); print("\nwins vs CHF-PT (seed mean of CHF-PT runs)")
c=np.mean([pd.Series(100*abs(p/y-1)).groupby(dom).mean() for p in D["CHF-PT"]],0); dm["CHF-PT runs"]=c; w={}
for k in D:
    a=np.mean([pd.Series(100*abs(p/y-1)).groupby(dom).mean() for p in D[k]],0); w[k]=(int((a<c).sum()),int((a<dm["XGBoost"]).sum()))
print(w); dm.insert(0,"n",n); print(dm[["n","Nori","Kumo","EXAONE","TabPFN-3","TabICLv2","XGBoost","ExtraTrees","GP","CHF-PT runs","ens-FM"]].round(1).sort_values("n").to_string())
h=A.h; ref=(h.source_dataset.astype(str)+"|"+h.Reference.astype(str)).values if "Reference" in h else h.source_dataset.astype(str).values; print("\nclusters",len(set(ref)))
u,ix=np.unique(ref,return_inverse=True); dc,di=np.unique(dom,return_inverse=True); rng=np.random.default_rng(0)
def boot(a,b,m,B=4000):                           # seed-mean errors; resample references
    ea,eb=(np.mean([100*abs(p/y-1) for p in D[k]],0) if k in D else 100*abs(S[k]/y-1) for k in (a,b)); f=lambda e:np.stack([np.bincount(ix[m]*len(dc)+di[m],e[m],len(u)*len(dc)).reshape(len(u),-1)]) [0]
    A_,B_,N=f(ea),f(eb),f(np.ones(len(y))); W=rng.multinomial(len(u),np.ones(len(u))/len(u),B).astype(float); a_,b_,n_=W@A_,W@B_,W@N
    mi=(a_-b_).sum(1)/n_.sum(1); r=(a_.sum(1)/b_.sum(1)-1)*100
    with np.errstate(all="ignore"): ma=np.nanmean(np.where(n_>0,(a_-b_)/n_,np.nan),1)
    q=lambda x:np.percentile(x,[2.5,97.5]).round(2); return dict(micro=round((ea[m]-eb[m]).mean(),2),ci=q(mi),rel=q(r),macro=round(np.mean([(ea-eb)[m&(dom==g)].mean() for g in dc if (m&(dom==g)).any()]),2),ci_macro=q(ma))
for m,nm in ((al,"held-out"),(te,"test"),(ev,"cal+test")):
    print("\nbootstrap",nm)
    for a,b in [("Nori",x) for x in ("CHF-PT","XGBoost","ExtraTrees","CatBoost","GP","RealMLP")]+[(x,"CHF-PT") for x in FM[1:]+["XGBoost","ExtraTrees"]]+[("ens-FM","ens-conv"),("ens-FM","Nori"),("ens-FM","CHF-PT")]: print(f"{a} - {b}",boot(a,b,m))
bad=((h.CHF_kW_m2<45)&(h.geometry_type.str.contains("rod|bundle",case=False))&(h.G_kg_m2s<40)).values; z=A.hot*0==1
z=((h.DH_in_kJ_kg.abs()<1e-9)&h.source_dataset.astype(str).str.contains("OECD")).values; print("\nremoved",bad.sum(),z.sum()); k=~(bad|z)
print(pd.DataFrame({q:pd.DataFrame([A.met(p,k) for p in D[q]]).mean() for q in D}).T.sort_values("micro").round(2).to_string())
pd.to_pickle(dict(S=S,dm=dm,w=w),E.R/"results/bench_all_summary.pkl")
