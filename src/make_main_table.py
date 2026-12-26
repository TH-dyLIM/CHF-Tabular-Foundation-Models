"""ate/tab_main.tex (all models on the multi-fluid benchmark) and the bootstrap intervals quoted in the text (CHF-PT test values = released predictions)."""
import numpy as np, pandas as pd, energy as E, analyze_bench_all as A, make_main_figs as M
D=A.preds(); h=A.h; y,dom,te,va=A.y,A.dom,A.te,A.va; al=te|~te
RT=[pd.read_csv(E.REL/f"test/results/chfpt/predictions_test_seed{s}.csv").set_index("row_id").y_pred_kW_m2.reindex(h.index).values for s in range(5)]
g=lambda P:np.mean([pd.Series(100*abs(p/y-1)).groupby(dom).mean() for p in P],0); c=g(D["CHF-PT"]); k33=~(((h.CHF_kW_m2<45)&(h.geometry_type=="rod_bundle")&(h.G_kg_m2s<40)).values|((h.DH_in_kJ_kg.abs()<1e-9)&h.source_dataset.astype(str).str.contains("OECD")).values); hot=A.hot; k33=k33&~np.isin(np.asarray(h.row_id if "row_id" in h else h.index), pd.read_pickle(E.R/"results/ate_extra/shift.pkl").row_id)      # without the 96 faulty or doubtful rows
def f(P,m,q): v=[A.met(p,m)[q] for p in P]; return np.mean(v),(np.std(v,ddof=1) if len(v)>1 else 0)
R={n:dict(tm=f(RT if n=="CHF-PT" else P,te,"micro"),tM=f(RT if n=="CHF-PT" else P,te,"macro"),hm=f(P,al,"micro"),hM=f(P,al,"macro"),i20=f(P,al,"in20"),w=int((g(P)<c-1e-9).sum()),rm=f(P,k33,"micro"),rM=f(P,k33,"macro"),hot=f(P,hot,"rmspe"),kind=M.kind(n),val=f(P,va,"macro")) for n,P in D.items()}
s=lambda v,d=1:f"${v[0]:.{d}f}\\pm{v[1]:.{d}f}$" if v[1]>=.05 else f"${v[0]:.{d}f}$"
o=["\\begin{tabular}{@{}lccccccc@{}}\\toprule"," & \\multicolumn{2}{c}{Test (3,219)} & \\multicolumn{4}{c}{All held-out points (9,671)} & $\\xin>0$ (83) \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(l){8-8}","Model & micro & macro & micro & macro & within 20\\% & domains$^{a}$ & rRMSE \\\\ \\midrule"]
for kd,t in (("fm","General-purpose foundation models (frozen)"),("pt","CHF-specific foundation model"),("ml","Conventional models"),("nn","Deep networks")):
    o.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{t}}}}}\\\\")
    for n,r in sorted(((n,r) for n,r in R.items() if r["kind"]==kd),key=lambda z:z[1]["hm"][0]): b=(lambda x:f"\\textbf{{{x}}}") if n=="Nori" else (lambda x:x); o.append(f"{b(M.NAME.get(n,n))} & {s(r['tm'])} & {s(r['tM'])} & {s(r['hm'])} & {s(r['hM'])} & {r['i20'][0]:.1f} & {'--' if n=='CHF-PT' else r['w']} & {r['hot'][0]:.1f} \\\\")
    if kd!="nn": o.append("\\midrule")
    else:
        o.append("\\midrule\\multicolumn{8}{@{}l}{\\emph{Baselines as published with CHF-PT}}\\\\")
        for n,(a,b_,c_,e) in sorted(M.PUB.items(),key=lambda z:z[1][0]): o.append(f"{n} & ${a:.1f}\\pm{b_:.1f}$ & ${c_:.1f}\\pm{e:.1f}$ & & & & & \\\\")
o.append("\\bottomrule\\end{tabular}"); open(E.R/"ate/tab_main.tex","w").write("\n".join(o)+"\n"); print("\n".join(o))
print(pd.DataFrame({n:dict(val=r["val"][0],rob_micro=r["rm"][0],rob_macro=r["rM"][0],hot=r["hot"][0]) for n,r in R.items()}).T.round(2).sort_values("val").to_string())
import refkey; ref=refkey.key(h).values; u,ix=np.unique(ref,return_inverse=True); dc,di=np.unique(dom,return_inverse=True); rng=np.random.default_rng(0)
def boot(a,b,m,B=5000,rel_test=False):
    e=lambda n:np.mean([100*abs(p/y-1) for p in (RT if n=="CHF-PT" and rel_test else D[n])],0); ea,eb=e(a),e(b); F=lambda v:np.bincount(ix[m]*len(dc)+di[m],v[m],len(u)*len(dc)).reshape(len(u),-1)
    A_,B_,N=F(ea),F(eb),F(np.ones(len(y))); W=rng.multinomial(len(u),np.ones(len(u))/len(u),B).astype(float); a_,b_,n_=W@A_,W@B_,W@N; q=lambda x:np.round(np.percentile(x,[2.5,97.5]),1).tolist()
    with np.errstate(all="ignore"): z=np.nanmean(np.where(n_>0,a_/n_,np.nan),1),np.nanmean(np.where(n_>0,b_/n_,np.nan),1)
    ma=[np.mean([v[m&(dom==g)].mean() for g in dc]) for v in (ea,eb)]; print(f"{a} vs {b}: micro {ea[m].mean()-eb[m].mean():.2f} pp ({100*(ea[m].mean()/eb[m].mean()-1):.0f}%) CI pp {q((a_-b_).sum(1)/n_.sum(1))} rel {q(100*(a_.sum(1)/b_.sum(1)-1))} | macro {ma[0]-ma[1]:.2f} ({100*(ma[0]/ma[1]-1):.0f}%) CI pp {q(z[0]-z[1])}")
if __name__=="__main__":
    print("clusters",len(u)); FM=[n for n in R if R[n]["kind"]=="fm"]
    for m,t in ((al,"held-out"),(te,"test"),(k33,"held-out without 96 rows"),(te&k33,"test without 96 rows")): print("==",t); [boot(n,"CHF-PT",m,rel_test=t.startswith("test")) for n in FM+["ExtraTrees","XGBoost","GP","RealMLP"]]; [boot("Nori",n,m) for n in ("ExtraTrees","XGBoost","CatBoost","GP","RealMLP","Kumo","EXAONE","TabPFN-3")]
