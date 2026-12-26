import time, torch, numpy as np, pandas as pd, glob
import energy as E
d=E.load(); print(d.shape, d.lut.notna().sum(), 'LUT err water tube rRMSE by source')
for s,g in d[d.lut.notna()].groupby('source_dataset'): e=np.exp(g.lut-g.y)-1; print(' ',s,len(g),round(100*np.sqrt((e**2).mean()),1),'MAPE',round(100*e.abs().mean(),1),'bias',round(100*e.mean(),1))
# released checkpoints, safe unpickling only
h=d[d.split!='train'].reset_index(drop=True); P=[]
for f in sorted(glob.glob(str(E.REL/'model/chfpt/*.pt'))):
    ck=torch.load(f,map_location='cpu',weights_only=True); pp=E.T.Preprocessor.from_dict(ck['preprocessor']); m=E.T.build_model(ck['config'],pp); m.load_state_dict(ck['state_dict']); m=m.cuda()
    P.append(E.T.reconstruct_chf(E.T.predict_batched(m,'chfpt',E.T.make_tensors(pp,h,torch.device('cuda')))['mu'],h)); print(f[-9:],ck['summary'])
P=np.array(P); np.save('results/chfpt_heldout_pred.npy',P)
t=(h.split=='test').values
print('test macro',[round(E.macro(h[t],p[t]).mean(),2) for p in P],'micro',[round(E.ape(h[t],p[t]).mean(),2) for p in P],'pooled macro',[round(E.macro(h,p).mean(),2) for p in P])
x=(-h.DH_norm>1e-6).values; print('x_in>0 held-out n',x.sum(),'CHF-PT rRMSE',[round(100*np.sqrt(((p[x]/h.CHF_kW_m2[x]-1)**2).mean()),1) for p in P],'LUT',100*np.sqrt(((np.exp(h.lut[x]-h.y[x])-1)**2).mean()))
tr=d[d.split=='train']; te=h[t]
for nm,anc,lut,base in [('raw lnCHF',False,False,0),('Zuber+anchors',True,False,1),('Zuber+anchors+LUT',True,True,1)]:
    t0=time.time(); torch.cuda.reset_peak_memory_stats(); a=E.X(tr,anc,lut); b=E.X(te,anc,lut)
    mu,q=E.icl(a,tr.y-base*tr._log_anchor,b); p=np.exp(mu+base*te._log_anchor.values)
    print(nm,a.shape,'macro',E.macro(te,p).mean().round(2),'micro',E.ape(te,p).mean().round(2),'median-pred macro',E.macro(te,np.exp(q[:,1]+base*te._log_anchor.values)).mean().round(2),round(time.time()-t0),'s',round(torch.cuda.max_memory_allocated()/1e9,1),'GB',flush=True)
