"""Rows of the CHF-PT database whose inlet subcooling is exactly 0: what inlet quality would make them agree with the 2006 LUT?"""
import numpy as np, pandas as pd, energy as E, chf_lib as C
d=E.load(); z=d[(d.geometry_type=='tube')&(d.DH_in_kJ_kg.abs()<.05)&d.source_dataset.str.contains('OECD')].copy()
D,L,P,G,q=z.tube_Di_mm.values/1e3,z.heated_length_m.values,z.P_kPa.values,z.G_kg_m2s.values,z.CHF_kW_m2.values
xs=np.linspace(-.3,1,1301); lu=np.stack([C.lut_dsm(D,P,G,np.full(len(z),x)) for x in xs])          # exit quality at which the LUT returns the measured CHF
z['x_out_lut']=[xs[np.argmax(lu[:,i]<=q[i])] for i in range(len(z))]; z['x_in_lut']=z.x_out_lut-4*q*L/(G*D*z.P_hfg)
z['ref']=z.Reference.str.extract(r'- (\S+) - Test')[0]; z['id']=z.Reference.str.extract(r'TestID (\d+)')[0].astype(int); z['ratio']=np.exp(z.lut-z.y)
print(z.groupby(['source_dataset','ref'])[['x_in_lut','ratio','P_kPa']].describe().T.to_string())
u=z[z.source_dataset.str.endswith('_Uniform')].sort_values('id'); print(u[['id','P_kPa','G_kg_m2s','tube_Di_mm','heated_length_m','CHF_kW_m2','ratio','x_in_lut','split']].round(3).to_string())
z[['row_id','source_dataset','ref','id','ratio','x_in_lut','split']].to_csv('results/chfpt_zero_inlet.csv',index=False)
b=d[d.Reference.str.contains('Bertoletti',na=False)]; print(len(b), b.DH_in_kJ_kg.describe())
P5=np.load('results/chfpt_heldout_pred.npy'); h=d[d.split!='train'].reset_index(drop=True); m=h.row_id.isin(z.row_id).values; print('held-out',m.sum(),'CHF-PT MAPE',[round(E.ape(h[m],p[m]).mean()) for p in P5])
print('tube test MAPE share: official preds'); 
for s in range(5):
    r=pd.read_csv(f'external/CHF-PT/test/results/chfpt/predictions_test_seed{s}.csv'); r=r[r.geometry_type=='tube']; i=r.row_id.isin(z.row_id); print(s,i.sum(),r.ape_pct.mean().round(2),r[~i].ape_pct.mean().round(2),r[i].ape_pct.mean().round(1))
