#!/usr/bin/env python3
import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(); p.add_argument('--root',default='../melissa'); p.add_argument('--results',default='revision_R2/results/melissa_wahba'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--batch',type=int,default=8192); a=p.parse_args()
root=Path(a.root).resolve(); results=Path(a.results).resolve(); out=results/'common_support'; out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'src'))
from analyze_melissa_vertical_velocity_split import (ResidualNet,StormFrame,Scaling,TemporalVelocityScale,load_state_dict_compat,build_storm_grid,observation_kinematic_increment)
lam=[0,.001,.01,.1]; seeds=[1234,2345,3456]; device=torch.device(a.device)
def paths(l,s=None):
    d=results/('lambda_'+str(l).replace('.','p'))
    if l==.001: return root/'data/processed', root/'outputs/split_protocol/models'/f'seed_{s}'
    return d/'prepared',d/'models'/f'seed_{s}'
def rel(x,y): return float(np.linalg.norm((x-y).ravel())/np.linalg.norm(y.ravel()))
def corr(x,y): return float(np.corrcoef(x.ravel(),y.ravel())[0,1])
refs={}; grids={}; rows=[]; fields={}; models={}
for l in lam:
    data,_=paths(l); m=json.loads((data/'manifest.json').read_text()); d=np.load(data/'train_hourly_processed.npz',allow_pickle=False)
    g={k:d[k] for k in ['hours','keys','xi_grid_m','eta_grid_m','z_grid_m']}; grids[l]=g
    if l!=0:
        for k in g: np.testing.assert_array_equal(g[k],grids[0][k],err_msg=f'Grid mismatch {l} {k}')
    assert len(g['hours'])==61
    U=d['U_phys_mps'].astype('float64'); V=d['V_phys_mps'].astype('float64'); d.close()
    H=[]; I=[]
    for u,v in zip(U,V):
        h,i=observation_kinematic_increment(u,v,g['xi_grid_m'],g['eta_grid_m'],g['z_grid_m']); H.append(h); I.append(i)
    refs[l]=(np.stack([U,V]),np.asarray(H),np.asarray(I))
    frame=StormFrame(str(data),m); scaling=Scaling(m,frame); ts=TemporalVelocityScale(str(data),m)
    for s in seeds:
        _,md=paths(l,s); sm=json.loads((md/'summary.json').read_text()); assert sm['seeds']['network_and_collocation']==s
        model=ResidualNet(width=sm['architecture']['width'],depth=sm['architecture']['depth']).to(device); model.load_state_dict(load_state_dict_compat(md/'best_model.pt',device)); model.eval()
        W=[]
        for hour in g['hours']:
            t=float(hour/m['domain']['total_hours']); X,shape=build_storm_grid(g['xi_grid_m'],g['eta_grid_m'],g['z_grid_m'],t,frame)
            with torch.inference_mode():
                w=np.concatenate([model(torch.from_numpy(X[j:j+a.batch]).to(device))[:,2].cpu().numpy() for j in range(0,len(X),a.batch)])
            W.append(w.astype('float64').reshape(shape)*float(ts.S_phys(np.array([t]))[0])*scaling.Lz/scaling.Lh)
        fields[l,s]=np.asarray(W); print(f'lambda={l} seed={s} evaluated',flush=True)
        del model
for l in lam:
    F,H,I=refs[l]; F0,H0,I0=refs[.001]
    for s in seeds:
        w=fields[l,s]; w0=fields[.001,s]
        rows.append(dict(wahba_lambda=l,seed=s,S_F=rel(F,F0),S_divxy=rel(H,H0),S_kin_increment=rel(I,I0),S_w=rel(w,w0),corr_w=corr(w,w0),rms_w_mps=np.sqrt(np.mean(w*w))))
df=pd.DataFrame(rows); df.to_csv(out/'runs.csv',index=False); summary=df.drop(columns='seed').groupby('wahba_lambda').agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(out/'mean.csv'); print(summary.to_string())
g=grids[.001]; x=g['xi_grid_m']/1000; z=g['z_grid_m']; j=len(g['eta_grid_m'])//2
# Same times, ensemble mean, same symmetric color limits across configurations.
for key in ['20251028T07','20251028T16']:
    it=list(map(str,g['keys'])).index(key); panels=[np.mean([fields[l,s][it,:,j,:] for s in seeds],axis=0) for l in lam]; lim=max(np.max(np.abs(v)) for v in panels)
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for ax,l,v in zip(axs.flat,lam,panels):
        im=ax.pcolormesh(x,z,v,cmap='RdBu_r',vmin=-lim,vmax=lim,shading='auto'); ax.set(title=f'lambda = {l}',xlabel='xi (km)',ylabel='z (m)')
    fig.colorbar(im,ax=axs,label='w (m/s)'); fig.suptitle(f'{key} UTC | ensemble mean'); fig.savefig(out/f'w_xz_{key}.png',dpi=180); plt.close(fig)
print('Saved',out)
