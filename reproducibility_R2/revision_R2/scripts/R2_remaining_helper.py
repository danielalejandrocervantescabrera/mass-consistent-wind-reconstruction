import sys,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
mode,root,dest=sys.argv[1:]; root=Path(root); dest=Path(dest)
if mode=='split':
    raw=dest/'raw'; held=dest/'heldout'; raw.mkdir(parents=True,exist_ok=True); held.mkdir(exist_ok=True)
    shutil.copy2(root/'data/raw/hourly_eye_centers.csv',raw/'hourly_eye_centers.csv'); counts=[]
    files=sorted((root/'data/raw').glob('*.dat')); assert len(files)==61
    for f in files:
        a=np.loadtxt(f); xy,inv=np.unique(a[:,:2],axis=0,return_inverse=True); assert len(xy)==100
        lat,lon=map(np.unique,xy.T); assert len(lat)==len(lon)==10
        central=np.isin(xy[:,0],lat[4:6]) & np.isin(xy[:,1],lon[4:6]); profiles=np.array([a[inv==i][np.argsort(a[inv==i,2])][:,6:8].ravel() for i in range(100)])
        # Conservative nearest nominal MERRA-2 grid plus identical profile exclusion.
        cell=np.rint(xy/np.array([.5,.625])).astype(int)
        mask=central.copy()
        for i in np.flatnonzero(central): mask |= np.all(cell==cell[i],axis=1)|np.all(profiles==profiles[i],axis=1)
        assert not np.any(mask & ((xy[:,0]==lat[0])|(xy[:,0]==lat[-1])|(xy[:,1]==lon[0])|(xy[:,1]==lon[-1]))), f'Holdout touches domain edge: {f}'
        np.savetxt(raw/f.name,a[~mask[inv]],fmt='%.8f',header='lat lon z u v w speed direction'); np.savetxt(held/f.name,a[mask[inv]],fmt='%.8f',header='lat lon z u v w speed direction'); counts.append(dict(file=f.name,held_rows=int(mask[inv].sum())))
    pd.DataFrame(counts).to_csv(dest/'holdout_counts.csv',index=False); print('Held rows',sum(r['held_rows'] for r in counts)); sys.exit()
import torch
from scipy.interpolate import RegularGridInterpolator,PchipInterpolator
sys.path.insert(0,str(root/'src'))
from analyze_melissa_vertical_velocity_split import ResidualNet,StormFrame,Scaling,TemporalVelocityScale,load_state_dict_compat,build_storm_grid
from prepare_melissa_hourly import parse_key_from_path,lonlat_to_xy

def load(data,md):
    m=json.loads((data/'manifest.json').read_text()); frame=StormFrame(str(data),m); sc=Scaling(m,frame); ts=TemporalVelocityScale(str(data),m); sm=json.loads((md/'summary.json').read_text()); net=ResidualNet(width=sm['architecture']['width'],depth=sm['architecture']['depth']).cuda(); net.load_state_dict(load_state_dict_compat(md/'best_model.pt',torch.device('cuda'))); net.eval(); return m,frame,sc,ts,net

def predict(net,X):
    with torch.inference_mode(): return np.concatenate([net(torch.from_numpy(X[i:i+8192].astype(np.float32)).cuda()).cpu().numpy() for i in range(0,len(X),8192)])
def rel(x,y): return np.linalg.norm(x-y)/np.linalg.norm(y)
seeds=[1234,2345,3456]
if mode=='holdout':
    data=dest/'prepared'; d=np.load(data/'train_hourly_processed.npz'); eye=np.load(data/'eye_path.npz'); rows=[]
    for s in seeds:
        m,f,sc,ts,net=load(data,dest/'models'/f'seed_{s}'); truth=[]; prep=[]; nn=[]
        for file in sorted((dest/'heldout').glob('*.dat')):
            key,_=parse_key_from_path(str(file)); i=list(map(str,d['keys'])).index(key); h=d['hours'][i]; t=float(h/m['domain']['total_hours']); a=np.loadtxt(file); x,y=lonlat_to_xy(a[:,1],a[:,0],m['domain']['lon0_deg'],m['domain']['lat0_deg']); x-=PchipInterpolator(eye['hours'],eye['x_m'])(h); y-=PchipInterpolator(eye['hours'],eye['y_m'])(h); z=a[:,2]; q=np.column_stack([z,y,x]); axes=[d['z_grid_m'],d['eta_grid_m'],d['xi_grid_m']]; pred=np.column_stack([RegularGridInterpolator(axes,d[k][i],bounds_error=True)(q) for k in ['U_phys_mps','V_phys_mps']]); X=np.column_stack([(x-f.xi_min)/f.Lxi,(y-f.eta_min)/f.Leta,z/f.Lz,np.full(len(z),t)]); theta=np.deg2rad(a[:,7]); truth.append(np.column_stack([-a[:,6]*np.sin(theta),-a[:,6]*np.cos(theta)])); prep.append(pred); nn.append(predict(net,X)[:,:2]*float(ts.S_phys(np.array([t]))[0]))
        Y,P,N=map(np.concatenate,[truth,prep,nn]); rows.append(dict(seed=s,n=len(Y),E_prep=rel(P,Y),E_NN=rel(N,Y),E_NN_vs_prep=rel(N,P)))
    pd.DataFrame(rows).to_csv(dest/'heldout_metrics.csv',index=False); print(rows)
elif mode=='common':
    base=root/'data/processed'; g=np.load(base/'train_hourly_processed.npz'); axes=[g[k] for k in ['xi_grid_m','eta_grid_m','z_grid_m']]; cases=[('baseline',base,root/'outputs/split_protocol')]; cases += [(str(p.relative_to(dest)),p/'prepared',p) for family in ['melissa_alpha','melissa_density','melissa_holdout'] for p in sorted((dest/family).glob('*')) if (p/'prepared/manifest.json').exists()]; cases += [(str(p.relative_to(dest)),base,p) for p in sorted((dest/'melissa_beta_R2').glob('beta_*'))]; rows=[]; baseline={}
    for name,data,md in cases:
        for s in seeds:
            m,f,sc,ts,net=load(data,md/'models'/f'seed_{s}'); W=[]; UV=[]
            for h in g['hours']:
                t=float(h/m['domain']['total_hours']); X,shape=build_storm_grid(*axes,t,f); assert X[:,:2].min()>=-1e-5 and X[:,:2].max()<=1+1e-5; P=predict(net,X)*float(ts.S_phys(np.array([t]))[0]); W.append(P[:,2]*sc.Lz/sc.Lh); UV.append(P[:,:2])
            w=np.asarray(W); uv=np.asarray(UV); truth=np.stack([g['U_phys_mps'],g['V_phys_mps']],axis=-1).reshape(uv.shape)
            if name=='baseline': baseline[s]=w
            rows.append(dict(case=name,seed=s,S_w=rel(w,baseline[s]),corr_w=np.corrcoef(w.ravel(),baseline[s].ravel())[0,1],rms_w=np.sqrt(np.mean(w*w)),rel_uv_vs_original=rel(uv,truth))); print(name,s,flush=True)
    df=pd.DataFrame(rows); df.to_csv(dest/'remaining_common_runs.csv',index=False); df.drop(columns='seed').groupby('case').agg(['mean','std']).to_csv(dest/'remaining_common_mean.csv')
