import argparse
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--raw', type=Path, default=Path('../melissa/data/raw'))
p.add_argument('--out', type=Path, default=Path('revision_R2/results/melissa_alpha/original_profile'))
a = p.parse_args()
files = sorted(a.raw.glob('*.dat'))
if len(files) != 61:
    raise ValueError(f'Expected 61 files, found {len(files)}')
a.out.mkdir(parents=True, exist_ok=True)
z = np.array([10,50,90,130,170,210,250,290], dtype=float)
x = np.log(z/50)
rows, levels = [], []
for f in files:
    d = pd.read_csv(f, sep=r'\s+', comment='#', header=None, names=['lat','lon','z','u','v','w','speed','direction'])
    if len(d)!=800 or not np.isfinite(d.to_numpy()).all():
        raise ValueError(f'Invalid rows: {f}')
    groups = d.groupby(['lat','lon'])
    if len(groups)!=100:
        raise ValueError(f'Expected 100 columns: {f}')
    for (lat,lon), g in groups:
        g = g.sort_values('z')
        if not np.array_equal(g.z.to_numpy(),z):
            raise ValueError(f'Invalid heights: {f}, {lat}, {lon}')
        v = g.speed.to_numpy(); v50=v[1]
        direction=g.direction.to_numpy()
        dd=np.abs((direction-direction[0]+180)%360-180).max()
        r=dict(file=f.name,lat=lat,lon=lon,v50=v50,max_direction_difference_deg=dd,valid=bool(np.all(v>0)))
        if r['valid']:
            y=np.log(v/v50); alpha=np.dot(x,y)/np.dot(x,x)
            pred=v50*np.exp(alpha*x)
            r.update(alpha=alpha,rmse_mps=np.sqrt(np.mean((pred-v)**2)),max_abs_error_mps=np.max(np.abs(pred-v)),relative_l2=np.linalg.norm(pred-v)/np.linalg.norm(v))
            for i in np.flatnonzero(x):
                levels.append(dict(file=f.name,lat=lat,lon=lon,z=z[i],alpha=y[i]/x[i]))
        rows.append(r)
df=pd.DataFrame(rows); lv=pd.DataFrame(levels)
df.to_csv(a.out/'profiles.csv',index=False); lv.to_csv(a.out/'alpha_by_height.csv',index=False)
valid=df[df.valid]
print(f'Files: {len(files)}; profiles: {len(df)}; valid positive profiles: {len(valid)}; excluded: {len(df)-len(valid)}')
if valid.empty: raise ValueError('No positive profiles')
print('\nProfile statistics:')
print(valid[['alpha','v50','rmse_mps','max_abs_error_mps','relative_l2']].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_string())
print('\nDirection variation (all profiles):')
print(df.max_direction_difference_deg.describe().to_string())
print('\nEffective alpha by height:')
print(lv.groupby('z').alpha.agg(['count','mean','std','min','median','max']).to_string())
print('\nFraction of fitted profiles with max speed residual <= 0.01 m/s:', (valid.max_abs_error_mps<=.01).mean())
print('Saved:',a.out)
