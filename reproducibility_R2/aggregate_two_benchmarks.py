#!/usr/bin/env python3
import csv, glob, os, sys
import numpy as np

DW1 = sys.argv[1] if len(sys.argv)>1 else 'out_example1_deepwind'
SA1 = sys.argv[2] if len(sys.argv)>2 else 'out_example1_sasaki'
DW2 = sys.argv[3] if len(sys.argv)>3 else 'out_example2_deepwind'
SA2 = sys.argv[4] if len(sys.argv)>4 else 'out_example2_sasaki'

def read_one(path):
    with open(path, newline='') as f:
        return next(csv.DictReader(f))

def deepwind_stats(pattern, bottom_key):
    rows=[read_one(p) for p in sorted(glob.glob(pattern))]
    if not rows: return None, []
    keys=['best_val_mse_uv','test_mse_uv','test_mse_uvw','test_relL2_field','test_rms_div',bottom_key,'best_epoch','train_seconds']
    s={'n_runs':len(rows)}
    for k in keys:
        v=np.array([float(r[k]) for r in rows])
        s[k+'_mean']=float(v.mean())
        s[k+'_std']=float(v.std(ddof=1)) if len(v)>1 else 0.0
    return s,rows

s1,r1=deepwind_stats(os.path.join(DW1,'summary','example1_resnet_seed*_eval_summary.csv'),'test_rms_u3_bottom')
s2,r2=deepwind_stats(os.path.join(DW2,'summary','example2_resnet_seed*_eval_summary.csv'),'test_rms_bottom_bc')
sa1=[read_one(p) for p in sorted(glob.glob(os.path.join(SA1,'summary','sasaki_example1_n*_eval_summary.csv')))]
sa2=[read_one(p) for p in sorted(glob.glob(os.path.join(SA2,'summary','sasaki_example2_n*_eval_summary.csv')))]

for name,rows in [('deepwind_example1_runs.csv',r1),('deepwind_example2_runs.csv',r2),('sasaki_example1_resolution.csv',sa1),('sasaki_example2_resolution.csv',sa2)]:
    if rows:
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

sa1_head=max(sa1,key=lambda r:int(r['nCenters_actual'])) if sa1 else None
sa2_head=max(sa2,key=lambda r:int(r['nCenters_actual'])) if sa2 else None

def gram_cond(row):
    value=row.get('gram_condition', row.get('cond_gram'))
    return float(value) if value not in (None,'') else float('nan')

allrows=[]
def append_case(case, ds, ss, bottom_key):
    if ds:
        allrows.append({
          'case':case,'method':'DeepWind ResNet (mean 3 seeds)',
          'MSE_uv':ds['test_mse_uv_mean'],'MSE_uvw':ds['test_mse_uvw_mean'],
          'RMS_div':ds['test_rms_div_mean'],'RMS_bottom_BC':ds[bottom_key+'_mean'],
          'relL2':ds['test_relL2_field_mean'],
          'note':'frozen configuration selected on Example I'
        })
    if ss:
        allrows.append({
          'case':case,'method':f"Sasaki/RBF ({ss['nCenters_actual']} centers)",
          'MSE_uv':ss['test_mse_uv'],'MSE_uvw':ss['test_mse_uvw'],
          'RMS_div':ss['test_rms_div'],'RMS_bottom_BC':ss['test_rms_bottom_bc'],
          'relL2':ss['test_relL2_field'],
          'note':f"ep={ss['ep']}; cond={gram_cond(ss):.3e}"
        })

append_case('Example I',s1,sa1_head,'test_rms_u3_bottom')
append_case('Example II',s2,sa2_head,'test_rms_bottom_bc')

if not allrows:
    raise SystemExit('No summary CSV files found in the four output directories.')

with open('two_benchmark_comparison.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
for case,fn in [('Example I','example1_comparison.csv'),('Example II','example2_comparison.csv')]:
    rr=[r for r in allrows if r['case']==case]
    if rr:
        with open(fn,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)

print('Wrote:')
print('  deepwind_example1_runs.csv')
print('  deepwind_example2_runs.csv')
print('  sasaki_example1_resolution.csv')
print('  sasaki_example2_resolution.csv')
print('  example1_comparison.csv')
print('  example2_comparison.csv')
print('  two_benchmark_comparison.csv')
