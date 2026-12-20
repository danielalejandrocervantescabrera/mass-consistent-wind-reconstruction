#!/usr/bin/env python3
"""R2: frozen neural checkpoints on the historical independent evaluation sets."""
import argparse, csv, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np
import torch

def load_module(root, name):
    spec = importlib.util.spec_from_file_location(name, root / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=2000)
    a=p.parse_args(); root=a.root.resolve(); device=torch.device(a.device)
    torch.set_default_dtype(torch.float64)
    out=root/'revision_R2/results/E08_matched/evaluation'; out.mkdir(parents=True,exist_ok=True)
    m1=load_module(root,'deepwind_example1_fixed_lhs')
    m2=load_module(root,'deepwind_example2_fixed_lhs')
    mc=load_module(root,'deepWind3D_vortex_autograd_mlp_vs_resnet')
    groups=[('I','matched_'+arch,mc,'out_mlp_vs_resnet/checkpoints/cmp_'+arch+'_w60_d2_i512_b64_nobs1024_s{}_best.pt',arch) for arch in ['resnet','mlp']]
    rows=[]
    for case,group,mod,pattern,arch in groups:
        lo,hi=([-7,-7,0],[7,7,7]) if case=='I' else ([-1]*3,[1]*3)
        bounds=tuple(v for pair in zip(lo,hi) for v in pair)
        X=np.random.RandomState(260926).uniform(lo,hi,(50000,3))
        r=np.random.RandomState(260927); B=np.column_stack([r.uniform(lo[0],hi[0],10000),r.uniform(lo[1],hi[1],10000),np.full(10000,lo[2])])
        exact=lambda x: m1.uexact_np(x,0.1) if case=='I' else m2.uexact_np(x)
        U=exact(X); W=exact(B)[:,2]
        np.savez(out/f'points_{case}.npz',X=X,B=B,U=U,W=W)
        for seed in range(10):
            path=root/pattern.format(seed)
            if seed>=3: path=root/'revision_R2/results/E08_matched/checkpoints'/path.name
            ck=torch.load(path,map_location=device,weights_only=False)
            kw=dict(in_dim=3,out_dim=3,width=60,depth=2,bounds=bounds)
            model=(mod.RitzNet(**kw) if arch is None else mod.WindNet(**kw,architecture=arch)).to(device)
            model.load_state_dict(ck['model_state_dict'],strict=True); model.eval()
            assert np.array_equal(model.lower.cpu().numpy(),lo) and np.array_equal(model.upper.cpu().numpy(),hi)
            pred=[]; div=[]; bottom=[]
            for i in range(0,len(X),a.batch):
                x=torch.from_numpy(X[i:i+a.batch]).to(device)
                with torch.enable_grad(): y,d=mod.physical_divergence_autograd(model,x,False)
                pred.append(y.detach().cpu().numpy()); div.append(d.detach().cpu().numpy().ravel())
            with torch.no_grad():
                for i in range(0,len(B),a.batch): bottom.append(model(torch.from_numpy(B[i:i+a.batch]).to(device))[:,2].cpu().numpy())
            P=np.concatenate(pred); D=np.concatenate(div); Q=np.concatenate(bottom); E=P-U
            rms=lambda x: float(np.sqrt(np.mean(x*x)))
            rel=lambda e,u: float(np.linalg.norm(e)/(np.linalg.norm(u)+1e-14))
            h=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
            row=dict(case=case,group=group,seed=seed,parameters=sum(p.numel() for p in model.parameters()),checkpoint=str(path.relative_to(root)),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),weights_sha256=h.hexdigest(),best_epoch=ck.get('epoch',-1),mse_uv=float(np.mean(E[:,:2]**2)),mse_uvw=float(np.mean(E**2)),rmse_w=rms(E[:,2]),rel_w=rel(E[:,2],U[:,2]),relL2=rel(E,U),rms_div=rms(D),rms_bottom=rms(Q-W))
            rows.append(row); print(case,group,seed,'relL2',row['relL2'],'RMSdiv',row['rms_div'],flush=True)
            np.savez_compressed(out/f'{case}_{group}_{seed}.npz',prediction=P,divergence=D,bottom=Q)
    def write(name,rr):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    write('runs.csv',rows); summary=[]
    for case,group,*_ in groups:
        rr=[r for r in rows if r['case']==case and r['group']==group]; s=dict(case=case,group=group,n=len(rr))
        for k in ['mse_uv','mse_uvw','rmse_w','rel_w','relL2','rms_div','rms_bottom']:
            v=[r[k] for r in rr]; s[k+'_mean']=np.mean(v); s[k+'_std']=np.std(v,ddof=1)
        summary.append(s)
    write('mean.csv',summary)
    from scipy.stats import ttest_rel, t, wilcoxon
    stats=[]
    for k in ['relL2','mse_uv','mse_uvw','rmse_w','rel_w','rms_div','rms_bottom']:
        x=np.array([r[k] for r in rows if r['group']=='matched_mlp']); y=np.array([r[k] for r in rows if r['group']=='matched_resnet']); d=x-y; se=d.std(ddof=1)/np.sqrt(len(d)); ci=t.ppf(.975,len(d)-1)*se
        stats.append(dict(metric=k,n=len(d),mean_difference=d.mean(),ci_low=d.mean()-ci,ci_high=d.mean()+ci,paired_t_p=ttest_rel(x,y).pvalue,wilcoxon_p=wilcoxon(d).pvalue if np.any(d) else 1,cohen_dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else float('nan')))
    write('paired_statistics.csv',stats)
if __name__=='__main__': main()
