#!/usr/bin/env python3
import argparse, csv, sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--chunk',type=int,default=256); a=p.parse_args()
root=a.root.resolve(); sys.path.insert(0,str(root))
import sasaki_example1_corrected as s1
import sasaki_example2_corrected as s2
out=root/'revision_R2/results/sasaki_refinement'; out.mkdir(parents=True,exist_ok=True)
rows=[]
for case,mod,ep,sides in [('I',s1,.01,[5,6,8,10,12]),('II',s2,1.,[6,8,10,12])]:
    with np.load(root/f'revision_R2/results/common_virgin/points_{case}.npz') as d: X,B,U,W=[d[k] for k in ('X','B','U','W')]
    W=W.reshape(-1)
    for n in sides:
        A,b,C,actual=mod.build_system(n**3,ep,.1) if case=='I' else mod.build_system(n**3,ep)
        # Check actual grid size; original cube-root rounding may overshoot.
        if actual!=n: A,b,C,actual=mod.build_system(n**3-1,ep,.1) if case=='I' else mod.build_system(n**3-1,ep)
        assert actual==n
        L,S,Vh=np.linalg.svd(A,full_matrices=False)
        for method in ('direct','tsvd'):
            keep=S>S[0]*1e-14 if method=='tsvd' else np.ones(len(S),dtype=bool)
            try: c=np.linalg.solve(A,b) if method=='direct' else Vh[keep].T@((L[:,keep].T@b)/S[keep])
            except np.linalg.LinAlgError as e: print(case,n,method,e,flush=True); continue
            grad=mod.eval_grad if case=='I' else mod.evaluate_gradient
            lap=mod.eval_lap if case=='I' else mod.evaluate_laplacian
            bg=mod.background_field(X,.1) if case=='I' else mod.background_field(X)
            P=bg+grad(ep,X,C,c,a.chunk); D=lap(ep,X,C,c,a.chunk)-(0.1*X[:,2] if case=='I' else 0)
            Q=grad(ep,B,C,c,a.chunk)[:,2]-W
            r=dict(case=case,n_side=n,centers=len(C),ep=ep,method=method,rcond=1e-14 if method=='tsvd' else '',rank=int(keep.sum()),condition=S[0]/S[-1],effective_condition=S[0]/S[keep][-1],residual=np.linalg.norm(A@c-b)/np.linalg.norm(b),coefficient_norm=np.linalg.norm(c),mse_uv=np.mean((P[:,:2]-U[:,:2])**2),mse_uvw=np.mean((P-U)**2),rmse_w=np.sqrt(np.mean((P[:,2]-U[:,2])**2)),rel_w=np.linalg.norm(P[:,2]-U[:,2])/np.linalg.norm(U[:,2]),relL2=np.linalg.norm(P-U)/np.linalg.norm(U),rms_div=np.sqrt(np.mean(D**2)),rms_bottom=np.sqrt(np.mean(Q**2)))
            rows.append(r); print(case,n,method,r['relL2'],r['rms_div'],flush=True)
            with open(out/'runs.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(r)); w.writeheader(); w.writerows(rows)
