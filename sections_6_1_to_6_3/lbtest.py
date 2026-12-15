import numpy as np, itertools, sys, json
from gcrit import *; from farbound import *; from spectral import L_n
s2=1e-4; out=[]
cfgs=[(d,M,th,n) for d,M in [(6,2),(8,2),(5,3),(6,3),(8,3),(5,5)] for th in [0.1,0.3,0.6] for n in [10,20]]
for d,M,th,n in cfgs:
    X=space(d,M); rng=np.random.default_rng(0)
    best=9
    for s in range(2):
        D0=greedy_kcenter(X,n,rng); D,g=coord_exchange(X,D0,th,s2,M,tmax=8,rng=rng); best=min(best,g)
    fb0,R=far_bound(d,M,th,n,0.0); fbs,_=far_bound(d,M,th,n,s2); ln=L_n(d,M,th,n)
    r=dict(d=d,M=M,th=th,n=n,Ghat=best,Ln=ln,far0=fb0,far_s=fbs,R0=R)
    out.append(r); print(r,flush=True)
json.dump(out,open('lbtest.json','w'))
