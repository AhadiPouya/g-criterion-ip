import numpy as np, json, time, sys
from gcrit import *; from saturate import saturate; from spectral import L_n
s2=1e-4; out=[]
cfgs=[(d,M,th,n) for d,M in [(8,2),(10,2),(5,3),(6,3),(7,3),(4,5)] for th in [0.1,0.3,0.6] for n in [10,20]]
for d,M,th,n in cfgs:
    X=space(d,M); N=len(X); K=np.exp(-th*(X[:,None]!=X[None]).sum(2)) if N<=2187 else None
    rng=np.random.default_rng(7); r=dict(d=d,M=M,th=th,n=n,N=N,Ln=L_n(d,M,th,n))
    t=time.time(); gk=[];ce1=[]
    for s in range(3):
        D0=greedy_kcenter(X,n,rng); gk.append(G_eval(X,D0,th,s2)); ce1.append(coord_exchange(X,D0,th,s2,M,tmax=30,rng=rng)[1])
    r['greedy']=min(gk); r['ce_from_greedy']=min(ce1); r['t_ce1']=time.time()-t
    t=time.time(); r['ce_multistart']=min([coord_exchange(X,X[rng.choice(N,n,replace=False)],th,s2,M,tmax=20,rng=rng)[1] for _ in range(10)]+ce1); r['t_cems']=time.time()-t
    if K is not None:
        t=time.time(); r['fedorov']=min(fedorov(X,list(rng.choice(N,n,replace=False)),th,s2,K=K,tmax=40,rng=rng)[1] for _ in range(5)); r['t_fed']=time.time()-t
        t=time.time(); A,g=saturate(K,n,s2); r['saturate']=g; r['t_sat']=time.time()-t
    out.append(r); print(json.dumps(r,default=float),flush=True); json.dump(out,open('heur.json','w'),default=float)
