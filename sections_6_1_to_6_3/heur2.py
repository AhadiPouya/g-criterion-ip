import numpy as np, json, time, sys
from gcrit import *; from saturate import saturate; from spectral import L_n
s2=1e-4; part=int(sys.argv[1]); out=[]
done={(r['d'],r['M'],r['th'],r['n']) for r in json.load(open('heur_part1.json'))}
cfgs=[(d,M,th,n) for d,M in [(10,2),(5,3),(6,3),(7,3),(4,5)] for th in [0.1,0.3,0.6] for n in [10,20]]
cfgs=[c for c in cfgs if c not in done][part::2]
for d,M,th,n in cfgs:
    X=space(d,M); N=len(X); K=np.exp(-th*(X[:,None]!=X[None]).sum(2))
    rng=np.random.default_rng(7); r=dict(d=d,M=M,th=th,n=n,N=N,Ln=L_n(d,M,th,n))
    t=time.time(); gk=[];ce1=[]
    for s in range(3):
        D0=greedy_kcenter(X,n,rng); gk.append(G_eval(X,D0,th,s2)); ce1.append(coord_exchange(X,D0,th,s2,M,tmax=20,rng=rng)[1])
    r['greedy']=min(gk); r['ce_from_greedy']=min(ce1); r['t_ce1']=time.time()-t
    t=time.time(); r['ce_multistart']=min([coord_exchange(X,X[rng.choice(N,n,replace=False)],th,s2,M,tmax=10,rng=rng)[1] for _ in range(10)]+ce1); r['t_cems']=time.time()-t
    if N<=729:
        t=time.time(); r['fedorov']=min(fedorov(X,list(rng.choice(N,n,replace=False)),th,s2,K=K,tmax=30,rng=rng)[1] for _ in range(3)); r['t_fed']=time.time()-t
    t=time.time(); A,g=saturate(K,n,s2); r['saturate']=g; r['t_sat']=time.time()-t
    out.append(r); print(json.dumps(r,default=float),flush=True); json.dump(out,open(f'heur2_{part}.json','w'),default=float)
