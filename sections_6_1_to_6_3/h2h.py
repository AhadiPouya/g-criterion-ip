import numpy as np, json, time
from gcrit import space, G_eval, greedy_kcenter
from ipmodels import *
rng=np.random.default_rng(3); out=[]; s2=1e-4; th=0.3
cfgs=[(d,M,n) for d,M in [(4,2),(6,2),(8,2),(10,2),(4,3),(6,3),(8,3),(5,5)] for n in [5,10,20]]
for d,M,n in cfgs:
    X=space(d,M)
    if n>=len(X): continue
    D=X[rng.choice(len(X),n,replace=False)]; truth=G_eval(X,D,th,s2)
    nm=quip_monomial_count(D,M)
    row=dict(d=d,M=M,n=n,N=len(X),truth=truth,quip_monomials=nm)
    for f,name in [(cpsat_G,'cpsat'),(gurobi_unary_G,'grb_unary'),(quip_alm_G,'quip_alm')]:
        try:
            if name=='quip_alm' and nm*(d+2)>2000: row[name]='needs full license'; continue
            r=f(D,M,th,s2,tlim=60); r['err']=abs(r['val']-truth); row[name]=r
        except Exception as e: row[name]='ERR '+str(e)[:80]
    out.append(row); print(json.dumps(row,default=lambda o: float(o) if hasattr(o,'__float__') else str(o)),flush=True)
    json.dump(out,open('h2h.json','w'),default=lambda o: float(o) if hasattr(o,'__float__') else str(o))
