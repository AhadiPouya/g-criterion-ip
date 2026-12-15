import numpy as np, itertools, time, json, sys
from math import comb
from gcrit import space, greedy_kcenter, coord_exchange, G_eval
def batched_var(K,s2,Dset,xs):
    # Dset: (B,n) indices; xs: list of point indices -> (B,len(xs)) posterior variances
    GD=K[Dset[:,:,None],Dset[:,None,:]]+s2*np.eye(Dset.shape[1])
    kx=K[np.array(xs)[None,:,None],Dset[:,None,:]]          # (B,m,n)
    sol=np.linalg.solve(GD,np.swapaxes(kx,1,2))              # (B,n,m)
    return 1-np.einsum('bmn,bnm->bm',kx,sol)
def rowgen(d,M,theta,n,s2=1e-4,chunk=100000,log=None):
    X=space(d,M); N=len(X); H=(X[:,None]!=X[None]).sum(2); K=np.exp(-theta*H)
    t0=time.time(); rng=np.random.default_rng(1)
    # incumbent: greedy + exchange
    best=9
    for s in range(3):
        D,g=coord_exchange(X,greedy_kcenter(X,n,rng),theta,s2,M,tmax=10,rng=rng)
        if g<best: best,Dce=g,D
    t_ce=time.time()-t0
    # random-restart coordinate exchange (10) and Fedorov (10 restarts)
    ce_rr=best
    for s in range(10):
        D0=X[rng.choice(N,n,replace=False)]; _,g=coord_exchange(X,D0,theta,s2,M,tmax=10,rng=rng); ce_rr=min(ce_rr,g)
    fed=9; t1=time.time()
    from gcrit import fedorov
    for s in range(10):
        _,g=fedorov(X,list(rng.choice(N,n,replace=False)),theta,s2,K=K,tmax=20,rng=rng); fed=min(fed,g)
    t_fed=time.time()-t1
    UB=min(best,ce_rr,fed); ce=best
    Dset=np.array([(0,)+c for c in itertools.combinations(range(1,N),n-1)],dtype=np.int32)
    curmax=np.zeros(len(Dset)); S=[]
    # seed S with the worst point of the CE design
    _,i=G_eval(X,Dce,theta,s2,return_arg=True); S.append(int(i))
    it=0; active=np.arange(len(Dset))
    while True:
        it+=1; x=S[-1]
        for a in range(0,len(active),chunk):
            idx=active[a:a+chunk]
            curmax[idx]=np.maximum(curmax[idx],batched_var(K,s2,Dset[idx],[x])[:,0])
        active=active[curmax[active]<UB-1e-12]
        if len(active)==0: LB=UB; break
        j=active[np.argmin(curmax[active])]; LB=curmax[j]
        g,xi=G_eval(X,X[Dset[j]],theta,s2,return_arg=True)
        if g<UB: UB=g
        if UB-LB<=1e-9*max(1,UB) or xi in S: 
            if xi in S: LB=min(LB,UB)
            break
        S.append(int(xi))
    r=dict(d=d,M=M,theta=theta,n=n,N=N,designs=len(Dset),Gstar=UB,LB=LB,CE=ce,
           ce_gap=(ce-UB)/UB,ce_rr_gap=(ce_rr-UB)/UB,fed_gap=(fed-UB)/UB,t_fed=t_fed,cuts=len(S),iters=it,time=time.time()-t0,t_ce=t_ce,Ln=None)
    return r
if __name__=="__main__":
    from spectral import L_n
    cfgs=[(4,2,n) for n in [3,4,5,6]]+[(5,2,n) for n in [3,4,5,6]]+[(3,3,n) for n in [3,4,5,6]]+[(4,3,n) for n in [3,4,5]]+[(6,2,n) for n in [3,4,5]]+[(3,4,n) for n in [3,4,5]]
    out=[]
    for d,M,n in cfgs:
        for th in [0.1,0.3,0.6]:
            r=rowgen(d,M,th,n); r['Ln']=L_n(d,M,th,n); out.append(r)
            print({k:(round(v,5) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
            json.dump(out,open('rowgen.json','w'))
