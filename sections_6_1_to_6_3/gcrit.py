import numpy as np, itertools, time
def space(d,M):
    return np.array(list(itertools.product(range(M),repeat=d)),dtype=np.int8)
def dist_to(X,D):  # |X| x n Hamming distances
    return (X[:,None,:]!=D[None,:,:]).sum(2).astype(np.int8)
def G_eval(X,D,theta,s2,H=None,return_arg=False):
    if H is None: H=dist_to(X,D)
    hD=(D[:,None,:]!=D[None,:,:]).sum(2)
    A=np.linalg.inv(np.exp(-theta*hD)+s2*np.eye(len(D)))
    g=np.exp(-theta*H.astype(float))
    v=1-np.einsum('ij,jk,ik->i',g,A,g)
    i=np.argmax(v)
    return (v[i],i) if return_arg else v[i]
def greedy_kcenter(X,n,rng):
    idx=[rng.integers(len(X))]; dmin=(X!=X[idx[0]]).sum(1)
    while len(idx)<n:
        m=dmin.max(); c=np.flatnonzero(dmin==m); j=rng.choice(c)
        idx.append(j); dmin=np.minimum(dmin,(X!=X[j]).sum(1))
    return X[idx].copy()
def coord_exchange(X,D,theta,s2,M,tmax=60,rng=None):
    D=D.copy(); H=dist_to(X,D).astype(np.int16); best=G_eval(X,D,theta,s2,H)
    t0=time.time(); improved=True
    while improved and time.time()-t0<tmax:
        improved=False
        for i in rng.permutation(len(D)):
            for k in rng.permutation(D.shape[1]):
                old=D[i,k]
                for l in range(M):
                    if l==old: continue
                    col=H[:,i].copy()
                    newcol=col+(X[:,k]==old).astype(np.int16)-(X[:,k]==l).astype(np.int16)
                    D[i,k]=l
                    if (D[np.arange(len(D))!=i]==D[i]).all(1).any(): D[i,k]=old; continue
                    H[:,i]=newcol; g=G_eval(X,D,theta,s2,H)
                    if g<best-1e-12: best=g; old=l; improved=True
                    else: D[i,k]=old; H[:,i]=col
                if time.time()-t0>tmax: break
    return D,best
def fedorov(X,Didx,theta,s2,K=None,tmax=60,rng=None):
    # point exchange over all candidates; Didx indices into X; exact G on full X
    N=len(X)
    if K is None:
        K=np.exp(-theta*(X[:,None]!=X[None]).sum(2))
    def G(idx):
        A=K[np.ix_(idx,idx)]+s2*np.eye(len(idx)); k=K[:,idx]
        return (1-np.einsum('ij,ij->i',k,np.linalg.solve(A,k.T).T)).max()
    D=list(Didx); best=G(D); t0=time.time(); improved=True
    while improved and time.time()-t0<tmax:
        improved=False
        for i in rng.permutation(len(D)):
            for c in rng.permutation(N):
                if c in D: continue
                T=D.copy(); T[i]=c; g=G(T)
                if g<best-1e-12: best,D,improved=g,T,True
    return D,best
