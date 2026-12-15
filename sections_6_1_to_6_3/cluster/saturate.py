import numpy as np
def saturate(K,n,s2,iters=12):
    # Krause et al. (2008) SATURATE with budget n (alpha=1); F_x(A)=variance reduction at x
    N=len(K); lo,hi=0.0,1.0; best=None
    def greedy(c):
        A=[]; V=np.ones(N); Kc=K.copy()  # posterior cov columns built incrementally
        L=np.zeros((N,0))
        for _ in range(n):
            # candidate j: reduction at x = (Sigma[x,j])^2/(Sigma[j,j]+s2)
            Sig_diag=1-np.einsum('ij,ij->i',L,L)
            # Sigma[:,j] = K[:,j]-L L[j]^T
            score=np.empty(N); cur=np.minimum(1-V,c).sum()
            for j0 in range(0,N,512):
                J=np.arange(j0,min(N,j0+512))
                S=K[:,J]-L@L[J].T
                red=S**2/(Sig_diag[J]+s2)
                score[J]=np.minimum(1-V[:,None]+red,c).sum(0)
            score[A]=-1; j=int(np.argmax(score))
            col=(K[:,j]-L@L[j])/np.sqrt(Sig_diag[j]+s2)
            L=np.hstack([L,col[:,None]]); V=1-np.einsum('ij,ij->i',L,L); A.append(j)
        return A,V
    for _ in range(iters):
        c=(lo+hi)/2; A,V=greedy(c)
        if (1-V).min()>=c-1e-12: lo=c; best=(A,V.max())
        else: hi=c
    if best is None: A,V=greedy(lo); best=(A,V.max())
    return best
