import numpy as np
from math import comb
def shell_K(d,M,theta):
    e=np.exp(-theta)
    f=np.zeros((2,2)); f[0,0]=1; f[1,0]=(M-1)*e; f[0,1]=(M-1)*e; f[1,1]=(M-1)*(1+(M-2)*e)
    P=np.zeros((d+1,d+1)); P[0,0]=1
    for _ in range(d):
        Q=np.zeros_like(P)
        for a in range(2):
            for b in range(2):
                Q[a:,b:]+=f[a,b]*P[:d+1-a,:d+1-b]
        P=Q
    b=np.array([comb(d,r)*(M-1)**r*e**r for r in range(d+1)])
    n=np.array([comb(d,r)*(M-1)**r for r in range(d+1)],float)
    return P,b,n
def R0(d,M,n):
    N=M**d; V=0
    for r in range(d+1):
        V+=comb(d,r)*(M-1)**r
        if n*V>=N: return r
def far_bound(d,M,theta,n,s2=0.0):
    K,b,nr=shell_K(d,M,theta); R=R0(d,M,n)
    idx=np.arange(R,d+1)
    if len(idx)==0: return 1.0,R
    Kss=K[np.ix_(idx,idx)]+s2*np.diag(nr[idx]); bs=b[idx]
    a=np.linalg.lstsq(Kss,bs,rcond=None)[0]
    return 1-bs@a, R
