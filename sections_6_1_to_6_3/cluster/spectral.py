import numpy as np
from math import comb
def eig_orders(d,M,theta):
    lp=1+(M-1)*np.exp(-theta); lm=1-np.exp(-theta)
    return [(lp**(d-j)*lm**j, comb(d,j)*(M-1)**j) for j in range(d+1)]
def L_n(d,M,theta,n):  # spectral trace bound (tau2=1)
    N=M**d; rem=n; s=0.0
    for lam,m in eig_orders(d,M,theta):
        t=min(rem,m); s+=t*lam; rem-=t
        if rem==0: break
    return 1-s/N
