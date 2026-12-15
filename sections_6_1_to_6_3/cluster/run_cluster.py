"""Cluster runs for the G-criterion paper. Restartable: results appended to results/<exp>.jsonl.
  python run_cluster.py --exp inner   # inner-problem IPs: Gurobi MIP vs CP-SAT vs QuIP-ALM, large spaces
  python run_cluster.py --exp rowgen  # exact min_D G by constraint generation, larger n
"""
import argparse, json, os, time, itertools, numpy as np
from gcrit import space, G_eval, greedy_kcenter
from ipmodels import cpsat_G, gurobi_unary_G, quip_alm_G, quip_monomial_count
def done_keys(path):
    if not os.path.exists(path): return set()
    return {json.loads(l)['key'] for l in open(path)}
def J(o): return float(o) if hasattr(o,'__float__') else str(o)
def brute_G(d,M,D,th,s2,chunk=2_000_000):
    # exact G by streaming enumeration, no full space in memory
    n=len(D); hD=(D[:,None]!=D[None]).sum(2); A=np.linalg.inv(np.exp(-th*hD)+s2*np.eye(n)); best=-1
    N=M**d; idx=np.arange(N,dtype=np.int64)
    for a in range(0,N,chunk):
        I=idx[a:a+chunk]; X=np.empty((len(I),d),dtype=np.int8); t=I.copy()
        for k in range(d-1,-1,-1): X[:,k]=t%M; t//=M
        H=(X[:,None,:]!=D[None]).sum(2); g=np.exp(-th*H); v=1-np.einsum('ij,jk,ik->i',g,A,g); best=max(best,v.max())
    return best
def exp_inner(args):
    out=f'results/inner.jsonl'; done=done_keys(out); s2=1e-4
    grid=[(d,M) for d in [6,8,10,12,14,16,18] for M in [2,3,5] if M**d<=4e8]
    for (d,M),n,th,rep in itertools.product(grid,[10,20,40],[0.1,0.3,0.6],range(1)):
        key=f'{d}-{M}-{n}-{th}-{rep}'
        if key in done or n>=M**d: continue
        rng=np.random.default_rng(hash(key)%2**32)
        D=np.stack([rng.integers(0,M,d) for _ in range(n)]).astype(np.int8)
        row=dict(key=key,d=d,M=M,n=n,theta=th,rep=rep,N=M**d)
        t=time.time(); row['truth']=brute_G(d,M,D,th,s2) if M**d<=2e7 else None; row['t_brute']=time.time()-t
        for f,name in [(gurobi_unary_G,'mip'),(cpsat_G,'cpsat')]:
            try: r=f(D,M,th,s2,tlim=args.tlim,**({'threads':args.threads} if name=='mip' else {'workers':args.threads})); row[name]=r
            except Exception as e: row[name]='ERR '+str(e)[:200]
        try:
            nm=quip_monomial_count(D,M) if 3**d*n*n<5e9 else None; row['quip_monomials']=nm
            if nm is not None and nm<=args.quip_max:
                row['quip']=quip_alm_G(D,M,th,s2,tlim=args.tlim,threads=args.threads)
            else: row['quip']='skipped: model too large to build'
        except Exception as e: row['quip']='ERR '+str(e)[:200]
        with open(out,'a') as f: f.write(json.dumps(row,default=J)+'\n')
        print(key,flush=True)
def exp_rowgen(args):
    from rowgen import rowgen; from spectral import L_n
    out='results/rowgen.jsonl'; done=done_keys(out)
    for d,M,n in [(4,2,7),(4,2,8),(5,2,7),(5,2,8),(3,3,7),(3,3,8),(6,2,6),(6,2,7),(3,4,6),(3,4,7),(4,3,6),(4,3,7),(5,3,5),(4,4,5)]:
        for th in [0.1,0.3,0.6]:
            key=f'{d}-{M}-{n}-{th}'
            if key in done: continue
            r=rowgen(d,M,th,n,chunk=200000); r['Ln']=L_n(d,M,th,n); r['key']=key
            with open(out,'a') as f: f.write(json.dumps(r,default=J)+'\n')
            print(key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--exp',required=True); p.add_argument('--tlim',type=float,default=120)
    p.add_argument('--threads',type=int,default=8); p.add_argument('--quip_max',type=int,default=2_000_000)
    a=p.parse_args(); os.makedirs('results',exist_ok=True)
    {'inner':exp_inner,'rowgen':exp_rowgen}[a.exp](a)
