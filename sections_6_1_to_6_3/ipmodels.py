import numpy as np, time, itertools
from collections import defaultdict
def prep(D,theta,s2):
    n,d=D.shape; hD=(D[:,None]!=D[None]).sum(2)
    A=np.linalg.inv(np.exp(-theta*hD)+s2*np.eye(n))
    pairs=[(i,j) for i in range(n) for j in range(i,n)]
    c={ (i,j):(A[i,i] if i==j else 2*A[i,j]) for i,j in pairs}
    return A,hD,pairs,c
def var_at(x,D,A,theta):
    g=np.exp(-theta*(D!=x).sum(1)); return 1-g@A@g
# ---------- (a) CP-SAT element model with Lemma-1 interval ----------
def cpsat_G(D,M,theta,s2,tlim=30,workers=2,Su=2**30):
    from ortools.sat.python import cp_model
    n,d=D.shape; A,hD,pairs,c=prep(D,theta,s2)
    u=np.exp(-theta*np.arange(2*d+1)); uh=np.round(u*Su).astype(np.int64)
    csum=sum(abs(v) for v in c.values())
    Sc=max(1,int(2**60/(csum*Su*(1+1e-9)+1)))
    ch={p:int(round(c[p]*Sc)) for p in pairs}
    m=cp_model.CpModel(); z=[[m.NewBoolVar('') for l in range(M)] for k in range(d)]
    for k in range(d): m.AddExactlyOne(z[k])
    h=[]
    for i in range(n):
        hi=m.NewIntVar(0,d,''); m.Add(hi==d-sum(z[k][D[i,k]] for k in range(d))); h.append(hi)
    obj=[]
    for (i,j) in pairs:
        lo=int(hD[i,j]) if i!=j else 0
        sij=m.NewIntVar(lo,2*d,''); m.Add(sij==h[i]+h[j])
        tij=m.NewIntVar(int(uh.min()),int(uh.max()),''); m.AddElement(sij,[int(v) for v in uh],tij)
        obj.append(ch[(i,j)]*tij)
    m.Minimize(sum(obj))
    sol=cp_model.CpSolver(); sol.parameters.max_time_in_seconds=tlim; sol.parameters.num_workers=workers
    t0=time.time(); st=sol.Solve(m); t=time.time()-t0
    x=np.array([max(range(M),key=lambda l:sol.Value(z[k][l])) for k in range(d)])
    v=var_at(x,D,A,theta)
    epsu=np.abs(uh/Su-u).max()
    ubar={p:np.exp(-theta*hD[p]) for p in pairs}
    delta=sum(abs(ch[p]/Sc)*epsu+abs(ch[p]/Sc-c[p])*ubar[p] for p in pairs)
    B=sol.BestObjectiveBound()/(Sc*Su)
    ub=min(1.0,1-B+delta)
    return dict(model='cpsat',status=sol.StatusName(st),time=t,val=v,ub=ub,width=ub-v,
                certified=(st==cp_model.OPTIMAL and ub-v<1e-6),nvars=len(m.Proto().variables),ncons=len(m.Proto().constraints))
# ---------- (b) Gurobi MIP, unary expansion of s_ij ----------
def gurobi_unary_G(D,M,theta,s2,tlim=30,threads=2):
    import gurobipy as gp; from gurobipy import GRB
    n,d=D.shape; A,hD,pairs,c=prep(D,theta,s2); u=np.exp(-theta*np.arange(2*d+1))
    m=gp.Model(); m.Params.OutputFlag=0; m.Params.TimeLimit=tlim; m.Params.Threads=threads
    m.Params.MIPGap=0; m.Params.MIPGapAbs=1e-9
    z=m.addVars(d,M,vtype=GRB.BINARY)
    for k in range(d): m.addConstr(z.sum(k,'*')==1)
    h=[d-gp.quicksum(z[k,int(D[i,k])] for k in range(d)) for i in range(n)]
    obj=0
    for (i,j) in pairs:
        lo=int(hD[i,j]) if i!=j else 0; S=range(lo,2*d+1)
        w=m.addVars(S,vtype=GRB.BINARY)
        m.addConstr(w.sum()==1); m.addConstr(gp.quicksum(s*w[s] for s in S)==h[i]+h[j])
        obj+=c[(i,j)]*gp.quicksum(u[s]*w[s] for s in S)
    m.setObjective(obj,GRB.MINIMIZE); t0=time.time(); m.optimize(); t=time.time()-t0
    x=np.array([max(range(M),key=lambda l:z[k,l].X) for k in range(d)]); v=var_at(x,D,A,theta)
    ub=min(1.0,1-m.ObjBound+1e-9)
    return dict(model='gurobi_unary',status=m.Status,time=t,val=v,ub=ub,width=ub-v,
                certified=(m.Status==GRB.OPTIMAL and ub-v<1e-6),nvars=m.NumVars,ncons=m.NumConstrs)
# ---------- (c) QuIP Prop.4 ALM: multilinear polynomial, AND-linearized ----------
def quip_poly(D,theta,s2):
    n,d=D.shape; A,hD,pairs,c=prep(D,theta,s2); e=np.exp(-theta); poly=defaultdict(float)
    for (i,j) in pairs:
        facs=[]
        for k in range(d):
            a,b=int(D[i,k]),int(D[j,k])
            if a==b: facs.append([((),e*e),(((k,a),),1-e*e)])
            else: facs.append([((),e*e),(((k,a),),e*(1-e)),(((k,b),),e*(1-e))])
        for combo in itertools.product(*facs):
            key=tuple(sorted(sum((t[0] for t in combo),()))); coef=c[(i,j)]*np.prod([t[1] for t in combo])
            poly[key]+=coef
    return poly,A
def quip_alm_G(D,M,theta,s2,tlim=30,threads=2,build_only=False):
    import gurobipy as gp; from gurobipy import GRB
    n,d=D.shape; t0=time.time(); poly,A=quip_poly(D,theta,s2); tb=time.time()-t0
    nmono=sum(1 for k in poly if len(k)>=2)
    if build_only: return dict(model='quip_alm',monomials=len(poly),aux=nmono,build=tb)
    m=gp.Model(); m.Params.OutputFlag=0; m.Params.TimeLimit=tlim; m.Params.Threads=threads
    m.Params.MIPGap=0; m.Params.MIPGapAbs=1e-9
    I=m.addVars(d,M,vtype=GRB.BINARY)
    for k in range(d): m.addConstr(I.sum(k,'*')==1)
    obj=0
    for key,coef in poly.items():
        if len(key)==0: obj+=coef
        elif len(key)==1: obj+=coef*I[key[0]]
        else:
            y=m.addVar(lb=0,ub=1)
            for v in key: m.addConstr(y<=I[v])
            m.addConstr(y>=gp.quicksum(I[v] for v in key)-(len(key)-1)); obj+=coef*y
    m.setObjective(obj,GRB.MINIMIZE); t1=time.time(); m.optimize(); t=time.time()-t1
    x=np.array([max(range(M),key=lambda l:I[k,l].X) for k in range(d)]); v=var_at(x,D,A,theta)
    ub=min(1.0,1-m.ObjBound+1e-9)
    return dict(model='quip_alm',status=m.Status,time=t,build=tb,val=v,ub=ub,width=ub-v,
                certified=(m.Status==GRB.OPTIMAL and ub-v<1e-6),nvars=m.NumVars,ncons=m.NumConstrs,monomials=len(poly))
def quip_monomial_count(D,M,batch=2_000_000):
    n,d=D.shape; base=M+1; keys=None
    pairs=[(i,j) for i in range(n) for j in range(i,n)]; buf=[]; tot=0
    for (i,j) in pairs:
        codes=np.zeros(1,dtype=np.int64)
        for k in range(d):
            a,b=int(D[i,k]),int(D[j,k]); opts=np.array([0,a+1] if a==b else [0,a+1,b+1],dtype=np.int64)
            codes=(codes[:,None]*base+opts[None,:]).ravel()
        buf.append(codes); tot+=len(codes)
        if tot>batch:
            arr=np.unique(np.concatenate(buf+([keys] if keys is not None else []))); keys=arr; buf=[]; tot=0
    if buf: keys=np.unique(np.concatenate(buf+([keys] if keys is not None else [])))
    return len(keys)
