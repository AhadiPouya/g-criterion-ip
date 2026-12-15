import json
from rowgen import rowgen
from spectral import L_n
cfgs=[(4,2,7),(4,2,8),(5,2,7),(5,2,8),(3,3,7),(3,3,8),(6,2,6),(3,4,6),(4,3,6)]
out=[]
for d,M,n in cfgs:
    for th in [0.1,0.3,0.6]:
        r=rowgen(d,M,th,n,chunk=50000); r['Ln']=L_n(d,M,th,n); out.append(r)
        print({k:(round(float(v),5) if not isinstance(v,int) else v) for k,v in r.items()},flush=True)
        json.dump(out,open('rowgen_big.json','w'),default=float)
