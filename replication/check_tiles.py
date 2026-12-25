"""Audit the archived slabs independently. Use verify_tiles.py to rebuild the enclosures."""
import csv,json
from decimal import Decimal as D, getcontext
from pathlib import Path
getcontext().prec=60
base=Path(__file__).resolve().parent
profiles=[("first","uniform"),("second","uniform"),("first","G0"),("second","G0")]
# Published upper bounds in thousandths, ordered as in profiles.
claims={"map":[994,993,960,994], "local":[959,935,996,995],
        "middle":[963,891,743,709], "high":[857,807,694,680], "short":[777,756,614,633]}
def audit():
    if not __debug__: raise RuntimeError("Run Python without -O.")
    recs=json.loads((base/'results/tiles.json').read_text())
    scale=D(recs['scale'])
    certs=recs['certificates']
    with (base/'tiles.csv').open() as f:
        keys=list(csv.reader(f))[1:]
    assert scale==10000000 and len(certs)==len(keys)==70
    nslab=0
    for rec,key in zip(certs,keys):
        assert [rec['case']]+list(map(str,rec['key']))==key
        rule,ref,lo,hi,H,l,u,n,radius,steps=rec['key']
        assert 900<=l<u<=1000 and 100<=lo<hi<=200 and 500<=H<=1500 and steps>0
        ql,qu=rec['box']
        assert len(ql)==len(qu)==2
        for low,high in zip(ql,qu):
            assert len(low)==len(high)==9 and sum(low)<=scale<=sum(high)
            assert all(0<a<=b<=scale for a,b in zip(low,high))
        rows=[[D(v)/scale for v in row] for row in rec['slabs']]
        assert len(rows)==n and all(len(r)==8 and min(r)>=0 and r[5]>0 for r in rows)
        dt=D(H)/1000/n
        t=[chi*w*w for d,j,v,b,chi,w,z,r in rows]
        exposure=[v*w for d,j,v,b,chi,w,z,r in rows]
        z2=[]
        for i,(_,j,v,b,chi,w,z,r) in enumerate(rows):
            value=j*w+b*(dt*sum(t[:i+1])).sqrt()+dt*sum(exposure[i:])
            assert value<=z
            z2.append(value*value)
            ratio=(z2[-1]+dt*(sum(z2)+sum(t[:i+1]))).sqrt()/w
            assert ratio<=r<1
        assert max(r[-1] for r in rec['slabs'])==rec['upper']<int(scale)
        assert rec['upper']<=10000*claims[rec['case']][profiles.index((rule,ref))]
        nslab+=n
    assert nslab==1840
    # Subdivide at every endpoint in both coordinates. All boxes are closed.
    def cover(which,profile,x,y,radius,hmin):
        tiles=[r['key'] for r in certs if r['case']==which and tuple(r['key'][:2])==profile
               and r['key'][8]==radius and r['key'][2]>=x and r['key'][3]<=y]
        xs=sorted({x,y}|{k[i] for k in tiles for i in [2,3]})
        ys=sorted({900,1000}|{k[i] for k in tiles for i in [5,6]})
        ceiling=1500
        for left,right in zip(xs,xs[1:]):
            for low,high in zip(ys,ys[1:]):
                h=max((k[4] for k in tiles if k[2]<=left and k[3]>=right and k[5]<=low and k[6]>=high),default=0)
                assert h>=hmin, (which,profile,left,right,low,high)
                ceiling=min(ceiling,h)
        return ceiling
    caps=[]
    for p in profiles:
        caps.append([cover('map',p,x,x+10,3200,500) for x in range(100,200,10)])
        cover('local',p,115,125,3200 if p[1]=='uniform' else 16000,1000)
        cover('middle',p,140,160,9600,1000)
        cover('high',p,170,200,16000,1000)
        cover('short',p,150,200,16000,750)
    return list(zip(*caps))

if __name__=="__main__":
    rows=audit()
    with (base/'results'/'coverage.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['epsilon_low','epsilon_high','H_first_uniform','H_critical_uniform','H_first_G0','H_critical_G0'])
        for i,row in enumerate(rows):w.writerow([(10+i)/100,(11+i)/100]+[h/1000 for h in row])
    print("70 boxes, 1840 intervals, all coverage tests and published rounding bounds passed.")
    print("Map areas (%)",[(sum(col)-5000)/100 for col in zip(*rows)], "joint", (sum(map(min,rows))-5000)/100)
