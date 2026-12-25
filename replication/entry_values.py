"""Decompose the monetary pilot effect against the hidden flow. Run in replication/.
Only the focal campaign changes. Rivals use the uniform KL policy.
Budget commitments ignore auction feedback except for debits.
"""
import numpy as np
from experiment import Model,RES
import csv,sys
def commitments(g,q):
    # All targets, true qualities and budget balances. No belief grid here.
    t=np.arange(g.A+1)[:,None]
    b=np.arange(g.B+1)
    clipped=np.minimum(t,b)
    debit=np.maximum(np.arange(g.A+2)-1,0)
    nxt=np.maximum(b[:,None]-debit,0)
    J=np.zeros((2,g.A+1,g.B+1))
    for x in range(g.M-1,-1,-1):
        m=np.einsum('sarmj,rm->saj',g.mark,q[x])
        u=np.einsum('sarm,rm->sa',g.rew,q[x])
        V=u[:,clipped]+np.sum(m[:,clipped,:]*J[:,:,nxt],axis=-1)
        J=(1-g.arr)*J+g.arr*V
    return J[:,:,-1]
def calculate(rule,M,P):
    h=Model(mechanism=rule,M=M,P=P)
    d=Model(mechanism=rule,M=M,P=P,disclose=True)
    q,pi,k,st=h.solve(tol=1.e-10)
    mon,vm=h.backward(k,monetary=True)
    v=commitments(h,q)
    tar=v.mean(0).argmax()
    low,high=v.argmax(1)
    policy=np.eye(h.A+1)[np.minimum(tar,np.arange(h.B+1))]
    policy=np.broadcast_to(policy[:,None,:],pi[0].shape)
    _,s=h.forward(k,[policy]*M)
    assert abs(s['profit']-v[:,tar].mean())<1.e-10
    row=dict(mechanism=rule,M=M,P=P,target=h.h*tar,low_target=h.h*low,high_target=h.h*high)
    for label,model,commit in [('hidden',h,v.mean(0).max()),('informed',d,v.max(1).mean())]:
        _,stats=model.forward(k,pi)
        _,best=model.forward(k,mon)
        B=best['profit'];V=stats['profit'];kl=stats['kl']
        assert abs(B-(model.initial*vm[0]).sum())<1.e-11
        assert B>=max(commit,V)-1.e-11
        for key,a in dict(C=commit,B=B,A=B-commit,L=B-V,M=V,utility=V-model.eps*kl).items():
            row[label+'_'+key]=a
    for name in ('C','B','A','L','M','utility'):
        row['diff_'+name]=row['informed_'+name]-row['hidden_'+name]
    return row
def verify(rows):
    with open(RES/'causal_disclosure.csv') as file:
        orig=list(csv.DictReader(file))
    assert len(rows)==len(orig)==4
    for row in rows:
        get=lambda k:float(row[k])
        a=next(x for x in orig if x['mechanism']==row['mechanism'] and int(x['time_cells'])==int(row['M']))
        for key in ('hidden','informed'):
            assert min(get(key+'_A'),get(key+'_L'))>=-1.e-10
        assert get('diff_C')>=-1.e-10 and get('diff_utility')>=-1.e-10
        for name in ('C','B','A','L','M','utility'):
            assert abs(get('diff_'+name)-get('informed_'+name)+get('hidden_'+name))<1.e-10
        assert abs(float(a['profit_direct'])-get('diff_M'))<1.e-10
        assert abs(float(a['utility_direct'])-get('diff_utility'))<1.e-10
        change=get('diff_C')+get('diff_A')-get('diff_L')
        assert abs(change-get('diff_M'))<1.e-11
        assert abs(change+float(a['profit_feedback'])-float(a['profit_total']))<1.e-10
        print(row['mechanism'],row['M'],*[f"{get('diff_'+k):+.9f}" for k in ('C','A','L','M','utility')])
if __name__=='__main__':
    path=RES/'entry_values.csv'
    if '--check' not in sys.argv:
        rows=[calculate(rule,m,p) for m,p in [(24,41),(48,81)] for rule in ('first','second')]
        verify(rows)
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with path.open() as f:
        verify(list(csv.DictReader(f)))
