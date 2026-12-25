"""Audit included aggregates. No raw-data access or network needed."""
from pathlib import Path
import subprocess as sp
import os,json,sys
import numpy as np,pandas as pd
def main():
    if not __debug__:raise SystemExit("Assertions must be enabled")
    root=Path(__file__).resolve().parent
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    for folder,files in [('evidence',['source/check.py']),('replication',[
            'verify_disclosure.py --check','causal_disclosure.py --check','entry_values.py --check','check_causal.py',
            'check_tiles.py','check_ratios.py','check_budget_ratios.py','check_horizons.py'])]:
        for cmd in files:
            print(folder,cmd,flush=True)
            result=sp.run([sys.executable,*cmd.split()],cwd=root/folder,capture_output=True,text=True)
            if result.returncode:
                print(result.stdout[-1500:],result.stderr[-1100:]);result.check_returncode()
    def read(rel):return pd.read_csv(root/rel)
    a=read('evidence/results/saturation.csv')
    b=read('replication/results/entry_values.csv')
    c=read('replication/results/causal_disclosure.csv')
    assert set(a.alpha)=={0,.10,.25,.50,.70,.75,.9,1}
    for _,v in b.iterrows():
        g=a[(a.rule==v.mechanism)&(a.M==v.M)&(a.P==v.P)].sort_values('alpha')
        assert len(g)==8 and max(g.residual)<1.e-10
        assert np.allclose(g.population,g.hidden+g.alpha*g.pilot,rtol=0,atol=1.e-12)
        h=g.iloc[0];j=g.iloc[-1]
        z=c[(c.mechanism==v.mechanism)&(c.time_cells==v.M)].iloc[0]
        np.testing.assert_allclose([h.hidden,h.informed,j.informed,j.informed-h.informed],
            [z.profit_hidden,z.profit_tagged,z.profit_all,z.profit_feedback],rtol=0,atol=1.e-10)
        delta=v.diff_C+v.diff_A-v.diff_L
        assert abs(delta-h.pilot)<1.e-10
        assert abs(delta+j.spill+(j.pilot-h.pilot)-j.total)<1.e-10
        print(v.mechanism,v.M,'pilot',round(h.pilot,8),'feedback',round(j.total-delta,8),
              'total',round(j.total,8),'offset percentage',round(100*(1-j.total/delta),3))
    print("Archive checks passed. These checks use stored estimates and enclosures.")
if __name__=='__main__':main()
