"""Secondary estimates from Waisman et al. (2024 preprint, arXiv:1903.11198v4).
Inputs are public Table 4 coefficients and robust interaction standard errors,
not user-level observations. The units are SKU visits per 1,000 users.
"""
import numpy as np,pandas as pd
from scipy.stats import norm
from pathlib import Path
src=Path(__file__).parent
d=pd.read_csv(src/'jd_inputs.csv')
assert list(d.campaign)==list(range(1,17))
d['observed_mix']=1000*(d.beta+.7*d.delta)
d['rival_on']=1000*(d.beta+d.delta)
d['difference']=300*d.delta
d['se']=300*d.se_delta
d['change_sign']=d.observed_mix*d.rival_on<0
d['lo']=d.difference-norm.ppf(.975)*d.se
d['hi']=d.difference+norm.ppf(.975)*d.se
d['p']=2*norm.sf(abs(d.delta/d.se_delta))
order=np.argsort(d.p.to_numpy())
d['holm']=0.
d.loc[order,'holm']=np.minimum(1,np.maximum.accumulate(d.p.to_numpy()[order]*np.arange(len(d),0,-1)))
assert np.allclose(d.difference,d.rival_on-d.observed_mix)
print(d[['campaign','observed_mix','rival_on','difference','se','holm']].round(3).to_string(index=False))
print(abs(d.difference).median(), d.campaign[d.change_sign].tolist())
Path('results').mkdir(exist_ok=True)
d.to_csv('results/rival.csv',index=False)
