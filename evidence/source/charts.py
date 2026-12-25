"""Create vector figures from aggregate results. No individual data needed."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from pathlib import Path
src=Path('results')
fig=Path('figures');fig.mkdir(exist_ok=True)
navy='#16354b'; sea='#007768'; ochre='#b44d1d'; light='#d6e0e5'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':navy,'xtick.color':navy,'ytick.color':navy,
                     'axes.labelcolor':navy,'pdf.fonttype':42,'axes.titlelocation':'left','axes.titleweight':'bold',
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
                     'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
a=pd.read_csv(src/'contrasts.csv')
b=pd.read_csv(src/'family.csv')
f,ax=plt.subplots(figsize=(7.1,3.02))
ax.axvline(0,color=navy,lw=1)
ax.grid(axis='x',color=light,lw=.6)
ticks=[(5,1),(20,4),(100,20),(500,100),(20,2),(20,10)]
for i,(T,K) in enumerate(ticks):
    base=a.query("estimator=='aipw' and policy=='dr_dp' and comparator=='dr_fixed' and horizon==@T and slots==@K").iloc[0]
    tuned=b.query("objective=='score' and score=='dr' and horizon==@T and slots==@K").iloc[0]
    for j,(r,c,m,n) in enumerate([(base,ochre,'o','Quota percentile'),(tuned,sea,'s','Optimized fixed cutoff')]):
        ax.errorbar(r['mean'],5-i+.15-.30*j,xerr=r['hi']-r['mean'],fmt=m,color=c,ms=5,capsize=2,lw=1.5,label=n if not i else None)
ax.set_yticks(range(6),[f'{k} of {t}' for t,k in ticks[::-1]])
ax.set_xticks(np.arange(-4,17,4));ax.set_xlim(-4.35,16.3)
ax.set_xlabel('Dynamic minus fixed, conversions per 100,000 arrivals',labelpad=7)
ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,.99),columnspacing=2,handletextpad=.3)
ax.axhline(1.5,color=light,lw=.75)
f.subplots_adjust(left=.16,right=.975,bottom=.20,top=.86)
f.savefig(fig/'horizons.pdf');plt.close(f)
r=pd.read_csv(src/'saturation.csv')
f,aa=plt.subplots(1,2,figsize=(7.1,2.77),sharey=True)
for ax,(rule,title) in zip(aa,[('first','First price'),('second','Critical price')]):
    x=r.query("rule==@rule and M==48")
    for col,name,color,m in [('pilot','Within-market gap',navy,'o'),('spill','Effect on uninformed',ochre,'s'),('total','Population gain',sea,'D')]:
        ax.plot(100*x.alpha,1000*x[col],marker=m,color=color,label=name,ms=4,lw=1.6)
    ax.axhline(0,lw=.75,color=navy);ax.grid(axis='y',color=light,lw=.6)
    ax.set_xticks([0,25,50,75,100]);ax.set_yticks([-1,0,1,2,3,4]);ax.set_title(title,fontsize=11,pad=3)
    ax.set_xlabel('Share informed (%)')
aa[0].set_ylabel('Profit per campaign × 1,000')
f.legend(*aa[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9.6,columnspacing=1.6,handlelength=1.2)
f.subplots_adjust(left=.083,right=.975,top=.875,bottom=.305,wspace=.13)
f.savefig(fig/'adoption.pdf');plt.close(f)
