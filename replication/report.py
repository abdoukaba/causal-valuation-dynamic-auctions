"""Generate figure and audit results from the saved numerical files."""
from experiment import Model,RES,FIG
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import csv,json,sys,scipy,matplotlib

def read(path):
    with (RES/path).open() as f:
        return list(csv.DictReader(f))

def verify():
    messages=[]
    eq=read('equilibrium.csv')
    cert=json.loads((RES/'certified_examples.json').read_text())
    extra=json.loads((RES/'bid_refinement.json').read_text())
    reg=read('regularizers.csv'); ref=read('refinement.csv')
    assert (len(eq),len(cert),len(extra),len(reg),len(ref))==(8,2,2,6,18)
    budget=read('budgets.csv'); commitments=read('commitments.csv')
    assert len(budget)==6 and len(commitments)==54
    sharper=read('certificate_examples.csv')
    assert len(sharper)==8
    for r in eq+cert+extra+reg+ref+budget+sharper:
        assert float(r['residual'])<2e-8
        assert float(r['budget_identity'])<1e-10
        assert float(r['gap'])>=-1e-10
        assert abs(float(r['gap'])-float(r['monetary_br'])+float(r['profit']))<1e-10
    for r in budget:
        mx=max(float(z['profit']) for z in commitments if z['mechanism']==r['mechanism'] and z['initial_budget']==r['initial_budget'])
        assert abs(mx-float(r['best_commitment']))<1.e-10 and mx<=float(r['monetary_br'])+1e-10
    messages.append('PASS: projected response residuals, payment accounting, monetary best-response gains and commitment evaluations.')
    sel=read('selection.csv')
    assert len(sel)==16
    for r in sel:
        assert abs(float(r['winner_value'])-float(r['unconditional_value'])-float(r['within'])-float(r['between']))<1e-10
    messages.append('PASS: 16 within-regime and between-regime decompositions.')
    for mech in ['first','second']:
        m=Model(mechanism=mech)
        for s in range(2):
            for t in range(2):
                for a in range(m.A+1):
                    for j in range(m.A+1):
                        focal=m.mark[s,a,t,j]
                        rival=m.mark[t,j,s,a]
                        assert np.isclose(focal.sum(),1)
                        assert np.isclose(2-focal[0]-rival[0],float(a>0 or j>0))
                        assert np.isclose(focal[a+2:].sum(),0)
        q=np.full((2,m.A+1),.5/(m.A+1))
        l,r,k=m.kernels(q)
        for a,marks in enumerate(k):
            assert np.allclose(sum(np.asarray(K.sum(1)).ravel() for _,K,_ in marks),1)
            assert np.allclose(sum(K@m.p for _,K,_ in marks),m.p)
        ps,v=m.backward([(l,r,k)]*m.M)
        assert all(np.allclose(p.sum(-1),1) for p in ps)
        assert all(np.allclose(p*np.logical_not(m.feas[:,None,:]),0) for p in ps)
    messages.append('PASS: one winner when any bid is positive, payment feasibility, interpolation at posterior means, Gibbs feasibility.')
    sim=read('finite.csv'); reps=read('finite_replications.csv'); fresh=read('poisson.csv')
    assert (len(sim),len(reps),len(fresh))==(6,180,2)
    for r in sim:
        z=[x for x in reps if x['mechanism']==r['mechanism'] and x['N']==r['N']]
        assert len(z)==30
        for key in ('profit','spend','wins','posterior_variance'):
            vals=np.array([float(x[key]) for x in z])
            assert abs(float(r[key])-vals.mean())<1.e-12
            assert abs(float(r[key+'_se'])-vals.std(ddof=1)/np.sqrt(len(vals)))<1.e-12
    messages.append('PASS: all matched-population means and standard errors recomputed from 180 pilot simulations.')
    from finite_precision import summarize
    summarize()
    diag=read('poisson_projection.csv')
    for rule in ['first','second']:
        r=[v for v in diag if v['mechanism']==rule]
        assert len(r)==4
        for key in ['frozen','endogenous','difference']:
            assert np.ptp([float(v[key]) for v in r])<3e-9
        for v in r:
            assert abs(float(v['frozen'])+float(v['difference'])-float(v['endogenous']))<1e-14
    messages.append('PASS: new 24,576 matched markets, 64 independent-campaign blocks and 8 Poisson forward diagnostics.')
    messages.append('Python '+sys.version.split()[0]+', NumPy '+np.__version__+', SciPy '+scipy.__version__+', Matplotlib '+matplotlib.__version__)
    (RES/'numerical_checks.txt').write_text('\n'.join(messages)+'\n')
    print('\n'.join(messages))

def graphics():
    sim=read('matched_precision.csv'); fresh=read('independent_precision.csv'); ref=read('refinement.csv')
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#86929c','axes.labelcolor':'#18232b','xtick.color':'#36424e',
                         'ytick.color':'#36424e','pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(8.55,3.55))
    ax[1].axhline(0,color='#68757b',linestyle='--',linewidth=1,zorder=1)
    for mech,color,label,marker,offset in [('first','#174f77','First price','o',-.075),('second','#9e422d','Critical price','s',.075)]:
        rr=sorted([r for r in ref if r['mechanism']==mech and r['time_cells']=='24' and r['belief_nodes']=='41'],key=lambda r:int(r['positive_bids']))
        assert [int(r['positive_bids'])+1 for r in rr]==[5,9,17,33]
        ax[0].plot(np.arange(4),[float(r['profit']) for r in rr],color=color,marker=marker,lw=1.6,ms=5,label=label)
        simr=[r for r in sim if r['mechanism']==mech]
        freshrow=next(r for r in fresh if r['mechanism']==mech)
        differences=[1000*(float(r['profit'])-float(freshrow['profit'])) for r in simr]
        err=[1960*np.hypot(float(r['profit_se']),float(freshrow['profit_se'])) for r in simr]
        ax[1].errorbar(np.arange(3)+offset,differences,yerr=err,fmt=marker,ms=5,capsize=3,color=color,linewidth=1.35)
    ax[0].set_xticks(range(4),[5,9,17,33])
    ax[0].set(xlabel='Bid levels including abstention',ylabel='Profit per campaign',ylim=(.039,.094),xlim=(-.28,3.28))
    ax[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax[0].legend(frameon=False,loc='center',ncol=2,fontsize=9,handletextpad=.45,columnspacing=1.2)
    ax[1].set_xticks(range(3),['128','512','2,048'])
    ax[1].set(xlabel='Matched population size',ylabel='Profit difference (× 1,000)',xlim=(-.45,2.45),ylim=(-.635,.485))
    ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    for a in ax:
        a.grid(axis='y',alpha=.21,linewidth=.7)
        a.set_axisbelow(True)
    for axis,lab in zip(ax,['(a)','(b)']):
        axis.set_title(lab,loc='left',fontweight='bold',fontsize=10,pad=3)
    fig.tight_layout(pad=.4,w_pad=2)
    fig.savefig(FIG/'numerics.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
if __name__=='__main__':
    verify()
    graphics()
