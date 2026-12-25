"""Reproduce the certified area in the article. Each step is a closed box."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from check_tiles import audit
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.labelcolor':'#182838',
                     'xtick.color':'#243443','ytick.color':'#243443','xtick.labelsize':9,'ytick.labelsize':9})
caps=np.array(audit()).T/1000
fig,axs=plt.subplots(2,2,figsize=(7.28,5.15),sharex=True,sharey=True)
fig.subplots_adjust(left=.117,bottom=.206,right=.975,top=.93,hspace=.31,wspace=.115)
edges=np.arange(10,21)/100
colors=['#236285','#ad442d']
grey='#e6e9ec'
for i,(ax,H) in enumerate(zip(axs.flat,caps)):
    c=colors[i%2]
    ax.set_facecolor(grey)
    yy=np.repeat(edges,2)[1:-1]
    ax.fill_betweenx(yy,.5,np.repeat(H,2),color=c,linewidth=0)
    ax.plot(np.repeat(H,2),yy,color='#102f43',lw=1)
    ax.set(xlim=(.5,1.5),ylim=(.1,.2),xticks=[.5,.75,1,1.25,1.5],yticks=np.arange(10,21,2)/100)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(length=2.5,width=.65,pad=3)
    ax.grid(which='major',axis='both',color='white',linewidth=.65,alpha=.45)
    for spine in ax.spines.values():spine.set_color('#526271');spine.set_linewidth(.6)
    ax.scatter([1],[.12],s=78,marker='*',c='#ffd570',edgecolors='#182838',lw=.72,zorder=7)
    ax.set_title('('+chr(97+i)+') '+['First','Critical'][i%2]+' price, '+['uniform','Gaussian'][i//2],loc='left',
                 color='#182838',fontsize=10.4,fontweight='semibold',pad=6)
    ax.text(.037,.912,f'{100*(H.mean()-.5):g}% of window',color='white',ha='left',va='center',transform=ax.transAxes,fontsize=9.4)
fig.text(.021,.575,r'Regularization scale $\varepsilon$',ha='center',va='center',rotation=90,fontsize=10.5)
fig.text(.543,.115,r'Expected opportunities $H$',ha='center',fontsize=10.5)
fig.legend(handles=[Patch(facecolor=colors[0],label='First price'),Patch(facecolor=colors[1],label='Critical price'),
                    Patch(facecolor=grey,edgecolor='#687585',lw=.55,label='Outside displayed certificates'),
                    Line2D([],[],marker='*',color='#182838',markerfacecolor='#ffd570',lw=0,markersize=10,label='Benchmark')],
           ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.51,.013),fontsize=9.1,columnspacing=1.5,handletextpad=.53,handlelength=1.45)
fig.savefig(Path(__file__).parent/'figures'/'coverage.pdf',bbox_inches='tight',pad_inches=.05)
