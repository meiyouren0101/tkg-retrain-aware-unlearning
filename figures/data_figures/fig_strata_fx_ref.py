# Figure: under-/over-forgetting by repetition stratum (TeAST-ICEWS14, event 1%), diverging grouped bars.
# Data: strata_summary.json (mean of three original models; baselines: median and min-max over 10 methods).
import json,statistics as st,matplotlib
from matplotlib import font_manager as fm
matplotlib.use('Agg');import matplotlib.pyplot as plt;import numpy as np
for f in ['/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf','/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf','/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf']:
    fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'TeX Gyre Termes','mathtext.fontset':'stix','font.size':8,'axes.linewidth':0.6,
  'axes.edgecolor':'#3A3F4A','xtick.color':'#2b2a28','ytick.color':'#2b2a28','xtick.major.width':0.6,'ytick.major.width':0.6,
  'pdf.fonttype':42})
import csv
R=list(csv.DictReader(open('/mnt/user-data/uploads/cluade/tkg_unlearning/trainfilter_FX_report/summary/fig3_teast_strata.csv')))
bins=['0','1-5','6-20','>20'];lab=['$n_R=0$','$1$–$5$','$6$–$20$','$>20$']
import json
RR=json.load(open('/home/claude/nr/retrain_ref.json'))['teast|event_0.01']['strata']
def v(series,b,k): return 100*float([r for r in R if r['series']==series and r['stratum']==b][0][k])
med_u=[v('ten_median',b,'under') for b in bins]; med_o=[v('ten_median',b,'over') for b in bins]
rng_u=[[v('ten_minimum',b,'under'),v('ten_maximum',b,'under')] for b in bins]
series=[('Baselines (median, range of 10)','#F29111',med_u,med_o,rng_u,None),
        ('Ours','#1F7FE5',[v('FX',b,'under') for b in bins],[v('FX',b,'over') for b in bins],None,None),
        ('Held-out retrain','#14A06A',[100*RR[b][0] for b in bins],[100*RR[b][1] for b in bins],None,None),
        ('Oracle interval','#E36BAE',[v('historical_oracle',b,'under') for b in bins],[v('historical_oracle',b,'over') for b in bins],None,None)]
x=np.arange(4);w=0.2
fig,ax=plt.subplots(figsize=(3.33,2.0))
for k,(name,c,u,o,ru,ro) in enumerate(series):
    xx=x+(k-1.5)*w
    ax.bar(xx,u,w*0.92,color=c,edgecolor='white',linewidth=0.4,label=name,zorder=3)
    ax.bar(xx,[-v for v in o],w*0.92,color=c,alpha=0.45,edgecolor='white',linewidth=0.4,zorder=3)
    if ru:
        ax.errorbar(xx,u,yerr=[[a-min(r) for a,r in zip(u,ru)],[max(r)-a for a,r in zip(u,ru)]],fmt='none',ecolor='#7A4300',elinewidth=0.6,capsize=1.5,zorder=4)
ax.axhline(0,color='#2b2a28',lw=0.6,zorder=5)
ax.set_xticks(x);ax.set_xticklabels(lab);ax.tick_params(axis='x',length=0,pad=2)
ax.set_ylim(-22,60);ax.set_yticks([-20,-10,0,20,40,60]);ax.set_yticklabels(['20%','10%','0','20%','40%','60%'])
ax.set_ylabel('Share of deleted queries',labelpad=2)
ax.grid(axis='y',color='#E3ECF6',lw=0.5,zorder=0)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.text(3.45,58,'under-forgotten ↑',ha='right',va='top',fontsize=7.5,style='italic',color='#3B5B85')
ax.text(3.45,-21,'over-forgotten ↓',ha='right',va='bottom',fontsize=7.5,style='italic',color='#3B5B85')
# direct labels on the key contrast (n_R = 0)
ax.text(x[0]-1.5*w,series[0][2][0]-7,f"{series[0][2][0]:.0f}%",ha='center',va='top',fontsize=6.5,color='#5C3300')
ax.text(x[0]-0.5*w,series[1][2][0]+1.2,f"{series[1][2][0]:.0f}%",ha='center',va='bottom',fontsize=7,color='#1559A8')
ax.text(x[0]-0.5*w,-series[1][3][0]-1.0,f"{series[1][3][0]:.0f}%",ha='center',va='top',fontsize=7,color='#1559A8')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,1.27),ncol=2,frameon=False,fontsize=7,handlelength=1.0,columnspacing=0.9,handletextpad=0.4)
fig.subplots_adjust(left=0.16,right=0.99,top=0.82,bottom=0.12)
fig.savefig('figures/fig_strata_v2.pdf');fig.savefig('figures/fig_strata_v2.png',dpi=300)
