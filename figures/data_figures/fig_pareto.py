import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.linewidth':0.6,'xtick.major.width':0.5,'ytick.major.width':0.5})
D=pd.read_csv('pareto_points.csv')
names={'tnt14':'TNTComplEx-ICEWS14','tcomplex':'TComplEx-ICEWS14','teast':'TeAST-ICEWS14','icews0515':'TNTComplEx-ICEWS05-15','tc0515':'TComplEx-ICEWS05-15','yago15k':'TNTComplEx-YAGO15k','tero':'TeRo-ICEWS14'}
C={'ours':'#1F7FE5','rb':'#F29111','base':'#F29111','kt':'#14A06A'}
fig,axs=plt.subplots(2,4,figsize=(7.0,3.3))
for ax,ds in zip(axs.flat,names):
    g=D[D.ds==ds]
    for fam,mk,lab in [('kt','s','Original-model threshold target (KT)'),('rb','^','Baselines with our retain+KL terms\n(TeRo: original baselines)'),('base','^','Baselines with our retain+KL terms\n(TeRo: original baselines)')]:
        h=g[g.family==fam]
        if len(h): ax.scatter(h.du,h.gap,s=10,marker=mk,facecolor='none',edgecolor=C[fam],linewidth=0.7,label=lab)
    r=g[g.family=='ours'].sort_values('du')
    ax.plot(r.du,r.gap,'-o',color=C['ours'],ms=3.2,lw=1.2,mec='white',mew=0.5,label='RAU (learning-rate grid)',zorder=5)
    ax.set_xscale('symlog',linthresh=0.01,linscale=1.2); ax.set_xlim(left=0)
    ax.axvline(0.01,color='#E36BAE',lw=0.8,ls='--',zorder=2)
    ax.set_title(names[ds],fontsize=7,color='#2b2a28'); ax.grid(color='#E3ECF6',lw=0.4)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6,colors='#3c3b38')
for ax in axs[1,:]: ax.set_xlabel(r'$|\Delta$MRR$|$ (validation, dev request)',fontsize=6.5)
for ax in axs[:,0]: ax.set_ylabel('dev gap $G$',fontsize=6.5)
ax=axs.flat[-1]; ax.axis('off')
h,l=[],[]
order=['RAU (learning-rate grid)']
for a in axs.flat[:-1]:
    for hh,ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
idx=sorted(range(len(l)),key=lambda i:(l[i]!='RAU (learning-rate grid)',i)); h=[h[i] for i in idx]; l=[l[i] for i in idx]
ax.legend(h,l,loc='center',frameon=False,fontsize=6.3,handlelength=1.6)
ax.text(0.5,0.08,'pink dashed line: utility threshold 0.01\nx axis linear below 0.01, logarithmic above',ha='center',fontsize=6,color='#3c3b38',transform=ax.transAxes)
fig.tight_layout(pad=0.4,w_pad=0.6,h_pad=0.8)
fig.savefig('figures/fig_pareto.pdf'); fig.savefig('figures/fig_pareto.png',dpi=200)
