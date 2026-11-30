import csv,statistics as st,collections; from paperstyle import *
R="/mnt/user-data/uploads/cluade/tkg_reports_20261114_220200/最终全量包/summary/"
g=collections.defaultdict(list)
for x in csv.DictReader(open(R+'supp.csv')):
  c=x['configuration']
  if '__q' in c:
    de,b=c.split('__');q,k=b[1:].split('_k');g[(de,float(q),int(k))].append(float(x['gap']))
full={'event_0.01':0.382,'pattern_0.01':0.548};best={'event_0.01':0.727,'pattern_0.01':1.338}
for de in full: g[(de,1.0,5)]=[full[de]]
Q=[0.1,0.25,0.5,1.0];C=['#9CCBF7','#5AA6F0','#1F7FE5','#0F4FA8']
fig,axs=plt.subplots(1,2,figsize=(3.33,1.8))
for ax,de,t in zip(axs,('event_0.01','pattern_0.01'),('(a) Event','(b) Pattern')):
  grid(ax)
  ax.axhline(best[de],color=BASE,ls='--',lw=1,zorder=1)
  ax.text(5.25,best[de]*0.97,'best baseline',color=BASE_D,fontsize=6.5,va='top',ha='right')
  for q,c in zip(Q,C):
    ks=[1,3,5];ax.plot(ks,[st.mean(g[(de,q,k)]) for k in ks],color=c,lw=1.4,marker='o',ms=3,mec='white',mew=0.5,zorder=3,label=f'{int(q*100)}%')
  ax.set_xticks([1,3,5]);ax.set_xlim(0.7,5.3);ax.set_ylim(0,best[de]*1.15);ax.set_title(t,loc='left',pad=2)
  ax.set_xlabel('Retrainings per request ($K$)',labelpad=1.5)
axs[0].set_ylabel('Gap $G$',labelpad=1.5)
h,l=axs[0].get_legend_handles_labels()
fig.text(0.13,0.955,'Calibration queries used:',fontsize=7,va='center')
fig.legend(h,l,loc='center left',ncol=4,frameon=False,bbox_to_anchor=(0.43,0.955),handlelength=1.2,columnspacing=0.7,handletextpad=0.3)
fig.subplots_adjust(left=0.13,right=0.98,top=0.82,bottom=0.21,wspace=0.3)
save(fig,'figures/fig_budget')
