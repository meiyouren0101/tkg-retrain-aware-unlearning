import csv,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D='/mnt/user-data/uploads/cluade/tkg_unlearning/final_all_report/derived/'
r=sorted([x for x in csv.DictReader(open(D+'F5_sequences_continued.csv',encoding='utf-8-sig')) if x['scope'].startswith('ordered')],key=lambda x:int(x['step']))
steps=[int(x['step']) for x in r]
S={'RAU':{'cur':[float(x['RAU']) for x in r],'curw':[float(x['weighted_gap']) for x in r],'cum':[float(x['cum_gap']) for x in r],'cumw':[float(x['cum_weighted_gap']) for x in r]},
   'RAU (recal. after 5; orig. filter)':{'cur':[float(x['historical_recalibrated_gap']) for x in r],'curw':[float(x['historical_recalibrated_weighted_gap']) for x in r],'cum':[float(x['historical_recalibrated_cum_gap']) for x in r],'cumw':[float(x['historical_recalibrated_cum_weighted_gap']) for x in r]}}
for m in ['FT','NegGrad+','SSD']:
    b=[json.loads(x['reuse_baselines'])[m] for x in r]
    S[m]={'cur':[v['gap'] for v in b],'curw':[v['weighted'] for v in b],'cum':[v['cum_gap'] for v in b],'cumw':[v['cum_weighted_gap'] for v in b]}
sty={'RAU':('#1F7FE5','o'),'RAU (recal. after 5; orig. filter)':('#14A06A','s'),'FT':('#F29111','^'),'NegGrad+':('#E36BAE','D'),'SSD':('#7E57C2','v')}
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(1,2,figsize=(7.0,2.15))
for a,(k,kw,title) in zip(ax,[('cur','curw','(a) Current request'),('cum','cumw','(b) All deleted so far')]):
    for m,(c,mk) in sty.items():
        if m.startswith('RAU (recal') and k=='cur': pass
        a.plot(steps,S[m][kw],color=c,marker=mk,ms=4,lw=1.6,label=m)
        a.plot(steps,S[m][k],color=c,lw=1.0,ls='--',alpha=0.7)
    a.set_title(title,fontsize=10); a.set_xlabel('Deletion request'); a.set_xticks(steps); a.grid(color='#E3ECF6',lw=0.5)
ax[0].set_ylabel('Gap $G$')
h,l=ax[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=5,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,0.11,1,1))
fig.savefig('figures/fig_seq.pdf'); fig.savefig('figures/fig_seq.png',dpi=200)
print('step1',S['RAU']['cur'][0],'w10/1',S['RAU']['curw'][-1]/S['RAU']['cur'][0],'raw10/1',S['RAU']['cur'][-1]/S['RAU']['cur'][0],'cumw',S['RAU']['cumw'][-1]/S['RAU']['cur'][0],'cum',S['RAU']['cum'][-1]/S['RAU']['cur'][0])
