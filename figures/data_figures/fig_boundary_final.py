# Figure 6 (boundary diagnostic), redrawn 2026-11-22 from final_all_report/derived/fig6_data.csv (training-split pipeline).
# Source: VX figure6.csv (FT, noise floor, completion-model points) + VX table17_regcn.csv (RE-GCN: RAU 'full' and 'oracle' gaps),
# because figure6.csv carried stale RE-GCN RAU/oracle values. Gains = (FT - G)/FT; headroom = (FT - oracle)/FT; ratio = FT / NF.
# Hollow marker: RAU violates the utility constraint (RE-GCN-YAGO pattern, |dMRR| = 0.017).
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperstyle import *
from scipy.stats import spearmanr
S = '/mnt/user-data/uploads/cluade/tkg_unlearning/final_all_report/derived/'
pts = []
for r in csv.DictReader(open(S + 'fig6_data.csv', encoding='utf-8-sig')):
    if r['row_type'] != 'point': continue
    FT = float(r['FT']); G = float(r['gate']); O = float(r['oracle']); NF = float(r['noise'])
    pts.append(dict(fam=r['family'], dl=r['deletion'], name=r['setting'], gain=(FT - G) / FT, head=(FT - O) / FT, ratio=FT / NF, ok=(r.get('gate_utility_mark','') != '†')))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'fig_boundary_diagnostic_data.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(pts[0].keys())); w.writeheader(); w.writerows(pts)
print('spearman headroom-gain (18):', round(spearmanr([p['head'] for p in pts], [p['gain'] for p in pts])[0], 3))
print('spearman ratio-gain (18):', round(spearmanr([p['ratio'] for p in pts], [p['gain'] for p in pts])[0], 3))
for p in pts:
    if p['fam'] == 'extrapolation': print(p['name'], p['dl'], 'gain %.3f head %.3f ratio %.2f ok %s' % (p['gain'], p['head'], p['ratio'], p['ok']))

C = {'interpolation': OURS, 'extrapolation': BASE}; M = {'event': 'o', 'pattern': '^'}
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
for ax, key, xl, t in ((axs[0], 'head', 'Oracle headroom over FT', '(a)'), (axs[1], 'ratio', 'FT gap / retraining noise floor', '(b)')):
    ax.axhline(0, color=INK, lw=0.5, zorder=1); grid(ax, 'both')
    for p in pts:
        col = C[p['fam']]
        ax.scatter(p[key], p['gain'], s=16 if p['ok'] else 22, marker=M[p['dl']], facecolor=col if p['ok'] else 'white',
                   edgecolor=col if not p['ok'] else 'white', linewidth=1.1 if not p['ok'] else 0.5, zorder=3 if p['ok'] else 5)
    ax.set_xlabel(xl, labelpad=1.5); ax.set_title(t, loc='left', pad=2)
axs[1].set_xlim(0.8, 5.5)
axs[1].axvspan(0.8, 1.75, color=TINT, alpha=1, lw=0, zorder=0)
axs[1].axvline(1.75, color=MUTED, lw=0.7, ls='--', zorder=1)
for p in pts:
    if p['fam'] == 'extrapolation' and 'YAGO' in p['name'] and p['dl'] == 'pattern':
        axs[1].annotate('RE-GCN-YAGO', (p['ratio'], p['gain']), xytext=(5, -2), textcoords='offset points', fontsize=6.3, color=BASE_D, va='center')
axs[0].set_ylabel('Gain of ours over FT', labelpad=1.5)
pf = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
axs[0].yaxis.set_major_formatter(pf); axs[0].xaxis.set_major_formatter(pf)
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
def mk(m, c, hollow=False): return Line2D([], [], marker=m, ls='', ms=3.8, markerfacecolor='white' if hollow else c, markeredgecolor=c, markeredgewidth=0.9 if hollow else 0.4)
# every legend marker appears on the plot: colour = model family, circle/triangle = event/pattern request, hollow = utility violated
# one legend entry per marker kind that appears on the plot (colour = model family, circle/triangle = event/pattern request)
E = Line2D([], [], ls='', marker='')
h = [mk('o', OURS), mk('o', BASE), mk('^', OURS), mk('^', BASE), (mk('o', BASE, True), mk('^', OURS, True)), E]
lab = ['Completion, event', 'RE-GCN, event', 'Completion, pattern', 'RE-GCN, pattern', 'utility violated', '']
fig.legend(h, lab, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(0.56, 1.035), handlelength=1.6, handletextpad=0.3, columnspacing=1.0, fontsize=6.4, labelspacing=0.35)
fig.subplots_adjust(left=0.16, right=0.98, top=0.79, bottom=0.21, wspace=0.12)
save(fig, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'fig_boundary_diagnostic'))
