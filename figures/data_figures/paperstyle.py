"""Shared style for all data figures of the B-line paper: Times-like serif (TeX Gyre Termes) to match the ACM body text,
8 pt labels at final size (figures are drawn at their printed width: 3.33 in for one column), thin axes, light y-grid,
consistent colours: ours = blue, baselines = orange, oracle/reference = grey, extrapolation = orange family."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
for f in ['regular','bold','italic']:
    fm.fontManager.addfont(f'/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-{f}.otf')
plt.rcParams.update({'font.family':'TeX Gyre Termes','mathtext.fontset':'stix','font.size':8,'axes.titlesize':8,'axes.labelsize':8,
  'legend.fontsize':7,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.linewidth':0.6,'axes.edgecolor':'#3A3F4A',
  'xtick.color':'#2b2a28','ytick.color':'#2b2a28','xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
  'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
OURS='#1F7FE5'; OURS_D='#1559A8'; BASE='#F29111'; BASE_D='#A35C00'; GREEN='#14A06A'; PINK='#E36BAE'; TINT='#E6F1FD'; INK='#22262E'; MUTED='#3B5B85'; GRID='#E3ECF6'; GREY=TINT
def grid(ax,axis='y'): ax.grid(axis=axis,color=GRID,lw=0.5,zorder=0); ax.set_axisbelow(True)
def save(fig,stem): fig.savefig(stem+'.pdf'); fig.savefig(stem+'.png',dpi=300)
