import os,sys,runpy
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D)
os.environ.update(FIG_WOB='0',FIG_FONT="'DejaVu Sans',sans-serif",FIG_MATH_FONT="'DejaVu Serif',serif")
import ovfig, handfig
def mix(h,t):
    r,g,b=[int(h[i:i+2],16) for i in (1,3,5)]
    return '#%02X%02X%02X'%tuple(int(c+(255-c)*t) for c in (r,g,b))
def dark(h,t=.40):
    r,g,b=[int(h[i:i+2],16) for i in (1,3,5)]
    return '#%02X%02X%02X'%tuple(int(c*(1-t)) for c in (r,g,b))
def fam(h,t=.88): return (mix(h,t),h,dark(h))
# bright palette, no grey: (a) blue, (b) amber = baselines, (c) green, (d) violet, (e) cyan; accent pink (no red)
V=dict(gray='#3A7BD5',orange='#F29111',green='#14A06A',purple='#6C5CE7',blue='#119DB8',pink='#E36BAE',red='#E0479E')
for k,h in V.items(): ovfig.PAL[k]=fam(h)
ACC=V['red']; handfig.RED=ovfig.RED=ACC
handfig.MUTED=ovfig.MUTED='#4A6283'
runpy.run_path(os.path.join(D,'fig_overview_hand.py'),run_name='__main__')
