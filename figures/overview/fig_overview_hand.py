# Figure 1 (hand-drawn style). Left: (a) overall pipeline; right: zoom-in panels (b)-(e), one per contribution.
# Numbers all from the manuscript: 75% / 41% (Sec. 3, ICEWS14), 29-56% under-forgotten (Sec. 4), Prop. 1, Spearman 0.77-0.92 (FX),
# FX main table 46-67%, |dMRR|<=0.01 in 11/12, Prop. 2 terms 0.33-1.12 / 0.04-0.35 / 0.011-0.23, ratio threshold 1.75, rho 0.98, 18/18.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from handfig import *

F = HFig(1400, 1000)
FR = r'$\mathcal{F}_{\setminus\mathcal{D}}$'
GRAY_E = '#8FB0DA'; GREEN_E = PAL['green'][1]

# =============== (a) overall pipeline ===============
F.hpanel(12, 12, 400, 976, '(a) Overall Pipeline', 'gray', dash=None, sw=2.4)
for k, lab in enumerate([r'$\tau-2$', r'$\tau-1$', r'$\tau$']):
    bx = 28 + k * 124; by = 30
    F.hrect(bx, by, 112, 118, 12, PAL['gray'][1], PAL['gray'][0], 1, 1.8)
    s, o, e = (bx + 28, by + 44), (bx + 84, by + 44), (bx + 56, by + 92)
    F.rawline(*s, *e, GRAY_E, 2); F.rawline(*e, *o, GRAY_E, 2)
    if k < 2:
        F.rawline(s[0] + 13, s[1], o[0] - 13, o[1], GREEN_E, 3.2)
    else:
        F.rawline(s[0] + 13, s[1], o[0] - 13, o[1], RED, 3, '6 4'); F.cross((s[0] + o[0]) / 2, s[1] - 12, 6)
    F.person(*s, 24, 'pink'); F.building(*o, 24, 'green'); F.person(*e, 24, 'blue')
    F.text(bx + 56, by + 134, lab, 15, 'bold')
F.hline([(40, 180), (380, 180)], MUTED, 1.6); F.hline([(210, 180), (210, 188)], MUTED, 1.6)
F.text(210, 204, 'retained ' + FR + r' + request $\mathcal{D}$', 14.5)
F.harrow([(210, 216), (210, 240)])
F.hbox(40, 244, 330, 54, 'Repetition Analysis   (b)', 'orange', 16)
F.harrow([(205, 298), (205, 326)])
F.hbox(40, 330, 330, 54, 'Retrain-Outcome Predictor   (c)', 'green', 16)
F.harrow([(205, 384), (205, 410)])
F.stack(40, 428, 316, 56, 'Per-Fact Target Unlearning  (d)', 'purple', n=3, off=7, size=16)
F.harrow([(198, 484), (198, 510)])
F.hbox(40, 514, 330, 54, 'Diagnostics & When-to-Use   (e)', 'blue', 16)
F.harrow([(205, 568), (205, 594)])
# output
F.text(210, 612, r'Unlearned model $\theta_{U}$', 16, 'bold', PAL['green'][2])
for k, (lo, hi, u) in enumerate([(150, 260, 205), (60, 120, 92), (6, 34, 18)]):
    yy = 646 + k * 30; x0 = 70
    F.rawline(x0, yy, x0 + 280, yy, '#C9DAF0', 1.5)
    F.hrect(x0 + lo, yy - 9, hi - lo, 18, 5, 'none', PAL['green'][1], 0.28, 0, amp=0.3)
    F.el.append(f'<circle cx="{x0 + u}" cy="{yy}" r="7" fill="{PAL["green"][1]}"/>')
F.text(210, 744, 'rank 1  →  1000+', 13, color=MUTED)
F.text(210, 770, 'each deleted fact aims at', 15, 'bold', PAL['green'][2])
F.text(210, 794, r'its own predicted retrain rank', 13.5, color=PAL['green'][2])
# legend
F.rawline(26, 826, 398, 826, '#C9DAF0', 1.2, '4 4')
LX1, LX2, LY = 36, 262, 856
F.person(LX1 + 10, LY, 20, 'pink'); F.building(LX1 + 32, LY, 20, 'green'); F.text(LX1 + 52, LY, 'entity', 13.5, anchor='start')
F.rawline(LX1, LY + 26, LX1 + 40, LY + 26, GRAY_E, 2.2); F.text(LX1 + 52, LY + 26, 'retained fact', 13.5, anchor='start')
F.rawline(LX1, LY + 52, LX1 + 40, LY + 52, GREEN_E, 3.2); F.text(LX1 + 52, LY + 52, r'repeat at other $\tau$', 13.5, anchor='start')
F.rawline(LX1, LY + 78, LX1 + 40, LY + 78, RED, 3, '6 4'); F.text(LX1 + 52, LY + 78, 'deleted fact', 13.5, anchor='start')
F.flame(LX2 + 12, LY, 22); F.text(LX2 + 32, LY, 'trained', 13.5, anchor='start')
F.snow(LX2 + 12, LY + 26, 20); F.text(LX2 + 32, LY + 26, 'reused', 13.5, anchor='start')
F.hrect(LX2, LY + 44, 26, 16, 4, 'none', PAL['green'][1], 0.28, 0, amp=0.2); F.text(LX2 + 32, LY + 52, 'retrain range', 13.5, anchor='start')
F.text(LX2 + 12, LY + 78, '★', 17, 'bold', RED); F.text(LX2 + 32, LY + 78, 'contribution', 13.5, anchor='start')

# =============== (b) why: temporal repetition ===============
X = 428
F.hpanel(X, 12, 462, 452, '(b) Why Uniform Targets Fail', 'orange')
F.badge(X + 382, 36, '★ finding')
F.text(X + 18, 40, r'deleted $(s,r,o,\tau)$; same triple', 14, anchor='start')
F.text(X + 18, 62, 'at other times stays in ' + FR, 14, anchor='start')
ty = 104; F.hline([(X + 24, ty), (X + 438, ty)], MUTED, 1.6, head=True)
ticks = [X + 50 + 46 * k for k in range(9)]
for k, xx in enumerate(ticks):
    F.rawline(xx, ty - 5, xx, ty + 5, MUTED, 1.4)
for k in (0, 2, 3, 7):
    F.el.append(f'<circle cx="{ticks[k]}" cy="{ty}" r="8" fill="{PAL["green"][1]}"/>')
F.cross(ticks[5], ty, 8); F.text(ticks[5], ty + 20, r'$\tau$', 14, 'bold', RED)
F.text(X + 450, ty + 20, 'time', 13, color=MUTED, anchor='end')
F.text(ticks[2] + 10, ty - 22, r'$n_{R}=4$ repeats', 14, 'bold', PAL['green'][2])
ge6 = [80.8, 11.0, 3.6, 2.2, 1.5, 0.3, 0.4, 0.1, 0, 0, 0, 0, 0, 0, 0, 0]
eq0 = [22.0, 8.0, 7.4, 7.4, 6.9, 7.1, 6.6, 7.4, 4.1, 5.5, 4.7, 1.6, 3.6, 2.7, 2.5, 2.5]
F.icon_hist(X + 26, 150, 190, 92, ge6, hue='blue', vmax=81)
F.icon_hist(X + 248, 150, 190, 92, eq0, hue='orange', vmax=81)
F.text(X + 121, 256, 'rank 1 → 1000+', 12.5, color=MUTED); F.text(X + 343, 256, 'rank 1 → 1000+', 12.5, color=MUTED)
F.text(X + 121, 280, r'$n_{R}\ge 6$: 75% median rank 1', 14, 'bold', PAL['blue'][2])
F.text(X + 343, 280, r'$n_{R}=0$: spread to 1000+', 14, 'bold', PAL['orange'][2])
F.text(X + 231, 140, 'retraining outcome differs per fact', 13.5, color=MUTED)
F.hbox(X + 18, 300, 426, 110, '', 'orange', fop=0.55)
F.text(X + 231, 322, 'same output rank for every fact:', 14)
F.text(X + 231, 352, r'$E[g]\ \ge\ E_{X}\,\mathrm{MAD}(\mu\,|\,X)$   (Rem. 1)', 16.5)
F.text(X + 231, 386, r'baselines leave 29–56% of $n_{R}=0$ facts under-forgotten', 13, color=PAL['orange'][2])

# =============== (c) retrain-outcome predictor ===============
X = 906
F.hpanel(X, 12, 482, 452, '(c) Retrain-Outcome Predictor', 'green')
F.badge(X + 382, 36, '★ new')
F.text(X + 100, 40, 'features on ' + FR + ' only', 13.5, color=MUTED)
F.hbox(X + 16, 58, 172, 84, '', 'green', fop=0.5)
F.text(X + 102, 76, 'Temporal', 15, 'bold', PAL['green'][2])
F.text(X + 102, 102, r'$\log(1+n_{R})$, $\Delta_{R}$,', 13.5); F.text(X + 102, 124, 'nearby facts', 13.5)
F.hbox(X + 16, 152, 172, 84, '', 'blue', fop=0.5)
F.text(X + 102, 170, 'Structural', 15, 'bold', PAL['blue'][2])
F.text(X + 102, 196, 'degrees, 2-hop', 13.5); F.text(X + 102, 218, 'paths, common nbrs', 13.5)
F.cyl(X + 30, 262, 140, 78, 'green')
F.text(X + 100, 322, 'calibration', 14, 'bold', PAL['green'][2]); F.snow(X + 192, 336, 22)
F.text(X + 104, 362, '2 small requests,', 13, color=MUTED); F.text(X + 112, 382, '≥ 2 retrains, once per model', 13, color=MUTED)
F.harrow([(X + 190, 100), (X + 222, 132)]); F.harrow([(X + 190, 194), (X + 222, 168)])
F.tree(X + 258, 150, 74, 'green'); F.flame(X + 300, 106, 22)
F.text(X + 258, 206, 'HGB + LR', 14, 'bold', PAL['green'][2])
F.harrow([(X + 172, 300), (X + 258, 300), (X + 258, 222)], color=PAL['green'][1], dash='7 5')
F.text(X + 214, 286, 'fit', 13.5, color=PAL['green'][2])
for k, (sym, desc) in enumerate([(r'$\hat{\mu}(q)$', 'mean log rank'), (r'$\hat{\sigma}(q)$', 'out-of-fold error'), (r'$p(q)$', 'top-anchor prob.')]):
    yy = 60 + k * 70
    F.hrect(X + 330, yy, 138, 60, 10, PAL['green'][1], PAL['green'][0], 0.8, 1.8)
    F.text(X + 399, yy + 20, sym, 17); F.text(X + 399, yy + 44, desc, 12.5, color=MUTED)
    F.harrow([(X + 296, 150), (X + 326, yy + 30)], sw=1.6)
F.text(X + 362, 290, '5-fold cross-fit,', 13, color=MUTED); F.text(X + 362, 310, 'grouped by triple', 13, color=MUTED)
F.text(X + 362, 348, 'on unseen requests:', 13.5, color=PAL['green'][2])
F.text(X + 362, 374, 'Spearman 0.77–0.92', 15, 'bold', PAL['green'][2])

# =============== (d) per-fact target unlearning ===============
X = 428; Y = 478
F.hpanel(X, Y, 610, 510, '(d) Per-Fact Target Unlearning', 'purple')
F.badge(X + 520, Y + 24, '★ new')
F.hbox(X + 16, Y + 40, 330, 118, '', 'purple', fop=0.55)
F.text(X + 181, Y + 62, r'$\log I(q)=[\hat{\mu}-z\hat{\sigma},\ \hat{\mu}+z\hat{\sigma}]$', 16)
F.text(X + 181, Y + 96, r'$I(q)=[1,1]$ if $p(q)\ge\tau_{p}$', 14.5)
F.text(X + 181, Y + 128, r'clipped to attainable $[1,N_{q}+1]$', 13.5, color=MUTED)
F.harrow([(X + 350, Y + 99), (X + 380, Y + 99)], label=r'$I(q)$', ldy=-16, lcolor=INK)
F.net(X + 432, Y + 100, 78, 'purple'); F.flame(X + 474, Y + 60, 22)
F.text(X + 432, Y + 150, r'$\theta_{0}\to\theta_{U}$', 15)
F.harrow([(X + 480, Y + 99), (X + 508, Y + 99)])
F.hbox(X + 512, Y + 62, 82, 74, '', 'green', fop=0.6)
F.text(X + 553, Y + 88, r'$\theta_{U}$', 18, 'bold', PAL['green'][2]); F.text(X + 553, Y + 114, '→ (e)', 13, color=PAL['green'][2])
# uniform vs per-fact illustration
rows = [(125, 195, r'$n_{R}=0$'), (55, 100, r'$n_{R}=3$'), (5, 28, r'$n_{R}=12$')]
for c, (title, ours) in enumerate([('uniform objective (baselines)', False), ('per-fact targets (ours)', True)]):
    x0 = X + 80 + c * 280
    F.text(x0 + 105, Y + 188, title, 14.5, 'bold', PAL['purple'][2] if ours else PAL['orange'][2])
    for k, (lo, hi, lab) in enumerate(rows):
        yy = Y + 222 + k * 50
        F.rawline(x0, yy, x0 + 210, yy, '#C9DAF0', 1.5)
        F.hrect(x0 + lo, yy - 11, hi - lo, 22, 5, 'none', PAL['purple'][1], 0.22, 0, amp=0.3)
        end = (lo + hi) / 2 if ours else 76
        F.el.append(f'<circle cx="{x0 + 3}" cy="{yy}" r="6" fill="#FFFFFF" stroke="{MUTED}" stroke-width="1.6"/>')
        F.harrow([(x0 + 10, yy), (x0 + end, yy)], color=PAL['purple'][1] if ours else PAL['orange'][1], sw=2.6, dash=None if ours else '6 4')
        if c == 0: F.text(x0 - 10, yy, lab, 13.5, anchor='end', color=MUTED)
    F.text(x0 + 105, Y + 352, 'rank 1  →  1000+', 13, color=MUTED)
F.text(X + 185, Y + 378, r'too little at $n_{R}=0$, too much at $n_{R}=12$', 13, color=PAL['orange'][2])
F.text(X + 465, Y + 378, 'each fact aims at its own band', 13, color=PAL['purple'][2])
F.hbox(X + 16, Y + 394, 578, 54, '', 'purple', fop=0.55)
F.text(X + 305, Y + 410, r'$\mathcal{L}=\mathcal{L}_{\mathrm{I}}+\lambda_{\mathrm{R}}\mathcal{L}_{\mathrm{R}}+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}$ : hinge moves rank $u(q)$ into $I(q)$, margin $m$', 14)
F.text(X + 305, Y + 434, 'retain + KL keep utility;  ≤400 steps, early stop once all ranks in target', 13, color=MUTED)

# =============== (e) gap bound & when to use ===============
X = 1052; Y = 478
F.hpanel(X, Y, 336, 510, '(e) Diagnostics & When-to-Use', 'blue', tsize=16)
F.text(X + 18, Y + 48, 'remaining gap ≤ sum of:', 14.5, anchor='start')
for k, (lab, lo, hi) in enumerate([('center error', .33, 1.12), ('half-width', .04, .35), ('dist. to target', .011, .23)]):
    yy = Y + 82 + k * 40; x0 = X + 136; sc = 108
    F.text(X + 18, yy, lab, 13.5, anchor='start')
    F.hrect(x0, yy - 9, max(lo * sc, 2), 18, 3, 'none', PAL['blue'][1], 0.9, 0, amp=0.2)
    F.hrect(x0 + lo * sc, yy - 9, (hi - lo) * sc, 18, 3, PAL['blue'][1], PAL['blue'][1], 0.3, 1.2, amp=0.2)
F.text(X + 168, Y + 204, 'loose bound (1.2–2.3× the gap)', 13.5, 'bold', PAL['blue'][2])
F.text(X + 168, Y + 228, 'gap tracks prediction error', 13.5, color=PAL['blue'][2])
F.rawline(X + 16, Y + 250, X + 320, Y + 250, '#C9DAF0', 1.4, '5 5')
F.text(X + 168, Y + 272, 'when to use? (empirical hint)', 14.5, 'bold')
F.text(X + 168, Y + 298, 'ratio = FT gap / retrain noise', 14)
rx0, rx1, ry = X + 30, X + 306, Y + 338
def rx(v): return rx0 + (v - 1) / 2.5 * (rx1 - rx0)
F.hrect(rx0, ry - 12, rx(1.75) - rx0, 24, 4, 'none', PAL['orange'][1], 0.35, 0, amp=0.2)
F.hrect(rx(1.75), ry - 12, rx1 - rx(1.75), 24, 4, 'none', PAL['blue'][1], 0.35, 0, amp=0.2)
F.rawline(rx(1.75), ry - 20, rx(1.75), ry + 20, PAL['blue'][2], 2.2, '5 3')
for v, t in [(1, '1'), (1.75, '1.75')]:
    F.text(rx(v), ry + 32, t, 13, color=MUTED)
F.text(rx(1.37), Y + 396, 'plain FT', 13, color=PAL['orange'][2]); F.text(rx(1.37), Y + 416, 'may suffice', 13, color=PAL['orange'][2])
F.text(rx(2.62), Y + 396, 'per-fact targets', 13, color=PAL['blue'][2]); F.text(rx(2.62), Y + 416, 'have room', 13, color=PAL['blue'][2])
F.text(rx(2.9), ry + 32, 'main settings: 2.0–5.2', 13, color=MUTED)
F.text(X + 168, Y + 446, 'calibration vs. test request:', 13, color=MUTED)
F.text(X + 168, Y + 466, r'$\rho=0.98$, same side in 18/18', 13, color=MUTED)

F.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'fig_overview_hand'))
