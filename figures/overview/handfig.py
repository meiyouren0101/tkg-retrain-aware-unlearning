"""Hand-drawn style layer on top of ovfig: handwriting font, slightly wobbly outlines, simple icons."""
import math, random, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ovfig
from ovfig import Fig, PAL, HEAT, INK, MUTED, RED, _math

HAND = os.environ.get('FIG_FONT', "'Segoe Print','Comic Sans MS','Ink Free','DejaVu Sans',sans-serif")
ovfig.SERIF = os.environ.get('FIG_MATH_FONT', HAND)   # math font (hand font by default)
ovfig.SANS = HAND
ovfig.GREEK.update({'setminus': '∖', 'ell': 'ℓ', 'Rightarrow': '⇒', 'gg': '≫', 'star': '★', 'infty': '∞', 'rho': 'ρ'})
_rng = random.Random(11)


class HFig(Fig):
    def text(s, x, y, t, size=15, weight='normal', color=INK, anchor='middle', style='normal', font=None):
        Fig.text(s, x, y, t, size + 1, weight, color, anchor, style, font or HAND)

    # ---------- wobbly primitives ----------
    def _wob(s, pts, amp=0.9, step=26):
        """densify a polyline and add small perpendicular jitter (hand-drawn feel)."""
        out = [pts[0]]
        for (a, b), (c, d) in zip(pts, pts[1:]):
            L = math.hypot(c - a, d - b); n = max(1, int(L / step))
            nx, ny = (-(d - b) / L, (c - a) / L) if L else (0, 0)
            for k in range(1, n + 1):
                t = k / n; j = 0 if k == n else _rng.uniform(-amp, amp) * float(os.environ.get('FIG_WOB', '1'))
                out.append((a + (c - a) * t + nx * j, b + (d - b) * t + ny * j))
        return out

    def hrect(s, x, y, w, h, r=12, stroke=INK, fill='none', fop=1, sw=2, dash=None, amp=0.9):
        r = min(r, w / 2, h / 2)
        sides = [((x + r, y), (x + w - r, y)), ((x + w, y + r), (x + w, y + h - r)),
                 ((x + w - r, y + h), (x + r, y + h)), ((x, y + h - r), (x, y + r))]
        corners = [(x + w, y), (x + w, y + h), (x, y + h), (x, y)]
        d = ''
        for k, ((p, q), c) in enumerate(zip(sides, corners)):
            seg = s._wob([p, q], amp)
            d += ('M' if k == 0 else 'L') + ' L'.join(f'{a:.1f},{b:.1f}' for a, b in seg)
            nxt = sides[(k + 1) % 4][0]
            d += f' Q{c[0]:.1f},{c[1]:.1f} {nxt[0]:.1f},{nxt[1]:.1f} '
        d += 'Z'
        da = f'stroke-dasharray="{dash}"' if dash else ''
        s.el.append(f'<path d="{d}" fill="{fill}" fill-opacity="{fop}" stroke="{stroke}" stroke-width="{sw}" {da} stroke-linejoin="round" stroke-linecap="round"/>')

    def hline(s, pts, color=INK, sw=1.8, dash=None, head=False, amp=0.6):
        seg = s._wob(pts, amp, step=22)
        d = 'M' + ' L'.join(f'{a:.1f},{b:.1f}' for a, b in seg)
        da = f'stroke-dasharray="{dash}"' if dash else ''
        mk = ''
        if head:
            mid = f'h{len(s.el)}'
            s.el.append(f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0.5 L10,5 L0,9.5 L2.5,5 z" fill="{color}"/></marker></defs>')
            mk = f'marker-end="url(#{mid})"'
        s.el.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" {da} {mk} stroke-linejoin="round" stroke-linecap="round"/>')

    def harrow(s, pts, color='#3B4F6B', sw=2.2, dash=None, label=None, ldx=0, ldy=-13, size=14, lcolor=None):
        s.hline(pts, color, sw, dash, head=True)
        if label:
            (a, b), (c, d) = pts[0], pts[1]
            s.text((a + c) / 2 + ldx, (b + d) / 2 + ldy, label, size, color=lcolor or color)

    def hpanel(s, x, y, w, h, title, hue, dash='16 9', sw=4.5, fill=True, title_pos='bottom', tsize=18):
        f, st, dk = PAL[hue]
        if fill: s.hrect(x, y, w, h, 14, 'none', '#FFFFFF')
        s.hrect(x, y, w, h, 14, st, 'none', sw=sw, dash=dash, amp=1.1)
        ty = y + h - 18 if title_pos == 'bottom' else y + 22
        s.text(x + w / 2, ty, title, tsize, 'bold', dk)

    def hbox(s, x, y, w, h, t='', hue='gray', size=15, weight='bold', color=None, fop=0.75, sw=2.2, r=10):
        f, st, dk = PAL[hue]
        s.hrect(x, y, w, h, r, st, f, fop, sw)
        if t:
            n = t.count('\n')
            s.text(x + w / 2, y + h / 2 - n * size * 0.62, t, size, weight, color or dk)

    def stack(s, x, y, w, h, t, hue, n=3, off=7, size=17):
        f, st, dk = PAL[hue]
        for k in range(n - 1, -1, -1):
            s.hrect(x + k * off, y - k * off, w, h, 10, dk if k == 0 else st, f if k else f, 1, 2.2)
        s.text(x + w / 2, y + h / 2 - t.count('\n') * size * 0.62, t, size, 'bold', dk)

    # ---------- icons ----------
    def person(s, cx, cy, sz=26, hue='pink'):
        f, st, dk = PAL[hue]
        s.el.append(f'<circle cx="{cx}" cy="{cy - sz * .22}" r="{sz * .22}" fill="{f}" stroke="{st}" stroke-width="2"/>')
        s.el.append(f'<path d="M{cx - sz * .42},{cy + sz * .5} Q{cx - sz * .42},{cy + sz * .05} {cx},{cy + sz * .05} Q{cx + sz * .42},{cy + sz * .05} {cx + sz * .42},{cy + sz * .5} Z" fill="{f}" stroke="{st}" stroke-width="2" stroke-linejoin="round"/>')

    def building(s, cx, cy, sz=26, hue='green'):
        f, st, dk = PAL[hue]; w = sz * .9; h = sz * .8
        x0, y0 = cx - w / 2, cy - h / 2
        s.el.append(f'<path d="M{x0 - 2},{y0 + h * .3} L{cx},{y0 - h * .12} L{x0 + w + 2},{y0 + h * .3} Z" fill="{f}" stroke="{st}" stroke-width="2" stroke-linejoin="round"/>')
        s.el.append(f'<rect x="{x0}" y="{y0 + h * .3}" width="{w}" height="{h * .7}" fill="{f}" stroke="{st}" stroke-width="2"/>')
        for k in range(3):
            xx = x0 + w * (0.22 + 0.28 * k)
            s.el.append(f'<line x1="{xx}" y1="{y0 + h * .45}" x2="{xx}" y2="{y0 + h * .9}" stroke="{st}" stroke-width="2"/>')

    def flame(s, cx, cy, sz=22):
        p = f'M{cx},{cy - sz * .55} C{cx + sz * .45},{cy - sz * .1} {cx + sz * .42},{cy + sz * .45} {cx},{cy + sz * .5} C{cx - sz * .42},{cy + sz * .45} {cx - sz * .45},{cy} {cx - sz * .12},{cy - sz * .22} C{cx - sz * .1},{cy} {cx},{cy + sz * .05} {cx},{cy - sz * .55} Z'
        s.el.append(f'<path d="{p}" fill="#FF8A1F" stroke="#E8590C" stroke-width="1.2"/>')
        s.el.append(f'<ellipse cx="{cx + sz * .02}" cy="{cy + sz * .28}" rx="{sz * .14}" ry="{sz * .17}" fill="#FFC857"/>')

    def snow(s, cx, cy, sz=22, col='#2E86DE'):
        r = sz * .5
        for k in range(3):
            a = math.pi / 3 * k
            dx, dy = r * math.cos(a), r * math.sin(a)
            s.el.append(f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>')
        for k in range(6):
            a = math.pi / 3 * k; ex, ey = cx + r * .62 * math.cos(a), cy + r * .62 * math.sin(a)
            for sgn in (1, -1):
                b = a + sgn * 0.7
                s.el.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{ex + r * .3 * math.cos(b):.1f}" y2="{ey + r * .3 * math.sin(b):.1f}" stroke="{col}" stroke-width="2" stroke-linecap="round"/>')

    def tree(s, cx, cy, sz=60, hue='green'):
        f, st, dk = PAL[hue]
        nodes = [(cx, cy - sz * .38), (cx - sz * .28, cy), (cx + sz * .28, cy), (cx - sz * .42, cy + sz * .36), (cx - sz * .14, cy + sz * .36), (cx + sz * .14, cy + sz * .36), (cx + sz * .42, cy + sz * .36)]
        for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
            s.el.append(f'<line x1="{nodes[a][0]}" y1="{nodes[a][1]}" x2="{nodes[b][0]}" y2="{nodes[b][1]}" stroke="{st}" stroke-width="2"/>')
        for k, (x, y) in enumerate(nodes):
            s.el.append(f'<circle cx="{x}" cy="{y}" r="{sz * .09}" fill="{f if k < 3 else st}" stroke="{st}" stroke-width="2"/>')

    def net(s, cx, cy, sz=70, hue='purple'):
        f, st, dk = PAL[hue]
        L = [[(cx - sz * .32, cy - sz * .3 + k * sz * .3) for k in range(3)], [(cx, cy - sz * .18 + k * sz * .36) for k in range(2)], [(cx + sz * .32, cy - sz * .3 + k * sz * .3) for k in range(3)]]
        for A, B in [(L[0], L[1]), (L[1], L[2])]:
            for a in A:
                for b in B:
                    s.el.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{st}" stroke-width="1.2" stroke-opacity="0.8"/>')
        for layer in L:
            for (x, y) in layer:
                s.el.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{sz * .085:.1f}" fill="#FFFFFF" stroke="{dk}" stroke-width="2"/>')

    def cyl(s, x, y, w, h, hue='green'):
        f, st, dk = PAL[hue]; e = h * .16
        s.el.append(f'<path d="M{x},{y + e} v{h - 2 * e} a{w / 2},{e} 0 0 0 {w},0 v{-(h - 2 * e)}" fill="{f}" stroke="{st}" stroke-width="2"/>')
        s.el.append(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="{st}" fill-opacity="0.45" stroke="{st}" stroke-width="2"/>')
        s.el.append(f'<path d="M{x},{y + h * .5} a{w / 2},{e} 0 0 0 {w},0" fill="none" stroke="{st}" stroke-width="1.5"/>')

    def badge(s, x, y, t, size=13):
        w = len(t) * size * 0.62 + 18
        s.hrect(x, y - 12, w, 24, 12, RED, '#FFFFFF', 1, 2, amp=0.4)
        s.text(x + w / 2, y, t, size, 'bold', RED)
        return w

    def cross(s, cx, cy, r=7, col=None):
        col = col or ovfig.RED
        s.el.append(f'<path d="M{cx - r},{cy - r} L{cx + r},{cy + r} M{cx + r},{cy - r} L{cx - r},{cy + r}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>')

    def rawline(s, x1, y1, x2, y2, col, sw=2, dash=None):
        da = f'stroke-dasharray="{dash}"' if dash else ''
        s.el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{sw}" {da} stroke-linecap="round"/>')
