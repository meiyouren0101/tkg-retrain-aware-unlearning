"""ovfig: tiny SVG toolkit for paper overview figures (pipeline row + zoom-in panels).
Coordinates in px; 1 inch = 200 px, so a 7-inch figure* is 1400 px wide. Fonts: >= 14 px (= 7 pt at print).
"""
import math, random, re, subprocess, html
PAL = {  # module hue families: (fill, stroke, dark text)
 'blue':('#E4F0FB','#4A8FD9','#1F5A9E'),'yellow':('#FFF5D9','#E2AE34','#8A6410'),
 'pink':('#FCE6EE','#E07A9C','#9C2F57'),'purple':('#EFE8F8','#8C6BC2','#56388A'),
 'green':('#E3F4EA','#3FA66B','#1F6B41'),'orange':('#FDEBDD','#E5793B','#99441A'),
 'gray':('#F4F4F2','#8C8B87','#3C3B38'),'red':('#FDE4E4','#D93636','#A11C1C')}
HEAT = {'yellow':['#FFF6D5','#F8E08A','#EDC253','#D39D2E'],'pink':['#FBE0E8','#EDA9BF','#D06C93','#A9416E'],
 'blue':['#DDEBFA','#A9CBEF','#6FA3DD','#3B76C0'],'purple':['#EEE6F8','#C8B3E8','#9C7CD0','#6E4BAA'],
 'green':['#DFF3E6','#A6DDB9','#5DBB82','#2E8A55']}
DASH1='stroke-dasharray="7 5"'; DASH2='stroke-dasharray="5 4"'; DASH3='stroke-dasharray="6 5"'
INK='#2B2A28'; MUTED='#6B6A66'; RED='#D93636'
SERIF="'DejaVu Serif','Times New Roman',serif"; SANS="'DejaVu Sans','Helvetica','Arial',sans-serif"

CAL={'F':'ℱ','B':'ℬ','E':'ℰ','L':'ℒ','M':'ℳ','R':'ℛ','H':'ℋ','I':'ℐ'}
GREEK={'alpha':'α','beta':'β','gamma':'γ','delta':'δ','epsilon':'ε','theta':'θ','lambda':'λ','mu':'μ','sigma':'σ','tau':'τ','phi':'φ','omega':'ω',
 'Delta':'Δ','Sigma':'Σ','Theta':'Θ','Omega':'Ω','odot':'⊙','oplus':'⊕','otimes':'⊗','le':'≤','ge':'≥','approx':'≈','to':'→','in':'∈','cdot':'·','times':'×','|':'‖','setminus':'∖','infty':'∞','gg':'≫','ll':'≪'}
UPRIGHT=set('()[]{}|=+-−,.:;0123456789⊙⊕⊗≤≥≈→∈·×‖∖∞≫≪ ')
def _math(s):
    """'text $h_{t}^{(z)}$ text' -> SVG tspans. Inside $..$: _{..} sub, ^{..} sup, \\hat{x}, \\mathcal{F},
    \\mathrm{KL} (upright), greek/ops by name. Letters italic serif, digits/operators upright."""
    out=[]
    def atom(g,ital=None):
        it = ital if ital is not None else ('normal' if all(c in UPRIGHT for c in g) else 'italic')
        return f'<tspan font-family="{SERIF}" font-style="{it}">{html.escape(g)}</tspan>'
    def group(p,k):  # p[k]=='{' -> (content, index after matching brace)
        depth=0
        for m in range(k,len(p)):
            depth+= p[m]=='{'; depth-= p[m]=='}'
            if depth==0: return p[k+1:m], m+1
        return p[k+1:], len(p)
    def conv(p):
        res=[]; k=0
        while k<len(p):
            c=p[k]
            if c in '_^' and k+1<len(p):
                if p[k+1]=='{': body,k=group(p,k+1)
                else: body,k=p[k+1],k+2
                dy = 5 if c=='_' else -7
                res.append(f'<tspan font-size="72%" dy="{dy}">{conv(body)}</tspan><tspan dy="{-dy}">\u200b</tspan>'); continue
            if c=='\\':
                m=re.match(r'\\([A-Za-z]+|.)',p[k:]); name=m.group(1); k+=len(m.group(0))
                if name in ('mathcal','hat','mathrm','text','bar','tilde') and k<len(p) and p[k]=='{':
                    body,k=group(p,k)
                    if name=='mathcal': res.append(atom(CAL.get(body, chr(0x1D49C+ord(body)-65) if len(body)==1 and body.isupper() else body),'normal'))
                    elif name in ('hat','bar','tilde'):
                        b=GREEK.get(body[1:],body[1:]) if body.startswith('\\') else body
                        res.append(atom(b+{'hat':'\u0302','bar':'\u0304','tilde':'\u0303'}[name]))
                    else: res.append(atom(body,'normal'))
                elif name in (',',';',' '): res.append(atom('\u00a0','normal'))
                elif name in GREEK: res.append(atom(GREEK[name]))
                else: res.append(atom(name,'normal'))
                continue
            res.append(atom('−' if c=='-' else c)); k+=1
        return ''.join(res)
    for i,part in enumerate(s.split('$')):
        out.append(html.escape(part) if i%2==0 else conv(part))
    return ''.join(out)

class Fig:
    def __init__(s, w, h, bg='#FFFFFF'):
        s.w,s.h=w,h; s.el=[]; s.rng=random.Random(7)
        s.el.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')
    # ---------- text ----------
    def text(s,x,y,t,size=15,weight='normal',color=INK,anchor='middle',style='normal',font=SANS):
        for k,line in enumerate(t.split('\n')):
            s.el.append(f'<text xml:space="preserve" x="{x}" y="{y+k*size*1.25}" font-family="{font}" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{color}" text-anchor="{anchor}" dominant-baseline="middle">{_math(line)}</text>')
    # ---------- containers ----------
    def panel(s,x,y,w,h,title=None,hue='gray',dashed=False,title_size=17,fill=True,sw=2,tag=None):
        f,st,dk=PAL[hue]
        s.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{f if fill else "none"}" fill-opacity="{0.45 if fill else 0}" stroke="{st}" stroke-width="{sw}" {DASH1 if dashed else ""}/>')
        if title: s.text(x+w/2,y+20,title,title_size,'bold',dk)
        if tag: s.tag(x+w-9*len(tag)-26,y-7,tag)  # pill sits on the top border, right corner
    def box(s,x,y,w,h,t='',hue='blue',size=15,weight='bold',rx=10,sw=1.8,solid=False):
        f,st,dk=PAL[hue]
        s.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{st if solid else f}" stroke="{st}" stroke-width="{sw}"/>')
        if t: s.text(x+w/2,y+h/2-(t.count(chr(10))*size*0.62),t,size,weight,'#FFFFFF' if solid else dk)
    def formula(s,x,y,w,h,t,hue='blue',size=16):
        f,st,dk=PAL[hue]
        s.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="none"/>')
        s.text(x+w/2,y+h/2,t,size,'normal',INK)
    def tag(s,x,y,t='new',hue='red'):
        w=9*len(t)+16
        s.el.append(f'<rect x="{x}" y="{y-11}" width="{w}" height="22" rx="11" fill="{PAL[hue][1]}"/>')
        s.text(x+w/2,y,t,13,'bold','#FFFFFF')
    # ---------- data tokens ----------
    def matrix(s,x,y,rows=4,cols=4,cell=14,palette='yellow',seed=None,gap=1.5):
        r=random.Random(seed if seed is not None else s.rng.random()); cs=HEAT[palette]
        for i in range(rows):
            for j in range(cols):
                s.el.append(f'<rect x="{x+j*cell}" y="{y+i*cell}" width="{cell-gap}" height="{cell-gap}" fill="{r.choice(cs)}"/>')
        return (x,y,cols*cell,rows*cell)
    def vector(s,x,y,n=5,cell=13,palette='blue',horizontal=False,seed=None):
        r=random.Random(seed if seed is not None else s.rng.random()); cs=HEAT[palette]
        for k in range(n):
            xx,yy=(x+k*cell,y) if horizontal else (x,y+k*cell)
            s.el.append(f'<rect x="{xx}" y="{yy}" width="{cell-1.5}" height="{cell-1.5}" fill="{r.choice(cs)}"/>')
    def graph(s,cx,cy,r=60,n=7,seed=3,node_hues=None,red_edges=(),dashed_edges=(),node_r=11,edge_color='#7D7C78'):
        rnd=random.Random(seed)
        pts=[(cx,cy)]+[(cx+r*math.cos(2*math.pi*k/(n-1)+rnd.uniform(-.25,.25))*rnd.uniform(.75,1),
                        cy+r*math.sin(2*math.pi*k/(n-1)+rnd.uniform(-.25,.25))*rnd.uniform(.75,1)) for k in range(n-1)]
        E=[(0,k) for k in range(1,n)]+[(k,k+1) for k in range(1,n-1,2)]
        for (a,b) in E+list(red_edges)+list(dashed_edges):
            red=(a,b) in red_edges; da=(a,b) in dashed_edges or red
            s.el.append(f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}" stroke="{RED if red else edge_color}" stroke-width="{2.2 if red else 1.6}" {DASH2 if da else ""}/>')
        hues=node_hues or ['blue']*n
        for k,(px,py) in enumerate(pts):
            f,st,_=PAL[hues[k%len(hues)]]
            s.el.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{node_r}" fill="{f}" stroke="{st}" stroke-width="1.8"/>')
        return pts
    # ---------- operation tokens ----------
    def trapezoid(s,x,y,w,h,t='MLP',hue='orange',narrow='right'):
        f,st,dk=PAL[hue]; d=h*0.22
        P=[(x,y),(x+w,y+d),(x+w,y+h-d),(x,y+h)] if narrow=='right' else [(x,y+d),(x+w,y),(x+w,y+h),(x,y+h-d)]
        s.el.append(f'<polygon points="{" ".join(f"{a},{b}" for a,b in P)}" fill="{st}" fill-opacity="0.85" stroke="{st}" stroke-width="1.5"/>')
        s.text(x+w/2,y+h/2,t,16,'bold','#FFFFFF')
    def slabs(s,x,y,w,h,n=3,hue='purple',t='',off=9):
        f,st,dk=PAL[hue]
        for k in range(n-1,-1,-1):
            xx,yy=x+k*off,y-k*off*0.6
            s.el.append(f'<polygon points="{xx},{yy+off} {xx+w},{yy} {xx+w},{yy+h-off} {xx},{yy+h}" fill="{st if k==0 else f}" fill-opacity="{0.9 if k==0 else 1}" stroke="{st}" stroke-width="1.3"/>')
        if t: s.text(x+w/2,y+h/2,t,15,'bold','#FFFFFF')
    def cylinder(s,x,y,w,h,t='',hue='blue'):
        f,st,dk=PAL[hue]; e=h*0.13
        s.el.append(f'<path d="M{x},{y+e} v{h-2*e} a{w/2},{e} 0 0 0 {w},0 v{-(h-2*e)}" fill="{f}" stroke="{st}" stroke-width="1.6"/>')
        s.el.append(f'<ellipse cx="{x+w/2}" cy="{y+e}" rx="{w/2}" ry="{e}" fill="{st}" fill-opacity="0.5" stroke="{st}" stroke-width="1.6"/>')
        if t: s.text(x+w/2,y+h/2+e/2,t,14,'bold',dk)
    def op(s,cx,cy,sym='+',r=13,hue='gray'):
        f,st,dk=PAL[hue]
        s.el.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FFFFFF" stroke="{st}" stroke-width="1.8"/>')
        s.text(cx,cy+1,sym,18,'normal',INK,font=SERIF)
    def legend(s,x,y,items,size=13,row=24):
        """items: list of (kind, hue_or_color, label); kind in 'line','dashed','box','dot'."""
        for k,(kind,c,lab) in enumerate(items):
            col=PAL[c][1] if c in PAL else c; yy=y+k*row
            if kind in ('line','dashed'):
                s.el.append(f'<line x1="{x}" y1="{yy}" x2="{x+28}" y2="{yy}" stroke="{col}" stroke-width="2" {DASH2 if kind=="dashed" else ""}/>')
            elif kind=='box': s.el.append(f'<rect x="{x}" y="{yy-8}" width="28" height="16" rx="4" fill="{PAL[c][0] if c in PAL else c}" stroke="{col}"/>')
            else: s.el.append(f'<circle cx="{x+14}" cy="{yy}" r="7" fill="{col}"/>')
            s.text(x+38,yy,lab,size,anchor='start')
    def icon_hist(s,x,y,w,h,vals,hue='orange',vmax=None):
        bw=w/len(vals); m=vmax or max(vals)
        for k,v in enumerate(vals):
            s.el.append(f'<rect x="{x+k*bw+1}" y="{y+h-h*v/m}" width="{bw-2}" height="{h*v/m}" fill="{PAL[hue][1]}" fill-opacity="0.85"/>')
        s.el.append(f'<line x1="{x}" y1="{y+h}" x2="{x+w}" y2="{y+h}" stroke="{MUTED}" stroke-width="1.2"/>')
    # ---------- arrows ----------
    def arrow(s,pts,color=INK,width=1.8,dashed=False,head=True,label=None,label_pos=0.5,label_dy=-12,size=14):
        mid=f'm{len(s.el)}'
        s.el.append(f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker></defs>')
        d='M'+' L'.join(f'{a},{b}' for a,b in pts)
        s.el.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" {DASH3 if dashed else ""} {("marker-end=" + chr(34) + "url(#" + mid + ")" + chr(34)) if head else ""} stroke-linejoin="round"/>')
        if label:
            k=min(int(label_pos*(len(pts)-1)),len(pts)-2); (a,b),(c,d2)=pts[k],pts[k+1]
            s.text((a+c)/2,(b+d2)/2+label_dy,label,size,'normal',color if color!=INK else INK)
    def elbow(s,p,q,first='h',**kw):
        """orthogonal route p->q with one bend; first='h' goes horizontal first."""
        m=(q[0],p[1]) if first=='h' else (p[0],q[1])
        s.arrow([p,m,q],**kw)
    # ---------- output ----------
    def save(s,stem,width_in=7.0):
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}">'+'\n'.join(s.el)+'</svg>'
        with open(stem+'.svg','w',encoding='utf-8') as fh: fh.write(svg)
        import shutil
        if shutil.which('rsvg-convert'):
            for fmt,w in (('pdf',width_in*72),('png',width_in*200)):
                subprocess.run(['rsvg-convert','-f',fmt,'-w',str(int(w)),'-o',f'{stem}.{fmt}',stem+'.svg'],check=True)
        else:
            try:
                import cairosvg
                cairosvg.svg2pdf(url=stem+'.svg',write_to=stem+'.pdf',output_width=width_in*72)
                cairosvg.svg2png(url=stem+'.svg',write_to=stem+'.png',output_width=width_in*200)
            except ImportError:
                print('No rsvg-convert/cairosvg: only the SVG was written; convert it in Inkscape or a browser.')
        return stem
