"""Dependency-free PNG heatmap; CSV is the authoritative numeric source."""
import struct
import zlib
from common import emit

# 3x5 bitmap font avoids an undeclared matplotlib/Pillow dependency on server.
FONT={
'0':['111','101','101','101','111'],'1':['010','110','010','010','111'],
'2':['111','001','111','100','111'],'3':['111','001','111','001','111'],
'4':['101','101','111','001','001'],'5':['111','100','111','001','111'],
'6':['111','100','111','101','111'],'7':['111','001','010','010','010'],
'8':['111','101','111','101','111'],'9':['111','101','111','001','111'],
'N':['101','111','111','111','101'],'A':['010','101','111','101','101'],
'I':['111','010','010','010','111'],'F':['111','100','110','100','100'],
'R':['110','101','110','101','101'],'D':['110','101','101','101','110'],
'B':['110','101','110','101','110'],'C':['111','100','100','100','111'],
'E':['111','100','110','100','111'],'G':['111','100','101','101','111'],
'H':['101','101','111','101','101'],'L':['100','100','100','100','111'],
'M':['101','111','111','101','101'],'O':['111','101','101','101','111'],
'P':['110','101','110','100','100'],'S':['111','100','111','001','111'],
'T':['111','010','010','010','010'],'U':['101','101','101','101','111'],
'V':['101','101','101','101','010'],'X':['101','101','010','101','101'],
'Y':['101','101','010','010','010'],
'-':['000','000','111','000','000'],'.':['000','000','000','000','010'],
'<':['001','010','100','010','001'],'>':['100','010','001','010','100'],
'=':['000','111','000','111','000'],' ':['000']*5}


def render(path,grid,metric,direction):
    w,h=650,380
    pixels=[bytearray([255,255,255]*w) for _ in range(h)]
    def rect(x,y,width,height,color):
        for row in range(y,min(h,y+height)):
            for col in range(x,min(w,x+width)):
                pixels[row][col*3:col*3+3]=bytes(color)
    def text(x,y,value,scale=3):
        for ch in value:
            glyph=FONT.get(ch,FONT[' '])
            for j,line in enumerate(glyph):
                for i,bit in enumerate(line):
                    if bit=='1':rect(x+i*scale,y+j*scale,scale,scale,(0,0,0))
            x+=4*scale
    finite=[v for row in grid for v in row if v is not None]
    high=max(finite+[1.0]) if metric=='gap' else 1.0
    labels=['<=7','8-30','31-180','>180','INF']
    text(12,10,'NR',3)
    title={'gap':'GAP','cover_minmax':'COVER MINMAX','cover_log2sd':'COVER LOG2SD','insufficient':'UNDER','excessive':'OVER'}[metric]
    text(110,10,title+' '+direction.upper(),3)
    text(260,32,'DR DAYS',2)
    for j,label in enumerate(labels):text(110+j*105,48,label,2)
    for i,label in enumerate(['0','1-5','6-20','>20']):
        text(8,105+i*60,label,2)
        for j,v in enumerate(grid[i]):
            shade=0 if v is None else min(1,max(0,v/high))
            color=(190,190,190) if v is None else (int(247-160*shade),int(251-100*shade),int(255-60*shade))
            rect(100+j*105,80+i*60,100,54,color)
            text(110+j*105,98+i*60,'NA' if v is None else f'{v:.2f}',2)
    text(100,338,'0',2)
    for x in range(300):
        shade=x/299
        rect(130+x,338,1,16,(int(247-160*shade),int(251-100*shade),int(255-60*shade)))
    text(440,338,f'{high:.2f}',2)
    def chunk(tag,data):
        return struct.pack('!I',len(data))+tag+data+struct.pack('!I',zlib.crc32(tag+data)&0xffffffff)
    raw=b''.join(b'\0'+row for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+
                     chunk(b'tEXt',b'Description\0'+f'{metric}; {direction}; rows=n_R, columns=delta_R days; NA=missing; scale=0..{high}'.encode())+
                     chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
    emit(path.with_suffix('.json'),dict(metric=metric,direction=direction,vmin=0,vmax=high,
                                     rows=['0','1-5','6-20','>20'],columns=labels,values=grid))
