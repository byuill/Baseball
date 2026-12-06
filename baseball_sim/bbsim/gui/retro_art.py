"""Original Pixel Park artwork. All dynamic sprites are cached, opaque pixel maps."""
from __future__ import annotations
from functools import lru_cache
import math
import zlib
import numpy as np
from PySide6.QtCore import QRect, Qt, QPointF
from PySide6.QtGui import QImage, QPainter, QColor, QPolygonF
from .retro_font import PixelFont

# Also includes all legacy HUD, banner, team and fireworks colours.
PALETTE = tuple(bytes.fromhex(h) for h in '''000000 fafafa ffb800 fce43c e8342c 46e65a 5adcec 8c8c96 161628 eeb888 269236 36a642 cc8e50 b0743e aa6e3c 12542e d6262e 244ac4 f28c0a 00968c 7c34b0 1e1e24 8c1a2c e6c400 4696ec 606068 006e3c ec5c96 c83c3c 3c5ac8 e6d250 f0f0f0 5ab45a e68228 a050aa 5ac8d2 080810 3c3c50 323240 182d38 31515c 527681 8a9b9a b8c8bc 79a9b0 284e3e 3b7950 60a36b 254a35 75513b 56382d d9ac70 996546 694331 d8d4b7 8c9aab 4e5b70 fff4ce 29466a 142436 394961 537d98'''.split())
PALETTE = tuple(tuple(x) for x in PALETTE)
INK, WHITE, GOLD, YELLOW, RED, GREEN, CYAN, GRAY = PALETTE[:8]
PANEL, SKIN = PALETTE[36], PALETTE[9]
STEEL, RAIL, CONCRETE, LIGHT = PALETTE[39:43]
PANTS, SHADE, GLOVE = PALETTE[54], PALETTE[55], PALETTE[49]

def col(rgb):
    return QColor(*rgb)

def rect(p, x, y, w, h, rgb):
    p.fillRect(int(x), int(y), int(w), int(h), col(rgb))

def line(p, a, b, rgb):
    p.setPen(col(rgb))
    p.drawLine(int(a[0]), int(a[1]), int(b[0]), int(b[1]))

def panel(p, x, y, w, h, accent=GOLD):
    rect(p,x,y,w,h,INK); rect(p,x+1,y+1,w-2,h-2,STEEL)
    rect(p,x+2,y+2,w-4,h-4,PANEL); rect(p,x+2,y+2,w-4,1,accent)
    rect(p,x+2,y+h-3,w-4,1,RAIL)

# 13 x 15 sprites, feet anchored at the bottom centre. Each map uses
# <=8 colours: outline, jersey, cap, skin, pants, shade, glove, highlight.
HEAD = ('....oooo.....','...ojjjjo....','...ojjjjjo...','...ossso.....','...oshoso....','....ooo......')
TORSO = ('...ojjjjo....','..osjjjjogo..','..osjjjjogo..','...ojjjjo....','....oooo.....')
LEGS = ('....opqo.....','....opqo.....','...opooqo....','...oo.oo.....')

def make(head=HEAD, torso=TORSO, legs=LEGS):
    return head+torso+legs

STAND = make()
RUN = (
    make( torso=('...ojjjjo....','..osjjjjoo...','...ojjjjoso..','....jjjjogo..','....oooo.....'),legs=('...oppo......','..opo.po.....','.opo...opo...','.oo.....oo...')),
    make( torso=('...ojjjjo....','...ojjjjoso..','..osjjjjo....','..ogjjjjo....','....oooo.....'),legs=('....oppo.....','...opopo.....','..opo.po.....','..oo..oo.....')),
    make( torso=('...ojjjjo....','..osjjjjoo...','...ojjjjoso..','....jjjjogo..','....oooo.....'),legs=('....oppo.....','....oopo.....','...opoopo....','...oo..oo....')),
    make( torso=('...ojjjjo....','...ojjjjoso..','..osjjjjo....','..ogjjjjo....','....oooo.....'),legs=('....oppo.....','...opo.po....','..opo...opo..','..oo.....oo..')),
)
WIND = make(torso=('...ojjjjo....','...ojjjjoo...','..osjjjogo...','...ojjjoo....','....oooo.....'),legs=('....oppo.....','...opppo.....','...ooo.po....','.......oo....'))
KICK = make(torso=('...ojjjjo....','..osjjjjoo...','...ojjjogo...','....jjjoo....','....oooo.....'),legs=('..oooppo.....','..opppo......','..oo..po.....','......oo.....'))
THROW = make(torso=('..oojjjjoo...','.osojjjjoso..','..oojjjjo.oo.','...ojjjjo....','....oooo.....'),legs=RUN[0][-4:])
FOLLOW = make(torso=('...ojjjjo....','..osjjjjoo...','...ojjjjoso..','...ojjjjo.oo.','....oooo.....'),legs=RUN[3][-4:])
CATCH = make(torso=('...ojjjjogo..','..osjjjjogo..','...ojjjjoo...','...ojjjjo....','....oooo.....'))
HIGH = make(head=('....oooo.ogo.','...ojjjjoogo.','...ojjjjjo.o.','...ossso.oso.','...oshosooso.','....ooo..oo..'),torso=('...ojjjjo....','..osjjjjoo...','...ojjjjo....','...ojjjjo....','....oooo.....'))
CROUCH = ('.............',)*3 + HEAD + ('..oojjjjoo...','..osjjjjogo..','...ojjjjoo...','..oppppppo...','..oo...poo...','..oo...oo....')
SLIDE = ('.............',)*7 + ('..oooo.......','.ojjjjo......','.ossso.......','..ojjjjoo....','..ojjjjjppoo.','...ooooppopo.','.......oooo..','.............')
DIVE = ('.............',)*7 + ('.......oooo..','......ojjjjo.','......ossso..','..ooojjjjogo.','.opppjjjjogo.','ooopooooooo..','.............','.............')
BAT = make(torso=('...ojjjjo....','..osjjjjoo...','...ojjjsso...','...ojjjjo....','....oooo.....'))
SWING = (WIND, THROW, FOLLOW, BAT)
POSES = {'stand':(STAND,), 'run':RUN, 'windup':(WIND,KICK), 'throw':(THROW,FOLLOW), 'crouch':(CROUCH,), 'catch':(CATCH,), 'high':(HIGH,), 'slide':(SLIDE,), 'dive':(DIVE,), 'bat':(BAT,), 'swing':SWING}

@lru_cache(maxsize=4096)
def sprite(jersey, pose, frame, depth, mirror, skin, pants=PANTS):
    maps=POSES.get(pose,POSES['stand']); rows=maps[frame%len(maps)]
    colors={'o':INK,'j':jersey,'s':skin,'h':WHITE,'p':pants,'q':SHADE,'g':GLOVE}
    im=QImage(13,15,QImage.Format_ARGB32); im.fill(0)
    for y,row in enumerate(rows):
        for x,c in enumerate(row):
            if c in colors: im.setPixel(x,y,col(colors[c]).rgba())
    if depth != 15: im=im.scaled(round(13*depth/15),depth,Qt.IgnoreAspectRatio,Qt.FastTransformation)
    return im.mirrored(True,False) if mirror else im

def skin_for(pid):
    return (SKIN,PALETTE[51],PALETTE[52],PALETTE[53])[zlib.crc32(str(pid).encode())%4]

def draw_sprite(p, x, y, jersey, pose, f, depth=15, mirror=False, pid=None, pants=PANTS):
    maps=POSES.get(pose,POSES['stand']); frame=(f//3)%len(maps)
    im=sprite(jersey,pose,frame,depth,mirror,skin_for(pid),pants)
    x,y=round(x),round(y)
    rect(p,x-2,y,5,1,PALETTE[48]); rect(p,x-3,y+1,2,1,PALETTE[48])
    p.drawImage(x-im.width()//2,y-im.height()+1,im)

def stadium(dims, seed, variant, g, park=None, night=False):
    """Build two fixed crowd states; geometry comes from the original projection."""
    W,H=g.W,g.H
    ys,xs=np.mgrid[:H,:W]; wy=(g.HOME_SY-ys)/g.SY; wx=(xs-g.CX)/(g.SX*(1-wy/g.PERSP))
    r=np.hypot(wx,wy); phi=np.degrees(np.arctan2(wx,wy)); fair=np.abs(phi)<=45
    D=np.interp(np.clip(phi,-45,45),[-45,-22.5,0,22.5,45],dims)
    inside=(fair&(r<=D))|(~fair&(wy<=min(dims[0],dims[4])*math.cos(math.pi/4)))
    # Same spectators in both variants, with small deterministic cheering changes.
    img=np.empty((H,W,3),np.uint8); img[:]=PALETTE[59] if night else PALETTE[44]
    stands=ys>=38; img[stands]=STEEL
    rng=np.random.default_rng(seed)
    shirts=rng.integers(28,36,size=(H//8+2,W//8+2))
    ty,tx=ys%8,xs%8; tile=shirts[ys//8,xs//8]
    img[stands & (ty==7)]=RAIL
    head=stands&(tx>=3)&(tx<=4)&(ty==2-(variant*(tile%2)))
    body=stands&(tx>=2)&(tx<=5)&(ty>=3-(variant*(tile%2)))&(ty<=5)
    img[head]=SKIN; img[body]=np.asarray(PALETTE,dtype=np.uint8)[tile[body]]
    img[stands & ((ty==0)|(ty==6))]=PANEL
    turf='artificial' in str(getattr(park,'turf','')).lower() or 'turf' in str(getattr(park,'turf','')).lower()
    grass=(PALETTE[45],PALETTE[46]) if night else (PALETTE[10],PALETTE[11])
    if turf: grass=(PALETTE[45],PALETTE[47])
    chk=((np.floor((wx+wy)/26)+np.floor((wy-wx)/26))%2)==0
    img[inside&chk]=grass[0]; img[inside&~chk]=grass[1]
    edge=(np.mod(wx+wy,26)<2)&((xs+ys)%2==0)
    img[inside&edge]=PALETTE[46]
    img[inside&fair&(r>D-15)]=PALETTE[14]
    md=np.hypot(wx,wy-59); inner=(abs(wx)+abs(wy-63.64))<=57
    dirt=inside&(((md<=95)&(abs(phi)<=50)&(wy>0)&~inner)|(md<=9.5)|(r<=13))
    for bx,by in g.BASES[1:4]: dirt|=inside&(np.hypot(wx-bx,wy-by)<=9)
    img[dirt]=PALETTE[12]; img[dirt&((xs*17+ys*31)%13==0)]=PALETTE[13]
    bgra=np.empty((H,W,4),np.uint8); bgra[:,:,:3]=img[:,:,::-1]; bgra[:,:,3]=255
    q=QImage(bgra.data,W,H,W*4,QImage.Format_RGB32).copy(); p=QPainter(q)
    p.setRenderHint(QPainter.Antialiasing,False)
    # Upper deck and roof. Scoreboard is overlaid separately with live scores.
    rect(p,0,38,W,3,CONCRETE); rect(p,0,41,W,2,INK)
    roof=str(getattr(park,'roof','')).lower()
    if roof in ('dome','retractable'):
        rect(p,0,34,W,5,RAIL)
        for x in range(0,W,28): line(p,(x,34),(x+12,43),CONCRETE)
    else:
        for x in (20,W-24):
            rect(p,x,35,2,26,STEEL); rect(p,x-6,35,14,5,INK)
            for j in range(3): rect(p,x-5+j*4,36,3,3,WHITE if night else LIGHT)
    pts=[g.proj(*g.ray(a,g.fence_at(dims,a))) for a in range(-45,46)]
    for s in (-1,1): line(p,g.proj(0,0),g.proj(*g.ray(45*s,g.fence_at(dims,45*s))),WHITE)
    p.setPen(Qt.NoPen); p.setBrush(col(PALETTE[15])); p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in pts]+[QPointF(x,y-g.WALL_PX) for x,y in reversed(pts)]))
    for a,b in zip(pts,pts[1:]): line(p,(a[0],a[1]-g.WALL_PX),(b[0],b[1]-g.WALL_PX),YELLOW)
    for x,y in pts[::5]: line(p,(x,y-6),(x,y-1),PALETTE[45])
    font=PixelFont()
    for a in (-40,-21,0,21,40):
        d=g.fence_at(dims,a); x,y=g.proj(*g.ray(a,d)); font.text(p,round(x)-8,round(y)-7,str(round(d)),WHITE)
    for x,y in (pts[0],pts[-1]):
        line(p,(x,y),(x,y-25),GOLD)
        for k in range(3): line(p,(x+1,y-22+k*4),(x+5,y-22+k*4),YELLOW)
    for bx,by in g.BASES[1:4]:
        x,y=g.proj(bx,by); rect(p,x-2,y-1,5,3,INK); rect(p,x-2,y-2,4,3,WHITE)
    x,y=g.proj(0,0); rect(p,x-2,y-1,5,2,WHITE)
    x,y=g.proj(0,60.5); rect(p,x-2,y,5,1,WHITE)
    for s in (-1,1):
        x,y=g.proj(s*20,1); p.setPen(col(WHITE)); p.setBrush(Qt.NoBrush); p.drawRect(round(x)-3,round(y)-4,5,5)
        x,y=g.proj(s*102,50); panel(p,round(x)-13,round(y)-5,26,11,RAIL)
        rect(p,x-11,y+2,22,2,CONCRETE)
        for k in range(4): rect(p,x-9+5*k,y-2,2,3,SKIN)
        x,y=g.proj(s*195,95); panel(p,round(x)-11,round(y)-5,22,10,RAIL)
        font.text(p,round(x)-8,round(y)-3,'BP',WHITE)
        x,y=g.proj(s*42,28); p.setPen(col(WHITE)); p.setBrush(Qt.NoBrush); p.drawEllipse(QRect(round(x)-3,round(y)-2,6,4))
    p.end(); return q


def curved_base(u, g):
    x,y=g.base_xy(u); i=min(int(max(0,u)),3); t=max(0,min(1,u-i))
    a,b=g.BASES[i],g.BASES[i+1]; dx,dy=b[0]-a[0],b[1]-a[1]
    norm=math.hypot(dx,dy) or 1; bow=4*math.sin(math.pi*t)
    return x+dy/norm*bow,y-dx/norm*bow


def actors(v,p,pl,f,g):
    e=pl.e; items=[]
    defense=getattr(v,'_art_defense',[]); defense=defense[pl.i] if defense else {}
    if e['type']!='final':
        for pos in g.FIELD_POS:
            (x,y),moving=pl.fielder_at(pos,f); (nx,ny),_=pl.fielder_at(pos,f+1)
            pose='run' if moving else ('crouch' if pos=='C' else 'stand')
            phase=f
            if pos=='P':
                if pl.pitcher_walk:
                    f0,f1,a,b=pl.pitcher_walk; t=min(1,max(0,(f-f0)/max(1,f1-f0)))
                    x,y=g.lerp(a[0],b[0],t),g.lerp(a[1],b[1],t); nx=b[0]; pose='run' if t<1 else 'stand'
                elif not moving:
                    for end,*_ in pl.pitches:
                        dt=f-(end-g.PITCH_F)
                        if 0<=dt<6: pose,phase='windup',dt
                        elif 6<=dt<12: pose,phase='throw',dt-6
            elif pos=='C' and not moving and any(0<=f-end<4 for end,*_ in pl.pitches): pose='catch'
            elif pos==e.get('pos') and e.get('res') not in ('HR','E'):
                contact=getattr(pl,'t_contact',10**9)
                for start,end,*_ in pl.balls:
                    if start==contact and end-3<=f<=end+4:
                        pose='high' if e.get('bb') in ('FB','PU') else ('crouch' if e.get('bb')=='GB' else 'catch')
                        if e.get('res') in ('OUT','DP','SF') and e.get('bb')=='LD' and math.hypot(x-g.FIELD_POS[pos][0],y-g.FIELD_POS[pos][1])>40:
                            pose='dive'
            if e['type']=='pa' and f>getattr(pl,'t_contact',10**9) and pose=='stand':
                for start,end,a,b,*_ in pl.balls:
                    if start<=f<start+5 and math.hypot(a[0]-x,a[1]-y)<8 and end>start+5:
                        pose='throw'; phase=f-start; nx=b[0]; break
            pid=pl.pitcher_pid if pos=='P' else defense.get(pos)
            items.append((y,x,pose,phase,pl.fld_col,nx<x,pid,PANTS))
        x,y=g.UMPIRE; x-=12; items.append((y,x,'throw' if e.get('res')=='K' and pl.t_result<=f<pl.t_result+15 else 'stand',f,PANEL,False,'ump',SHADE))
    runners=pl.runners_at(f)
    if not pl.runners and e['type'] not in ('half','final','ghost'):
        snapshot=e['before'] if f<pl.t_result else e['after']
        runners=[(pid,k+1,False) for k,pid in enumerate(snapshot['bases']) if pid is not None]
    for pid,u,moving in runners:
        x,y=curved_base(u,g); nx,ny=curved_base(min(u+.02,4),g)
        pose='run' if moving else 'stand'
        for r in pl.runners:
            if r['pid']==pid and moving and r['u1']<4 and 0<r['f1']-f<=5 and e['type']=='steal': pose='slide'
        items.append((y,x,pose,f//2 if e.get('res')=='HR' else f,pl.bat_col,nx<x,pid,PANTS))
    if pl.batter and f<pl.batter_until:
        pid,side=pl.batter; x=-13 if side=='R' else 13
        dt=f-pl.swing_f if pl.swing_f is not None else -100
        pose='swing' if -3<=dt<9 else 'bat'
        items.append((0,x,pose,max(0,dt+3),pl.bat_col,side=='L',pid,PANTS))
    for y,x,pose,phase,jersey,mirror,pid,pants in sorted(items,key=lambda i:-i[0]):
        sx,sy=g.proj(x,y); depth=9 if y>200 else 12 if y>70 else 15
        draw_sprite(p,sx,sy,jersey,pose,phase,depth,mirror,pid,pants)
        if pose in ('bat','swing'):
            d=-1 if mirror else 1
            if pose=='swing': line(p,(sx+d*2,sy-7),(sx+d*8,sy-8),PALETTE[51])
            else: line(p,(sx-d*2,sy-8),(sx-d*4,sy-15),PALETTE[51])
    b=pl.ball_at(f)
    if b is not None:
        x,y,z=b; gx,gy=g.proj(x,y); bx,by=g.proj(x,y,z)
        if g.HUD_H<gy<g.TICK_Y:
            rect(p,gx-1,gy,3 if z<25 else 1,1,PALETTE[48])
        if g.HUD_H<=by<g.TICK_Y:
            prev=pl.ball_at(f-1)
            if prev is not None and (e.get('hard') or e.get('bb')=='LD'):
                px,py=g.proj(*prev); dist=math.hypot(px-bx,py-by)
                if 1<dist<25:
                    rect(p,(px+bx)/2,(py+by)/2,2,1,GRAY)
            rect(p,bx-1,by-1,3,3,INK); rect(p,bx-1,by-1,2,2,WHITE); rect(p,bx+1,by,1,1,GRAY)
    for f0,x,y,txt in pl.flashes:
        if f0<=f<f0+18 and (f//3)%2==0:
            sx,sy=g.proj(x,y); v.font.text(p,int(sx)-8,int(sy)-20,txt,RED,shadow=INK)


def scoreboard(v,p,pl,f,g):
    # Live R/H/E values only; identical source of truth to the main HUD.
    x,y,w,h=122,39,76,22; panel(p,x,y,w,h,YELLOW)
    e=pl.e
    score=list(e['before']['score']); top=e.get('top',True)
    score[0 if top else 1]+=min(len(e.get('scored',[])),pl.scored_by(f))
    if f>=pl.length-1 or e['type']=='final': score=e['after']['score']
    v.font.text(p,x+5,y+4,v.away[:3],WHITE); v.font.text(p,x+26,y+4,str(score[0]),YELLOW)
    v.font.text(p,x+5,y+13,v.home[:3],WHITE); v.font.text(p,x+26,y+13,str(score[1]),YELLOW)
    v.font.text(p,x+48,y+4,'IN',GRAY); v.font.text(p,x+48,y+13,str(e.get('inning',1)),CYAN)


def banner(v,p,pl,f,g):
    if not pl.banner: return
    start,text,rgb,sub=pl.banner; dt=f-start
    if dt<0 or (dt>=70 and pl.e['type']!='final'): return
    font=v.font; scale=2 if font.width(text,2)<=g.W-28 else 1
    w=max(font.width(text,scale)+20,font.width(sub or '',1)+20,100)
    x=(g.W-w)//2; y=88; h=7*scale+16+(10 if sub else 0)
    # Integer slide, rather than a translucent banner.
    y-=max(0,8-dt)*4
    panel(p,x,y,w,h,rgb); rect(p,x+4,y+4,3,h-8,rgb); rect(p,x+w-7,y+4,3,h-8,rgb)
    c=WHITE if dt<18 and (dt//4)%2==0 else rgb
    font.text(p,(g.W-font.width(text,scale))//2,y+6,text,c,scale,shadow=INK)
    if sub: font.text(p,(g.W-font.width(sub))//2,y+7*scale+9,sub,WHITE)
    if pl.e['type']=='final' and dt>=12:
        panel(p,52,y+h+3,g.W-104,35,GOLD)
        for j,(key,lab) in enumerate((('wp','W'),('lp','L'),('sv','S'))):
            pid=v.g.get(key); name=g.short_name(v.name(pid)) if pid is not None else '-'
            font.text(p,59,y+h+7+j*9,f'{lab} {name}',WHITE)
