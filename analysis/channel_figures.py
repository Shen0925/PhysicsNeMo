from metrics import *
import os, math
from PIL import Image,ImageDraw,ImageFont
from xml.sax.saxutils import escape
from functools import lru_cache
q=4
from paths import OUTPUT
import os
ink=OUTPUT/'figures'
ink.mkdir(exist_ok=True)
F=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
@lru_cache(None)
def face(sz,b):
    for fn in (os.getenv("PINN_FONT"), F/('simhei.ttf' if b else 'simsun.ttc'),
               F/'msyh.ttc', '/System/Library/Fonts/PingFang.ttc',
               '/System/Library/Fonts/STHeiti Medium.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if fn and Path(fn).is_file():
            return ImageFont.truetype(str(fn), int(sz*q))
    raise FileNotFoundError("Set PINN_FONT to an installed Chinese TTF or TTC font file.")
from PIL import ImageColor
NAVY='#153968'
BLUE='#124B92'
JADE='#006F60'
RED='#B5381D'
TYPE='#142432'
RULE='#40566B'
def col(c):
 if isinstance(c,str):return c
 return {0:TYPE,195:'#ABBAC2',154:'#697E8B',50:'#293E4F'}.get(c,'#'+('%02x'%c)*3)
def ramp(colors,x):
 from math import floor
 t=max(0,min(1,x))*(len(colors)-1)
 j=min(len(colors)-2,int(t));frac=t-j
 a=ImageColor.getrgb(colors[j]);b=ImageColor.getrgb(colors[j+1])
 return '#%02x%02x%02x'%tuple(round(u+(v-u)*frac) for u,v in zip(a,b))
FLOW=['#0D204A','#153E82','#005C91','#007877','#18894F','#8F8C21','#CB8510']
ERROR=['#21132E','#621839','#90203A','#B83723','#CE5616','#DE8013']

def start(height):
 global pic,draw,svg,H
 H=height;pic=Image.new('RGB',(460*q,H*q),'white');draw=ImageDraw.Draw(pic)
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="{H}" viewBox="0 0 460 {H}"><rect width="100%" height="100%" fill="#fff"/>']
def finish(n):
 pic.save(ink/f'g{n}.png')
 pic.resize((690,int(H*1.5)),Image.Resampling.LANCZOS).save(ink/f'c{n}.png')
 Path(ink/f'g{n}.svg').write_text(''.join(svg)+'</svg>',encoding='utf-8')
def text(x,y,s,size=16,b=False,anch='middle',c=0):
 s=str(s);f=face(size,b);fam='SimHei' if b else 'SimSun'
 if '²' in s:
  f=ImageFont.truetype(str(F/'msyh.ttc'),round((size-1)*q)) if (F/'msyh.ttc').exists() else face(size-1,False);fam='Microsoft YaHei';size-=1
 elif s.isascii() and not b:
  f=ImageFont.truetype(str(F/'arial.ttf'),round((size-1)*q)) if (F/'arial.ttf').exists() else face(size-1,False);fam='Arial';size-=1
 t={'start':'l','middle':'m','end':'r'}[anch]
 draw.text((round(x*q),round(y*q)),s,font=f,fill=col(c),anchor=t+'m')
 svg.append(f'<text x="{x}" y="{y+size*.33:.2f}" font-size="{size}" text-anchor="{anch}" font-family="{fam}" fill="{col(c)}">{escape(s)}</text>')
def rect(x,y,wd,ht,c):
 draw.rectangle([round(v*q) for v in (x,y,x+wd,y+ht)],fill=col(c))
 svg.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{wd:.3f}" height="{ht:.3f}" fill="{col(c)}"/>')
def line(x,y,u,v,c=0,w=1.6):
 draw.line([round(vv*q) for vv in (x,y,u,v)],fill=col(c),width=round(w*q))
 svg.append(f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{col(c)}" stroke-width="{w}"/>')
def curve(X,Y,c=0,w=2,dash=0):
 pts=list(zip(X,Y))
 if dash:
  cycle=0
  for (x,y),(u,v) in zip(pts,pts[1:]):
   ln=math.hypot(u-x,v-y)
   if ln<.001: continue
   a0=0
   while a0<ln-.0001:
    step=min(dash-cycle%dash,ln-a0)
    if step<1e-6:cycle=round(cycle/dash)*dash;continue
    if int(cycle/dash)%2==0:line(x+(u-x)*a0/ln,y+(v-y)*a0/ln,x+(u-x)*(a0+step)/ln,y+(v-y)*(a0+step)/ln,c,w)
    a0+=step;cycle+=step
  return
 draw.line([(round(x*q),round(y*q)) for x,y in pts],fill=col(c),width=round(w*q),joint='curve')
 svg.append(f'<polyline points="'+ ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)+f'" stroke="{col(c)}" stroke-width="{w}" fill="none" stroke-linejoin="round"/>')
def leg(x,y,label,c=0,w=2,dash=0):
 curve([x,x+29],[y,y],c,w,dash);text(x+35,y,label,15,False,'start')
def axes(top,bt,yl,yh,yt,xt,xl,xh,xtitle,left=54,right=447):
 X=lambda x:left+(right-left)*(np.asarray(x)-xl)/(xh-xl)
 Y=lambda y:bt-(bt-top)*(np.asarray(y)-yl)/(yh-yl)
 for v,s in yt:line(left,Y(v),right,Y(v),195,.84);text(left-9,Y(v),s,15,False,'end')
 for v,s in xt:line(X(v),bt,X(v),bt+5);text(X(v),bt+16,s,15)
 line(left,bt,right,bt);line(left,top,left,bt)
 text((left+right)/2,bt+37,xtitle,15)
 return X,Y
def title(y,s):text(4,y,s,17,True,'start')

start(464)
leg(22,15,'流动项',BLUE,2.8)
leg(156,15,'传热项',JADE,2.6)
leg(292,15,'加权边界项',RED,2.65,5)
for j,m in enumerate(methods):
 t=j*218
 title(46+t,['(a)  基础 PyTorch','(b)  PhysicsNeMo'][j])
 X,Y=axes(t+69,t+196,-7,-1,[(i,str(i)) for i in (-7,-6,-5,-4,-3,-2,-1)],[(i,str(i)) for i in range(0,11,2)],0,10,'训练步数 / 千步',44,440)
 text(439,46+t,'损失的常用对数',15,False,'end')
 for var,weight,c,da in [('ns',1,BLUE,0),('heat',1,JADE,0),('bc',10,RED,5)]:
  hh=[history[m+'_'+str(seed)] for seed in conf['seeds']]
  y=np.log10(np.mean([h[var][1:]*weight for h in hh],axis=0))
  assert y.min()>=-7 and y.max()<=-1
  curve(X(hh[0]['step'][1:]/1000),Y(y),c,2.55,da)
finish(6)
start(419)
for j,lab in enumerate(['解析场','预测场','绝对误差']):
 text(96+j*142,14,lab,17,True,c=[NAVY,NAVY,RED][j])
dat=grids['nemo_11','test']
for i,(var,lo,hi,mx,label) in enumerate([('u',0,1.01,.00085,'u'),('c',-.001,.165,.00022,'c')]):
 y=57+181*i
 text(9,y-16,['(a)  u','(b)  c'][i],16,True,'start')
 text(184,y-16,['0 ~ 1.01','-0.001 ~ 0.165'][i],15)
 text(381,y-16,'0 ~ '+str(mx),15)
 for j,k in enumerate(['true','pred','abs']):
  x=32+j*142
  a=dat[k+'_'+var].reshape(63,63).T[::-1]
  v=(a-lo)/(hi-lo) if j<2 else a/mx
  assert v.min()>=0 and v.max()<=1
  pal=np.array([ImageColor.getrgb(s) for s in (FLOW if j<2 else ERROR)])
  rgb=np.stack([np.interp(v,np.linspace(0,1,len(pal)),ch) for ch in pal.T],axis=-1)
  pic.paste(Image.fromarray(rgb.round().astype('uint8')).resize((126*q,126*q),Image.Resampling.NEAREST),(x*q,y*q))
  for xx,yy,xx1,yy1 in [(x,y,x+126,y),(x,y+126,x+126,y+126),(x,y,x,y+126),(x+126,y,x+126,y+126)]:line(xx,yy,xx1,yy1,50,1)
  for at,t in [(14,'0.02'),(63,'x'),(112,'0.98')]:text(x+at,y+139,t,13)
 for pos,t in [(5,'0.98'),(63,'y'),(121,'0.02')]:text(28,y+pos,t,13,False,'end')
for x0,xa,pal in [(47,277,FLOW),(330,436,ERROR)]:
 text(x0-12,402,'低',14)
 for i in range(128):rect(x0+i*(xa-x0)/128,396,(xa-x0)/128+.25,12,ramp(pal,i/127))
 text(xa+12,402,'高',14)
pic.save(ink/'g7.png')
pic.resize((690,629),Image.Resampling.LANCZOS).save(ink/'c7.png')
start(433)
leg(47,16,'温度变量误差',BLUE,2.8)
leg(254,16,'传热方程残差',RED,2.8,6)
for i,m in enumerate(methods):
 t=202*i
 title(46+t,['(a)  基础 PyTorch','(b)  PhysicsNeMo'][i])
 text(440,46+t,'均方根（乘以 100000）',15,False,'end')
 X,Y=axes(t+67,t+181,0,16,[(i,str(i)) for i in [0,4,8,12,16]],[(i/4,str(i/4).rstrip('0').rstrip('.') if i else '0') for i in range(5)],0,1,'横向坐标 y',43,440)
 for key,c,da in [('abs_c',BLUE,0),('heat',RED,6)]:
  a=np.array([grids[m+'_'+str(seed),'test'][key].reshape(63,63) for seed in conf['seeds']])
  y=np.sqrt((a**2).mean((0,1)))*1e5
  x=np.arange(1,64)/64
  curve(X(x),Y(y),c,2.8,da)
  p=y.argmax()
  rect(X(x[p])-3,Y(y[p])-3,6,6,c)
finish(8)
