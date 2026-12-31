from basis import *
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
# 1 fixed grid
start(190)
for k,(x,label) in enumerate([(18,'训练点'),(143,'测试点'),(270,'候选截面')]):
 rect(x,8,12,12,[NAVY,RED,JADE][k]);text(x+19,14,label,15,False,'start')
for i in range(120):
 for j in range(55):
  x=56+i*3.24;y=35+(54-j)*2.07
  te=i%3==0 and i>0 and (j>0 and j%3==0 and j<54)
  if i==119:rect(x-1.6,y-.8,4.8,2.4,JADE)
  elif te:rect(x-1.96,y-1.84,3.92,3.68,RED)
  else:rect(x-.61,y-.58,1.22,1.16,NAVY)
for v in [-.45,0,.45]:text(46,35+(27-v*60)*2.07,('%g'%v),14,False,'end')
text(12,91,'y',17)
for v in [.12,.6,1.1,1.6,2.1,2.5]:text(56+(v-.12)*50*3.24,162,'%g'%v,15)
text(250,181,'x',17)
finish(1)
# two curves
h=[rows(1,'runs/nemo_%d/history.csv'%s) for s in seeds]
mean=lambda k:np.mean([arr(t,k) for t in h],0)
x=mean('step')[3:]/1000
xt=[(i,i) for i in range(0,51,10)]
start(470);title(12,'(a)  各项损失的常用对数')
leg(42,39,'数据项',BLUE,2.35);leg(177,39,'流动项',JADE,2.6);leg(311,39,'传热项',RED,2.45,5)
X,Y=axes(57,182,-7,1,[(i,i) for i in [-7,-5,-3,-1,1]],xt,0,50,'训练步数 / 千步',42,444)
for k,c,w,d in [('data',BLUE,2.35,0),('ns',JADE,2.6,0),('ad',RED,2.45,5)]:curve(X(x),Y(np.log10(mean(k)[3:])),c,w,d)
title(248,'(b)  参数估计值 / (m²/s)（对数刻度）')
leg(65,274,'运动黏度',BLUE,3.0);leg(211,274,'热扩散率',RED,3.0);leg(347,274,'参考值',RULE,1.9,5)
X,Y=axes(296,421,-2.83,-.80,[(np.log10(i),str(i)) for i in [.002,.005,.01,.02,.05,.1]],xt,0,50,'训练步数 / 千步',58,444)
for k,c,r in [('nu',BLUE,.01),('D',RED,.002)]:
 curve(X([0,50]),Y(np.log10([r,r])),RULE,1.9,5);curve(X(x),Y(np.log10(mean(k)[3:])),c,3.0)
finish(2)
# field maps
start(505)
f=field(11);te=f['subset']=='test';truth=f['true'][te];pred=f['pred'][te]
for j,s in enumerate(['参考场','预测场','绝对误差']):text(98+143*j,13,s,16,True,c=RED if j==2 else NAVY)
for i,(v,lo,hi,d) in enumerate([('u',.4,1.8,.0036),('v',-.30,.30,.0024),('p',0,.48,.0015),('T / K',295,332,.52)]):
 y=50+111*i
 text(3,y-11,'('+chr(97+i)+') '+v,15,True,'start');text(160,y-11,'场值 '+str(lo)+' ~ '+str(hi),14);text(376,y-11,'0 ~ '+str(d),14)
 for j,data in enumerate([truth,pred,abs(truth-pred)]):
  x=32+143*j;Z=data[:,i].reshape(39,17)
  A,B=(lo,hi) if j<2 else (0,d)
  for l in range(39):
   for k in range(17):
    c=ramp(ERROR if j==2 else FLOW, np.clip((Z[l,k]-A)/(B-A),0,1)**(.63 if j==2 else 1))
    rect(x+l*3.35,y+(16-k)*3.5,3.64,3.81,c)
  for x1,y1,x2,y2 in [(x,y,x+131,y),(x,y+60,x+131,y+60),(x,y,x,y+60),(x+131,y,x+131,y+60)]:line(x1,y1,x2,y2,50,.9)
  for loc,lab in [(14,'0.18'),(65,'x'),(116,'2.46')]:text(x+loc,y+73,lab,13)
 for t,s in [(1,'0.4'),(30,'y'),(59,'-0.4')]:text(27,y+t,s,13,False,'end')
for x0,xa,palette in [(48,277,FLOW),(332,433,ERROR)]:
 text(x0-11,480,'低',14)
 for i in range(128):
  u=i/127
  rect(x0+i*(xa-x0)/128,474,(xa-x0)/128+.25,13,ramp(palette,u**(.63 if palette is ERROR else 1)))
 text(xa+12,480,'高',14)
finish(3)
# paired changes
start(430)
title(13,'(a)  相对基准的 D 变化率 / %')
leg(91,40,'权重 0.1',BLUE,2.85);leg(258,40,'权重 10',RED,2.85,6)
X,Y=axes(57,176,-1,.2,[(i,'%g'%i) for i in [-1,-.75,-.5,-.25,0]],[(i,i) for i in range(0,11,2)],0,10,'训练步数 / 千步',58,442)
l=rows(2,'runs/all_steps.csv')
for wt,c,ds in [(.1,BLUE,0),(10,RED,6)]:
 t=[r for r in l if float(r['weight'])==wt and float(r['step'])<=10000]
 curve(X(arr(t,'step').reshape(3,-1)[0]/1000),Y(arr(t,'relative_diff_D_pct').reshape(3,-1).mean(0)),c,2.85,ds)
title(241,'(b)  D 终值相对误差的变化 / 百分点')
rect(91,262,20,10,BLUE);text(151,267,'权重 0.1',15)
rect(258,262,20,10,RED);text(312,267,'权重 10',15)
X,Y=axes(293,383,-.0013,.005,[(v,'%g'%v) for v in [-.001,0,.002,.004]],[(j,s) for j,s in enumerate(seeds)],-.5,2.5,'随机种子',65,447)
for j,s in enumerate(seeds):
 for wt,gray,dx in [(.1,BLUE,-31),(10,RED,3)]:
  delta=next(float(r['delta_D_error_pct']) for r in b if int(r['seed'])==s and float(r['weight'])==wt)
  rect(X(j)+dx,min(Y(0),Y(delta)),26,max(1,abs(Y(0)-Y(delta))),gray)
  if delta==0:text(X(j)+dx+12,Y(0)-11,'0',14,c=RED)
line(65,Y(0),447,Y(0),0,1.2)
finish(4)
# cumulative derivative weights
start(273);text(9,15,"累计占比 / %",15,False,"start");leg(23,40,'点数',JADE,2.35,6);leg(128,40,'平方和',BLUE,2.85);leg(263,40,'偏差贡献',RED,2.6,3)
X,Y=axes(59,226,-16,105,[(i,i) for i in [0,25,50,75,100]],[(v,'%g'%v) for v in [.12,.52,.92,1.32,1.72,2.12,2.5]],.12,2.50,'流向坐标 x',52,439)
data=[]
for s in seeds:
 f=field(s);tr=f['subset']=='train';A=f['A'][:,2];B=f['B'][:,2];cc=[]
 for colm in [np.ones_like(B),B**2,(A-.002*B)*B]:
  values=(tr*colm).reshape(120,55).sum(axis=1);cc.append(values.cumsum()/values.sum()*100)
 data.append(cc)
for loc in [.92,1.72]:line(X(loc),Y(-16),X(loc),Y(105),154,1.3)
for g,(c,w,da) in zip(np.mean(data,axis=0),[(JADE,2.35,6),(BLUE,2.85,0),(RED,2.6,3)]):curve(X(f['xy'][::55,0]),Y(g),c,w,da)
finish(5)

