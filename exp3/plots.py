"""Plots use only Pillow and NumPy; all values come from the run CSVs."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def plot(path,history):
    def label(x,y,s,size=23,anchor='la',color='#142635'):
        try:font=ImageFont.truetype('arial.ttf',size)
        except OSError:font=ImageFont.load_default(size=size)
        draw.text((x,y),s,fill=color,font=font,anchor=anchor)
    a=np.loadtxt(path/'test.csv',delimiter=',',skiprows=1)
    img=Image.new('RGB',(1200,1510),'white');draw=ImageDraw.Draw(img)
    for j,s in enumerate(['Exact','PINN','Absolute error']):label(240+362*j,20,s,28,'ma')
    for i,s in enumerate('uvpc'):
        y=72+i*355
        label(32,y+140,s,30,'mm')
        lo,hi=a[:,[2+i,6+i]].min(),a[:,[2+i,6+i]].max()
        for j in range(3):
            x=82+362*j
            v=a[:,2+4*j+i].reshape(63,63).T[::-1]
            l,h=(lo,hi) if j!=2 else (0,v.max())
            colors=['#10204b','#145395','#007767','#298945','#bd8218'] if j!=2 else ['#23142c','#791939','#ae3028','#db7414']
            from PIL import ImageColor
            z=(v-l)/max(h-l,1e-30)
            palette=np.array([ImageColor.getrgb(c) for c in colors])
            rgb=np.stack([np.interp(z,np.linspace(0,1,len(colors)),c) for c in palette.T],-1)
            img.paste(Image.fromarray(rgb.astype('uint8')).resize((315,315),Image.Resampling.NEAREST),(x,y))
            label(x+157,y+319,f'{l:.3g}  to  {h:.3g}',19,'ma')
    img.save(path/'fields.png')
    img=Image.new('RGB',(1150,640),'white');draw=ImageDraw.Draw(img)
    curves=[('loss',1,'#17243c'),('ns',1,'#174989'),('heat',1,'#007663'),('bc',10,'#b0391d')]
    logs=np.log10(np.maximum([[r[k]*w for r in history] for k,w,_ in curves],1e-30))
    low,high=int(np.floor(logs.min())),int(np.ceil(logs.max()))+1
    label(18,10,'log10',20)
    for v in range(low,high+1,max(1,(high-low)//8)):
        y=550-465*(v-low)/(high-low)
        draw.line((85,y,1080,y),fill='#adb6bc');label(70,y,str(v),21,'rm')
    for j,(k,w,color) in enumerate(curves):
        label(158+232*j,28,'10 x BC' if w==10 else k,25,color=color)
        pts=[(85+995*r['step']/history[-1]['step'],550-465*(v-low)/(high-low)) for r,v in zip(history,logs[j])]
        draw.line(pts,fill=color,width=4)
        x,y=pts[-1];draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
    for f in (0,.25,.5,.75,1):label(85+995*f,562,'%g'%(history[-1]['step']*f),21,'ma')
    label(576,598,'Adam step',23,'ma')
    img.save(path/'loss.png')

