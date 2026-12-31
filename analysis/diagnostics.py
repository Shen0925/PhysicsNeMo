from pathlib import Path
import torch, numpy as np, csv, json
from torch.nn import functional as F
torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
from paths import ARCHIVE, OUTPUT
root=ARCHIVE/'exp3/20261223_111413'
sc=torch.tensor([1.,1.,.08,.17])
def pred(x,w):
    y=x*2-1
    for j,(a,b) in enumerate(w):
        y=F.linear(y,a,b)
        if j!=4:y=F.silu(y)
    return y*sc
def exact(xy):
    x,y=xy.split(1,1)
    return torch.cat((4*y*(1-y),0*y,-.08*x,.001*x+y**3/3-y**4/6),1)
def calc(x,w):
    f=pred(x,w)
    u,v,p,c=f.split(1,1)
    def grad(t):return torch.autograd.grad(t.sum(),x,create_graph=True)[0].split(1,1)
    def transport(t,k):
        tx,ty=grad(t)
        return u*tx+v*ty-k*(grad(tx)[0]+grad(ty)[1])
    px,py=grad(p)
    r=torch.cat((grad(u)[0]+grad(v)[1],transport(u,.01)+px,transport(v,.01)+py,transport(c,.002)),1)
    return f,r
def g(loss,ps):
    return torch.cat([t.flatten() for t in torch.autograd.grad(loss,ps,retain_graph=True)])
def angle(x,y):
    return (x@y/(x.norm()*y.norm())).item()
def evaluate(w,t,dograd=False):
    ps=sum(([a,b] for a,b in w),[])
    xall=torch.cartesian_prod(t,t)
    gn=gh=0
    if dograd:
        z=torch.linspace(0,1,65)
        bc=torch.cat([torch.stack(t1,1) for t1 in ((z*0,z),(z*0+1,z),(z,z*0),(z,z*0+1))])
        gb=g(10*(((pred(bc,w)-exact(bc))/sc)**2).sum(1).mean(),ps)
    data=[]
    for x in xall.split(512):
        xx=x.detach().requires_grad_()
        f,r=calc(xx,w)
        if dograd:
            gn=gn+g(r[:,:3].square().sum()/len(xall),ps)
            gh=gh+g((r[:,3]/.17).square().sum()/len(xall),ps)
        data.append(torch.cat((f,r),1).detach())
    full=torch.cat(data)
    y=exact(xall)[:,3]
    met={'rmsHeat':float(full[:,-1].square().mean().sqrt()*1e5),'relTemp':float((full[:,3]-y).norm()/y.norm()*100),'rmsT':float((full[:,3]-y).square().mean().sqrt()*1e5)}
    if dograd:
        met.update(ns_h=angle(gn,gh),ns_b=angle(gn,gb),h_b=angle(gh,gb),pde_b=angle(gn+gh,gb),norms=[float(z.norm()) for z in (gn,gh,gb)])
    return met,full.numpy()
rows=[]
for kind in ['basic','nemo']:
    pref=[str(2*j) for j in range(5)] if kind=='basic' else ['layers.%d.linear'%j for j in range(4)]+['final_layer.linear']
    for seed in [11,22,33]:
        loc=root/(kind+'_'+str(seed))
        state=torch.load(loc/'model.pt',map_location='cpu',weights_only=True)
        w=[tuple(state[s+'.'+k].double().requires_grad_() for k in ('weight','bias')) for s in pref]
        tr,_=evaluate(w,(2*torch.arange(128)+1)/256,True)
        for a,b in w:a.requires_grad_(False);b.requires_grad_(False)
        te,p=evaluate(w,torch.arange(1,64)/64)
        ref=np.loadtxt(loc/'test.csv',delimiter=',',skiprows=1)
        delta=float(np.abs(p-np.column_stack((ref[:,6:10],ref[:,14:18]))).max())
        assert delta<6e-7
        de,_=evaluate(w,(2*torch.arange(256)+1)/512)
        row=dict(kind=kind,seed=seed,candidate=tr,test=te,dense=de,delta=delta)
        rows.append(row)
        print(f"{kind} {seed} | cos(flow,heat)={tr['ns_h']:.6f} | dense c error={de['relTemp']:.6f}%",flush=True)
(OUTPUT/"diagnostics.json").write_text(json.dumps(rows,indent=2),encoding='utf8')

