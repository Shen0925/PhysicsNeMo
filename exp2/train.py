"""Paired inverse PINN training, adapted from both scripts in ../source/."""
from pathlib import Path
import sys, argparse, csv, hashlib, json, math, os, random, time
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import source.basic_inverse_pinn as base
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent/'source/heat_sink_Pr5_clipped2.csv'
DEVICE = 'cuda'
SEEDS = [11,22,33]
BATCH = 1024
STEPS = 50000
def split():
    xy, f, c = base.load_data(DATA)
    a = np.column_stack((xy,f,c))
    pts, idx, group, count = np.unique(xy,axis=0,return_index=True,return_inverse=True,return_counts=True)
    assert len(idx)==6600 and np.all(count==2) and np.array_equal(a[idx[group.ravel()]],a)
    i,j = np.rint((pts[:,0]-.12)*50).astype(int), np.rint((pts[:,1]+.45)*60).astype(int)
    assert np.array_equal(i*55+j,np.arange(6600))
    test=(i>0)&(i%3==0)&(j>0)&(j<54)&(j%3==0)
    outlet=i==119
    part = np.where(outlet,'outlet',np.where(test,'test','train'))
    assert [sum(part==key) for key in ['train','test','outlet']]==[5882,663,55]
    return a[idx],part

def setup(kind,seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    nets=nn.ModuleList([base.MLP(3),base.MLP(1)])
    if kind=='basic':
        return nets.to(DEVICE),base.residuals
    from source.train_inverse_pinn import FullyConnected, PhysicsInformer, NavierStokes, AdvectionDiffusion
    models=nn.ModuleList([FullyConnected(in_features=2,out_features=k) for k in (3,1)])
    with torch.no_grad():
        for p,q in zip(models.parameters(),nets.parameters(),strict=True):
            assert p.shape==q.shape
            p.copy_(q)
    kw=dict(grad_method='autodiff',device=torch.device(DEVICE))
    names=['continuity','momentum_x','momentum_y']
    ns=PhysicsInformer(required_outputs=names,equations=NavierStokes(nu='nu'),
        detach_names=[s+t for s in ('u','v','p') for t in ('','__x','__y','__x__x','__y__y') if s!='p' or len(t)<=3],**kw)
    ad=PhysicsInformer(required_outputs=['advection_diffusion'],equations=AdvectionDiffusion(D='D'),
        detach_names=['u','v','c','c__x','c__y','c__x__x','c__y__y'],**kw)
    def physics(f,c,x,nu,d):
        u,v,p=f.split(1,1)
        extra=dict(u=u,v=v,coordinates=x)
        r=ns.forward(dict(p=p,nu=nu.expand(len(x),1),**extra))
        s=ad.forward(dict(c=c,D=d.expand(len(x),-1),**extra))
        return *(r[k] for k in names),s['advection_diffusion']
    return models.to(DEVICE),physics

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def run(kind,seed,root,steps,stop,graph=True,weights=None):
    start=time.perf_counter()
    out=root/f'{kind}_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    path=out/'state.pt'
    a,part=split()
    data=torch.tensor(a[part=='train'],dtype=torch.float32,device=DEVICE)
    nets,physics=setup(kind,seed)
    if weights is None:
        weights=[1.,0.1,10.]
    w=data.new_tensor(weights)
    # Detached fields and nu are common. Adam maintains independent moments for each log D.
    z=nn.Parameter(data.new_full((len(w)+1,),math.log(.1)))
    lr=data.new_tensor(.001)
    opt=torch.optim.Adam([*nets.parameters(),z],lr=lr,capturable=True,fused=True)
    rng=np.random.default_rng(seed)
    cfg=dict(kind=kind,seed=seed,weights=weights,steps=steps,batch=BATCH,init=.1,
             lr=.001,decay=.95,decay_steps=500,layers=6,width=512,activation='silu',
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__,
             sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),graph=graph,
             precision=torch.get_float32_matmul_precision())
    hist=[]
    done=0
    prior=0.
    if path.exists():
        st=torch.load(path,map_location=DEVICE,weights_only=True)
        assert st['config']==cfg
        done=st['step']
        if done==steps:
            print(out.name,'already trained')
            return
        nets.load_state_dict(st['nets'])
        z.data.copy_(st['z'])
        opt.load_state_dict(st['opt'])
        opt.param_groups[0]['lr']=lr
        rng.bit_generator.state=st['rng']
        hist=st['log']
        prior=st['seconds']
        del st
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    batch=torch.empty(BATCH,dtype=torch.int64,device=DEVICE)
    def update():
        opt.zero_grad(set_to_none=True)
        sample=data.index_select(0,batch)
        x=sample[:,:2].detach().requires_grad_()
        flow,c=nets[0](x),nets[1](x)
        fit=nn.functional.mse_loss(flow,sample[:,2:5])+nn.functional.mse_loss(c,sample[:,5:])
        pars=z.exp()
        cont,mx,my,ad=physics(flow,c,x,pars[0],pars[1:])
        ns=(cont.square()+mx.square()+my.square()).mean()
        ads=ad.square().mean(0)
        assert ads.shape==w.shape
        loss=fit+ns+(w*ads).sum()
        loss.backward()
        opt.step()
        return torch.cat([pars,fit.view(1),ns.view(1),ads])
    print(out.name,'from',done,'to',stop, 'setup',round(time.perf_counter()-start,2),flush=True)
    torch.cuda.synchronize()
    t0=time.perf_counter()
    g=None
    step=done
    logpath=out/'history.csv'
    cols=['step','weight','nu_before','D_before','data','ns','ad','weighted_ad','total','nu','D','lr','seconds']
    with logpath.open('w',encoding='utf8',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(cols)
        writer.writerows(hist)
        while step<stop:
            k=min(100,stop-step,100-step%100)
            samples=np.stack([rng.choice(len(data),BATCH,replace=False) for _ in range(k)])
            batches=torch.from_numpy(samples).to(DEVICE)
            rates=torch.tensor([.001*.95**(i/500.) for i in range(step,step+k)],device=DEVICE)
            for j in range(k):
                batch.copy_(batches[j])
                lr.copy_(rates[j])
                if graph and step-done>=3:
                    if g is None:
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                            stats=update()
                    g.replay()
                else:
                    stats=update()
                step+=1
                if step in (1,10,50) or step%100==0 or step==stop:
                    values=stats.detach().tolist()
                    params=z.detach().exp().tolist()
                    assert all(math.isfinite(v) for v in values+params)
                    elapsed=prior+time.perf_counter()-t0
                    m=len(weights)
                    fit,ns=values[m+1:m+3]
                    for n,weight in enumerate(weights):
                        ad=values[m+3+n]
                        row=[step,weight,values[0],values[n+1],fit,ns,ad,ad*weight,fit+ns+ad*weight,*[params[0],params[n+1]],lr.item(),elapsed]
                        writer.writerow(row)
                        hist.append(row)
                    file.flush()
                    if step in (1,100) or step%1000==0 or step==stop:
                        print(out.name,step,round(elapsed,2),'sec',params,flush=True)
            if step%1000==0 or step==stop:
                assert int(opt.state[z]['step'].item())==step
                save(dict(config=cfg,step=step,seconds=elapsed,nets=nets.state_dict(),z=z.detach(),
                          opt=opt.state_dict(),rng=rng.bit_generator.state,log=hist),path)
    print('saved',path,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='runs')
    p.add_argument('--steps',type=int,default=STEPS)
    p.add_argument('--stop',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--kinds',nargs='+',choices=['nemo'],default=['nemo'])
    p.add_argument('--eager',action='store_true')
    args=p.parse_args()
    root=ROOT/args.root
    root.mkdir(exist_ok=True,parents=True)
    a,part=split()
    with (root/'split.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['x','y','subset'])
        wr.writerows((x,y,s) for (x,y),s in zip(a[:,:2],part))
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            for kind in args.kinds:
                run(kind,seed,root,args.steps,min(args.stop or args.steps,args.steps),not args.eager)
                torch.cuda.empty_cache()
if __name__=='__main__':
    main()
