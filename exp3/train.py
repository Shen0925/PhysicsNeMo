"""Run from the pinn environment. No external datasets required."""
import argparse, csv, json, time, random, statistics, platform, sys
from pathlib import Path
from importlib.metadata import version
import torch
import numpy as np
from model import NU,D,H,NAMES,build,exact,basic_residual
from plots import plot

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT=Path(__file__).resolve().parent
SEEDS=(11,22,33)
def sync():
    if DEVICE.type=='cuda': torch.cuda.synchronize()

def save_csv(file, rows):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def edges(test=False):
    t=(torch.arange(64,device=DEVICE)+.5)/64 if test else torch.linspace(0,1,65,device=DEVICE)
    z=torch.zeros_like(t)
    return torch.cat([torch.stack(tup,1) for tup in [(z,t),(z+1,t),(t,z),(t,z+1)]])

def predict(net,x):
    # Normalize inputs inside the graph: all derivatives below are physical.
    y=net(x*2-1)
    return y*scale

def rms(a):return float(a.square().mean().sqrt())

def check():
    # Check the analytic solution, initialization, derivatives and parameter gradients.
    ref=None
    for kind in ('basic','nemo'):
        torch.manual_seed(11)
        net,eq=build(kind,DEVICE)
        x=torch.linspace(.05,.95,16,device=DEVICE)
        xy=torch.stack((x,x.flip(0)),1).requires_grad_()
        err=eq(xy,exact(xy)).abs().max().item()
        assert err<1e-6,err
        pred=predict(net,xy)
        r=eq(xy,pred)
        torch.testing.assert_close(r,basic_residual(xy,pred),atol=2e-6,rtol=2e-5)
        grad=torch.cat([g.flatten() for g in torch.autograd.grad(r.square().sum(),tuple(net.parameters()))])
        if ref is not None:
            for first,last in zip(ref,(pred,r,grad)):
                torch.testing.assert_close(first,last,atol=3e-5,rtol=1e-4)
        ref=(pred.detach(),r.detach(),grad.detach())
        print(kind,'analytic max residual',err,flush=True)
    print('PASS: analytic solution, matched initialization, residuals, gradients',flush=True)

def evaluate(net,eq,path):
    t=torch.arange(1,64,device=DEVICE)/64
    interior=torch.cartesian_prod(t,t)
    boundary=edges(True)
    chunks=[]
    for x in interior.split(512):
        x=x.detach().requires_grad_()
        pred=predict(net,x)
        chunks.append(torch.cat([pred,eq(x,pred)],1).detach())
    vals=torch.cat(chunks)
    metrics={}
    with torch.no_grad():
        for group,x,y in [('test',interior,vals[:,:4]),('boundary',boundary,predict(net,boundary))]:
            target=exact(x)
            diff=y-target
            for j,name in enumerate('uvpc'):
                val=rms(diff[:,j])
                metrics[group+'_'+name+'_rmse']=val
                if name!='v':
                    metrics[group+'_'+name+'_rel_l2_pct']=100*val/rms(target[:,j])
            if group=='boundary':
                for side,part in zip(['left','right','bottom','top'],diff.chunk(4)):
                    for j,name in enumerate('uvpc'):
                        metrics[side+'_'+name+'_rmse']=rms(part[:,j])
            arr=torch.cat([x,target,y,diff.abs()],1)
            hdr='x,y,'+','.join(k+'_'+f for k in ['true','pred','abs'] for f in 'uvpc')
            if group=='test':
                arr=torch.cat([arr,vals[:,4:]],1)
                hdr+=','+','.join(NAMES)
            np.savetxt(path/(group+'.csv'),arr.cpu().numpy(),delimiter=',',header=hdr,comments='')
    for j,k in enumerate(NAMES):metrics[k+'_rms']=rms(vals[:,4+j])
    assert all(np.isfinite(v) for v in metrics.values())
    return metrics

def train(kind,seed,steps,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    net,eq=build(kind,DEVICE)
    generator=torch.Generator(device=DEVICE).manual_seed(12345+seed)
    bc=edges()
    target=exact(bc)
    path=out/f'{kind}_{seed}'
    path.mkdir()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    history=[]
    sync();start=time.perf_counter()
    for step in range(1,steps+1):
        lr=.001*(.1**((step-1)/steps))
        opt.param_groups[0]['lr']=lr
        # Odd multiples of 1/256 never hit the fixed 1/64 test grid.
        x=((2*torch.randint(128,(512,2),generator=generator,device=DEVICE)+1)/256.).requires_grad_()
        opt.zero_grad(set_to_none=True)
        r=eq(x,predict(net,x))
        ns=r[:,:3].square().sum(1).mean()
        heat=(r[:,3]/.17).square().mean()
        boundary=((predict(net,bc)-target)/scale).square().sum(1).mean()
        loss=ns+heat+10*boundary
        loss.backward()
        opt.step()
        if step==1 or step%100==0 or step==steps:
            total=loss.item()
            if not np.isfinite(total):raise ValueError('Nonfinite loss')
            elapsed=time.perf_counter()-start
            history.append(dict(step=step,loss=total,ns=ns.item(),heat=heat.item(),bc=boundary.item(),lr=lr,seconds=elapsed))
            save_csv(path/'history.csv',history)
            print(f'{kind} {seed}  {step}/{steps}  loss={total:.4g}  {elapsed:.1f}s',flush=True)
    sync();elapsed=time.perf_counter()-start
    net.eval()
    torch.save(net.state_dict(),path/'model.pt')
    metrics=evaluate(net,eq,path)
    plot(path,history)
    return dict(method=kind,seed=seed,steps=steps,seconds=elapsed,**metrics)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--smoke',action='store_true',help='Short paired pipeline test')
    a.add_argument('--steps',type=int,default=None)
    args=a.parse_args()
    steps=args.steps if args.steps is not None else (10 if args.smoke else 10000)
    if steps<1:a.error('steps must be positive')
    seeds=SEEDS[:1] if args.smoke else SEEDS
    scale=torch.tensor([1.,1.,.08,.17],device=DEVICE)
    out=ROOT/('smoke' if args.smoke else 'runs')/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    hw=torch.cuda.get_device_name() if DEVICE.type=='cuda' else 'CPU'
    config=dict(steps=steps,seeds=seeds,device=hw,python=platform.python_version(),torch=torch.__version__,
        nemo=version('nvidia-physicsnemo'),numpy=np.__version__,pillow=version('pillow'),nu=NU,D=D,h=H,
        layers=[2,128,128,128,128,4],activation='SiLU',batch=512,bc_weight=10,scale=scale.tolist(),
        lr_start=.001,lr_factor=.1,optimizer='Adam',test_points=3969,boundary_test_points=256,smoke=args.smoke)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    print(hw,out,flush=True)
    check()
    results=[]
    for seed in seeds:
        for method in ['basic','nemo']:
            results.append(train(method,seed,steps,out))
            save_csv(out/'results.csv',results)
    if len(seeds)>1:
        rows=[]
        for method in ['basic','nemo']:
            for key in list(results[0])[3:]:
                v=[r[key] for r in results if r['method']==method]
                rows.append(dict(method=method,metric=key,mean=statistics.mean(v),std=statistics.stdev(v)))
        save_csv(out/'summary.csv',rows)
    print('DONE',out)

