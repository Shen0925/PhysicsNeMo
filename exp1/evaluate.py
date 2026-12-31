"""Post-update metrics. The frozen-field objective is evaluated in float64."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import train
from train import ROOT,SEEDS,split,base

TRUE=np.array([.01,.002])
NAMES=('u','v','p','T')
PDE=('continuity','momentum_x','momentum_y','ad')

def rms(a):
    return np.sqrt(np.mean(a**2,axis=0))

def refine(A,B,initial):
    """Minimize mean sum of squared residuals A-B*[nu,nu,D]."""
    X=torch.as_tensor(A,dtype=torch.float64)
    Y=torch.as_tensor(B,dtype=torch.float64)
    z=torch.tensor(np.log(initial),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([z],lr=1.,max_iter=80,max_eval=120,history_size=20,
        tolerance_grad=1e-11,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    trace=[]
    def closure():
        opt.zero_grad()
        p=z.exp()
        loss=(X-Y*p[[0,0,1]]).square().sum(1).mean()
        (loss*1.e5).backward()
        trace.append([len(trace)+1,*p.detach().tolist(),loss.item()])
        return loss*1.e5
    start=time.perf_counter()
    opt.step(closure)
    cost=time.perf_counter()-start
    final=z.detach().exp().numpy()
    exact=np.array([(A[:,:2]*B[:,:2]).sum()/np.square(B[:,:2]).sum(),
                    (A[:,2]*B[:,2]).sum()/np.square(B[:,2]).sum()])
    assert (exact>0).all(),exact
    np.testing.assert_allclose(final,exact,rtol=2.e-5,atol=1.e-9)
    return final,exact,cost,opt.state[z]['n_iter'],pd.DataFrame(trace,columns=['call','nu','D','objective'])

def analytic(root):
    # Exact channel solution on the unit square.
    b=torch.linspace(0.,1.,41,dtype=torch.double)
    x0=torch.cartesian_prod(b,b).requires_grad_()
    x,y=x0.split(1,dim=1)
    k=4.
    h=.001
    u=k*y*(1-y)
    v=0*x.square()+0*y.square()
    p=-2*k*TRUE[0]*x
    c=h*x+h*k/TRUE[1]*(y**3/6-y**4/12)
    def residual(n,d):
        r=base.residuals(torch.cat([u,v,p],1),c,x0,n,d)
        return torch.cat(r,1).detach().numpy()
    A=residual(0.,0.)[:,1:]
    B=A-residual(1.,1.)[:,1:]
    interior=((x0.detach().numpy()>0)&(x0.detach().numpy()<1)).all(1)
    found,ls,cost,n,trace=refine(A[interior],B[interior],[.1,.1])
    trace.to_csv(root/'analytic_trace.csv',index=False)
    obj=dict(interior=int(interior.sum()),boundary=int((~interior).sum()),nu=found[0],D=found[1],
             max_abs_exact_residual=float(np.max(abs(residual(*TRUE)))),
             max_abs_boundary_residual=float(np.max(abs(residual(*found)[~interior]))))
    (root/'analytic.json').write_text(json.dumps(obj,indent=2))
    print('analytic',obj)

def evaluate(root,kind,seed):
    d=root/f'{kind}_{seed}'
    st=torch.load(d/'state.pt',map_location='cpu',weights_only=True)
    cfg=st['config']
    assert st['step']==cfg['steps'] and cfg['seed']==seed and cfg['kind']==kind
    assert cfg['sha256']==train.hashlib.sha256(train.DATA.read_bytes()).hexdigest()
    train.DEVICE='cpu'
    nets,res= train.setup(kind,seed)
    nets.load_state_dict(st['nets'])
    nets.double().eval().requires_grad_(False)
    a,part=split()
    tr=part=='train'
    te=part=='test'
    outlet=part=='outlet'
    true=a[:,2:].copy()
    true[:,3]=(true[:,3]+1)*293.498
    rows=[]
    chunks=[]
    t0=time.perf_counter()
    # Only the input coordinates need gradients when the two networks are frozen.
    for x in torch.from_numpy(a[:,:2]).split(512):
        x=x.contiguous().requires_grad_()
        f,c=nets[0](x),nets[1](x)
        def compute(n):
            vals=res(f,c,x,x.new_tensor(n),x.new_tensor([n]))
            return torch.cat(vals,1).detach()
        r0=compute(0.)
        r1=compute(1.)
        chunks.append(torch.cat([f.detach(),(c.detach()+1)*293.498,r0,(r0-r1)[:,1:]],1))
    all_values=torch.cat(chunks).numpy()
    assert np.isfinite(all_values).all()
    pred=all_values[:,:4]
    cont=all_values[:,4:5]
    A=all_values[:,5:8]
    B=all_values[:,8:]
    cache_time=time.perf_counter()-t0
    params=st['z'].double().exp().numpy()
    best,ls,t,n,trace=refine(A[tr],B[tr],params[:2])
    trace.to_csv(d/'lbfgs.csv',index=False)
    np.savez_compressed(d/'fields.npz',xy=a[:,:2],subset=part,true=true,pred=pred,
                        continuity=cont,A=A,B=B)
    def record(method,weight,coeff):
        refined=method!='Adam'
        r=np.column_stack([cont,A-B*coeff[[0,0,1]]])
        err=abs(coeff/TRUE-1)*100
        row=dict(kind=kind,seed=seed,method=method,weight=weight,nu=coeff[0],D=coeff[1],
                 nu_error_pct=err[0],D_error_pct=err[1],adam_steps=st['step'],
                 adam_seconds=st['seconds'],cache_eval_seconds=cache_time,
                 lbfgs_seconds=t if refined else 0.,lbfgs_iter=n if refined else 0,
                 closure_calls=len(trace) if refined else 0,ls_nu=ls[0],ls_D=ls[1],
                 train_objective=float(np.square(r[tr,1:]).sum(1).mean()),
                 train_ad=float(np.square(r[tr,3]).mean()),
                 train_ns=float(np.square(r[tr,:3]).sum(1).mean()))
        row['weighted_train_ad']=row['train_ad']*weight
        for prefix,mask in [('test',te),('outlet',outlet)]:
            diff=pred[mask]-true[mask]
            for i,name in enumerate(NAMES):
                row[f'{prefix}_{name}_rmse']=rms(diff[:,i])
                if prefix=='test':
                    row[f'test_{name}_rel_l2_pct']=np.linalg.norm(diff[:,i])/np.linalg.norm(true[mask,i])*100
            row[f'{prefix}_velocity_rmse']=np.linalg.norm(diff[:,:2])/np.sqrt(mask.sum())
        row['outlet_p_max']=np.abs(pred[outlet,2]).max()
        for i,name in enumerate(PDE):
            row['test_'+name+'_rms']=rms(r[te,i])
        rows.append(row)
    for j,w in enumerate(cfg['weights']):
        record('Adam',w,params[[0,j+1]])
    record('Adam+LBFGS',1.,best)
    df=pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(d/'metrics.csv',index=False)
    print(df[['kind','seed','method','weight','nu','D','nu_error_pct','D_error_pct','closure_calls']].to_string(index=False))
    return df

def aggregate(root):
    frames=[pd.read_csv(root/f'{k}_{s}'/'metrics.csv') for k in ('basic','nemo') for s in SEEDS]
    df=pd.concat(frames,ignore_index=True)
    assert len(df)==12 and (df.adam_steps==train.STEPS).all() and (df.weight==1.).all()
    keys=['kind','method','weight']
    assert (df.groupby(keys).seed.nunique()==3).all()
    df.to_csv(root/'results.csv',index=False,encoding='utf-8-sig')
    agg=df.drop(columns='seed').groupby(keys).agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns]
    agg.to_csv(root/'summary.csv',encoding='utf-8-sig')
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='runs')
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--kinds',nargs='+',default=['basic','nemo'])
    p.add_argument('--aggregate',action='store_true')
    args=p.parse_args()
    root=ROOT/args.root
    torch.set_num_threads(4)
    analytic(root)
    for kind in args.kinds:
        for seed in args.seeds:
            evaluate(root,kind,seed)
    if args.aggregate:
        aggregate(root)
