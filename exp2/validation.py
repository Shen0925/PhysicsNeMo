"""Validate the vectorized D updates against three separate Adam runs."""
import numpy as np
import torch
import train
from train import ROOT,run,split

def test_autograd():
    train.DEVICE='cpu'
    a,part=split()
    x=torch.tensor(a[part=='train'][::113,:2],dtype=torch.double,requires_grad=True)
    nets,physics=train.setup('nemo',11)
    nets.double()
    u,c=nets[0](x),nets[1](x)
    nu=torch.tensor(.02,dtype=torch.double,requires_grad=True)
    d=torch.tensor([.002,.0008,.012],dtype=torch.double,requires_grad=True)
    w=torch.tensor([1.,.1,10.],dtype=torch.double)
    r=physics(u,c,x,nu,d)
    assert r[3].shape==(len(x),3) and not r[0].requires_grad
    g=torch.autograd.grad((w*r[3].square().mean(0)).sum(),[d,nu,*nets.parameters()],allow_unused=True,retain_graph=True)
    assert all(v is None for v in g[1:])
    gn=torch.autograd.grad(sum(t.square().mean() for t in r[:3]),[nu,d,*nets.parameters()],allow_unused=True,retain_graph=True)
    assert all(v is None for v in gn[1:])
    for i in range(3):
        h=physics(u,c,x,nu,d[i:i+1])
        b=train.base.residuals(u,c,x,nu,d[i])
        for s,t in zip(h,b):
            torch.testing.assert_close(s,t,rtol=1e-10,atol=1e-12)
        torch.testing.assert_close(r[3][:,i:i+1],h[3])
        gi=torch.autograd.grad(h[3].square().mean()*w[i],d,retain_graph=True)[0]
        torch.testing.assert_close(gi[i],g[0][i],rtol=1e-10,atol=1e-20)
        assert torch.count_nonzero(gi)==1
    train.DEVICE='cuda'
    print('PASS: AD and NS gradient isolation; independent D updates')
if __name__=='__main__':
    import pandas as pd
    test_autograd()
    rows=[]
    for w in [.1,1.,10.]:
        out=ROOT/'tmp'/f'scalar_{w}'
        with torch.cuda.stream(torch.cuda.Stream()):
            run('nemo',11,out,500,500,weights=[w])
        s=pd.read_csv(out/'nemo_11/history.csv').set_index('step')
        v=pd.read_csv(ROOT/'runs/nemo_11/history.csv')
        v=v[v.weight==w].set_index('step').loc[s.index]
        delta=abs(v-s).max()
        np.testing.assert_allclose(v.drop(columns='seconds'),s.drop(columns='seconds'),rtol=3e-5,atol=1.e-10)
        rows.append(dict(weight=w,steps=500,seed=11,sampled_steps=len(v),max_D_difference=delta.D,
                         max_nu_difference=delta.nu,max_AD_difference=delta.ad,gradient_isolation='pass'))
    checks=pd.DataFrame(rows)
    checks.to_csv(ROOT/'runs/validation.csv',index=False)
    print(checks.to_string(index=False))
