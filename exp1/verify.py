"""Check gradient separation and verify final artifacts."""
import torch
import numpy as np
import train
import json
from train import ROOT,SEEDS,split

def unit():
    train.DEVICE='cpu'
    a,p=split()
    x=torch.tensor(a[p=='train'][::100,:2],dtype=torch.double,requires_grad=True)
    model,physics=train.setup('nemo',11)
    model.double()
    u,c=model[0](x),model[1](x)
    nu=torch.tensor(.02,dtype=torch.double,requires_grad=True)
    d=torch.tensor([.002],dtype=torch.double,requires_grad=True)
    w=torch.tensor([1.],dtype=torch.double)
    r=physics(u,c,x,nu,d)
    assert r[3].shape==(len(x),1) and not r[0].requires_grad
    loss=(w*r[3].square().mean(0)).sum()
    g=torch.autograd.grad(loss,[d,nu,*model.parameters()],allow_unused=True,retain_graph=True)
    assert all(v is None for v in g[1:])
    gn=torch.autograd.grad(sum(t.square().mean() for t in r[:3]),[nu,d,*model.parameters()],allow_unused=True,retain_graph=True)
    assert all(v is None for v in gn[1:])
    for i in range(1):
        h=physics(u,c,x,nu,d[i:i+1])
        b=train.base.residuals(u,c,x,nu,d[i])
        for s,t in zip(h,b):
            torch.testing.assert_close(s,t,rtol=1e-10,atol=1e-12)
        torch.testing.assert_close(r[3][:,i:i+1],h[3])
        gi=torch.autograd.grad(h[3].square().mean()*w[i],d,retain_graph=True)[0]
        torch.testing.assert_close(gi[i],g[0][i],rtol=1e-10,atol=1e-20)
        assert torch.count_nonzero(gi)==1
    print('PASS: AD and NS gradient isolation and both implementations')

def final():
    import pandas as pd
    from evaluate import TRUE
    path=ROOT/'runs'
    df=pd.read_csv(path/'results.csv')
    assert len(df)==12 and (df.weight==1.).all() and np.isfinite(df.select_dtypes('number')).all().all()
    assert len(pd.read_csv(path/'summary.csv'))==4
    a,s=split()
    for k in ('basic','nemo'):
        for seed in SEEDS:
            d=path/f'{k}_{seed}'
            state=torch.load(d/'state.pt',map_location='cpu',weights_only=True)
            h=pd.read_csv(d/'history.csv')
            assert state['step']==50000 and len(h)==503 and (h.weight==1.).all()
            assert np.isfinite(h).all().all()
            assert int(state['opt']['state'][len(state['nets'])]['step'])==50000
            data=np.load(d/'fields.npz')
            assert np.array_equal(s,data['subset'])
            assert np.array_equal(a[:,:2],data['xy'])
            rows=df[(df.kind==k)&(df.seed==seed)]
            assert len(rows)==2
            for row in rows.itertuples():
                if row.method=='Adam':
                    for attr in ('nu','D'):
                        np.testing.assert_allclose(getattr(row,attr),h[h.weight==row.weight][attr].iloc[-1],rtol=2e-6)
                else:
                    assert row.train_objective<=rows[(rows.method=='Adam')&(rows.weight==1)].iloc[0].train_objective+1e-12
                np.testing.assert_allclose(abs(np.array([row.nu,row.D])/TRUE-1)*100,[row.nu_error_pct,row.D_error_pct],atol=1e-9)
                te=s=='test'
                np.testing.assert_allclose(np.mean((data['pred'][te,3]-data['true'][te,3])**2)**.5,row.test_T_rmse)
    print('PASS: all 12 results, 4 summary rows, all checkpoints, log lengths and test samples')
if __name__=='__main__':
    import sys
    unit()
    if '--final' in sys.argv:
        final()
