"""Experiment 2: matched-seed diagnostics, final full-train loss and held-out errors."""
import argparse, json, math
import numpy as np
import pandas as pd
import torch
import train
from train import ROOT, SEEDS, STEPS, split
R=ROOT/'runs'
W=[1.,.1,10.]
def rms(x):
    return np.sqrt((x*x).mean())
def logs(seed):
    folder=R/f'nemo_{seed}'
    h=pd.read_csv(folder/'history.csv',float_precision='round_trip')
    assert np.isfinite(h).all().all()
    assert len(h)==1509 and list(h.weight.unique())==W
    assert (h.groupby('step').size()==3).all()
    assert (h.groupby('step')[['nu','data','ns','seconds','lr']].nunique()==1).all().all()
    np.testing.assert_allclose(h.total,h.data+h.ns+h.ad*h.weight,rtol=1e-12)
    np.testing.assert_allclose(h.weighted_ad,h.ad*h.weight,rtol=1e-12)
    old=pd.read_csv(ROOT.parent/'archive/exp1'/f'nemo_{seed}/history.csv',float_precision='round_trip').set_index('step')
    new=h[h.weight==1].set_index('step')
    assert np.array_equal(new.index,old.index)
    dif=abs(new-old).max()
    chk=pd.DataFrame({'seed':[seed],'observations':[len(new)],'max_delta_D':[dif.D],'max_delta_nu':[dif.nu],
        'max_delta_data':[dif.data],'max_delta_ns':[dif.ns],'max_delta_ad':[dif.ad]})
    chk.to_csv(folder/'baseline_check.csv',index=False)
    h['seed']=seed
    h['D_error_pct']=(h.D/.002-1).abs()*100
    h['nu_error_pct']=(h.nu/.01-1).abs()*100
    h['diff_D']=h.D-h.step.map(new.D)
    h['relative_diff_D_pct']=100*h.diff_D/h.step.map(new.D)
    h['weighted_share_pct']=100*h.weighted_ad/h.total
    return h

def evaluate(seed):
    folder=R/f'nemo_{seed}'
    h=logs(seed)
    st=torch.load(folder/'state.pt',map_location='cpu',weights_only=True)
    cfg=st['config']
    assert st['step']==cfg['steps']==STEPS and cfg['seed']==seed and cfg['weights']==W
    assert json.loads((folder/'config.json').read_text())==cfg
    assert cfg['sha256']==train.hashlib.sha256(train.DATA.read_bytes()).hexdigest()
    assert all(int(x['step'])==STEPS for x in st['opt']['state'].values())
    train.DEVICE='cpu'
    nets,physics=train.setup('nemo',seed)
    nets.load_state_dict(st['nets'])
    nets.double().eval().requires_grad_(False)
    a,part=split()
    params=st['z'].double().exp()
    outputs=[]
    for x in torch.from_numpy(a[:,:2]).split(512):
        x=x.contiguous().requires_grad_()
        f,c=nets[0](x),nets[1](x)
        residuals=physics(f,c,x,params[0],params[1:])
        outputs.append(torch.cat([f,c,*residuals],dim=1).detach())
    out=torch.cat(outputs).numpy()
    assert out.shape==(6600,10) and np.isfinite(out).all()
    tr=part=='train'
    te=part=='test'
    outlet=part=='outlet'
    err=out[:,:4]-a[:,2:]
    fit=np.square(err[tr,:3]).mean()+np.square(err[tr,3]).mean()
    ns=np.square(out[tr,4:7]).sum(axis=1).mean()
    true=a[:,2:].copy()
    pred=out[:,:4].copy()
    for f in (true,pred):
        f[:,3]=(1+f[:,3])*293.498
    np.savez_compressed(folder/'fields.npz',xy=a[:,:2],subset=part,true=true,pred=pred,
        ns=out[:,4:7],ad=out[:,7:],weights=np.array(W))
    rows=[]
    for j,w in enumerate(W):
        curve=h[h.weight==w].set_index('step')
        last=curve.iloc[-1]
        tail=curve.loc[45100:50000]
        assert len(tail)==50 and curve.index[-1]==50000
        nu,D=params[[0,j+1]].tolist()
        np.testing.assert_allclose([last.nu,last.D],[nu,D],rtol=2e-7)
        ad=np.square(out[tr,7+j]).mean()
        total=fit+ns+w*ad
        row=dict(seed=seed,weight=w,steps=STEPS,shared_seconds=st['seconds'],nu=nu,D=D,
            nu_error_pct=100*abs(nu/.01-1),D_error_pct=100*abs(D/.002-1),
            train_data=fit,train_ns=ns,train_ad=ad,weighted_train_ad=w*ad,
            train_total=total,weighted_share_pct=100*w*ad/total,
            tail_D_std=tail.D.std(),tail_D_cv_pct=100*tail.D.std()/tail.D.mean(),
            tail_D_range=tail.D.max()-tail.D.min(),tail_ad_mean=tail.ad.mean(),tail_ad_std=tail.ad.std(),
            max_relative_diff_D_pct=curve.relative_diff_D_pct.abs().max(),
            max_abs_diff_D=curve.diff_D.abs().max(),
            test_ad_rms=rms(out[te,7+j]),test_continuity_rms=rms(out[te,4]),
            test_momentum_x_rms=rms(out[te,5]),test_momentum_y_rms=rms(out[te,6]))
        for mask,name in [(te,'test'),(outlet,'outlet')]:
            diff=pred[mask]-true[mask]
            for k,v in enumerate(('u','v','p','T')):
                row[f'{name}_{v}_rmse']=rms(diff[:,k])
                if name=='test':
                    row[f'test_{v}_rel_l2_pct']=100*np.linalg.norm(diff[:,k])/np.linalg.norm(true[te,k])
            row[f'{name}_velocity_rmse']=np.linalg.norm(diff[:,:2])/np.sqrt(mask.sum())
        rows.append(row)
    frame=pd.DataFrame(rows)
    for col in ['D','D_error_pct','test_ad_rms','train_ad']:
        frame['delta_'+col]=frame[col]-frame[col].iloc[0]
    assert np.isfinite(frame).all().all()
    frame.to_csv(folder/'metrics.csv',index=False)
    print(frame[['seed','weight','nu','D','D_error_pct','delta_D_error_pct','tail_D_cv_pct','test_ad_rms']].to_string(index=False,float_format='%.10g'))

def aggregate():
    assert (ROOT.parent/'archive/exp1/split.csv').read_bytes()==(R/'split.csv').read_bytes()
    frames=[pd.read_csv(R/f'nemo_{seed}'/'metrics.csv',float_precision='round_trip') for seed in SEEDS]
    df=pd.concat(frames,ignore_index=True).sort_values(['weight','seed'])
    assert len(df)==9 and (df.groupby('weight').seed.nunique()==3).all()
    assert list(df.weight.unique())==sorted(W)
    checks=pd.concat([pd.read_csv(R/f'nemo_{s}'/'baseline_check.csv') for s in SEEDS])
    baseline=pd.read_csv(ROOT.parent/'archive/exp1/results.csv')
    old=baseline[(baseline.kind=='nemo')&(baseline.method=='Adam')].set_index('seed')
    diff=(df[df.weight==1].set_index('seed')[['D','nu','test_ad_rms','test_T_rmse']]-old[['D','nu','test_ad_rms','test_T_rmse']]).abs()
    checks=checks.join(diff.add_prefix('final_abs_diff_'),on='seed')
    checks.to_csv(R/'baseline_check.csv',index=False)
    df.to_csv(R/'results.csv',index=False,encoding='utf-8-sig')
    stat=df.drop(columns=['seed','steps','shared_seconds']).groupby('weight').agg(['mean','std'])
    stat.columns=['_'.join(x) for x in stat.columns]
    stat.to_csv(R/'summary.csv',encoding='utf-8-sig')
    h=pd.concat([logs(s) for s in SEEDS],ignore_index=True)
    h.to_csv(R/'all_steps.csv',index=False,encoding='utf-8-sig')
    print(checks.to_string(index=False))
    print(stat[['D_error_pct_mean','D_error_pct_std','delta_D_error_pct_mean','train_ad_mean','weighted_share_pct_mean','tail_D_cv_pct_mean']].to_string())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--aggregate-only',action='store_true')
    args=parser.parse_args()
    if not args.aggregate_only:
        for seed in args.seeds: evaluate(seed)
    if args.aggregate_only or args.seeds==SEEDS: aggregate()
