"""Recalculate published metrics from predictions and raw history without a GPU."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'runs'
raw=pd.read_csv(R/'results.csv',float_precision='round_trip')
s=pd.read_csv(R/'summary.csv',float_precision='round_trip').set_index('weight')
log=pd.read_csv(R/'all_steps.csv',float_precision='round_trip')
assert len(raw)==9 and len(log)==4527 and len(s)==3
assert not raw.duplicated(['weight','seed']).any() and not log.duplicated(['weight','seed','step']).any()
assert (R/'split.csv').read_bytes()==(R.parents[1]/'archive/exp1/split.csv').read_bytes()
for data in [log,s,raw]:
    assert np.isfinite(data).all().all()
for w,g in raw.groupby('weight'):
    assert sorted(g.seed.tolist())==[11,22,33]
    for col in g.columns:
        if col not in ['weight','seed','steps','shared_seconds']:
            np.testing.assert_allclose([g[col].mean(),g[col].std()],
                s.loc[w,[col+'_mean',col+'_std']].values,rtol=1.e-8,atol=1.e-14)
for row in raw.itertuples():
    f=R/f'nemo_{row.seed}'
    v=np.load(f/'fields.npz')
    te=v['subset']=='test'
    tr=v['subset']=='train'
    assert tr.sum()==5882 and te.sum()==663 and len(np.unique(v['xy'],axis=0))==6600
    j=v['weights'].tolist().index(row.weight)
    q=log[(log.weight==row.weight)&(log.seed==row.seed)].sort_values('step')
    assert q.step.tolist()==[1,10,50]+list(range(100,50001,100))
    np.testing.assert_allclose([row.nu,row.D],q[['nu','D']].iloc[-1],rtol=2.e-7)
    np.testing.assert_allclose(100*abs(row.D/.002-1),row.D_error_pct)
    np.testing.assert_allclose(q.ad*q.weight,q.weighted_ad)
    np.testing.assert_allclose(row.train_ad,np.square(v['ad'][tr,j]).mean())
    np.testing.assert_allclose(row.test_ad_rms,np.sqrt(np.square(v['ad'][te,j]).mean()))
    np.testing.assert_allclose(row.test_T_rmse,np.sqrt(np.square(v['pred'][te,3]-v['true'][te,3]).mean()))
    np.testing.assert_allclose(row.weighted_share_pct,100*row.weight*row.train_ad/(row.train_data+row.train_ns+row.weight*row.train_ad))
    np.testing.assert_allclose(row.tail_D_cv_pct,100*q.D.tail(50).std()/q.D.tail(50).mean())
baseline=pd.read_csv(R/'baseline_check.csv')
assert (baseline.observations==503).all() and len(baseline)==3
assert baseline.max_delta_D.max()<1.e-6 and baseline.max_delta_nu.max()<1.e-6
validation=pd.read_csv(R/'validation.csv')
assert len(validation)==3 and validation.max_D_difference.max()<1.e-6 and (validation.gradient_isolation=='pass').all()
print('PASS: 9 final results, 3 weights, 4527 raw log records, paired baselines, loss shares, stability, held-out metrics and summaries')
