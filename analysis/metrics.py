from pathlib import Path
import csv, numpy as np, json
from paths import ARCHIVE, OUTPUT
base=OUTPUT
root=ARCHIVE/'exp3'/'20261223_111413'
def read(fn):
 with (root/fn).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
runs=read('results.csv')
summary=read('summary.csv')
conf=json.loads((root/'config.json').read_text())
assert conf['steps']==10000 and not conf['smoke'] and conf['seeds']==[11,22,33]
methods=['basic','nemo']
assert len(runs)==6 and {(x['method'],int(x['seed'])) for x in runs}=={(m,s) for m in methods for s in conf['seeds']}
def data(name,table):
 return np.genfromtxt(root/name/(table+'.csv'),names=True,delimiter=',',encoding='utf-8-sig')
def rms(v):return np.mean(v*v)**.5
history={}; grids={};values={}
for r in runs:
 name=r['method']+'_'+r['seed']
 hist=data(name,'history')
 history[name]=hist
 assert len(hist)==101 and hist['step'][-1]==int(r['steps'])==10000
 np.testing.assert_allclose(hist['loss'],hist['ns']+hist['heat']+10*hist['bc'],rtol=1e-6)
 v=dict(seconds=float(r['seconds']))
 for group,n in [('test',3969),('boundary',256)]:
  ar=data(name,group)
  assert len(ar)==n
  x,y=ar['x'],ar['y']
  t=np.arange(1,64)/64
  b=(np.arange(64)+.5)/64
  target=(np.array(np.meshgrid(t,t,indexing='ij')).reshape(2,-1) if group=='test' else np.stack([np.r_[b*0,b*0+1,b,b],np.r_[b,b,b*0,b*0+1]]))
  np.testing.assert_array_equal(np.stack([x,y]),target)
  grids[name,group]=ar
  for k,exact in zip('uvpc',[4*y*(1-y),x*0,-.08*x,.001*x+2*(y**3/6-y**4/12)]):
   ref=ar['true_'+k]
   np.testing.assert_allclose(ref,exact,rtol=1e-6,atol=2e-8)
   err=ar['pred_'+k]-ref
   np.testing.assert_allclose(np.abs(err),ar['abs_'+k],atol=1e-9)
   v[group+'_'+k+'_rmse']=rms(err)
   if k!='v':v[group+'_'+k+'_rel_l2_pct']=100*rms(err)/rms(ref)
   if group=='boundary':
    for lab,a in zip(['left','right','bottom','top'],np.split(err,4)):v[lab+'_'+k+'_rmse']=rms(a)
  if group=='test':
   for code in ['continuity','momentum_x','momentum_y','heat']:v[code+'_rms']=rms(ar[code])
 assert set(v)==set(r)-{'method','seed','steps'}
 for k,f in v.items():np.testing.assert_allclose(f,float(r[k]),rtol=2e-6,atol=1e-10)
 values[name]=v
def series(m,k):return np.array([values[m+'_'+str(seed)][k] for seed in conf['seeds']])
def stats(m,k):
 a=series(m,k)
 return np.array((a.mean(),a.std(ddof=1)))
for s in summary:np.testing.assert_allclose(stats(s['method'],s['metric']),list(map(float,[s['mean'],s['std']])),rtol=5e-5,atol=5e-10)
assert len(summary)==70
if __name__ == '__main__':
 print('Verified all entries in results.csv and summary.csv.')
 for key in ['test_u_rel_l2_pct','test_p_rel_l2_pct','test_c_rel_l2_pct','test_v_rmse',
            'boundary_u_rmse','boundary_v_rmse','boundary_p_rmse','boundary_c_rmse',
            'continuity_rms','momentum_x_rms','momentum_y_rms','heat_rms','seconds']:
  print(key, *['%.8g +/- %.6g' % tuple(stats(m,key)) for m in methods])
 total,bc=[],[]
 for m in methods:
  h=[history[m+'_'+str(i)] for i in conf['seeds']]
  total.append(np.mean([r['loss'][-1] for r in h]))
  bc.append(np.mean([10*r['bc'][-1] for r in h]))
  print(m,'last loss, 10*bc',total[-1],bc[-1])
 print('Boundary contribution to mean final batch loss difference (%)',100*(bc[0]-bc[1])/(total[0]-total[1]))
 print('Temperature error differences, in percentage points',series('nemo','test_c_rel_l2_pct')-series('basic','test_c_rel_l2_pct'))
 with (base/'profiles.csv').open('w',encoding='utf-8-sig',newline='') as f:
  out=csv.writer(f)
  out.writerow(['method','y','rms_temperature_error','rms_heat_residual'])
  for m in methods:
   prof=[]
   for key in ('abs_c','heat'):
    v=np.stack([grids[m+'_'+str(i),'test'][key].reshape(63,63) for i in conf['seeds']])
    p=np.mean(v**2,axis=(0,1))**.5
    prof.append(p)
    print(m,key,'max y = %d/64, rms = %.8g'%(p.argmax()+1,p.max()))
   for k in range(63):out.writerow([m,(k+1)/64,prof[0][k],prof[1][k]])
