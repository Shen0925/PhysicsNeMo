"""A posteriori finite-difference consistency check. Never used for training or tuning."""
import base64,hashlib
import numpy as np
import pandas as pd
from train import ROOT,DATA,split

def check():
    assert base64.b64encode(hashlib.sha256(DATA.read_bytes()).digest()).decode()=='OC3A84aeUGU1/nK2HUtINPx5DVOYX9tUplZCEXohY8c='
    a,part=split()
    g=a.reshape(120,55,6)
    assert np.abs(g[:,:,1]-np.arange(-27,28)/60.).max()<4.e-6
    assert np.allclose(g[:,:,0],np.arange(6,126)[:,None]*.02)
    def inner(b):
        return b[2:-2,2:-2]
    u,v,p,c=[g[:,:,i] for i in range(2,6)]
    rows=[]
    for method in [2,4]:
        def deriv(f,axis,n):
            h=[.02,1/60][axis]
            b={k:np.roll(f,-k,axis=axis) for k in range(-2,3)}
            if method==2:
                d=(b[1]-b[-1])/(2*h) if n==1 else (b[-1]-2*f+b[1])/h**2
            else:
                d=(b[-2]-8*b[-1]+8*b[1]-b[2])/(12*h) if n==1 else (-b[2]+16*b[1]-30*f+16*b[-1]-b[-2])/(12*h**2)
            return inner(d)
        def advection(f):
            return inner(u)*deriv(f,0,1)+inner(v)*deriv(f,1,1)
        def lap(f):
            return deriv(f,0,2)+deriv(f,1,2)
        A=np.stack([advection(u)+deriv(p,0,1),advection(v)+deriv(p,1,1),advection(c)],-1)
        B=np.stack([lap(u),lap(v),lap(c)],-1)
        rms=lambda x:np.sqrt(np.mean(x*x))
        nu=(A[:,:,:2]*B[:,:,:2]).sum()/np.square(B[:,:,:2]).sum()
        D=(A[:,:,2]*B[:,:,2]).sum()/np.square(B[:,:,2]).sum()
        R=A-B*np.array([.01,.01,.002])
        rows.append(dict(order=method,n=A[:,:,0].size,nu=nu,D=D,continuity=rms(deriv(u,0,1)+deriv(v,1,1)),
                         momentum_x=rms(R[:,:,0]),momentum_y=rms(R[:,:,1]),ad=rms(R[:,:,2])))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'runs/reference_checks.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':
    check()
