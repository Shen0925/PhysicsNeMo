from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT = Path(__file__).resolve().parent
SEEDS = [11, 22, 33]

root=ROOT/'runs'
figdir=root/'figures'
figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
 'axes.unicode_minus':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,
 'axes.labelcolor':'#294155','text.color':'#132e48','axes.edgecolor':'#b1c1ce','figure.dpi':120})
colors=['#006898','#c05a1c','#008471']
def save(fig,name):
    fig.savefig(figdir/(name+'.png'),bbox_inches='tight',dpi=160,facecolor='white')
    plt.close(fig)
def fields(d):
    a=np.load(d/'fields.npz')
    te=a['subset']=='test'
    x,y=a['xy'][te].T
    fig,axes=plt.subplots(4,3,figsize=(12.5,8.8),layout='constrained')
    fig.suptitle('留出测试点上的场分布与绝对误差    /    '+d.name,fontsize=15,fontweight='bold')
    for i,field in enumerate(['u','v','p','T (K)']):
        truth,pred=a['true'][te,i],a['pred'][te,i]
        err=np.abs(pred-truth)
        for j,(values,title) in enumerate([(truth,'OpenFOAM'),(pred,'模型预测'),(err,'绝对误差')]):
            ax=axes[i,j]
            im=ax.pcolormesh(x.reshape(39,17).T,y.reshape(39,17).T,values.reshape(39,17).T,
               cmap='viridis' if j<2 else 'magma',shading='nearest',
               vmin=min(truth.min(),pred.min()) if j<2 else 0,
               vmax=max(truth.max(),pred.max()) if j<2 else err.max())
            fig.colorbar(im,ax=ax,shrink=.9,pad=.025)
            if not i: ax.set_title(title)
            if not j: ax.set_ylabel(field+'\n y')
            if i==3: ax.set_xlabel('x')
    save(fig,'fields_'+d.name)
def curves(kind,seeds):
    logs=[pd.read_csv(root/f'{kind}_{seed}'/'history.csv') for seed in seeds]
    fig,axes=plt.subplots(2,3,figsize=(12.5,6.6),layout='constrained')
    fig.suptitle(('基础 PyTorch' if kind=='basic' else 'PhysicsNeMo')+'    /    Adam 基准组训练过程',fontsize=15,fontweight='bold')
    for ax,col,title,target in zip(axes.flat,['data','ns','ad','nu','D','lr'],
        ['数据损失','流动方程损失','传热方程损失','运动黏度 ν','热扩散率 D','学习率'],[None,None,None,.01,.002,None]):
        for seed,h,color in zip(seeds,logs,colors):
            h=h[h.weight==1.]
            ax.semilogy(h.step/1000,h[col],lw=1.05,color=color,label=str(seed),alpha=.87)
        if target:
            ax.axhline(target,ls='--',lw=1,color='#162d41',label='参考值')
        ax.grid(axis='y',alpha=.25)
        ax.set_title(title)
        ax.set_xlabel('训练步数（千步）')
    axes[1,0].legend(ncol=2,fontsize=8,frameon=False)
    save(fig,'training_'+kind)
def comparison():
    df=pd.read_csv(root/'results.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    fig.suptitle('反演参数相对误差    /    蓝、橙、绿依次为种子 11、22、33，横线为均值',fontsize=14,fontweight='bold')
    groups=[('basic','Adam',1),('basic','Adam+LBFGS',1),('nemo','Adam',1),('nemo','Adam+LBFGS',1)]
    labels=['基础版\nAdam','基础版\n微调','NeMo\nAdam','NeMo\n微调']
    for ax,col,title in zip(axes,['nu_error_pct','D_error_pct'],['ν 相对误差（%）','D 相对误差（%）']):
        for i,(kind,method,w) in enumerate(groups):
            data=df[(df.kind==kind)&(df.method==method)&(df.weight==w)].sort_values('seed')[col]
            ax.scatter(i+np.arange(-1,2)*.11,data,c=colors,s=30,zorder=5)
            ax.hlines(data.mean(),i-.28,i+.28,color='#102e43',lw=2,zorder=4)
        ax.set_xticks(range(len(labels)),labels,fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.23)
    save(fig,'comparison')
if __name__=='__main__':
    for k in ('basic','nemo'):
        for s in SEEDS: fields(root/f'{k}_{s}')
        curves(k,SEEDS)
    comparison()
