"""Figures for the three paired weights. Inputs are the nine final rows and raw logs."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
R=Path(__file__).resolve().parent/'runs'
P=R/'figures'
P.mkdir(exist_ok=True)
h=pd.read_csv(R/'all_steps.csv')
d=pd.read_csv(R/'results.csv')
colors=['#16699c','#c45720','#008477']
seeds=[11,22,33]
ws=[.1,1.,10.]
labels=['0.1','1','10']
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'axes.titlelocation':'left','axes.titleweight':'bold',
 'axes.titlesize':13,'axes.titlepad':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
 'text.color':'#153647','axes.labelcolor':'#153647','axes.edgecolor':'#a2bcc9','xtick.color':'#325469','ytick.color':'#325469'})
def save(fig,name):
    for ax in fig.axes:
        ax.grid(axis='y',alpha=.25)
        ax.set_axisbelow(True)
    fig.savefig(P/f'{name}.png',dpi=165,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def lines(ax,col,title,log=False,trans=1.):
    for w,c,style in zip(ws,colors,['-','--',':']):
        series=h[h.weight==w].groupby('step')[col].mean()
        ax.plot(series.index/1000,series*trans,color=c,label=f'w = {w:g}',lw=2 if w!=1 else 1.6,ls=style)
    ax.set(xlabel='训练步数（千步）',xlim=(0,50))
    ax.set_title(title)
    if log: ax.set_yscale('log')
def points(ax,col,title,mult=1.):
    for s,c,shape in zip(seeds,colors,['o','s','^']):
        g=d[d.seed==s].sort_values('weight')
        ax.plot(labels,g[col]*mult,marker=shape,color=c,label='种子 '+str(s),ms=7,lw=1.5)
    ax.set_title(title)
    ax.margins(x=.15,y=.2)
    ax.set_xlabel('传热残差权重 w')
fig,axs=plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained')
points(axs[0],'D_error_pct','D 的相对误差（%）')
points(axs[1],'delta_D_error_pct','相对权重 1 的误差变化（百分点）')
axs[0].legend(ncol=3,frameon=False,fontsize=9,loc='lower center',bbox_to_anchor=(.5,.16),handlelength=1)
axs[1].axhline(0,color='#496474',lw=.8,ls='--')
axs[1].yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
save(fig,'comparison')
fig,axs=plt.subplots(1,2,figsize=(10.4,4.2),layout='constrained')
lines(axs[0],'D','三个种子的平均 D（对数轴）',True)
axs[0].axhline(.002,ls='-.',color='#45484c',label='参考值 0.002')
axs[0].legend(fontsize=9,frameon=False)
lines(axs[1],'relative_diff_D_pct','相对基准的 D 差异（%）')
axs[1].legend(fontsize=9,frameon=False,loc='lower right')
save(fig,'parameter')
fig,ax=plt.subplots(2,2,figsize=(10.4,6.5),layout='constrained')
lines(ax[0,0],'data','数据损失',True)
lines(ax[0,1],'ns','流动方程损失',True)
lines(ax[1,0],'ad','传热方程原始损失',True)
lines(ax[1,1],'weighted_ad','传热方程加权贡献',True)
ax[1,1].legend(ncol=3,loc='lower right',frameon=False,fontsize=9)
save(fig,'losses')
fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained')
points(axes[0],'tail_D_cv_pct','最后 5,000 步的 D 变异系数（%）')
points(axes[1],'test_ad_rms','测试点传热残差 RMS（× 10⁻³）',1000)
axes[1].legend(fontsize=9,loc='center',frameon=False,ncol=3,handlelength=1)
save(fig,'stability')
fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained')
lines(axes[0],'weighted_share_pct','传热项在总损失中的占比（%）',True)
lines(axes[1],'total','加权总损失（对数轴）',True)
axes[0].legend(fontsize=9,frameon=False,ncol=3,loc='lower right')
save(fig,'contributions')
