from audit import *
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False})
ink='#112f45';blue='#1859a9';red='#b84319';grey='#506b7e';teal='#007669';slate='#dee8f0'
def read(s):return list(csv.DictReader(open(s+'.csv',encoding='utf8')))
def save(fig,name):
    fig.savefig('../figures/'+name+'.pdf',bbox_inches='tight',pad_inches=.035)
def axes(ax):
    ax.tick_params(length=0,colors=grey,pad=4)
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#dee6eb',lw=.7)
fig,ax=plt.subplots(figsize=(7.55,1.76))
axes(ax)
a=rec('release')
for R,col in zip((1,2,3,4,6),(red,blue,teal,'#6b4e9b',grey)):
    b=[r['cta'] for r in a if not r['kind'] and r['n']==171 and r['occ']==R]
    assert len(b)==8
    v=[100*np.mean([y[j][0]==predict(171)[j] for j in range(i,i+9) for y in b]) for i in range(0,171,9)]
    ax.step(range(0,172,9),v+[v[-1]],color=col,where='post',lw=1.7,alpha=.85)
    x=min(36*R,171)
    ax.text(x-2,111,'R = '+str(R),ha='right',color=col,fontweight='bold')
ax.set(ylim=(-3,123),xlim=(0,172),xticks=[0,36,72,108,144,171],yticks=[0,50,100],ylabel='SM 命中率（%）',xlabel='按编号每 9 块统计一次，合并两种网格维度与四轮记录')
save(fig,'capacity')
fig,(a,b)=plt.subplots(1,2,figsize=(7.55,1.9),gridspec_kw={'width_ratios':[1.14,1]})
fig.subplots_adjust(wspace=.30)
for y,(title,l) in enumerate([('尾段早发',[(36,blue),(12,red),(60,slate)]),('尾段排队',[(36,blue),(36,slate),(12,red),(24,slate)])]):
    start=0
    for x,c in l:
        a.barh(y,x,left=start,height=.64,color=c)
        start+=x
a.axvline(72,c=ink,ls='--',lw=1.2)
a.set(xlim=(0,108),yticks=[0,1],yticklabels=['尾段早发','尾段排队'],xticks=[0,36,48,72,84,108],xlabel='块编号（虚线为驻留上界）')
a.invert_yaxis()
a.spines[:].set_visible(False);a.tick_params(length=0,colors=grey,pad=4)
for x,t,col in [(0,'满段',blue),(36,'尾段',red),(72,'短请求',grey)]:a.text(x+4,-.65,t,color=col,fontweight='bold')
a.set_ylim(1.5,-1.0)
axes(b)
b.axhline(0,color=ink,lw=.8)
rs=read('swapgain')
for p,o,col,label in [('1536',-.09,teal,'共享前缀'),('0',.09,red,'独立页')]:
    for i,r in enumerate(['64','256','384','512']):
        z=[float(u['gain']) for u in rs if u['r']==r and u['prefix']==p]
        b.scatter(i+o+np.linspace(-.045,.045,len(z)),z,s=8,alpha=.5,color=col)
        b.plot([i+o-.081,i+o+.081],[med(z)]*2,color=col,lw=2.4,label=label if i==0 else None)
b.set(xticks=range(4),xticklabels=['64','256','384','512'],yticks=[-2,0,2,4,6],ylim=(-2,7.8),xlabel='尾段长度',ylabel='早发省时（%）')
b.legend(ncol=2,loc='upper center',frameon=False,fontsize=8,handlelength=1)
save(fig,'queue')
fig,axs=plt.subplots(1,3,figsize=(7.55,1.72))
fig.subplots_adjust(wspace=.32)
rs=read('validation_seeds')
for a,k,title,col in zip(axs,['vsstock','vs512','vs256'],['默认切分','同段长 512','预调段长 256'],[blue,teal,red]):
    axes(a)
    a.set_title('相对原版 · '+title,fontsize=9.2,color=ink,weight='bold')
    a.axhline(0,color=ink,lw=.7)
    for i,p in enumerate(['2112','1408','1536','1920']):
        z=[float(u[k]) for u in rs if u['prefix']==p and u['mode']=='wall']
        a.scatter(i+np.linspace(-.16,.16,len(z)),z,s=11,color=col,alpha=.54)
        a.plot([i-.26,i+.26],[med(z)]*2,color=col,lw=2.4)
    limits,ticks={'vsstock':((-2,52),[0,25,50]),'vs512':((-6,11),[-5,0,5,10]),
                  'vs256':((-11,16),[-10,-5,0,5,10,15])}[k]
    a.set(ylim=limits,yticks=ticks)
    a.set(xticks=range(4),xticklabels=list("ABCD"),xlim=(-.5,3.5))
axs[0].set_ylabel('墙钟省时（%）')
save(fig,'validation')
