"""Vector figures from per-round or per-CTA records."""
from stats import *
from window import window
from check_dim import effect
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Rectangle,FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
font=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if f in {k.name for k in font_manager.fontManager.ttflist})
ink,sea,teal,rust,grey='#112F45','#1859A9','#007567','#B4461C','#4c6373'
plt.rcParams.update({'font.family':font,'font.size':11,'pdf.fonttype':42,'axes.unicode_minus':False,
 'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
 'axes.edgecolor':'#ACBCC6','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def save(f,name):
    f.tight_layout(pad=.35)
    f.savefig(Path('../源文件')/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(f)
def grid(ax):
    ax.grid(axis='y',color='#D9E3E9')
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
def rect(ax,x,y,w,h,color,txt,tc='white',sz=11):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.01,rounding_size=0.08',linewidth=0,facecolor=color))
    ax.text(x,y,txt,va='center',ha='center',color=tc,weight='bold',fontsize=sz)
f,ax=plt.subplots(figsize=(8,2.22))
ax.set(xlim=(-2.2,7.55),ylim=(-.4,3.05))
ax.axis('off')
for i in range(8):ax.text(i,2.75,'头 '+str(i),ha='center',va='center',color=grey)
for i,(src,step,n,desc) in enumerate([('track','0',9,'9 条 · 原序'),('track','1',9,'9 条 · 错开'),('track','0',10,'10 条 · 原序')]):
    t=sel(src,n=n,x=0)[0]['traces'][step][0]
    ids=[a[0] for a in t if a[3]==0]
    y=2-i*.95
    ax.text(-2.1,y,desc,va='center',weight='bold')
    for j,b in enumerate(ids):
        rect(ax,j,y,.9,.72,rust if ids.count(b)>1 else teal,f'SM {b}',sz=10.5)
save(f,'blocks')
f,ax=plt.subplots(figsize=(8,2.75))
grid(ax)
rs=sel('validate',label='mirror')
for i,(x,y,c,t) in enumerate([('B9','A8',rust,'8 → 9 条'),('B10','A9',teal,'9 → 10 条')]):
    keys=[('auto','auto'),('shift','auto') if i==0 else ('auto','shift'),('1K','1K')]
    for j,(u,v) in enumerate(keys):
        z=[-w for w in vs(rs,x+'/'+u,y+'/'+v)]
        xx=j+(i-.5)*.29
        ax.bar(xx,m(z),color=c,width=.26,label=t if j==0 else None)
        ax.scatter(np.linspace(xx-.065,xx+.065,5),z,edgecolors='white',lw=.65,color=ink,zorder=4,s=21)
        ax.text(xx,max(z)+2.5 if not i else min(z)-2.5,f'{m(z):+.1f}%',ha='center',va='bottom' if not i else 'top',color=c,weight='bold')
ax.axhline(0,color=grey,lw=.7)
ax.legend(loc='upper right',frameon=False,ncol=2)
ax.set(xticks=range(3),xticklabels=['原版自动','只错开 9 条那一边','两边都固定 1K'],ylim=(-33,85),yticks=[-20,0,20,40,60,80],ylabel='新开相对追加的时间变化')
save(f,'mirror')
f,ax=plt.subplots(figsize=(8,2.8))
grid(ax)
for j,h in enumerate([4,8,12]):
    col=[sea,teal,rust][j]
    for i,(d,l) in enumerate(itertools.product((1,3),(7680,12288))):
        z=effects('pairs',h,d,l)
        xx=np.arange(3)+.078*(i-1.5)
        vals=[m(v) for v in z.values()]
        ax.plot(xx,vals,'o-',lw=1.5,ms=4,color=col,label=f'{h} 个 KV 头' if i==0 else None)
ax.set(xticks=[0,1,2],xticklabels=['独立副本','共享前半段','共享全部历史'],ylabel='错开长块省下的时间',ylim=(-4,19),yticks=[0,5,10,15],xlim=(-.21,2.21))
ax.axhline(0,color=grey,lw=.8)
ax.legend(loc='upper left',frameon=False,ncol=3,handlelength=1.15)
save(f,'overlap')
f,ax=plt.subplots(figsize=(8,2.6))
grid(ax)
for j,l in enumerate((4096,16384)):
    col=[sea,rust][j]
    vals=[]
    for h,d in itertools.product((8,12),(1,3)):
        a=effects('alias',h,d,l)
        vals.append(diff(a['S'],a['F']))
    xx=np.arange(4)+(j-.5)*.33
    ax.bar(xx,vals,width=.31,color=col,label=f'长请求 {l//1024}K')
    for x,y in zip(xx,vals):ax.text(x,y+.4,f'{y:.1f}',color=col,weight='bold',ha='center')
ax.set(xticks=range(4),xticklabels=['8 头，差 1 行','8 头，差 3 行','12 头，差 1 行','12 头，差 3 行'],ylabel='收益差（百分点）',ylim=(0,18.5),yticks=[0,4,8,12,16])
ax.yaxis.set_major_formatter('{x:.0f}')
ax.axhline(3,color=grey,ls='--',lw=.85)
ax.legend(loc='upper center',ncol=2,frameon=False,handlelength=1.1)
save(f,'alias')
f,ax=plt.subplots(figsize=(8,3.0))
for j,(h,b,v) in enumerate(sorted(window('general'),key=lambda r:r[0]*r[1])):
    vals=[m(a)/m(v[16]) for d,a in v.items() if d>16]
    for i,a in enumerate(vals):
        color=teal if a>=.5 else '#e8eff4'
        x=list(v)[i+1]*h*b/65536
        rect(ax,i,8-j,.95,.91,color,str(round(100*a)),('white' if a>=.5 else ink),9)
        if (x<=1)!=(a>=.5):
            ax.add_patch(Rectangle((i-.47,8-j-.45),.94,.9,fill=False,lw=2,color=rust))
    cut=sum(d*h*b<=65536 for d in v if d>16)-.5
    ax.plot([cut,cut],[8-j-.49,8-j+.49],color=rust,lw=2.4)
    ax.text(-.63,8-j,f'M={b}   H={h:2}',ha='right',va='center',fontsize=9.5)
for i,d in enumerate(list(v)[1:]):ax.text(i,8.96,str(d),ha='center',fontsize=9.5)
ax.text(-.65,8.96,'间距 D',ha='right',fontsize=10)
ax.set(xlim=(-2.25,8.55),ylim=(-.58,9.6))
ax.axis('off')
save(f,'grid')
f,axs=plt.subplots(1,2,figsize=(8.1,2.76),sharey=True)
for i,h in enumerate((8,12)):
    ax=axs[i]
    grid(ax)
    for e,c in [(128,sea),(64,teal)]:
        v=effect(h,e)
        ax.plot([d for d in v if d>16],[100*m(x)/m(v[16]) for d,x in v.items() if d>16],'o-',ms=4,lw=1.7,color=c,label=f'{e} 维')
        ax.axvline(32*2**20/(3*4*h*e),ls=':',lw=1.5,color=c)
    ax.axhline(50,color=grey,lw=.8,ls='--')
    ax.set(title=f'{h} 个 KV 头',xlabel='读取间距（位置数）',xscale='log',xticks=[1536,3072,6144,12288],xticklabels=['1536','3072','6144','12288'],ylim=(-15,125),yticks=[0,25,50,75,100])
    ax.minorticks_off()
    if i==0:ax.set_ylabel('相对最近间距的收益')
    else:ax.legend(frameon=False,loc='upper right',fontsize=9.4,handlelength=1.25)
save(f,'dim')
