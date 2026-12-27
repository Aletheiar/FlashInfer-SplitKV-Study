"""Vector figures from per-round or per-CTA records."""
from stats import *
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
    f.savefig(Path('../figures')/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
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
