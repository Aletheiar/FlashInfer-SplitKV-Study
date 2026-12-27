import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
ink='#112F45'
blue='#1859A9'
orange='#BE4C20'
muted='#445F70'
out=Path('../源文件')
def read(name):
    return list(csv.DictReader(open(name+'.csv',encoding='utf8')))
records=read('effects')
def values(study,key,**kw):
    return [r for r in records if r['study']==study and r['metric']==key and all(r[k]==str(v) for k,v in kw.items())]
def axes(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=muted)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DFE6EA',linewidth=.75)
fig,ax=plt.subplots(figsize=(7.55,2.33))
axes(ax)
for i,(h,e,c) in enumerate([(4,64,512),(4,128,1024),(8,128,512)]):
    for k,color in [('row',blue),('zip',orange)]:
        a=sorted(values('test',k,H=h,E=e,C=c),key=lambda r:int(r['K']))
        x=np.array([int(r['K'])*e/256 for r in a])+(i-1)*1.55
        y=np.array([float(r['median']) for r in a])
        lo=[float(r['low']) for r in a]
        hi=[float(r['high']) for r in a]
        ax.errorbar(x,y,[y-lo,hi-y],fmt='os^'[i],color=color,ms=5,capsize=2,lw=1)
ax.axvline(32,color=muted,ls='--',lw=.9)
ax.text(33,30,'32 MiB',fontsize=9,color=muted)
ax.text(52,51,'按段交错',color=orange,ha='center')
ax.text(52,6,'按请求',color=blue,ha='center')
ax.set_xticks([24,40,64],['24 MiB','40 MiB','64 MiB'])
ax.set_yticks([0,15,30,45],['0%','15%','30%','45%'])
ax.set_ylim(-5,58);ax.set_xlim(17,70)
ax.set_ylabel('物理共享省时',color=ink)
fig.tight_layout(pad=.4)
fig.savefig(out/'singlehead.pdf')
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.55,1.98))
ax.set_xlim(-2.6,15.7);ax.set_ylim(-.44,3.53);ax.axis('off')
for y,txt,order in [(2.05,'先倒排 A',list(range(7,0,-1))+list(range(1,8))),(0.25,'后倒排 B',list(range(1,8))+list(range(7,0,-1)))]:
    ax.text(-.17,y+.39,txt,ha='right',va='center',color=ink)
    for j,i in enumerate(order):
        ax.add_patch(Rectangle((j,y),.935,.78,facecolor=blue if i<=3 else '#E6EDF2',lw=0))
        ax.text(j+.47,y+.39,'AB'[j//7]+str(i),ha='center',va='center',color='white' if i<=3 else muted,fontsize=9)
    ax.text(7,y+1.075,'共享的前三段靠近' if y>1 else '共享的前三段分居两端',va='center',ha='center',color=blue if y>1 else orange,fontsize=10)
    ax.plot([6.97]*2,[y-.13,y+.88],color=orange,lw=1.15)
fig.tight_layout(pad=0)
fig.savefig(out/'reverse.pdf')
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.55,2.1))
axes(ax)
data=read('paired')
for j,(k,label,color) in enumerate([('penalty','自动分段',blue),('residual','借用纯长批段长',orange)]):
    for i,h in enumerate([4,6,8]):
        vals=[float(r[k]) for r in data if int(r['H'])==h and int(r['pairs'])==1]
        x=i+(j-.5)*.23
        ax.bar(x,np.median(vals),width=.212,color=color,label=label if i==0 else None)
        ax.scatter(x+np.array([-.047,0,.047]),vals,s=16,color='white',edgecolors=ink,zorder=10,lw=.85)
ax.set_xticks(range(3),['4 头，加入 16 条','6 头，加入 10 条','8 头，加入 7 条'])
ax.set_yticks([0,80,160,240],['0%','80%','160%','240%'])
ax.set_ylim(-18,265);ax.set_ylabel('比纯长批多用的时间',color=ink)
ax.legend(frameon=False,ncol=2,loc='upper right')
fig.tight_layout(pad=.3)
fig.savefig(out/'borrow.pdf')
plt.close(fig)
