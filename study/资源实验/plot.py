from pathlib import Path
import json,csv
import numpy as np
from statistics import median as med
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
ink='#112F45'
blue='#1859A9'
green='#008571'
orange='#BF4A1B'
gray='#637988'
out=Path('../源文件')
def save(fig,name):
    fig.tight_layout(pad=.45)
    fig.savefig(out/(name+'.pdf'))
    plt.close(fig)
vals=list(csv.DictReader(open('per_seed.csv')))
def get(study,c,k):
    return np.array([float(r['value']) for r in vals if (r['study'],r['cond'],r['key'])==(study,c,k)])
def base(ax):
    ax.tick_params(length=0,colors=ink)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.axhline(0,color=gray,lw=.8)
    ax.grid(axis='y',color='#DFE6EA',lw=.7)
t=next(r for r in map(json.loads,open('track/raw.jsonl')) if r['S']==36)['data']['0'][0]
ids=[r[0] for r in t]
fig,ax=plt.subplots(figsize=(8,1.8))
ax.set_xlim(-6,36.5);ax.set_ylim(-.1,3.7);ax.axis('off')
for j,(color,start) in enumerate(zip([blue,green,orange],[0,12,24])):
    count=0
    for i in range(start,start+12):
        other=[k for k in range(36,64) if ids[k]==ids[i]]
        count+=len(other)
        for y,value in [(1.32,i),(.22,other[0] if other else None)]:
            ax.add_patch(Rectangle((i,y),.944,1,color=color if value!=None else '#DAE5EB',lw=0))
            if value!=None:ax.text(i+.474,y+.5,str(value),color='white',ha='center',va='center',fontsize=8.5,fontfamily='Arial')
    ax.text(start+6,2.95,f'第 {j+1} 组    12 + {count} 块',color=color,ha='center',va='center',fontsize=11)
ax.text(-.45,1.82,'前 36 块',color=ink,ha='right',va='center')
ax.text(-.45,.72,'后 28 块',color=ink,ha='right',va='center')
save(fig,'bands')
fig,ax=plt.subplots(figsize=(7.5,2.65))
base(ax)
for j,(key,label,color) in enumerate([('break','拆开',green),('neutral','始终分开',gray),('make','挤到一起',orange)]):
    for i,c in enumerate(['36/56','36/67','32/51','24/37','16/28']):
        a=get('tail_speed',c,key)
        x=i+(j-1)*.255
        ax.bar(x,med(a),width=.23,color=color,label=label if i==0 else None)
        ax.scatter(x+np.linspace(-.075,.075,len(a)),a,s=14,facecolor='white',edgecolor=ink,lw=.7,zorder=5)
ax.set_xticks(range(5),['36 SM\n56 → 57','36 SM\n67 → 68','32 SM\n51 → 52','24 SM\n37 → 38','16 SM\n28 → 29'])
ax.set_ylim(-25,32);ax.set_ylabel('追加一条后的耗时变化',color=ink)
ax.set_yticks([-20,-10,0,10,20],['-20%','-10%','0%','10%','20%'])
ax.legend(ncol=3,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.075))
save(fig,'tail')
fig,axes=plt.subplots(1,2,figsize=(7.6,2.52),sharey=True)
for i,s in enumerate(['24','32']):
    ax=axes[i];base(ax)
    for key,label,color in [(1,'独立副本',gray),(2,'相邻重读',blue),(-2,'隔半条重读',orange)]:
        a=get('distance',s,str(key))
        x=[1,2,-2].index(key)
        ax.bar(x,med(a),color=color,width=.64)
        ax.scatter(x+np.linspace(-.19,.19,len(a)),a,s=17,facecolor='white',edgecolor=ink,lw=.75,zorder=5)
    ax.set_title(s+' 个 SM',color=ink,fontsize=11)
    ax.set_xticks(range(3),['独立副本','相邻重读','隔半条重读'])
    ax.set_ylim(-16,16);ax.set_yticks([-12,-6,0,6,12],['-12%','-6%','0%','6%','12%'])
axes[0].set_ylabel('偏移一行省下的时间',color=ink)
save(fig,'pressure')
