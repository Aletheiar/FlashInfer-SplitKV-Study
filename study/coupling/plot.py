import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.patches import Rectangle
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False})
ink='#112f45';blue='#1859a9';red='#b84319';grey='#506b7e';teal='#007669';slate='#dee8f0'
def read(s):return list(csv.DictReader(open(s+'.csv',encoding='utf8')))
def save(fig,name):
    fig.savefig('../源文件/'+name+'.pdf',bbox_inches='tight',pad_inches=.035)
def axes(ax):
    ax.tick_params(length=0,colors=grey,pad=4)
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#dee6eb',lw=.7)
fig,ax=plt.subplots(figsize=(7.55,1.53))
a=[0,1,4,7,9]
for j,(lab,heavy,rev) in enumerate([('原表，偏移 9 格',a,False),('长段靠前，反向',list(range(5)),True)]):
    for row in [0,1]:
        y=2.65-j*2.35-row
        ax.text(-.18,y+.4,'前半头' if not row else '后半头',ha='right',va='center',color=grey)
        for x in range(18):
            i=(17-x if rev else (x+9)%18) if row else x
            match=x in heavy and (17-x if rev else (x+9)%18) in heavy
            fc=red if match else (blue if i in heavy else slate)
            ax.add_patch(Rectangle((x+.03,y),.93,.82,facecolor=fc,linewidth=0))
            ax.text(x+.5,y+.42,str(i),ha='center',va='center',color='white' if i in heavy else grey,fontsize=8)
    ax.text(-2.4,y+.93,lab,ha='right',va='center',color=ink,fontweight='bold')
ax.set(xlim=(-7.1,18.1),ylim=(-.77,3.55))
ax.axis('off');save(fig,'cover')
fig,(a,b)=plt.subplots(1,2,figsize=(7.5,2.28),gridspec_kw={'width_ratios':[1.22,1]})
fig.subplots_adjust(wspace=.34)
for ax in (a,b):axes(ax)
for j,(k,label,color) in enumerate([('runs','四次连用',blue),('pairs','两两交替',red),('fold','往返',teal),('mixed','混合',grey)]):
    z=[x for x in read('pred') if x['name']==k]
    pos=np.arange(3)+(j-1.5)*.21
    a.bar(pos,[float(x['obs']) for x in z],.185,color=color,label=label)
    a.scatter(pos,[float(x['pred']) for x in z],s=21,facecolor='white',edgecolor=ink,lw=.95,zorder=4)
a.set_xticks([0,1,2],['9.94','13.69','18.69'])
a.set_xlabel('每份 KV 大小（MiB）');a.set_ylabel('重排省时（%）');a.set_ylim(0,17)
a.legend(loc='lower center',bbox_to_anchor=(.49,1),ncol=4,frameon=False,fontsize=8,columnspacing=.8,handlelength=.8,handletextpad=.4)
z=read('general_predictions')
for h,color,mark in [(2,blue,'o'),(6,red,'^')]:
    sub=[x for x in z if int(x['c'])//10000==h]
    b.scatter([float(x['pred']) for x in sub],[float(x['obs']) for x in sub],color=color,alpha=.68,label=str(h)+' 头',marker=mark,s=14,linewidths=0)
lim=max(max(float(r[k]) for r in z) for k in ['pred','obs'])+1
b.plot([-2,lim],[-2,lim],lw=1,color=grey,ls='--',zorder=0)
b.set(xlim=(-2,lim),ylim=(-2,lim),xlabel='预测省时（%）',ylabel='实测省时（%）')
b.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
save(fig,'order')
fig,ax=plt.subplots(figsize=(7.45,1.92))
axes(ax)
z=[r for r in read('reverse_summary') if r['mode']=='group']
for tag,label,color,i in [('A','只反转第一次 A',blue,-.13),('B','只反转 B',red,.13)]:
    x=np.arange(5)+i
    ax.scatter(x,[float(r[tag]) for r in z],color=color,s=27,zorder=4,label=label)
    ax.vlines(x,[float(r[tag+'_lo']) for r in z],[float(r[tag+'_hi']) for r in z],lw=1.5,color=color)
ax.axhline(0,lw=.8,color=grey)
ax.set_xticks(range(5),[f"{float(r['size']):.2f}" for r in z]);ax.set_xlabel('每份 KV 大小（MiB）')
ax.set_ylabel('末次 A 省时（%）');ax.set_xlim(-.55,4.6);ax.set_ylim(-8,39)
ax.legend(ncol=2,frameon=False,loc='upper right',fontsize=8);save(fig,'prime')

