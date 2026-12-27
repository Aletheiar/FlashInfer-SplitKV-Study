from check import *
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
import numpy as np
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
ink='#112f45';blue='#1859a9';orange='#b24315';grey='#506b7e'
fig,(a,b)=plt.subplots(1,2,figsize=(7.6,2.48),gridspec_kw={'width_ratios':[1.48,1]})
fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.21,wspace=.38)
z=np.array([[med([effect(r,'rotate/'+str(s),'rotate/'+str(m)) for r in records('threshold') if r['H']==2 and r['r']==m]) for s in range(7)] for m in range(1,6)])
a.imshow(z,aspect='auto',vmin=0,vmax=29,cmap=mpl.colors.LinearSegmentedColormap.from_list('a',['#f1f6fa','#72aed5','#164c88']))
for i in range(5):
    for j in range(7):
        a.text(j,i,f'{z[i,j]:.0f}'.replace('-0','0'),ha='center',va='center',color='white' if z[i,j]>15 else ink,fontsize=9)
    a.add_patch(Rectangle((i+.51,i-.48),.98,.96,fill=False,ec=orange,lw=1.7))
a.set_xticks(range(7));a.set_yticks(range(5),range(1,6))
a.set_ylabel('长行段数 r',color=grey);a.set_xlabel('后半头偏移 s',color=grey)
a.set_title('两头   相对 s = r 多耗时（%）',loc='left',color=ink,fontweight='bold',pad=9,fontsize=10)
b.set_title('四头   最后一步省时（%）',loc='left',color=ink,fontweight='bold',pad=9,fontsize=10)
rows=list(csv.DictReader(open('rescue.csv')))
for name,label,c,dy in [('four','四次共用',blue,1.4),('copy','独立副本',orange,-1.6)]:
    vals=[[float(v[name]) for v in rows if int(v['m'])==m] for m in [4,5,6]]
    b.plot([4,5,6],list(map(med,vals)),lw=1.5,color=c)
    for i,v in enumerate(vals):
        b.scatter(np.linspace(-.06,.06,5)+4+i,v,s=13,color=c,edgecolor='white',linewidths=.4,zorder=4)
    b.text(5,med(vals[1])+dy,label,ha='center',va='center',color=c,fontsize=9)
b.axhline(0,color='#9db1bf',lw=.8)
b.set_xticks([4,5,6]);b.set_xlim(3.72,6.28);b.set_yticks([0,5,10,15]);b.set_ylim(-3,16)
b.set_xlabel('长行段数 r',color=grey);b.set_axisbelow(True);b.grid(axis='y',color='#dce6ec',lw=.65)
for ax in (a,b):
    ax.tick_params(length=0,colors=grey,pad=4)
    ax.spines[:].set_visible(False)
fig.savefig('../源文件/threshold.pdf',bbox_inches='tight',pad_inches=.04)
print(z)
