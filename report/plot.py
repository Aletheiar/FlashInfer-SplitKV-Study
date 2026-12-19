from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8,2.85),layout='constrained')
rows=list(csv.DictReader((Path(__file__).resolve().parents[1]/'experiments/results/summary.csv').open()))
for j,(m,c,label) in enumerate([('off','#112F45','关闭切分'),('auto','#4387D9','自动切分')]):
 r=[x for x in rows if x['mode']==m][:4]
 val=np.array([float(x['median_us']) for x in r])
 q1=np.array([float(x['q1_us']) for x in r])
 q3=np.array([float(x['q3_us']) for x in r])
 x=np.arange(4)+(j-.5)*.35
 ax.bar(x,val,.33,color=c,label=label)
 ax.errorbar(x,val,yerr=[val-q1,q3-val],fmt='none',color='#BB4316',capsize=4,lw=1)
 for a,b,h in zip(x,val,q3):ax.text(a,h+5,f'{b:.2f}',ha='center',fontsize=10,color=c)
ax.set_xticks(np.arange(4),[x['shape'].replace('-',' / ') for x in r])
ax.set_ylim(0,335);ax.set_yticks(np.arange(0,301,50));ax.set_ylabel('执行时间（微秒）')
ax.spines[['top','left','right']].set_visible(False)
ax.set_axisbelow(True);ax.yaxis.grid(color='#d6dfe2',lw=.65)
ax.tick_params(length=0,pad=5);ax.legend(loc='upper left',bbox_to_anchor=(0.0,1.04),ncol=2,frameon=False)
fig.savefig(Path(__file__).with_name('latency.pdf'))
fig.savefig(Path(__file__).with_name('latency.png'),dpi=180)
