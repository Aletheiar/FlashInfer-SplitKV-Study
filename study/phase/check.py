from pathlib import Path
from statistics import median as med
from itertools import combinations
from collections import defaultdict
import json,csv,hashlib,math
def records(folder):
    d=Path(folder)
    env=json.loads((d/'env.json').read_text())
    for k,h in env['sha256'].items():
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
    for line in (d/'raw.jsonl').read_text().splitlines():
        r=json.loads(line)
        assert all(0<=v['err']<.002 for v in r['meta'].values())
        if 'us' in r:
            assert all(sorted(x)==sorted(r['us']) for x in r['orders'])
            assert all(len(v)==len(r['orders']) and all(math.isfinite(y) and y>0 for y in v) for v in r['us'].values())
        yield r
def write(file,rows):
    with open(file+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def effect(r,a,b):
    return med([100*(x/y-1) for x,y in zip(r['us'][a],r['us'][b])])
def counts(h,t,d,blocks):
    js=[i for i,a in enumerate(blocks) if a[3]==0 and a[4]<2]
    assert js==[k*t+x for k in range(h) for x in [0,d]]
    def joint(i,j):
        a,b=blocks[i],blocks[j]
        return a[0]==b[0] and min(a[2],b[2])>max(a[1],b[1])
    return [sum(j-i==36 and j<72 for i,j in combinations(js,2)),sum(joint(i,j) and j<72 for i,j in combinations(js,2)),sum(joint(i,j) for i,j in combinations(js,2)),len(set(blocks[j][0] for j in js)),max(blocks[j][1] for j in js)-min(blocks[j][1] for j in js)]
def key(r):return r['H'],r['E'],72//r['H']-r['N']
def main():
    data=defaultdict(list)
    ts,summary,raw=[],[],[]
    pairs=[('less','base'),('plus','base'),('twice','less'),('space','less'),('sham','base'),('near','less')]
    for r in records('test'):
        h,e,m=key(r)
        res={a:effect(r,a,b) for a,b in pairs}
        raw.append(dict(H=h,E=e,m=m,seed=r['seed'],**res))
        data[key(r)].append(res)
    write('seeds',raw)
    assert len(data)==18 and all(len(a)==5 for a in data.values())
    for (h,e,m),rs in sorted(data.items()):
        agg={a:med([r[a] for r in rs]) for a,b in pairs}
        summary.append(dict(H=h,E=e,m=m,**agg))
        print(h,e,m,*[round(y,2) for y in agg.values()],[round(r['less'],1) for r in rs])
    write('step',summary)
    if not Path('trace/raw.jsonl').exists():return
    for r in records('trace'):
        h,e,m=key(r)
        for k,bs in r['blocks'].items():
            for j,b in enumerate(bs):
                a,b1,c,n,g=counts(h,len(b)//h,r['meta'][k]['d'],b)
                ts.append(dict(H=h,E=e,m=m,name=k,id=j,pred=a,first=b1,all=c,sm=n,gap=g,tile=b[0][-1]))
            if m==1:print(h,e,k,a,b1,c,n,g,b[0][-1])
    write('pairs',ts)
    for scope in ('first','all'):
        print(scope,sum(r[scope]==r['pred'] for r in ts),len(ts))
    assert len(ts)==630
if __name__=='__main__':main()
