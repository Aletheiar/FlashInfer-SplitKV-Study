"""No GPU or third party modules required."""
import json, csv, hashlib, math
from pathlib import Path
from statistics import median as med
from collections import defaultdict
def save(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def read(folder):
    d=Path(folder)
    env=json.loads((d/'env.json').read_text())
    for file,digest in env['sha256'].items():
        src=d/'dual.txt' if folder=='pilot' and file=='dual.py' else Path(file)
        assert hashlib.sha256(src.read_bytes()).hexdigest()==digest,(folder,src)
    return [json.loads(line) for line in (d/'raw.jsonl').read_text().splitlines()]
def gain(r,k,baseline):
    return med(100*(1-a/b) for a,b in zip(r['us'][k],r['us'][baseline]))
def summarize():
    groups=defaultdict(list)
    runs=[]
    errors=[]
    timing=[]
    for folder,num in dict(pilot=4,test=27,cross=9,bridge=15,wall=18,mixed=18,retest=30).items():
        records=read(folder)
        assert len(records)==num
        for r in records:
            us=r['us']
            assert all(len(v)==15 and all(math.isfinite(x) and x>0 for x in v) for v in us.values())
            assert len(r['orders'])==15 and all(sorted(o)==sorted(us) for o in r['orders'])
            assert set(r['meta'])==set(us)
            for k,m in r['meta'].items():
                errors.append(m['err'])
                assert 0<=m['err']<.002
                if '/' in k or k in ('zip','z1024'):assert m['equal']
            h,e,l,c,f,p=r['H'],r.get('E',128),r.get('L',r.get('base')),r.get('C',-1),r['f'],r.get('pairs',1)
            ident=(folder,h,e,l//1024,c,f,p)
            row=dict(zip(['study','H','E','K','C','fraction','pairs'],ident))
            for k,v in us.items():
                timing.append(dict(**row,seed=r['seed'],mode=k,median_us=med(v),q1_us=sorted(v)[3],q3_us=sorted(v)[11],err=r['meta'][k]['err']))
            g=lambda k,b:gain(r,k,b)
            if folder=='cross':
                vals=dict(prefix=g('prefix/front','prefix/flip'),suffix=g('suffix/flip','suffix/front'),copy=g('copy/front','copy/flip'),zipP=g('prefix/zip','prefix/row'),zipS=g('suffix/zip','suffix/row'))
            elif folder in ('pilot','test','bridge'):
                vals=dict(row=g('share/row','copy/row'),zip=g('share/zip','copy/zip'),direct=g('share/zip','share/row'),copy=g('copy/zip','copy/row'))
                if folder!='bridge':vals.update(flip=g('share/flip','share/row'),half=g('share/half','share/row'))
            else:
                z='zip' if folder=='wall' else 'z1024'
                best=min([k for k in us if k.isdigit()],key=lambda k:med(us[k]))
                allbest=min([k for k in us if k!=z],key=lambda k:med(us[k]))
                vals=dict(auto=g(z,'0'),same=g(z,'512' if z=='zip' else '1024'),best=g(z,best),allbest=g(z,allbest))
                if 'cascade' in us:vals.update(cascade=g(z,'cascade'))
                if folder=='retest':vals.update(freeMiB=r['memory']['free']/2**20)
                for t in timing[-len(us):]:
                    t['mode']+=('*' if t['mode']==best else '')+('+' if t['mode']==allbest else '')
            for key,value in vals.items():runs.append(dict(**row,seed=r['seed'],metric=key,value=value))
            groups[ident].append((r['seed'],vals))
    save('runs',runs)
    save('timing',timing)
    out=[]
    for ident,items in sorted(groups.items()):
        assert len(set(k for k,_ in items))==len(items)==(5 if ident[0]=='retest' else 1 if ident[0]=='pilot' else 3)
        row=dict(zip(['study','H','E','K','C','fraction','pairs'],ident))
        msg=[]
        for key in items[0][1]:
            a=[x[key] for _,x in items]
            out.append(dict(**row,metric=key,median=med(a),low=min(a),high=max(a),positive=sum(v>0 for v in a)))
            msg.append(f'{key}={med(a):.1f}'+(f'[{min(a):.1f},{max(a):.1f}]' if key in ('best','allbest','copy') else ''))
        print(*ident,*msg)
    print('Max error:',max(errors))
    save('effects',out)
def trace():
    out=[]
    for d in ['trace','cross_trace','bridge_trace']:
        for r in read(d):
            for k,arr in r['blocks'].items():
                assert r['meta'][k]['equal'] and r['meta'][k]['err']<.002
                n=r['meta'][k]['plan']['info'][0]//2
                gap=[]
                overlap=[]
                for rep in arr:
                    assert len(rep)==2*n*r['H']
                    b={(j//(2*n),row,i):(t,end) for j,(sm,t,end,row,i,c) in enumerate(rep)}
                    assert len(b)==len(rep) and all(x<y for x,y in b.values())
                    for (h,row,i),(t,end) in b.items():
                        if row or ('prefix' in k and i>=3*n//7) or ('suffix' in k and i<4*n//7):continue
                        u,v=b[h,1,i]
                        gap.append(abs(t-u))
                        overlap.append(max(0,min(v,end)-max(u,t))/min(v-u,end-t))
                out.append(dict(study=d,C=r['C'],n=n,key=k,pairs=len(gap),gap=med(gap),overlap_pct=100*sum(v>0 for v in overlap)/len(gap),median_fraction=med(overlap)))
    save('gaps',out)
if __name__=='__main__':
    summarize()
    trace()
