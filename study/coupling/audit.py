from statsutil import *
def summarize(rows,fields,numbers,file):
    write(file+'_seeds',rows)
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in fields)].append(r)
    out=[]
    for key,g in sorted(groups.items()):
        rec=dict(zip(fields,key))
        for name in numbers:
            a=[r[name] for r in g]
            rec.update({name:med(a),name+'_lo':min(a),name+'_hi':max(a),name+'_wins':sum(x>0 for x in a)})
        print(*key,*[round(rec[k],2) for k in numbers],f"[{rec[numbers[0]+'_lo']:.2f},{rec[numbers[0]+'_hi']:.2f}]")
        out.append(rec)
    write(file,out)
    return out
def cover():
    A=(0,1,4,7,9)
    assert {(j-i)%18 for i in A for j in A}==set(range(18))
    assert 4*3<17
    n=0
    for r in records('trace'):
        long=[i for i,x in enumerate(r['lens']) if x>=r['c']]
        for k,bs in r['blocks'].items():
            for b in bs:
                assert all(b[i][0]==b[i+36][0] for i in range(36))
                js=[i for i,x in enumerate(b) if x[3] in long]
                assert len(js)==20
                count=sum(b[i][0]==b[j][0] and max(b[i][1],b[j][1])<min(b[i][2],b[j][2]) for i,j in combinations(js,2))
                assert count==r['meta'][k]['pred']
                if k.startswith('row'):assert count>=2
                if k=='sorted/9':assert count==0
                n+=1
    assert n==360
    print('cover traces',n)
    rows=[]
    for r in records('cover'):
        v=r['us']
        oracle=min([k for k in v if k.startswith('row')],key=lambda k:med(v[k]))
        rows.append(dict(c=r['c'],rot=r['rot'],cold=r['cold'],seed=r['seed'],oracle=oracle,best=-effect(r,'sorted/9',oracle),stock=-effect(r,'sorted/9','row/0'),half=-effect(r,'sorted/9','row/9'),us=med(v['sorted/9']),bestus=med(v[oracle])))
    assert len(rows)==60
    summarize(rows,['c','cold','rot'],['best','stock','half','us','bestus'],'translation')
def bench():
    n=0
    for r in records('record'):
        for k,bs in r['blocks'].items():
            tasks=r['meta'][k]['tasks']
            h=r['h']
            t=72//h
            for b in bs:
                assert all(b[i][0]==b[i+36][0] and max(b[i][1],b[i+36][1])<min(b[i][2],b[i+36][2]) for i in range(36))
                assert all(x[3:5]==tasks[(i%t if i<36 else t-1-i%t)][:2] for i,x in enumerate(b))
                n+=1
    print('mirror traces',n)
    assert n==128
    rows=[]
    for r in records('test'):
        v=r['us']
        meta=r['meta']
        a=meta['stock']['tasks']
        for k in v:
            if k in ('k1','k2'):continue
            assert meta[k]['same'] and meta[k]['info']==meta['stock']['info']
            want=sorted(a,key=lambda x:-x[2]) if k in ('sort','both','sortedOpp') else a
            assert want==meta[k]['tasks']
        rows.append(dict(h=r['h'],kind=r['kind'],cold=r['cold'],seed=r['seed'],stock=med(v['stock']),both=med(v['both']),**{'v'+k:-effect(r,'both',k) for k in v if k!='both'},k1stock=-effect(r,'k1','stock')))
    assert len(rows)==140
    summarize(rows,['kind','h','cold'],['vstock','vsort','vrev','vone','vopp','vsortedOpp','k1stock','stock','both'],'bench')
if __name__=='__main__':
    cover()
    bench()

