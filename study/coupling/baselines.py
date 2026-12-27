from predict import *
import random
def evaluate(file):
    rows=list(csv.DictReader(open(file+'.csv')))
    groups=defaultdict(list)
    for row in rows:groups[row['c']].append(row)
    rng=random.Random(186007)
    err=[]
    # Reassign patterns jointly across sizes/heads, keeping all measurements fixed.
    labels=list(dict.fromkeys(r['seq'] for r in rows))
    for g in groups.values():assert [x['seq'] for x in g]==labels
    loss=[[sum(abs(float(g[i]['obs'])-float(g[j]['pred'])) for g in groups.values())/len(rows) for j in range(len(labels))] for i in range(len(labels))]
    if len(labels)==4:
        from itertools import permutations
        inds=permutations(range(4))
    else:inds=(rng.sample(range(len(labels)),len(labels)) for _ in range(10000))
    shuf=[sum(loss[i][j] for i,j in enumerate(ind)) for ind in inds]
    actual=sum(loss[i][i] for i in range(len(labels)))
    for k,g in groups.items():
        center=med([float(t['obs']) for t in g])
        err.extend(abs(float(t['obs'])-center) for t in g)
    res=dict(file=file,n=len(rows),patterns=len(labels),real=actual,constant=mean(err),permuted_med=med(shuf),no_worse=sum(t<=actual+1e-9 for t in shuf),draws=len(shuf))
    print(res)
    return res
if __name__=='__main__':write('baselines',[evaluate(name) for name in ('pred','general_predictions')])
