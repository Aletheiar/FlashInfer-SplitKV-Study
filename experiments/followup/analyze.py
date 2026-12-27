"""Offline reconstruction with stratified paired resampling. No dependency on CUDA."""
from pathlib import Path
import sys
import json
from statistics import median as med
import random
from design import KEYS, LEVELS, SHAPES, cases
from model import digest, predict, summary

root = Path(__file__).resolve().parents[2]
assert __debug__
folder = Path(sys.argv[1]) if len(sys.argv)>1 else root/'data/followup'
if (folder/'SHA256SUMS.txt').exists():
    for line in (folder/'SHA256SUMS.txt').read_text().splitlines():
        sha,name = line.split('  ',1)
        assert digest(root/name)==sha,name
frozen = json.loads((folder/'predictions.json').read_text())
assert frozen==predict(folder)
seen = set()
for name in ('confirm','validation'):
    src = root/'data/residency'/name/'raw.jsonl'
    seen.update(json.loads(x)['seed'] for x in src.read_text().splitlines())
diag = {}
for stage in LEVELS:
    seeds = {s for _,s,*_ in cases(stage)}
    assert not seen & seeds
    seen.update(seeds)
    maxerr = 0
    for rep in (1,2):
        src = folder/stage/str(rep)
        env = json.loads((src/'env.json').read_text())
        assert env['predictions']==(digest(folder/'predictions.json') if stage=='test' else None)
        for name,sha in env['inputs'].items():
            assert digest(root/'experiments'/name)==sha,name
        for row in map(json.loads,(src/'raw.jsonl').read_text().splitlines()):
            for cap in ('256','512'):
                orig = row['meta']['S'+cap]
                new = row['meta']['F'+cap]
                assert orig['info']==new['info'] and new['cap']==orig['cap']==int(cap)
                assert sorted(orig['tasks'],key=lambda t:-t[2])==new['tasks']
            for l,records in row['levels'].items():
                for key in KEYS:
                    err = records['err'][key]
                    assert 0<=err<.002
                    maxerr = max(maxerr,err)
                    assert err==records['err']['S'+key[1:]]
                    for j in range(4):
                        vals = [b[key][j] for b in records['diag']]
                        assert min(vals)>0
                        diag[rep,row['seed'],int(l),key,j] = med(vals)/1000
    print(stage,len(seeds),'seeds x 2, max FP32 error',maxerr)

wall = summary(folder,'test')
groups = {g:[s for k,s,*_ in cases('test') if k==g] for g in SHAPES}
ids = sum(groups.values(),[])
rng = random.Random(9418)
draws = [sum([rng.choices(g,k=len(g)) for g in groups.values()],[]) for _ in range(10000)]


def report(name,func):
    values = {s:func(s) for s in ids}
    boot = sorted(med(values[i] for i in draw) for draw in draws)
    print('%-20s %7.3f [%7.3f,%7.3f] %2d/32'%(name,med(values.values()),boot[249],boot[9749],
                                                 sum(v>0 for v in values.values())))


def t(s,l,k,reps=(1,2),field=None):
    return sum(wall[j,s,l,k] if field is None else diag[j,s,l,k,field] for j in reps)/len(reps)


def gain(s,l,base='S256',key='F512',reps=(1,2)):
    return 100*(1-t(s,l,key,reps)/t(s,l,base,reps))


def delta(s,l,base='S256',key='F512',reps=(1,2),field=None):
    return t(s,l,base,reps,field)-t(s,l,key,reps,field)


def interaction(s,l,reps=(1,2)):
    return delta(s,l,'S512','F512',reps)-delta(s,l,'S256','F256',reps)


def line(label,vals):
    print(label,' '.join('%8.3f'%v for v in vals))


for l in LEVELS['test']:
    print('\nL =',l,'order:',*KEYS,'(us), positive = saving')
    line('total', [med(t(s,l,k) for s in ids) for k in KEYS])
    for j,title in enumerate(('prepare','submit','wait','event')):
        line(title,[med(t(s,l,k,field=j) for s in ids) for k in KEYS])
        line('paired S256-F512',[med(delta(s,l,field=j) for s in ids)])
    for base,key in [('S256','F512'),('F256','F512'),('S256','F256'),('S512','F512'),
                     ('S256','S512'),('S512','F256')]:
        report(base+'-'+key+' us',lambda s:delta(s,l,base,key))
        report(base+'-'+key+' %',lambda s:gain(s,l,base,key))
    report('interaction us',lambda s:interaction(s,l))
    for rep in (1,2):
        line('rep %s E1%% E2%% I_us'%rep,[med(gain(s,l,b,reps=(rep,)) for s in ids)
             for b in ('S256','F256')]+[med(interaction(s,l,(rep,)) for s in ids)])
    for g,sub in groups.items():
        line(g+' E1% E2% I_us',[med(gain(s,l,b) for s in sub) for b in ('S256','F256')]+
             [med(interaction(s,l) for s in sub)])
report('E1 change pp',lambda s:gain(s,24)-gain(s,1))
for rep in (1,2):
    line('E1 change rep '+str(rep),[med(gain(s,24,reps=(rep,))-gain(s,1,reps=(rep,)) for s in ids)])
errors,flat,correct = [],[],0
for g,sub in groups.items():
    f = frozen['groups'][g]
    print(g,'crossing',f['crossing'])
    for l in LEVELS['test']:
        pred = f['delta'][str(l)]
        true = med(delta(s,l) for s in sub)
        line(str(l)+' prediction / observed / constant',[pred,true,f['constant']])
        if l in (8,24):
            errors.append(abs(pred-true))
            flat.append(abs(f['constant']-true))
            correct += pred*true>0
print('direction',correct,'/8, MAE linear vs constant',sum(errors)/8,sum(flat)/8,
      'passed',correct>=6 and sum(errors)<sum(flat))

# Post hoc: logical positions only, no assumption of timing or realized occupancy.
rows = list(map(json.loads,(folder/'test/1/raw.jsonl').read_text().splitlines()))
pair_count = {}
print('Post hoc: full-page blocks total, full/full pairs among logical first 72')
for k in KEYS:
    total,pairs = [],[]
    for r in rows:
        task = r['meta'][k]['tasks']
        full = [a[2]==int(k[1:])//16 for a in task]
        stream = full*r['h'] if k[0]=='S' else [v for v in full for _ in range(r['h'])]
        assert len(stream)>=72
        total.append(sum(stream))
        pairs.append(sum(stream[i] and stream[i+36] for i in range(36)))
        pair_count[r['seed'],k] = pairs[-1]
    print(k,[(min(a),med(a),max(a)) for a in (total,pairs)])
    line('diag event S-F at L=24, rep 1,2,pooled us',[
        med(delta(s,24,'S'+k[1:],'F'+k[1:],reps,3) for s in ids)
        for reps in ((1,),(2,),(1,2))])
for rep in (1,2):
    line('rep %d S-F percent (256,512)'%rep,[
        med(gain(s,24,'S'+k,'F'+k,(rep,)) for s in ids) for k in ('256','512')])
# Pair counts are predictions. Only the elapsed times are observations here.
other = {r['seed']:r for r in map(json.loads,(folder/'test/2/raw.jsonl').read_text().splitlines())}
assert all(r['meta']==other[r['seed']]['meta'] for r in rows)
print('Post hoc: paired comparison at L=24, by change in predicted full/full pairs')
for cap in ('256','512'):
    base,key = 'S'+cap,'F'+cap
    for label,sign in (('decreased',-1),('unchanged',0),('increased',1)):
        sub = [s for s in ids if (pair_count[s,key]>pair_count[s,base]) -
               (pair_count[s,key]<pair_count[s,base]) == sign]
        wins = sum(delta(s,24,base,key)>0 for s in sub)
        both = sum(all(delta(s,24,base,key,(j,))>0 for j in (1,2)) for s in sub)
        print(cap,label,len(sub),'faster',wins,'faster in both processes',both)
        if cap=='512' and sign>0:
            for s in sub:
                line(str(s)+'  pairs S,F / savings by process (us)',
                     [pair_count[s,base],pair_count[s,key]]+
                     [delta(s,24,base,key,(j,)) for j in (1,2)])
print('Reordering slows down at 256 and speeds up at 512:',
      sum(delta(s,24,'S256','F256')<0<delta(s,24,'S512','F512') for s in ids))
print('256 wins before reordering and 512 wins after:',
      sum(delta(s,24,'S256','S512')<0<delta(s,24,'F256','F512') for s in ids))

print('Post hoc: MAE by L, linear / constant')
for i in (0,1):
    line(str([8,24][i]),[sum(e[i::2])/4 for e in (errors,flat)])

# Post hoc diagnostics on the new inputs.
# Never subtract the device timer from wall to label the result as "sort time".
print('Post hoc: paired diagnostic host components, us. Event overlaps submission/wait.')
for l in LEVELS['test']:
    print('L',l)
    for j,label in enumerate(('prepare','submit','wait','event')):
        report(label,lambda s:delta(s,l,field=j))
    if l==24:
        for s in ids:
            if gain(s,l)<0:
                line(str(s)+' primary us / diag components us',
                     [delta(s,l)]+[delta(s,l,field=j) for j in range(4)])
