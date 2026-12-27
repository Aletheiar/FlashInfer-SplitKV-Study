from scan import *
def unseen():
    known=set()
    for name in ['scan','track','flip_track','tail_track','order_track','policy']:
        for r in map(json.loads,open(name+'/raw.jsonl')):
            s=r.get('S',36)
            k=r['n']*r.get('h',1)
            known.add((s,k))
            if name=='tail_track':known.add((s,k+1))
    return [(s,n) for s in [36,32,24,16,8] for n in range(s+1,2*s+1) if (s,n) not in known]
if __name__=='__main__':
    path=start(sys.argv[1],**hashes)
    cases=unseen()
    random.Random(99041).shuffle(cases)
    for s,k in cases:trial(path,s,k,1,99041)
