from engine import *
def design(seed,h,kind):
    rng=random.Random(701*h+seed)
    t=72//h
    if kind.startswith('cover'):
        _,u,v=kind.split('_')
        c=int(u)
        lens=[c if i in [j+int(v) for j in (0,1,4,7,9)] else rng.randint(60,159) for i in range(18)]
        lens[int(v)]=2*c-rng.randint(0,12)
        del lens[int(v)+1]
        return lens
    if kind=='flat':return [1024]*t
    c=rng.randint(268,341)*16
    tail={'pair':[c-64],'many':[c-64,c-160,c-320],'ramp':[int(c*z) for z in (.88,.64,.5,.36,.24,.2)]}[kind]
    lens=[2*c-rng.randrange(13)]+tail
    lens.extend(rng.randint(60,233) for _ in range(t-1-len(lens)))
    rng.shuffle(lens)
    return lens
if __name__=='__main__':
    trace=sys.argv[1]=='record'
    mods,hsh=modules(trace)
    d=start(sys.argv[2],**hsh)
    for s in ([132017] if trace else [133013,134021,135007,136031,137029,138041,139021]):
        cases=[(4,f'cover_{c}_{v}',cold) for c in (1664,4608) for v in (0,2) for cold in ([False] if trace else [True,False])]
        cases.extend((h,k,True) for h in (2,4,6) for k in ('pair','many','ramp','flat'))
        random.Random(s).shuffle(cases)
        for h,k,cold in cases:
            save(d,run(mods,s,h,design(s,h,k),k,cold,trace))

