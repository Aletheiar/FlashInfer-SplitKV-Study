from policy import *
def inputs(i,h):
    seed=731212+101*i+h
    rng=random.Random(seed)
    n=(76 if i%2==0 else 84)//h
    ls=[rng.randint(1665,1919) for j in range(12//h)]+[rng.randint(17,80) for j in range(n-12//h)]
    rng.shuffle(ls)
    return seed,ls
def settings(h,ls):
    x=choose(h,ls)
    cfg=options(range(128,2049,128))
    cfg.update(new=(1,'plain',x),rev=(1,'mirror',x),onlysort=(1,'stock',x),onlyhead=(0,'plain',x),const=(1,'plain',512))
    return cfg
if __name__=='__main__':
    mods,hsh=modules()
    d=start(sys.argv[1],protocol=hashlib.sha256(Path('blind.md').read_bytes()).hexdigest(),**hsh)
    cases=[(i,h,p) for i in range(7) for h in [2,4] for p in [0,1600]]
    random.Random(971).shuffle(cases)
    for i,h,p in cases:
        seed,ls=inputs(i,h)
        cfg=settings(h,ls)
        save(d,run(mods,seed,h,ls,'blind',cfg,steps=24,rounds=21,prefix=p))
