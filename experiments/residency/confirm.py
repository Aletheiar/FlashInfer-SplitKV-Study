from policy import *
def testset():
    for i in range(6):
        for h,m,top,n in [(2,10,2240,88),(4,16,1536,80),(8,16,1664,96),(4,12,2048,92)]:
            seed=931130+103*i+n
            rng=random.Random(seed)
            ls=[rng.randint(top-96,top) for _ in range(m//h)]+[rng.randint(33,96) for _ in range((n-m)//h)]
            rng.shuffle(ls)
            yield seed,h,ls,top-128
            if h==4 and m==12:yield seed,h,ls,0
if __name__=='__main__':
    mods,hsh=modules()
    d=start(sys.argv[1],protocol=hashlib.sha256(Path('confirm.md').read_bytes()).hexdigest(),**hsh)
    cases=list(testset())
    random.Random(918214).shuffle(cases)
    for seed,h,ls,p in cases:
        cfg={'stock':(0,'stock',None)}
        cfg.update({str(k):(0,'stock',k) for k in range(128,2305,128)})
        cfg.update(deploy=dispatch(h,ls,p),onlysort=(1,'stock',512),onlyhead=(0,'plain',512),rev=(1,'mirror',512))
        save(d,run(mods,seed,h,ls,'confirm',cfg,steps=24,rounds=23,prefix=p))
