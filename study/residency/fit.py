from trial import *
if __name__=='__main__':
    mods,hsh=modules()
    cfg=options([128,256,384,512,768,1024,1536,2048],[384,512])
    d=start(sys.argv[1],cfg=cfg,**hsh)
    for h in (4,8,2):
        for l,m,s in [(384,24,32),(512,32,32),(640,32,64),(768,24,32),(896,32,32),(1024,24,64),(1280,16,32),(1536,32,64),(2048,16,64),(512,16,128),(768,32,192),(512,8,16)]:
            ls=[l]*(m//h)+[s]*((72-m)//h)
            random.Random(l*7+h).shuffle(ls)
            save(d,run(mods,3321+l,h,ls,str((l,m,s)),cfg,steps=32,rounds=13))
