import probe
hashes=probe.enable('htrack')
from common import *
from resource_api import stream,d
def trial(folder,S,n,h,seed=74131):
    torch.manual_seed(seed)
    q=torch.randn(n,4*h,128,device='cuda',dtype=DT)
    kv=torch.randn(n*16,2,16,h,128,device='cuda',dtype=DT)
    args=(torch.arange(n+1,device='cuda',dtype=torch.int32)*16,torch.randperm(n*16,device='cuda',dtype=torch.int32),torch.full((n,),16,device='cuda',dtype=torch.int32),4*h,h,128,16)
    ref=reference(q,kv,args)
    q,t=probe.padded(q,n*h)
    w=plan(args,off=True)
    assert w.m['info'][0]==n
    out=torch.empty_like(q)
    w.run(q,kv,out=out)
    SYNC()
    if S<36:
        g,handle=stream(S)
        st=torch.cuda.ExternalStream(int(handle))
    else:st=torch.cuda.Stream()
    data=[]
    with torch.cuda.stream(st):
        for i in range(5):
            t.fill_(-1)
            w.run(q,kv,out=out)
            z=t.cpu()
            assert z.min()>=0 and z[:,2].gt(z[:,1]).all()
            assert z[:,3].tolist()==list(range(n))*h
            z[:,1:3]-=z[:,1].min()
            data.append(z.tolist())
        e=error(out,ref)
    SYNC()
    if S<36:
        assert not int(d.cuStreamDestroy(handle)[0])
        assert not int(d.cuGreenCtxDestroy(g)[0])
    idx=[x[0] for x in data[0]]
    print(S,n*h,idx[::2],flush=True)
    save(folder,dict(seed=seed,h=h,n=n,S=S,err=e,traces=data))
if __name__=='__main__':
    folder=start(sys.argv[1],**hashes)
    for S,nums in [(36,[37,41,44,45,48,49,50,52,55,58,60,62,63,65,66,68,70,71]),(32,[40,48,56,62]),(24,[30,40,48]),(16,[24,32]),(8,[16])]:
        for m in nums:trial(folder,S,m,1)
