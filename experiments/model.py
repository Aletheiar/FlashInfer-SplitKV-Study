"""Standard-library teaching models, independent of the GPU benchmark."""
from math import ceil, exp, log, fsum
from heapq import heapify, heappop, heappush
from random import Random
def allocate(lengths,cap,overhead=0,workers=4):
    jobs=[(min(cap,n-i),id) for id,n in enumerate(lengths) for i in range(0,n,cap)]
    heap=[(0,j) for j in range(workers)]
    heapify(heap)
    queues=[[] for j in range(workers)]
    for size,id in sorted(jobs,key=lambda item:-item[0]):
        t,j=heappop(heap)
        queues[j].append((id,size))
        heappush(heap,(t+size+overhead,j))
    return max(heap)[0],queues
def automatic(lengths,page=16,sms=36,kvheads=8):
    # v0.7.6.post1 scheduler.cuh, one packed query tile per request.
    assert all(x%page==0 for x in lengths)
    budget=2*sms//kvheads
    lo,hi=max(128//page,1),max(lengths)//page
    while lo<hi:
        mid=(lo+hi)//2
        if sum(ceil(n/(page*mid)) for n in lengths)>budget:lo=mid+1
        else:hi=mid
    return lo*page,sum(ceil(n/(lo*page)) for n in lengths)
def state(scores,values):
    m=max(scores)
    w=[exp(s-m) for s in scores]
    return fsum(x*y for x,y in zip(w,values))/fsum(w),m+log(fsum(w))
def merge(a,b):
    return state([a[1],b[1]],[a[0],b[0]])
if __name__=='__main__':
    for a in [4,7,10,13]:
        lengths=[a]+[(16-a)//3]*3
        print(lengths,allocate(lengths,4),automatic([n*1024 for n in lengths]))
    print(merge(state([0,log(2)],[2,4]),state([log(4),log(8)],[6,8])))
    rng=Random(1214)
    errors=[]
    for _ in range(1000):
        s=[rng.uniform(-30,30) for _ in range(64)]
        v=[rng.uniform(-1,1) for _ in s]
        k=rng.randint(1,len(s)-1)
        got=merge(state(s[:k],v[:k]),state(s[k:],v[k:]))[0]
        errors.append(abs(got-state(s,v)[0]))
    print("Max abs error for 1000 random cases:",max(errors))
    assert max(errors)<1e-12
