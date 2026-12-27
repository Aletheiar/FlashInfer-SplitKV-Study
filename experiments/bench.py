"""Single-layer paged decode benchmark. Run in a fresh output directory.
CUDA graph replay uses fixed inputs and a fixed plan for each condition.
"""
from pathlib import Path
import itertools, random, statistics, time, csv, json, platform
import torch
import flashinfer as fi

P,H,G,D=16,32,8,128
DT=torch.float16
SYNC=torch.cuda.synchronize
SHAPES={'4-4-4-4':[4]*4,'7-3-3-3':[7,3,3,3],'10-2-2-2':[10,2,2,2],
        '13-1-1-1':[13,1,1,1],'1x1':[1],'1x4':[4],'1x16':[16],
        '1x32':[32],'16x1':[1]*16}
MODES=['off','auto',512,1024,2048,4096,8192]
INNER,ROUNDS=32,21
def inputs(sizes):
    return paged_inputs([x*1024 for x in sizes])

def paged_inputs(lens, shuffle=False, seed=1214):
    """Lengths count tokens. Unused tail slots contain a large finite sentinel."""
    assert min(lens)>0
    pages=[(x+P-1)//P for x in lens]
    ptr=[0]+list(itertools.accumulate(pages))
    last=[(n-1)%P+1 for n in lens]
    order=list(range(sum(pages)))
    if shuffle:
        random.Random(seed).shuffle(order)
    q=torch.randn(len(lens),H,D,device='cuda',dtype=DT)
    logical=torch.randn(sum(pages),2,P,G,D,device='cuda',dtype=DT)
    for end,count in zip(ptr[1:],last):
        if count<P:
            logical[end-1,:,count:]=1000.
    def ids(x):return torch.tensor(x,dtype=torch.int32,device='cuda')
    plan=(ids(ptr),ids(order),ids(last),H,G,D,P)
    kv=logical
    if shuffle:
        kv=torch.empty_like(logical)
        kv.index_copy_(0,plan[1].long(),logical)
    return q,kv,plan

def reference(q,kv,plan):
    """Gather via the page table, truncate the tail, then compute dense FP32 attention."""
    H,G,D,P=plan[3:]
    ans=[]
    for i,(a,b) in enumerate(itertools.pairwise(plan[0].tolist())):
        n=(b-a-1)*P+int(plan[2][i])
        ordered=kv.index_select(0,plan[1][a:b].long())
        k,v=[x.reshape(-1,G,D)[:n].permute(1,0,2).float() for x in ordered.unbind(1)]
        s=torch.bmm(q[i].float().reshape(G,H//G,D),k.transpose(1,2))/D**0.5
        ans.append(torch.bmm(s.softmax(-1),v).reshape(H,D))
    return torch.stack(ans)
