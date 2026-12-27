"""Try CUPTI range profiler once. Do not change profiling permissions."""
import ctypes as c
import torch
from pathlib import Path
ctx=c.c_void_p()
torch.zeros(1,device='cuda')
assert c.CDLL('libcuda.so.1').cuCtxGetCurrent(c.byref(ctx))==0 and ctx.value
cup=c.CDLL(str(Path(torch.__file__).parents[1]/'nvidia/cuda_cupti/lib/libcupti.so.12'))
def test(fn,*args):
    x=(c.c_void_p*(len(args)+2))(8*(2+len(args)),None,*args)
    rc=getattr(cup,fn)(c.byref(x))
    msg=c.c_char_p()
    cup.cuptiGetResultString(rc,c.byref(msg))
    print(fn,rc,msg.value)
    return rc,x[-1]
if test('cuptiProfilerInitialize')[0]==0:
    rc,p=test('cuptiRangeProfilerEnable',ctx,None)
    if rc==0:test('cuptiRangeProfilerDisable',p)
    test('cuptiProfilerDeInitialize')
