"""Load both stock and a cyclic-shift variant in one process. Only the grid mapping changes."""
from common import *
import alternate as probe
from flashinfer.jit import env
import flashinfer.prefill as prefill
import flashinfer.jit.attention.modules as modules
def load(mode="rotate"):
    args=('fa2',DT,DT,DT,torch.int32,128,128,0,False,False,False,False)
    stock=prefill.get_batch_prefill_module(*args)
    orig=env.FLASHINFER_INCLUDE_DIR
    # A different operation URI in a private workspace avoids replacing any cached kernel.
    old=modules.get_batch_prefill_uri
    locs=['FLASHINFER_WORKSPACE_DIR','FLASHINFER_GEN_SRC_DIR','FLASHINFER_JIT_DIR']
    prev=[getattr(env,n) for n in locs]
    hashes=probe.enable(mode)
    base=env.FLASHINFER_INCLUDE_DIR.parent
    for k,v in zip(locs,['work','work/generated','work/cached_ops']):
        setattr(env,k,base/v)
        (base/v).mkdir(parents=True,exist_ok=True)
    def uri(*a,**kw):return 'course_rotate_'+hashes['instrumented'][:12]+'_'+old(*a,**kw)
    assert prefill.get_batch_prefill_uri is old
    modules.get_batch_prefill_uri=prefill.get_batch_prefill_uri=uri
    prefill.get_batch_prefill_module.cache_clear()
    try:
        alt=prefill.get_batch_prefill_module(*args)
    finally:
        modules.get_batch_prefill_uri=prefill.get_batch_prefill_uri=old
        env.FLASHINFER_INCLUDE_DIR=orig
        for k,v in zip(locs,prev):setattr(env,k,v)
        prefill.get_batch_prefill_module.cache_clear()
    assert stock is not alt
    return stock,alt,hashes
if __name__=='__main__':
    orig,alt,h=load()
    print(orig,alt,h)
    q,k,args=paged_inputs([13312]+[384]*8,True)
    w=plan(args)
    a=w.run(q,k)
    w._cached_module=alt
    b=w.run(q,k)
    assert torch.equal(a,b)
    print(error(b,reference(q,k,args)))

