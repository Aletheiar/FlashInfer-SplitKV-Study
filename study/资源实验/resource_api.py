from cuda.bindings import driver as d
def ok(result):
    assert int(result[0])==0,result[0]
    return result[1]
def stream(count):
    dev=ok(d.cuDeviceGet(0))
    typ=d.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    res=ok(d.cuDeviceGetDevResource(dev,typ))
    group=ok(d.cuDevSmResourceSplitByCount(1,res,0,count))[0]
    desc=ok(d.cuDevResourceGenerateDesc([group],1))
    green=ok(d.cuGreenCtxCreate(desc,dev,1))
    actual=ok(d.cuGreenCtxGetDevResource(green,typ)).sm.smCount
    handle=ok(d.cuGreenCtxStreamCreate(green,1,0))
    assert actual==count
    return green,handle
if __name__=='__main__':
    print(d.cuInit(0))
    for s in (8,16,24,32):
        g,h=stream(s)
        print(s,int(h)!=0)
        print(d.cuStreamDestroy(h),d.cuGreenCtxDestroy(g))
