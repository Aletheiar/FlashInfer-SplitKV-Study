from micro import *
if __name__=='__main__':
    # 256 thread, cross-dimensional tests, new shared-memory sizes
    a=[(36*r+1,256,s,1,1,m,2,60,7) for s,r in [(61440,1),(36864,2),(30720,3),(22528,4)] for m in (0,1,7,12,23,26,35)]
    b=[(n,256,s,axis,div,0,0,60,4) for s in (61440,36864,30720,22528,0) for n,div in [(70,5),(85,17),(105,7),(130,10),(171,9)] for axis in [2,3]]
    launch(sys.argv[1],a+b)
