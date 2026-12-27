from place import *
from model import *
# Cases selected by predicted sign reversal (not timing).
PAIRS=[(8,6,5,24,32,0,4),(12,5,2,32,36,0,4),(16,3,2,24,32,0,1),
       (4,7,2,16,24,3,5),(6,5,4,16,24,2,4),(10,3,2,16,24,0,2),
       (4,11,3,24,36,8,9),(2,16,9,16,24,0,12)]
if __name__=='__main__':
    folder=start(sys.argv[2],**hashes)
    for seed in ([75227] if trace else [75227,76321,77543]):
        cases=[(h,n,r,s,[x,y],10240) for h,n,r,a,b,x,y in PAIRS for s in [a,b]]
        random.Random(seed).shuffle(cases)
        for case in cases:run(folder,seed,*case)
