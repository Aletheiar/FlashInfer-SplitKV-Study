"""Empirical hypothesis for the first 72 blocks on the tested 36-SM device."""
def sm_order(n):
    assert 0<n<=72
    return [
            6*g+i%6 for wave in range(2) for row in range(0,6,2)
            for g in range(6) for i in (row,row+1) if 36*wave+6*g+i<n]
def pairs(n):
    a=sm_order(n)
    return [(a.index(x),i) for i,x in enumerate(a) if a.index(x)!=i]
def collisions(H,T,idx):
    return sum(i%T in idx and j%T in idx for i,j in pairs(H*T))

