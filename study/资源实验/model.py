"""Predict co-placement in a partial band from capacities inferred by a full launch."""
WIDTH={8:[8],16:[8,8],24:[8,8,8],32:[12,12,8],36:[12,12,12]}
def slots(S,k):
    widths=WIDTH[S]
    used=[0]*len(widths)
    while k>0:
        for i,w in enumerate(widths):
            take=min(w-used[i],k,2)
            used[i]+=take
            k-=take
    return [sum(widths[:j])+i for j,u in enumerate(used) for i in range(u)]
def mapping(S,G):
    assert 0<G<=2*S
    return slots(S,min(S,G))+slots(S,max(G-S,0))
def count(S,h,n,row,s):
    a=mapping(S,n*h)
    return len({a[j*n+(row-(s if j>=h//2 else 0))%n] for j in range(h)})
