from scan import *
def unseen():
    import csv
    with Path(__file__).with_name('excluded.csv').open() as f:
        known={(int(row['S']),int(row['G'])) for row in csv.DictReader(f)}
    return [(s,n) for s in [36,32,24,16,8] for n in range(s+1,2*s+1) if (s,n) not in known]
if __name__=='__main__':
    path=start(sys.argv[1],**hashes)
    cases=unseen()
    random.Random(99041).shuffle(cases)
    for s,k in cases:trial(path,s,k,1,99041)
