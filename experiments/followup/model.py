"""Calibrate once. The test runner requires the predictions before collecting data."""
from design import SHAPES, LEVELS, KEYS, cases
from pathlib import Path
from statistics import median
import json
import hashlib
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(folder, stage):
    data = {}
    expected = {s: (g,h,ls,p) for g,s,h,ls,p in cases(stage)}
    for rep in (1,2):
        src = folder / stage / str(rep)
        rows = [json.loads(line) for line in (src/'raw.jsonl').read_text().splitlines()]
        assert len(rows) == len(expected) and {r['seed'] for r in rows} == set(expected)
        for r in rows:
            s = r['seed']
            assert (r['group'],r['h'],r['lens'],r['prefix']) == expected[s]
            assert sorted(map(int,r['levels'])) == list(LEVELS[stage])
            for level,b in r['levels'].items():
                for mode,n in [('wall',31), ('diag',15)]:
                    assert len(b[mode]) == n
                    assert all(set(v)==set(KEYS) for v in b[mode])
                for k in KEYS:
                    times = [v[k] for v in b['wall']]
                    assert min(times)>0
                    data[rep,s,int(level),k] = median(times)/1000
    return data


def predict(folder):
    t = summary(folder, 'calibration')
    res = {}
    for g in SHAPES:
        ids = [s for group,s,*_ in cases('calibration') if group==g]
        def difference(level):
            return median(sum(t[j,s,level,'S256']-t[j,s,level,'F512']
                              for j in (1,2))/2 for s in ids)
        low,high = difference(1),difference(32)
        b = (high-low)/31
        a = low-b
        res[g] = dict(a=a, b=b, constant=(low+high)/2,
                      crossing=-a/b if b>0 and 1<=-a/b<=32 else None,
                      delta={str(l):a+b*l for l in LEVELS['test']})
    return dict(groups=res, calibration=[digest(folder/'calibration'/str(j)/'raw.jsonl')
                                       for j in (1,2)])


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    assert not (folder/'test').exists()
    obj = predict(folder)
    with (folder/'predictions.json').open('x') as f:
        json.dump(obj,f,indent=2)
    print(obj)
