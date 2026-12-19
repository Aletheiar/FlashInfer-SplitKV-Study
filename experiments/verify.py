"""Offline checks for both measurement folders. No GPU needed."""
import json,csv,statistics,math,sys
from pathlib import Path
from model import automatic
for folder in sys.argv[1:] or ['results','repeat']:
    d=Path(folder)
    rows=list(csv.DictReader((d/'summary.csv').open()))
    samples=json.loads((d/'samples.json').read_text())
    assert len(samples)==len(rows)==63
    off={r['shape']:float(r['median_us']) for r in rows if r['mode']=='off'}
    assert len(off)==9
    for r,s in zip(rows,samples):
        key,m=r['shape'],r['mode']
        assert (key,m)==(s['shape'],str(s['mode']))
        times=s['times_us']
        assert len(times)==21 and min(times)>0 and len(s['plan_us'])==13
        for var,expected in [('median_us',sorted(times)[10]),('q1_us',sorted(times)[5]),
                            ('q3_us',sorted(times)[15]),('plan_us',statistics.median(s['plan_us'])),
                            ('speedup',off[key]/statistics.median(times))]:
            assert math.isclose(float(r[var]),expected)
        assert 0<=float(r['rmse'])<=float(r['max_abs'])<0.002
        if 'x' in key:
            n,k=map(int,key.split('x'))
            lengths=[k*1024]*n
        else:lengths=[int(k)*1024 for k in key.split('-')]
        cap=automatic(lengths)[0] if m=='auto' else max(lengths) if m=='off' else int(m)
        assert int(r['chunk_tokens'])==(cap if cap<max(lengths) else 0)
        assert int(r['tiles'])==s['info'][0]==sum(math.ceil(n/cap) for n in lengths)
    print(d,'OK:',len(rows),'conditions, max absolute error',max(float(r['max_abs']) for r in rows))
