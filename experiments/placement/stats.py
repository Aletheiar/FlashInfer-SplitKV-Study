"""Python standard library. Run from the experiments directory. All effects use within-round ratios."""
from statistics import median as m
from pathlib import Path
from functools import lru_cache
import random,json,csv,math,itertools,os
os.chdir(Path(__file__).resolve().parent)
@lru_cache(None)
def read(name):return [json.loads(l) for l in open(name+'/raw.jsonl',encoding='utf8')]
def sel(name,**kw):return [r for r in read(name) if all(r[k]==v for k,v in kw.items())]
def gain(z,k,b):
    x,y=z['us'][str(k)],z['us'][str(b)]
    assert len(x)==len(y)
    return m(100*(1-i/j) for i,j in zip(x,y))
def gs(rows,k,b):return m(gain(z,k,b) for z in rows)
def vs(rows,k,b):return [gain(z,k,b) for z in rows]
