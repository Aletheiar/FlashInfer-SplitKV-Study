from pathlib import Path
import json,hashlib,random,platform,subprocess,sys
def launch(name,tests):
    p=Path(name);p.mkdir()
    src=Path('observe.cu')
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    exe=Path.home()/'.cache'/('fi_resident_'+sha(src)[:12])
    compile=['nvcc','-arch=sm_120','-O3',str(src),'-o',str(exe)]
    if not exe.exists():subprocess.run(compile,check=True)
    order=list(tests)
    random.Random(127289).shuffle(order)
    param=''.join(' '.join(map(str,t))+'\n' for t in order)
    (p/'inputs.txt').write_text(param)
    (p/'env.json').write_text(json.dumps(dict(os=platform.release(),python=platform.python_version(),compile=compile,argv=sys.argv,sha256={x.name:sha(x) for x in [src,*Path('.').glob('*.py')]},nvcc=subprocess.check_output(['nvcc','--version']).decode()),indent=2))
    with (p/'raw.jsonl').open('wb') as out,(p/'log.txt').open('wb') as err:
        subprocess.run([str(exe)],input=param.encode(),stdout=out,stderr=err,check=True)
    print((p/'log.txt').read_text())
    print(len((p/'raw.jsonl').read_text().splitlines()))
if __name__=='__main__':
    launch(sys.argv[1],[(n,128,s,1,1,0,0,80,5) for n in (56,72,94,108,138) for s in [0,20480,28672,40960,65536]])
