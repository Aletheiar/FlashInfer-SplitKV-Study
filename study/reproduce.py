"""Rebuild derived tables. --figures needs Matplotlib/NumPy and Windows fonts."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def run(folder,name):
    print('Running',folder,name,flush=True)
    subprocess.run([sys.executable,'-B',name],cwd=root/folder,check=True)
run('前期记录','audit.py')
run('实验','verify.py')
for f in ['audit.py','matched.py','edge_check.py']:
    run('交错实验',f)
run('资源实验','audit.py')
for name in ('check.py','analysis.py','proof.py','rescheck.py','oppcheck.py'):
    run('phase',name)
for name in ('audit.py','predict.py','discheck.py','revcheck.py','turncheck.py','finalcheck.py','baselines.py'):
    run('coupling',name)
run('residency','audit.py')
run('residency','independent.py')
if '--figures' in sys.argv:
    run('residency','plot.py')
    run('coupling','plot.py')
    run('phase','plotphase.py')
    run('实验','figures.py')
    run('交错实验','plot.py')
    run('资源实验','plot.py')
print('Offline checks passed. No GPU was used.')


