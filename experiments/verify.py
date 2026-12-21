"""Offline checks for benchmark data, report and presentation. No GPU needed."""
import json,csv,statistics,math,sys
from pathlib import Path
from model import automatic
if not __debug__:raise RuntimeError("Run without -O to enable validation")
for folder in sys.argv[1:] or ['results','repeat']:
    d=Path(folder)
    if (d/'correctness.json').exists():
        from evidence import optimization
        optimization(d.resolve())
        continue
    if "method" in (d/"summary.csv").read_text().splitlines()[0]:
        from evidence import validate_extra
        validate_extra(folder)
        continue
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

from decimal import Decimal, ROUND_HALF_UP
import zipfile, xml.etree.ElementTree as ET
from evidence import ROOT, MAIN, PEAK, bandwidth, evidence, sizes, validate_extra
from model import allocate

def check_tex(tex, d):
    def must(*terms):
        for term in terms:
            assert term in tex, term
    def k(s):return s.replace('-','/').replace('x',r'$\times$')
    def cell(x):return f'{x:.2f}' if isinstance(x,float) else str(x)
    def table(tag,cols,rows):
        for row in rows:
            assert len(row)==len(cols)
            must(' & '.join(map(cell,row))+r'\\')
    table('PLANNER',['四条请求（K）','复算上限（页）','记录上限（位置）','实际段数'],[(k(x),n//16,f'{n:,}',t) for x,*_,n,t in d['main']])
    table('MAIN',['组合（K）','关闭','自动','首测加速比','复测加速比','有效带宽','峰值占比'],[(k(x),a,b,c,e,f'{f:.1f}',f'{g:.1f}\\%') for x,a,b,c,e,f,g,*_ in d['main']])
    table('FIXED',['段长上限','段数','首测','首测区间','复测','复测区间'],[(f'{n:,}',m,a,f'{l:.2f}--{h:.2f}',b,f'{p:.2f}--{q:.2f}') for n,m,a,l,h,b,p,q,_ in d['fixed']])
    table('CACHE',[r'条数$\times$长度（K）','MiB',r'关闭（$\mu$s）',r'自动（$\mu$s）','加速比','GB/s','峰值占比'],[(k(x),n,a,b,g,f'{bw:,.1f}',f'{pct:.1f}\\%') for x,n,a,b,g,bw,pct in d['cache'][4:]])
    table('ROTATE',['组合（K）','地址','关闭','自动','加速比','关闭带宽','自动带宽'],[(k(x),('固定' if mode=='fixed' else '轮换'),a,b,c,f'{u:,.1f}',f'{v:,.1f}') for x,mode,a,b,c,u,v in d['rotate']])
    table('CUSTOM',['组合（K）','分段计算','合并','合并占比','两阶段连跑','库自动模式'],[(k(x),a,b,f'{c:.2f}\\%',e,f) for x,a,b,c,e,f,*_ in d['custom']])
    table('PLAN',['元数据','线程 CPU','调用墙钟','尾部同步','总耗时','总耗时区间'],[(('GPU' if x=='device' else 'CPU'),*[f'{v:.3f}' for v in [a,b,c,g]],f'{l:.3f}--{h:.3f}') for x,a,b,c,g,l,h in d['plan']])
    for key in MAIN:
        end,q=allocate([n//1024 for n in sizes(key)],4)
        must(' & '.join([k(key),*[str(sum(n for _,n in row)) for row in q],str(end)])+r'\\')
    m=d['main']
    a,b=d['cut_range']
    l,h=d['big_range']
    x,y=d['chart']
    r=d['rotate']
    t=d['custom']
    p=d['plan']
    first,second=[Decimal(str(v)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP) for v in d['initial_plans']]
    def scientific(v):
        value,exp=f'{v:.2e}'.split('e')
        return value+r'\times10^{'+str(int(exp))+'}'
    must(f"从 {m[0][1]:.2f} 增到 {m[-1][1]:.2f}",f"{min(v[2] for v in m):.2f} 至 {max(v[2] for v in m):.2f}",
         f"耗时缩短 {d['percent']:.1f}\\%",f"峰值的 {m[-1][6]:.1f}\\%",f"只差 {d['delta'][1]:.2f}",
         f"强度为 {d['intensity']:g} FLOP/B",f"{PEAK} GB/s",f"{PEAK*d['intensity']/1000:.3f} TFLOP/s",
         f"{d['floor_us']:.2f} 微秒",f"降至 {bandwidth(MAIN[-1],m[-1][1]):.1f} GB/s",
         f"节约 {d['saved']:.2f} 微秒",f"{max(x[0][1],y[0][1]):.2f} 至 {min(x[0][2],y[0][2]):.2f}",
         f"{a:.1f} 至 {b:.1f} GB/s",f"{l:.1f} 至 {h:.1f} GB/s",f"{l*100/PEAK:.1f}\\% 至 {h*100/PEAK:.1f}\\%",
         f"首测多用 {d['delta'][0]:.2f} 微秒，复测多用 {d['delta'][1]:.2f}",
         f"{d['cache'][5][4]:.2f} 倍的表观加速",f"从 {r[0][3]:.2f} 增至 {r[1][3]:.2f}",
         f"回落至 {r[1][-1]:.1f}",f"从 {r[0][4]:.2f} 降到 {r[1][4]:.2f}",f"仍有 {r[-1][4]:.2f} 倍",
         scientific(d['original_error']),scientific(max(v[-1] for v in t)),
         f"{min(v[3] for v in t):.2f}\\% 至 {max(v[3] for v in t):.2f}\\%",
         f"{t[-1][1]:.2f} 微秒，合并只用 {t[-1][2]:.2f}",f"{t[-1][6]:.1f} GB/s，库达到 {t[-1][7]:.1f}",
         f"{first} 和 {second}",f"{p[0][2]:.3f} 降至 {p[1][2]:.3f}",f"{d['model_us']:.3f} 微秒",
         f"加速比为 {m[-1][3]:.2f}，复测为 {m[-1][4]:.2f}，轮换地址后仍为 {r[-1][4]:.2f}")
    env=json.loads((ROOT/'extra/env.json').read_text())
    must(f"{env['L2_bytes']:,} 字节",env['gpu'].removeprefix('NVIDIA GeForce '),env['torch'],env['flashinfer'],env['triton'],env['python'])
    plans=json.loads((ROOT/'extra/samples.json').read_text())[-1]['plans']
    assert all(sorted(row[2] for row in plans[k])[75]>40 for k in ['host','device'])
    import re
    assert list(map(int,re.findall(r'\\captext\{表 (\d+)\\quad',tex)))==list(range(1,11))
    opt=d['optimization']
    v=opt['pairs'][-1]
    u=opt['pairs'][0]
    scan=opt['scan']
    for row in opt['pairs']:
        must(' & '.join([k(row[0]),*[f'{n:.2f}' for n in row[1:4]],*[f'{n:.1f}' for n in row[4:7]],f'{row[-1]}/31'])+r'\\')
    for cap,n,partial,merge,pc,total,q1,q3 in scan:
        must(' & '.join([f'{cap:,}',str(n),f'{partial:.2f}',f'{merge:.2f}',f'{pc:.2f}\\%',f'{total:.2f}',f'{q1:.2f}--{q3:.2f}'])+r'\\')
    assert all(x==opt['registers'][0] for x in opt['registers'])
    assert sum(row[7]>0 for row in opt['pairs'])==2
    assert max(u[8],u[10])<=min(u[9],u[11])
    assert max(z[6] for z in scan[-2:])<=min(z[7] for z in scan[-2:])
    must(scientific(opt['fp_error']),scientific(opt['pair_error']),
         f"从 {opt['registers'][0][0]} 增至 {opt['registers'][0][1]}",
         f"{d['roofs'][0]:.2f}--{d['roofs'][1]:.2f} TFLOP/s",f"{d['ridge'][0]:.1f}--{d['ridge'][1]:.1f} FLOP/B",
         f"中位耗时下降 {v[7]:.2f}\\%",f"中位耗时上升 {-u[7]:.2f}\\%",
         f"{v[8]:.2f}--{v[9]:.2f} 移到 {v[10]:.2f}--{v[11]:.2f}",
         f"合并增加 {opt['growth']:.2f} 微秒",f"{scan[0][4]:.2f}\\% 升至 {scan[-1][4]:.2f}\\%",
         f"中位数相差 {scan[-1][5]-scan[-2][5]:.2f} 微秒",
         '4,608 个 CUDA 核心','1,425--2,347 MHz','python optimize.py --out rerun_opt')
    print('Report OK: tables 1-10, IQR, planning, errors, roofline, paging, GQA and reduction')

def check_ppt(ppt,md,d):
    def read(xml):
        return [n.text for n in ET.fromstring(xml).iter() if n.tag.endswith('}t') and n.text]
    with zipfile.ZipFile(ppt) as z:
        assert len([p for p in z.namelist() if p.startswith('ppt/slides/slide') and p.endswith('.xml')])==6
        sections=md.split('\n## ')[1:]
        assert len(sections)==6
        slides=[read(z.read(f'ppt/slides/slide{i}.xml')) for i in range(1,7)]
        for i in range(1,7):
            note=read(z.read(f'ppt/notesSlides/notesSlide{i}.xml'))
            lines=note[1:note.index('Sources')]
            head,*body=sections[i-1].strip().split('\n\n')
            stamp,cue=lines[0].split('　',1)
            assert head.endswith(stamp) and body==['> '+cue]+lines[1:],i
        # The updated deck has its own experimental comparison on the final slide.
        # The fallback supports the older deck with the planner on slide 4.
        if '四头共读' in slides[5]:
            notes=[read(z.read(f'ppt/notesSlides/notesSlide{i}.xml')) for i in range(1,7)]
            design,results,scan,variants=[' '.join(page) for page in slides[2:6]]
            assert '论文图 6' in ' '.join(slides[1]) and '防止指数上溢' in ' '.join(notes[1])
            assert '附录 G.3' in design and '图 8' in design
            for key,*_,cap,n in d['main']:
                lengths=key.split('-')
                assert ' '.join([x+'K' for x in lengths]+['16K']) in design
                assert sum(map(int,lengths))==16
                assert f"{key.replace('-', ' / ')} {cap:,} {n}" in notes[4]
            for mode,n,a,b,l,h in d['anchors']:
                title={'off':'关闭切分','auto':f"自动 {d['main'][-1][7]:,}"}.get(mode)
                title=title or f"{int(mode):,}"
                assert f"{title} {n} {a:.2f} {b:.2f} {l:.2f}–{h:.2f}" in scan
            assert f"{d['delta'][1]:.2f} 微秒" in scan and f"{d['rotate'][-1][4]:.2f} 倍" in scan
            assert f"{d['saved']:.0f} 微秒" in ' '.join(notes[4])
            a,b=d['main'][0],d['main'][-1]
            gains=[row[1]-row[2] for row in d['main']]
            assert all(x<y for x,y in zip(gains,gains[1:]))
            for label in [f"{d['percent']:.1f}%",f"{b[1]:.2f} 降至 {b[2]:.2f}",f"{d['equal_saved']:.2f} 微秒",
                          f"{d['saved']:.2f} 微秒",f"约为 {b[1]-a[1]:.0f} 微秒",f"约为 {b[2]-a[2]:.0f} 微秒"]:
                assert label in results,label
            l,h=d['cut_range']
            for label in [f"{l:.0f}–{h:.0f} GB/s",f"{l*100/PEAK:.0f}% 至 {h*100/PEAK:.0f}%"]:
                assert label in ' '.join(notes[3]),label
            pairs=d['optimization']['pairs']
            for key,v1,v2,lib,*_ in pairs:
                assert f"{key.replace('-', ' / ')} {v1:.2f} {v2:.2f}" in variants and min(v1,v2)>lib
            for v in [f"下降 {pairs[-1][7]:.2f}%",f"上升 {-pairs[0][7]:.2f}%",f"有 {pairs[-1][-1]} 轮更快"]:
                assert v in variants,v
        else:
            for key,*_,cap,n in d['main']:
                assert ' '.join([key.replace('-',' / '),f'{cap:,}',str(n)]) in ' '.join(slides[3])
            for mode,n,a,b,l,h in d['anchors']:
                title={'off':'关闭切分','auto':f"自动 {d['main'][-1][7]:,}"}.get(mode)
                title=title or f"{int(mode):,}"
                assert f"{title} {n} {a:.2f} {b:.2f} {l:.2f}–{h:.2f}" in ' '.join(slides[5])
            pairs=d['optimization']['pairs']
            for value in [f"{d['rotate'][-1][4]:.2f} 倍",f"下降 {pairs[-1][7]:.2f}%",f"上升 {-pairs[0][7]:.2f}%",f"{d['saved']:.0f} 微秒"]:
                assert value in ''.join(slides[5]),value
            assert '防止指数上溢' in ''.join(slides[2])
            assert f"{d['equal_saved']:.2f} 微秒" in ''.join(slides[4])
            assert f"{d['saved']:.2f} 微秒" in ''.join(slides[4])
            assert f"{d['delta'][1]:.2f} 微秒" in ''.join(slides[5])
            l,h=d['cut_range']
            for label in [f"{d['percent']:.1f}%",f"{l:.0f}–{h:.0f} GB/s",f"{l*100/PEAK:.0f}% 至 {h*100/PEAK:.0f}%",
                          f"{d['main'][-1][1]:.2f} 降至 {d['main'][-1][2]:.2f}"]:
                assert label in ''.join(slides[4]),label
        charts=[ET.fromstring(z.read(k)) for k in z.namelist() if '/charts/chart' in k and k.endswith('.xml')]
        def nums(s,name):
            return [float(v.text) for v in s.find('.//{*}'+name).findall('.//{*}pt/{*}v')]
        cover,main=sorted(charts,key=lambda c:len(c.findall('.//{*}ser')))
        assert nums(cover,'val')==[v//1024 for v in sizes(MAIN[-1])]
        assert all(e.get('val')=='1' for e in main.findall('.//{*}showVal')) and main.findall('.//{*}showVal')
        series=main.findall('.//{*}ser')
        assert len(series)==2
        for s,data in zip(series,d['chart']):
            for kind,index in [('val',0),('minus',1),('plus',2)]:
                values=nums(s,kind)
                assert len(values)==4
                for value,row in zip(values,data):
                    expected=abs(row[index]-row[0]) if index else row[0]
                    assert abs(value-expected)<1e-7,(kind,value,expected)
    print('PPT OK: 6 speaker notes, planning and fixed tables, both charts and all IQR endpoints')

if not sys.argv[1:]:
    d=evidence()
    assert d==json.loads((ROOT/'evidence.json').read_text())
    base=ROOT.parent
    public=(base/'report/report.tex').is_file()
    src=base/('report/report.tex' if public else '源文件/report.tex')
    if src.is_file():
        check_tex(src.read_text('utf8'),d)
        if public:
            ppt=base/'docs/slides.pptx'
        else:
            files=[p for p in base.glob('*Split-KV*.pptx') if p.is_file() and not p.name.startswith('~$')]
            assert len(files)==1,'Expected one presentation, ignoring Office lock files'
            ppt=files[0]
        check_ppt(ppt,(base/('speech.md' if public else '四分钟演讲稿.md')).read_text('utf8'),d)

        if public:
            web=(base/'docs/index.html').read_text('utf8')
            script=json.JSONDecoder().raw_decode(web.split(',talk=')[1])[0]
            parts=(base/'speech.md').read_text('utf8').split('\n## ')[1:]
            assert len(script)==len(parts)==6
            for row,section in zip(script,parts):
                head,*body=section.strip().split('\n\n')
                assert head.endswith(row['title']+'　'+row['time'])
                assert body==['> '+row['cue']]+row['speech'].splitlines()
            pairs=d['optimization']['pairs']
            for file in [web,(base/'README.md').read_text('utf8')]:
                for value in [f"{d['percent']:.1f}%",f"{pairs[-1][7]:.2f}%",f"{-pairs[0][7]:.2f}%",
                              f"{pairs[-1][1]:.2f}",f"{pairs[-1][2]:.2f}",f"{d['rotate'][-1][4]:.2f}"]:
                    assert value in file,value
            data=json.JSONDecoder().raw_decode(web.split(',data=',1)[1])[0]
            for folder,idx in [('results',0),('repeat',1)]:
                with (ROOT/folder/'summary.csv').open() as fh:
                    for row in csv.DictReader(fh):
                        key,mode=row['shape'],row['mode']
                        if key in data and mode in data[key]:
                            assert data[key][mode][idx]==float(row['median_us'])
            print('Website OK: rehearsal script and benchmark medians')
