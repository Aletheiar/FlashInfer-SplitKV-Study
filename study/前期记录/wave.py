"""Register-limited wave quantization and warp-occupancy study for GQA Triton decode.
Run inside 复现实验/ on the target GPU. Never overwrite a prior output folder."""
import argparse, ctypes, csv, json, math, platform, random, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from statistics import median
import torch, triton
from bench import DT, SHAPES, SYNC, fi, inputs, reference
from extra import capture, err, merge, partial, partial_v2, timed
from model import automatic
from optimize import library

SEED = 1228
ROUNDS = 31
WARMUPS = 4
SKEW_CAPS = [4096, 3312, 2224, 2048, 1888, 1648, 1024, 512]
MAIN = ['4-4-4-4', '7-3-3-3', '10-2-2-2', '13-1-1-1']


def driver_occupancy(compiled, num_warps):
    cuda = ctypes.CDLL('libcuda.so.1')
    blocks = ctypes.c_int()
    rc = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(blocks), ctypes.c_void_p(compiled.function),
        num_warps * 32, compiled.metadata.shared)
    assert rc == 0, f'cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {rc}'
    return blocks.value


def probe_occupancy(sm_count):
    q, kv, args = inputs([13, 1, 1, 1])
    tasks = torch.tensor([(0, 0, 2048)], device='cuda', dtype=torch.int32)
    states = torch.empty((1, 32, 128), device='cuda')
    lse = torch.empty((1, 32), device='cuda')
    specs = [('v1_w4', partial, 32, 4),
             ('v2_w8', partial_v2, 8, 8),
             ('v2_w4', partial_v2, 8, 4),
             ('v2_w2', partial_v2, 8, 2)]
    out = {}
    for name, fn, heads, nw in specs:
        ck = fn[(1, heads)](q, kv, args[1], args[0], tasks, states, lse, num_warps=nw)
        b_sm = driver_occupancy(ck, nw)
        out[name] = dict(heads=heads, warps=nw, threads=nw * 32,
                         registers=ck.n_regs, spills=ck.n_spills,
                         shared=ck.metadata.shared, active_blocks_per_sm=b_sm,
                         wave_ctas=b_sm * sm_count)
    SYNC()
    return out


def build_pipeline(q, kv, pages, indptr, task_tuples, starts_list, fn, heads, nw):
    nt = len(task_tuples)
    blk = triton.next_power_of_2(max(b - a for a, b in zip(starts_list, starts_list[1:])))
    tt = torch.tensor(task_tuples, device='cuda', dtype=torch.int32)
    st_idx = torch.tensor(starts_list, device='cuda', dtype=torch.int32)
    s_buf = torch.empty((nt, 32, 128), device='cuda')
    l_buf = torch.empty((nt, 32), device='cuda')
    out = torch.empty_like(q)

    def run(_=0):
        fn[(nt, heads)](q, kv, pages, indptr, tt, s_buf, l_buf, num_warps=nw)
        merge[(len(q), 32)](s_buf, l_buf, st_idx, out, blk, num_warps=4)

    graph = capture(run)
    keep = (tt, st_idx, s_buf, l_buf, out, run)
    return graph, out, keep


def run_interleaved(graphs, outs, ref, rng):
    def verify_all():
        errors = {}
        for k, out in outs.items():
            out.fill_(float('nan'))
            graphs[k].replay()
            errors[k] = err(out, ref)
        SYNC()
        return errors

    before = verify_all()
    keys = list(graphs)
    times = {k: [] for k in keys}
    orders = []
    for i in range(WARMUPS + ROUNDS):
        rng.shuffle(keys)
        if i >= WARMUPS:
            orders.append(keys.copy())
        for k in keys:
            val = timed(graphs[k])
            if i >= WARMUPS:
                times[k].append(val)
    after = verify_all()
    assert before == after
    return times, orders, after


def measure_equal_16k(rng):
    torch.manual_seed(SEED)
    q, kv, args = inputs([16])
    ref = reference(q, kv, args)
    graphs, outs, meta, keep = {}, {}, {}, []
    for T in range(4, 21):
        base, rem = divmod(512, T)
        sizes = [(base + (1 if i < rem else 0)) * 32 for i in range(T)]
        assert sum(sizes) == 16384
        cur, tlist = 0, []
        for sz in sizes:
            tlist.append((0, cur, cur + sz))
            cur += sz
        for nw in (8, 4, 2):
            label = f'w{nw}_t{T}'
            g, out, kp = build_pipeline(q, kv, args[1], args[0], tlist, [0, T], partial_v2, 8, nw)
            graphs[label], outs[label] = g, out
            meta[label] = dict(warps=nw, tiles=T, ctas=8 * T, max_seg=max(sizes), min_seg=min(sizes))
            keep.append(kp)
    times, orders, errors = run_interleaved(graphs, outs, ref, rng)
    for k in meta:
        meta[k]['max_abs'] = errors[k]
    print('equal_16k done:', {f'w{nw}_t{t}': round(median(times[f'w{nw}_t{t}']), 2)
                              for t in (9, 10, 18, 19) for nw in (8, 4, 2)}, flush=True)
    return dict(study='equal_16k', total_tokens=16384, meta=meta, times_us=times, order=orders)


def measure_skew_scan(rng):
    torch.manual_seed(SEED + 1)
    q, kv, args = inputs([13, 1, 1, 1])
    lengths = [13 * 1024, 1024, 1024, 1024]
    ref = reference(q, kv, args)
    lib_fn, lib_out, auto, info = library(q, kv, args)
    assert automatic(lengths) == (auto, info[0]) and auto == 2224
    graphs, outs, meta, keep = {'fa2_2224': capture(lambda _: lib_fn())}, {'fa2_2224': lib_out}, {}, []
    meta['fa2_2224'] = dict(kernel='fa2', warps=0, cap=auto, tiles=info[0], ctas=info[0] * 8)
    for cap in SKEW_CAPS:
        tlist, starts = [], [0]
        for r, n in enumerate(lengths):
            tlist.extend((r, i, min(i + cap, n)) for i in range(0, n, cap))
            starts.append(len(tlist))
        tiles = len(tlist)
        for nw in (4, 2):
            label = f'w{nw}_{cap}'
            g, out, kp = build_pipeline(q, kv, args[1], args[0], tlist, starts, partial_v2, 8, nw)
            graphs[label], outs[label] = g, out
            meta[label] = dict(kernel=f'v2_w{nw}', warps=nw, cap=cap, tiles=tiles, ctas=tiles * 8)
            keep.append(kp)
    times, orders, errors = run_interleaved(graphs, outs, ref, rng)
    for k in meta:
        meta[k]['max_abs'] = errors[k]
    print('skew_scan done:', {k: round(median(v), 2) for k, v in times.items()}, flush=True)
    return dict(study='skew_13_1_1_1', lengths=lengths, meta=meta, times_us=times, order=orders)


def measure_main_shapes(rng):
    records = []
    for idx, key in enumerate(MAIN):
        torch.manual_seed(SEED + 10 + idx)
        q, kv, args = inputs(SHAPES[key])
        lengths = [x * 1024 for x in SHAPES[key]]
        ref = reference(q, kv, args)
        lib_fn, lib_out, auto, info = library(q, kv, args)
        assert automatic(lengths) == (auto, info[0])
        graphs, outs, meta, keep = {'fa2': capture(lambda _: lib_fn())}, {'fa2': lib_out}, {}, []
        meta['fa2'] = dict(cap=auto, tiles=info[0], ctas=info[0] * 8, warps=0)
        specs = [('v1_auto', partial, 32, 4, auto),
                 ('v2_w4_auto', partial_v2, 8, 4, auto),
                 ('v2_w2_auto', partial_v2, 8, 2, auto),
                 ('v2_w2_1024', partial_v2, 8, 2, 1024)]
        for label, fn, heads, nw, cap in specs:
            tlist, starts = [], [0]
            for r, n in enumerate(lengths):
                tlist.extend((r, i, min(i + cap, n)) for i in range(0, n, cap))
                starts.append(len(tlist))
            tiles = len(tlist)
            g, out, kp = build_pipeline(q, kv, args[1], args[0], tlist, starts, fn, heads, nw)
            graphs[label], outs[label] = g, out
            meta[label] = dict(cap=cap, tiles=tiles, ctas=tiles * heads, warps=nw)
            keep.append(kp)
        times, orders, errors = run_interleaved(graphs, outs, ref, rng)
        for k in meta:
            meta[k]['max_abs'] = errors[k]
        print('main', key, {k: round(median(v), 2) for k, v in times.items()}, flush=True)
        records.append(dict(shape=key, auto=auto, meta=meta, times_us=times, order=orders))
        del graphs, outs, keep
        torch.cuda.empty_cache()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    dest = ap.parse_args().out
    dest.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.cuda.get_device_properties(0)
    occ = probe_occupancy(dev.multi_processor_count)
    env = dict(gpu=dev.name, sm_count=dev.multi_processor_count,
               regs_per_sm=dev.regs_per_multiprocessor,
               max_threads_per_sm=dev.max_threads_per_multi_processor,
               shared_per_sm=dev.shared_memory_per_multiprocessor,
               L2_bytes=dev.L2_cache_size, torch=torch.__version__,
               flashinfer=fi.__version__, triton=triton.__version__,
               cuda=torch.version.cuda, python=platform.python_version(),
               seed=SEED, rounds=ROUNDS, warmups=WARMUPS, inner=16, replays=4)
    (dest / 'env.json').write_text(json.dumps(env, indent=2) + '\n')

    rng = random.Random(SEED)
    eq = measure_equal_16k(rng)
    torch.cuda.empty_cache()
    sk = measure_skew_scan(rng)
    torch.cuda.empty_cache()
    mn = measure_main_shapes(rng)

    payload = dict(occupancy=occ, equal_16k=eq, skew_scan=sk, main_shapes=mn)
    (dest / 'samples.json').write_text(json.dumps(payload, indent=1, allow_nan=False) + '\n')

    with (dest / 'summary.csv').open('w', newline='') as f:
        wr = csv.writer(f, lineterminator='\n')
        wr.writerow('study case label warps cap tiles ctas q1_us median_us q3_us kv_GBs max_abs'.split())

        def emit(study, case, meta, times):
            for label, vals in times.items():
                v = sorted(vals)
                m = meta[label]
                bw = 64 * 2**20 / (1000 * v[15])
                wr.writerow([study, case, label, m['warps'], m.get('cap', 0),
                             m['tiles'], m['ctas'], v[8], v[15], v[22], bw, m['max_abs']])

        emit('equal_16k', '1x16', eq['meta'], eq['times_us'])
        emit('skew_scan', '13-1-1-1', sk['meta'], sk['times_us'])
        for rec in mn:
            emit('main_shapes', rec['shape'], rec['meta'], rec['times_us'])


if __name__ == '__main__':
    main()
