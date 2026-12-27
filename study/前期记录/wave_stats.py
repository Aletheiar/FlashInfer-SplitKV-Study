"""Offline verification for register-limited wave quantization data (wave/).
Uses Python 3.10+ standard library only; no GPU, torch, or triton needed."""
import csv, json, math, random
from pathlib import Path

SEED = 1228
ROUNDS = 31
WARMUPS = 4
SKEW_CAPS = [4096, 3312, 2224, 2048, 1888, 1648, 1024, 512]
MAIN = ['4-4-4-4', '7-3-3-3', '10-2-2-2', '13-1-1-1']


def _check_shuffle(keys, saved_orders, rng):
    order = list(keys)
    rebuilt = []
    for i in range(WARMUPS + ROUNDS):
        rng.shuffle(order)
        if i >= WARMUPS:
            rebuilt.append(order.copy())
    assert saved_orders == rebuilt


def analyze(folder):
    folder = Path(folder)
    env = json.loads((folder / 'env.json').read_text(encoding='utf8'))
    assert [env[k] for k in ('sm_count', 'regs_per_sm', 'max_threads_per_sm',
                             'L2_bytes', 'seed', 'rounds', 'warmups', 'inner', 'replays')] == [
        36, 65536, 1536, 33554432, SEED, ROUNDS, WARMUPS, 16, 4]
    assert '5070 Laptop' in env['gpu']

    raw = json.loads((folder / 'samples.json').read_text(encoding='utf8'))
    occ = raw['occupancy']
    expected_occ = {
        'v1_w4': (32, 4, 56, 9, 324),
        'v2_w8': (8, 8, 165, 1, 36),
        'v2_w4': (8, 4, 200, 2, 72),
        'v2_w2': (8, 2, 254, 4, 144),
    }
    for name, (heads, nw, regs, b_sm, wave_ctas) in expected_occ.items():
        o = occ[name]
        assert (o['heads'], o['warps'], o['threads'], o['registers'], o['spills'],
                o['active_blocks_per_sm'], o['wave_ctas']) == (
            heads, nw, nw * 32, regs, 0, b_sm, wave_ctas)
        # Verify hardware register allocation granularity (256 regs per warp).
        warp_regs = ((32 * regs + 255) // 256) * 256
        cta_regs = nw * warp_regs
        reg_limit = env['regs_per_sm'] // cta_regs
        thr_limit = env['max_threads_per_sm'] // (nw * 32)
        shm_limit = env['shared_per_sm'] // max(1, o['shared'])
        assert min(reg_limit, thr_limit, shm_limit) == b_sm

    rng = random.Random(SEED)
    rebuilt_csv = []

    def check_block(study, case, meta, times, orders, expected_keys):
        assert list(times) == expected_keys == list(meta)
        _check_shuffle(expected_keys, orders, rng)
        stats_map = {}
        for k in expected_keys:
            vals = times[k]
            assert len(vals) == ROUNDS and all(math.isfinite(x) and x > 0 for x in vals)
            v = sorted(vals)
            m = meta[k]
            assert 0 <= m['max_abs'] < 0.002
            bw = 64 * 2**20 / (1000 * v[15])
            rebuilt_csv.append([study, case, k, m['warps'], m.get('cap', 0),
                                m['tiles'], m['ctas'], v[8], v[15], v[22], bw, m['max_abs']])
            stats_map[k] = (v[8], v[15], v[22], bw, m['max_abs'], m['tiles'], m['ctas'])
        return stats_map

    eq = raw['equal_16k']
    eq_keys = [f'w{nw}_t{T}' for T in range(4, 21) for nw in (8, 4, 2)]
    for T in range(4, 21):
        base, rem = divmod(512, T)
        sizes = [(base + (1 if i < rem else 0)) * 32 for i in range(T)]
        for nw in (8, 4, 2):
            m = eq['meta'][f'w{nw}_t{T}']
            assert (m['tiles'], m['ctas'], m['max_seg'], m['min_seg']) == (T, 8 * T, max(sizes), min(sizes))
    eq_stats = check_block('equal_16k', '1x16', eq['meta'], eq['times_us'], eq['order'], eq_keys)

    sk = raw['skew_scan']
    sk_keys = ['fa2_2224'] + [f'w{nw}_{c}' for c in SKEW_CAPS for nw in (4, 2)]
    sk_stats = check_block('skew_scan', '13-1-1-1', sk['meta'], sk['times_us'], sk['order'], sk_keys)

    mn_stats = {}
    assert [r['shape'] for r in raw['main_shapes']] == MAIN
    mn_keys = ['fa2', 'v1_auto', 'v2_w4_auto', 'v2_w2_auto', 'v2_w2_1024']
    for rec in raw['main_shapes']:
        mn_stats[rec['shape']] = check_block('main_shapes', rec['shape'], rec['meta'],
                                             rec['times_us'], rec['order'], mn_keys)
        # Verify v2_w2_auto beats v1_auto in every single round across all 4 shapes.
        assert all(b < a for a, b in zip(rec['times_us']['v1_auto'], rec['times_us']['v2_w2_auto']))

    with (folder / 'summary.csv').open(newline='', encoding='utf8') as f:
        head, *rows = list(csv.reader(f))
    assert len(rows) == len(rebuilt_csv) == 88
    assert rows == [list(map(str, r)) for r in rebuilt_csv]

    # Check sawtooth wave cliffs match driver-reported capacities (36, 72, 108, 144 CTAs).
    assert eq_stats['w8_t5'][1] - eq_stats['w8_t4'][1] > 300
    assert eq_stats['w8_t10'][1] - eq_stats['w8_t9'][1] > 150
    assert eq_stats['w8_t14'][1] - eq_stats['w8_t13'][1] > 100
    assert eq_stats['w8_t19'][1] - eq_stats['w8_t18'][1] > 80
    assert eq_stats['w4_t10'][1] - eq_stats['w4_t9'][1] > 150
    assert eq_stats['w4_t14'][1] < eq_stats['w4_t13'][1]
    assert eq_stats['w4_t19'][1] - eq_stats['w4_t18'][1] > 70
    assert abs(eq_stats['w2_t10'][1] - eq_stats['w2_t9'][1]) < 10
    assert eq_stats['w2_t19'][1] - eq_stats['w2_t18'][1] > 50

    max_err = max(r[-1] for r in rebuilt_csv)
    print(f'{folder.name} OK: {len(rows)} conditions x {ROUNDS} rounds, max abs {max_err}')
    return dict(occ=occ, equal=eq_stats, skew=sk_stats, main=mn_stats,
                count=len(rows), max_err=max_err)


if __name__ == '__main__':
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'wave'
    d = analyze(target)
    eq, sk, mn = d['equal'], d['skew'], d['main']
    print('equal_16k jumps (us): w4 9->10 =', round(eq['w4_t10'][1] - eq['w4_t9'][1], 2),
          'w4 18->19 =', round(eq['w4_t19'][1] - eq['w4_t18'][1], 2),
          'w2 18->19 =', round(eq['w2_t19'][1] - eq['w2_t18'][1], 2))
    print('skew 13/1/1/1 w2 2224 vs 2048:', round(sk['w2_2224'][1], 2), round(sk['w2_2048'][1], 2),
          '1024:', round(sk['w2_1024'][1], 2), 'fa2:', round(sk['fa2_2224'][1], 2))
    gains = [100 * (1 - mn[k]['v2_w2_auto'][1] / mn[k]['v1_auto'][1]) for k in MAIN]
    bws = [mn[k]['v2_w2_1024'][3] for k in MAIN]
    ratios = [100 * mn[k]['fa2'][1] / mn[k]['v2_w2_1024'][1] for k in MAIN]
    print('main w2_auto gain vs v1 (%):', [round(x, 2) for x in gains])
    print('main w2_1024 GB/s:', [round(x, 2) for x in bws], 'fa2/w2_1024 (%):', [round(x, 2) for x in ratios])
