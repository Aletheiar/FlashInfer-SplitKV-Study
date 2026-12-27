"""Frozen workload definitions. No CUDA dependencies."""
import random

SHAPES = {'A': (2, 10, 2240, 88), 'B': (4, 16, 1536, 80),
          'C': (8, 16, 1664, 96), 'D': (4, 12, 2048, 92)}
KEYS = ('S256', 'S512', 'F256', 'F512')
LEVELS = {'calibration': (1, 32), 'test': (1, 8, 24, 32)}


def cases(stage):
    n = 6 if stage == 'calibration' else 8
    for group, (h, m, top, count) in SHAPES.items():
        for i in range(n):
            seed = (7400000 if stage == 'calibration' else 8500000) + 131*i + count
            rng = random.Random(seed)
            ls = ([rng.randint(top-96, top) for _ in range(m//h)] +
                  [rng.randint(33, 96) for _ in range((count-m)//h)])
            rng.shuffle(ls)
            yield group, seed, h, ls, top-128
