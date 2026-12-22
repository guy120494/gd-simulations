"""Runs at r >= 1 that count as fast (analyze.is_fast), for the paper's appendix: how far the gap falls in each of the
last two decades, and the shape of the fall.

Shape, over the checkpoints from t = 1e7 to 1e9:
  single drop   one interval between consecutive checkpoints holds at least half of the total fall
  acceleration  otherwise, and the gap falls more in the last decade than in the one before
  steady        otherwise
A gap of order 1/t falls by a full decade in each of the two decades.

    python late_fast_runs.py --w-dir results_compact      # width runs (compact files, gap not divided by r)
    python late_fast_runs.py --t-dir results_T            # data-change runs (raw files of run_factors.py)
"""
import argparse
import re
from pathlib import Path

import numpy as np

import analyze as A

SINGLE = .5


def shape(t, g):
    j7, j8 = int(np.searchsorted(t, t[-1]//100)), int(np.searchsorted(t, t[-1]//10))
    lg = np.log10(np.maximum(g, A.FLOOR))
    d1, d2 = lg[j7]-lg[j8], lg[j8]-lg[-1]
    biggest = np.max(-np.diff(lg[j7:]))/(lg[j7]-lg[-1])
    kind = 'single drop' if biggest >= SINGLE else 'acceleration' if d2 > d1 else 'steady'
    return d1, d2, biggest, kind


def width_runs(folder):
    for f in sorted(Path(folder).glob('results_W_k*_gd.npz')):
        d = np.load(f)
        t, k = d['checkpoints'], f.stem.split('_')[2]
        for r in sorted(set(d['radius'].tolist())):
            if r < 1:
                continue
            for m, mode in enumerate(('fixed', 'trainable')):
                sel = (d['radius'] == r) & (d['train_output'] == m)
                g = d['gap'][sel]/r
                fast = A.is_fast(g, t) & (g[:, -1] > -A.FLOOR)
                for gi in g[fast]:
                    yield ('width', f'{k} {mode}', r, *shape(t, gi))


def data_runs(folder):
    for f in sorted(Path(folder).glob('*.npz')):
        m = re.fullmatch(r'(.+)_r([0-9.]+)', f.stem)
        if not (m and m[1] in A.T_CASES) or float(m[2]) < 1:
            continue
        d = np.load(f)
        t, best = d['t'], d['best']
        g = (best[:, None]-d['margin'])/best[:, None]
        fast = A.is_fast(g, t) & (g[:, -1] > -A.FLOOR)
        for gi in g[fast]:
            yield ('data', m[1], float(m[2]), *shape(t, gi))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--w-dir')
    ap.add_argument('--t-dir')
    a = ap.parse_args()
    rows = [*(width_runs(a.w_dir) if a.w_dir else []), *(data_runs(a.t_dir) if a.t_dir else [])]
    print(f'{"experiment":10} {"configuration":16} {"r":>5} {"1e7-1e8":>8} {"1e8-1e9":>8} {"largest":>8}  shape')
    for e, c, r, d1, d2, big, kind in rows:
        print(f'{e:10} {c:16} {r:5g} {d1:8.2f} {d2:8.2f} {big:8.2f}  {kind}')
    kinds = [row[-1] for row in rows]
    print(f'\n{len(rows)} runs: ' + ', '.join(f'{kinds.count(k)} {k}' for k in ('single drop', 'acceleration', 'steady')))
    if rows:
        print(f'smaller of the two decade drops: at most {max(min(row[3], row[4]) for row in rows):.2f}')


if __name__ == '__main__':
    main()
