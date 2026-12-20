"""What breaks the fast rate of the two-neuron network? One property of the data is changed at a time.

Usage: python run_factors.py CASE [CASE ...] [--radii 0.5 0.9 1 1.1 2] [--runs 100] [--steps 1e9] [--workers N] [--out DIR]
       python run_factors.py list

Two neurons, output weights fixed at (+1, -1), GD with step size 0.05 on the mean exponential loss, the He initialisation
and the loss filter of run_wide.py (loss < 1/n at step 10,000; the first --runs seeds from 42 on that pass are kept).
gap = best - margin, where best is the largest possible margin of the dataset: half the distance of the two points (n = 2),
or r, the distance of the nearest points to x_1 = 0 (n > 2; for 'disk' this is the largest linear margin).
One file per case and radius, <out>/<case>_r<r>.npz; finished files are skipped, so an interrupted job continues.
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

import run_wide as R

K = 2
PM = np.array([1., -1.])


def two_points(a, b, d=1):
    X = np.zeros((2, d))
    X[:, 0] = a, -b
    return X, PM.copy()


def many_1d(s, r, n=20):
    u = np.random.default_rng(10**6+s).uniform(1.2, 3., (2, n//2-1))
    X = r*np.r_[1., u[0], -1., -u[1]]
    return X[:, None], np.repeat(PM, n//2)


def extra(q):
    return lambda s, r: (r*np.array([[1.], [-1.], [q]]), np.array([1., -1., 1.]))


CASES = {   # name: (description, data(seed, r))
    'sym1d': ('two points -r, r in 1D (the setting of the theory)', lambda s, r: two_points(r, r)),
    'asym1d': ('two points -0.8 r, 1.2 r in 1D', lambda s, r: two_points(1.2*r, .8*r)),
    'many1d': ('20 points in 1D, the nearest at -r, r, the others at 1.2 r to 3 r', many_1d),
    'sym5d': ('two points -r, r on one axis of R^5', lambda s, r: two_points(r, r, 5)),
    'two5d': ('two points in R^5, first coordinate -r, r, the others in the ball of radius 0.3 sqrt(5)',
              lambda s, r: R.disk_data(s, 2, 5, r, .3)),
    'disk': ('20 points in R^5, first coordinate -r or r, the others in the ball of radius 0.1 sqrt(5)',
             lambda s, r: R.disk_data(s, 20, 5, r, .1)),
    **{f'extra{q:g}': (f'points -r, r and {q:g} r in 1D', extra(q)) for q in (1.2, 1.5, 2., 3.)}}


def best_margin(X, r):
    return np.linalg.norm(X[0]-X[1])/2 if len(X) == 2 else r


def measure(a):
    P, X, y = a
    d = X.shape[1]
    f = np.array([y*R.forward(p, X, K, d) for p in P])
    return np.array([R.margin_of(p, X, y, K, d)[0] for p in P]), f.min(1), np.array([p@p for p in P])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='+', choices=['list', *CASES])
    ap.add_argument('--radii', type=float, nargs='+', default=[.5, .9, 1., 1.1, 2.])
    ap.add_argument('--runs', type=int, default=100)
    ap.add_argument('--steps', type=float, default=1e9)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=str(R.ROOT/'results_T'))
    args = ap.parse_args()
    if 'list' in args.cases:
        print('\n'.join(f'{k:9s} {v[0]}' for k, v in CASES.items()))
        return
    kernel, _ = R.build_wide_kernel()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    C = R.make_checkpoints(int(args.steps))
    probe = np.array([0, R.FILTER_STEP+1])
    with ThreadPoolExecutor(args.workers) as ex, \
            ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for case in args.cases:
            for r in args.radii:
                f = out/f'{case}_r{r:g}.npz'
                if f.exists():
                    continue
                t0 = time.perf_counter()
                make = CASES[case][1]

                def train(s, cps):
                    X, y = make(s, r)
                    return R.run_one(kernel, R.he_init(s, K, X.shape[1]), X, y, K, X.shape[1], .05, 0, 'gd', cps)
                seeds, tried = [], 0
                while len(seeds) < args.runs and tried < 20*args.runs:
                    block = range(42+tried, 42+tried+args.runs)
                    seeds += [s for s, q in zip(block, ex.map(lambda s: train(s, probe)[1], block)) if q == 0]
                    tried += args.runs
                tried = seeds[args.runs-1]-41 if len(seeds) >= args.runs else tried
                seeds = seeds[:args.runs]
                res = list(ex.map(lambda s: train(s, C), seeds))
                P, status = np.array([q[0] for q in res]), np.array([q[1] for q in res])
                D = [make(s, r) for s in seeds]
                M = list(pool.map(measure, [(p, *q) for p, q in zip(P, D)]))
                tmp = out/f'.{case}_r{r:g}.tmp.npz'
                np.savez_compressed(tmp, case=case, r=r, t=C, seed=seeds, tried=tried, status=status, params=P,
                                    X=np.array([q[0] for q in D]), y=np.array([q[1] for q in D]),
                                    best=np.array([best_margin(q[0], r) for q in D]), margin=np.array([m[0] for m in M]),
                                    min_score=np.array([m[1] for m in M]), norm2=np.array([m[2] for m in M]))
                tmp.replace(f)
                print(f'[T] {case} r={r:g}: {len(seeds)} of {tried} seeds pass, nonfinite {(status == 2).sum()}, '
                      f'{time.perf_counter()-t0:.0f}s', flush=True)
    print('[T] done', flush=True)


if __name__ == '__main__':
    main()
