"""Are stuck-on neurons the cause of the slow rate? Push them off and continue training.

Usage: python run_unstick.py SOURCE [SOURCE ...] [--t0 1e6] [--workers N] [--limit N]
    SOURCE is a results folder of run_wide.py (GD only), optionally with radii: results_F_gd_s0.1:0.5,0.9
    Results: results_U_<source>/parts/*.npz (one per run, so an interrupted job continues) and results_U_<source>/all.npz

A pair (point i, neuron j) is opposite when sign(v_j) y_i < 0, and stuck when its preactivation W_j.x_i + b_j is above
TAU times its scale |W_j||x_i| + |b_j|. From the network saved at step t0 of every completed run with fixed output
weights and a stuck pair:
    unstick: each neuron with a stuck pair gets the smallest change of (W_j, b_j) that puts its stuck preactivations at
             -DELTA times the scale, raises no other opposite preactivation above that, and lowers none on its own points;
    half:    the same change times 1/2, a control of the same direction that leaves the neurons stuck.
Both continue with plain GD to the last step of the original run, which is the third arm (no change): GD has no state
besides the weights. Margins are measured at the original checkpoints from t0 on, and at a few just after the change.
"""
import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import daqp
import numpy as np

import run_wide as R

TAU, DELTA = 1e-4, 1e-3
ARMS = {'unstick': 1., 'half': .5}


def opposite(theta, X, y, k, d):
    """(preactivations, scales, opposite mask), each n x k."""
    W, b, v = R.unpack(theta, k, d)
    return (X@W.T+b, np.linalg.norm(X, axis=1)[:, None]*np.linalg.norm(W, axis=1)+np.abs(b),
            np.sign(v)[None]*y[:, None] < 0)


def stuck_pairs(theta, X, y, k, d):
    pre, scale, opp = opposite(theta, X, y, k, d)
    return opp & (pre > TAU*scale)


def push(theta, X, y, k, d):
    """Change of theta (zero on v) that turns the stuck pairs off; see the module docstring."""
    pre, scale, opp = opposite(theta, X, y, k, d)
    stuck = opp & (pre > TAU*scale)
    Z = np.c_[X, np.ones(len(X))]
    delta = np.zeros_like(theta)
    for j in np.flatnonzero(stuck.any(0)):
        off = -DELTA*scale[:, j]
        o = opp[:, j]
        hi = np.where(o, np.where(stuck[:, j], off, np.maximum(pre[:, j], off))-pre[:, j], 1e30)
        lo = np.where(o, -1e30, 0.)
        nz = np.linalg.norm(Z, axis=1)
        u, _, flag, _ = daqp.solve(np.eye(d+1), np.zeros(d+1), np.ascontiguousarray(Z/nz[:, None]), hi/nz, lo/nz,
                                   np.zeros(len(Z), dtype=np.int32))
        chg = Z@u
        tol = 1e-5*scale[:, j].max()
        assert flag > 0 and np.all(chg <= hi+tol) and np.all(chg >= lo-tol), (j, flag)
        delta[j*d:(j+1)*d], delta[k*d+j] = u[:d], u[d]
    return delta


def measure(theta, X, y, k, d):
    m = np.array([R.margin_of(p, X, y, k, d)[0] if np.all(np.isfinite(p)) else np.nan for p in theta])
    s = np.array([stuck_pairs(p, X, y, k, d).sum() if np.all(np.isfinite(p)) else -1 for p in theta])
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources', nargs='+')
    ap.add_argument('--t0', type=float, default=1e6)
    ap.add_argument('--end', type=float, default=None, help='last step; default: that of the original run')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--limit', type=int, default=None, help='at most this many networks per source')
    args = ap.parse_args()
    kernel, _ = R.build_wide_kernel()
    tasks, outs = [], {}
    for src in args.sources:
        name, _, rad = src.partition(':')
        z = dict(np.load(R.ROOT/name/'trajectories.npz'))
        assert set(z['optimizer']) == {'gd'}, 'GD only: Adam has state that is not saved'
        C, k, d = z['checkpoints'], int(z['k']), int(z['d'])
        C = C[C <= (args.end or C[-1])]
        c0 = int(np.searchsorted(C, args.t0))
        tail = C[c0:]-C[c0]
        tau = np.unique(np.r_[tail, np.geomspace(1, max(tail[1], 2), 12).astype(np.int64)]).astype(np.int64)
        out = R.ROOT/('results_U_'+name.removeprefix('results_'))
        (out/'parts').mkdir(parents=True, exist_ok=True)
        ok = (z['status'] == 0) & (z['train_output'] == 0)
        if rad:
            ok &= np.isin(z['radius'], [float(q) for q in rad.split(',')])
        ids = [i for i in np.flatnonzero(ok) if stuck_pairs(z['params'][i, c0], z['X'][i], z['y'][i], k, d).any()][:args.limit]
        print(f'[U] {name}: {len(ids)} of {int(ok.sum())} networks have a stuck pair at step {C[c0]}', flush=True)
        outs[name] = (out, ids)
        for i in ids:
            th0, X, y = z['params'][i, c0], z['X'][i], z['y'][i]
            delta = push(th0, X, y, k, d)
            for arm, w in ARMS.items():
                part = out/'parts'/f'{i}_{arm}.npz'
                if not part.exists():
                    info = dict(run=i, arm=arm, radius=z['radius'][i], seed=z['seed'][i], t=C[c0]+tau, tau=tau,
                                change=np.linalg.norm(w*delta)/np.linalg.norm(th0[:k*d+k]),
                                margin_before=z['margins'][i, c0], t_orig=C[c0:], margin_orig=z['margins'][i, c0:len(C)],
                                stuck_orig=np.array([stuck_pairs(p, X, y, k, d).sum() for p in z['params'][i, c0:len(C)]]))
                    tasks.append((part, info, th0+w*delta, X, y, k, d, float(z['lr'][i]), tau))
    print(f'[U] {len(tasks)} runs to do', flush=True)
    mp = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=mp) as pool, ThreadPoolExecutor(args.workers) as ex:
        def one(t):
            part, info, th, X, y, k, d, lr, tau = t
            snaps, status, _ = R.run_one(kernel, th, X, y, k, d, lr, 0, 'gd', tau, filter_step=-1)
            m, s = pool.submit(measure, snaps, X, y, k, d).result()
            tmp = part.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, margin=m, stuck=s, status=status, theta_T=snaps[-1], **info)
            tmp.replace(part)
        for n, f in enumerate(as_completed([ex.submit(one, t) for t in tasks]), 1):
            f.result()
            if n % max(1, len(tasks)//20) == 0 or n == len(tasks):
                print(f'[U] {n}/{len(tasks)} runs', flush=True)
    for name, (out, ids) in outs.items():
        P = [dict(np.load(out/'parts'/f'{i}_{a}.npz')) for i in ids for a in ARMS]
        if P:
            np.savez_compressed(out/'all.npz', **{q: np.array([p[q] for p in P]) for q in P[0]})
    print('[U] done', flush=True)


if __name__ == '__main__':
    main()
