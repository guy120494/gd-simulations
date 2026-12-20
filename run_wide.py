"""Run F: run E's rate experiment for a wide network on high-dimensional disk data.

Usage (from this directory):
    python run_wide.py test                                  # self-tests only
    python run_wide.py F --radii 0.5 1 2 --optimizer gd      # the run (default k=10, d=5, n=20, 1e9 steps)
    python run_wide.py F --radii 0.5 1 2 --spread 0.3        # other coordinates in the ball of radius 0.3*sqrt(d)

Model: f(x) = sum_j v_j ReLU(W_j . x + b_j), k neurons, x in R^d, mean exponential loss, full-batch training in float64
(compiled kernel wide_kernel.cpp). Output weights fixed at v = (+1,...,+1,-1,...,-1) (mode 0) or trained (mode 1).
Data: the disk dataset of wide_network_experiments/disk_dataset.py (n points, half per class, first coordinate +-1, the
other d-1 coordinates uniform in the ball of radius sqrt(d)) with the first coordinate moved to +-r and the other
coordinates multiplied by --spread s (ball of radius s*sqrt(d); s = 1 is the original dataset). The hyperplane
x_1 = 0 separates the classes with margin r; gap = r - margin, where margin is the exact distance from the nearest data
point to the zero set {f = 0} (0 if a point is misclassified).
Initialisation and data per seed as in wide_network_experiments/experiment_disks.py: data from seed s, He weights
W ~ N(0, 2/d) and b = 0 from default_rng(s+1). Runs whose loss is not below 1/n at step 10,000 are stopped (status 1);
for n = 2 this is run E's filter.
Training is saved to <out>/trained.npz as soon as it ends and margins to <out>/measured.npz every few minutes; the same
command run again continues from those files.
"""
import argparse
import csv
import ctypes
import json
import multiprocessing
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import daqp
import numpy as np
from scipy.optimize import lsq_linear

from run_experiment import ADAM, DECADES, FILTER_STEP, OPTIMIZERS, ROOT, compile_library, make_checkpoints
from wide_network_experiments.disk_dataset import create_disk_dataset

DEFAULT_SEEDS = list(range(42, 42+50))       # experiment_disks uses seed 42 + run index


# ----------------------------------------------------------------------------- data, model
def disk_data(seed, n, d, r, spread=1.):
    X, y = create_disk_dataset(n, d, seed=seed)
    X = X.copy()
    X[:, 0] *= r
    X[:, 1:] *= spread
    return X, y


def he_init(seed, k, d):
    rng = np.random.default_rng(seed+1)
    W = rng.standard_normal((k, d))*np.sqrt(2./d)
    v = np.concatenate([np.ones(k//2), -np.ones(k-k//2)])
    return np.concatenate([W.ravel(), np.zeros(k), v])


def unpack(theta, k, d):
    return theta[:k*d].reshape(k, d), theta[k*d:k*d+k], theta[k*d+k:]


def forward(theta, X, k, d):
    W, b, v = unpack(theta, k, d)
    return np.maximum(X@W.T+b, 0.)@v


def log_loss_grad(theta, X, y, k, d):
    """log of the mean exponential loss, and the gradient of the mean loss divided by the loss scale e^L (L = max_i -y_i f_i).
    Returns (log_loss, L, scaled gradient): true gradient = e^L * scaled gradient."""
    W, b, v = unpack(theta, k, d)
    pre = X@W.T+b
    act = np.maximum(pre, 0.)
    z = -y*(act@v)
    L = z.max()
    e = np.exp(z-L)
    n = len(y)
    c = -y*e/n
    dpre = c[:, None]*v[None, :]*(pre > 0)
    g = np.concatenate([(dpre.T@X).ravel(), dpre.sum(0), act.T@c])
    return L+np.log(e.mean()), L, g


def loss_grad(theta, X, y, k, d):
    lg, L, g = log_loss_grad(theta, X, y, k, d)
    return float(np.exp(lg)), g*np.exp(L)


# ----------------------------------------------------------------------------- exact distance to the zero set
QP_LOOPED = dict(   # x, G (10 x 5, row-major), h, a, c of a region on which quadprog never returned; see distance_test
    x=[0.5, 0.2613826691943015, 1.6961350547957146, -0.17425139553545058, -1.407182489295756],
    a=[6.184600576613841, -1.0650746226342214, -1.4039107739708565, 1.4861247335851384, 0.8848784832883336],
    c=-1.690327351690261,
    h=[0.6718196797574771, -1.6888220756702184, -2.2646515228404662, -0.006206868148505965, -3.102973343270694,
       -4.680135056128503, 0.4096140451722276, 2.061752600574426, 1.6841204835417551, 0.011196341399826637],
    G=[-0.18641790648020645, -0.0031795357963353282, 0.036697898021077036, 0.2958781417203666, -0.5240420383312396,
       4.833906596709759, 0.11649605438449624, 0.050630608729515705, -0.6930626335341511, -1.0553060633967704,
       5.541082477182253, 0.11908281532685651, 0.025334108077901703, -0.5681402852340176, -0.6469769091577967,
       -1.8919583964283713, 0.8162920631661097, 0.7153269066371757, -0.19771184673761757, -1.1901813451400938,
       6.498090016013145, 0.07433198709722903, -0.0029351947692570863, -0.25873149829721126, -0.09578409132332816,
       -8.1011366637403, 1.0101282123616853, 0.06594190956325993, -0.24467331639716108, 0.01474451837257607,
       -1.8907936852184277, -2.774967693232318, -1.004980937476124, -0.3245199832348449, -0.8245368504634892,
       -0.5787958242290552, -1.3781780516014936, 0.591359967735392, -0.055104128773383054, -0.38525055680861253,
       4.29264218018547, -0.24878255946811176, -0.6885838673336808, 1.2884128868475209, -0.3053028618517601,
       -1.7809478311745572, -0.8188668078348542, -1.3250205410025881, 2.593296299462133, -0.928047751811819])
QP_CRASHED = dict(  # G (10 x 5, row-major), h, a, c (x = 0) of a nearly empty region from run F on which scipy's NNLS crashes
    G=[0.9930603822493963, -0.05007452722501694, 0.030898804253371007, -0.024279933241275465, 0.09889068544299244,
       0.4529916397277241, 0.7691103190450338, -0.22703678899255186, -0.32617389082076326, 0.2129149615833287,
       0.9901226318586702, -0.0602815852619713, 0.03573912315798715, -0.029416442289635837, 0.11781635013224116,
       0.9961773497665868, -0.03701765247412905, 0.02327806300802776, -0.01789292025067975, 0.07347350818370693,
       0.9924206496768051, -0.05256782036024721, 0.03182941795256031, -0.025566983359523326,
       0.10330099647310263, -0.4222013106351949, -0.13673784291623925, 0.28890334530988876, -0.7891828038629654,
       0.3110854782343289, -0.1686230458828859, 0.002952846132133926, 0.37595231611830626, 0.8863852680376219,
       0.2110416113188403, 0.9903329455342836, 0.03499548517322041, -0.052312354866693576, 0.04951383006684487,
       -0.11325975087070128, 0.9930684987326235, 0.06312382917797084, -0.020238916330572166,
       0.01849442475749653, -0.09528211549654599, -0.9779228526250009, -0.09708832750363688, 0.0471288807075915,
       -0.028037180437523925, 0.1767301221996141],
    h=[-0.3901326116413523, 0.7760554363256489, -0.38734632447914574, -0.3932780606749839, -0.38945455267820167,
       -0.6027505223923647, 0.45975838998015145, 0.029185892110063796, 0.005953626391000232,
       -0.12249332052931294],
    a=[0.992091918849875, 0.04912769948517908, -0.03623222439562108, 0.03395951400507156, -0.10427881385953516],
    c=-0.01753320328774818)
EMPTY_RHO = 1e5


def polyhedron_distance(x, G, h, a=None, c=None, best=np.inf):
    """Euclidean distance from x to {z : G z <= h, a.z + c = 0} (equality optional). Returns inf if the set is empty or
    provably no closer than `best`.

    With u = z - x this is the QP min |u|^2/2 s.t. A u <= ub (last row an equality), constraints scaled to unit normals,
    solved by DAQP, a dual active-set solver. No answer is taken on trust, since other solvers fail silently on the
    degenerate regions met here (quadprog loops on QP_LOOPED; scipy's NNLS crashes on QP_CRASHED and can return a wrong
    point): a distance must satisfy the KKT conditions. If DAQP calls the set empty, multipliers l (l >= 0 on the
    inequalities) of the QP with slack, A u - t <= ub and cost + EMPTY_RHO t^2/2, bound the distance: any u in the set
    has |u| >= -ub.l/|A^T l|, whatever l is. The region is dropped if that reaches `best`. What is left goes to
    scipy's bounded least squares (BVLS) in the form of Lawson & Hanson, ch. 23; that point is checked too, and a distance
    that cannot be certified is logged."""
    d, m = len(x), len(h)
    gn = np.linalg.norm(G, axis=1)
    gn = np.where(gn > 0, gn, 1.)
    A, ub = G/gn[:, None], (h-G@x)/gn
    if a is not None:
        an = np.linalg.norm(a)
        A, ub = np.vstack([A, a/an]), np.r_[ub, -(a@x+c)/an]
    lb = np.full(len(ub), -1e30)
    lb[m:] = ub[m:]
    sense = np.zeros(len(ub), dtype=np.int32)
    sense[m:] = 5                                                                # equality
    u, _, flag, info = daqp.solve(np.eye(d), np.zeros(d), np.ascontiguousarray(A), ub.copy(), lb.copy(), sense)
    if flag > 0:
        lam = np.asarray(info['lam'])
        tol = 1e-7*(1+np.linalg.norm(u))
        if (np.all(A@u <= ub+tol) and np.all(A@u >= lb-tol) and np.linalg.norm(u+A.T@lam) <= tol
                and np.all(lam[:m] >= -1e-9*(1+np.abs(lam).max()))):
            act = lam != 0                                                       # exact point of the active face
            if act.any():
                w = np.linalg.lstsq(A[act], ub[act], rcond=None)[0]
                if np.all(A@w <= ub+1e-2*tol) and np.all(A@w >= lb-1e-2*tol) and np.linalg.norm(w-u) <= 10*tol:
                    u = w
            return float(np.linalg.norm(u))
    else:
        H = np.eye(d+1)
        H[d, d] = EMPTY_RHO
        slack = np.r_[-np.ones(m), np.zeros(len(ub)-m)]
        info = daqp.solve(H, np.zeros(d+1), np.ascontiguousarray(np.c_[A, slack]), ub.copy(), lb.copy(), sense.copy())[3]
        lam = np.array(info['lam'])
        lam[:m] = np.maximum(lam[:m], 0.)
        val = -(ub@lam)
        if val > 1e-12*(np.abs(ub)@np.abs(lam)) and val >= min(best, 1e6)*np.linalg.norm(A.T@lam):
            return np.inf
    E, f = -A, -ub
    if a is not None:
        E, f = np.vstack([E, A[-1]]), np.r_[f, ub[-1]]
    e = np.r_[np.zeros(d), 1.]
    M = np.vstack([E.T, f])
    lam = lsq_linear(M, e, bounds=(0, np.inf), method='bvls', tol=1e-14).x
    r = M@lam-e
    if not r[-1] < -1e-15:
        return np.inf
    u = -r[:-1]/r[-1]
    dist = float(np.linalg.norm(u))
    if np.min(E@u-f) < -1e-6*(1+np.linalg.norm(x)+dist):                         # not in the set: empty up to rounding
        return np.inf
    low = (f@lam)/max(np.linalg.norm(E.T@lam), 1e-300)                            # |u| >= low on the set
    if dist > 1e-9 and low < dist*(1-1e-5) and low < min(best, 100.):            # farther regions never set a margin
        print(f'[distance] not certified: {low:.6g} <= distance <= {dist:.6g}, best {best:.6g}', flush=True)
    return dist


def zero_set_distances(theta, X, k, d):
    """Exact distance from each row of X to {x : f(x) = 0}: by the kinks for d = 1, else by activation patterns."""
    return zero_set_distances_1d(theta, X, k) if d == 1 else zero_set_distances_enum(theta, X, k, d)


def zero_set_distances_1d(theta, X, k):
    """d = 1: f is linear between consecutive kinks -b_j/w_j, so the zero set is the union over the pieces of the
    zero of the piece, or the whole piece where f is identically 0. O(k log k) instead of 2^k patterns; tested
    against zero_set_distances_enum."""
    W, b, v = unpack(theta, k, 1)
    w = W[:, 0]
    nz = w != 0
    kinks = np.unique(-b[nz]/w[nz])
    lo, hi = np.r_[-np.inf, kinks], np.r_[kinks, np.inf]
    if len(kinks):
        probe = np.where(np.isfinite(lo) & np.isfinite(hi), (lo+hi)/2, np.where(np.isfinite(lo), lo+1, hi-1))
    else:
        probe = np.zeros(1)
    act = (np.outer(probe, w)+b) > 0                                            # neurons on, per piece
    a, c = act@(v*w), act@(v*b)                                                 # f = a x + c on the piece
    scale = act@(np.abs(v)*(np.abs(w)+np.abs(b)))+1e-300
    flat = np.abs(a) <= 1e-13*scale
    zero = flat & (np.abs(c) <= 1e-13*scale)
    x = X[:, 0]
    out = np.full(len(x), np.inf)
    for q in range(len(lo)):
        if zero[q]:
            dist = np.maximum(0., np.maximum(lo[q]-x, x-hi[q]))
        elif not flat[q]:
            z0 = -c[q]/a[q]
            tol = 1e-12*(1+abs(z0))
            if not lo[q]-tol <= z0 <= hi[q]+tol:
                continue
            dist = np.abs(x-z0)
        else:
            continue
        out = np.minimum(out, dist)
    return out


def zero_set_distances_enum(theta, X, k, d):
    """Exact distance from each row of X to {x : f(x) = 0}, for any d.

    f is linear on each activation region R_s = {x : W_j x + b_j >= 0 if s_j else <= 0}, f = a_s.x + c_s with
    a_s = W^T (v*s), c_s = b.(v*s). The zero set is the union over s of {a_s.x + c_s = 0} within R_s, together with the
    regions on which f is identically 0 (a_s = 0, c_s = 0; e.g. s = 0 where every neuron is off). For each point the
    patterns are visited in increasing order of the distance to their hyperplane, a lower bound, until it exceeds the
    best distance found."""
    W, b, v = unpack(theta, k, d)
    pats = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(bool)      # (2^k, k)
    vs = pats*v
    A = vs@W                                                                    # (2^k, d)
    C = vs@b
    anorm = np.linalg.norm(A, axis=1)
    scale = np.abs(vs)@(np.linalg.norm(W, axis=1)+np.abs(b))+1e-300
    flat = anorm <= 1e-13*scale                                                  # f constant on the region
    zero_region = flat & (np.abs(C) <= 1e-13*scale)
    signs = np.where(pats, -1., 1.)                                              # s_j=1: -(Wx+b) <= 0
    out = np.full(len(X), np.inf)
    for i, x in enumerate(X):
        best = np.inf
        for s in np.flatnonzero(zero_region):
            G = signs[s][:, None]*W
            best = min(best, polyhedron_distance(x, G, -signs[s]*b, best=best))
        lb = np.full(len(A), np.inf)
        nz = ~flat
        lb[nz] = np.abs(A[nz]@x+C[nz])/anorm[nz]
        for s in np.argsort(lb):
            if not lb[s] < best:
                break
            a, c = A[s], C[s]
            foot = x-(a@x+c)/(a@a)*a
            G = signs[s][:, None]*W
            h = -signs[s]*b
            if np.all(G@foot-h <= 1e-10*(np.abs(G)@np.abs(foot)+np.abs(h)+1.)):
                best = lb[s]                                  # foot of the perpendicular lies in the region
            else:
                best = min(best, polyhedron_distance(x, G, h, a, c, best))
        out[i] = best
    return out


def margin_of(theta, X, y, k, d):
    """(margin, distances): margin = min distance to the zero set, 0 if a point is on the wrong side or on it."""
    if not np.all(np.isfinite(theta)):
        return np.nan, np.full(len(X), np.nan)
    dist = zero_set_distances(theta, X, k, d)
    if np.any(y*forward(theta, X, k, d) <= 0):
        return 0., dist
    return float(dist.min()), dist


# ----------------------------------------------------------------------------- kernel
def build_wide_kernel():
    dll, cmd = compile_library('wide_kernel.cpp')
    kernel = dll.train_wide
    dptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    lptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    kernel.argtypes = [dptr, dptr, dptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_double, ctypes.c_int, ctypes.c_int, lptr, ctypes.c_int,
                       ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                       dptr, iptr, lptr]
    kernel.restype = None
    return kernel, cmd


def run_one(kernel, theta, X, y, k, d, lr, mode, opt, checkpoints, filter_step=FILTER_STEP, eps=ADAM['eps']):
    checkpoints = np.ascontiguousarray(checkpoints, dtype=np.int64)
    snaps = np.full((len(checkpoints), len(theta)), np.nan)
    status = np.zeros(1, dtype=np.int32)
    stop = np.zeros(1, dtype=np.int64)
    kernel(np.ascontiguousarray(theta, dtype=np.float64), np.ascontiguousarray(X, dtype=np.float64),
           np.ascontiguousarray(y, dtype=np.float64), len(y), d, k, lr, int(mode), OPTIMIZERS[opt],
           checkpoints, len(checkpoints), filter_step, 1./len(y), ADAM['beta1'], ADAM['beta2'], eps,
           snaps, status, stop)
    return snaps, int(status[0]), int(stop[0])


# ----------------------------------------------------------------------------- tests
def train_numpy(theta, X, y, k, d, lr, mode, opt, steps, eps=ADAM['eps']):
    theta = theta.copy()
    ntrain = len(theta) if mode else k*d+k
    m, s = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2 = ADAM['beta1'], ADAM['beta2']
    for t in range(1, steps+1):
        g = loss_grad(theta, X, y, k, d)[1]
        if opt == 'gd':
            upd = lr*g
        else:
            e = 0. if opt == 'adam0' else eps
            m = b1*m+(1-b1)*g
            s = b2*s+(1-b2)*g*g
            den = np.sqrt(s/(1-b2**t))+e
            upd = lr*(m/(1-b1**t))/np.where(den > 0, den, 1.)
        theta[:ntrain] -= upd[:ntrain]
    return theta


def self_test(kernel):
    import run_experiment as E
    rng = np.random.default_rng(112358)
    res = {}
    # gradient: finite differences
    worst = 0.
    for _ in range(10):
        k, d, n = 4, 3, 6
        th = rng.normal(size=k*(d+2))
        X, y = rng.normal(size=(n, d)), np.sign(rng.normal(size=n))
        g = loss_grad(th, X, y, k, d)[1]
        fd = np.array([(loss_grad(th+e, X, y, k, d)[0]-loss_grad(th-e, X, y, k, d)[0])/2e-6 for e in np.eye(len(th))*1e-6])
        worst = max(worst, float(np.max(abs(fd-g)/(1+abs(g)))))
    assert worst < 1e-6, worst
    res['wide_finite_difference_max_relative_error'] = worst
    # kernel vs numpy, every optimizer and mode
    worst = 0.
    k, d, n = 10, 5, 20
    for seed in (42, 43):
        X, y = disk_data(seed, n, d, .7)
        th = he_init(seed, k, d)
        for opt, steps in (('gd', 300), ('adam', 200), ('adam0', 200)):
            for mode in (0, 1):
                out, st, _ = run_one(kernel, th, X, y, k, d, .05, mode, opt, [0, steps], filter_step=-1)
                ref = train_numpy(th, X, y, k, d, .05, mode, opt, steps)
                err = float(np.max(abs(out[-1]-ref)/(1+abs(ref))))
                worst = max(worst, err)
                assert st == 0 and err < 1e-10, (opt, mode, err)
                if not mode:
                    assert np.array_equal(out[-1, -k:], th[-k:])
    res['wide_kernel_vs_numpy_max_relative_error'] = worst
    # adam0 vs the unscaled eps = 0 Adam of the kernel over 1e4 steps (no underflow yet)
    worst = 0.
    for seed in (42, 43):
        X, y = disk_data(seed, n, d, 1.)
        th = he_init(seed, k, d)
        for mode in (0, 1):
            a, sa, _ = run_one(kernel, th, X, y, k, d, .05, mode, 'adam0', [0, 10**4], filter_step=-1)
            b, sb, _ = run_one(kernel, th, X, y, k, d, .05, mode, 'adam', [0, 10**4], filter_step=-1, eps=0.)
            if sb == 0 and np.all(np.isfinite(b[-1])):
                worst = max(worst, float(np.max(abs(a[-1]-b[-1])/(1+abs(b[-1])))))
    assert worst < 1e-8, worst
    res['wide_adam0_vs_unscaled_1e4_max_relative_error'] = worst
    # k = 2, d = 1, data (-r,-1),(r,1): the wide kernel reproduces run E's kernel
    kE, _ = E.build_kernel()
    worst = 0.
    for r in (.5, 2.):
        for p in (E.he_inits(5)[3], E.box_inits(1)[0]):
            th = np.array([p[0], p[2], p[1], p[3], p[4], p[5]])
            X, y = np.array([[-r], [r]]), np.array([-1., 1.])
            for opt in ('gd', 'adam', 'adam0'):
                for mode in (0, 1):
                    a, _, _ = run_one(kernel, th, X, y, 2, 1, .05, mode, opt, [0, 10**4])
                    b, _, _ = E.run_one(kE, p, .05, mode, np.array([0, 10**4], dtype=np.int64), r=r, opt=opt)
                    bb = np.array([b[-1][0], b[-1][2], b[-1][1], b[-1][3], b[-1][4], b[-1][5]])
                    worst = max(worst, float(np.max(abs(a[-1]-bb)/(1+abs(bb)))))
    assert worst < 1e-9, worst
    res['wide_k2_d1_vs_run_E_kernel_max_relative_error'] = worst
    res.update(distance_test(rng))
    return res


def distance_test(rng):
    import run_experiment as E
    res = {}
    # regression: a QP from run F (GD, seed 51, r = 0.5, fixed v, step 1.02e8) on which quadprog looped forever;
    # 76.93241868655828 is the projection distance from enumerating the KKT active sets
    q = QP_LOOPED
    dq = polyhedron_distance(np.array(q['x']), np.array(q['G']).reshape(10, 5), np.array(q['h']), np.array(q['a']),
                             q['c'])
    assert abs(dq-76.93241868655828) < 1e-9*76.93241868655828, dq
    res['distance_regression_qp_relative_error'] = abs(dq/76.93241868655828-1)
    # regression: scipy's NNLS crashes (or hangs) on this one; 2.0456032307531506 is the BVLS distance. A caller with a
    # closer region in hand gets the same minimum
    q = QP_CRASHED
    q = [np.zeros(5), np.array(q['G']).reshape(10, 5), np.array(q['h']), np.array(q['a']), q['c']]
    dq = polyhedron_distance(*q)
    assert abs(dq-2.0456032307531506) < 1e-6 and min(.2, polyhedron_distance(*q, best=.2)) == .2, dq
    res['distance_regression_crash_error'] = abs(dq-2.0456032307531506)
    # d = 1, k = 2: run E's exact 1-D margin
    worst, cnt = 0., 0
    for _ in range(300):
        r = rng.choice([.5, 1., 2.])
        p = rng.normal(size=6)
        if not E.outputs(p, [-r, r])[0] < 0 < E.outputs(p, [-r, r])[1]:
            continue
        th = np.array([p[0], p[2], p[1], p[3], p[4], p[5]])
        m, _ = margin_of(th, np.array([[-r], [r]]), np.array([-1., 1.]), 2, 1)
        worst = max(worst, abs(m-E.exact_margin(p, r)))
        cnt += 1
    assert worst < 1e-12, worst
    res.update(distance_vs_1d_margin_max_abs_error=worst, distance_vs_1d_margin_cases=cnt)
    # d = 1: the kink path against the pattern enumeration, k = 2..8, with dead neurons, w = 0 and f = 0 pieces
    worst, cnt = 0., 0
    for trial in range(400):
        k = 2+trial % 7
        th = rng.normal(size=3*k)
        if trial % 4 == 1:
            th[k:2*k] = -np.abs(th[k:2*k])-1.               # every neuron off around 0: a piece with f = 0
        if trial % 4 == 2:
            th[rng.integers(k)] = 0.                         # a neuron with w = 0
        if trial % 4 == 3:
            th[1] = th[0]; th[k+1] = th[k]                   # two neurons with the same kink
        X = rng.normal(scale=2, size=(4, 1))
        d1, de = zero_set_distances_1d(th, X, k), zero_set_distances_enum(th, X, k, 1)
        fin = np.isfinite(de)
        assert np.array_equal(fin, np.isfinite(d1)), (trial, d1, de)
        if fin.any():
            worst = max(worst, float(np.max(abs(d1[fin]-de[fin])/(1+de[fin]))))
        cnt += int(fin.sum())
    assert worst < 1e-10, worst
    res.update(distance_1d_kinks_vs_patterns_max_relative_error=worst, distance_1d_kinks_vs_patterns_points=cnt)
    # d = 2: brute force along 5000 rays from each point (an upper bound that is close for many rays)
    worst, cnt = 0., 0
    for trial in range(15):
        k = 4
        th = rng.normal(size=k*4)
        if trial % 3 == 0:
            th[2*k:3*k] = -np.abs(th[2*k:3*k])-1.          # a large region where every neuron is off (f = 0)
        X = rng.normal(size=(3, 2))
        dist = zero_set_distances(th, X, k, 2)
        ang = np.linspace(0, 2*np.pi, 5000, endpoint=False)
        U = np.c_[np.cos(ang), np.sin(ang)]
        for i, x in enumerate(X):
            s0 = np.sign(forward(th, x[None], k, 2)[0])
            if s0 == 0:
                continue
            ts = np.linspace(0, 6, 601)[1:]
            F = np.array([forward(th, x+t*U, k, 2) for t in ts])*s0     # (ts, rays)
            hit = F <= 0
            first = np.where(hit.any(0), hit.argmax(0), -1)
            ok = first >= 0
            if not ok.any():
                assert dist[i] > 6-1e-9 or not np.isfinite(dist[i]), (dist[i],)
                continue
            lo = np.where(first[ok] > 0, ts[np.maximum(first[ok]-1, 0)], 0.)
            hi = ts[first[ok]]
            for _ in range(60):                                         # bisection on every hit ray
                mid = (lo+hi)/2
                fm = forward(th, x+mid[:, None]*U[ok], k, 2)*s0
                hi = np.where(fm <= 0, mid, hi)
                lo = np.where(fm <= 0, lo, mid)
            ref = hi.min()
            assert dist[i] <= ref+1e-9, (trial, i, dist[i], ref)
            assert ref-dist[i] <= 2e-3*(1+ref), (trial, i, dist[i], ref)
            worst = max(worst, ref-dist[i])
            cnt += 1
    res.update(distance_vs_rays_2d_max_gap=worst, distance_vs_rays_2d_points=cnt)
    # d = 5, k = 10: rotating and translating the space does not change the distances
    worst = 0.
    k, d = 10, 5
    for seed in range(42, 47):
        X, y = disk_data(seed, 20, d, .8)
        th = he_init(seed, k, d)
        th[k*d:k*d+k] = rng.normal(scale=.3, size=k)
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        u = rng.normal(size=d)
        W, b, v = unpack(th, k, d)
        th2 = np.concatenate([(W@Q.T).ravel(), b-W@Q.T@u, v])
        d1 = zero_set_distances(th, X, k, d)
        d2 = zero_set_distances(th2, X@Q.T+u, k, d)
        worst = max(worst, float(np.max(abs(d1-d2)/(1+d1))))
    assert worst < 1e-10, worst
    res['distance_rotation_invariance_max_relative_error'] = worst
    return res


# ----------------------------------------------------------------------------- run
def _measure(args):
    params, X, y, k, d = args
    n_cp = params.shape[0]
    margins, losses = np.full(n_cp, np.nan), np.full(n_cp, np.nan)
    dists = np.full((n_cp, len(y)), np.nan)
    for j in range(n_cp):
        if np.all(np.isfinite(params[j])):
            losses[j] = log_loss_grad(params[j], X, y, k, d)[0]
            margins[j], dists[j] = margin_of(params[j], X, y, k, d)
    return margins, dists, losses


def run_F(kernel, cmd, tests, workers, k, d, n, radii, seeds, optimizer, lr, steps, out, spread=1.):
    out = Path(out)
    out.mkdir(exist_ok=True)
    cps = make_checkpoints(steps)
    items = [(s, float(r), mode) for r in radii for s in seeds for mode in (0, 1)]
    data = {(s, r): disk_data(s, n, d, r, spread) for s, r, _ in items}
    P = k*(d+2)
    seeds_a = np.array([it[0] for it in items])
    radius = np.array([it[1] for it in items])
    modes = np.array([it[2] for it in items])
    trained = out/'trained.npz'            # written as soon as training ends, so a later failure keeps it
    if trained.exists():
        z = np.load(trained)
        same = (np.array_equal(z['checkpoints'], cps) and np.array_equal(z['seed'], seeds_a)
                and np.array_equal(z['radius'], radius) and np.array_equal(z['train_output'], modes)
                and str(z['optimizer']) == optimizer and float(z['lr']) == lr and int(z['k']) == k
                and int(z['d']) == d and int(z['n']) == n and (float(z['spread']) if 'spread' in z.files else 1.) == spread)
        if not same:
            raise SystemExit(f'{trained} is from a different configuration; use another --out')
        params, status, stops, train_s = z['params'], z['status'], z['stop_steps'], float(z['train_seconds'])
        print(f'[F] training loaded from {trained}', flush=True)
    else:
        params = np.full((len(items), len(cps), P), np.nan)
        status = np.zeros(len(items), dtype=np.int32)
        stops = np.zeros(len(items), dtype=np.int64)
        print(f'[F] {len(items)} runs: k={k} d={d} n={n} spread={spread:g} {optimizer} lr={lr}, {steps:.0e} steps, '
              f'{len(cps)} checkpoints',
              flush=True)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as ex:
            fut = {ex.submit(run_one, kernel, he_init(s, k, d), *data[(s, r)], k, d, lr, mode, optimizer, cps): i
                   for i, (s, r, mode) in enumerate(items)}
            for done, f in enumerate(as_completed(fut), 1):
                i = fut[f]
                params[i], status[i], stops[i] = f.result()
                if done % max(1, len(items)//20) == 0 or done == len(items):
                    print(f'[F] {done}/{len(items)} runs, {time.perf_counter()-t0:.0f}s', flush=True)
        train_s = time.perf_counter()-t0
        np.savez(trained, checkpoints=cps, params=params, status=status, stop_steps=stops, seed=seeds_a,
                 radius=radius, train_output=modes, optimizer=optimizer, lr=lr, k=k, d=d, n=n, spread=spread,
                 train_seconds=train_s)
        print(f'[F] training saved to {trained}', flush=True)

    # Margins: one task per run; finished runs are saved every few minutes and skipped on a restart.
    measured = out/'measured.npz'
    margins = np.full((len(items), len(cps)), np.nan)
    losses = margins.copy()
    dists = np.full((len(items), len(cps), n), np.nan)
    have = np.zeros(len(items), dtype=bool)
    if measured.exists():
        z = np.load(measured)
        margins, losses, dists, have = z['margins'], z['log_losses'], z['distances'], z['have']
        print(f'[F] {int(have.sum())} runs already measured in {measured}', flush=True)
    todo = [i for i in np.flatnonzero(status == 0) if not have[i]]
    t0 = last_save = time.perf_counter()

    def save_measured():
        np.savez(measured, margins=margins, log_losses=losses, distances=dists, have=have)

    # spawn, not fork: the parent has started threads (training pool, BLAS), and forking a threaded process can hang
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as ex:
        fut = {ex.submit(_measure, (params[i], *data[(items[i][0], items[i][1])], k, d)): i for i in todo}
        for done, f in enumerate(as_completed(fut), 1):
            i = fut[f]
            margins[i], dists[i], losses[i] = f.result()
            have[i] = True
            if done % max(1, len(todo)//20) == 0 or done == len(todo):
                print(f'[F] margins {done}/{len(todo)} runs, {time.perf_counter()-t0:.0f}s', flush=True)
            if time.perf_counter()-last_save > 300:
                save_measured()
                last_save = time.perf_counter()
    save_measured()
    measure_s = time.perf_counter()-t0
    gaps = radius[:, None]-margins
    np.savez_compressed(out/'trajectories.npz', checkpoints=cps, params=params, margins=margins, gaps=gaps,
                        distances=dists, log_losses=losses, status=status, stop_steps=stops,
                        seed=seeds_a, radius=radius, train_output=modes,
                        optimizer=np.array([optimizer]*len(items)), lr=np.full(len(items), lr),
                        k=k, d=d, n=n, spread=spread, X=np.array([data[(it[0], it[1])][0] for it in items]),
                        y=np.array([data[(it[0], it[1])][1] for it in items]))
    decs = [t for t in DECADES if 1000 <= t <= steps]
    idx = {t: int(np.searchsorted(cps, t)) for t in decs}
    with (out/'runs.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'seed', 'radius', 'train_output', 'optimizer', 'status', 'stop_step', 'log_loss_T',
                    'margin_T', *[f'gap_{t:.0e}' for t in decs]])
        for i, (s, r, mode) in enumerate(items):
            w.writerow([i, s, r, mode, optimizer, int(status[i]), int(stops[i]), losses[i, -1], margins[i, -1],
                        *[gaps[i, idx[t]] for t in decs]])
    meta = dict(experiment='F', k=k, d=d, n=n, spread=spread, radii=list(radii), seeds=list(seeds), optimizer=optimizer, lr=lr,
                adam=({**ADAM, 'eps': 0.} if optimizer == 'adam0' else ADAM) if optimizer != 'gd' else None,
                steps=steps, runs=len(items), completed=int((status == 0).sum()),
                filter_failed=int((status == 1).sum()), nonfinite=int((status == 2).sum()),
                train_seconds=train_s, measure_seconds=measure_s, workers=workers,
                filter=f'loss < 1/n at step {FILTER_STEP}; failures stopped', compile_command=cmd,
                python=platform.python_version(), numpy=np.__version__, machine=platform.platform(), tests=tests,
                status_codes={'0': 'completed', '1': 'loss filter failed', '2': 'nonfinite'})
    (out/'meta.json').write_text(json.dumps(meta, indent=2, default=lambda x: x.item()))
    print(f'[F] done: train {train_s:.0f}s, measure {measure_s:.0f}s, completed {meta["completed"]}/{len(items)}',
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp', choices=['test', 'F'])
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--k', type=int, default=10, help='width (number of hidden neurons). Default 10')
    ap.add_argument('--d', type=int, default=5, help='input dimension. Default 5')
    ap.add_argument('--n', type=int, default=20, help='number of data points. Default 20')
    ap.add_argument('--radii', type=float, nargs='+', default=[.5, 1., 2.], help='first coordinate of the data is +-r')
    ap.add_argument('--spread', type=float, default=1.,
                    help='the other d-1 coordinates lie in the ball of radius spread*sqrt(d). Default 1')
    ap.add_argument('--seeds', type=int, default=len(DEFAULT_SEEDS), help='number of seeds 42, 43, ... Default 50')
    ap.add_argument('--optimizer', choices=sorted(OPTIMIZERS), default='gd')
    ap.add_argument('--lr', type=float, default=.05)
    ap.add_argument('--steps', type=float, default=1e9)
    ap.add_argument('--out', default=None, help='output directory. Default: results_F_<optimizer>, '
                    'with _s<spread> appended when spread is not 1')
    args = ap.parse_args()
    kernel, cmd = build_wide_kernel()
    tests = self_test(kernel)
    print('VALIDATION', json.dumps(tests), flush=True)
    if args.exp == 'F':
        run_F(kernel, cmd, tests, args.workers, args.k, args.d, args.n, args.radii,
              list(range(42, 42+args.seeds)), args.optimizer, args.lr, int(args.steps),
              args.out or ROOT/(f'results_F_{args.optimizer}'+(f'_s{args.spread:g}' if args.spread != 1 else '')),
              args.spread)


if __name__ == '__main__':
    main()
