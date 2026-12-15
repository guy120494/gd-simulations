"""Full trainable-output-weights experiment (runs A-D), extending the pilot.

Usage (from this directory):
    python run_experiment.py test          # self-tests only
    python run_experiment.py A             # main run: 10,000 He + 32 box, eta=0.05, 1e7 steps
    python run_experiment.py B             # rate run: 200 He pairs from A + 32 box, 1e9 steps
    python run_experiment.py C             # output-weight initialisation variants
    python run_experiment.py D             # learning-rate sensitivity
    python run_experiment.py E             # rate run of B with data (-r,-1),(r,1), r in --radii
    python run_experiment.py E --optimizer adam   # the same with Adam (beta1=0.9, beta2=0.999, eps=1e-8)
    python run_experiment.py E --optimizer adam0  # the same with Adam at eps=0 (no switch to GD-like steps)
    python analyze.py                      # figures + summary from results_*/

Model, data, loss, optimiser and margin are identical to the pilot
(../Trainable_Output_Weights_Pilot): f(x)=v1 ReLU(w1 x+b1)+v2 ReLU(w2 x+b2),
data (-1,-1),(1,1), mean exponential loss, simultaneous full-batch GD in float64.
Run E moves the data to (-r,-1),(r,1); the largest possible margin is then r and gap = r - margin.
Runs whose loss is not below 0.5 at step 10,000 are stopped (status 1).
Parallelism: one compiled kernel call per run, dispatched from a thread pool
(ctypes releases the GIL), so OpenMP is not required.
"""
import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PAPER_RUNS_ZIP = ROOT.parent/'gd 0.05.zip'   # paper's GD eta=0.05 run (1,000 He inits, seed 42)
FILTER_STEP, FILTER_LOSS = 10_000, 0.5
DECADES = [10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]
PARAM_NAMES = ['w1', 'b1', 'w2', 'b2', 'v1', 'v2']
OPTIMIZERS = {'gd': 0, 'adam': 1, 'adam0': 2}   # adam0: Adam with eps = 0, kernel keeps it finite
ADAM = dict(beta1=.9, beta2=.999, eps=1e-8)     # same as wide_network_experiments/core.py (paper's Adam runs)


# ----------------------------------------------------------------------------- model
def outputs(p, x):
    x = np.asarray(x)
    return p[4]*np.maximum(p[0]*x+p[1], 0) + p[5]*np.maximum(p[2]*x+p[3], 0)


def loss_grad(p, r=1.):
    """Mean exponential loss and its gradient on the data (-r,-1),(r,1)."""
    x, y = np.array([-r, r]), np.array([-1., 1.])
    w, b, v = p[[0, 2]], p[[1, 3]], p[4:6]
    z = x[:, None]*w+b
    h = np.maximum(z, 0.)
    f = h@v
    factors = np.exp(-y*f)
    d = -0.5*y*factors
    gh = d[:, None]*v*(z > 0)
    grad = np.empty(6)
    grad[[0, 2]] = (gh*x[:, None]).sum(0)
    grad[[1, 3]] = gh.sum(0)
    grad[4:6] = d@h
    return float(factors.mean()), grad


def exact_margin(p, r=1.):
    """Distance from the nearest training point (-r or r) to the zero set (pilot routine, r added)."""
    if not np.all(np.isfinite(p)):
        return np.nan
    f = outputs(p, [-r, r])
    if not (f[0] < 0 < f[1]):
        return 0.
    cuts = sorted(set(-p[j+1]/p[j] for j in (0, 2) if p[j] != 0))
    edges = [-np.inf, *cuts, np.inf]
    distances = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = (lo+hi)/2 if np.isfinite(lo) and np.isfinite(hi) else (
            hi-max(1., abs(hi)) if np.isfinite(hi) else (
                lo+max(1., abs(lo)) if np.isfinite(lo) else 0.))
        active = np.array([p[0]*mid+p[1] > 0, p[2]*mid+p[3] > 0])
        slope = np.sum(p[4:6]*p[[0, 2]]*active)
        intercept = np.sum(p[4:6]*p[[1, 3]]*active)
        if slope == 0.:
            if intercept == 0.:
                distances.extend(abs(x-np.clip(x, lo, hi)) for x in (-r, r))
        else:
            root = -intercept/slope
            tol = 1e-12*(1+abs(root))
            if lo-tol <= root <= hi+tol:
                root = np.clip(root, lo, hi)
                distances.extend(abs(x-root) for x in (-r, r))
    if not distances:
        raise AssertionError('Opposite labels but no zero found')
    margin = min(distances)
    if not -1e-10 <= margin <= r*(1+1e-10):
        raise AssertionError(('Invalid margin', p, margin))
    return float(np.clip(margin, 0., r))


def _measure_block(args):
    """Loss and exact margin for an array (runs, checkpoints, 6) and its radii. Worker for a process pool."""
    block, radii = args
    losses = np.full(block.shape[:2], np.nan)
    margins = losses.copy()
    for i in range(block.shape[0]):
        for j in range(block.shape[1]):
            p = block[i, j]
            if np.all(np.isfinite(p)):
                losses[i, j] = loss_grad(p, radii[i])[0]
                margins[i, j] = exact_margin(p, radii[i])
    return losses, margins


# ----------------------------------------------------------------------------- kernel
def find_vcvars():
    """Locate vcvars64.bat of a Visual Studio / Build Tools install (Windows)."""
    pf = os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')
    vswhere = Path(pf)/'Microsoft Visual Studio'/'Installer'/'vswhere.exe'
    if vswhere.exists():
        r = subprocess.run([str(vswhere), '-latest', '-products', '*', '-property', 'installationPath'],
                           capture_output=True, text=True)
        path = Path(r.stdout.strip())/'VC'/'Auxiliary'/'Build'/'vcvars64.bat'
        if r.stdout.strip() and path.exists():
            return path
    raise RuntimeError('No C++ compiler: install Visual Studio Build Tools (C++ workload) or set CXX')


def compile_library(source='train_kernel.cpp'):
    """Compile a kernel source in this folder into a shared library; return (ctypes.CDLL, compile command)."""
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    src = str(ROOT/source)
    stem = Path(source).stem
    if platform.system() == 'Windows' and 'CXX' not in os.environ:
        # MSVC (Visual Studio Build Tools): cl needs the vcvars64 environment.
        lib = build/f'{stem}.dll'
        if lib.exists() and lib.stat().st_mtime > Path(src).stat().st_mtime:
            # up to date; also avoids rebuilding a DLL that another running process has loaded (Windows locks it)
            return ctypes.CDLL(str(lib)), ['(up to date)', str(lib)]
        vcvars = find_vcvars()
        cl = f'cl /nologo /O2 /EHsc /std:c++17 /LD "{src}" /Fo"{build}\\\\" /Fe"{lib}"'
        bat = build/f'build_{stem}.bat'
        bat.write_text(f'@echo off\ncall "{vcvars}" >nul\n{cl}\n')
        cmd = [str(bat)]
        subprocess.run(cmd, check=True, cwd=build)
    else:
        # One library per process, so jobs that start together (e.g. on a cluster) never overwrite each other's.
        lib = build/(f'{stem}-{os.getpid()}.dll' if platform.system() == 'Windows' else f'{stem}-{os.getpid()}.so')
        cxx = os.environ.get('CXX', 'c++')
        cmd = [cxx, '-O3', '-std=c++17', '-shared', '-fPIC', src, '-o', str(lib)]
        subprocess.run(cmd, check=True)
    dll = ctypes.CDLL(str(lib))
    if platform.system() != 'Windows' and f'{stem}-' in lib.name:
        lib.unlink()          # the loaded library stays mapped; nothing is left behind in build/
    return dll, cmd


def build_kernel():
    dll, cmd = compile_library('train_kernel.cpp')
    kernel = dll.train_batch
    dptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    lptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    kernel.argtypes = [dptr, dptr, dptr, iptr, iptr, ctypes.c_int, lptr, ctypes.c_int,
                       ctypes.c_int64, ctypes.c_double, ctypes.c_int,
                       ctypes.c_double, ctypes.c_double, ctypes.c_double, dptr, iptr, lptr]
    kernel.restype = None
    return kernel, cmd


def run_one(kernel, p, lr, mode, checkpoints, filter_step=FILTER_STEP, r=1., opt='gd', eps=ADAM['eps']):
    k = len(checkpoints)
    snaps = np.full((1, k, 6), np.nan)
    status = np.zeros(1, dtype=np.int32)
    stop = np.zeros(1, dtype=np.int64)
    kernel(np.ascontiguousarray([p], dtype=np.float64), np.array([lr], dtype=np.float64),
           np.array([r], dtype=np.float64), np.array([mode], dtype=np.int32),
           np.array([OPTIMIZERS[opt]], dtype=np.int32), 1, checkpoints, k, filter_step, FILTER_LOSS, 1,
           ADAM['beta1'], ADAM['beta2'], eps, snaps, status, stop)
    return snaps[0], int(status[0]), int(stop[0])


def run_all(kernel, initial, lrs, modes, radii, opts, checkpoints, workers, label):
    n, k = len(initial), len(checkpoints)
    checkpoints = np.ascontiguousarray(checkpoints, dtype=np.int64)
    params = np.full((n, k, 6), np.nan)
    status = np.zeros(n, dtype=np.int32)
    stops = np.zeros(n, dtype=np.int64)
    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(run_one, kernel, initial[i], lrs[i], modes[i], checkpoints, FILTER_STEP, radii[i], opts[i]): i
                   for i in range(n)}
        for fut in as_completed(futures):
            i = futures[fut]
            params[i], status[i], stops[i] = fut.result()
            done += 1
            if done % max(1, n//20) == 0 or done == n:
                print(f'[{label}] {done}/{n} runs, {time.perf_counter()-t0:.0f}s', flush=True)
    return params, status, stops, time.perf_counter()-t0


# ----------------------------------------------------------------------------- tests
def self_test(kernel):
    rng = np.random.default_rng(8642)
    max_fd = max_ref = 0.
    for trial in range(30):
        p = rng.normal(size=6)
        _, grad = loss_grad(p)
        eps = 1e-6
        fd = np.empty(6)
        for j in range(6):
            s = np.eye(6)[j]*eps
            fd[j] = (loss_grad(p+s)[0]-loss_grad(p-s)[0])/(2*eps)
        err = float(np.max(abs(fd-grad)/(1+abs(grad))))
        max_fd = max(max_fd, err)
        assert err < 1e-6, (trial, err)
        p = rng.normal(scale=0.3, size=6)
        for mode in (0, 1):
            out, st, _ = run_one(kernel, p, .01, mode, np.array([0, 100], dtype=np.int64), filter_step=-1)
            ref = p.copy()
            for _ in range(100):
                _, g = loss_grad(ref)
                if not mode:
                    g[4:] = 0
                ref -= .01*g
            err = float(np.max(abs(ref-out[-1])))
            max_ref = max(max_ref, err)
            assert st == 0 and err < 1e-12, err
    assert abs(exact_margin(np.array([1., -.2, -1., .2, 1., -1.]))-.8) < 1e-12
    assert abs(exact_margin(np.array([1., -.2, -1., -.3, 1., -1.]))-.7) < 1e-12
    assert exact_margin(np.array([1., 0., -1., 0., 1., -1.])) == 1.
    from scipy.optimize import brentq
    checked = 0
    for _ in range(500):
        p = rng.normal(size=6)
        f = outputs(p, [-1., 1.])
        if f[0] < 0 < f[1]:
            xs = np.linspace(-2, 2, 4001)
            fs = outputs(p, xs)
            roots = list(xs[fs == 0])
            for i in np.flatnonzero(fs[:-1]*fs[1:] < 0):
                roots.append(brentq(lambda x: outputs(p, x), xs[i], xs[i+1]))
            ref = min(min(abs(-1-r), abs(1-r)) for r in roots)
            assert abs(exact_margin(p)-ref) < .0011, (p, exact_margin(p), ref)
            checked += 1
    tests = dict(finite_difference_max_relative_error=max_fd,
                 compiled_vs_numpy_max_absolute_error=max_ref,
                 independently_checked_random_margins=checked)
    tests.update(radius_test(kernel))
    tests.update(adam_test(kernel))
    tests.update(adam0_test(kernel))
    tests.update(paper_init_check())
    return tests


def radius_test(kernel, radii=(.5, 2.)):
    """Same checks as self_test for data (-r,-1),(r,1) with r != 1 (run E)."""
    rng = np.random.default_rng(97531)
    max_fd = max_ref = 0.
    checked = 0
    for r in radii:
        for trial in range(10):
            p = rng.normal(size=6)
            _, grad = loss_grad(p, r)
            fd = np.array([(loss_grad(p+e, r)[0]-loss_grad(p-e, r)[0])/2e-6 for e in np.eye(6)*1e-6])
            err = float(np.max(abs(fd-grad)/(1+abs(grad))))
            max_fd = max(max_fd, err)
            assert err < 1e-6, (r, trial, err)
            p = rng.normal(scale=0.3, size=6)
            for mode in (0, 1):
                out, st, _ = run_one(kernel, p, .01, mode, np.array([0, 100], dtype=np.int64), filter_step=-1, r=r)
                ref = p.copy()
                for _ in range(100):
                    _, g = loss_grad(ref, r)
                    if not mode:
                        g[4:] = 0
                    ref -= .01*g
                err = float(np.max(abs(ref-out[-1])))
                max_ref = max(max_ref, err)
                assert st == 0 and err < 1e-12, (r, err)
        # scaling: (w/r, b, v) on data at +-r has r times the zero set of (w, b, v) on +-1 (margin .8)
        q = np.array([1., -.2, -1., .2, 1., -1.])
        assert abs(exact_margin(q*[1/r, 1, 1/r, 1, 1, 1], r)-.8*r) < 1e-12
        assert exact_margin(np.array([1., 0., -1., 0., 1., -1.]), r) == r
        from scipy.optimize import brentq
        for _ in range(300):
            p = rng.normal(size=6)
            f = outputs(p, [-r, r])
            if f[0] < 0 < f[1]:
                xs = np.linspace(-2*r, 2*r, 4001)
                fs = outputs(p, xs)
                roots = list(xs[fs == 0])
                for i in np.flatnonzero(fs[:-1]*fs[1:] < 0):
                    roots.append(brentq(lambda x: outputs(p, x), xs[i], xs[i+1]))
                ref = min(min(abs(-r-z), abs(r-z)) for z in roots)
                assert abs(exact_margin(p, r)-ref) < .0011*r, (r, p, exact_margin(p, r), ref)
                checked += 1
    return dict(radius_finite_difference_max_relative_error=max_fd,
                radius_compiled_vs_numpy_max_absolute_error=max_ref,
                radius_independently_checked_random_margins=checked)


def adam_numpy(p, lr, mode, steps, r, eps=ADAM['eps']):
    """Reference Adam in numpy (same update as wide_network_experiments/core.py).
    With eps=0 a coordinate whose second moment is 0 is not moved, as in the kernel's adam0."""
    p = p.copy()
    m, s = np.zeros(6), np.zeros(6)
    n = 6 if mode else 4
    for t in range(1, steps+1):
        _, g = loss_grad(p, r)
        m = ADAM['beta1']*m+(1-ADAM['beta1'])*g
        s = ADAM['beta2']*s+(1-ADAM['beta2'])*g*g
        den = np.sqrt(s/(1-ADAM['beta2']**t))+eps
        upd = lr*(m/(1-ADAM['beta1']**t))/np.where(den > 0, den, 1.)
        p[:n] -= upd[:n]
    return p


def adam_test(kernel):
    """Compiled Adam against the numpy reference, 200 steps, several radii, both modes."""
    rng = np.random.default_rng(24680)
    max_err = 0.
    for r in (.5, 1., 2.):
        for trial in range(5):
            p = rng.normal(scale=.5, size=6)
            for mode in (0, 1):
                out, st, _ = run_one(kernel, p, .05, mode, np.array([0, 200], dtype=np.int64),
                                     filter_step=-1, r=r, opt='adam')
                ref = adam_numpy(p, .05, mode, 200, r)
                err = float(np.max(abs(ref-out[-1])/(1+abs(ref))))
                max_err = max(max_err, err)
                assert st == 0 and err < 1e-10, (r, trial, mode, err)
                if not mode:
                    assert np.array_equal(out[-1, 4:], p[4:])
    return dict(adam_compiled_vs_numpy_max_relative_error=max_err)


def adam0_test(kernel):
    """adam0 (eps = 0, rescaled moments) against the numpy reference over 200 steps, and against the
    unscaled kernel Adam with eps = 0 over 10^4 steps, where the loss (about 1e-5) has not underflowed yet."""
    rng = np.random.default_rng(13579)
    max_short = max_long = 0.
    long_runs = 0
    for r in (.5, 1., 2.):
        for trial in range(5):
            p = rng.normal(scale=.5, size=6)
            for mode in (0, 1):
                out, st, _ = run_one(kernel, p, .05, mode, np.array([0, 200], dtype=np.int64),
                                     filter_step=-1, r=r, opt='adam0')
                ref = adam_numpy(p, .05, mode, 200, r, eps=0.)
                err = float(np.max(abs(ref-out[-1])/(1+abs(ref))))
                max_short = max(max_short, err)
                assert st == 0 and err < 1e-10, (r, trial, mode, err)
        for p in (he_inits(3)[2], box_inits(1)[0]):
            for mode in (0, 1):
                cps = np.array([0, 10**4], dtype=np.int64)
                a, st_a, _ = run_one(kernel, p, .05, mode, cps, filter_step=-1, r=r, opt='adam0')
                b, st_b, _ = run_one(kernel, p, .05, mode, cps, filter_step=-1, r=r, opt='adam', eps=0.)
                if st_b == 0 and np.all(np.isfinite(b[-1])):     # plain eps = 0 gives 0/0 on a dead coordinate
                    err = float(np.max(abs(a[-1]-b[-1])/(1+abs(b[-1]))))
                    max_long = max(max_long, err)
                    long_runs += 1
                    assert st_a == 0 and err < 1e-8, (r, mode, err)
    assert long_runs >= 6, long_runs
    return dict(adam0_vs_numpy_200_steps_max_relative_error=max_short,
                adam0_vs_unscaled_1e4_steps_max_relative_error=max_long, adam0_unscaled_runs_compared=long_runs)


def paper_init_check():
    """He initialisations must equal the paper's GD eta=0.05 run (w1_0, w2_0 columns)."""
    if not PAPER_RUNS_ZIP.exists():
        return dict(paper_init_check='skipped: archive not found')
    import io
    import zipfile
    with zipfile.ZipFile(PAPER_RUNS_ZIP) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open('experiment_5f_runs.csv'))))
    he = he_inits(len(rows))
    diff = max(max(abs(he[i, 0]-float(r['w1_0'])), abs(he[i, 2]-float(r['w2_0']))) for i, r in enumerate(rows))
    assert diff == 0.0, diff
    hits = sum(r['stop_reason'] == 'hit condition' for r in rows)
    return dict(paper_init_check_runs=len(rows), paper_init_max_abs_diff=diff, paper_run_hits=hits)


# ----------------------------------------------------------------------------- inits
def he_inits(n):
    """Same draws as the paper's main experiment: default_rng(42), w1 then w2 per run."""
    rng = np.random.default_rng(42)
    w = rng.normal(0., np.sqrt(2), (n, 2))
    p = np.zeros((n, 6))
    p[:, 0], p[:, 2] = w[:, 0], w[:, 1]
    p[:, 4:] = [1., -1.]
    return p


def box_inits(n=32):
    """Theorem-box draws; identical to the pilot's controlled cohort."""
    rng = np.random.default_rng(42)
    p = np.zeros((n, 6))
    p[:, 0] = rng.uniform(2.7, 3, n)
    p[:, 2] = -rng.uniform(0, .5, n)
    p[:, 4:] = [1., -1.]
    return p


def apply_vinit(p, vinit, cohort):
    p = p.copy()
    if vinit == 'unit':
        p[:, 4:] = [1., -1.]
    elif vinit == 'balanced':          # |v_j| = ||(w_j, b_j)||, signs (+, -)
        p[:, 4] = np.hypot(p[:, 0], p[:, 1])
        p[:, 5] = -np.hypot(p[:, 2], p[:, 3])
    elif vinit == 'random':            # v ~ N(0,1), arbitrary signs
        p[:, 4:] = np.random.default_rng([7, cohort == 'he_random']).normal(0., 1., (len(p), 2))
    elif vinit == 'small':
        p[:, 4:] = [.1, -.1]
    else:
        raise ValueError(vinit)
    return p


def make_checkpoints(steps):
    n = 161 if steps <= 10**7 else 201
    return np.unique(np.r_[0, np.geomspace(1, steps, n).astype(np.int64),
                           [d for d in DECADES if d <= steps]]).astype(np.int64)


RATE_SEEDS_FILE = ROOT/'configs'/'rate_seeds.json'


def rate_seeds():
    """He seeds of runs B and E, read from configs/rate_seeds.json (see its "source" field for how they were drawn)."""
    return json.loads(RATE_SEEDS_FILE.read_text(encoding='utf-8'))['he_seeds']


def experiment_configs(exp, radii=(.5, 2.), steps_override=None, optimizer='gd'):
    """Return (steps, list of (cohort, seed, lr, train_output, vinit, initial params, radius, optimizer)).
    The optimizer applies to run E only; runs A-D are gradient descent."""
    he_full, box = he_inits(10_000), box_inits(32)
    items = []
    if exp == 'A':
        steps = 10**7
        for cohort, starts in (('he_random', he_full), ('theorem_box', box)):
            for s, p in enumerate(starts):
                for mode in (0, 1):
                    items.append((cohort, s, .05, mode, 'unit', p))
    elif exp == 'B':
        steps = 10**9
        chosen = rate_seeds()
        for cohort, seeds, starts in (('he_random', chosen, he_full), ('theorem_box', range(32), box)):
            for s in seeds:
                for mode in (0, 1):
                    items.append((cohort, int(s), .05, mode, 'unit', starts[s]))
    elif exp == 'C':
        steps = 10**7
        for vinit in ('unit', 'balanced', 'random', 'small'):
            for cohort, starts in (('he_random', he_full[:2000]), ('theorem_box', box)):
                for s, p in enumerate(apply_vinit(starts, vinit, cohort)):
                    items.append((cohort, s, .05, 1, vinit, p))
    elif exp == 'D':
        steps = 10**7
        for lr in (.01, .1):
            for cohort, starts in (('he_random', he_full[:2000]), ('theorem_box', box)):
                for s, p in enumerate(starts):
                    for mode in (0, 1):
                        items.append((cohort, s, lr, mode, 'unit', p))
    elif exp == 'E':
        # Run B's design (same He seeds and box draws, both modes, eta=0.05) with the data at +-r.
        # The seeds completed at r=1 in run A; at other r some may fail the loss filter. Pairs are formed per r.
        steps = 10**9
        chosen = rate_seeds()
        for r in radii:
            for cohort, seeds, starts in (('he_random', chosen, he_full), ('theorem_box', range(32), box)):
                for s in seeds:
                    for mode in (0, 1):
                        items.append((cohort, int(s), .05, mode, 'unit', starts[s], float(r), optimizer))
    else:
        raise ValueError(exp)
    if steps_override:
        steps = int(steps_override)
    items = [it if len(it) == 8 else (*it, 1., 'gd') for it in items]     # runs A-D: data at +-1, GD
    return steps, items


# ----------------------------------------------------------------------------- main
def run_experiment(exp, workers, kernel, compile_cmd, tests, radii=(.5, 2.), steps=None, out=None, optimizer='gd'):
    steps, items = experiment_configs(exp, radii, steps, optimizer)
    out = Path(out) if out else ROOT/f'results_{exp}'
    out.mkdir(exist_ok=True)
    checkpoints = make_checkpoints(steps)
    initial = np.array([it[5] for it in items])
    lrs = np.array([it[2] for it in items])
    modes = np.array([it[3] for it in items])
    radii = np.array([it[6] for it in items])
    opts = np.array([it[7] for it in items])
    print(f'[{exp}] {len(items)} runs, {steps:.0e} steps, {len(checkpoints)} checkpoints', flush=True)
    params, status, stops, train_s = run_all(kernel, initial, lrs, modes, radii, opts, checkpoints, workers, exp)

    # Loss and exact margin at every checkpoint of completed runs (process pool).
    t0 = time.perf_counter()
    losses = np.full(params.shape[:2], np.nan)
    margins = losses.copy()
    done_ids = np.flatnonzero(status == 0)
    chunks = np.array_split(done_ids, max(1, min(len(done_ids), 8*workers)))
    with ProcessPoolExecutor(workers) as ex:
        for ids, (l, m) in zip(chunks, ex.map(_measure_block, [(params[c], radii[c]) for c in chunks])):
            losses[ids], margins[ids] = l, m
    measure_s = time.perf_counter()-t0
    gaps = radii[:, None]-margins      # largest possible margin is r

    cfg = dict(cohort=np.array([it[0] for it in items]), seed=np.array([it[1] for it in items]),
               lr=lrs, train_output=modes, vinit=np.array([it[4] for it in items]), radius=radii,
               optimizer=opts)
    np.savez_compressed(out/'trajectories.npz', checkpoints=checkpoints, params=params, losses=losses,
                        margins=margins, gaps=gaps, status=status, stop_steps=stops,
                        initial=initial, **cfg)

    decs = [d for d in DECADES if d <= steps and d >= 1000]
    idx = {d: int(np.searchsorted(checkpoints, d)) for d in decs}
    with (out/'runs.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'cohort', 'seed', 'lr', 'train_output', 'vinit', 'radius', 'optimizer', 'status', 'stop_step',
                    *[n+'_0' for n in PARAM_NAMES], *[n+'_T' for n in PARAM_NAMES],
                    'loss_T', 'margin_T', *[f'gap_{d:.0e}' for d in decs]])
        for i, it in enumerate(items):
            last = params[i, -1] if status[i] == 0 else np.full(6, np.nan)
            w.writerow([i, it[0], it[1], it[2], it[3], it[4], it[6], it[7], int(status[i]), int(stops[i]),
                        *initial[i], *last, losses[i, -1], margins[i, -1],
                        *[gaps[i, idx[d]] for d in decs]])
    with (out/'checkpoints_decades.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'cohort', 'seed', 'lr', 'train_output', 'vinit', 'radius', 'optimizer', 'step', 'loss',
                    'margin', 'gap',
                    *PARAM_NAMES])
        cidx = [j for j, t in enumerate(checkpoints) if t == 0 or t in DECADES]
        for i in done_ids:
            it = items[i]
            for j in cidx:
                w.writerow([i, it[0], it[1], it[2], it[3], it[4], it[6], it[7], int(checkpoints[j]), losses[i, j],
                            margins[i, j], gaps[i, j], *params[i, j]])
    meta = dict(experiment=exp, steps=steps, radii=sorted(set(radii.tolist())), optimizer=sorted(set(opts.tolist())),
                adam=({**ADAM, 'eps': 0.} if 'adam0' in opts else ADAM) if 'adam' in opts or 'adam0' in opts else None, runs=len(items), completed=int((status == 0).sum()),
                filter_failed=int((status == 1).sum()), nonfinite=int((status == 2).sum()),
                train_seconds=train_s, measure_seconds=measure_s, workers=workers,
                filter=f'loss < {FILTER_LOSS} at step {FILTER_STEP}; failures stopped',
                compile_command=compile_cmd, python=platform.python_version(), numpy=np.__version__,
                machine=platform.platform(), processor=platform.processor(), tests=tests,
                status_codes={'0': 'completed', '1': 'loss filter failed', '2': 'nonfinite'})
    (out/'meta.json').write_text(json.dumps(meta, indent=2, default=lambda x: x.item()))
    print(f'[{exp}] done: train {train_s:.0f}s, measure {measure_s:.0f}s, '
          f'completed {meta["completed"]}/{len(items)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp', choices=['test', 'A', 'B', 'C', 'D', 'E', 'calibrate'])
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--radii', type=float, nargs='+', default=[.5, 2.],
                    help='run E: data radii r, data (-r,-1),(r,1). Default: 0.5 2')
    ap.add_argument('--optimizer', choices=sorted(OPTIMIZERS), default='gd',
                    help='run E: gd (default), adam (beta1=0.9, beta2=0.999, eps=1e-8, learning rate 0.05) '
                         'or adam0 (the same with eps=0)')
    ap.add_argument('--steps', type=float, default=None, help='override the step budget (e.g. 1e7 for a pilot)')
    ap.add_argument('--out', default=None, help='output directory. Default: results_<exp>')
    args = ap.parse_args()
    kernel, cmd = build_kernel()
    tests = self_test(kernel)
    print('VALIDATION', json.dumps(tests), flush=True)
    if args.exp == 'calibrate':
        p = he_inits(10)[0]
        if p[0] < 0 or p[2] > 0:
            p = box_inits(1)[0]
        n = 10**8
        t0 = time.perf_counter()
        run_one(kernel, p, .05, 1, np.array([0, n], dtype=np.int64), filter_step=-1)
        dt = time.perf_counter()-t0
        print(f'single thread: {n/dt:.3e} steps/s', flush=True)
        return
    if args.exp != 'test':
        run_experiment(args.exp, args.workers, kernel, cmd, tests, args.radii, args.steps, args.out, args.optimizer)


if __name__ == '__main__':
    main()
