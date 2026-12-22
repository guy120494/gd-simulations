"""Figures and summary statistics for runs A-F (reads results_*/trajectories.npz).

Run: python analyze.py   ->  figures/*.png|pdf, summary.json, RESULTS.md
     python analyze.py --e-dir DIR [DIR ...]   run E (data radius r) folders to merge. Default: every results_E*/
     Run F (wide network) is read from every results_F*/ folder; folders with the same optimizer and spread are merged.
     The width sweep is read from every results_W*/ folder (one per optimizer and k); --only W analyses it alone.
     The two-neuron factor experiment (run_factors.py) is read from results_T/ (--t-dir); --only T analyses it alone.
     Run E and F gap curves come in two statistics: median with interquartile band (no suffix) and geometric mean
     with +-1/2 std of the log (suffix _meanlog).
     python analyze.py --tex   additionally -> figures/tikz/*.tex (pgfplots) and figures/figures.tex
Comparisons between fixed and trainable output weights always use matched pairs:
the same initialisation, both runs completed (loss < 0.5 at step 10,000).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT/'figures'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4'
INK, MUTED = '#2b2b2a', '#6b6a64'
MODE_NAME = {0: 'Fixed output weights', 1: 'Trainable output weights'}
MODE_COLOR = {0: BLUE, 1: ORANGE}
COHORT_NAME = {'he_random': 'He initialisation', 'theorem_box': 'Theorem-box initialisation'}
RNG = np.random.default_rng(0)


def load(exp):
    f = ROOT/f'results_{exp}'/'trajectories.npz'
    return dict(np.load(f)) if f.exists() else None


def select(d, cohort, mode=None, lr=.05, vinit='unit', completed=True):
    m = (d['cohort'] == cohort) & np.isclose(d['lr'], lr) & (d['vinit'] == vinit)
    if mode is not None:
        m &= d['train_output'] == mode
    if completed:
        m &= d['status'] == 0
    return np.flatnonzero(m)


def pairs(d, cohort, lr=.05, seeds=None):
    """Indices (fixed, trainable) of matched completed pairs, ordered by seed."""
    a = {int(d['seed'][i]): i for i in select(d, cohort, 0, lr)}
    b = {int(d['seed'][i]): i for i in select(d, cohort, 1, lr)}
    common = sorted(a.keys() & b.keys())
    if seeds is not None:
        common = [s for s in common if s in seeds]
    return np.array([a[s] for s in common], int), np.array([b[s] for s in common], int)


def col(d, step):
    return int(np.searchsorted(d['checkpoints'], step))


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)), mean=float(np.mean(x)), min=float(x.min()), max=float(x.max()))


def boot_ci(x, f=np.median, n=4000):
    x = np.asarray(x, float)
    b = [f(RNG.choice(x, len(x))) for _ in range(n)]
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def wilcoxon(x, y):
    from scipy.stats import wilcoxon as w
    return float(w(x, y).pvalue)


# ----------------------------------------------------------------------------- plotting helpers
def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e5e0',
                         'grid.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 2,
                         'savefig.dpi': 200, 'figure.facecolor': 'white'})
    return plt


def band(ax, t, q, color, label, ls='-'):
    mean, half = np.mean(q, 0), .5*np.std(q, 0)
    ax.plot(t, mean, color=color, label=label, ls=ls)
    ax.fill_between(t, mean-half, mean+half, color=color, alpha=.2, lw=0)


# Statistic of a positive quantity over runs, drawn on a log axis: the median with the interquartile range, or the
# mean of the log with +-1/2 std of the log (a geometric mean; runs where the quantity is <= 0 are left out of it).
STAT_NAME = {'median': 'median, band = interquartile range',
             'meanlog': 'geometric mean, band = ±½ std of the log'}
STAT_SUFFIX = {'median': '', 'meanlog': '_meanlog'}


def stat_curve(g, stat):
    """(centre, low, high) over axis 0 of g (runs x checkpoints)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if stat == 'median':
            return tuple(np.quantile(g, [.5, .25, .75], axis=0))
        lg = np.log(np.where(g > 0, g, np.nan))
        m, s = np.nanmean(lg, 0), .5*np.nanstd(lg, 0)
        return np.exp(m), np.exp(m-s), np.exp(m+s)


def stat_band(ax, t, g, stat, color, label=None, ls='-', lw=1.6, alpha=.13):
    c, lo, hi = (np.where(v > 0, v, np.nan) for v in stat_curve(g, stat))
    ax.plot(t, c, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(t, lo, hi, color=color, alpha=alpha, lw=0)
    return c


TEX = False      # set by --tex: also write editable pgfplots/TikZ figures (via matplot2tikz)
TEX_FIGS = []    # (name, caption) of the figures saved in this run, in order
_TEXMAP = {'η': r'$\eta$', 'ε': r'$\epsilon$', '±': r'$\pm$', 'α': r'$\alpha$', '−': r'$-$', '–': '--', '‖': r'$\Vert$', '×': r'$\times$',
           '·': r'$\cdot$', '≈': r'$\approx$', '~': r'$\sim$', '|': r'$\vert$', '<': r'$<$', '>': r'$>$',
           **{c: f'$^{{{i}}}$' for i, c in enumerate('⁰¹²³⁴⁵⁶⁷⁸⁹')}}


def _texify(s):
    """Replace the Unicode characters used in labels by LaTeX (plain ASCII output) and escape
    LaTeX specials outside math."""
    s = ''.join(_TEXMAP.get(c, c) for c in s)
    parts = s.split('$')
    for i in range(0, len(parts), 2):
        parts[i] = (parts[i].replace('_', r'\_').replace('^', r'\^{}')
                    .replace('&', r'\&').replace('#', r'\#'))
    return '$'.join(parts)


PREAMBLE_NOTE = ('% Preamble needed: \\usepackage{pgfplots}, \\usepgfplotslibrary{groupplots}, '
                 '\\pgfplotsset{compat=newest}\n')


def save_tikz_figure(fig, path, **tikz):
    """matplotlib figure -> pgfplots/TikZ .tex with matplot2tikz (same pipeline as plot_dist_comparison.py)."""
    from matplotlib.text import Text
    from matplot2tikz import save as save_tikz
    from plot_dist_comparison import _clean_tex
    # matplot2tikz repeats a legend entry for every axes that holds a same-labelled line, and loses the
    # labels of error-bar containers. Keep labels only where the legend is, and put them on the data lines.
    for ax in fig.axes:
        if ax.get_legend() is None:
            for artist in [*ax.lines, *ax.containers, *ax.collections]:
                artist.set_label('_nolegend_')
        else:
            for h, label in zip(*ax.get_legend_handles_labels()):
                if hasattr(h, 'lines'):
                    h.lines[0].set_label(label)
    for t in list(fig.texts):            # the figure-wide note: save() puts it in the LaTeX caption instead
        t.remove()
    for t in fig.findobj(Text):          # after PNG/PDF are written, so mutating the figure is safe
        t.set_text(_texify(t.get_text()))
    save_tikz(str(path), figure=fig, encoding='utf-8', **tikz)
    text = Path(path).read_text(encoding='utf-8')     # tick labels are not Text objects until drawn
    text = ''.join(_TEXMAP[c] if ord(c) > 127 and c in _TEXMAP else c for c in text)
    text = re.sub(r'\\\(.*?\\\)', lambda m: m.group(0).replace(r'\_', '_'), text)   # matplot2tikz escapes _ in math too
    text = re.sub(r'^\\label\{(.*)\}$', lambda m: '\\label{' +re.sub(r'[^A-Za-z0-9]', '', m.group(1)) + '}',
                  text, flags=re.M)          # label names must not contain TeX specials
    Path(path).write_text(PREAMBLE_NOTE + text, encoding='utf-8')
    _clean_tex(str(path))


def save(fig, name, **tikz):
    """PNG and PDF; with --tex also pgfplots. tikz: matplot2tikz options, e.g. axis_width='\\columnwidth'."""
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f'{name}.png', bbox_inches='tight')
    fig.savefig(FIG/f'{name}.pdf', bbox_inches='tight')
    if TEX:
        (FIG/'tikz').mkdir(exist_ok=True)
        caption = ' '.join(t.get_text() for t in fig.texts)
        save_tikz_figure(fig, FIG/'tikz'/f'{name}.tex', **tikz)
        TEX_FIGS.append((name, _texify(caption)))


def write_tex():
    """figures/figures.tex: standalone document that \\input's every figures/tikz/*.tex."""
    if not TEX_FIGS:
        print('no figures produced (no results_*/ found?); skipping figures.tex')
        return
    body = '\n'.join(
        '\\begin{figure}[htbp]\n\\centering\n'
        f'\\resizebox{{\\linewidth}}{{!}}{{\\input{{tikz/{n}.tex}}}}\n'
        f'\\caption{{{cap or n.replace("_", " ")}}}\\label{{fig:{n}}}\n\\end{{figure}}\n' for n, cap in TEX_FIGS)
    (FIG/'figures.tex').write_text(
        '% Compile with: pdflatex figures.tex  (run from this directory)\n'
        '\\documentclass{article}\n\\usepackage[margin=1.5cm]{geometry}\n\\usepackage{graphicx}\n'
        '\\usepackage{pgfplots}\n\\usepgfplotslibrary{groupplots}\n\\pgfplotsset{compat=newest}\n'
        '\\begin{document}\n' + body + '\\end{document}\n', encoding='utf-8')
    print(f'wrote {FIG/"figures.tex"} ({len(TEX_FIGS)} figures in {FIG/"tikz"})')


# ----------------------------------------------------------------------------- A
def analyze_A(d, plt):
    out = {}
    steps = [10**k for k in range(3, 8)]
    for cohort in ('he_random', 'theorem_box'):
        att = {m: len(select(d, cohort, m, completed=False)) for m in (0, 1)}
        ok = {m: set(d['seed'][select(d, cohort, m)].tolist()) for m in (0, 1)}
        f, t = pairs(d, cohort)
        row = dict(attempted=att[0], completed_fixed=len(ok[0]), completed_trainable=len(ok[1]),
                   completed_both=len(ok[0] & ok[1]), fixed_only=len(ok[0]-ok[1]),
                   trainable_only=len(ok[1]-ok[0]), checkpoints={})
        for s in steps:
            j = col(d, s)
            row['checkpoints'][str(s)] = dict(
                fixed_gap=stats(d['gaps'][f, j]), trainable_gap=stats(d['gaps'][t, j]),
                fixed_loss_median=float(np.median(d['losses'][f, j])),
                trainable_loss_median=float(np.median(d['losses'][t, j])))
        j5, j7 = col(d, 10**5), col(d, 10**7)
        gf, gt = d['gaps'][f, j7], d['gaps'][t, j7]
        row['terminal_paired'] = dict(
            frac_trainable_gap_larger=float(np.mean(gt > gf)),
            median_ratio_trainable_over_fixed=float(np.median(gt/gf)),
            median_ratio_ci95=boot_ci(gt/gf), wilcoxon_p=wilcoxon(gt, gf))
        for name, ids in (('fixed', f), ('trainable', t)):
            red = 1-d['gaps'][ids, j7]/d['gaps'][ids, j5]
            row[f'{name}_late_reduction_1e5_to_1e7'] = dict(
                median_relative_reduction=float(np.median(red)),
                frac_improved=float(np.mean(red > 0)))
            m5, m7 = np.median(d['gaps'][ids, j5]), np.median(d['gaps'][ids, j7])
            row[f'{name}_late_reduction_1e5_to_1e7']['reduction_of_median_gap'] = float(1-m7/m5)
        # output-weight behaviour in trainable runs
        p0, pT = d['params'][t, 0], d['params'][t, -1]
        v = d['params'][t][:, :, 4:]
        flips = np.any(np.sign(v) != np.sign(p0[:, None, 4:]), axis=(1, 2))
        bal0 = p0[:, 4:]**2-p0[:, [0, 2]]**2-p0[:, [1, 3]]**2
        balT = pT[:, 4:]**2-pT[:, [0, 2]]**2-pT[:, [1, 3]]**2
        row['trainable_output_weights'] = dict(
            v1_final=stats(pT[:, 4]), v2_final=stats(pT[:, 5]),
            runs_with_v_sign_change=int(flips.sum()),
            balance_neuron1_initial=stats(bal0[:, 0]), balance_neuron1_final=stats(balT[:, 0]),
            balance_neuron2_initial=stats(bal0[:, 1]), balance_neuron2_final=stats(balT[:, 1]),
            param_norm_final=stats(np.linalg.norm(pT, axis=1)),
            fixed_param_norm_final=stats(np.linalg.norm(d['params'][f, -1], axis=1)))
        out[cohort] = row
    # Consistency with the paper's run: fixed-mode successes among the first 1,000 He inits.
    first = select(d, 'he_random', 0)
    out['he_random']['fixed_success_first_1000'] = int(np.sum(d['seed'][first] < 1000))

    t = d['checkpoints']
    mask = t >= 10
    fig, ax = plt.subplots(figsize=(5.5, 3.8))       # He initialisation only
    f, tr = pairs(d, 'he_random')
    for m, ids in ((0, f), (1, tr)):
        band(ax, t[mask], d['margins'][ids][:, mask], MODE_COLOR[m], MODE_NAME[m])
    ax.set_xscale('log')
    ax.set_title(f"{COHORT_NAME['he_random']} ({len(f):,} matched pairs)", fontsize=10, color=INK)
    ax.set_xlabel('GD updates')
    ax.set_ylabel('Min boundary distance')
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    save(fig, 'A_gap_fixed_vs_trainable')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, cohort in zip(axes, ('he_random', 'theorem_box')):
        f, tr = pairs(d, cohort)
        x, y = d['margins'][f, -1], d['margins'][tr, -1]
        ax.scatter(x, y, s=10, color=ORANGE, alpha=.45, lw=0)
        pad = .05*(max(x.max(), y.max())-min(x.min(), y.min()))
        lo, hi = min(x.min(), y.min())-pad, max(x.max(), y.max())+pad
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls='--')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.text(lo+.8*(hi-lo), lo+.74*(hi-lo), 'equal distance', fontsize=8, color=MUTED,
                ha='center', va='center', rotation=45)
        ax.set_xlabel('Min boundary distance, fixed output weights')
        ax.set_title(f'{COHORT_NAME[cohort].split()[0]}: trainable smaller in {np.mean(y < x):.0%} of {len(x):,} pairs',
                     fontsize=10, color=INK)
    axes[0].set_ylabel('Min boundary distance, trainable output weights')
    fig.text(.5, -.02, 'Each point is one initialisation after 10⁷ GD updates (η = 0.05).',
             ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'A_paired_terminal_gap')
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- B
def analyze_B(d, plt):
    out = {}
    t = d['checkpoints']
    win = (t >= 10**5) & (t <= 10**9)
    x = np.log(np.log(t[win]))
    decs = [10**k for k in range(4, 10)]
    for cohort in ('he_random', 'theorem_box'):
        f, tr = pairs(d, cohort)
        row = dict(pairs=len(f))
        for name, ids in (('fixed', f), ('trainable', tr)):
            y = np.log(d['gaps'][ids][:, win])
            alpha = -np.polyfit(x, y.T, 1)[0]
            local = []
            for a, b in zip(decs[:-1], decs[1:]):
                ga, gb = d['gaps'][ids, col(d, a)], d['gaps'][ids, col(d, b)]
                local.append(dict(interval=f'{a:.0e}-{b:.0e}', median_local_alpha=float(np.median(
                    -(np.log(gb)-np.log(ga))/(np.log(np.log(b))-np.log(np.log(a)))))))
            gl = d['gaps'][ids]*np.log(np.maximum(t, 2))
            row[name] = dict(
                alpha_fit_1e5_1e9=stats(alpha), alpha_median_ci95=boot_ci(alpha),
                local_alpha=local,
                gap=stats(d['gaps'][ids, col(d, 10**9)]),
                gap_by_decade={str(s): float(np.median(d['gaps'][ids, col(d, s)])) for s in decs},
                gap_times_lnt_ratio_1e9_over_1e5=stats(gl[:, col(d, 10**9)]/gl[:, col(d, 10**5)]),
                reduction_of_median_gap_1e7_to_1e9=float(1-np.median(d['gaps'][ids, col(d, 10**9)]) /
                                                         np.median(d['gaps'][ids, col(d, 10**7)])))
        out[cohort] = row

    mask = t >= 10
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for r, cohort in enumerate(('he_random', 'theorem_box')):
        f, tr = pairs(d, cohort)
        for m, ids in ((0, f), (1, tr)):
            g = d['gaps'][ids][:, mask]
            band(axes[r, 0], t[mask], d['margins'][ids][:, mask], MODE_COLOR[m], MODE_NAME[m])
            band(axes[r, 1], t[mask], g*np.log(t[mask]), MODE_COLOR[m], MODE_NAME[m])
        axes[r, 0].set_ylabel('Min boundary distance')
        axes[r, 1].set_ylabel('Gap × ln t')
        for ax in axes[r]:
            ax.set_xscale('log')
            ax.axvspan(10**5, 10**9, color='#f2f1ec', zorder=-1, lw=0)
        axes[r, 0].set_title(f'{COHORT_NAME[cohort]} ({len(f)} matched pairs)', fontsize=10, color=INK)
        axes[r, 1].set_title('Flat = rate 1/ln t', fontsize=10, color=INK)
    for ax in axes[1]:
        ax.set_xlabel('GD updates')
    axes[0, 0].legend(loc='lower left', fontsize=9)
    fig.text(.5, -.01, 'Mean ± ½ std, η = 0.05, 10⁹ updates. '
             'Shaded window 10⁵–10⁹: rate fit gap ≈ C/(ln t)^α.', ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'B_rate_gap_times_lnt')
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- C
VARIANTS = [('unit', 'v = (1, −1)', ORANGE, '-'), ('balanced', 'v balanced, |v_j| = ‖(w_j, b_j)‖', AQUA, '--'),
            ('random', 'v ~ N(0, 1)', YELLOW, '-.'), ('small', 'v = 0.1·(1, −1)', MAGENTA, ':')]


def analyze_C(d, dA, plt):
    out = {}
    steps = [10**k for k in range(5, 8)]
    for cohort in ('he_random', 'theorem_box'):
        n = 2000 if cohort == 'he_random' else 32
        row = {}
        fA = select(dA, cohort, 0)
        fA = fA[dA['seed'][fA] < n]
        row['fixed_reference'] = dict(completed=len(fA), attempted=n,
                                      gap={str(s): stats(dA['gaps'][fA, col(dA, s)]) for s in steps})
        for v, *_ in VARIANTS:
            ids = select(d, cohort, 1, vinit=v)
            pT = d['params'][ids, -1]
            row[v] = dict(attempted=n, completed=len(ids),
                          gap={str(s): stats(d['gaps'][ids, col(d, s)]) for s in steps},
                          reduction_of_median_gap_1e5_to_1e7=float(
                              1-np.median(d['gaps'][ids, col(d, 10**7)])/np.median(d['gaps'][ids, col(d, 10**5)])),
                          v_sign_pattern_final={'+,-': int(np.sum((pT[:, 4] > 0) & (pT[:, 5] < 0))),
                                                'other': int(np.sum(~((pT[:, 4] > 0) & (pT[:, 5] < 0))))})
        out[cohort] = row

    t = d['checkpoints']
    mask = t >= 10
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cohort in zip(axes, ('he_random', 'theorem_box')):
        n = 2000 if cohort == 'he_random' else 32
        fA = select(dA, cohort, 0)
        fA = fA[dA['seed'][fA] < n]
        band(ax, t[mask], dA['margins'][fA][:, mask], BLUE, 'Fixed output weights')
        for v, label, color, ls in VARIANTS:
            ids = select(d, cohort, 1, vinit=v)
            band(ax, t[mask], d['margins'][ids][:, mask], color, f'Trainable, {label}', ls)
        ax.set_xscale('log')
        ax.set_xlabel('GD updates')
        ax.set_title(COHORT_NAME[cohort], fontsize=10, color=INK)
    axes[0].set_ylabel('Min boundary distance')
    axes[1].legend(loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5)
    fig.text(.45, -.03, 'Mean ± ½ std over completed runs of each variant (He: first 2,000 initialisations; box: 32). η = 0.05.',
             ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'C_output_weight_initialisation')
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- D
def analyze_D(d, dA, plt):
    out = {}
    for cohort in ('he_random', 'theorem_box'):
        n = 2000 if cohort == 'he_random' else 32
        row = {}
        for lr, src in ((.01, d), (.05, dA), (.1, d)):
            f, tr = pairs(src, cohort, lr, seeds=set(range(n)))
            j5, j7 = col(src, 10**5), col(src, 10**7)
            row[str(lr)] = dict(pairs=len(f), fixed_gap_1e7=stats(src['gaps'][f, j7]),
                                trainable_gap_1e7=stats(src['gaps'][tr, j7]),
                                fixed_reduction_of_median_1e5_to_1e7=float(
                                    1-np.median(src['gaps'][f, j7])/np.median(src['gaps'][f, j5])),
                                trainable_reduction_of_median_1e5_to_1e7=float(
                                    1-np.median(src['gaps'][tr, j7])/np.median(src['gaps'][tr, j5])),
                                frac_trainable_larger=float(np.mean(src['gaps'][tr, j7] > src['gaps'][f, j7])))
        out[cohort] = row

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    lrs = [.01, .05, .1]
    for ax, cohort in zip(axes, ('he_random', 'theorem_box')):
        for k, (m, key) in enumerate(((0, 'fixed_gap_1e7'), (1, 'trainable_gap_1e7'))):
            xs = np.arange(3)+(k-.5)*.18
            s = [out[cohort][str(lr)][key] for lr in lrs]
            med = np.array([1-q['median'] for q in s])          # margin = 1 - gap, so the IQR flips
            lo_, hi_ = np.array([1-q['q75'] for q in s]), np.array([1-q['q25'] for q in s])
            ax.vlines(xs, lo_, hi_, color=MODE_COLOR[m], lw=1.5)   # IQR bars
            ax.plot(xs, med, 'o', ms=6, color=MODE_COLOR[m], label=MODE_NAME[m])
        ax.set_xticks(range(3), [f'η = {lr:g}' for lr in lrs])
        ax.grid(axis='x', visible=False)
        pr = out[cohort]['0.05']['pairs']
        ax.set_title(f'{COHORT_NAME[cohort]} (≈{pr:,} pairs per η)', fontsize=10, color=INK)
    axes[0].set_ylabel('Min boundary distance after 10⁷ updates')
    axes[1].legend(loc='center right', fontsize=8.5)
    fig.text(.5, -.03, 'Median with interquartile range over matched pairs.', ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'D_learning_rate')
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- E
def _radius_subset(d, r):
    return {k: (v[d['radius'] == r] if k != 'checkpoints' else v) for k, v in d.items()}


def load_merged(dirs):
    """Concatenate the runs of several run E folders. They must share the checkpoint grid (same step budget)."""
    parts = [dict(np.load(x/'trajectories.npz')) for x in dirs]
    for p in parts:                       # folders written before --optimizer existed are gradient descent
        p.setdefault('optimizer', np.full(len(p['seed']), 'gd'))
    for p in parts[1:]:
        if not np.array_equal(p['checkpoints'], parts[0]['checkpoints']):
            raise ValueError('run E folders have different step budgets; pass them separately with --e-dir')
    return {k: parts[0][k] if k == 'checkpoints' else np.concatenate([p[k] for p in parts]) for k in parts[0]}


def analyze_E(d, dB, plt, optimizer='gd'):
    """Rate vs data radius r (data (-r,-1),(r,1)). Gaps are divided by r, the largest possible margin.
    r = 1 is taken from run B when results_E has no r = 1 runs and the checkpoints match (same seeds, settings)."""
    tag = '' if optimizer == 'gd' else f'_{optimizer}'
    opt_name = OPT_NAME.get(optimizer, optimizer)
    if (optimizer == 'gd' and dB is not None and not np.any(d['radius'] == 1)
            and np.array_equal(dB['checkpoints'], d['checkpoints'])):     # run B is GD: r = 1 for GD only
        dB = {**dB, 'radius': np.ones(len(dB['seed'])), 'optimizer': np.full(len(dB['seed']), 'gd')}
        d = {k: d[k] if k == 'checkpoints' else np.concatenate([d[k], dB[k]]) for k in d}
    t = d['checkpoints']
    radii = sorted(set(d['radius'].tolist()))
    T = int(t[-1])
    win = (t >= 10**5) & (t <= T)
    out = dict(steps=T, fit_window=f'1e5-{T:.0e}', radii=radii)
    for cohort in ('he_random', 'theorem_box'):
        row = {}
        for r in radii:
            dr = _radius_subset(d, r)
            f, tr = pairs(dr, cohort)
            cell = dict(pairs=len(f), attempted=int(np.sum((dr['cohort'] == cohort) & (dr['train_output'] == 0))))
            for name, ids in (('fixed', f), ('trainable', tr)):
                g = dr['gaps'][ids][:, win]/r
                ok = np.all(g > 0, 1)
                y = np.log(g[ok])
                beta = -np.polyfit(np.log(t[win]), y.T, 1)[0]            # gap ~ t^-beta
                alpha = -np.polyfit(np.log(np.log(t[win])), y.T, 1)[0]   # gap ~ (ln t)^-alpha
                cell[name] = dict(n_fit=int(ok.sum()), beta=stats(beta), alpha=stats(alpha),
                                  frac_beta_above_half=float(np.mean(beta > .5)),
                                  gap_over_r_by_decade={str(s): float(np.median(dr['gaps'][ids, col(dr, s)]/r))
                                                        for s in (10**k for k in range(3, 10)) if s <= T})
            row[f'{r:g}'] = cell
        out[cohort] = row

    cmap = plt.get_cmap('viridis')
    colors = {r: cmap(.9*i/max(1, len(radii)-1)) for i, r in enumerate(radii)}
    mask = t >= 10
    for stat in STAT_NAME:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for i, cohort in enumerate(('he_random', 'theorem_box')):
            for r in radii:
                dr = _radius_subset(d, r)
                for j, ids in enumerate(pairs(dr, cohort)):
                    if len(ids):
                        stat_band(axes[i, j], t[mask], dr['gaps'][ids][:, mask]/r, stat, colors[r],
                                  label=f'r = {r:g}', ls='--' if r == 1 else '-', lw=2.2 if r == 1 else 1.4)
            for j in range(2):
                ax = axes[i, j]
                ax.set_xscale('log'); ax.set_yscale('log')
                ax.set_title(f'{COHORT_NAME[cohort]}, {MODE_NAME[j].lower()}', fontsize=10, color=INK)
            axes[i, 0].set_ylabel(f'{GAP} ({stat.replace("meanlog", "geometric mean")})')
        for ax in axes[1]:
            ax.set_xlabel(f'{opt_name} updates')
        axes[0, 1].legend(loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5)
        fig.text(.45, -.01, f'{opt_name}, η = 0.05. Data (−r, −1), (r, 1); gap = r − min boundary distance. '
                 f'Matched pairs: {STAT_NAME[stat]}. Straight line = power law in t; nearly flat = 1/(ln t)^α.',
                 ha='center', fontsize=8.5, color=MUTED)
        fig.tight_layout()
        save(fig, f'E_rate_vs_radius{tag}{STAT_SUFFIX[stat]}')
        plt.close(fig)
    for r in radii:
        if r < 1:                      # the radii where the gap can fall like 1/t or faster
            for stat in STAT_NAME:
                res = plot_E_vs_1_over_t(_radius_subset(d, r), r, plt, opt_name, tag, stat=stat)
            out[f'r{r:g}_local_slope'] = res
    return out


def plot_E_vs_1_over_t(d, r, plt, opt_name='GD', tag='', half_window=5, stat='median'):
    """Gap / r at one radius against a 1/t reference line, and the local slope -d ln(gap)/d ln t.
    A local slope above 1 means the gap shrinks faster than 1/t. The left panels show the statistic `stat` with its
    band; the right panels always show the median local slope."""
    t = d['checkpoints']
    lt = np.log(t[1:])
    mask = t >= 10
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    out = {}
    top = 1.6
    for i, cohort in enumerate(('he_random', 'theorem_box')):
        ax, bx = axes[i]
        f, tr = pairs(d, cohort)
        centre = {}
        for m, ids in ((0, f), (1, tr)):
            g = d['gaps'][ids]/r
            centre[m] = stat_band(ax, t[mask], g[:, mask], stat, MODE_COLOR[m], label=MODE_NAME[m], lw=2)
            # local slope per run over +-half_window checkpoints (about a quarter decade each side), then median
            lg = np.log(np.where(g > 0, g, np.nan))[:, 1:]
            k = half_window
            slope = -(lg[:, 2*k:]-lg[:, :-2*k])/(lt[2*k:]-lt[:-2*k])
            ts = t[1:][k:-k]
            sm = np.nanmedian(slope, 0)
            keep = ts >= 10
            bx.plot(ts[keep], sm[keep], color=MODE_COLOR[m], label=MODE_NAME[m])
            if np.isfinite(sm[keep]).any():
                top = max(top, float(np.nanmax(sm[keep]))+.2)
            late = ts >= 10**8
            out[f'{cohort}_{["fixed", "trainable"][m]}'] = dict(
                median_local_slope_1e8_1e9=float(np.nanmedian(slope[:, late])),
                frac_runs_slope_above_1_1e8_1e9=float(np.mean(np.nanmedian(slope[:, late], 1) > 1)))
        # 1/t through the fixed-weight curve at t = 1e6
        anchor = centre[0][int(np.searchsorted(t[mask], 10**6))]
        ref = anchor*1e6/t[mask]
        ax.plot(t[mask], ref, color=INK, ls='--', lw=1.2, label='1/t (through fixed at t = 10⁶)')
        lo = np.nanmin(np.r_[centre[0], centre[1]])
        ax.set_ylim(lo/3, 1)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_ylabel(f'{GAP} ({stat.replace("meanlog", "geometric mean")})')
        ax.set_title(f'{COHORT_NAME[cohort]} ({len(f)} pairs), r = {r:g}', fontsize=10, color=INK)
        bx.axhline(1, color=INK, ls='--', lw=1.2, label='slope 1 = rate 1/t')
        bx.set_xscale('log')
        bx.set_ylabel('Local slope −d ln(gap)/d ln t')
        bx.set_title('Above the dashed line = faster than 1/t', fontsize=10, color=INK)
    for bx in axes[:, 1]:
        bx.set_ylim(-.2, top)
    for ax in axes[1]:
        ax.set_xlabel(f'{opt_name} updates')
    axes[0, 0].legend(loc='lower left', fontsize=8.5)
    axes[0, 1].legend(loc='upper left', fontsize=8.5)
    fig.text(.5, -.01, f'{opt_name}, η = 0.05. Data (−{r:g}, −1), ({r:g}, 1). Left: matched pairs, {STAT_NAME[stat]}. '
             'Right: median over runs of the slope fitted across half a decade.', ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, f'E_r{r:g}_vs_1_over_t'.replace('.', 'p')+tag+STAT_SUFFIX[stat])
    plt.close(fig)
    return out


OPT_NAME = {'gd': 'GD', 'adam': 'Adam', 'adam0': 'Adam (ε = 0)'}
OPT_COLOR = {'gd': BLUE, 'adam': AQUA, 'adam0': ORANGE}
FAST = 1e-3       # also reported: the share of runs with gap / r < FAST at the last checkpoint
TAU = 1e-4        # a preactivation is pinned at the kink when |W_j x_i + b_j| < TAU (|W_j| |x_i| + |b_j|)
GAP = r'$(\gamma^\star - \gamma_t)/\gamma^\star$'   # the gap, as the paper writes it (gamma* = r on +-r)
FAST_DROP = .75   # fast: gap / r falls by this many decades over the last two decades of steps,
FLOOR = 1e-10     # or ends below this (rounding)


def is_fast(G, t):
    """Per run: fast is decided by the rate, not by a threshold on the gap. gap / r falls by at least FAST_DROP decades
    over the last two decades of steps (mean local exponent 3/8; 1/ln t gives a drop of about 0.1, trainable output
    weights at r = 0.5 about 0.4, t^-1/2 gives 1), or ends within FLOOR of 0, where rounding makes the exponent meaningless.
    A run whose margin exceeds r (gap clearly negative) is not fast: r is the largest linear margin, and a nonlinear
    network can beat it when the other coordinates help (run F at small r / spread), so r is not its limit."""
    j = int(np.searchsorted(t, t[-1]//100))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (np.log10(G[:, j])-np.log10(G[:, -1]) >= FAST_DROP) | (np.abs(G[:, -1]) < FLOOR)


def pattern_flags(d):
    """Activation pattern of the opposite pairs, per run. A pair (point i, neuron j) is opposite when the neuron's
    output weight votes against the point's label, sign(v_j) y_i < 0 (the paper's C_i). Returns per run: the number
    of opposite pairs pinned at the kink at the last checkpoint, the number whose sign changes between checkpoints of
    the last decade (0 = frozen, as for r >= 1 in the two-neuron theory), and the number active (above TAU) at every
    checkpoint of the last decade: a neuron that stays on for a point of the other label. The last number is also
    returned restricted to the points that set the margin (distance within 1% of it) at the last checkpoint."""
    t, k, dd = d['checkpoints'], int(d['k']), int(d['d'])
    last = np.flatnonzero(t >= t[-1]/10)
    p = d['params'][:, last]                                         # (runs, checkpoints, k (d + 2))
    W = p[..., :k*dd].reshape(*p.shape[:2], k, dd)
    b = p[..., k*dd:k*dd+k]
    v = p[:, -1, k*dd+k:]
    X, y = d['X'], d['y']
    pre = np.einsum('rnd,rckd->rcnk', X, W)+b[:, :, None, :]
    scale = (np.linalg.norm(X, axis=-1)[:, None, :, None]*np.linalg.norm(W, axis=-1)[:, :, None, :]
             + np.abs(b)[:, :, None, :])
    opp = np.sign(v)[:, None, :]*y[:, :, None] < 0                   # (runs, n, k)
    with np.errstate(invalid='ignore', divide='ignore'):
        pinned = (np.abs(pre[:, -1])/np.maximum(scale[:, -1], 1e-300) < TAU) & opp
        on = np.all(pre/np.maximum(scale, 1e-300) > TAU, axis=1) & opp
    sg = pre > 0
    flips = np.any(sg[:, 1:] != sg[:, :-1], axis=1) & opp
    with np.errstate(invalid='ignore'):
        support = d['distances'][:, -1] <= 1.01*d['margins'][:, -1, None]
    return pinned.sum((1, 2)), flips.sum((1, 2)), on.sum((1, 2)), (on & support[:, :, None]).sum((1, 2))


def analyze_F(dirs, plt):
    """Run F (k = 10 neurons, disk data in R^5, n = 20, first coordinate +-r): gap / r against t per optimizer, the
    share of fast runs (see is_fast) against r, and fast and slow runs apart where both are common.
    The hyperplane x_1 = 0 separates with margin r, the largest linear margin for every dataset used."""
    groups = {}           # (optimizer, spread) -> folders; folders of one key (other radii) are merged run by run
    for x in dirs:
        z = dict(np.load(x/'trajectories.npz'))
        key = (str(z['optimizer'][0]), float(z['spread']) if 'spread' in z else 1.)
        groups.setdefault(key, []).append((x.name, z))
    runs, folder = {}, {}
    for key, lst in groups.items():
        z0 = lst[0][1]
        nr = len(z0['radius'])
        for _, z in lst[1:]:
            if not np.array_equal(z['checkpoints'], z0['checkpoints']):
                raise SystemExit(f'run F folders {[n for n, _ in lst]} have different checkpoints')
        runs[key] = {k: (np.concatenate([z[k] for _, z in lst]) if k != 'checkpoints' and np.ndim(v) and len(v) == nr
                         else v) for k, v in z0.items()}
        folder[key] = [n for n, _ in lst]
    rank = {o: i for i, o in enumerate(OPT_NAME)}
    order = sorted(runs, key=lambda k: (rank.get(k[0], len(rank)), k[0], k[1]))
    out = {}
    cells = {}
    cmap = plt.get_cmap('viridis')
    for key in order:
        opt, sp = key
        tag = '' if sp == 1 else f'_s{sp:g}'
        d = runs[key]
        t, R, st, mode = d['checkpoints'], d['radius'], d['status'], d['train_output']
        G = d['gaps']/R[:, None]
        radii = sorted(set(R.tolist()))
        colors = {r: cmap(.9*i/max(1, len(radii)-1)) for i, r in enumerate(radii)}
        T = int(t[-1])
        decs = [s for s in (10**k for k in range(3, 10)) if s <= T]
        j8, jT = col(d, T//10), len(t)-1
        fast_all = is_fast(G, t)
        _, flips, on, on_sup = pattern_flags(d)
        res = dict(folders=folder[key], spread=sp, steps=T, runs=int(len(R)),
                   completed=int((st == 0).sum()), nonfinite=int((st == 2).sum()), filter_failed=int((st == 1).sum()))
        for r in radii:
            for m in (0, 1):
                ids = np.flatnonzero((R == r) & (mode == m) & (st == 0))
                g = G[ids]
                pos = np.all(g[:, [j8, jT]] > 0, 1)
                sl = np.log10(g[pos, j8])-np.log10(g[pos, jT])
                res[f'r{r:g}_{["fixed", "trainable"][m]}'] = dict(
                    n=int(len(ids)), attempted=int(np.sum((R == r) & (mode == m))),
                    gap_over_r_median_by_decade={str(s): float(np.median(g[:, col(d, s)])) for s in decs},
                    frac_fast=float(np.mean(fast_all[ids])),
                    frac_below_FAST=float(np.mean(g[:, jT] < FAST)),
                    frac_moving=float(np.mean(flips[ids] > 0)),
                    frac_opposite_active=float(np.mean(on[ids] > 0)),
                    frac_opposite_active_at_margin=float(np.mean(on_sup[ids] > 0)),
                    median_opposite_active=float(np.median(on[ids])),
                    n_fast_active=[int(np.sum(fast_all[ids] & (on[ids] > 0))), int(np.sum(on[ids] > 0))],
                    n_fast_active_at_margin=[int(np.sum(fast_all[ids] & (on_sup[ids] > 0))), int(np.sum(on_sup[ids] > 0))],
                    frac_margin_above_r=float(np.mean(g[:, jT] < -FLOOR)),
                    log10_slope_last_decade=stats(sl) if len(sl) else None,
                    median_gap_times_ln_t={str(s): float(np.median(g[:, col(d, s)])*np.log(s)) for s in decs[-3:]})
        out[opt+tag] = res
        cells[key] = (res, radii, int(d['d']))

        mask = t >= 10
        for stat in (STAT_NAME if sp == 1 else ['median']):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
            lo = 1.
            for m, ax in enumerate(axes):
                for r in radii:
                    ids = np.flatnonzero((R == r) & (mode == m) & (st == 0))
                    c = stat_band(ax, t[mask], G[ids][:, mask], stat, colors[r], label=f'r = {r:g}',
                                  ls='--' if r == 1 else '-', lw=2.2 if r == 1 else 1.4)
                    lo = min(lo, np.nanmin(c))
                ids = np.flatnonzero((R == 1) & (mode == m) & (st == 0)) if 1 in radii else np.flatnonzero(st == 0)
                a = stat_curve(G[ids][:, mask], stat)[0][min(int(np.searchsorted(t[mask], 10**6)), mask.sum()-1)]
                ax.plot(t[mask], a*1e6/t[mask], color=INK, ls='--', lw=1, label='∝ 1/t')
                ax.plot(t[mask], a*np.log(1e6)/np.log(t[mask]), color=INK, ls=':', lw=1.3, label='∝ 1/ln t')
                ax.set_xscale('log'); ax.set_yscale('log')
                ax.set_title(MODE_NAME[m], fontsize=10, color=INK)
                ax.set_xlabel(f'{OPT_NAME.get(opt, opt)} updates')
            axes[0].set_ylim(max(lo/3, 1e-12), 1)
            axes[0].set_ylabel(f'{GAP} ({stat.replace("meanlog", "geometric mean")})')
            axes[1].legend(loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5)
            fig.text(.45, -.03, f'Run F, {OPT_NAME.get(opt, opt)}, η = {float(d["lr"][0]):g}: k = {int(d["k"])} neurons, '
                     f'n = {int(d["n"])} disk points in R^{int(d["d"])}, first coordinate ±r, the others in the ball of radius '
                     f'{sp:g}·√{int(d["d"])}. Completed runs, {STAT_NAME[stat]}. '
                     'Reference lines through the r = 1 curve at t = 10⁶.', ha='center', fontsize=8.5, color=MUTED)
            fig.tight_layout()
            save(fig, f'F_gap_vs_t_{opt}{tag}{STAT_SUFFIX[stat]}')
            plt.close(fig)

        # fast and slow runs apart, where at least one cell has both
        fr = [v['frac_fast'] for v in res.values() if isinstance(v, dict)]
        if max(fr) >= .1:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
            lo = 1.
            for m, ax in enumerate(axes):
                for r in radii:
                    ids = np.flatnonzero((R == r) & (mode == m) & (st == 0))
                    fast = fast_all[ids]
                    if fast.any():
                        lo = min(lo, np.nanmin(np.median(G[ids[fast]][:, mask], 0)))
                    for sel, ls, word in ((fast, '-', 'fast'), (~fast, '--', 'slow')):
                        if sel.any():
                            ax.plot(t[mask], np.where((c := np.median(G[ids[sel]][:, mask], 0)) > 0, c, np.nan),
                                    color=colors[r], ls=ls, lw=1.5, label=f'r = {r:g}, {word} ({sel.sum()})')
                ax.set_xscale('log'); ax.set_yscale('log')
                ax.set_ylim(max(lo/3, 1e-12), 1)
                ax.set_title(MODE_NAME[m], fontsize=10, color=INK)
                ax.set_xlabel(f'{OPT_NAME.get(opt, opt)} updates')
                ax.legend(loc='lower left', fontsize=6.5, ncol=2)
            axes[0].set_ylabel(f'{GAP} (median)')
            fig.text(.5, -.03, f'Run F, {OPT_NAME.get(opt, opt)}, spread {sp:g}. Solid: fast runs (the gap falls by ≥ {FAST_DROP:g} decades '
                     f'over the last two decades of steps, or ends below {FLOOR:g}); dashed: the rest (slow); run counts in brackets.', ha='center', fontsize=8.5, color=MUTED)
            fig.tight_layout()
            save(fig, f'F_fast_slow_{opt}{tag}')
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for opt, sp in order:
        if sp != 1:
            continue
        radii = cells[(opt, sp)][1]
        for m, (ls, mk) in enumerate((('-', 'o'), ('--', 's'))):
            ax.plot(range(len(radii)), [100*out[opt][f'r{r:g}_{["fixed", "trainable"][m]}']['frac_fast'] for r in radii],
                    color=OPT_COLOR.get(opt, INK), ls=ls, marker=mk, ms=5,
                    label=f'{OPT_NAME.get(opt, opt)}, {MODE_NAME[m].split()[0].lower()}')
    if 1 in radii:
        ax.axvline(radii.index(1), color=MUTED, lw=.8, ls=':')
    ax.set_xticks(range(len(radii)), [f'{r:g}' for r in radii])
    ax.set_xlabel('Data radius r (evenly spaced, not to scale)')
    ax.set_ylabel('Fast runs (%)')
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=8, loc='upper right')
    fig.text(.5, -.03, f'Run F: completed runs whose gap falls by ≥ {FAST_DROP:g} decades over the last two decades of steps.',
             ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'F_fast_share_vs_radius')
    plt.close(fig)

    # spread sweep: does the switch follow r, or r relative to the radius s*sqrt(d) of the other coordinates?
    spreads = sorted({sp for _, sp in order})
    opts = [o for o in dict.fromkeys(o for o, _ in order) if sum(k[0] == o for k in order) > 1]
    if opts:
        scol = {sp: cmap(.85*i/max(1, len(spreads)-1)) for i, sp in enumerate(spreads)}
        metrics = (('fast_share', 'fast runs (%)', lambda v: 100*v['frac_fast']),
                   ('stuck', 'a neuron stays on for a point\nof the other label (%)',
                    lambda v: 100*v['frac_opposite_active']),
                   ('exponent', 'local exponent, last decade (median)',
                    lambda v: v['log10_slope_last_decade']['median'] if v['log10_slope_last_decade'] else np.nan))
        for name, ylabel, fn in metrics:
            fig, axes = plt.subplots(len(opts), 4, figsize=(15, 3.1*len(opts)+.6), squeeze=False, sharex='col',
                                     sharey='row')
            for i, o in enumerate(opts):
                for sp in spreads:
                    if (o, sp) not in cells:
                        continue
                    res, radii, dd = cells[(o, sp)]
                    for m in (0, 1):
                        y = [fn(res[f'r{r:g}_{["fixed", "trainable"][m]}']) for r in radii]
                        for j, x in enumerate((np.array(radii), np.array(radii)/(sp*np.sqrt(dd)))):
                            axes[i, 2*m+j].plot(x, y, color=scol[sp], marker='o', ms=4, lw=1.4, label=f's = {sp:g}')
                for c, ax in enumerate(axes[i]):
                    ax.set_xscale('log')
                    ax.axvline(1, color=MUTED, lw=.8, ls=':')
                    if name == 'exponent':
                        ax.axhline(1, color=INK, lw=.8, ls='--')
                        ax.axhline(1/np.log(10**8.5), color=INK, lw=.8, ls=':')
                    if i == 0:
                        ax.set_title(f'{MODE_NAME[c//2]}, against {"r" if c % 2 == 0 else "r / (s√d)"}',
                                     fontsize=9.5, color=INK)
                    if i == len(opts)-1:
                        ax.set_xlabel('r' if c % 2 == 0 else 'r / (s√d)')
                axes[i, 0].set_ylabel(f'{OPT_NAME.get(o, o)}\n{ylabel}', fontsize=9)
                if name != 'exponent':
                    axes[i, 0].set_ylim(-3, 103)
            seen = {}                       # every spread, also those missing from the first row (s = 3: Adam only)
            for ax in axes.flat:
                for h, lab in zip(*ax.get_legend_handles_labels()):
                    seen.setdefault(lab, h)
            labs = sorted(seen, key=lambda q: float(q.split('=')[1]))
            axes[0, -1].legend([seen[q] for q in labs], labs, loc='center left', bbox_to_anchor=(1.02, .5),
                               fontsize=8.5, title='spread')
            fig.text(.5, -.01, 'Run F spread sweep: the other d − 1 coordinates lie in the ball of radius s·√d '
                     '(s = 1 is the original data). '+('Dashed: exponent 1 (1/t); dotted: 1/ln t at t ≈ 3·10⁸. '
                                                     if name == 'exponent' else '')+
                     'A switch set by r lines up in the first column of each pair, one set by r / (s√d) in the second.',
                     ha='center', fontsize=8.5, color=MUTED)
            fig.tight_layout()
            save(fig, f'F_spread_{name}')
            plt.close(fig)
    return out


# ----------------------------------------------------------------------------- W (width sweep)
def analyze_W(dirs, plt):
    """Width sweep: run E's data (points (-r, -1), (r, 1) in 1D) with k neurons. Per optimizer, k, r and output-weight
    mode: the share of fast runs, the local exponent over the last decade, and the activation pattern of the opposite
    pairs. The two-neuron theory predicts fast runs with a moving pattern for r < 1 and a frozen pattern with
    gap ~ 1/ln t for r >= 1.
    Fast is decided by the rate (is_fast). The pattern is open when an opposite pair changes sign in the last decade and no
    opposite pair stays active through it."""
    runs = {}
    for x in dirs:
        z = dict(np.load(x/'trajectories.npz'))
        key = (str(z['optimizer'][0]), int(z['k']))
        if key in runs:
            raise SystemExit(f'two width-sweep folders for optimizer {key[0]}, k = {key[1]}: '
                             f'{runs[key][0]} and {x.name}; pass one of them with --w-dir')
        runs[key] = (x.name, z)
    rank = {o: i for i, o in enumerate(OPT_NAME)}
    order = sorted(runs, key=lambda q: (rank.get(q[0], len(rank)), q[0], q[1]))
    opts = list(dict.fromkeys(o for o, _ in order))
    ks = sorted({k for _, k in order})
    cmap = plt.get_cmap('viridis')
    kcol = {k: cmap(.85*i/max(1, len(ks)-1)) for i, k in enumerate(ks)}
    out, cells = {}, {}
    for key in order:
        name, d = runs[key]
        opt, k = key
        t, R, st, mode = d['checkpoints'], d['radius'], d['status'], d['train_output']
        G = d['gaps']/R[:, None]
        T = int(t[-1])
        decs = [s for s in (10**e for e in range(3, 10)) if s <= T]
        j8, jT = col(d, T//10), len(t)-1
        pinned, flips, on, _ = pattern_flags(d)
        fast_all = is_fast(G, t)
        radii = sorted(set(R.tolist()))
        res = dict(folder=name, k=k, steps=T, runs=int(len(R)), completed=int((st == 0).sum()),
                   filter_failed=int((st == 1).sum()), nonfinite=int((st == 2).sum()))
        for r in radii:
            for m in (0, 1):
                ids = np.flatnonzero((R == r) & (mode == m) & (st == 0))
                g = G[ids]
                fast = fast_all[ids]
                moving = flips[ids] > 0
                active = on[ids] > 0
                open_ = moving & ~active
                pos = np.all(g[:, [j8, jT]] > 0, 1)
                sl = np.log10(g[pos, j8])-np.log10(g[pos, jT])
                sl_slow = np.log10(g[pos & ~fast, j8])-np.log10(g[pos & ~fast, jT])

                def share(a, sel):
                    return float(np.mean(a[sel])) if sel.any() else None
                res[f'r{r:g}_{["fixed", "trainable"][m]}'] = dict(
                    n=int(len(ids)), attempted=int(np.sum((R == r) & (mode == m))),
                    frac_fast=float(np.mean(fast)) if len(ids) else np.nan,
                    frac_below_FAST=float(np.mean(g[:, jT] < FAST)) if len(ids) else np.nan,
                    gap_over_r_median_by_decade={str(s): float(np.median(g[:, col(d, s)])) for s in decs},
                    log10_slope_last_decade=stats(sl) if len(sl) else None,
                    log10_slope_last_decade_slow=stats(sl_slow) if len(sl_slow) else None,
                    frac_pinned_opposite=share(pinned[ids] > 0, np.ones(len(ids), bool)),
                    frac_moving=share(moving, np.ones(len(ids), bool)),
                    frac_opposite_active=share(active, np.ones(len(ids), bool)),
                    frac_open=share(open_, np.ones(len(ids), bool)),
                    frac_open_among_fast=share(open_, fast), frac_open_among_slow=share(open_, ~fast),
                    frac_fast_among_open=share(fast, open_), frac_fast_among_not_open=share(fast, ~open_))
        out[f'{opt}_k{k}'] = res
        cells[key] = (res, radii)

    # gap / r against t: one figure per optimizer, a row per width
    for opt in opts:
        kk = [k for o, k in order if o == opt]
        fig, axes = plt.subplots(len(kk), 2, figsize=(11, 3.3*len(kk)+.5), squeeze=False, sharey=True)
        for i, k in enumerate(kk):
            d = runs[(opt, k)][1]
            t, R, st, mode = d['checkpoints'], d['radius'], d['status'], d['train_output']
            G = d['gaps']/R[:, None]
            radii = cells[(opt, k)][1]
            colors = {r: cmap(.9*q/max(1, len(radii)-1)) for q, r in enumerate(radii)}
            mask = t >= 10
            for m, ax in enumerate(axes[i]):
                for r in radii:
                    ids = np.flatnonzero((R == r) & (mode == m) & (st == 0))
                    if len(ids):
                        stat_band(ax, t[mask], G[ids][:, mask], 'median', colors[r], label=f'r = {r:g}',
                                  ls='--' if r == 1 else '-', lw=2.2 if r == 1 else 1.4)
                ids = np.flatnonzero((R == 1) & (mode == m) & (st == 0)) if 1 in radii else np.flatnonzero(st == 0)
                if len(ids):
                    a = stat_curve(G[ids][:, mask], 'median')[0][min(int(np.searchsorted(t[mask], 10**6)),
                                                                     mask.sum()-1)]
                    ax.plot(t[mask], a*1e6/t[mask], color=INK, ls='--', lw=1, label='∝ 1/t')
                    ax.plot(t[mask], a*np.log(1e6)/np.log(t[mask]), color=INK, ls=':', lw=1.3, label='∝ 1/ln t')
                ax.set_xscale('log'); ax.set_yscale('log')
                ax.set_ylim(1e-12, 1)
                ax.set_title(f'k = {k}, {MODE_NAME[m].lower()}', fontsize=10, color=INK)
            axes[i, 0].set_ylabel(f'{GAP} (median)')
        for ax in axes[-1]:
            ax.set_xlabel(f'{OPT_NAME.get(opt, opt)} updates')
        axes[0, 1].legend(loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5)
        fig.text(.45, -.01, f'Width sweep, {OPT_NAME.get(opt, opt)}, η = 0.05: data (−r, −1), (r, 1), k neurons. '
                 f'Completed runs, {STAT_NAME["median"]}. Reference lines through the r = 1 curve at t = 10⁶.',
                 ha='center', fontsize=8.5, color=MUTED)
        fig.tight_layout()
        save(fig, f'W_gap_vs_t_{opt}')
        plt.close(fig)

    # summaries against r, a line per width: fast share, exponent, and how often the pattern is still moving
    metrics = (('fast_share', 'fast runs (%)', lambda v: 100*v['frac_fast']),
               ('exponent', 'local exponent, last decade (median)',
                lambda v: v['log10_slope_last_decade']['median'] if v['log10_slope_last_decade'] else np.nan),
               ('pattern', 'runs (%)', lambda v: 100*v['frac_open'] if v['frac_open'] is not None else np.nan))
    for name, ylabel, fn in metrics:
        fig, axes = plt.subplots(len(opts), 2, figsize=(11, 3.2*len(opts)+.6), squeeze=False, sharey=True)
        for i, o in enumerate(opts):
            for k in ks:
                if (o, k) not in cells:
                    continue
                res, radii = cells[(o, k)]
                x = np.arange(len(radii))
                for m, ax in enumerate(axes[i]):
                    v = [res[f'r{r:g}_{["fixed", "trainable"][m]}'] for r in radii]
                    ax.plot(x, [fn(c) for c in v], color=kcol[k], marker='o', ms=4, lw=1.5, label=f'k = {k}')
                    if name == 'pattern':
                        ax.plot(x, [100*c['frac_fast'] for c in v], color=kcol[k], marker='s', ms=3, lw=1, ls='--',
                                label=f'k = {k}, fast')
            for m, ax in enumerate(axes[i]):
                ax.set_xticks(range(len(radii)), [f'{r:g}' for r in radii])
                if 1 in radii:
                    ax.axvline(radii.index(1), color=MUTED, lw=.8, ls=':')
                if name == 'exponent':
                    ax.axhline(1, color=INK, lw=.8, ls='--')
                    ax.axhline(np.log10(9/8), color=INK, lw=.8, ls=':')
                else:
                    ax.set_ylim(-3, 103)
                ax.set_title(f'{OPT_NAME.get(o, o)}, {MODE_NAME[m].lower()}', fontsize=10, color=INK)
            axes[i, 0].set_ylabel(ylabel)
        for ax in axes[-1]:
            ax.set_xlabel('Data radius r (evenly spaced, not to scale)')
        axes[0, 1].legend(loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5)
        note = {'fast_share': f'Fast: the gap falls by ≥ {FAST_DROP:g} decades over the last two decades of steps, '
                              f'or ends below {FLOOR:g}.',
                'exponent': 'Median of log10 gap(t/10) − log10 gap(t) at the last checkpoint t, runs with positive gaps. '
                            'Dashed: 1 (gap ∝ 1/t); dotted: gap ∝ 1/ln t over 10⁸–10⁹.',
                'pattern': 'Solid: open pattern, an opposite pair (sign(v_j) y_i < 0) changes sign in the last decade '
                           'and none stays active through it. Dashed: fast runs, as in W_fast_share.'}
        fig.text(.45, -.01, f'Width sweep: data (−r, −1), (r, 1), k neurons. {note[name]}', ha='center',
                 fontsize=8.5, color=MUTED)
        fig.tight_layout()
        save(fig, f'W_{name}')
        plt.close(fig)
    return out


T_CASES = {   # name: label. The paper's data, then one property changed at a time (run_factors.py)
    'sym1d': '±r (paper)', 'asym1d': '−0.8r, 1.2r',
    'extra3': 'extra point at 3r', 'extra2': 'extra point at 2r', 'extra1.5': 'extra point at 1.5r',
    'extra1.2': 'extra point at 1.2r',
    'many1d': '20 points, 1D', 'sym5d': '±r on an axis of R⁵', 'two5d': '2 generic points, R⁵',
    'disk': '20 points, R⁵'}


def t_prediction(case, r):
    """Hand calculations (not proofs). Extra positive point at q r, r < 1: gap ~ t^-p with p = min(1, (q - 1) / 2),
    on top of the 1/ln t drift. Asymmetric pair -0.8r, 1.2r with r >= 1.03: each neuron is active on its own point only,
    and the limit of that pattern has f(0) != 0, so the gap tends to a constant instead of to 0."""
    if case.startswith('extra') and r < 1:
        return {'power': min(1., (float(case[5:])-1)/2)}
    if case == 'asym1d' and .96*r*r >= 1:
        a, b = 1.2*r, .8*r
        x = (1/(1+b*b)-1/(1+a*a))/(a/(1+a*a)+b/(1+b*b))
        return {'limit_gap_over_best': ((a-b)/2-x)/r}
    return {}


def analyze_T(folder, plt):
    """Two neurons, GD, fixed output weights: the paper's data (-r, -1), (r, 1) and variants that change one property at
    a time (asymmetry, an extra point, more points, dimension). Gap = (largest linear margin - margin) / largest linear
    margin. Per case and r: share of fast runs (is_fast), decay over the last two decades and the final gap."""
    files = {}
    for f in sorted(Path(folder).glob('*.npz')):
        m = re.fullmatch(r'(.+)_r([0-9.]+)', f.stem)
        if m and m[1] in T_CASES:
            files[(m[1], float(m[2]))] = f
    if not files:
        return None
    out, G = {}, {}
    for (case, r), f in sorted(files.items(), key=lambda q: (list(T_CASES).index(q[0][0]), q[0][1])):
        d = np.load(f)
        t, best = d['t'], d['best']
        g = (best[:, None]-d['margin'])/best[:, None]
        G[(case, r)] = (t, g)
        j7, j8 = int(np.searchsorted(t, t[-1]//100)), int(np.searchsorted(t, t[-1]//10))
        with np.errstate(invalid='ignore', divide='ignore'):
            dec = np.log10(g[:, j8])-np.log10(g[:, -1])
            dec2 = np.log10(g[:, j7])-np.log10(g[:, j8])
        pos = g[:, -1] > 0
        out.setdefault(case, {})[f'r{r:g}'] = dict(
            n=int(len(g)), tried=int(np.size(d['tried'])), steps=float(t[-1]),
            frac_fast=float(np.mean(is_fast(g, t) & (g[:, -1] > -FLOOR))),
            frac_margin_above_best=float(np.mean(g[:, -1] < -FLOOR)),
            log10_drop_last_decade=stats(dec[pos]) if pos.any() else None,
            log10_drop_previous_decade=stats(dec2[pos]) if pos.any() else None,
            gap_over_best_final=stats(g[:, -1]),
            hand_prediction=t_prediction(case, r) or None)
    radii = sorted({r for _, r in files})
    rows = [r for r in (.5, 1.1) if any((c, r) in G for c in T_CASES)]
    cols = (('Asymmetry', ['asym1d'], [BLUE]),
            ('Distance to the next point', ['extra3', 'extra2', 'extra1.5', 'extra1.2'],
             ['#9cc3ef', '#5b9be3', '#2a6fc4', '#173f75']),        # one hue, darker = closer point
            ('More points, more dimensions', ['many1d', 'sym5d', 'two5d', 'disk'], [BLUE, ORANGE, AQUA, YELLOW]))
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.3*len(rows)+.7), sharex=True, sharey='row', squeeze=False)
    for i, r in enumerate(rows):
        for jcol, (title, cases, colors) in enumerate(cols):
            ax = axes[i, jcol]
            for case, c, ls, lw in [('sym1d', INK, '--', 1.3)]+[(q, cc, '-', 1.8) for q, cc in zip(cases, colors)]:
                if (case, r) not in G:
                    continue
                t, g = G[(case, r)]
                k = t >= 1e3
                med = np.median(g, 0)
                ax.plot(t[k], np.where(med[k] > 0, med[k], np.nan), color=c, ls=ls, lw=lw, label=T_CASES[case])
            if ('sym1d', r) in G:          # reference rates through the paper's case at t = 10^6
                t, g = G[('sym1d', r)]
                k = t >= 1e5
                y0 = np.median(g, 0)[int(np.searchsorted(t, 1e6))]
                ref = (y0*1e6/t[k], '∝ 1/t') if r < 1 else (y0*np.log(1e6)/np.log(t[k]), '∝ 1/ln t')
                ax.plot(t[k], ref[0], color=MUTED, ls=':', lw=1, label=ref[1])
            ax.set_xscale('log')
            ax.set_yscale('log')
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK)
            if jcol == 0:
                ax.set_ylabel(f'r = {r:g}\nmedian {GAP}')
            if i == len(rows)-1:
                ax.set_xlabel('step t')
            if i == 0 or jcol == 0:
                ax.legend(fontsize=8, loc='lower left')
    fig.text(.5, -.01, 'Two neurons, GD, η = 0.05, fixed output weights; 100 completed runs per curve. Dashed: the '
             'paper\'s data (−r, −1), (r, 1); each other curve changes one property of it ("generic" points change '
             'two). Dotted: reference rate through the dashed curve at t = 10⁶.', ha='center', fontsize=8.5,
             color=MUTED, wrap=True)
    fig.tight_layout()
    save(fig, 'T_factors')
    plt.close(fig)

    # fast share and decay against r, one panel per factor
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey='row')
    x = np.arange(len(radii))
    for jcol, (title, cases, colors) in enumerate(cols):
        for case, c, ls in [('sym1d', INK, '--')]+[(q, cc, '-') for q, cc in zip(cases, colors)]:
            v = [out.get(case, {}).get(f'r{r:g}') for r in radii]
            axes[0, jcol].plot(x, [100*q['frac_fast'] if q else np.nan for q in v], color=c, ls=ls, marker='o', ms=4,
                               lw=1.5, label=T_CASES[case])
            axes[1, jcol].plot(x, [q['log10_drop_last_decade']['median'] if q and q['log10_drop_last_decade']
                                   else np.nan for q in v], color=c, ls=ls, marker='o', ms=4, lw=1.5)
        axes[0, jcol].set_title(title, fontsize=10, color=INK)
        axes[0, jcol].legend(fontsize=8, loc='upper right')
        for ax in axes[:, jcol]:
            ax.axvline(radii.index(1) if 1 in radii else np.nan, color=MUTED, lw=.8, ls=':')
        axes[1, jcol].axhline(1, color=MUTED, lw=.8, ls='--')
        axes[1, jcol].axhline(np.log10(9/8), color=MUTED, lw=.8, ls=':')
        axes[1, jcol].set_xticks(x, [f'{r:g}' for r in radii])
        axes[1, jcol].set_xlabel('data radius r (evenly spaced, not to scale)')
    axes[0, 0].set_ylim(-3, 103)
    axes[0, 0].set_ylabel('fast runs (%)')
    axes[1, 0].set_ylabel('decades the gap falls,\n10⁸ → 10⁹ (median)')
    fig.text(.5, -.01, f'Two neurons, GD, fixed output weights. Fast: the gap falls by ≥ {FAST_DROP:g} decades over '
             f'the last two decades of steps, or ends below {FLOOR:g}. Dashed: 1 decade (gap ∝ 1/t); dotted: '
             f'gap ∝ 1/ln t.', ha='center', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'T_factors_vs_r')
    plt.close(fig)
    return out


def main():
    global TEX
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', action='store_true',
                    help='also write editable pgfplots/TikZ figures to figures/tikz/ and figures/figures.tex')
    ap.add_argument('--e-dir', nargs='+', default=None,
                    help='run E result folders to merge (same step budget). Default: every results_E*/ folder')
    ap.add_argument('--w-dir', nargs='+', default=None,
                    help='width-sweep folders, one per optimizer and k. Default: every results_W*/ folder')
    ap.add_argument('--t-dir', default='results_T',
                    help='two-neuron factor experiment folder (run_factors.py output). Default: results_T')
    ap.add_argument('--only', nargs='+', choices=list('ABCDEFWT'), default=None,
                    help='analyse only these runs; their entries replace those in the existing summary.json')
    args = ap.parse_args()
    want = set(args.only or 'ABCDEFWT')
    TEX = args.tex
    plt = setup()
    summary = {}
    dA = load('A') if want & set('ABCD') else None
    if dA is not None:
        if 'A' in want:
            summary['A_main'] = analyze_A(dA, plt)
        for exp, fn in (('B', analyze_B), ('C', analyze_C), ('D', analyze_D)):
            d = load(exp) if exp in want else None
            if d is None:
                continue
            summary[{'B': 'B_rate', 'C': 'C_output_init', 'D': 'D_learning_rate'}[exp]] = (
                fn(d, plt) if exp == 'B' else fn(d, dA, plt))
    e_dirs = [Path(x) for x in args.e_dir] if args.e_dir else sorted(ROOT.glob('results_E*'))
    e_dirs = [x for x in e_dirs if (x/'trajectories.npz').exists()] if 'E' in want else []
    if e_dirs:
        dE = load_merged(e_dirs)
        dB = load('B')
        for opt in sorted(set(dE['optimizer'].tolist())):      # GD and Adam are analysed separately
            key = 'E_radius' if opt == 'gd' else f'E_radius_{opt}'
            summary[key] = analyze_E({k: v if k == 'checkpoints' else v[dE['optimizer'] == opt]
                                      for k, v in dE.items()}, dB, plt, opt)
            summary[key]['folders'] = [x.name for x in e_dirs]
    f_dirs = [x for x in sorted(ROOT.glob('results_F*')) if (x/'trajectories.npz').exists()] if 'F' in want else []
    if f_dirs:
        summary['F_wide'] = analyze_F(f_dirs, plt)
    w_dirs = [Path(x) for x in args.w_dir] if args.w_dir else sorted(ROOT.glob('results_W*'))
    w_dirs = [x for x in w_dirs if (x/'trajectories.npz').exists()] if 'W' in want else []
    if w_dirs:
        summary['W_width'] = analyze_W(w_dirs, plt)
    if 'T' in want and (ROOT/args.t_dir).is_dir():
        res = analyze_T(ROOT/args.t_dir, plt)
        if res:
            summary['T_factors'] = res
    metas = {exp: ROOT/f'results_{exp}'/'meta.json' for exp in 'ABCD' if exp in want}
    metas.update({x.name: x/'meta.json' for x in e_dirs+f_dirs+w_dirs})
    for exp, m in metas.items():
        if m.exists():
            meta = json.loads(m.read_text())
            summary.setdefault('run_info', {})[exp] = {k: meta.get(k) for k in (
                'runs', 'completed', 'filter_failed', 'nonfinite', 'steps', 'radii', 'train_seconds',
                'measure_seconds', 'workers')}
    if TEX:
        write_tex()
    if args.only and (ROOT/'summary.json').exists():          # keep the entries of the runs not analysed now
        old = json.loads((ROOT/'summary.json').read_text())
        old.update({k: v for k, v in summary.items() if k != 'run_info'})
        old.setdefault('run_info', {}).update(summary.get('run_info', {}))
        summary = old
    (ROOT/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == '__main__':
    main()
