"""Figures for the paper's Experiments section, drawn from summary.json alone (no raw results needed).

Run: python paper_figures.py   ->  figures/paper_*.png|pdf, drawn at printed size for \\includegraphics

paper_width_fast_share  share of fast runs against r, one line per width; GD | Adam, fixed output weights, data +-r
                        in 1D (summary entry W_width).
paper_wide_fast_share   share of fast runs against r for 10 neurons on 20 points in R^5, GD | Adam, one line per
                        scale s of the other coordinates; fixed output weights (summary entry F_wide).
"""
import json

import numpy as np

import analyze as A


RADII = [0.5, 0.9, 0.95, 1, 1.05, 1.1, 2]        # main-body range; evenly spaced on the x-axis


PRINT = {'font.size': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
         'lines.markersize': 3, 'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
         'mathtext.fontset': 'stix'}
# Drawn at printed size (column 3.25 in, page 6.75 in, ICML) in a Times-like font, for \\includegraphics without scaling.
# No pgfplots version: matplot2tikz loses the small legend fonts, and the legends then cover the curves.


def save_pdf(fig, name):
    tex, A.TEX = A.TEX, False
    A.save(fig, name)
    A.TEX = tex


OPTS = ('gd', 'adam')       # the paper reports GD and Adam (default epsilon); Adam with epsilon = 0 is not in the paper


def _shared_legend(fig, axes, title=None):
    seen = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    axes[-1].legend(seen.values(), seen.keys(), loc='center left', bbox_to_anchor=(1.02, .5), title=title,
                    title_fontsize=6.5, frameon=False)


def width_fast_share(s, plt):
    """Fast share against r (evenly spaced), one line per width, fixed output weights, data +-r in 1D; GD | Adam."""
    w = s['W_width']
    radii = sorted({float(k[1:].split('_')[0]) for k in w['gd_k2'] if k.endswith('_fixed')})
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, len(OPTS), figsize=(6.75, 2.1), sharey=True)
        x = np.arange(len(radii))
        for ax, o in zip(axes, OPTS):
            ks = sorted(int(g.split('_k')[1]) for g in w if g.startswith(f'{o}_k'))
            cmap = plt.get_cmap('viridis')
            for i, k in enumerate(ks):
                v = [w[f'{o}_k{k}'].get(f'r{r:g}_fixed') for r in radii]
                ax.plot(x, [100*c['frac_fast'] if c else np.nan for c in v], color=cmap(.85*i/max(1, len(ks)-1)),
                        marker='o', lw=1.3, label=f'{k} neurons')
            ax.axvline(radii.index(1), color=A.MUTED, lw=.7, ls=':')
            ax.set_xticks(x, [f'{r:g}' for r in radii])
            ax.set_title(A.OPT_NAME.get(o, o))
            ax.set_xlabel('data radius $r$ (evenly spaced)')
            ax.grid(alpha=.3, lw=.5)
            ax.set_axisbelow(True)
        axes[0].set_ylim(-3, 103)
        axes[0].set_ylabel('fast runs (%)')
        _shared_legend(fig, axes)
        fig.tight_layout()
        save_pdf(fig, 'paper_width_fast_share')
        plt.close(fig)


def wide_fast_share(s, plt):
    """Fast share against r (log scale) for 10 neurons on 20 points in R^5, one line per scale of the other
    coordinates, fixed output weights; GD | Adam."""
    f = s['F_wide']
    spreads = sorted({float(v['spread']) for k, v in f.items() if k.split('_')[0] in OPTS})
    cmap = plt.get_cmap('viridis')
    scol = {sp: cmap(.85*i/max(1, len(spreads)-1)) for i, sp in enumerate(spreads)}
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, len(OPTS), figsize=(6.75, 2.1), sharey=True)
        for ax, o in zip(axes, OPTS):
            for sp in spreads:
                g = next((name for name, v in f.items() if name.split('_')[0] == o and float(v['spread']) == sp), None)
                if g is None:
                    continue
                cells = sorted((float(k[1:].split('_')[0]), v) for k, v in f[g].items()
                               if k.startswith('r') and k.endswith('_fixed') and isinstance(v, dict))
                ax.plot([r for r, _ in cells], [100*v['frac_fast'] for _, v in cells], color=scol[sp], marker='o',
                        lw=1.3, label=f'$s = {sp:g}$')
            ax.set_xscale('log')
            ax.set_xticks([.1, .2, .5, 1, 2, 5], ['0.1', '0.2', '0.5', '1', '2', '5'])
            ax.minorticks_off()
            ax.axvline(1, color=A.MUTED, lw=.7, ls=':')
            ax.set_title(A.OPT_NAME.get(o, o))
            ax.set_xlabel('data radius $r$')
            ax.grid(alpha=.3, lw=.5)
            ax.set_axisbelow(True)
        axes[0].set_ylim(-3, 103)
        axes[0].set_ylabel('fast runs (%)')
        _shared_legend(fig, axes, title='scale of the\nother coordinates')
        fig.tight_layout()
        save_pdf(fig, 'paper_wide_fast_share')
        plt.close(fig)


def rate_two_neurons(plt, band=.5):
    """Gap / r against steps for two neurons on +-r (GD, fixed output weights), one line per radius, with 1/t and 1/ln t
    references. Below r = 1 only the fast runs (A.is_fast) are averaged; for r >= 1 no run is fast and all runs are.
    Line: mean of log10(gap / r), i.e. the geometric mean; band: +- `band` std of log10(gap / r). A plain mean +- std does
    not fit these gaps: their std exceeds their mean, so the band would cross zero. Needs
    results_compact/results_W_k2_gd.npz (per-run gaps, not divided by r). One column."""
    d = np.load(A.ROOT/'results_compact'/'results_W_k2_gd.npz')
    t = d['checkpoints']
    k = t >= 1e3
    style = {0.5: ('#173f75', '-'), 0.9: ('#2a6fc4', '-'), 0.95: ('#8fbbef', '-'),    # r < 1: blues, lighter towards 1
             1.0: ('#f4a77e', '-'), 1.05: ('#eb6834', (0, (4, 2))), 2.0: ('#9c3a10', '-')}  # r >= 1: oranges
    with plt.rc_context(PRINT):
        fig, ax = plt.subplots(figsize=(3.25, 2.45))
        mean = {}
        for r in sorted(np.unique(d['radius'])):
            g = d['gap'][(d['radius'] == r) & (d['train_output'] == 0)]/r
            fast = A.is_fast(g, t)
            lg = np.log10(g[fast] if fast.any() else g)
            m, sd = lg.mean(0), lg.std(0)
            mean[float(r)] = 10**m
            c, ls = style[float(r)]
            ax.plot(t[k], 10**m[k], color=c, ls=ls, lw=1.4, label=f'$r = {r:g}$')
            ax.fill_between(t[k], 10**(m-band*sd)[k], 10**(m+band*sd)[k], color=c, alpha=.15, lw=0)
        j = int(np.searchsorted(t, 1e6))
        kk = t >= 1e5
        ax.plot(t[kk], mean[0.5][j]*1e6/t[kk], color=A.MUTED, ls=':', lw=1, label=r'$\propto 1/t$')
        ax.plot(t[kk], mean[2.0][j]*np.log(1e6)/np.log(t[kk]), color=A.MUTED, ls='--', lw=1, label=r'$\propto 1/\ln t$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('step $t$')
        ax.set_ylabel(A.GAP)
        ax.legend(loc='lower left', ncol=2)
        fig.tight_layout()
        save_pdf(fig, 'paper_rate_two_neurons')
        plt.close(fig)


def rate_histogram(plt, skip=(1.05,)):
    """Per-run decay of the gap over the last two decades of training, log10 gap(1e7) - log10 gap(1e9), for two neurons
    on +-r (GD, fixed output weights): one stacked panel per radius, bars split at the fast cut (A.FAST_DROP), with the
    values of 1/ln t and 1/t marked. Runs that end within A.FLOOR of 0 (counted fast) are put in the last bin.
    Needs results_compact/results_W_k2_gd.npz. One column."""
    d = np.load(A.ROOT/'results_compact'/'results_W_k2_gd.npz')
    t = d['checkpoints']
    j7 = int(np.searchsorted(t, t[-1]//100))
    radii = [r for r in sorted(float(r) for r in np.unique(d['radius'])) if r not in skip]   # r = 1.05 looks like r = 1
    edges = np.arange(-.3, 3.45, .1)
    lnt = np.log10(np.log(t[-1])/np.log(t[j7]))           # 1/ln t over the window: about 0.11 decades
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(len(radii), 1, figsize=(3.25, .52*len(radii)+.75), sharex=True, sharey=True)
        for ax, r in zip(axes, radii):
            g = d['gap'][(d['radius'] == r) & (d['train_output'] == 0)]/r
            with np.errstate(invalid='ignore', divide='ignore'):
                x = np.log10(g[:, j7])-np.log10(g[:, -1])
            floor = np.abs(g[:, -1]) < A.FLOOR
            x = np.clip(np.where(floor | ~np.isfinite(x), edges[-1], x), edges[0], edges[-1]-1e-9)
            h, _ = np.histogram(x, edges)
            share = 100*h/len(g)
            mid = (edges[:-1]+edges[1:])/2
            fast_bin = edges[:-1] >= A.FAST_DROP-1e-9
            ax.bar(mid[~fast_bin], share[~fast_bin], width=.1, color=A.ORANGE, lw=0)
            ax.bar(mid[fast_bin], share[fast_bin], width=.1, color=A.BLUE, lw=0)
            for v, ls in ((lnt, ':'), (2, ':'), (A.FAST_DROP, '--')):
                ax.axvline(v, color=A.MUTED, lw=.8, ls=ls)
            nf = int(np.sum(A.is_fast(g, t)))
            ax.text(.99, .9, f'$r = {r:g}$:  {round(100*nf/len(g))}% fast', transform=ax.transAxes, ha='right',
                    va='top', fontsize=7, color=A.INK)
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 50, 100])
            ax.grid(axis='x', visible=False)
            ax.set_axisbelow(True)
        top = axes[0]
        for v, lab in ((lnt, r'$1/\ln t$'), (A.FAST_DROP, 'cut'), (2, r'$1/t$')):
            top.text(v, 112, lab, ha='center', va='bottom', fontsize=7, color=A.MUTED)
        axes[len(radii)//2].set_ylabel('runs (%)')
        axes[-1].set_xlim(edges[0], edges[-1])
        axes[-1].set_xlabel(r'decades the gap falls from $t = 10^7$ to $10^9$')
        fig.tight_layout(h_pad=.3)
        save_pdf(fig, 'paper_rate_histogram')
        plt.close(fig)


def factors_fast_share(s, plt):
    """Share of fast runs against r, one panel per departure from the theory's setting (GD), with the theory's case
    (2 neurons on +-r, fixed output weights) dashed in every panel. Full page width, 2 x 3 grid."""
    W, T, F = s['W_width'], s['T_factors'], s['F_wide']

    def series(cells, fmt):
        return {r: 100*cells[fmt(r)]['frac_fast'] for r in RADII if fmt(r) in cells}

    w = lambda k, m='fixed': series(W[f'gd_k{k}'], lambda r: f'r{r:g}_{m}')
    tf = lambda c: series(T[c], lambda r: f'r{r:g}')
    base = w(2)
    cmap = plt.get_cmap('viridis')
    panels = (
        ('Asymmetry', [('$-0.8r$ and $1.2r$', tf('asym1d'), A.BLUE)]),
        ('More points (1D)', [(f'extra point at {q}r', tf(f'extra{q}'), c) for q, c in
                              (('3', '#9cc3ef'), ('2', '#5b9be3'), ('1.5', '#2a6fc4'), ('1.2', '#173f75'))]
         + [('20 points', tf('many1d'), A.ORANGE)]),
        ('Width (1D)', [(f'{k} neurons', w(k), cmap(.85*i/4)) for i, k in enumerate((3, 4, 10, 100), 1)]),
        ('Dimension ($\\mathbb{R}^5$)', [('±r on an axis', tf('sym5d'), A.BLUE), ('2 generic points', tf('two5d'), A.ORANGE),
                            ('20 points', tf('disk'), A.AQUA),
                            ('10 neurons, 20 points', series(F['gd'], lambda r: f'r{r:g}_fixed'), A.YELLOW)]),
        ('Output layer', [('trainable output weights', w(2, 'trainable'), A.BLUE)]))
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.3), sharey=True)
        for ax, (title, lines) in zip(axes.flat, panels):
            for label, ser, c, ls, lw in [('theory', base, A.INK, '--', 1.1)]+[(a, b, cc, '-', 1.3) for a, b, cc in lines]:
                rs = sorted(ser)
                ax.plot([RADII.index(r) for r in rs], [ser[r] for r in rs], color=c, ls=ls, lw=lw, marker='o',
                        label=label, zorder=4 if label == 'theory' else 3)    # theory on top: its 0% must stay visible
            ax.axvline(RADII.index(1), color=A.MUTED, lw=.7, ls=':')
            ax.set_xticks(range(len(RADII)), [f'{r:g}' for r in RADII])
            ax.set_title(title, color=A.INK)
            ax.legend(loc='upper right')
        axes.flat[-1].remove()
        for ax in axes[1]:
            ax.set_xlabel('data radius r (evenly spaced)')
        axes[0, 2].set_xlabel('data radius r (evenly spaced)')
        axes[0, 0].set_ylim(-3, 103)
        for ax in axes[:, 0]:
            ax.set_ylabel('fast runs (%)')
        fig.tight_layout()
        save_pdf(fig, 'paper_factors_fast_share')
        plt.close(fig)


def main():
    A.TEX = True
    plt = A.setup()
    s = json.loads((A.ROOT/'summary.json').read_text())
    width_fast_share(s, plt)
    wide_fast_share(s, plt)
    rate_two_neurons(plt)
    rate_histogram(plt)
    factors_fast_share(s, plt)


if __name__ == '__main__':
    main()
