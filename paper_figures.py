"""Figures for the paper's Experiments section, drawn from summary.json alone (no raw results needed).

Run: python paper_figures.py   ->  figures/paper_*.png|pdf and figures/tikz/paper_*.tex (pgfplots, via matplot2tikz)

paper_width_fast_share  share of fast runs against r, one line per width; GD, fixed output weights, data +-r in 1D
                        (summary entry W_width).
paper_wide_fast_share   share of fast runs against r for 10 neurons on 20 points in R^5, one panel per optimizer and
                        one line per scale s of the other coordinates; fixed output weights (summary entry F_wide).
"""
import json

import numpy as np

import analyze as A


def width_fast_share(s, plt):
    w = s['W_width']
    ks = sorted(int(g.split('_k')[1]) for g in w if g.startswith('gd_k'))
    radii = sorted({float(k[1:].split('_')[0]) for k in w['gd_k2'] if k.endswith(('_fixed', '_trainable'))})
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(radii))
    for i, k in enumerate(ks):
        v = [w[f'gd_k{k}'].get(f'r{r:g}_fixed') for r in radii]
        ax.plot(x, [100*c['frac_fast'] if c else np.nan for c in v], color=cmap(.85*i/max(1, len(ks)-1)),
                marker='o', ms=4, lw=1.6, label=f'{k} neurons')
    ax.axvline(radii.index(1), color=A.MUTED, lw=.8, ls=':')
    ax.set_xticks(x, [f'{r:g}' for r in radii])
    ax.set_ylim(-3, 103)
    ax.set_xlabel('data radius r (evenly spaced, not to scale)')
    ax.set_ylabel('fast runs (%)')
    ax.legend(fontsize=8.5, loc='upper right')
    fig.tight_layout()
    A.save(fig, 'paper_width_fast_share')
    plt.close(fig)


def wide_fast_share(s, plt):
    f = s['F_wide']
    opts = [o for o in ('gd', 'adam', 'adam0') if o in f]
    spreads = sorted({float(v['spread']) for v in f.values()})
    cmap = plt.get_cmap('viridis')
    scol = {sp: cmap(.85*i/max(1, len(spreads)-1)) for i, sp in enumerate(spreads)}
    fig, axes = plt.subplots(1, len(opts), figsize=(4*len(opts)+1.2, 3.3), sharey=True, squeeze=False)
    for ax, o in zip(axes[0], opts):
        for sp in spreads:
            g = next((name for name, v in f.items() if name.split('_')[0] == o and float(v['spread']) == sp), None)
            if g is None:
                continue
            cells = sorted((float(k[1:].split('_')[0]), v) for k, v in f[g].items()
                           if k.startswith('r') and k.endswith('_fixed') and isinstance(v, dict))
            ax.plot([r for r, _ in cells], [100*v['frac_fast'] for _, v in cells], color=scol[sp], marker='o', ms=4,
                    lw=1.5, label=f's = {sp:g}')
        ax.set_xscale('log')
        ax.axvline(1, color=A.MUTED, lw=.8, ls=':')
        ax.set_title(A.OPT_NAME.get(o, o), fontsize=10, color=A.INK)
        ax.set_xlabel('r')
    axes[0, 0].set_ylim(-3, 103)
    axes[0, 0].set_ylabel('fast runs (%)')
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    labs = sorted(seen, key=lambda q: float(q.split('=')[1]))
    axes[0, -1].legend([seen[q] for q in labs], labs, loc='center left', bbox_to_anchor=(1.02, .5), fontsize=8.5,
                       title='scale of the\nother coordinates')
    fig.tight_layout()
    A.save(fig, 'paper_wide_fast_share')
    plt.close(fig)


def main():
    A.TEX = True
    plt = A.setup()
    s = json.loads((A.ROOT/'summary.json').read_text())
    width_fast_share(s, plt)
    wide_fast_share(s, plt)


if __name__ == '__main__':
    main()
