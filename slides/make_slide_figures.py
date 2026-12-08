"""Extra figures for the presentation, drawn from the same exported results as the paper.

    python slides/make_slide_figures.py      -> slides/fig_*.png

1. fig_decomposition.png      where shuffled CV's overstatement comes from (Table 2 of the paper)
2. fig_sameday_evidence.png   the same-day gap appears only when stocks share a daily move (real data + simulation)
3. fig_promised_vs_delivered.png   CV estimates vs the AUC realized in each test year (baseline)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results', 'paper')
SIM = os.path.join(HERE, '..', 'sim', 'sim_results.csv')

# ---- style: the deck's sans-serif type and ink, the paper's scheme colours, the deck's red for same-day leakage ----------
INK, MUTED, GRID = '#0b0b0d', '#4a4a52', '#e5e4e0'
RED, DARK, LIGHT = '#e0362c', '#4a4a52', '#b9b9bf'          # same-day leakage, recency, the rest
SCOL = {'shuffled': '#2a78d6', 'date_grouped': '#eb6834', 'walk_forward': '#1baf7a'}
SNAME = {'shuffled': 'Shuffled CV', 'date_grouped': 'Date-grouped CV', 'walk_forward': 'Walk-forward CV'}
MODELS = ['logistic', 'mlp', 'lightgbm']                     # ordered by size of the overstatement
MNAME = {'logistic': 'Logistic regression\n(baseline)', 'mlp': 'MLP', 'lightgbm': 'LightGBM'}
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11, 'ytick.labelsize': 12, 'legend.fontsize': 11,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': MUTED, 'ytick.color': INK,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def load():
    r = pd.read_csv(os.path.join(RES, 'results.csv'))
    rob = pd.read_csv(os.path.join(RES, 'robust.csv'))
    for d in (r, rob):
        d['err'] = d['cv_auc'] - d['test_auc']
    return r, rob


def fig_decomposition(r, rob):
    """Horizontal stacked bars: shuffled CV's mean overstatement split into same-day / recency / the rest."""
    e = r.pivot_table(index=['model', 'year'], columns='scheme', values='err')
    e['dg5'] = rob[rob['rerun'] == 'recency'].set_index(['model', 'year'])['err']
    parts = {}
    for m in MODELS:
        g = e.loc[m]
        s, same, rec = g['shuffled'].mean(), (g['shuffled'] - g['date_grouped']).mean(), (g['date_grouped'] - g['dg5']).mean()
        parts[m] = {'total': s, 'same': same, 'recency': rec, 'rest': s - same - rec}

    fig, ax = plt.subplots(figsize=(9, 3.6))
    gap = 0.00012                                                # 2px-style surface gap between segments
    for i, m in enumerate(MODELS):
        p, left = parts[m], 0.0
        for key, col in (('same', RED), ('recency', DARK), ('rest', LIGHT)):
            w = p[key]
            ax.barh(i, w - gap, left=left, height=0.56, color=col, lw=0)
            if key != 'rest':
                ax.text(left + w / 2, i, f'{100 * w / p["total"]:.0f}%', ha='center', va='center', color='white',
                        fontsize=12, fontweight='bold')
            left += w
        ax.text(p['total'] + 0.0004, i, f'+{p["total"]:.4f} AUC', va='center', ha='left', fontsize=12, fontweight='bold')
    ax.set_yticks(range(len(MODELS)), [MNAME[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.0295)
    ax.set_xticks([0, 0.005, 0.01, 0.015, 0.02, 0.025])
    ax.set_xlabel('Shuffled CV overstatement of the test-year AUC (mean over 2012–2023)')
    ax.grid(axis='x')
    ax.spines['left'].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (RED, DARK, LIGHT)]
    ax.legend(handles, ['Same-day leakage (removed by grouping folds by date)',
                        'Validating on old years (removed by recent folds)', 'Rest'],
              loc='upper center', bbox_to_anchor=(0.45, -0.25), ncol=3, fontsize=10.5, handlelength=1.2, columnspacing=1.2)
    fig.savefig(os.path.join(HERE, 'fig_decomposition.png'))
    plt.close(fig)
    return parts


def fig_sameday_evidence(r, rob):
    """Same-day gap (shuffled minus date-grouped CV) with and without a daily move shared by all stocks."""
    def gap(res):
        e = res.pivot_table(index=['model', 'year'], columns='scheme', values='err')
        return e['shuffled'] - e['date_grouped']
    real_with = gap(r)
    real_without = gap(rob[rob['rerun'] == 'xs_median'])
    sim = pd.read_csv(SIM)
    sim['gap'] = sim['cv_shuffled'] - sim['cv_date_grouped']

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, gridspec_kw={'wspace': 0.08})
    x = np.arange(len(MODELS))
    off = 0.14
    # A: real data. Points are means over the 12 dependent test years; thin lines are the range over years (descriptive).
    for k, (d, filled) in enumerate(((real_with, True), (real_without, False))):
        for i, m in enumerate(MODELS):
            v = d.loc[m]
            xi = i + (-off if filled else off)
            ax.vlines(xi, v.min(), v.max(), color=RED if filled else MUTED, lw=1.4, alpha=0.45)
            ax.plot(xi, v.mean(), 'o', ms=10, mfc=RED if filled else 'white', mec=RED if filled else MUTED, mew=2)
            ax.annotate(f'{v.mean():.3f}', (xi, v.mean()), xytext=(-9, 0) if filled else (0, 11), textcoords='offset points',
                        ha='right' if filled else 'center', va='center' if filled else 'bottom', fontsize=10.5)
    ax.set_title('Real data, 2012–2023', loc='left', fontsize=13, fontweight='bold')
    # B: simulation. Points are means over independent replications; bars are honest 95% intervals.
    for gamma, filled in ((0.3, True), (0.0, False)):
        for i, m in enumerate(MODELS):
            v = sim[(sim['gamma'] == gamma) & (sim['model'] == m)]['gap']
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            xi = i + (-off if filled else off)
            bx.errorbar(xi, v.mean(), yerr=h, fmt='o', ms=10, mfc=RED if filled else 'white', mec=RED if filled else MUTED,
                        mew=2, ecolor=RED if filled else MUTED, elinewidth=2, capsize=0)
            bx.annotate(f'{abs(v.mean()):.3f}' if abs(v.mean()) < 5e-4 else f'{v.mean():.3f}', (xi, v.mean()),
                        xytext=(-9, 0) if filled else (0, 11), textcoords='offset points',
                        ha='right' if filled else 'center', va='center' if filled else 'bottom', fontsize=10.5)
    bx.set_title('Simulated panels with a known AUC', loc='left', fontsize=13, fontweight='bold')
    for a in (ax, bx):
        a.axhline(0, color=INK, lw=1)
        a.set_xticks(x, ['Logistic reg.', 'MLP', 'LightGBM'])
        a.set_xlim(-0.6, len(MODELS) - 0.4)
        a.grid(axis='y')
        a.spines['bottom'].set_visible(False)
    ax.set_ylabel('Same-day gap\n(shuffled − date-grouped CV AUC)')
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='', ms=10, mfc=RED, mec=RED, label='Stocks share a daily move  (real label; simulated common shock)'),
        Line2D([], [], marker='o', ls='', ms=10, mfc='white', mec=MUTED, mew=2,
               label='Shared move removed  (label: beat the day\'s median; no common shock)')],
        loc='lower center', bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=10.5)
    fig.text(0.13, -0.17, 'Left: means over 12 dependent test years, lines show the range over years (descriptive).  '
             'Right: means over independent replications, bars are 95% intervals.', fontsize=9, color=MUTED)
    fig.savefig(os.path.join(HERE, 'fig_sameday_evidence.png'))
    plt.close(fig)


def fig_promised_vs_delivered(r):
    """Baseline (logistic regression, C = 1): each scheme's CV estimate vs the AUC realized in the test year."""
    g = r[r['model'] == 'logistic']
    cv = g.pivot(index='year', columns='scheme', values='cv_auc')
    t = g.groupby('year')[['test_auc', 'test_lo', 'test_hi']].first()
    yrs = t.index.to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.fill_between(yrs, t['test_lo'], t['test_hi'], color='#ecebe7', lw=0, zorder=1)
    ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=2)
    for s in ('shuffled', 'date_grouped', 'walk_forward'):
        ax.plot(yrs, cv[s], color=SCOL[s], lw=2.2, marker='o', ms=7, mec='white', mew=1.2, zorder=4)
    ax.plot(yrs, t['test_auc'], color=INK, lw=2.6, marker='o', ms=7, mec='white', mew=1.2, zorder=5)
    ends = {SNAME[s]: (cv[s].iloc[-1], SCOL[s]) for s in ('shuffled', 'date_grouped', 'walk_forward')}
    ends['Realized AUC (test year)'] = (t['test_auc'].iloc[-1], INK)
    order = sorted(ends.items(), key=lambda kv: kv[1][0])
    ys = [v for _, (v, _) in order]
    for i in range(1, len(ys)):                                    # push the end labels apart so they never overlap
        ys[i] = max(ys[i], ys[i - 1] + 0.0042)
    for (label, (_, col)), y in zip(order, ys):
        ax.annotate(label, (yrs[-1], y), xytext=(14, 0), textcoords='offset points', va='center', fontsize=11.5,
                    color=INK, fontweight='bold' if 'Realized' in label else 'normal')
    ax.annotate('0.5 = coin flip', (yrs[0] - 0.3, 0.5), xytext=(0, 4), textcoords='offset points', fontsize=10, color=MUTED)
    ax.set_xticks(yrs, [str(y) if y % 2 == 0 else '' for y in yrs])
    ax.set_xlim(yrs[0] - 0.4, yrs[-1] + 0.4)
    ax.set_ylabel('AUC')
    ax.grid(axis='y')
    ax.spines['left'].set_visible(False)
    ax.text(yrs[0] - 0.3, t['test_hi'].max() + 0.004, 'grey band: 95% day-bootstrap interval of the realized AUC',
            fontsize=9.5, color=MUTED)
    fig.savefig(os.path.join(HERE, 'fig_promised_vs_delivered.png'))
    plt.close(fig)


if __name__ == '__main__':
    r, rob = load()
    parts = fig_decomposition(r, rob)
    fig_sameday_evidence(r, rob)
    fig_promised_vs_delivered(r)
    for m, p in parts.items():
        print(m, {k: round(v, 4) for k, v in p.items()})
