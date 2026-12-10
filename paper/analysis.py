"""Numbers, tables and figures of the paper, computed from the notebook's exported per-year results and the simulation.

Inputs (written by the notebook's Step 21 export and by sim/run_sim.py):
  ../results/paper/results.csv, selection.csv, robust.csv, splits.csv, final.csv, ../sim/sim_results.csv
Outputs: numbers.tex (macros used in the text), tab_*.tex, fig_*.pdf
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results', 'paper')
SIMF = os.path.join(HERE, '..', 'sim', 'sim_results.csv')

SCHEMES = ['shuffled', 'date_grouped', 'walk_forward']
MODELS = ['logistic', 'lightgbm', 'mlp']
MNAME = {'logistic': 'Logistic reg.', 'lightgbm': 'LightGBM', 'mlp': 'MLP'}
SNAME = {'shuffled': 'Shuffled', 'date_grouped': 'Date-grouped', 'walk_forward': 'Walk-forward',
         'date_grouped_recent': 'Date-grouped, last 5 years'}

# ---- style: the notebook's palette (validated: CVD-safe, contrast relief by direct labels) -------------------------
INK, MUTED, GRID, BAND = '#0b0b0b', '#52514e', '#e5e4e0', '#efeeea'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
SCOL = {'shuffled': BLUE, 'date_grouped': ORANGE, 'walk_forward': AQUA}
MSTYLE = {'logistic': 'o', 'lightgbm': 's', 'mlp': '^'}
from matplotlib import font_manager
for _f in ('texgyretermes-regular.otf', 'texgyretermes-bold.otf', 'texgyretermes-italic.otf', 'texgyretermes-bolditalic.otf'):
    _p = os.path.join('/usr/share/texmf/fonts/opentype/public/tex-gyre', _f)
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
    'axes.linewidth': 0.7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'grid.color': GRID, 'grid.linewidth': 0.7, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})
WIDTH = 5.5                                                     # NeurIPS text width in inches: figures are drawn at 1:1

NUM = {}                                                        # macro name -> formatted value


def f4(x):
    x = 0.0 if round(x, 4) == 0 else x
    return f'{x:.4f}'.replace('-', '\\textminus{}')


def signed(x, d=4):
    return f'{x:+.{d}f}'.replace('-', '\\textminus{}') if x < 0 else f'{x:+.{d}f}'


def tnum(x, d=4):
    """Number for tables and text, with a proper minus sign (and no negative zero)."""
    x = 0.0 if round(x, d) == 0 else x
    s = f'{x:.{d}f}'
    return s.replace('-', '$-$')


def macro(name, value):
    NUM[name] = value


# =====================================================================================================================
# Simulation
# =====================================================================================================================
def simulation():
    sim = pd.read_csv(SIMF)
    for s in SCHEMES:
        sim[f'err_{s}'] = sim[f'cv_{s}'] - sim['true_auc']
    sim['S-DG'] = sim['cv_shuffled'] - sim['cv_date_grouped']
    sim['S-WF'] = sim['cv_shuffled'] - sim['cv_walk_forward']
    sim['DG-WF'] = sim['cv_date_grouped'] - sim['cv_walk_forward']
    cols = ['true_auc'] + [f'err_{s}' for s in SCHEMES] + ['S-DG', 'S-WF', 'DG-WF']
    g = sim.groupby(['gamma', 'model'])[cols]
    n = g.count()
    half = g.std(ddof=1) * stats.t.ppf(0.975, n - 1) / np.sqrt(n)
    return sim, g.mean(), half, n


# =====================================================================================================================
# Real data
# =====================================================================================================================
def load_real():
    r = pd.read_csv(os.path.join(RES, 'results.csv'))
    r['error'] = r['cv_auc'] - r['test_auc']
    rob = pd.read_csv(os.path.join(RES, 'robust.csv'))
    rob['error'] = rob['cv_auc'] - rob['test_auc']
    sel = pd.read_csv(os.path.join(RES, 'selection.csv'))
    splits = pd.read_csv(os.path.join(RES, 'splits.csv'), index_col=0)
    fin = pd.read_csv(os.path.join(RES, 'final.csv')) if os.path.exists(os.path.join(RES, 'final.csv')) else None
    # The export rounds every AUC to 5 decimals. Shift each (rerun, model, scheme) error series by a constant (< 1e-5) so
    # that its mean equals the full-precision mean computed in the notebook; per-year values move by < 1e-5.
    pm = pd.read_csv(os.path.join(RES, 'precise_means.csv'))
    for frame, name in ((r, 'main'), (rob, None)):
        for (rr, m, s), g in (frame.groupby(['rerun', 'model', 'scheme']) if name is None else
                              frame.assign(rerun='main').groupby(['rerun', 'model', 'scheme'])):
            exact = pm[(pm.rerun == rr) & (pm.model == m) & (pm.scheme == s)]['error']
            assert len(exact) == 1, (rr, m, s)
            shift = float(exact.iloc[0]) - g['error'].mean()
            assert abs(shift) < 1e-5, (rr, m, s, shift)
            frame.loc[g.index, 'error'] += shift
    global SEL_EXACT, BASE_EXACT
    SEL_EXACT = {(row.rerun, row.model): float(row.error) for row in pm[pm.rerun.str.startswith('selection')].itertuples()}
    BASE_EXACT = float(pm[pm.rerun == 'baseline']['error'].iloc[0])
    return r, rob, sel, splits, fin


def err_table(res):
    """year x scheme table of estimation errors."""
    return res.pivot(index='year', columns='scheme', values='error')


# =====================================================================================================================
# Figures
# =====================================================================================================================
def fig_simulation(mean, half, n):
    """A: bias of each scheme against the known AUC, gamma = 0.3 (filled) and no common shock (hollow), with honest CIs.
    B: same-day leakage (shuffled - date-grouped) against the size of the common shock."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw={'width_ratios': [1.55, 1]})
    off = dict(zip(MODELS, [-0.24, 0.0, 0.24]))
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    for i, s in enumerate(SCHEMES):
        for m in MODELS:
            for gamma, filled, dx in ((0.3, True, -0.05), (0.0, False, 0.05)):
                if (gamma, m) not in mean.index:
                    continue
                y, h = mean.loc[(gamma, m), f'err_{s}'], half.loc[(gamma, m), f'err_{s}']
                ax.errorbar(i + off[m] + dx, y, yerr=h, fmt=MSTYLE[m], ms=4.8, color=SCOL[s], elinewidth=1.2, capsize=0,
                            mfc=SCOL[s] if filled else 'white', mew=1.1, zorder=3)
    ax.set_xticks(range(3), [SNAME[s] for s in SCHEMES], color=INK)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel('CV AUC $-$ known AUC')
    ax.grid(axis='y')
    ax.spines['bottom'].set_visible(False)
    ax.set_title('A. Bias against the known AUC', fontsize=9)
    handles = [Line2D([], [], marker=MSTYLE[m], ls='', color=MUTED, ms=4.8, label=MNAME[m]) for m in MODELS]
    handles += [Line2D([], [], marker='o', ls='', color=MUTED, ms=4.8, label=r'$\gamma=0.3$'),
                Line2D([], [], marker='o', ls='', mfc='white', mec=MUTED, mew=1.1, ms=4.8, label=r'$\gamma=0$ (no shock)')]
    ax.legend(handles=handles, loc='upper right', ncol=1, handletextpad=0.2, borderaxespad=0.1, fontsize=7.5,
              labelspacing=0.25)
    # B: dose-response of same-day leakage
    for m in MODELS:
        g = [gm for gm in (0.0, 0.15, 0.3, 0.45) if (gm, m) in mean.index]
        y = [mean.loc[(gm, m), 'S-DG'] for gm in g]
        h = [half.loc[(gm, m), 'S-DG'] for gm in g]
        bx.errorbar(g, y, yerr=h, marker=MSTYLE[m], ms=4.5, color=INK if m == 'logistic' else MUTED, lw=1.2,
                    elinewidth=1.0, capsize=0, mfc='white' if m == 'mlp' else (INK if m == 'logistic' else MUTED))
        bx.annotate(MNAME[m], (g[-1], y[-1]), xytext=(6, -7 if m == 'lightgbm' else 0), textcoords='offset points',
                    va='center', fontsize=7.5)
    bx.axhline(0, color=INK, lw=0.8, zorder=1)
    bx.set_xticks([0, 0.15, 0.3, 0.45])
    bx.set_xlim(-0.04, 0.62)
    bx.set_xlabel(r'common-shock share $\gamma$')
    bx.set_ylabel('Shuffled $-$ date-grouped')
    bx.grid(axis='y')
    bx.set_title('B. Same-day leakage grows with $\\gamma$', fontsize=9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(HERE, 'fig_sim.pdf'))
    plt.close(fig)



def rng_str(d, digits=3):
    return f'[{tnum(d.min(), digits)}, {tnum(d.max(), digits)}]'


def pct(x):
    return f'{100 * x:.0f}'.replace('-', '$-$')


def real_tables(r, rob, sel, splits, fin):
    out = {}
    err = {m: err_table(r[r.model == m]) for m in MODELS}
    rec = {m: rob[(rob.rerun == 'recency') & (rob.model == m)].set_index('year')['error'] for m in MODELS}
    test = {m: r[r.model == m].groupby('year')['test_auc'].first() for m in MODELS}

    # ---- overlap of consecutive development sets
    tr = splits.loc[[str(y) for y in range(2012, 2024)], 'train_rows'].astype(float).to_numpy()
    share = tr[:-1] / tr[1:]
    macro('OverlapMin', f'{100 * share.min():.0f}')
    macro('OverlapMax', f'{100 * share.max():.0f}')

    # ---- Table 1: estimation error, described over the 12 years
    lines = []
    for m in MODELS:
        e = err[m]
        top, bot = [MNAME[m]], ['']
        for s in SCHEMES:
            top.append(f'{tnum(e[s].mean())} ({int((e[s] > 0).sum())})')
            bot.append('{\\scriptsize ' + rng_str(e[s]) + '}')
        for a, b in (('shuffled', 'date_grouped'), ('shuffled', 'walk_forward')):
            d = e[a] - e[b]
            top.append(f'{tnum(d.mean())} ({int((d > 0).sum())})')
            bot.append('{\\scriptsize ' + rng_str(d) + '}')
        lines += [' & '.join(top) + r' \\', ' & '.join(bot) + r' \\[2pt]']
        key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}[m]
        for s, k in zip(SCHEMES, ('S', 'DG', 'WF')):
            macro(f'Err{k}{key}', f4(e[s].mean()))
            macro(f'Over{k}{key}', str(int((e[s] > 0).sum())))
        for (a, b), k in zip((('shuffled', 'date_grouped'), ('shuffled', 'walk_forward'), ('date_grouped', 'walk_forward')),
                             ('SDG', 'SWF', 'DGWF')):
            d = e[a] - e[b]
            macro(f'Diff{k}{key}', f4(d.mean()))
            macro(f'Pos{k}{key}', str(int((d > 0).sum())))
            macro(f'Min{k}{key}', f'{d.min():.3f}')
            macro(f'Max{k}{key}', f'{d.max():.3f}')
        macro(f'Test{key}', f'{test[m].mean():.3f}')
    out['tab_bias'] = '\n'.join(lines)
    allyears = pd.concat([test[m] for m in MODELS])
    macro('TestYearMin', f'{allyears.min():.3f}')
    macro('TestYearMax', f'{allyears.max():.3f}')
    wf = [err[m]['walk_forward'].mean() for m in MODELS]
    macro('ErrWFMin', f4(min(wf)))
    macro('ErrWFMax', f4(max(wf)))

    # ---- Table 2: decomposition of shuffled CV's overstatement (one denominator: the shuffled mean error)
    lines = []
    for m in MODELS:
        e = err[m]
        ES = e['shuffled'].mean()
        parts = [('S-DG', (e['shuffled'] - e['date_grouped']).mean()),
                 ('DG-DG5', (e['date_grouped'] - rec[m]).mean()),
                 ('DG5-WF', (rec[m] - e['walk_forward']).mean()),
                 ('WF', e['walk_forward'].mean())]
        assert abs(sum(v for _, v in parts) - ES) < 1e-12
        cells = [MNAME[m], tnum(ES)] + [f'{tnum(v)} ({pct(v / ES)}\\%)' for _, v in parts]
        lines.append(' & '.join(cells) + r' \\')
        key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}[m]
        for (k, v), name in zip(parts, ('Same', 'Rec', 'Ord', 'Resid')):
            macro(f'Share{name}{key}', pct(v / ES))
            macro(f'Part{name}{key}', f4(v))
        macro(f'ErrDGR{key}', f4(rec[m].mean()))
        macro(f'PosDGDGR{key}', str(int(((e['date_grouped'] - rec[m]) > 0).sum())))
        macro(f'PosDGRWF{key}', str(int(((rec[m] - e['walk_forward']) > 0).sum())))
    out['tab_decomp'] = '\n'.join(lines)
    shares_same = [(err[m]['shuffled'] - err[m]['date_grouped']).mean() / err[m]['shuffled'].mean() for m in MODELS]
    macro('ShareSameMin', pct(min(shares_same)))
    macro('ResidMax', f4(max([rec[m].mean() for m in MODELS] + [err[m]['walk_forward'].mean() for m in MODELS])))
    macro('ShareSameMax', pct(max(shares_same)))
    shares_wf = [(err[m]['shuffled'] - err[m]['date_grouped']).mean() /
                 (err[m]['shuffled'] - err[m]['walk_forward']).mean() for m in MODELS]
    macro('ShareSameWFMin', pct(min(shares_wf)))
    macro('ShareSameWFMax', pct(max(shares_wf)))

    # ---- Table 4: robustness reruns (means over the 12 years; years with S - DG > 0 in brackets)
    lines = []
    DGWF = {}
    SHARE = {}
    for m in MODELS:
        key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}[m]
        for k, (name, label) in enumerate((('main', 'Main'), ('no_penny', 'No stock-days $<\\$5$'),
                                           ('xs_median', 'Beat the median'))):
            res = r[r.model == m] if name == 'main' else rob[(rob.rerun == name) & (rob.model == m)]
            e = err_table(res)
            sdg, swf = e['shuffled'] - e['date_grouped'], e['shuffled'] - e['walk_forward']
            cells = [MNAME[m] if k == 0 else '', label] + [tnum(e[s].mean()) for s in SCHEMES] + \
                    [f'{tnum(sdg.mean())} ({int((sdg > 0).sum())})', f'{tnum(swf.mean())} ({int((swf > 0).sum())})',
                     f"{pct(sdg.mean() / e['shuffled'].mean())}\\%",
                     f"{res.groupby('year')['test_auc'].first().mean():.3f}"]
            lines.append(' & '.join(cells) + r' \\')
            tag = {'main': 'Main', 'no_penny': 'Np', 'xs_median': 'Xs'}[name]
            for s, kk in zip(SCHEMES, ('S', 'DG', 'WF')):
                macro(f'Rob{tag}Err{kk}{key}', f4(e[s].mean()))
            macro(f'Rob{tag}SDG{key}', f4(sdg.mean()))
            macro(f'Rob{tag}DGWF{key}', f4((e['date_grouped'] - e['walk_forward']).mean()))
            DGWF.setdefault(tag, []).append((e['date_grouped'] - e['walk_forward']).mean())
            SHARE.setdefault(tag, []).append(sdg.mean() / e['shuffled'].mean())
            macro(f'Rob{tag}SWF{key}', f4(swf.mean()))
            macro(f'Rob{tag}PosSDG{key}', str(int((sdg > 0).sum())))
            macro(f'Rob{tag}PosSWF{key}', str(int((swf > 0).sum())))
            macro(f'Rob{tag}Test{key}', f"{res.groupby('year')['test_auc'].first().mean():.3f}")
        lines[-1] += r'[3pt]' if m != MODELS[-1] else ''
    out['tab_robust'] = '\n'.join(lines)
    for tag, v in DGWF.items():
        macro(f'Rob{tag}DGWFMin', f4(min(v)))
        macro(f'Rob{tag}DGWFMax', f4(max(v)))
    for tag, v in SHARE.items():
        macro(f'Rob{tag}ShareMin', pct(min(v)))
        macro(f'Rob{tag}ShareMax', pct(max(v)))

    # ---- Table 5: selection, each scheme's pick against the walk-forward pick of the same year
    lines = []
    for m in MODELS:
        sm = sel[sel.model == m]
        pick = sm.pivot(index='year', columns='scheme', values='pick')
        auc = sm.pivot(index='year', columns='scheme', values='test_auc')
        cells = [MNAME[m]]
        for s in ('shuffled', 'date_grouped'):
            d = auc[s] - auc['walk_forward']
            nd = int((pick[s].astype(float) != pick['walk_forward'].astype(float)).sum())
            exact = SEL_EXACT[('selection_S_minus_WF' if s == 'shuffled' else 'selection_DG_minus_WF', m)]
            assert abs(exact - d.mean()) < 1e-5
            cells += [f'{nd}/12', f'{signed(exact)}', '{\\scriptsize ' + rng_str(d) + '}']
            key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}[m]
            macro(f'SelDiff{"S" if s == "shuffled" else "DG"}{key}', str(nd))
        lines.append(' & '.join(cells) + r' \\')
        edge = sm.groupby('scheme')['pick'].apply(lambda p: p.astype(float).isin([p.astype(float).min(), p.astype(float).max()]).sum())
    out['tab_select'] = '\n'.join(lines)
    base = sel[(sel.model == 'logistic') & (sel.scheme == 'walk_forward')]['test_auc']
    macro('BaseMean', f'{BASE_EXACT:.3f}')
    macro('BaseMin', f'{base.min():.3f}')
    macro('BaseMax', f'{base.max():.3f}')
    allsel = []
    for m in MODELS:
        sm = sel[sel.model == m]
        auc = sm.pivot(index='year', columns='scheme', values='test_auc')
        for s in ('shuffled', 'date_grouped'):
            allsel.append(abs(SEL_EXACT[('selection_S_minus_WF' if s == 'shuffled' else 'selection_DG_minus_WF', m)]))
    macro('SelAbsMax', f'{max(allsel):.4f}')

    # ---- Table 6: the 2024-2026 final check
    if fin is not None:
        lines = []
        for m in MODELS:
            fm = fin[fin.model == m].set_index('scheme')
            t, lo, hi = fm.loc['shuffled', ['test_fixed', 'test_fixed_lo', 'test_fixed_hi']]
            cells = [MNAME[m], f'{t:.4f} [{lo:.4f}, {hi:.4f}]']
            for s in SCHEMES:
                cells.append(f"{fm.loc[s, 'cv_fixed']:.4f}")
            for s in SCHEMES:
                e = fm.loc[s, 'cv_fixed'] - t
                star = '$^\\ast$' if (fm.loc[s, 'cv_fixed'] > hi or fm.loc[s, 'cv_fixed'] < lo) else ''
                cells.append(tnum(e) + star)
            lines.append(' & '.join(cells) + r' \\')
            key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}[m]
            macro(f'FinTest{key}', f'{t:.4f}')
            macro(f'FinLo{key}', f'{lo:.4f}')
            macro(f'FinHi{key}', f'{hi:.4f}')
            for s, kk in zip(SCHEMES, ('S', 'DG', 'WF')):
                macro(f'FinErr{kk}{key}', f4(fm.loc[s, 'cv_fixed'] - t))
                macro(f'FinCV{kk}{key}', f4(fm.loc[s, 'cv_fixed']))
            # tuned picks
            macro(f'FinPickWF{key}', f"{fm.loc['walk_forward', 'pick']:g}")
            macro(f'FinPickS{key}', f"{fm.loc['shuffled', 'pick']:g}")
            macro(f'FinTestPickWF{key}', f"{fm.loc['walk_forward', 'test_pick']:.4f}")
            macro(f'FinTestPickS{key}', f"{fm.loc['shuffled', 'test_pick']:.4f}")
            macro(f'FinTestPickDG{key}', f"{fm.loc['date_grouped', 'test_pick']:.4f}")
            macro(f'FinPickDG{key}', f"{fm.loc['date_grouped', 'pick']:g}")
        out['tab_final'] = '\n'.join(lines)
    return out, err, rec


def fig_baseline(r):
    """Figure 2 redrawn at print size: logistic regression, C = 1."""
    lr = r[r.model == 'logistic']
    e = err_table(lr)[SCHEMES]
    cv = lr.pivot(index='year', columns='scheme', values='cv_auc')[SCHEMES]
    tb = lr.groupby('year')[['test_auc', 'test_lo', 'test_hi']].first()
    band = ((tb['test_hi'] - tb['test_lo']) / 2).mean()
    lo_e, hi_e = cv.sub(tb['test_hi'], axis=0), cv.sub(tb['test_lo'], axis=0)
    outside = (cv.gt(tb['test_hi'], axis=0)) | (cv.lt(tb['test_lo'], axis=0))
    diffs = pd.DataFrame({'S $-$ WF': e['shuffled'] - e['walk_forward'], 'DG $-$ WF': e['date_grouped'] - e['walk_forward'],
                          'S $-$ DG': e['shuffled'] - e['date_grouped']})
    jit = np.linspace(-0.22, 0.22, len(e))
    G = 1.45                                                    # spacing between groups, room for the labels
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw={'width_ratios': [1.45, 1]})
    ax.axhspan(-band, band, color=BAND, lw=0, zorder=0)
    for i, s in enumerate(SCHEMES):
        x, o = G * i + jit, outside[s].to_numpy(bool)
        ax.vlines(x, lo_e[s], hi_e[s], color=SCOL[s], alpha=0.35, lw=1.0, zorder=2)
        ax.scatter(x[~o], e[s][~o], s=13, color=SCOL[s], lw=0, zorder=3)
        ax.scatter(x[o], e[s][o], s=22, facecolor=SCOL[s], edgecolor=INK, lw=1.0, zorder=4)
        ax.plot([G * i - 0.27, G * i + 0.27], [e[s].mean()] * 2, color=INK, lw=1.6, zorder=5)
        ax.annotate(f'{e[s].mean():+.4f}', (G * i + 0.27, e[s].mean()), xytext=(2, 0), textcoords='offset points',
                    fontsize=8, fontweight='bold', ha='left', va='center')
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.set_xticks([G * i for i in range(3)], [SNAME[s] for s in SCHEMES], color=INK)
    ax.set_xlim(-0.4, 2 * G + 0.85)
    ax.set_ylabel('CV AUC $-$ year-$Y$ AUC')
    ax.set_title('A. Estimation error, one dot per test year', fontsize=9)
    ax.grid(axis='y')
    ax.spines['bottom'].set_visible(False)
    for i, k in enumerate(diffs):
        bx.scatter(G * i + jit, diffs[k], s=13, color=MUTED, alpha=0.7, lw=0, zorder=3)
        bx.plot([G * i - 0.27, G * i + 0.27], [diffs[k].mean()] * 2, color=INK, lw=1.6, zorder=5)
        bx.annotate(f'{diffs[k].mean():+.4f}', (G * i + 0.27, diffs[k].mean()), xytext=(2, 0), textcoords='offset points',
                    fontsize=8, fontweight='bold', ha='left', va='center')
    bx.axhline(0, color=INK, lw=0.8, zorder=1)
    bx.set_xticks([G * i for i in range(3)], list(diffs.columns), color=INK)
    bx.set_xlim(-0.4, 2 * G + 0.85)
    bx.set_ylabel('Difference in error (same year)')
    bx.set_title('B. Paired differences', fontsize=9)
    bx.grid(axis='y')
    bx.spines['bottom'].set_visible(False)
    fig.legend(handles=[Line2D([], [], marker='o', ls='-', color=MUTED, ms=3.5, lw=1, label='test year, 95% day-bootstrap interval'),
                        Line2D([], [], marker='o', ls='', mfc=MUTED, mec=INK, mew=1.0, ms=4.5, label='outside its interval'),
                        Line2D([], [], ls='-', color=INK, lw=1.6, label='mean of 12 years'),
                        Patch(color=BAND, label=f'typical noise $\\pm${band:.3f}')],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.02), handletextpad=0.4, columnspacing=1.0, fontsize=7.8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    fig.savefig(os.path.join(HERE, 'fig_baseline.pdf'))
    plt.close(fig)
    macro('Band', f'{band:.3f}')
    macro('OutsideS', str(int(outside['shuffled'].sum())))


def fig_all_models(r, rob, fin):
    """Key figure: estimation error of every scheme for every model; filled = 12-year mean with the range over years,
    hollow = the 2024-2026 final check with its 95% day-bootstrap interval."""
    order = ['shuffled', 'date_grouped', 'date_grouped_recent', 'walk_forward']
    col = SCOL | {'date_grouped_recent': '#b0562a'}
    lab = {'shuffled': 'Shuffled', 'date_grouped': 'Date-grouped', 'date_grouped_recent': 'Date-grouped,\nlast 5 years',
           'walk_forward': 'Walk-forward'}
    off = dict(zip(MODELS, [-0.26, 0.0, 0.26]))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.45))
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    for i, s in enumerate(order):
        for m in MODELS:
            if s == 'date_grouped_recent':
                e = rob[(rob.rerun == 'recency') & (rob.model == m)].set_index('year')['error']
            else:
                e = err_table(r[r.model == m])[s]
            x = i + off[m] - 0.05
            ax.vlines(x, e.min(), e.max(), color=col[s], lw=1.0, alpha=0.45, zorder=2)
            ax.plot(x, e.mean(), MSTYLE[m], ms=5.5, color=col[s], zorder=4)
            if fin is not None and s != 'date_grouped_recent':
                f = fin[(fin.model == m) & (fin.scheme == s)].iloc[0]
                ef, elo, ehi = f.cv_fixed - f.test_fixed, f.cv_fixed - f.test_fixed_hi, f.cv_fixed - f.test_fixed_lo
                ax.vlines(x + 0.1, elo, ehi, color=col[s], lw=1.0, ls=(0, (1.5, 1.2)), zorder=2)
                ax.plot(x + 0.1, ef, MSTYLE[m], ms=5.5, mfc='white', mec=col[s], mew=1.2, zorder=5)
    ax.set_xticks(range(len(order)), [lab[s] for s in order], color=INK)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylabel('CV AUC $-$ test AUC')
    ax.grid(axis='y')
    ax.spines['bottom'].set_visible(False)
    handles = [Line2D([], [], marker=MSTYLE[m], ls='', color=MUTED, ms=5.5, label=MNAME[m]) for m in MODELS]
    handles += [Line2D([], [], marker='o', ls='-', color=MUTED, ms=5, lw=1, label='2012–2023: mean, range over years'),
                Line2D([], [], marker='o', ls=(0, (1.5, 1.2)), mfc='white', mec=MUTED, color=MUTED, ms=5, lw=1,
                       label='2024–2026: error, 95% interval')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=5, handletextpad=0.3,
              columnspacing=0.9, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'fig_all.pdf'))
    plt.close(fig)


def sim_tables(mean, half, n):
    lines = []
    for m in MODELS:
        for k, gamma in enumerate((0.3, 0.0)):
            if (gamma, m) not in mean.index:
                continue
            cells = [MNAME[m] if k == 0 else '', f'{gamma:g}', f"{mean.loc[(gamma, m), 'true_auc']:.4f}"]
            for c in [f'err_{s}' for s in SCHEMES] + ['S-DG']:
                cells.append(f'{tnum(mean.loc[(gamma, m), c])} $\\pm$ {half.loc[(gamma, m), c]:.4f}')
            lines.append(' & '.join(cells) + r' \\')
        lines[-1] += r'[2pt]' if m != MODELS[-1] else ''
    key = {'logistic': 'Log', 'lightgbm': 'Lgb', 'mlp': 'Mlp'}
    for (gamma, m) in mean.index:
        g = {0.0: 'Zero', 0.15: 'Low', 0.3: 'Main', 0.45: 'High'}[gamma]
        for c, kk in (('err_shuffled', 'S'), ('err_date_grouped', 'DG'), ('err_walk_forward', 'WF'), ('S-DG', 'SDG'),
                      ('S-WF', 'SWF'), ('true_auc', 'True')):
            macro(f'Sim{g}{kk}{key[m]}', f4(mean.loc[(gamma, m), c]))
            macro(f'Sim{g}{kk}CI{key[m]}', f4(half.loc[(gamma, m), c]))
    z = [abs(mean.loc[(0.0, m), 'S-DG']) for m in MODELS if (0.0, m) in mean.index]
    macro('SimZeroSDGMaxAbs', f'{max(z):.4f}')
    macro('SimRepsMain', str(int(n.loc[(0.3, 'logistic'), 'true_auc'])))
    macro('SimRepsCtrl', str(int(n.loc[(0.0, 'logistic'), 'true_auc'])) if (0.0, 'logistic') in n.index else '50')
    return '\n'.join(lines)


def write_numbers():
    with open(os.path.join(HERE, 'numbers.tex'), 'w') as f:
        for k in sorted(NUM):
            f.write(f'\\newcommand{{\\{k}}}{{{NUM[k]}}}\n')


if __name__ == '__main__':
    import sys
    sim, smean, shalf, sn = simulation()
    print(sn['true_auc'])
    print(smean.round(4).to_string())
    print(shalf.round(4).to_string())
    fig_simulation(smean, shalf, sn)
    tabs = {'tab_sim': sim_tables(smean, shalf, sn)}
    import simref
    macro('OracleAUC', f'{simref.ORACLE:.4f}')
    macro('RefErr', f'{simref.REF_ERR:.5f}')
    if os.path.exists(os.path.join(RES, 'results.csv')):
        r, rob, sel, splits, fin = load_real()
        t, err, rec = real_tables(r, rob, sel, splits, fin)
        tabs |= t
        fig_baseline(r)
        fig_all_models(r, rob, fin)
    for k, v in tabs.items():
        open(os.path.join(HERE, f'{k}.tex'), 'w').write(v + '\n')
    for k, v in (('NoPennyShare', os.environ.get('NOPENNY', '??')),):
        macro(k, v)
    write_numbers()
    print(len(NUM), 'macros')
