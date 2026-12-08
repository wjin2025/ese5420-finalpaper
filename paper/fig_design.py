"""Figure 1 redrawn at print size from the real fold assignment of test year 2018's development set.
Trading days: NYSE calendar (checked against the notebook: same 4,328 days). Date-grouped folds: reproduced from seed 5420
exactly as in Step 5 (checked against the notebook). Shuffled folds: monthly validation shares and the per-day counts of
the 30-day window, exported from the notebook (fig1_data.txt)."""
import os
import numpy as np, pandas as pd
import pandas_market_calendars as mcal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import analysis as A   # style and fonts

HERE = os.path.dirname(os.path.abspath(__file__))
K = 5
all_days = mcal.get_calendar('NYSE').valid_days('2000-10-16', '2026-02-17').tz_localize(None)
rng = np.random.default_rng(5420)
rng.permutation(491772)                                   # fold_shuffled is drawn first in Step 5
fold_date_all = rng.permutation(len(all_days)) % K
dev = all_days[all_days <= '2017-12-28']                   # development set of test year 2018 (last day purged)
fd = fold_date_all[:len(dev)]
assert len(dev) == 4328 and sum((i + 1) * int(c) for i, c in enumerate(fd)) == 18828138

lines = open(os.path.join(HERE, '..', 'results', 'paper', 'fig1_data.txt')).read().split('\n')
share_rows = [l for l in lines if l.startswith('share ')][0][6:].split(',')
share = np.array([[int(r[2 * k:2 * k + 2]) / 100 for k in range(K)] for r in share_rows])     # months x folds
months = pd.period_range('2000-10', periods=len(share_rows), freq='M')
zoom = {pd.Timestamp(d): np.array(list(map(int, c.split(',')))) for d, c in
        (z.split(':') for z in [l for l in lines if l.startswith('zoom ')][0][5:].split(';'))}

def matrices(days):
    m_idx = months.get_indexer(days.to_period('M'))
    sh = share[m_idx].T.copy()                            # shuffled: monthly share for the full period
    for j, d in enumerate(days):                           # exact daily share inside the zoom window
        if d in zoom:
            sh[:, j] = zoom[d] / zoom[d].sum()
    pos = all_days.get_indexer(days)
    dg = np.array([(fold_date_all[pos] == k).astype(float) for k in range(K)])
    wf = np.full((K, len(days)), np.nan)
    for k in range(K):
        v = 2013 + k
        first = all_days[all_days >= f'{v}-01-01'][0]
        purged = all_days[all_days < first][-1]
        wf[k, (days < purged)] = 0.0
        wf[k, days.year == v] = 1.0
    return {'shuffled': sh, 'date_grouped': dg, 'walk_forward': wf}

full = matrices(dev)
z0 = dev.searchsorted(pd.Timestamp('2013-01-01'))
zd = dev[z0 - 15:z0 + 15]
near = matrices(zd)
assert all(d in zoom for d in zd)

cmap = LinearSegmentedColormap.from_list('val', ['#dbe8f7', '#184f95'])
cmap.set_bad('white')
names = {'shuffled': 'Shuffled 5-fold', 'date_grouped': 'Date-grouped 5-fold', 'walk_forward': 'Walk-forward'}
fig, axes = plt.subplots(3, 2, figsize=(A.WIDTH, 3.0), gridspec_kw={'width_ratios': [2.3, 1], 'hspace': 0.55, 'wspace': 0.06})
YEARS = [2002, 2006, 2010, 2014]
year_pos = [dev.searchsorted(pd.Timestamp(f'{y}-01-01')) for y in YEARS]
for r, s in enumerate(['shuffled', 'date_grouped', 'walk_forward']):
    a, b = axes[r]
    a.imshow(full[s], aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    im = b.imshow(near[s], aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    a.set_title(names[s], fontsize=8.8, pad=2.5)
    for ax in (a, b):
        ax.set_yticks(range(K), range(1, K + 1), fontsize=7.5)
        ax.set_yticks(np.arange(K + 1) - 0.5, minor=True)
        ax.grid(which='minor', axis='y', color='white', linewidth=1.6)
        ax.grid(which='major', visible=False)
        ax.tick_params(which='minor', length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    a.set_ylabel('Fold', fontsize=8)
    b.set_yticklabels([])
    b.axvline(14.5, color=A.INK, lw=0.8, ls=(0, (2, 2)))
    if r == 2:
        a.set_xticks(year_pos, [str(y) for y in YEARS], fontsize=8)
        b.set_xticks([0, 14.5, 29], [f'{zd[0]:%d %b %Y}', '1 Jan 2013', f'{zd[-1]:%d %b}'], fontsize=7.5)
    else:
        a.set_xticks([]); b.set_xticks([])
axes[0, 1].set_title('30 trading days, enlarged', fontsize=8.8, fontweight='normal', pad=2.5)
cax = fig.add_axes([0.13, -0.035, 0.25, 0.025])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 1])
cb.ax.set_xticklabels(['0: training', '1: validation'], fontsize=7.5)
cb.outline.set_visible(False)
fig.text(0.41, -0.024, "share of the day's rows in validation; white = day not used by that fold", fontsize=7.5,
         color=A.MUTED, va='center')
fig.savefig(os.path.join(HERE, 'fig_design.pdf'))
print('ok')
