"""Figure for Sec. 5.2 of the final report: the ASD group is wider than the controls inside a site.

Data: ABIDE I training rows only (the 222 training subjects of each of the five splits); no validation or test row
is read.  For each split and IQ score, a subject's value is expressed as its distance from the mean of the OTHER
training controls of the same site, in units of the pooled within-site SD of the training controls.  "Other" matters:
a control compared with a mean that contains itself looks too narrow, and an ASD subject compared with the same mean
does not, which would exaggerate the picture.  Leaving the subject out treats both groups alike.  Sites with fewer than
three training controls that have the score are left out.  The five splits are pooled (a subject can appear in more
than one split) and a Gaussian kernel density (Scott's rule) is drawn per group.

The number printed in each panel is the within-site variance ratio ASD / TC of run_nm_curvature.py (each group around
its own site mean, mean of the five splits); the script recomputes it with the same function and checks it against
results/new_models/curvature_source.csv.  It also prints the variance ratio of the plotted values, so that the picture
can be compared with the printed number.  The mean of the plotted ASD values (-.58, -.48, -.25) is larger than the
mean shift quoted in the report (-.35 to -.19): the report uses the precision-weighted mean of the per-site
differences, the picture simply pools the subjects.  Code by Claude (on request).

usage: python scripts/plot_iq_spread.py [ko]
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

import nm_harness as H
import report_fig as R
from run_nm_curvature import one

COLS = ('VIQ', 'FIQ', 'PIQ')
MIN_TC = 3
z = {c: {0: [], 1: []} for c in COLS}
ratio = {c: [] for c in COLS}
shift = {c: [] for c in COLS}
for seed in range(5):
    D = H.data(seed)
    tr = D['tr']
    y, site = D['y'][tr], D['site'][tr]
    for c in COLS:
        x = H.col(D, c)[tr].astype(float)
        st = one(x, y, site)
        ratio[c].append(st['within_ratio'])
        shift[c].append(st['mean_shift_sd'])
        ok = ~np.isnan(x)
        ss, df, tc = 0.0, 0, {}
        for s in np.unique(site[ok]):
            g = x[ok & (site == s) & (y == 0)]
            if len(g) > 1:
                ss += ((g - g.mean()) ** 2).sum()
                df += len(g) - 1
            if len(g) >= MIN_TC:
                tc[s] = g
        sd = np.sqrt(ss / df)                                   # the unit of run_nm_curvature.py (sqrt of w0)
        for s, g in tc.items():
            z[c][0].append((g - (g.sum() - g) / (len(g) - 1)) / sd)            # each control against the others
            z[c][1].append((x[ok & (site == s) & (y == 1)] - g.mean()) / sd)
src = pd.read_csv(H.os.path.join(H.OUT, 'curvature_source.csv'))
src = src[src.table == 'ABIDE I training rows'].groupby('col').within_ratio.mean()
for c in COLS:
    z[c] = {k: np.concatenate(v) for k, v in z[c].items()}
    assert abs(np.mean(ratio[c]) - src[c]) < 1e-9, (c, np.mean(ratio[c]), src[c])
    print(f'{c}: within-site variance ratio {np.mean(ratio[c]):.3f}, mean shift {np.mean(shift[c]):+.3f} SD | plotted values: '
          f'TC n {len(z[c][0])} mean {z[c][0].mean():+.2f} var {z[c][0].var():.2f}, ASD n {len(z[c][1])} mean {z[c][1].mean():+.2f} '
          f'var {z[c][1].var():.2f}, ratio {z[c][1].var() / z[c][0].var():.2f}; beyond 2 SD: TC {np.mean(np.abs(z[c][0]) > 2):.3f}, '
          f'ASD {np.mean(np.abs(z[c][1]) > 2):.3f}')

R.setup()
fig, ax = plt.subplots(1, 3, figsize=(R.W, 1.4), sharey=True)
fig.subplots_adjust(left=.075, right=.985, top=.79, bottom=.25, wspace=.1)
LIM = 5.0
grid = np.linspace(-LIM, LIM, 400)
top = 0
for k, c in enumerate(COLS):
    tc, asd = gaussian_kde(z[c][0])(grid), gaussian_kde(z[c][1])(grid)
    top = max(top, tc.max(), asd.max())
    ax[k].fill_between(grid, tc, color='#d9d9d9', lw=0, zorder=1)
    ax[k].plot(grid, tc, color=R.GREY, lw=.9, zorder=2)
    ax[k].plot(grid, asd, color=R.BLUE, lw=1.4, zorder=3)
    ax[k].set_title(c, pad=2)
    ax[k].text(.98, .97, ('분산비 %.2f' if R.KO else 'variance ratio %.2f') % np.mean(ratio[c]), transform=ax[k].transAxes,
               ha='right', va='top', fontsize=6, color=R.INK)
    ax[k].set_xlim(-LIM, LIM)
    ax[k].set_xticks([-4, -2, 0, 2, 4])
    ax[k].set_xticklabels(['−4', '−2', '0', '2', '4'])
    ax[k].set_yticks([])
    ax[k].spines['left'].set_visible(False)
ax[0].set_ylim(0, top * 1.3)
ax[0].set_ylabel('밀도' if R.KO else 'density', labelpad=3)
ax[1].set_xlabel('같은 기관의 다른 TC 평균으로부터의 거리 (기관 안 TC 표준편차 단위)' if R.KO
                 else 'distance from the mean of the other same-site TC (within-site TC SD)')
handles = [Patch(fc='#d9d9d9', ec=R.GREY, lw=.9), Line2D([], [], color=R.BLUE, lw=1.4)]
fig.legend(handles, ['TC', 'ASD'], loc='upper center', bbox_to_anchor=(.53, 1.02), ncol=2, handlelength=1.6,
           handletextpad=.5, columnspacing=1.6, borderpad=0)
R.save(fig, 'fig_iq_spread')
