"""EDA figures for the ABIDE progress report.  Usage: python -I make_eda_figs.py <abide.csv> <outdir>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import abide_lab as L
from figstyle import ASD, TC, INK, INK2, GRID, SEQ, setup, save

csv, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
setup()
df = L.load_raw(csv)
NUM, CAT = L.column_lists(df)
y = (df.DX_GROUP == 1).astype(int)
grp = y.map({1: 'ASD', 0: 'TC'})
stats = {}

# ---------------------------------------------------------------- Fig 1: cohort per site
site = pd.crosstab(df.SITE_ID, grp)
site['n'] = site.sum(axis=1)
site['asd_share'] = site.ASD / site.n
site = site.sort_values('n')
fig, ax = plt.subplots(figsize=(6.2, 4.6))
yy = np.arange(len(site))
ax.barh(yy, site.ASD, color=ASD, height=0.72, label=f'ASD (n={int(site.ASD.sum())})')
ax.barh(yy, site.TC, left=site.ASD, color=TC, height=0.72, label=f'TC (n={int(site.TC.sum())})',
        edgecolor='white', linewidth=1.0)
for i, (n, s) in enumerate(zip(site.n, site.asd_share)):
    ax.text(n + 2, i, f'{s:.0%} ASD', va='center', fontsize=7.5, color=INK2)
ax.set_yticks(yy, site.index, fontsize=8)
ax.set_xlabel('subjects')
ax.set_xlim(0, site.n.max() * 1.18)
ax.set_title('Subjects per acquisition site (ASD share 37-60%)', loc='left')
ax.legend(loc='lower right', frameon=False)
save(fig, out, 'fig1_cohort_sites')
stats['asd_share_range'] = (site.asd_share.min(), site.asd_share.max())

# ---------------------------------------------------------------- Fig 2: missingness is site-structured
groups = {
    'FIQ': ['FIQ'], 'VIQ': ['VIQ'], 'PIQ': ['PIQ'],
    'IQ test type': ['FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE'],
    'Handedness score': ['HANDEDNESS_SCORES'], 'Handedness cat.': ['HANDEDNESS_CATEGORY'],
    'WISC-IV (16)': [c for c in NUM if c.startswith('WISC_IV_')],
    'Age at MPRAGE': ['AGE_AT_MPRAGE'], 'BMI': ['BMI'],
    'MRI QC metrics (16)': [c for c in NUM if c.startswith(('anat_', 'func_'))],
    'QC rater 2/3': ['qc_anat_rater_2', 'qc_func_rater_2', 'qc_anat_rater_3', 'qc_func_rater_3'],
}
cat_clean = {c: L._clean_cat(df[c]) for c in CAT}
miss = pd.DataFrame({c: (cat_clean[c].isna() if c in CAT else df[c].isna()) for c in NUM + CAT})
gm = pd.DataFrame({g: miss[cols].mean(axis=1) for g, cols in groups.items()})
site_order = site.sort_values('n', ascending=False).index
heat = gm.groupby(df.SITE_ID).mean().loc[site_order]
overall = gm.mean()

fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw=dict(width_ratios=[1, 2.2]))
order = overall.sort_values().index
m_asd = gm[y == 1].mean()[order]
m_tc = gm[y == 0].mean()[order]
yy = np.arange(len(order))
a0.barh(yy + 0.19, m_asd, height=0.36, color=ASD, label='ASD')
a0.barh(yy - 0.19, m_tc, height=0.36, color=TC, label='TC')
a0.set_yticks(yy, order, fontsize=8)
a0.set_xlim(0, 1)
a0.set_xlabel('fraction missing')
a0.set_title('(a) Missing rate by class', loc='left')
a0.legend(frameon=False, loc='lower right')
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ)
im = a1.imshow(heat[order[::-1]].T.values, aspect='auto', cmap=cmap, vmin=0, vmax=1)
a1.set_xticks(range(len(heat)), heat.index, rotation=60, ha='right', fontsize=7.5)
a1.set_yticks(range(len(order)), order[::-1], fontsize=8)
a1.set_title('(b) Missing rate by site: whole blocks are absent per site protocol', loc='left')
cb = fig.colorbar(im, ax=a1, fraction=0.03, pad=0.01)
cb.set_label('fraction missing', fontsize=8)
cb.outline.set_visible(False)
a1.grid(False)
for s in a1.spines.values():
    s.set_visible(False)
save(fig, out, 'fig2_missingness')
stats['overall_missing'] = float(miss.mean().mean())
stats['wisc_sites'] = heat.index[heat['WISC-IV (16)'] < 0.5].tolist()

# ---------------------------------------------------------------- Fig 3: effect sizes ASD vs TC
def cohen_d(a, b):
    a, b = a.dropna(), b.dropna()
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    d = (a.mean() - b.mean()) / sp
    se = np.sqrt((len(a) + len(b)) / (len(a) * len(b)) + d ** 2 / (2 * (len(a) + len(b))))
    return d, se, len(a) + len(b)

rows = []
for c in NUM:
    if df[c].notna().mean() < 0.3:
        continue
    d, se, n = cohen_d(df.loc[y == 1, c], df.loc[y == 0, c])
    fam = 'IQ / demographics' if not c.startswith(('anat_', 'func_')) else (
        'fMRI quality / motion' if c.startswith('func_') else 'sMRI quality')
    rows.append(dict(feature=c, d=d, se=se, n=n, family=fam))
eff = pd.DataFrame(rows).sort_values('d')
fam_color = {'IQ / demographics': '#2a78d6', 'fMRI quality / motion': '#eb6834', 'sMRI quality': '#1baf7a'}
fig, ax = plt.subplots(figsize=(6.2, 5.6))
yy = np.arange(len(eff))
for fam, colr in fam_color.items():
    m = (eff.family == fam).to_numpy()
    ax.errorbar(eff.d[m], yy[m], xerr=1.96 * eff.se[m], fmt='o', ms=5, color=colr, ecolor=colr,
                elinewidth=1.4, capsize=0, label=fam)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(yy, eff.feature, fontsize=7.5)
ax.set_xlabel("Cohen's d  (ASD - TC), 95% CI")
ax.set_title('Univariate group differences (all 1112 subjects)', loc='left')
ax.legend(frameon=False, loc='lower right', fontsize=8)
save(fig, out, 'fig3_effect_sizes')
stats['effects'] = eff.set_index('feature')[['d', 'n']].round(3).to_dict('index')

# ---------------------------------------------------------------- Fig 4: key distributions
feats = [('FIQ', 'Full-scale IQ', False), ('VIQ', 'Verbal IQ', False),
         ('func_mean_fd', 'fMRI mean framewise displacement (mm, log)', True),
         ('PIQ', 'Performance IQ', False)]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
for ax, (c, lab, logx) in zip(axes, feats):
    a, b = df.loc[y == 1, c].dropna(), df.loc[y == 0, c].dropna()
    if logx:
        a, b = np.log10(a.clip(lower=1e-3)), np.log10(b.clip(lower=1e-3))
    bins = np.linspace(min(a.min(), b.min()), max(a.quantile(.995), b.quantile(.995)), 30)
    fmt = (lambda v: f'{10 ** v:.3f} mm') if logx else (lambda v: f'{v:.0f}')
    ax.hist(b, bins=bins, color=TC, alpha=0.55, label=f'TC (median {fmt(np.median(b))})')
    ax.hist(a, bins=bins, color=ASD, alpha=0.55, label=f'ASD (median {fmt(np.median(a))})')
    ax.set_title(lab, loc='left', fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax.set_yticks([])
    for s in ('left',):
        ax.spines[s].set_visible(False)
if True:
    axes[2].set_xlabel('log10 mm')
save(fig, out, 'fig4_distributions')

# sex
sex = pd.crosstab(df.SEX.map({1: 'male', 2: 'female'}), grp)
stats['sex'] = sex.to_dict()
pd.Series(stats, dtype=object).to_json(os.path.join(out, 'eda_stats.json'), default_handler=str)
print(pd.Series({k: v for k, v in stats.items() if k != 'effects'}))
print(eff.round(3).to_string(index=False))
