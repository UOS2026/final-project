"""Markdown tables for results/repro_iicn_note.md from the CSVs written by run_uci.py and run_abide.py.

Usage: python -I make_tables.py <results/repro_iicn>
"""
import glob
import os
import sys

import pandas as pd

PAPER = {  # Table 3 of the paper: (complete, incomplete) accuracy %, mean +- std
    'mammo': {'Mean': ((82.66, .205), (80.91, 1.594)), 'IICN': ((83.15, .149), (82.86, 1.173))},
    'credit': {'Mean': ((85.90, .288), (74.77, 6.004)), 'IICN': ((85.92, .218), (75.72, 4.771))},
    'diabetes': {'Mean': ((77.84, .365), (75.11, .302)), 'IICN': ((78.11, .563), (77.26, .223))},
    'hepatitis': {'Mean': ((76.47, 2.000), (60.00, 1.655)), 'IICN': ((77.98, 3.397), (68.36, 2.656))},
    'thyroid': {'Mean': ((95.85, .037), (94.86, .352)), 'IICN': ((95.53, .013), (98.38, .012))},
}
PAPER['thyroid_hypo'] = PAPER['thyroid']


def ms(m, s):
    return f'{m:.2f} ± {s:.2f}'


def uci(out):
    from scipy.stats import ttest_rel
    files = sorted(glob.glob(os.path.join(out, 'uci_folds_*.csv')))
    df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(['ds', 'rep', 'fold', 'variant'])
    df['n_corr_inc'] = df.acc_incomplete * df.n_te_incomplete
    lines = ['| dataset | method | ours complete | ours incomplete | ours incomplete, pooled | paper complete | '
             'paper incomplete | IICN − Mean, incomplete: ours (folds up / down, paired p) / paper |',
             '|---|---|---|---|---|---|---|---|']
    for ds in ['mammo', 'credit', 'diabetes', 'hepatitis', 'thyroid', 'thyroid_hypo']:
        g = df[df.ds == ds]
        if g.empty:
            continue
        a = g.groupby('variant')[['acc_complete', 'acc_incomplete']].agg(['mean', 'std']) * 100
        pooled = {v: 100 * h.n_corr_inc.sum() / h.n_te_incomplete.sum() for v, h in g.groupby('variant')}
        nf = g[g.variant == 'mean_sel'].shape[0]
        for var, name in [('mean_sel', 'Mean'), ('iicn_sel', 'IICN'), ('mean_def', 'Mean, default (no tuning)'),
                          ('iicn_def', 'IICN, default (no tuning)')]:
            if var not in a.index:
                continue
            r = a.loc[var]
            pk = 'IICN' if var.startswith('iicn') else 'Mean'
            pc, pi = PAPER[ds][pk]
            gap = ''
            if var.startswith('iicn'):
                ref = 'mean' + var[4:]
                x = g[g.variant == var].set_index(['rep', 'fold']).acc_incomplete.sort_index()
                z = g[g.variant == ref].set_index(['rep', 'fold']).acc_incomplete.sort_index()
                d = (x - z) * 100
                p = ttest_rel(x, z).pvalue if (d != 0).any() else 1.0
                gap = (f'{d.mean():+.2f} ({(d > 0).sum()} / {(d < 0).sum()} of {len(d)}, p {p:.2f}) / '
                       f'{PAPER[ds]["IICN"][1][0] - PAPER[ds]["Mean"][1][0]:+.2f}')
            lines.append(f'| {ds} ({nf} folds) | {name} | {ms(r[("acc_complete", "mean")], r[("acc_complete", "std")])} | '
                         f'{ms(r[("acc_incomplete", "mean")], r[("acc_incomplete", "std")])} | {pooled[var]:.2f} | '
                         f'{ms(*pc)} | {ms(*pi)} | {gap} |')
    print('\n'.join(lines))
    sel = df[df.variant == 'iicn_sel'].groupby('ds').cfg.agg(lambda s: '; '.join(s))
    print('\nIICN configurations selected per outer fold:')
    print(sel.to_string())
    print('\nMean-MLP configurations selected per outer fold:')
    print(df[df.variant == 'mean_sel'].groupby('ds').cfg.agg(lambda s: '; '.join(s)).to_string())
    print('\nmean early-stopping iteration:')
    print(df[df.variant.isin(['mean_sel', 'iicn_sel'])].groupby(['ds', 'variant']).mean_iter.mean().round(0).to_string())
    # all IICN configurations (test accuracy, for the sensitivity paragraph; not used for selection)
    allc = df[df.variant.str.match(r'iicn_c\d+')].groupby(['ds', 'cfg'])[['acc_incomplete', 'inner_oof_acc']].mean() * 100
    print('\nper-configuration IICN (mean over folds):')
    print(allc.round(2).to_string())


def abide_md(out):
    """Markdown table: selected (inner-OOF) variants of each method, both protocols, both architectures."""
    names = {'mean_sel': 'Mean + MLP', 'miceclip_sel': 'MICE-clip + MLP', 'iicn_sel': 'IICN',
             'iicn_def': 'IICN, default cfg (no tuning)'}
    lines = ['| arch | features | protocol | method | val AUROC | val acc | seeds up | p vs base | IICN − Mean (up, p) | '
             'IICN − MICE (up, p) |', '|---|---|---|---|---|---|---|---|---|---|']
    for sfx, arch in (('', 'paper 4×256'), ('_small', 'small 1×64')):
        f = os.path.join(out, f'abide_val_summary{sfx}.csv')
        if not os.path.exists(f):
            continue
        s = pd.read_csv(f)
        for feat in ('F4c', 'F4h', 'F3'):
            for prot in ('kfold', 'full'):
                for var, name in names.items():
                    if sfx and var.endswith('_def'):  # small network: selected variants only
                        continue
                    r = s[(s.feat == feat) & (s.protocol == prot) & (s.variant == var)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    dm = dc = ''
                    if var.startswith('iicn'):
                        dm = f"{r.d_vs_mean:+.3f} ({int(r.up_vs_mean)}/5, {r.p_vs_mean:.2f})"
                        dc = f"{r.d_vs_miceclip:+.3f} ({int(r.up_vs_miceclip)}/5, {r.p_vs_miceclip:.2f})"
                    lines.append(f'| {arch} | {feat} | {prot} | {name} | {r.auc_mean:.3f} ± {r.auc_sd:.3f} | '
                                 f'{r.acc_mean:.3f} ± {r.acc_sd:.3f} | {int(r.seeds_up)}/5 | {r.p_vs_base:.2f} | {dm} | {dc} |')
    print('\n'.join(lines))


def abide(out):
    f = os.path.join(out, 'abide_val_summary.csv')
    if not os.path.exists(f):
        return
    abide_md(out)
    s = pd.read_csv(f)
    keep = s[s.variant.isin(['mean_sel', 'miceclip_sel', 'iicn_sel', 'mean_def', 'miceclip_def', 'iicn_def'])]
    cols = ['feat', 'protocol', 'variant', 'auc_mean', 'auc_sd', 'acc_mean', 'acc_sd', 'seeds_up', 'p_vs_base',
            'd_vs_mean', 'up_vs_mean', 'p_vs_mean', 'd_vs_miceclip', 'up_vs_miceclip', 'p_vs_miceclip', 'oof_auc', 'cfgs']
    with pd.option_context('display.width', 300, 'display.max_columns', 30, 'display.max_colwidth', 200):
        print(keep[[c for c in cols if c in keep]].round(3).to_string(index=False))
        print()
        print(s[s.variant.str.startswith('iicn_c')][['feat', 'protocol', 'variant', 'auc_mean', 'auc_sd', 'oof_auc',
                                                     'd_vs_mean', 'd_vs_miceclip']].round(3).to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[2] == 'uci':
        uci(sys.argv[1])
    if len(sys.argv) < 3 or sys.argv[2] == 'abide':
        abide_md(sys.argv[1])
