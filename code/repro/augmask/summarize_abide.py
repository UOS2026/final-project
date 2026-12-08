"""Tables for the ABIDE part of the AugMask reproduction (validation only).

Usage: python -I summarize_abide.py <results/repro_augmask> [<results/s11>]
Reads abide_lgbms.csv / _preds.pkl (part 2a) and, if present, abide_gen.csv / _preds.pkl (part 2b).
The 'ensemble' of a configuration is the plain average of the 6 stage-11 students' validation probabilities; with
M draws each student's probability is first averaged over the draws 0..M-1.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, roc_auc_score

BASELINE = np.array([.667, .644, .633, .654, .593])  # notebook baseline (zero fill + MLP), val AUROC per seed
SEEDS = range(5)
MODELS = ('cat', 'rf', 'et', 'xgb', 'lgbm', 'lr')


def md(df, index=True):
    """A DataFrame as a Markdown table (no tabulate dependency)."""
    df = df.reset_index() if index else df
    head = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def fmt(v):
    return f'{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}'


def part_a(d):
    with open(os.path.join(d, 'abide_lgbms_preds.pkl'), 'rb') as fh:
        P = pickle.load(fh)
    corr = os.path.join(d, 'abide_lgbms_corrected_preds.pkl')
    extra = []
    if os.path.exists(corr):  # follow-up: LGBM-S with the log-chi^2 variance correction
        with open(corr, 'rb') as fh:
            P.update(pickle.load(fh))
        extra = [(f'LGBM-S corrected, M = {M}', 'lgbmsc', M) for M in (1, 5, 10)]
    configs = [('MICE-clip', 'miceclip', 1), ('MissForest', 'missforest', 1), ('LGBM mean (no sampling)', 'lgbmmean', 1),
               ('LGBM-S, M = 1', 'lgbms', 1), ('LGBM-S, M = 5', 'lgbms', 5), ('LGBM-S, M = 10', 'lgbms', 10),
               ('MICE posterior, M = 1', 'micepost', 1), ('MICE posterior, M = 5', 'micepost', 5),
               ('MICE posterior, M = 10', 'micepost', 10)] + extra
    ens, acc, per = {}, {}, {}
    for name, var, M in configs:
        ens[name], acc[name], per[name] = [], [], {m: [] for m in MODELS}
        for s in SEEDS:
            yv = P[('y_va', s)]
            ps = {m: np.mean([P[(var, k, m, s)] for k in range(M)], 0) for m in MODELS}
            for m in MODELS:
                per[name][m].append(roc_auc_score(yv, ps[m]))
            pe = np.mean([ps[m] for m in MODELS], 0)
            ens[name].append(roc_auc_score(yv, pe))
            acc[name].append(accuracy_score(yv, pe > 0.5))
    ref = np.array(ens['MICE-clip'])
    rows = []
    for name, _, _ in configs:
        a = np.array(ens[name])
        p = ttest_rel(a, ref).pvalue if name != 'MICE-clip' else np.nan
        rows.append({'imputer': name, 'ensemble val AUROC': fmt(a), 'val acc': fmt(acc[name]),
                     'seeds up vs baseline': f'{int((a > BASELINE).sum())}/5',
                     'Δ vs MICE-clip': '—' if name == 'MICE-clip' else f'{(a - ref).mean():+.3f}',
                     'paired p vs MICE-clip': '—' if name == 'MICE-clip' else f'{p:.2f}',
                     'seeds > MICE-clip': '—' if name == 'MICE-clip' else f'{int((a > ref).sum())}/5',
                     'per-seed AUROC': ' / '.join(f'{v:.3f}' for v in a)})
    # several imputers in one ensemble (stage 11's 'none' = the 12 MICE-clip + MissForest students)
    combos = [('MICE-clip + MissForest (stage-11 "none", 12 members)', [('miceclip', 1), ('missforest', 1)]),
              ('MICE-clip + MissForest + LGBM-S M = 10 (18 members)', [('miceclip', 1), ('missforest', 1), ('lgbms', 10)]),
              ('MissForest + LGBM-S M = 10 (12 members)', [('missforest', 1), ('lgbms', 10)])]
    cref = None
    for name, members in combos:
        a, ac = [], []
        for s in SEEDS:
            yv = P[('y_va', s)]
            pe = np.mean([np.mean([P[(var, k, m, s)] for k in range(M)], 0) for var, M in members for m in MODELS], 0)
            a.append(roc_auc_score(yv, pe))
            ac.append(accuracy_score(yv, pe > 0.5))
        a = np.array(a)
        cref = a if cref is None else cref
        rows.append({'imputer': name, 'ensemble val AUROC': fmt(a), 'val acc': fmt(ac),
                     'seeds up vs baseline': f'{int((a > BASELINE).sum())}/5',
                     'Δ vs MICE-clip': f'{(a - ref).mean():+.3f}',
                     'paired p vs MICE-clip': f'{ttest_rel(a, ref).pvalue:.2f}' + (
                         '' if a is cref else f' (vs stage-11 "none": Δ {(a - cref).mean():+.3f}, '
                                              f'p = {ttest_rel(a, cref).pvalue:.2f})'),
                     'seeds > MICE-clip': f'{int((a > ref).sum())}/5',
                     'per-seed AUROC': ' / '.join(f'{v:.3f}' for v in a)})
    t1 = pd.DataFrame(rows)
    t2 = pd.DataFrame({name: {m: np.mean(per[name][m]) for m in MODELS} for name, _, _ in configs}).T.round(3)
    # pooled student-level paired test vs MICE-clip (30 seed x student pairs)
    pooled = []
    for name, _, _ in configs[1:]:
        a = np.concatenate([per[name][m] for m in MODELS])
        b = np.concatenate([per['MICE-clip'][m] for m in MODELS])
        pooled.append({'imputer': name, 'mean Δ single-student AUROC': f'{(a - b).mean():+.4f}',
                       'pairs better': f'{int((a > b).sum())}/30', 'paired p (30 pairs)': f'{ttest_rel(a, b).pvalue:.3f}'})
    return t1, t2, pd.DataFrame(pooled), ens


def part_b(d):
    path = os.path.join(d, 'abide_gen_preds.pkl')
    if not os.path.exists(path):
        return None, None
    with open(path, 'rb') as fh:
        P = pickle.load(fh)
    variants = sorted({k[0] for k in P if k[0] != 'y_va'}, key=lambda v: (v != 'none', v))
    ens, acc = {}, {}
    for v in variants:
        ens[v], acc[v] = [], []
        for s in SEEDS:
            yv = P[('y_va', s)]
            pe = np.mean([P[(v, m, s)] for m in MODELS], 0)
            ens[v].append(roc_auc_score(yv, pe))
            acc[v].append(accuracy_score(yv, pe > 0.5))
    ref = np.array(ens['none'])
    rows = []
    for v in variants:
        a = np.array(ens[v])
        rows.append({'variant': v, 'ensemble val AUROC': fmt(a), 'val acc': fmt(acc[v]),
                     'seeds up vs baseline': f'{int((a > BASELINE).sum())}/5',
                     'Δ vs none': '—' if v == 'none' else f'{(a - ref).mean():+.3f}',
                     'paired p vs none': '—' if v == 'none' else f'{ttest_rel(a, ref).pvalue:.2f}',
                     'seeds > none': '—' if v == 'none' else f'{int((a > ref).sum())}/5'})
    chk = os.path.join(d, 'abide_gen_checks.csv')
    return pd.DataFrame(rows), (pd.read_csv(chk) if os.path.exists(chk) else None)


def main():
    d = sys.argv[1]
    sys.stdout.reconfigure(encoding='utf-8')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    t1, t2, t3, ens = part_a(d)
    print('## Part 2a: ensemble of the 6 students\n')
    print(md(t1, False))
    print('\n## Part 2a: mean val AUROC per student\n')
    print(md(t2))
    print('\n## Part 2a: student-level paired comparison vs MICE-clip\n')
    print(md(t3, False))
    if len(sys.argv) > 2:  # consistency check with stage 11 'F3|none'
        for imp in ('miceclip', 'missforest'):
            f = os.path.join(sys.argv[2], f's11_{imp}.csv')
            if os.path.exists(f):
                s11 = pd.read_csv(f)
                s11 = s11[s11.feat == 'F3|none'].set_index(['model', 'seed']).val_auc
                mine = pd.read_csv(os.path.join(d, 'abide_lgbms.csv'))
                mine = mine[mine.variant == imp].set_index(['model', 'seed']).val_auc
                diff = (mine - s11.reindex(mine.index)).abs().max()
                print(f'\nstage-11 consistency ({imp}): max |Δ val AUROC| per (student, seed) = {diff:.2e}')
    rm = os.path.join(d, 'abide_lgbms_rmse2.csv')
    rm = rm if os.path.exists(rm) else os.path.join(d, 'abide_lgbms_rmse.csv')
    if os.path.exists(rm):
        r = pd.read_csv(rm).groupby('imputer', sort=False).rmse.agg(['mean', 'std']).round(4)
        print('\n## Label-free check: RMSE on 10 % hidden observed numeric training cells (seeds 0-2)\n')
        print(md(r))
    b, chk = part_b(d)
    if b is not None:
        print('\n## Part 2b: TabDiff generators, ensemble of the 6 students\n')
        print(md(b, False))
        if chk is not None:
            print('\n## Part 2b: generator checks (mean over seeds)\n')
            print(md(chk.groupby("generator").mean(numeric_only=True).drop(columns="seed").round(3).T))


if __name__ == '__main__':
    main()
