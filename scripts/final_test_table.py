"""Prints the tables of results/final_test_note.md from the files written by scripts/run_final_test.py and
scripts/score_final_test_grid.py.  Reads only result files: nothing is fit or scored here.

Usage (from final/):  python -I scripts/final_test_table.py results/final_test
Code by Claude (on request).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [  # (A, B): paired difference A - B over the five seeds; descriptive, read from the same once-scored numbers
    ('L4 (c) S+T+H, per-subject', 'L3 (a) S+T, per-subject'),
    ('L4 (c) S+T+H, per-subject', 'L2 (b) final-RF recipe'),
    ('L4 (c) S+T+H, per-subject', 'L5 quadratic GLM (7 coefficients)'),
    ('L9 chance-corrected site-penalty forest, mu=4', 'L8 plain forest'),
    ('L6 PCF (fractional descent)', 'L8 plain forest'),
    ('L7 PC-GLM (strict pairs)', 'L5 quadratic GLM (7 coefficients)'),
    ('L13 stage-3 grand ensemble (2,109 configs)', 'L4 (c) S+T+H, per-subject'),
    ('O12 final RF (saved models)', 'L2 (b) final-RF recipe'),
    ('O13 stage-3 grand ensemble (2,109 configs)', 'L13 stage-3 grand ensemble (2,109 configs)'),
]


def f3(x):
    return '–' if pd.isna(x) else f'{x:.3f}'.lstrip('0') if 0 <= x < 1 else f'{x:.3f}'


def sg(x):
    return '–' if pd.isna(x) else f'{x:+.3f}'.replace('+0.', '+.').replace('-0.', '−.')


def main():
    out = sys.argv[1]
    res = pd.read_csv(os.path.join(out, 'final_test_results.csv'))
    sys.stdout.reconfigure(encoding='utf-8')
    pos = {m: i for i, m in enumerate(dict.fromkeys(res.model))}
    order = sorted(pos, key=lambda m: (m[0] != 'L', int(''.join(c for c in m.split()[0][1:] if c.isdigit())), pos[m]))
    g = res.groupby('model')
    base = res[res.model.str.startswith('L1 ')].set_index('seed')
    print('| 모델 | 입력 | val AUROC | 테스트 AUROC | val 정확도 | 테스트 정확도 | 테스트 AUROC − 기준선 (높은 seed, p) |')
    print('|---|---|---|---|---|---|---|')
    for m in order:
        d = g.get_group(m).set_index('seed')
        cell = '–'
        if d.input_setting.iloc[0] == 'leak-free' and not m.startswith('L1 '):
            diff = d.test_auc - base.test_auc
            cell = f'{sg(diff.mean())} ({int((diff > 0).sum())}/5, p {stats.ttest_1samp(diff, 0).pvalue:.4f})'
        acc = (lambda c: '–' if d[c].isna().all() else f'{f3(d[c].mean())} ± {f3(d[c].std())}')
        print(f'| {m} | {d.input_setting.iloc[0]} | {f3(d.val_auc.mean())} ± {f3(d.val_auc.std())} | '
              f'**{f3(d.test_auc.mean())}** ± {f3(d.test_auc.std())} | {acc("val_acc")} | {acc("test_acc")} | {cell} |')

    print('\n| 모델 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |')
    print('|---|---|---|---|---|---|')
    for m in order:
        d = g.get_group(m).set_index('seed')
        print(f'| {m} | ' + ' | '.join(f3(d.test_auc[s]) for s in range(5)) + ' |')

    print('\n| 비교 (A − B) | val 차이 | 테스트 차이 | A가 높은 seed (테스트) | 짝지은 p (테스트) |')
    print('|---|---|---|---|---|')
    for a, b in PAIRS:
        if a not in g.groups or b not in g.groups:
            continue
        A, B = g.get_group(a).set_index('seed'), g.get_group(b).set_index('seed')
        dv, dt = A.val_auc - B.val_auc, A.test_auc - B.test_auc
        print(f'| {a} − {b} | {sg(dv.mean())} | {sg(dt.mean())} | {int((dt > 0).sum())}/5 | '
              f'{stats.ttest_1samp(dt, 0).pvalue:.3f} |')

    v = res.groupby('model')[['val_auc', 'test_auc']].mean().loc[order]
    lf = [m for m in order if m.startswith('L')]
    rho = stats.spearmanr(v.loc[lf, 'val_auc'], v.loc[lf, 'test_auc'])
    print(f'\nleak-free models: n = {len(lf)}, Spearman rank correlation of mean val and mean test AUROC = '
          f'{rho.statistic:.3f}; test minus val: mean {np.mean(v.test_auc - v.val_auc):+.4f}, '
          f'range {np.min(v.test_auc - v.val_auc):+.4f} to {np.max(v.test_auc - v.val_auc):+.4f}')

    ct = os.path.join(out, 'final_test_conformal_triage.csv')
    if os.path.exists(ct):
        c = pd.read_csv(ct).groupby('split').mean(numeric_only=True).drop(columns='seed')
        print('\n' + c.T[['val', 'test']].round(4).to_string())


if __name__ == '__main__':
    main()
