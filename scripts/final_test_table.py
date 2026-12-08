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


A2_PAIRS = [('L4 (c) S+T+H, per-subject', 'L3 (a) S+T, per-subject'),
            ('L4 (c) S+T+H, per-subject', 'L2 (b) final-RF recipe'),
            ('L4 (c) S+T+H, per-subject', 'L5 quadratic GLM (7 coefficients)'),
            ('L9 chance-corrected site-penalty forest, mu=4', 'L8 plain forest'),
            ('L6 PCF (fractional descent)', 'L8 plain forest'),
            ('L7 PC-GLM (strict pairs)', 'L5 quadratic GLM (7 coefficients)')]


def abide2_tables(r):
    """Tables of the ABIDE II external test (results/final_test/abide2_external.csv)."""
    base = 'L1 baseline (zero fill + MLP)'
    ms = lambda v: f'{f3(v.mean())} ± {f3(v.std())}'
    for inp in ('main', 'cellblank'):
        t = r[r.inputs == inp]
        b = t[t.model == base].set_index('seed')
        print(f'\n[ABIDE II, {inp}]')
        print('| 모델 | ABIDE I val | ABIDE I 테스트 | ABIDE II AUROC | 기관 안 AUROC | 두 기관 제외 | 정확도 | ABIDE II − 기준선 (높은 seed, p) |')
        print('|---|---|---|---|---|---|---|---|')
        for m in dict.fromkeys(t.model):
            g = t[t.model == m].set_index('seed')
            cell = '–'
            if m != base:
                d = g.auc - b.auc
                cell = f'{sg(d.mean())} ({int((d > 0).sum())}/5, p {stats.ttest_1samp(d, 0).pvalue:.4f})'
            print(f'| {m} | {f3(g.abide1_val_auc.mean())} | {f3(g.abide1_test_auc.mean())} | **{f3(g.auc.mean())}** ± '
                  f'{f3(g.auc.std())} | {ms(g.within_site_auc)} | {ms(g.auc_excl_asd_only_sites)} | '
                  f'{"–" if g.acc.isna().all() else ms(g.acc)} | {cell} |')
        print('\n| 모델 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |')
        print('|---|---|---|---|---|---|')
        for m in dict.fromkeys(t.model):
            g = t[t.model == m].set_index('seed')
            print(f'| {m} | ' + ' | '.join(f3(g.auc[s]) for s in range(5)) + ' |')
        print('\n| 비교 (A − B) | ABIDE II 차이 | A가 높은 seed | 짝지은 p | 기관 안 차이 |')
        print('|---|---|---|---|---|')
        for a, c in A2_PAIRS:
            A, B = t[t.model == a].set_index('seed'), t[t.model == c].set_index('seed')
            d, dw = A.auc - B.auc, A.within_site_auc - B.within_site_auc
            print(f'| {a} − {c} | {sg(d.mean())} | {int((d > 0).sum())}/5 | {stats.ttest_1samp(d, 0).pvalue:.3f} | {sg(dw.mean())} |')
        v = t.groupby('model', sort=False)[['abide1_val_auc', 'abide1_test_auc', 'auc', 'within_site_auc']].mean()
        w = v.dropna()
        print(f'\n{inp}: ABIDE II minus ABIDE I test, models with a test value (n = {len(w)}): mean '
              f'{(w.auc - w.abide1_test_auc).mean():+.4f}, range {(w.auc - w.abide1_test_auc).min():+.4f} to '
              f'{(w.auc - w.abide1_test_auc).max():+.4f}; Spearman of mean ABIDE I test and mean ABIDE II AUROC '
              f'{stats.spearmanr(w.abide1_test_auc, w.auc).statistic:.3f}; of ABIDE I val and ABIDE II (n = {len(v)}) '
              f'{stats.spearmanr(v.abide1_val_auc, v.auc).statistic:.3f}')
    m_, c_ = (r[r.inputs == k].set_index(['model', 'seed']).auc for k in ('main', 'cellblank'))
    d = (c_ - m_).groupby('model', sort=False).mean()
    print('\ncellblank minus main, pooled AUROC per model: ' + ', '.join(f'{k.split(",")[0][:28]} {v:+.4f}' for k, v in d.items()))


def main():
    out = sys.argv[1]
    res = pd.read_csv(os.path.join(out, 'final_test_results.csv'))
    sys.stdout.reconfigure(encoding='utf-8')
    pos = {m: i for i, m in enumerate(dict.fromkeys(res.model))}
    # L = leak-free models of the plan, C = added comparison baselines (leak-free), O = original inputs
    order = sorted(pos, key=lambda m: ('LCO'.index(m[0]), int(''.join(c for c in m.split()[0][1:] if c.isdigit())), pos[m]))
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

    # team candidate against every comparison model (other people's methods, leak-free); descriptive, same once-scored numbers
    cand = 'L4 (c) S+T+H, per-subject'
    comp = [m for m in order if m.startswith(('L1 ', 'L11', 'C'))]
    if cand in g.groups and comp:
        A = g.get_group(cand).set_index('seed')
        print('\n| 비교군 모델 | val | 테스트 | (c) − 비교군, 테스트 | (c)가 높은 seed | 짝지은 p |')
        print('|---|---|---|---|---|---|')
        for m in sorted(comp, key=lambda m: -v.loc[m, 'test_auc']):
            Bm = g.get_group(m).set_index('seed')
            dt = A.test_auc - Bm.test_auc
            print(f'| {m} | {f3(Bm.val_auc.mean())} | {f3(Bm.test_auc.mean())} ± {f3(Bm.test_auc.std())} | {sg(dt.mean())} | '
                  f'{int((dt > 0).sum())}/5 | {stats.ttest_1samp(dt, 0).pvalue:.3f} |')
        cv = v.loc[comp]
        print(f'comparison models: n = {len(comp)}; test AUROC range {cv.test_auc.min():.3f} to {cv.test_auc.max():.3f}; '
              f'test minus val: mean {(cv.test_auc - cv.val_auc).mean():+.4f}; Spearman val vs test '
              f'{stats.spearmanr(cv.val_auc, cv.test_auc).statistic:.3f}')

    a2 = os.path.join(out, 'abide2_external.csv')
    if os.path.exists(a2):
        abide2_tables(pd.read_csv(a2))

    ct = os.path.join(out, 'final_test_conformal_triage.csv')
    if os.path.exists(ct):
        c = pd.read_csv(ct).groupby('split').mean(numeric_only=True).drop(columns='seed')
        print('\n' + c.T[['val', 'test']].round(4).to_string())


if __name__ == '__main__':
    main()
