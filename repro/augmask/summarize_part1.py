"""Tables for part 1 of the AugMask reproduction (the paper's own UCI benchmarks).

Usage: python -I summarize_part1.py <results/repro_augmask/part1>
Reads <dir>/runs_f{1,5}/<dataset>/mcar/p0.5/seed<s>/<method>.json as written by `python -m augmask.run`.
The README reference numbers (release, --fills 5, one seed) are copied from the upstream README.md.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

METRICS = ('shape', 'trend', 'alpha_precision', 'beta_recall', 'mle')
NAMES = dict(shape='Shape', trend='Trend', alpha_precision='α-Prec', beta_recall='β-Rec', mle='Utility')
README = {  # Adult and Beijing, MCAR 50 %, seed 0, release defaults (upstream README, "Per scenario")
    ('adult', 'tabddpm-noaug'): (81.9, 71.9, 51.5, 15.5, 95.9), ('adult', 'tabddpm-augfull'): (97.2, 92.3, 97.3, 35.1, 96.8),
    ('adult', 'tabddpm-augmask'): (96.2, 92.6, 95.7, 43.3, 97.2),
    ('adult', 'cdtd-noaug'): (83.3, 74.2, 54.1, 16.6, 96.4), ('adult', 'cdtd-meanmask'): (95.3, 92.0, 93.1, 34.4, 96.8),
    ('adult', 'cdtd-augfull'): (96.7, 94.0, 94.8, 37.9, 97.9), ('adult', 'cdtd-augmask'): (98.9, 97.2, 97.3, 46.0, 97.9),
    ('adult', 'tabdiff-noaug'): (81.0, 72.3, 50.8, 15.9, 95.1), ('adult', 'tabdiff-meanmask'): (96.2, 93.6, 96.1, 35.7, 97.5),
    ('adult', 'tabdiff-augfull'): (97.1, 94.2, 98.1, 36.5, 97.2), ('adult', 'tabdiff-augmask'): (99.1, 97.8, 99.4, 45.4, 97.7),
}


def md(df):
    head = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def load(d):
    rows = []
    for f in glob.glob(os.path.join(d, 'runs_f*', '*', 'mcar', 'p0.5', 'seed*', '*.json')):
        parts = f.replace('\\', '/').split('/')
        fills_dir, dataset, seed, method = parts[-6], parts[-5], int(parts[-2][4:]), parts[-1][:-5]
        m = json.load(open(f))
        rows.append(dict(setting=fills_dir, dataset=dataset, seed=seed, method=method, fills=m['fills'],
                         sec=m['seconds'], **{k: 100 * m[k] for k in METRICS}, nan=m['checks']['nan']))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    df = load(sys.argv[1])
    df['mean5'] = df[list(METRICS)].mean(axis=1)
    df.to_csv(os.path.join(sys.argv[1], 'part1_all_runs.csv'), index=False)
    # README check
    rows = []
    for _, r in df[(df.setting == 'runs_f5') & (df.seed == 0)].iterrows():
        ref = README.get((r.dataset, r.method))
        if ref is None:
            continue
        rows.append({'dataset': r.dataset, 'method': r.method,
                     **{NAMES[k]: f'{r[k]:.1f} (README {v:.1f}, Δ {r[k] - v:+.1f})' for k, v in zip(METRICS, ref)}})
    if rows:
        print('## README check (MCAR 50 %, seed 0, --fills 5)\n')
        print(md(pd.DataFrame(rows)))
    # per-run table
    print('\n## All runs (×100)\n')
    t = df.sort_values(['setting', 'dataset', 'seed', 'method'])[
        ['setting', 'dataset', 'seed', 'method', 'fills', *METRICS, 'mean5', 'sec']].round(1)
    print(md(t.rename(columns=NAMES)))
    # strategy comparison, mean over seeds
    print('\n## Mean over seeds (×100)\n')
    g = df.groupby(['setting', 'dataset', 'method'])
    t = g[list(METRICS) + ['mean5']].mean().round(1)
    t['n_seeds'] = g.size()
    print(md(t.reset_index().rename(columns=NAMES)))
    # ordering claim per backbone / setting / dataset / seed
    print('\n## Ordering AugMask > AugFull > NoAug per metric (count of metric wins)\n')
    out = []
    for (st, ds, sd), sub in df.groupby(['setting', 'dataset', 'seed']):
        for bb in ('tabdiff', 'cdtd', 'tabddpm'):
            s = sub.set_index('method')
            need = [f'{bb}-noaug', f'{bb}-augfull', f'{bb}-augmask']
            if not all(n in s.index for n in need):
                continue
            a, f, n = (s.loc[x, list(METRICS)] for x in need[::-1])
            out.append(dict(setting=st, dataset=ds, seed=sd, backbone=bb,
                            **{'AugMask>AugFull': f'{int((a > f).sum())}/5', 'AugFull>NoAug': f'{int((f > n).sum())}/5',
                               'AugMask>NoAug': f'{int((a > n).sum())}/5',
                               'mean5 NoAug/AugFull/AugMask': f'{n.mean():.1f} / {f.mean():.1f} / {a.mean():.1f}'}))
    if out:
        print(md(pd.DataFrame(out)))


if __name__ == '__main__':
    main()
