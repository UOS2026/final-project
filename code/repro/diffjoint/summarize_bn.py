"""Summarise the Part 1 JSON files: mean +- sd over seeds per (mech, ratio, method), next to the paper's numbers.
Usage: python -I summarize_bn.py <bn_json_dir>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

PAPER = {  # Table 1 (ACC_out %, RMSE_out) and Table 2 (MM recall / precision %), MCAR
    ('mcar', 10): dict(dj=(78.34, 5.09), mf=(30.40, 4.76), mm=(30.40, 4.85), rec=92.02, prec=73.45),
    ('mcar', 20): dict(dj=(69.35, 5.08), mf=(42.40, 5.01), mm=(42.40, 4.96), rec=84.19, prec=59.33),
    ('mcar', 30): dict(dj=(63.65, 5.06), mf=(49.23, 5.04), mm=(49.23, 5.02), rec=76.55, prec=50.80),
    ('mcar', 40): dict(dj=(65.92, 4.99), mf=(53.83, 5.21), mm=(53.83, 5.00), rec=76.99, prec=43.54),
}
METHODS = [('meanmode_out', 'Mean/Mode'), ('missforest_out', 'missForest'),
           ('diffjoint_out_own', 'Diff-Joint (test 2-means on test rows)'),
           ('diffjoint_out_train', 'Diff-Joint (train thresholds)'),
           ('diffjoint_out_voteonly', 'Diff-Joint, c vote only'), ('diffjoint_out_nomm', 'Diff-Joint, no MM'),
           ('diffjoint_in', 'Diff-Joint in-sample (train)')]


def main(d):
    rows = []
    for f in sorted(glob.glob(f'{d}/bn_*.json')):
        r = json.load(open(f))
        for k, name in METHODS:
            m = r[k]
            rows.append(dict(mech=r['mech'], ratio=int(round(r['ratio'] * 100)), seed=r['seed'], method=name,
                             acc=100 * m['acc'], rmse=m['rmse'], rec=100 * m['mm_recall'], prec=100 * m['mm_precision'],
                             acc_D1=100 * m['acc_D1'], acc_D2=100 * m['acc_D2'], acc_D3=100 * m['acc_D3'],
                             rec_C1=100 * m['rec_C1'], prec_C1=100 * m['prec_C1'], rec_D2=100 * m['rec_D2'],
                             prec_D2=100 * m['prec_D2'], rec_D3=100 * m['rec_D3'], prec_D3=100 * m['prec_D3']))
    df = pd.DataFrame(rows)
    df.to_csv(f'{d}/bn_all_seeds.csv', index=False)
    g = df.groupby(['mech', 'ratio', 'method'], sort=False)
    agg = g.agg(n=('seed', 'size'), **{f'{c}_{s}': (c, s) for c in ('acc', 'rmse', 'rec', 'prec', 'acc_D1', 'acc_D2',
                                                                    'acc_D3', 'rec_C1', 'prec_C1', 'rec_D2', 'prec_D2',
                                                                    'rec_D3', 'prec_D3') for s in ('mean', 'std')})
    agg.to_csv(f'{d}/bn_summary.csv')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(agg[['n', 'acc_mean', 'acc_std', 'rmse_mean', 'rmse_std', 'rec_mean', 'rec_std', 'prec_mean',
                   'prec_std']].round(2).to_string())
        print(agg[['acc_D1_mean', 'acc_D2_mean', 'acc_D3_mean', 'rec_C1_mean', 'prec_C1_mean', 'rec_D2_mean',
                   'prec_D2_mean', 'rec_D3_mean', 'prec_D3_mean']].round(1).to_string())
    hist = []
    for f in sorted(glob.glob(f'{d}/bn_*.json')):
        r = json.load(open(f))
        for h in r['history']:
            hist.append(dict(ratio=int(round(r['ratio'] * 100)), seed=r['seed'], **h))
    H = pd.DataFrame(hist)
    H.to_csv(f'{d}/bn_history.csv', index=False)
    print(H.groupby(['ratio', 'it'])[['in_acc', 'in_rmse', 'in_mm_recall', 'in_mm_precision', 'epochs', 't_sample']]
          .mean().round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
