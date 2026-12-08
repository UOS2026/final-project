"""Share of missing cells that Diff-Joint labels MM, per candidate column, training vs validation rows (seeds 0-4),
plus the Diff-Joint training history. Usage: python -I summarize_abide_mm.py <npz_dir> <out_csv>
"""
import json
import sys

import numpy as np
import pandas as pd


def main(d, out):
    rows, hist = [], []
    for seed in range(5):
        z = np.load(f'{d}/abide_s{seed}.npz', allow_pickle=False)
        share = json.loads(str(z['share']))
        for col, (s_tr, s_va) in share.items():
            rows.append(dict(seed=seed, col=col, mm_share_train=s_tr, mm_share_val=s_va))
        for h in json.loads(str(z['history'])):
            hist.append(dict(seed=seed, **h))
    df = pd.DataFrame(rows)
    g = df.groupby('col', sort=False)[['mm_share_train', 'mm_share_val']].mean()
    g.to_csv(out)
    print(g.round(2).to_string())
    print(pd.DataFrame(hist).groupby('it')[['n_mm', 'n_vote', 't_train', 't_sample']].mean().round(1).to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
