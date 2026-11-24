"""Learning-curve figure and table (validation only, inductive).

Reads results/lc/lc_*.csv and lc_*_preds.pkl (run_val_improve.py, groups lc:<imputer>): strong stage-3
configurations refit on a stratified 25/50/75/100 % share of each seed's training split; scored on the full
validation split. The "ensemble" curve averages every configuration's P(ASD) per (seed, fraction, draw).

Usage: python -I make_learning_curve.py <abide.csv> <lc_dir> <out_prefix> [<grape_lc_dir>]
Writes <out_prefix>.pdf / .png / .csv. With <grape_lc_dir> (grape_inductive.py lc: inductive GRAPE refit on the
same subsamples) a "GRAPE (avg)" curve is added: the plain average of its configurations' P(ASD).
"""
import glob
import os
import pickle
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L


def main():
    csv, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
    gd = sys.argv[4] if len(sys.argv) > 4 else None
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    rows = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, 'lc_*.csv')))])
    preds = {}
    for f in sorted(glob.glob(os.path.join(d, 'lc_*_preds.pkl'))):
        preds.update(pickle.load(open(f, 'rb')))
    keys = pd.DataFrame([dict(k=k, seed=k[4], frac=k[5], rep=k[6]) for k in preds])
    ens = []
    for (s, fr, rp), g in keys.groupby(['seed', 'frac', 'rep']):
        va = L.random_split(len(y), s)[1]
        pv = np.mean([preds[k][0] for k in g.k], 0)
        ens.append(dict(model='ensemble', seed=s, frac=fr, rep=rp, val_auc=roc_auc_score(y[va], pv),
                        val_acc=accuracy_score(y[va], pv > 0.5)))
    if gd:
        gp = {}
        for f in sorted(glob.glob(os.path.join(gd, 'lc_grape_*_preds.pkl'))):
            gp.update(pickle.load(open(f, 'rb')))
        gk = pd.DataFrame([dict(k=k, seed=k[4], frac=k[5], rep=k[6]) for k in gp])
        for (s, fr, rp), g in gk.groupby(['seed', 'frac', 'rep']):
            va = L.random_split(len(y), s)[1]
            pv = np.mean([gp[k][0] for k in g.k], 0)
            ens.append(dict(model='GRAPE (avg)', seed=s, frac=fr, rep=rp, val_auc=roc_auc_score(y[va], pv),
                            val_acc=accuracy_score(y[va], pv > 0.5)))
    best_hp = rows.groupby(['model', 'frac', 'seed', 'rep']).val_auc.mean().reset_index()  # mean over imputers/hps
    allr = pd.concat([best_hp, pd.DataFrame(ens)])
    per_seed = allr.groupby(['model', 'frac', 'seed']).val_auc.mean().reset_index()  # mean over draws
    tab = per_seed.groupby(['model', 'frac']).val_auc.agg(['mean', 'std']).reset_index()
    n_train = rows.groupby('frac').n_train.mean()
    tab['n_train'] = tab.frac.map(n_train).astype(int)
    tab.to_csv(out + '.csv', index=False)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m, g in tab.groupby('model'):
        if m == 'ensemble':
            ax.errorbar(g.n_train, g['mean'], yerr=g['std'], color='black', lw=2, marker='o', ms=4, capsize=2,
                        label='ensemble', zorder=5)
        elif m == 'GRAPE (avg)':
            ax.errorbar(g.n_train, g['mean'], yerr=g['std'], color='teal', lw=1.5, ls='-.', marker='s', ms=3,
                        capsize=2, label=m, zorder=4)
        else:
            ax.plot(g.n_train, g['mean'], lw=1, marker='.', alpha=0.6, label=m)
    ax.axhline(0.638, color='gray', ls='--', lw=1)
    ax.text(n_train.min(), 0.640, 'baseline (222 train)', fontsize=6, color='gray', va='bottom')
    ax.set_xscale('log', base=2)
    ax.set_xticks(n_train.values)
    ax.set_xticklabels([str(int(v)) for v in n_train.values])
    ax.set_xlabel('training subjects (stratified subsample of the train split)', fontsize=7)
    ax.set_ylabel('validation AUROC', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5, ncol=2, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    print(tab[tab.model.isin(['ensemble', 'GRAPE (avg)'])].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
