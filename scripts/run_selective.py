"""Selective prediction (reject option) on the existing validation predictions. Validation only, inductive.

Idea: the model labels only the subjects it is most confident about (largest |P(ASD) - 0.5|) and refers the
rest ("abstain"). Accuracy is then reported on the labeled (covered) subjects, as a function of coverage.
No model is refit; the script only reads the saved stage-3 predictions (validation + 5-fold OOF training
probabilities) and refits the notebook baseline (zero fill + MLP), which has no saved predictions.

Two analyses:
  1. Accuracy-coverage curve on validation (the curve itself uses validation labels only to score it).
  2. A test-ready rule: the confidence cutoff for a target coverage is fixed on the OOF *training*
     predictions (training labels are not even needed), then applied to validation. The realized
     coverage and accuracy show what a pre-registered rule would give on the test set.

Usage: python -I run_selective.py <abide.csv> <results_dir> <out_dir> <fig_dir>
  results_dir must hold improve/, subsets/ and improve3c/ (the 2,001-config grand ensemble).
Writes <out_dir>/selective_curve.csv, selective_rule.csv, selective_groups.csv, selective_per_seed.csv
and <fig_dir>/fig9_selective.{png,pdf}. No test predictions are made or read.
"""
import glob
import os
import pickle
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import abide_lab as L
import figstyle as S

CFG = ['feat', 'imp', 'model', 'hp']
COVERAGES = np.round(np.arange(0.10, 1.001, 0.05), 2)
RULE_COVERAGES = (0.3, 0.5, 0.7)


def load_stage3(results_dir):
    dirs = [os.path.join(results_dir, d) for d in ('improve', 'subsets', 'improve3c')]
    files = sorted(f for x in dirs for f in glob.glob(os.path.join(x, '*.csv')))
    rows = pd.concat([pd.read_csv(f) for f in files
                      if not os.path.basename(f).startswith(('posthoc', 'smoke', 'grape_smoke'))])
    rows = rows[CFG + ['seed', 'val_auc', 'oof_auc']]
    preds = {}
    for f in sorted(f for x in dirs for f in glob.glob(os.path.join(x, '*_preds.pkl'))):
        if not os.path.basename(f).startswith(('smoke', 'grape_smoke')):
            preds.update(pickle.load(open(f, 'rb')))
    a = rows.groupby(CFG).agg(val_auc=('val_auc', 'mean'), oof_auc=('oof_auc', 'mean'),
                              n=('seed', 'size')).reset_index()
    a = a[a.n == 5]
    return a, preds


def candidates(a, preds):
    """{name: {seed: (p_val, p_oof)}} for the ensembles that are not chosen on validation."""
    key = lambda r: tuple(r[c] for c in CFG)
    allcfg = [key(r) for _, r in a.iterrows()]
    w = a.sort_values('oof_auc', ascending=False).groupby('model').head(1)
    oof_fams = [key(r) for _, r in w.iterrows()]
    cat = [key(r) for _, r in w[w.model == 'cat'].iterrows()]

    def ens(members):
        return {s: (np.mean([preds[m + (s,)][0] for m in members], 0),
                    np.mean([preds[m + (s,)][1] for m in members], 0)) for s in L.SEEDS}

    return {f'Grand ensemble ({len(allcfg):,} configs)': ens(allcfg),
            f'OOF-selected ensemble ({len(oof_fams)} families)': ens(oof_fams),
            'OOF-selected CatBoost': ens(cat)}


def baseline(df):
    X, y = L.preprocess_baseline(df)
    out = {}
    for s in L.SEEDS:
        tr, va, _ = L.random_split(len(y), s)
        Xi = L.impute(X, tr, 'zero')
        f = L.fit_model('mlp', Xi[tr], y[tr], Xi[va], y[va], s, {})
        out[s] = (f(Xi[va]), None)
    return out


def covered_stats(y, p, mask):
    yc, pc = y[mask], p[mask] > 0.5
    return dict(coverage=mask.mean(), n=int(mask.sum()), acc=(yc == pc).mean() if mask.any() else np.nan,
                sens=pc[yc == 1].mean() if (yc == 1).any() else np.nan,
                spec=(~pc[yc == 0]).mean() if (yc == 0).any() else np.nan,
                asd_rate=yc.mean() if mask.any() else np.nan)


def top_k_mask(p, cov):
    conf = np.abs(p - 0.5)
    k = int(np.ceil(cov * len(p)))
    order = np.argsort(-conf, kind='stable')
    m = np.zeros(len(p), bool)
    m[order[:k]] = True
    return m


def main():
    csv, results_dir, out_dir, fig_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    a, preds = load_stage3(results_dir)
    models = {'Baseline: zero fill + MLP': baseline(df), **candidates(a, preds)}

    curve, rule, per_seed, groups = [], [], [], []
    for name, by_seed in models.items():
        for s, (pv, po) in by_seed.items():
            _, va, _ = L.random_split(len(y), s)
            yv = y[va]
            auc = roc_auc_score(yv, pv)
            risks = []
            for cov in COVERAGES:
                st = covered_stats(yv, pv, top_k_mask(pv, cov))
                risks.append(1 - st['acc'])
                curve.append(dict(model=name, seed=s, target=cov, **st))
            per_seed.append(dict(model=name, seed=s, val_auc=auc, aurc=np.trapezoid(risks, COVERAGES) / (COVERAGES[-1] - COVERAGES[0])))
            # who is labeled vs referred at 50% coverage
            m = top_k_mask(pv, 0.5)
            sub = df.iloc[va]
            for lab, mm in (('labeled (top 50%)', m), ('referred (bottom 50%)', ~m)):
                groups.append(dict(model=name, seed=s, group=lab, n=int(mm.sum()), asd_rate=yv[mm].mean(),
                                   fiq_median=sub.FIQ[mm].median(), fiq_missing=sub.FIQ[mm].isna().mean(),
                                   fd_median=sub.func_mean_fd[mm].median(), female=(sub.SEX[mm] == 2).mean(),
                                   age_median=sub.AGE_AT_SCAN[mm].median()))
            if po is None:
                continue
            for cov in RULE_COVERAGES:  # cutoff fixed on training OOF predictions, applied to validation
                cut = np.quantile(np.abs(po - 0.5), 1 - cov)
                st = covered_stats(yv, pv, np.abs(pv - 0.5) >= cut)
                rule.append(dict(model=name, seed=s, target=cov, cutoff=cut, **st))

    curve, rule, per_seed, groups = map(pd.DataFrame, (curve, rule, per_seed, groups))
    agg = lambda d, by: d.groupby(by, sort=False).agg(['mean', 'std']).round(4)
    curve_s = agg(curve.drop(columns='seed'), ['model', 'target'])
    rule_s = agg(rule.drop(columns='seed'), ['model', 'target'])
    groups_s = agg(groups.drop(columns='seed'), ['model', 'group'])
    curve_s.to_csv(os.path.join(out_dir, 'selective_curve.csv'))
    rule_s.to_csv(os.path.join(out_dir, 'selective_rule.csv'))
    groups_s.to_csv(os.path.join(out_dir, 'selective_groups.csv'))
    per_seed.to_csv(os.path.join(out_dir, 'selective_per_seed.csv'), index=False)

    pd.set_option('display.width', 250)
    print(per_seed.groupby('model', sort=False)[['val_auc', 'aurc']].agg(['mean', 'std']).round(3))
    show = curve[curve.target.isin([0.2, 0.3, 0.5, 0.7, 1.0])]
    print(show.groupby(['model', 'target'], sort=False)[['acc', 'sens', 'spec']].agg(['mean', 'std']).round(3))
    print(rule_s[[('coverage', 'mean'), ('coverage', 'std'), ('acc', 'mean'), ('acc', 'std'),
                  ('sens', 'mean'), ('spec', 'mean')]])
    print(groups_s)

    # figure: accuracy vs coverage (mean +- sd over seeds)
    S.setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    colors = [S.INK2, S.CAT[2], S.CAT[6], S.CAT[3]]  # panel b keeps the TC blue / ASD orange convention
    for i, name in enumerate(models):
        d = curve[curve.model == name].groupby('target').acc.agg(['mean', 'std'])
        c = colors[i]
        ax[0].plot(d.index * 100, d['mean'], color=c, lw=1.8, label=name)
        ax[0].fill_between(d.index * 100, d['mean'] - d['std'], d['mean'] + d['std'], color=c, alpha=0.12, lw=0)
    ax[0].set_xlabel('Coverage: subjects labeled (%)')
    ax[0].set_ylabel('Validation accuracy on labeled subjects')
    ax[0].set_xlim(100, 10)
    ax[0].legend(frameon=False, loc='upper left')
    ax[0].set_title('a  Accuracy vs coverage (mean ± sd, 5 seeds)', loc='left')
    gname = next(n for n in models if n.startswith('Grand'))
    d = curve[curve.model == gname].groupby('target')[['sens', 'spec']].mean()
    ax[1].plot(d.index * 100, d.sens, color=S.ASD, lw=1.8, label='Sensitivity (ASD)')
    ax[1].plot(d.index * 100, d.spec, color=S.TC, lw=1.8, label='Specificity (TC)')
    ax[1].set_xlim(100, 10)
    ax[1].set_xlabel('Coverage (%)')
    ax[1].set_ylabel('Validation rate (mean of 5 seeds)')
    ax[1].legend(frameon=False, loc='upper left')
    ax[1].set_title('b  Grand ensemble: sens. / spec.', loc='left')
    S.save(fig, fig_dir, 'fig9_selective')


if __name__ == '__main__':
    main()
