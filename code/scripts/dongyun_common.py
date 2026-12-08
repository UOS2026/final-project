"""Shared helpers for the dongyun analyses on the cached leak-free S+T+H predictions (validation only)."""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import sth_lib as S

FAMILIES = {'RF (b)': ['rf'], 'S+T (a)': ['glm', 'pat', 'rf'], 'S+T+H (c)': ['glm', 'pat', 'rf', 'H']}
COLORS = {'baseline (leak-free)': '#52514e', 'RF (b)': '#eda100', 'S+T (a)': '#6250d6', 'S+T+H (c)': '#1baf7a',
          'S+T+H (c) without FD': '#e87ba4'}


def load(csv, cache_path):
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    with open(cache_path, 'rb') as fh:
        c = pickle.load(fh)
    return df, y, c['cache'], c['groups'], c['reps']


def ecdf_rank(ref, v):  # as in generalization_study_sth
    r = np.sort(ref)
    return (np.searchsorted(r, v, 'left') + np.searchsorted(r, v, 'right')) / (2 * len(r))


def _logit(s):
    s = np.clip(s, 1e-3, 1 - 1e-3)
    return np.log(s / (1 - s))


def ensemble_prob(members, O, Vd, ytr):
    """Per-subject calibrated P(ASD), exactly as generalization_study_sth: each member's score is ranked against
    the training-row OOF scores, averaged, and Platt-scaled on the training OOF. Returns (p_new, p_oof)."""
    s_oof = np.mean([S.sth_rank(O[m]) for m in members], 0)
    s_new = np.mean([ecdf_rank(O[m], Vd[m]) for m in members], 0)
    cal = LogisticRegression(C=1e6).fit(_logit(s_oof)[:, None], ytr)
    return cal.predict_proba(_logit(s_new)[:, None])[:, 1], cal.predict_proba(_logit(s_oof)[:, None])[:, 1]


def val_rank(members, Vd):
    """Team score (soyeon's scripts): members ranked among the validation rows, averaged."""
    return np.mean([S.sth_rank(Vd[m]) for m in members], 0)


def paired_t(d):
    """Two-sided paired t-test p-value over seeds (df = n - 1)."""
    from scipy import stats
    d = np.asarray(d, float)
    if np.allclose(d.std(ddof=1), 0):
        return float('nan')
    return float(stats.ttest_1samp(d, 0).pvalue)
