"""Load and score the model bundles of the GitHub Release `models-stage3plus` (stages 3-13).

Each bundle is one joblib file per seed: models/stage3plus/<name>/seed{0..4}.joblib. It is a dict:
  name, stage, description, seed
  train_idx, val_idx   the random_split(1112, seed) indices (the test indices are never scored here)
  imputed              {key: (1112 x d) float64 array}: the feature matrix after the imputer of that seed.
                       The imputer was fit on the training rows only (inductive) and transforms every row on its
                       own, so storing its output equals storing the imputer for this fixed table.
                       key = '<feature set>|<imputer>' ('|micepost<k>' for the 5 members of 'mi5').
  columns              {feature set: list of column names}
  members              list of dicts, one per configuration:
                         feat, imp, family, hp, imputed_keys (1 key, or 5 for mi5)
                         kind 'sk'    -> ests: [(fitted estimator, scaler or None)] per imputed copy;
                                         asd: None (binary) or the ASD class ids of a multi-class model
                         kind 'refit' -> TabPFN v2 / TabICL v2: pretrained in-context models whose 'fit' only
                                         stores the training rows; they are re-conditioned on train_idx here
                                         (needs the tabpfn / tabicl package and its public weights; GPU advised)
                         kind 'grape' -> state_dict of grape_inductive.GrapeClassifier + hp, epochs
  weights              one weight per member (they sum to 1); P(ASD) = sum_w w * member P(ASD)
  val_auc, val_acc     validation scores of the whole bundle
  versions, protocol

Usage (from final/):
    import sys, joblib, numpy as np
    sys.path.insert(0, 'scripts')
    import abide_lab as L, model_bundles as MB
    df = L.load_raw('data_option3/abide.csv')
    b = joblib.load('models/stage3plus/11_oof_family_ensemble/seed0.joblib')
    p = MB.predict(b, df)            # P(ASD) of the validation rows b['val_idx']
    p_rows = MB.predict(b, df, rows)  # any rows; score the test rows only once, at the final report
"""
import os
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np


def labels(df):
    return (df['DX_GROUP'] == 1).astype(int).to_numpy()


def _sk_proba(est, sc, Z, asd):
    P = est.predict_proba(Z if sc is None else sc.transform(Z))
    if asd is None:
        return P[:, 1]
    cls = getattr(est, 'classes_', None)
    cls = np.arange(P.shape[1]) if cls is None else np.asarray(cls).ravel()
    return P[:, np.isin(cls, asd)].sum(1)


def member_proba(b, m, df, rows, y=None):
    """P(ASD) of one member for the given rows."""
    rows = np.asarray(rows)
    Xs = [b['imputed'][k] for k in m['imputed_keys']]
    if m['kind'] == 'sk':
        return np.mean([_sk_proba(est, sc, X[rows], m.get('asd')) for (est, sc), X in zip(m['ests'], Xs)], 0)
    y = labels(df) if y is None else y
    tr, va = b['train_idx'], b['val_idx']
    if m['kind'] == 'refit':
        import abide_lab as L
        out = []
        for X in Xs:
            est, sc = L.fit_estimator(m['family'], X[tr], y[tr], X[va], y[va], b['seed'], m['hp'])
            out.append(_sk_proba(est, sc, X[rows], None))
        return np.mean(out, 0)
    if m['kind'] == 'grape':
        import torch
        import grape_inductive as G
        if np.intersect1d(rows, tr).size:
            raise ValueError('GRAPE bundles score non-training rows only (training rows are its graph)')
        cells = G.Cells(Xs[0])
        hp = m['hp']
        model = G.GrapeClassifier(cells.n_subj, cells.n_feat, hp['dim'], hp['layers'], hp['dropout'],
                                  hp.get('norm', False)).to(G.DEV)
        model.load_state_dict({k: v.to(G.DEV) for k, v in m['state_dict'].items()})
        model.eval()
        return G.predict(model, cells, tr, rows)
    raise ValueError(m['kind'])


def predict(b, df, rows=None):
    """P(ASD) of the whole bundle (weighted mean of its members) for `rows` (default: validation rows)."""
    rows = b['val_idx'] if rows is None else np.asarray(rows)
    y = labels(df)
    return sum(w * member_proba(b, m, df, rows, y) for m, w in zip(b['members'], b['weights']))
