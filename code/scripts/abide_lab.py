"""ABIDE (Option 3) experiment helpers.

Protocol (from Medical_Classification.ipynb, section 4):
  * splits come only from random_split(len(y), seed) with seed 0..4 (train 20 / val 20 / test 60)
  * selection uses the validation set only; test is touched only for the final report
  * the final model is trained on the training split only (no train+val refit)
"""
import copy
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

SEEDS = range(5)


# ----------------------------------------------------------------------------- data
def load_raw(path):
    return pd.read_csv(path).replace(-9999, np.nan)


def column_lists(df_raw):
    num = (['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'FIQ', 'VIQ', 'PIQ', 'AGE_AT_MPRAGE', 'BMI']
           + [c for c in df_raw.columns if c.startswith('WISC_IV_')]
           + [c for c in df_raw.columns if c.startswith(('anat_', 'func_'))])
    cat = ['SITE_ID', 'SEX', 'HANDEDNESS_CATEGORY', 'FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE',
           'EYE_STATUS_AT_SCAN', 'qc_rater_1', 'qc_anat_rater_2', 'qc_func_rater_2', 'qc_anat_rater_3',
           'qc_func_rater_3']
    return num, cat


def preprocess_baseline(df):
    """Exact copy of the notebook's preprocess()."""
    num_cols, cat_cols = column_lists(df)
    num = df[num_cols].astype(float)
    num = (num - num.min()) / (num.max() - num.min())
    blocks = []
    for col in cat_cols:
        values = df[col].astype('string')
        onehot = pd.get_dummies(values, prefix=col, dtype=float)
        onehot[values.isna().to_numpy()] = np.nan
        blocks.append(onehot)
    X = pd.concat([num] + blocks, axis=1)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    return X, y


def _clean_cat(s):
    s = s.astype('string').str.strip()
    s = s.mask(s.isin(['-9999', '-9999.0', 'nan', '']))
    return s


def _site_z_train(num, site, rows, min_n=3):
    """Per-site z-score whose mean/sd come from `rows` (the training split) only.

    A site/column with fewer than `min_n` observed training values falls back to the global training
    mean/sd of that column; a column with no usable sd is only centred.
    """
    ref, ref_site = num.iloc[rows], site.iloc[rows].to_numpy()
    g_mu, g_sd = ref.mean(), ref.std()
    out = num.copy()
    for s in site.unique():
        r = ref[ref_site == s]
        ok = (r.notna().sum() >= min_n) & r.std().notna() & (r.std() > 0)
        mu = r.mean().where(ok, g_mu).fillna(0.0)
        sd = r.std().where(ok, g_sd)
        sd = sd.where(sd.notna() & (sd > 0), 1.0)
        m = (site == s).to_numpy()
        out.loc[m] = (num.loc[m] - mu) / sd
    return out


def preprocess_v2(df, clean_cats=True, derived=True, indicators=True, site_norm=False, drop_sparse=False,
                  site_rows=None):
    """Feature-engineering variant.

    clean_cats : '-9999' strings -> NaN, case-fold IQ test names (Ravens/RAVENS/ravens, PPVT/ppvt)
    derived    : VIQ-PIQ gap, FIQ minus mean(VIQ,PIQ)
    indicators : one 0/1 missingness flag per original column that has any missing value
    site_norm  : z-score every numeric feature inside its acquisition site, a ComBat-like location/scale
                 harmonisation. site_rows=None uses all subjects (transductive, label-free; old F4);
                 site_rows=<training indices> uses the training split only (inductive; F4i)
    drop_sparse: drop numeric columns that are >90 % missing (WISC_IV_*, AGE_AT_MPRAGE, BMI)
    """
    num_cols, cat_cols = column_lists(df)
    num = df[num_cols].astype(float).copy()
    if derived:
        num['VIQ_minus_PIQ'] = num['VIQ'] - num['PIQ']
        num['FIQ_minus_meanVP'] = num['FIQ'] - num[['VIQ', 'PIQ']].mean(axis=1, skipna=False)
    miss_src = pd.concat([num, df[cat_cols]], axis=1)
    if drop_sparse:
        keep = num.columns[num.isna().mean() <= 0.9]
        num = num[keep]
    if site_norm and site_rows is not None:
        num = _site_z_train(num, df['SITE_ID'], site_rows)
    elif site_norm:
        g = df['SITE_ID']
        mu = num.groupby(g).transform('mean')
        sd = num.groupby(g).transform('std').replace(0, np.nan)
        num = ((num - mu) / sd).where(sd.notna(), num - mu)
    num = (num - num.min()) / (num.max() - num.min())
    blocks = []
    for col in cat_cols:
        values = _clean_cat(df[col]) if clean_cats else df[col].astype('string')
        if clean_cats and col.endswith('_TEST_TYPE'):
            values = values.str.lower()
        onehot = pd.get_dummies(values, prefix=col, dtype=float)
        onehot[values.isna().to_numpy()] = np.nan
        blocks.append(onehot)
    parts = [num] + blocks
    if indicators:
        cat_miss = pd.DataFrame({c: (_clean_cat(df[c]) if clean_cats else df[c]).isna() for c in cat_cols})
        ind = pd.concat([miss_src.drop(columns=cat_cols).isna(), cat_miss], axis=1)
        ind = ind.loc[:, ind.any()].astype(float).add_prefix('MISS_')
        parts.append(ind)
    X = pd.concat(parts, axis=1)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    return X, y


def random_split(n, seed, train_ratio=0.2, val_ratio=0.2):
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


# ----------------------------------------------------------------------------- imputation
def impute(X, tr, how, fit_on='train'):
    """Return a dense array. Imputers are fit on the training rows (or on all rows' features, label-free)."""
    X = np.array(X, dtype=float, copy=True)
    fit_rows = tr if fit_on == 'train' else np.arange(len(X))
    return apply_imputer(fit_imputer(X[fit_rows], how), X, how)


def apply_imputer(imp, X, how):
    """Transform with an imputer from fit_imputer (None for 'none' / 'zero')."""
    X = np.array(X, dtype=float, copy=True)
    if how == 'none':
        return X
    if how == 'zero':
        return np.nan_to_num(X, nan=0.0)
    out = np.nan_to_num(imp.transform(X), nan=0.0)
    if how == 'miceclip' or how.startswith('micepost'):  # features are min-max scaled / one-hot: range [0, 1]
        out = np.clip(out, 0.0, 1.0)
    return out


def fit_imputer(X_fit, how):
    """Fit the imputer `how` on the rows X_fit; returns a fitted sklearn imputer (None for 'none' / 'zero')."""
    if how in ('none', 'zero'):
        return None
    if how == 'mean':
        imp = SimpleImputer(strategy='mean', keep_empty_features=True)
    elif how == 'median':
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
    elif how == 'knn':
        imp = KNNImputer(n_neighbors=10, keep_empty_features=True)
    elif how in ('mice', 'miceclip'):
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=0,
                               keep_empty_features=True, skip_complete=True)
    elif how.startswith('micepost'):  # 'micepost<k>': one posterior draw (multiple imputation member k)
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=True,
                               random_state=int(how[len('micepost'):]), keep_empty_features=True,
                               skip_complete=True)
    elif how == 'missforest':  # MissForest-style: iterative tree-ensemble regression, stays inside observed range
        from sklearn.ensemble import ExtraTreesRegressor
        imp = IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, min_samples_leaf=2, max_features=0.5,
                                                             random_state=0, n_jobs=1),
                               max_iter=5, initial_strategy='median', random_state=0,
                               keep_empty_features=True, skip_complete=True)
    else:
        raise ValueError(how)
    return imp.fit(np.array(X_fit, dtype=float, copy=True))


# ----------------------------------------------------------------------------- models
def train_mlp(X_train, y_train, X_val, y_val, seed, hidden=(64,), lr=0.005, alpha=5e-4,
              max_epochs=1000, patience=100):
    """Notebook baseline trainer: early stopping on validation accuracy."""
    mlp = MLPClassifier(hidden_layer_sizes=hidden, learning_rate_init=lr, alpha=alpha, random_state=seed)
    best_val, best_model, bad = -1, None, 0
    for _ in range(max_epochs):
        mlp.partial_fit(X_train, y_train, classes=[0, 1])
        v = accuracy_score(y_val, mlp.predict(X_val))
        if v > best_val:
            best_val, best_model, bad = v, copy.deepcopy(mlp), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_model


def fit_predict(model, Xtr, ytr, Xva, yva, Xevs, seed, hp):
    """Fit on train (val only for early stopping where the model has it); return [P(ASD) on each of Xevs]."""
    m = fit_model(model, Xtr, ytr, Xva, yva, seed, hp)
    return [m(Xe) for Xe in Xevs]


def fit_model(model, Xtr, ytr, Xva, yva, seed, hp):
    """Return a function X -> P(ASD)."""
    m, sc = fit_estimator(model, Xtr, ytr, Xva, yva, seed, hp)
    return lambda Z: m.predict_proba(Z if sc is None else sc.transform(Z))[:, 1]


PTK = {  # pytabkit class per model name: RealMLP (NeurIPS 2024), TabM (ICLR 2025), FT-Transformer, RealTabR,
    'realmlp': 'RealMLP_TD_Classifier', 'tabm_d': 'TabM_D_Classifier', 'ftt': 'FTT_D_Classifier',  # MLP-PLR, xRFM
    'realtabr': 'RealTabR_D_Classifier', 'mlpplr': 'MLP_PLR_D_Classifier', 'xrfm': 'XRFM_D_Classifier',
}


def fit_estimator(model, Xtr, ytr, Xva, yva, seed, hp):
    """Fit on the training rows (validation rows only as the early-stopping set where the model has one).

    Returns (estimator, scaler or None); P(ASD) = estimator.predict_proba(scaler.transform(Z) if scaler else Z)[:, 1].
    """
    if model == 'mlp':
        m = train_mlp(Xtr, ytr, Xva, yva, seed, **hp)
        return m, None
    if model == 'lr':
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=hp.get('C', 0.1), max_iter=5000, penalty=hp.get('penalty', 'l2'), random_state=seed,
                               solver='liblinear' if hp.get('penalty') == 'l1' else 'lbfgs')
        m.fit(sc.transform(Xtr), ytr)
        return m, sc
    if model == 'rf':
        m = RandomForestClassifier(n_estimators=hp.get('n', 500), min_samples_leaf=hp.get('leaf', 1),
                                   max_features=hp.get('mf', 'sqrt'), random_state=seed, n_jobs=1)
        m.fit(Xtr, ytr)
        return m, None
    if model == 'hgb':
        m = HistGradientBoostingClassifier(learning_rate=hp.get('lr', 0.05), max_iter=hp.get('iters', 200),
                                           max_depth=hp.get('depth', 3), l2_regularization=hp.get('l2', 1.0),
                                           min_samples_leaf=hp.get('leaf', 10), early_stopping=False,
                                           random_state=seed)
        m.fit(Xtr, ytr)
        return m, None
    if model == 'xgb':
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=2000, learning_rate=hp.get('lr', 0.03), max_depth=hp.get('depth', 3),
                          subsample=0.8, colsample_bytree=hp.get('col', 0.6), min_child_weight=hp.get('mcw', 1),
                          reg_lambda=hp.get('l2', 1.0), eval_metric='logloss', early_stopping_rounds=100,
                          random_state=seed, n_jobs=1, tree_method='hist')
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return m, None
    if model == 'et':
        from sklearn.ensemble import ExtraTreesClassifier
        m = ExtraTreesClassifier(n_estimators=hp.get('n', 500), min_samples_leaf=hp.get('leaf', 1),
                                 max_features=hp.get('mf', 'sqrt'), random_state=seed, n_jobs=1)
        m.fit(Xtr, ytr)
        return m, None
    if model == 'lgbm':
        from lightgbm import LGBMClassifier, early_stopping
        m = LGBMClassifier(n_estimators=2000, learning_rate=hp.get('lr', 0.03), num_leaves=hp.get('leaves', 8),
                           min_child_samples=hp.get('mcs', 10), subsample=0.8, subsample_freq=1,
                           colsample_bytree=hp.get('col', 0.6), reg_lambda=hp.get('l2', 1.0),
                           random_state=seed, n_jobs=1, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric='binary_logloss',
              callbacks=[early_stopping(100, verbose=False)])
        return m, None
    if model == 'cat':
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=2000, learning_rate=hp.get('lr', 0.03), depth=hp.get('depth', 4),
                               l2_leaf_reg=hp.get('l2', 3.0), random_seed=seed, verbose=0, thread_count=1,
                               allow_writing_files=False, early_stopping_rounds=100)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        return m, None
    if model == 'tabpfn':  # pretrained prior-fitted transformer for small tables; handles NaN itself
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        # v2 weights: openly downloadable (v2.5+ need a separate licence acceptance)
        m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, n_estimators=hp.get('n', 8),
                                                        random_state=seed, device=hp.get('device', 'cuda'))
        m.fit(Xtr, ytr)
        return m, None
    if model in ('svm', 'gpc', 'knn', 'lda'):  # stage 9b: kernel / distance / linear-discriminant families
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        sc = StandardScaler().fit(Xtr)
        if model == 'svm':
            m = SVC(C=hp.get('C', 1.0), kernel='rbf', gamma='scale', probability=True, random_state=seed)
        elif model == 'gpc':
            m = GaussianProcessClassifier(kernel=ConstantKernel(1.0) * RBF(length_scale=hp.get('ls', 10.0)),
                                          random_state=seed)
        elif model == 'knn':
            m = KNeighborsClassifier(n_neighbors=hp.get('k', 15), weights='distance')
        else:
            m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        m.fit(sc.transform(Xtr), ytr)
        return m, sc
    if model == 'tabm':  # stage 9b: TabM-style parameter-efficient MLP ensemble (scripts/tabm_lite.py)
        from tabm_lite import TabMLite
        m = TabMLite(hidden=hp.get('hidden', 256), dropout=hp.get('dropout', 0.1), k=hp.get('k', 32), seed=seed)
        m.fit(np.asarray(Xtr, float), np.asarray(ytr), np.asarray(Xva, float), np.asarray(yva))
        return m, None
    if model == 'hgnn':  # inductive hypergraph network after HGNN (Feng et al., AAAI 2019); scripts/hgnn_lite.py
        from hgnn_lite import HGNNLite
        m = HGNNLite(edges=hp.get('edges', 'knn+bin'), k=hp.get('k', 10), hidden=hp.get('hidden', 64),
                     dropout=hp.get('dropout', 0.5), seed=seed)
        m.fit(np.asarray(Xtr, float), np.asarray(ytr), np.asarray(Xva, float), np.asarray(yva))
        return m, None
    if model in PTK:  # recent deep tabular models from pytabkit (Holzmueller et al.), tuned defaults
        import tempfile
        import pytabkit
        cwd, tmp = os.getcwd(), tempfile.mkdtemp(prefix=f'ptk{os.getpid()}_')
        os.chdir(tmp)  # some of them write checkpoints to ./ ; keep parallel workers apart
        try:
            m = getattr(pytabkit, PTK[model])(random_state=seed, device=hp.get('device', 'cpu'), n_threads=1,
                                              verbosity=0, val_metric_name='cross_entropy')
            m.fit(np.asarray(Xtr, float), np.asarray(ytr), X_val=np.asarray(Xva, float), y_val=np.asarray(yva))
        finally:
            os.chdir(cwd)
        return m, None
    if model == 'tabicl':  # TabICL v2 (pretrained in-context tabular model, Qu et al.); handles NaN itself
        from tabicl import TabICLClassifier
        m = TabICLClassifier(n_estimators=hp.get('n', 8), random_state=seed, device=hp.get('device', 'cuda'),
                             allow_auto_download=False)  # checkpoint pre-downloaded to ~/.cache/huggingface
        m.fit(Xtr, ytr)
        return m, None
    raise ValueError(model)


def run_one(Xdf, y, seed, model, hp, imp, fit_on='train', evaluate_test=False):
    tr, va, te = random_split(len(y), seed)
    X = impute(Xdf, tr, imp, fit_on)
    f = fit_model(model, X[tr], y[tr], X[va], y[va], seed, hp)
    p_va = f(X[va])
    row = {'seed': seed, 'val_acc': accuracy_score(y[va], p_va > 0.5), 'val_auc': roc_auc_score(y[va], p_va)}
    if evaluate_test:
        p_te = f(X[te])
        row.update(test_acc=accuracy_score(y[te], p_te > 0.5), test_auc=roc_auc_score(y[te], p_te))
    return row


def summarize(rows):
    df = pd.DataFrame(rows)
    out = {}
    for k in ['val_acc', 'val_auc', 'test_acc', 'test_auc']:
        if k in df:
            out[k + '_mean'] = df[k].mean()
            out[k + '_std'] = df[k].std()
    return out
