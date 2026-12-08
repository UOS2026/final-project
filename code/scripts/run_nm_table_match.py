"""Does the ABIDE table of a published benchmark (1112 rows, 104 features = 85 numeric + 19 categorical, 52.52 % missing)
match the course file, and what does a plain classifier reach on such a column set?  Official training rows -> official
validation rows only (seeds 0-4); test rows are not used.  Code by Claude (on request)."""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import nm_harness as H

warnings.filterwarnings('ignore')
df = pd.read_csv(H.os.path.join(H.pn.ROOT, 'data_option3', 'abide.csv'))
isnum = df.dtypes.apply(lambda t: t.kind in 'iuf')
M = df.isna()
tot = M.sum()
print('file', df.shape, '| numeric', int(isnum.sum()), 'categorical', int((~isnum).sum()))
hits = []
for a, b in itertools.combinations(df.columns, 2):
    keep = [c for c in df.columns if c not in (a, b)]
    if int(isnum[keep].sum()) == 85:
        r = tot[keep].sum() / (len(df) * 104) * 100
        if abs(r - 52.52) < 0.011:
            hits.append((a, b, r))
print('pairs of dropped columns giving 85 numeric + 19 categorical and 52.52 +- 0.01 % missing:', len(hits))
dropped = pd.Series([c for h in hits for c in h[:2]]).value_counts()
print('columns that appear among the dropped ones:', dict(dropped))
print('missing rate of those selections: %.4f - %.4f' % (min(h[2] for h in hits), max(h[2] for h in hits)))
print('columns with no missing cell:', [c for c in df.columns if tot[c] == 0])

LEAK = [c for c in df.columns if c.startswith(('ADOS', 'ADI_R', 'SRS', 'SCQ', 'AQ_', 'VINELAND', 'WISC')) and not c.startswith('WISC')] + \
       ['DSM_IV_TR', 'COMORBIDITY', 'CURRENT_MED_STATUS', 'MEDICATION_NAME', 'OFF_STIMULANTS_AT_SCAN']
LEAK = [c for c in dict.fromkeys(LEAK) if c in df.columns]
IDS = ['Unnamed: 0.1', 'Unnamed: 0', 'SUB_ID', 'X', 'subject', 'FILE_ID']
y = (df['DX_GROUP'] == 1).astype(int).to_numpy()


def design(cols, tr):
    num = [c for c in cols if isnum[c]]
    cat = [c for c in cols if not isnum[c]]
    X = df[num].astype(float)
    lo, hi = X.iloc[tr].min(), X.iloc[tr].max()
    X = ((X - lo) / (hi - lo).replace(0, 1)).clip(-1, 2)
    X = X.fillna(X.iloc[tr].mean()).fillna(0)
    C = pd.get_dummies(df[cat].astype(object), dummy_na=False).astype(float) if cat else pd.DataFrame(index=df.index)
    return np.column_stack([X.to_numpy(), C.to_numpy()])


SETS = {'104 columns (label and one index column dropped)': [c for c in df.columns if c not in ('DX_GROUP', 'Unnamed: 0.1')],
        '  minus DSM_IV_TR': [c for c in df.columns if c not in ('DX_GROUP', 'Unnamed: 0.1', 'DSM_IV_TR')],
        '  minus diagnostic instruments, medication, comorbidity, DSM': [c for c in df.columns if c not in ['DX_GROUP', 'Unnamed: 0.1'] + LEAK],
        '  and minus identifier columns': [c for c in df.columns if c not in ['DX_GROUP'] + LEAK + IDS]}
rows = []
for name, cols in SETS.items():
    for s in range(5):
        tr, va, _ = H.pn.random_split(len(df), s)
        X = design(cols, tr)
        for mn, m in (('logistic', LogisticRegression(C=1.0, max_iter=3000)), ('MLP 2x64', MLPClassifier((64, 64), max_iter=500, random_state=s)),
                      ('RF', RandomForestClassifier(500, random_state=s, n_jobs=-1))):
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            rows.append(dict(columns=name, n_cols=len(cols), model=mn, acc=((p > .5) == y[va]).mean(), auc=H.pn.auroc(y[va], p)))
t = pd.DataFrame(rows).groupby(['columns', 'n_cols', 'model'], sort=False).mean()
pd.set_option('display.width', 200)
print(t.round(3).to_string())
print('leak columns dropped in the third set:', LEAK)
