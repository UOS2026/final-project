"""Top-2 comparison on equal terms: per-subject scores (validation only).

A teammate's commit (origin/myeonghee 8ab5c0a, scripts/reproduce_sth.py) refits S + T + H from scratch and gives two
scores: the team rank average inside the validation rows (.685) and a per-subject score (.683) in which each member
is ranked against its own training-row out-of-fold scores, so that one subject can be scored alone.

A rank average inside the validation rows needs the other validation subjects.  B (pairs GLM + CMH forest) was also
scored that way.  Here B gets the same per-subject treatment: 5-fold OOF on the training rows for both members,
ECDF rank of the validation score against the OOF scores, mean of the two, Platt calibration on the OOF scores.
The teammate's validation predictions are read from the git object (no copy in this branch).
"""
import io
import subprocess

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_sitecond as S1

MEMBERS = {'pairs GLM': S1.pairs_glm, 'CMH forest': S1.cmh_forest}


def ecdf_rank(ref, v):
    r = np.sort(ref)
    return (np.searchsorted(r, v, 'left') + np.searchsorted(r, v, 'right')) / (2 * len(r))


logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

if __name__ == '__main__':
    csv = subprocess.run(['git', 'show', 'origin/myeonghee:results/reproduce_sth/val_predictions.csv'], capture_output=True,
                         text=True, cwd=H.pn.ROOT).stdout
    T = pd.read_csv(io.StringIO(csv))
    B1 = pd.read_pickle(H.os.path.join(H.OUT, 'batch1_sitecond_preds.pkl'))
    rows, keep = [], {}
    for s in range(5):
        D = H.data(s)
        tr, va, y = D['tr'], D['va'], D['y']
        t = T[T.seed == s]
        assert (t.row.to_numpy() == va).all() and (t.y.to_numpy() == y[va]).all(), 'validation rows differ'
        folds = np.array_split(np.random.RandomState(s).permutation(len(tr)), 5)
        O = {m: np.zeros(len(tr)) for m in MEMBERS}
        for k in range(5):
            D2 = dict(D)
            D2['tr'] = np.delete(tr, folds[k])
            for m, fn in MEMBERS.items():
                O[m][folds[k]] = np.asarray(fn(D2), float)[tr[folds[k]]]
        V = {'pairs GLM': S1.pairs_glm(D)[va], 'CMH forest': B1[('CMH forest', s)][0]}
        s_oof = np.mean([ecdf_rank(O[m], O[m]) for m in MEMBERS], 0)
        s_val = np.mean([ecdf_rank(O[m], V[m]) for m in MEMBERS], 0)
        cal = LogisticRegression(C=1e6).fit(logit(s_oof)[:, None], y[tr])
        pB = cal.predict_proba(logit(s_val)[:, None])[:, 1]
        rankB = (pd.Series(V['pairs GLM']).rank() + pd.Series(V['CMH forest']).rank()).to_numpy()
        keep[s] = dict(y=y[va], A_rank=t.p_team_rank.to_numpy(), A_subj=t.p_per_subject.to_numpy(), B_rank=rankB, B_subj=pB)
        for k in ('A_rank', 'A_subj', 'B_rank', 'B_subj'):
            rows.append(dict(model=k, seed=s, auc=H.pn.auroc(y[va], keep[s][k]),
                             acc=np.mean((keep[s][k] > .5) == y[va]) if k.endswith('subj') else np.nan))
        print('  seed', s, 'done', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, 'top2_persubject.csv'), index=False)
    pd.to_pickle(keep, H.os.path.join(H.OUT, 'top2_persubject_preds.pkl'))
    lab = {'A_rank': 'A: S+T+H, rank inside val', 'A_subj': 'A: S+T+H, per subject (teammate)', 'B_rank': 'B: pairs GLM + CMH forest, rank inside val',
           'B_subj': 'B: pairs GLM + CMH forest, per subject'}
    t = r.groupby('model')[['auc', 'acc']].agg(['mean', 'std']).reindex(list(lab))
    t.index = [lab[k] for k in t.index]
    print(t.round(3).to_string())
    print('  per seed AUROC:', {lab[k]: ' '.join(f'{v:.3f}' for v in r[r.model == k].auc) for k in lab})

    def paired(a, b, draws=2000):
        rng = np.random.RandomState(0)
        f = lambda ix: np.mean([H.pn.auroc(keep[s]['y'][ix[s]], keep[s][a][ix[s]]) - H.pn.auroc(keep[s]['y'][ix[s]], keep[s][b][ix[s]]) for s in range(5)])
        full = f({s: np.arange(222) for s in range(5)})
        d = [f({s: rng.randint(0, 222, 222) for s in range(5)}) for _ in range(draws)]
        return f'{lab[a]} - {lab[b]}: {full:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]'
    for a, b in (('A_subj', 'B_subj'), ('A_rank', 'B_rank'), ('B_subj', 'B_rank'), ('A_subj', 'A_rank')):
        print(' ', paired(a, b))
