"""LLM teacher pilot (validation only, inductive, leak-free inputs).

A large language model rates each subject zero-shot (no labels, no examples) from a short text record. Its scores
are then used three ways: alone, distilled into small models fit on the training rows only, and as one more vote
in the fixed rank averages.

  make <batch_dir> [n_batches]
      Writes the anonymised text records in shuffled batches (batch_XX.txt) plus key.csv (record id -> row).
      The records hold only clinically readable notebook inputs: age, sex, handedness, FIQ / VIQ / PIQ (values
      only), WISC-IV indices, BMI and head motion. Left out: site, IQ test names, row ids, QC ratings, eye status
      and every label-side column. Missing fields are simply omitted. Cells are blanked with the leak-free rule,
      using the union of the cells flagged on the five seeds' training rows (one record per subject for all
      seeds; the union only removes information).
  eval <scores.csv> <out_dir>
      scores.csv has columns row, p (0-100). Per seed 0-4 (validation rows only):
        llm alone              the zero-shot score
        student (HGB)          HistGradientBoostingRegressor fit on the 222 training rows to reproduce logit(score)
                               from the leak-free notebook features (the distilled model; needs no LLM at test time)
        GLM, soft labels       the quadratic-IQ GLM (F1 + median) fit to .5 * label + .5 * score (knowledge
                               distillation with the true labels)
        GLM + llm feature      the quadratic-IQ GLM with logit(score) as an eighth input
        S + T + H (+ LLM)      rank averages with the saved run_stats3 / run_hier_gen predictions, equal weights
      All combinations were fixed before the scores were seen.

Usage (from final/): python -I scripts/llm_distill.py make <dir>  |  ABIDE_LEAKFREE=1 python -I scripts/llm_distill.py eval <scores.csv> <out>
"""
import os
import pickle
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CSV = 'data_option3/abide.csv'
WISC = [('WISC_IV_VCI', 'verbal comprehension'), ('WISC_IV_PRI', 'perceptual reasoning'),
        ('WISC_IV_WMI', 'working memory'), ('WISC_IV_PSI', 'processing speed')]

PROMPT = """You are helping with a research pilot. Each line below is an anonymised record of one participant
in a multi-site autism neuroimaging study (ages 6-64) that compared people with autism spectrum disorder (ASD) with
typically developing controls; roughly half of the participants are in the ASD group. Diagnostic instruments,
site and IQ test names were removed, and fields that were not recorded are left out.
For every record, estimate the probability (0-100) that the participant is in the ASD group, using only general
medical and research knowledge about how ASD relates to these variables. Use the whole range where it is
justified and give an integer."""


def _fmt(v, nd=0):
    return f'{v:.{nd}f}'


def record(r):
    parts = []
    sex = {1: 'male', 2: 'female'}.get(r['SEX'])
    if sex:
        parts.append(sex)
    parts.append(f"age {_fmt(r['AGE_AT_SCAN'], 1)}")
    hand = {'R': 'right-handed', 'L': 'left-handed', 'Ambi': 'ambidextrous', 'Mixed': 'mixed-handed',
            'L->R': 'left-handed switched to right'}.get(str(r['HANDEDNESS_CATEGORY']))
    hs = r['HANDEDNESS_SCORES']
    if hand and pd.notna(hs):
        parts.append(f'{hand} (Edinburgh {int(hs):+d})')
    elif hand:
        parts.append(hand)
    elif pd.notna(hs):
        parts.append(f'Edinburgh handedness {int(hs):+d}')
    iq = [f'{n} IQ {int(r[c])}' for c, n in (('FIQ', 'full-scale'), ('VIQ', 'verbal'), ('PIQ', 'performance'))
          if pd.notna(r[c])]
    if iq:
        parts.append(', '.join(iq))
    w = [f'{n} {int(r[c])}' for c, n in WISC if pd.notna(r[c])]
    if w:
        parts.append('WISC-IV index scores: ' + ', '.join(w))
    if pd.notna(r['BMI']):
        parts.append(f"BMI {_fmt(r['BMI'], 1)}")
    if pd.notna(r['func_mean_fd']):
        m = f"head motion in the resting-state fMRI scan: mean framewise displacement {_fmt(r['func_mean_fd'], 2)} mm"
        if pd.notna(r['func_perc_fd']):
            m += f", {_fmt(r['func_perc_fd'])} % of frames above 0.2 mm"
        parts.append(m)
    return '; '.join(parts)


def make(out_dir, n_batches=8):
    import abide_lab as L
    import leakfree as LF
    df = L.load_raw(CSV)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    cells = sorted({c for s in range(5) for c in LF.detect_cells(df, y, L.random_split(len(df), s)[0])})
    d = LF.harmonise(df, cells)
    d['HANDEDNESS_CATEGORY'] = d['HANDEDNESS_CATEGORY'].where(d['HANDEDNESS_CATEGORY'].astype(str) != '-9999')
    rng = np.random.RandomState(2026)
    order = rng.permutation(len(d))
    ids = rng.choice(np.arange(1000, 10000), len(d), replace=False)
    os.makedirs(out_dir, exist_ok=True)
    key = pd.DataFrame({'id': [f'P{i}' for i in ids], 'row': order})
    key.to_csv(os.path.join(out_dir, 'key.csv'), index=False)
    for b, chunk in enumerate(np.array_split(np.arange(len(d)), n_batches)):
        lines = [f"{key.id[j]}: {record(d.iloc[key.row[j]])}" for j in chunk]
        with open(os.path.join(out_dir, f'batch_{b:02d}.txt'), 'w', encoding='utf-8') as fh:
            fh.write(PROMPT + '\n\nRecords:\n' + '\n'.join(lines) + '\n')
    print(f'{len(cells)} blanked site x column cells (union over seeds); {len(d)} records in {n_batches} batches')
    print('\n'.join(f"{key.id[j]}: {record(d.iloc[key.row[j]])}" for j in range(3)))


def R(p):
    from scipy.stats import rankdata
    return rankdata(p) / len(p)


def evaluate(scores_csv, out_dir):
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    import run_stats as S
    import run_val_improve as RV
    from scipy.stats import ttest_rel
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score
    from run_stats3 import KEY4, quad_design, standardise
    from run_val_grid import FEATURES
    from run_rf_focus import FEAT
    assert LF.enabled(), 'run with ABIDE_LEAKFREE=1'
    df = L.load_raw(CSV)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    sc = pd.read_csv(scores_csv).set_index('row').reindex(range(len(df)))['p'].to_numpy(float)
    assert not np.isnan(sc).any(), 'missing scores'
    q = np.clip(sc, 0.5, 99.5) / 100
    lq = np.log(q / (1 - q))
    print(f'overall AUROC of the zero-shot score on all rows (no fitting): {roc_auc_score(y, sc):.3f}')
    Q = pickle.load(open('results/leakfree/stats3/stats3_preds.pkl', 'rb'))
    Hq = pickle.load(open('results/leakfree/hiergen/hiergen_preds.pkl', 'rb'))
    rows, preds = [], {}
    for s in range(5):
        tr, va, _ = L.random_split(len(df), s)
        X1, _ = RV.features(L, df, 'F1 clean', tr)
        cols = list(X1.columns)
        Xi = np.asarray(RV.imputations(L, X1, tr, 'median', s)[0], float)
        idx = {c: cols.index(c) for c in KEY4}
        Zr, Zv = standardise(Xi[tr], Xi[va])
        Ar, Av = quad_design(Zr, idx), quad_design(Zv, idx)
        out = {'llm alone': sc[va]}
        d = LF.leakfree_df(df, tr)
        X, _ = L.preprocess_v2(d, **FEATURES[FEAT])
        X = X[LF.leakfree_cols(X.columns)].to_numpy(float)
        hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=10,
                                            random_state=s).fit(X[tr], lq[tr])
        out['student (HGB on features -> llm score)'] = hgb.predict(X[va])
        out['GLM (reference)'] = S.logit_predict(S.logit_fit(Ar, y[tr]), Av)
        out['GLM, soft labels .5 label + .5 llm'] = S.logit_predict(S.logit_fit(Ar, .5 * y[tr] + .5 * q[tr]), Av)
        lr, lv = (lq[tr] - lq[tr].mean()) / lq[tr].std(), (lq[va] - lq[tr].mean()) / lq[tr].std()
        out['GLM + llm feature'] = S.logit_predict(S.logit_fit(np.column_stack([Ar, lr]), y[tr]),
                                                   np.column_stack([Av, lv]))
        glm, pat, rf = Q[('glmq_avg', 'equal', s)], Q[('pattern', 'median_fallback', s)], Q[('final_rf', 'same_inputs', s)]
        h = Hq[('hier key4', s)]
        out['S + T (1/3 each)'] = (R(glm) + R(pat) + R(rf)) / 3
        out['S + T + LLM (1/4 each)'] = (R(glm) + R(pat) + R(rf) + R(sc[va])) / 4
        out['S + T + H (1/4 each)'] = (R(glm) + R(pat) + R(rf) + R(h)) / 4
        out['S + T + H + LLM (1/5 each)'] = (R(glm) + R(pat) + R(rf) + R(h) + R(sc[va])) / 5
        for k, p in out.items():
            rows.append(dict(model=k, seed=s, val_auc=roc_auc_score(y[va], p)))
            preds[(k, s)] = p
    t = pd.DataFrame(rows)
    piv = t.pivot(index='model', columns='seed', values='val_auc')
    res = pd.DataFrame({'val_auc': piv.mean(1), 'sd': piv.std(1)})
    for ref in ('S + T (1/3 each)', 'S + T + H (1/4 each)', 'GLM (reference)'):
        res[f'd vs {ref}'] = piv.sub(piv.loc[ref], axis=1).mean(1)
    res['p vs S+T+H'] = [ttest_rel(piv.loc[k], piv.loc['S + T + H (1/4 each)']).pvalue
                         if k != 'S + T + H (1/4 each)' else np.nan for k in piv.index]
    res['per_seed'] = [' / '.join(f'{x:.3f}' for x in piv.loc[k]) for k in piv.index]
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, 'llm_distill_val.csv'))
    with open(os.path.join(out_dir, 'llm_distill_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string())


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    else:
        evaluate(sys.argv[2], sys.argv[3])
