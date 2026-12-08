"""Stage 4: inductive GRAPE for ASD/TC classification (validation only).

GRAPE (You et al., NeurIPS 2020) treats the data matrix as a bipartite graph: one node per subject,
one node per feature column, and one edge per *observed* cell carrying its value. Missing cells are
simply absent edges, so no imputation is needed. A GNN with edge-aware GraphSAGE layers (EGraphSAGE)
embeds the subject nodes and a small MLP head predicts P(ASD). Optionally an auxiliary head
reconstructs randomly dropped edges (GRAPE's imputation task) as a regulariser.

Inductive by construction (the team decided on 2026-11-24 that val/test features must not be used
in fitting):
  * subject -> feature messages come only from the *known* (training) subjects;
  * feature -> subject messages go to every subject being scored.
So a validation subject's embedding depends only on the training subjects and on that subject's
own observed values; it is the same as adding the subject to the trained graph alone. Validation
labels serve only as the early-stopping set (as for the notebook's MLP baseline and the
XGBoost/LightGBM/CatBoost runs). Test indices are never touched.

Usage:
  python -I grape_inductive.py <abide.csv> <out_dir> <task_id> <n_parts> [grid]
    task_id in [0, 3*n_parts): feature set = task_id // n_parts, grid part = task_id % n_parts
  python -I grape_inductive.py <abide.csv> <out_dir> smoke
  python -I grape_inductive.py <abide.csv> <out_dir> lc|lcm <part> <n_parts>   (learning curve / ABIDE II
    simulation, see run_lc)
Writes <out_dir>/grape_<grid>_<feat>_<part>.csv and *_preds.pkl in the same format as
run_val_improve.py: {(feat, 'graph', 'grape', hp_json, seed): (val_prob, oof_prob)}.
"""
import itertools
import json
import os
import pickle
import sys
import time

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import abide_lab as L

# The missingness indicators of F3/F4i are left out: missing cells are already absent edges.
FEATURES = {
    'G1 clean': dict(clean_cats=True, derived=False, indicators=False),
    'G2 clean+derived': dict(clean_cats=True, derived=True, indicators=False),
    'G4i clean+derived+site_norm(train)': dict(clean_cats=True, derived=True, indicators=False, site_norm=True),
}
GRIDS = {
    # g1: early stopping on validation BCE (most runs stopped at epoch 5-10: the GNN overfits before it
    # beats the constant predictor on BCE)
    'g1': dict(layers=[2, 3], dim=[32, 64], dropout=[0.0, 0.3], aux=[0.0, 1.0], wd=[1e-4, 1e-3],
               lr=[1e-3], keep=[0.7]),
    # g2: the epoch count is chosen by 5-fold CV AUROC inside the training split (validation untouched
    # until scoring); smaller / shallower nets, LayerNorm option
    'g2': dict(select=['cv'], layers=[1, 2], dim=[16, 32, 64], dropout=[0.0, 0.5], norm=[False, True],
               aux=[0.0, 1.0], wd=[1e-4], lr=[1e-3], keep=[0.5]),
    # g3: g2 picked dim 64 / no dropout and epochs near its 600 cap -> wider nets, up to 1500 epochs
    'g3': dict(select=['cv'], epochs=[1500], layers=[1, 2], dim=[64, 128], dropout=[0.0], norm=[False],
               aux=[0.0, 1.0], wd=[1e-4], lr=[1e-3], keep=[0.5, 0.7]),
    # g4: g3 favoured dim 128 and chose ~1000-1300 of 1500 epochs -> dim 256, up to 3000 epochs
    'g4': dict(select=['cv'], epochs=[3000], layers=[1, 2], dim=[128, 256], dropout=[0.0], norm=[False],
               aux=[0.0, 1.0], wd=[1e-4], lr=[1e-3], keep=[0.5]),
    # g5: faster learning rate, deeper nets, stronger edge dropping (run alongside g4)
    'g5': dict(select=['cv'], epochs=[2000], layers=[2, 3], dim=[128, 256], dropout=[0.0], norm=[False],
               aux=[1.0], wd=[1e-4], lr=[3e-3], keep=[0.3, 0.5]),
}
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- model
class EGraphSAGE(nn.Module):
    """Edge-aware GraphSAGE layer (GRAPE): message from [h_src, e], mean aggregation, edge update."""

    def __init__(self, d, de):
        super().__init__()
        self.msg = nn.Linear(d + de, d)
        self.upd = nn.Linear(2 * d, d)
        self.edge = nn.Linear(de + 2 * d, de)

    def forward(self, h, e, src, dst, inv_deg):
        m = F.relu(self.msg(torch.cat([h[src], e], 1)))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg[:, None]
        h = F.relu(self.upd(torch.cat([h, agg], 1)))
        e = F.relu(self.edge(torch.cat([e, h[src], h[dst]], 1)))
        return h, e


class GrapeClassifier(nn.Module):
    def __init__(self, n_subj, n_feat, d, layers, dropout, norm=False):
        super().__init__()
        self.n_subj = n_subj
        self.subj0 = nn.Parameter(torch.randn(d) * 0.1)  # all subject nodes start equal (GRAPE: constant)
        self.feat0 = nn.Embedding(n_feat, d)               # feature nodes start one-hot (GRAPE)
        self.edge0 = nn.Linear(1, d)
        self.layers = nn.ModuleList(EGraphSAGE(d, d) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) if norm else nn.Identity() for _ in range(layers))
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.imp = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def embed(self, g):
        h = torch.cat([self.subj0.expand(self.n_subj, -1), self.feat0.weight], 0)
        e = F.relu(self.edge0(g['val'][:, None]))
        for layer, norm in zip(self.layers, self.norms):
            h, e = layer(h, e, g['src'], g['dst'], g['inv_deg'])
            h = F.dropout(norm(h), self.dropout, self.training)
        return h

    def logit(self, h, subjects):
        return self.head(h[subjects])[:, 0]

    def reconstruct(self, h, rows, cols):
        return self.imp(torch.cat([h[rows], h[self.n_subj + cols]], 1))[:, 0]


# ----------------------------------------------------------------------------- graphs
class Cells:
    """Observed cells of the (n_subj x n_feat) matrix, as tensors on DEV."""

    def __init__(self, X):
        obs = ~np.isnan(X)
        r, c = np.nonzero(obs)
        self.n_subj, self.n_feat = X.shape
        self.row = torch.as_tensor(r, device=DEV)
        self.col = torch.as_tensor(c, device=DEV)
        self.val = torch.as_tensor(X[r, c], dtype=torch.float32, device=DEV)
        self.by_row = np.split(np.arange(len(r)), np.cumsum(np.bincount(r, minlength=X.shape[0]))[:-1])

    def idx(self, subjects):
        return torch.as_tensor(np.concatenate([self.by_row[s] for s in subjects]), device=DEV)

    def graph(self, known_idx, query_idx=None):
        """known cells: edges in both directions; query cells: feature -> subject only."""
        n = self.n_subj
        kr, kc, kv = self.row[known_idx], self.col[known_idx], self.val[known_idx]
        src = [kr, n + kc]
        dst = [n + kc, kr]
        val = [kv, kv]
        if query_idx is not None:
            src.append(n + self.col[query_idx])
            dst.append(self.row[query_idx])
            val.append(self.val[query_idx])
        src, dst, val = torch.cat(src), torch.cat(dst), torch.cat(val)
        deg = torch.zeros(n + self.n_feat, device=DEV).index_add_(0, dst, torch.ones_like(val))
        return dict(src=src, dst=dst, val=val, inv_deg=1.0 / deg.clamp(min=1.0))


# ----------------------------------------------------------------------------- training
def fit(cells, y, known, stop, seed, hp, max_epochs=2000, eval_every=5, patience=50, fixed_epochs=None):
    """Train on the `known` subjects; early-stop on BCE of the `stop` subjects (scored inductively).
    Returns (model, best_epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GrapeClassifier(cells.n_subj, cells.n_feat, hp['dim'], hp['layers'], hp['dropout'],
                            hp.get('norm', False)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    k_idx = cells.idx(known)
    yk = torch.as_tensor(y[known], dtype=torch.float32, device=DEV)
    known_t = torch.as_tensor(known, device=DEV)
    eval_graph = cells.graph(k_idx, cells.idx(stop)) if stop is not None else None
    stop_t = torch.as_tensor(stop, device=DEV) if stop is not None else None
    ys = torch.as_tensor(y[stop], dtype=torch.float32, device=DEV) if stop is not None else None
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    epochs = fixed_epochs or max_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        keep = torch.rand(len(k_idx), device=DEV) < hp['keep']
        g = cells.graph(k_idx[keep])
        h = model.embed(g)
        loss = F.binary_cross_entropy_with_logits(model.logit(h, known_t), yk)
        if hp['aux'] > 0 and (~keep).any():
            d = k_idx[~keep]
            loss = loss + hp['aux'] * F.mse_loss(model.reconstruct(h, cells.row[d], cells.col[d]), cells.val[d])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if fixed_epochs is None and epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(model.logit(model.embed(eval_graph), stop_t), ys).item()
            if vl < best - 1e-4:
                best, best_epoch, bad = vl, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, (best_epoch if fixed_epochs is None else fixed_epochs)


def fit_record(cells, y, known, record, seed, hp, epochs, every):
    """Train on `known` for a fixed number of epochs (no early stopping). If `record` is given, the
    predicted P(ASD) of those subjects (scored inductively) is stored every `every` epochs.
    Returns (model, [n_evals x len(record)] array or None)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GrapeClassifier(cells.n_subj, cells.n_feat, hp['dim'], hp['layers'], hp['dropout'],
                            hp.get('norm', False)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    k_idx = cells.idx(known)
    yk = torch.as_tensor(y[known], dtype=torch.float32, device=DEV)
    known_t = torch.as_tensor(known, device=DEV)
    if record is not None:
        rec_graph = cells.graph(k_idx, cells.idx(record))
        rec_t = torch.as_tensor(record, device=DEV)
    out = []
    for epoch in range(1, epochs + 1):
        model.train()
        keep = torch.rand(len(k_idx), device=DEV) < hp['keep']
        h = model.embed(cells.graph(k_idx[keep]))
        loss = F.binary_cross_entropy_with_logits(model.logit(h, known_t), yk)
        if hp['aux'] > 0 and (~keep).any():
            d = k_idx[~keep]
            loss = loss + hp['aux'] * F.mse_loss(model.reconstruct(h, cells.row[d], cells.col[d]), cells.val[d])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if record is not None and epoch % every == 0:
            model.eval()
            with torch.no_grad():
                out.append(torch.sigmoid(model.logit(model.embed(rec_graph), rec_t)).cpu().numpy())
    model.eval()
    return model, (np.stack(out) if record is not None else None)


def run_config_cv(cells, y, tr, va, seed, hp, k=5, return_model=False):
    """Epoch count chosen by 5-fold CV AUROC inside the training split (smoothed over 3 evaluations);
    the OOF predictions are the held-out folds at that epoch; the final model is trained on the whole
    training split for that many epochs and scored on validation once."""
    epochs, every = hp.get('epochs', 600), 10
    oof = np.zeros(len(tr))
    curves, recs, folds = [], [], list(StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]))
    for a, b in folds:
        _, P = fit_record(cells, y, tr[a], tr[b], seed, hp, epochs, every)
        recs.append(P)
        curves.append([roc_auc_score(y[tr[b]], p) for p in P])
    cv = np.convolve(np.mean(curves, 0), np.ones(3) / 3, mode='same')
    i = int(np.argmax(cv[1:-1])) + 1  # ignore the edge-padded ends of the smoothed curve
    for (a, b), P in zip(folds, recs):
        oof[b] = P[i]
    ep = (i + 1) * every
    model, _ = fit_record(cells, y, tr, None, seed, hp, ep, every)
    if return_model:  # save_models_stage3plus.py
        return predict(model, cells, tr, va), oof, ep, model
    return predict(model, cells, tr, va), oof, ep


def grape_impute(X, tr, seed, dim=64, layers=2, keep=0.7, epochs=1000, lr=1e-3):
    """GRAPE as an inductive, label-free imputer (GRAPE's original task).

    Trained on the observed cells of the training subjects only: each epoch a random (1 - keep) share of
    their edges is hidden and reconstructed from the rest (MSE). Then every missing cell is predicted:
    training subjects use the training graph; every other subject only receives messages from its own
    observed cells (feature -> subject), so its imputation depends on the training data and itself only.
    Observed cells are kept; imputed values are clipped to [0, 1] (min-max / one-hot range)."""
    X = np.array(X, dtype=float, copy=True)
    cells = Cells(X)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GrapeClassifier(cells.n_subj, cells.n_feat, dim, layers, 0.0).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    k_idx = cells.idx(tr)
    for _ in range(epochs):
        model.train()
        m = torch.rand(len(k_idx), device=DEV) < keep
        h = model.embed(cells.graph(k_idx[m]))
        d = k_idx[~m]
        loss = F.mse_loss(model.reconstruct(h, cells.row[d], cells.col[d]), cells.val[d])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    others = np.setdiff1d(np.arange(cells.n_subj), tr)
    r, c = np.nonzero(np.isnan(X))
    with torch.no_grad():
        h = model.embed(cells.graph(k_idx, cells.idx(others)))
        p = model.reconstruct(h, torch.as_tensor(r, device=DEV), torch.as_tensor(c, device=DEV)).cpu().numpy()
    X[r, c] = np.clip(p, 0.0, 1.0)
    return X


@torch.no_grad()
def predict(model, cells, known, query):
    g = cells.graph(cells.idx(known), cells.idx(query))
    return torch.sigmoid(model.logit(model.embed(g), torch.as_tensor(query, device=DEV))).cpu().numpy()


def run_config(cells, y, tr, va, seed, hp, k=5):
    """Validation probabilities (fit on train, early stop on val) + 5-fold OOF probabilities on train
    (each fold fit on 4/5 of train with the same validation early-stopping set), as in run_val_improve."""
    model, ep = fit(cells, y, tr, va, seed, hp)
    p_va = predict(model, cells, tr, va)
    oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]):
        m, _ = fit(cells, y, tr[a], va, seed, hp)
        oof[b] = predict(m, cells, tr[a], tr[b])
    return p_va, oof, ep


def configs(grid):
    g = GRIDS[grid]
    keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*(g[k] for k in keys))]


def run(csv, out, feat, hps, seeds, tag):
    df = L.load_raw(csv)
    rows, preds = [], {}
    for seed in seeds:
        tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
        kw = dict(FEATURES[feat])
        if kw.get('site_norm'):
            kw['site_rows'] = tr
        X, y = L.preprocess_v2(df, **kw)
        cells = Cells(X.to_numpy(float))
        for hp in hps:
            t = time.time()
            fn = run_config_cv if hp.get('select') == 'cv' else run_config
            p_va, oof, ep = fn(cells, y, tr, va, seed, hp)
            hj = json.dumps(hp, sort_keys=True)
            rows.append(dict(feat=feat, imp='graph', model='grape', hp=hj, seed=seed, n_feat=X.shape[1],
                             val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                             oof_auc=roc_auc_score(y[tr], oof), best_epoch=ep, sec=time.time() - t))
            preds[(feat, 'graph', 'grape', hj, seed)] = (p_va.astype(np.float32), oof.astype(np.float32))
            r = rows[-1]
            print(f"seed {seed} {hj} val_auc {r['val_auc']:.3f} acc {r['val_acc']:.3f} oof {r['oof_auc']:.3f} "
                  f"ep {ep} {r['sec']:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)  # checkpoint per seed
        with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
            pickle.dump(preds, fh)
    return rows


# Learning curve: the g3/g4 settings that did well (G2, dim 128, keep .5), refit on the same stratified
# 25/50/75/100 % subsamples of each training split as run_val_improve.py's lc groups (same random_state).
LC_FEAT = 'G2 clean+derived'
LC_HPS = [dict(select='cv', epochs=1500, layers=l, dim=128, dropout=0.0, norm=False, aux=a, wd=1e-4, lr=1e-3,
               keep=0.5) for l in (1, 2) for a in (0.0, 1.0)]
LC_FRACS, LC_REPS = (0.25, 0.5, 0.75, 1.0), 3


def run_lc(csv, out, part, n_parts, masked=False):
    """Each (config, seed, fraction, draw) unit fit on the subsample only, scored on the full validation split.
    Keys: (feat, 'graph', 'grape', hp_json, seed, frac, rep) as in results/lc.

    masked=True is the ABIDE II simulation of run_val_improve.task_lcm: the stratified `frac` core of the
    training split keeps all columns, the rest of the training split is added with the columns ABIDE II lacks
    (QAP anat_* / func_*, qc_* ratings, WISC-IV) blanked, i.e. those edges are simply absent ('qc'), plus a
    relabelled site ('qcsite'). Keys then end with the mask name; validation subjects are never altered."""
    from sklearn.model_selection import train_test_split
    df0 = L.load_raw(csv)
    y0 = (df0['DX_GROUP'] == 1).astype(int).to_numpy()
    if masked:
        units = [(h, s, f, r, m) for h in range(len(LC_HPS)) for s in range(5) for f in (0.25, 0.5)
                 for r in range(LC_REPS) for m in ('qc', 'qcsite')][part::n_parts]
    else:
        units = [(h, s, f, r, None) for h in range(len(LC_HPS)) for s in range(5) for f in LC_FRACS
                 for r in range(LC_REPS if f < 1.0 else 1)][part::n_parts]
        X, y = L.preprocess_v2(df0, **FEATURES[LC_FEAT])
        cells = Cells(X.to_numpy(float))
    rows, preds, tag = [], {}, f"{'lcm' if masked else 'lc'}_grape_p{part}"
    for h, seed, frac, rep, mask in units:
        hp, t = LC_HPS[h], time.time()
        tr_full, va, _ = L.random_split(len(df0), seed)
        tr = tr_full if frac >= 1.0 else train_test_split(
            tr_full, train_size=frac, stratify=y0[tr_full], random_state=1000 * seed + rep)[0]
        if masked:
            added = np.setdiff1d(tr_full, tr)
            df = df0.copy()
            df.loc[added, [c for c in df.columns if c.startswith(('anat_', 'func_', 'qc_', 'WISC_IV_'))]] = np.nan
            if mask == 'qcsite':
                df['SITE_ID'] = df['SITE_ID'].astype(object)
                df.loc[added, 'SITE_ID'] = 'II_' + df.loc[added, 'SITE_ID'].astype(str)
            X, y = L.preprocess_v2(df, **FEATURES[LC_FEAT])
            cells = Cells(X.to_numpy(float))
            tr = tr_full  # core + masked additions
        tr = np.sort(tr)
        p_va, oof, ep = run_config_cv(cells, y, tr, va, seed, hp)
        hj = json.dumps(hp, sort_keys=True)
        rows.append(dict(feat=LC_FEAT, imp='graph', model='grape', hp=hj, seed=seed, frac=frac, rep=rep, mask=mask,
                         n_train=len(tr), val_acc=accuracy_score(y[va], p_va > 0.5),
                         val_auc=roc_auc_score(y[va], p_va), oof_auc=roc_auc_score(y[tr], oof), best_epoch=ep,
                         sec=time.time() - t))
        key = (LC_FEAT, 'graph', 'grape', hj, seed, frac, rep) + ((mask,) if masked else ())
        preds[key] = (p_va.astype(np.float32), oof.astype(np.float32))
        print(f"cfg {h} seed {seed} frac {frac} rep {rep} mask {mask} n {len(tr)} val_auc {rows[-1]['val_auc']:.3f} "
              f"ep {ep} {rows[-1]['sec']:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
        with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
            pickle.dump(preds, fh)


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    print('device', DEV, flush=True)
    if sys.argv[3] == 'smoke':
        hp = dict(layers=2, dim=32, dropout=0.0, aux=1.0, wd=1e-4, lr=1e-3, keep=0.7)
        run(csv, out, 'G2 clean+derived', [hp], [0], 'grape_smoke')
        return
    if sys.argv[3] in ('lc', 'lcm'):  # python -I grape_inductive.py <csv> <out> lc|lcm <part> <n_parts>
        run_lc(csv, out, int(sys.argv[4]), int(sys.argv[5]), masked=sys.argv[3] == 'lcm')
        return
    task, n_parts = int(sys.argv[3]), int(sys.argv[4])
    grid = sys.argv[5] if len(sys.argv) > 5 else 'g1'
    feats = list(FEATURES)
    feat, part = feats[task // n_parts], task % n_parts
    hps = configs(grid)[part::n_parts]
    tag = f'grape_{grid}_{feat.split()[0]}_p{part}'
    t = time.time()
    rows = run(csv, out, feat, hps, range(5), tag)
    print(tag, 'rows', len(rows), 'sec %.0f' % (time.time() - t))
    d = pd.DataFrame(rows).groupby('hp')[['val_auc', 'val_acc', 'oof_auc', 'best_epoch']].mean()
    print(d.sort_values('val_auc', ascending=False).round(3).to_string())


if __name__ == '__main__':
    main()
