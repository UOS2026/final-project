"""Own re-implementation of GNNmim / GNNmi (gcnmi) / GNNzero / Feature Propagation / MLP+MIM.

Paper: Ferrini et al., "Rethinking GNNs and Missing Features: Challenges, Evaluation and a Robust Solution",
ICML 2026 (arXiv 2601.04855). Written from the paper and from READING the authors' repository
(github.com/francescoferrini/gnnmim, MIT); none of their code is imported or executed.

Defaults follow the released code (main.py / utils.evaluate_gcn / utils.evaluate_fp):
  * GNNmim: features = [X with NaN -> 0 | M], M = 1 for OBSERVED entries; 2-layer GCN, hidden 128, dropout 0.5
    after the first layer, Adam lr 0.01, no weight decay, <= 500 epochs, early stopping on validation macro-F1
    (patience 50), unweighted cross-entropy.
  * GNNmi ("gcnmi"): the same network on X with NaN -> column mean of the train+val rows.
  * GNNzero: the same network on X with NaN -> 0 (no indicator).
  * FP: 40 steps of feature propagation (sym-normalised adjacency without self-loops, observed entries reset after
    every step, test nodes do not send), then a 2-layer GCN with hidden 64, dropout 0.5, lr 0.01, <= 1000 epochs,
    patience 40.
  * MLP+MIM: a 2-layer MLP (hidden 128, dropout 0.5) on the GNNmim input, no graph.

One known difference from the released code: it stores `best_weights = model.state_dict()` without copying, so the
weights it "restores" are the final ones (best epoch + patience, or epoch 500). Here restore='best' deep-copies the
best-validation weights (the documented intent); restore='last' reproduces the released behaviour.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(kind, a, b, hidden):
    from torch_geometric.nn import GCNConv, GINConv, SAGEConv
    if kind == 'gcn':
        return GCNConv(a, b)
    if kind == 'sage':
        return SAGEConv(a, b)
    if kind == 'gin':
        return GINConv(nn.Sequential(nn.Linear(a, hidden), nn.ReLU(), nn.Linear(hidden, b)))
    if kind == 'mlp':
        return nn.Linear(a, b)
    raise ValueError(kind)


class Net(nn.Module):
    """2-layer (by default) GCN / GraphSAGE / GIN / MLP: conv -> ReLU -> dropout -> conv (logits)."""

    def __init__(self, d_in, hidden, n_cls, kind='gcn', dropout=0.5, layers=2):
        super().__init__()
        dims = [d_in] + [hidden] * (layers - 1) + [n_cls]
        self.convs = nn.ModuleList(_conv(kind, a, b, hidden) for a, b in zip(dims[:-1], dims[1:]))
        self.kind, self.dropout = kind, dropout

    def forward(self, x, ei, ew=None):
        for i, c in enumerate(self.convs):
            if self.kind == 'mlp':
                x = c(x)
            elif self.kind == 'gcn':
                x = c(x, ei, ew)
            else:
                x = c(x, ei)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


def macro_f1(y, p):
    """Macro-F1 over the labels present in y or p (same convention as sklearn's f1_score(average='macro'))."""
    labs = np.union1d(np.unique(y), np.unique(p))
    f = []
    for c in labs:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def fit_predict(x, ei, ew, y, tr, va, n_cls, kind='gcn', hidden=128, dropout=0.5, lr=0.01, wd=0.0,
                max_epochs=500, patience=50, restore='best', es_metric='f1', seed=0, fixed_epochs=None):
    """Full-batch training on the rows `tr`; early stopping on the rows `va`. Returns (softmax probabilities for
    every node, info dict). Labels of rows outside `tr` are used only to score `va` for early stopping.
    fixed_epochs=E: no early stopping at all, train exactly E epochs and keep the last weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    ei = torch.as_tensor(ei, dtype=torch.long)
    ew = None if ew is None else torch.as_tensor(ew, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    trt = torch.as_tensor(tr, dtype=torch.long)
    yva = np.asarray(y)[va]
    model = Net(x.shape[1], hidden, n_cls, kind, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, best_ep, ep = -np.inf, None, 0, -1, -1
    n_ep = fixed_epochs if fixed_epochs is not None else max_epochs
    for ep in range(n_ep):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei, ew)[trt], yt[trt])
        loss.backward()
        opt.step()
        if fixed_epochs is not None:
            continue
        model.eval()
        with torch.no_grad():
            out = model(x, ei, ew)[va]
        if es_metric == 'f1':
            s = macro_f1(yva, out.argmax(1).numpy())
        else:  # 'auc' (binary only)
            from sklearn.metrics import roc_auc_score
            s = roc_auc_score(yva, torch.softmax(out, 1)[:, 1].numpy())
        if s > best:
            best, best_state, bad, best_ep = s, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    if restore == 'best' and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(x, ei, ew), 1).numpy()
    return prob, dict(best_val=float(best), best_epoch=best_ep, epochs=ep + 1)


# ----------------------------------------------------------------------------- feature inputs
def zero_fill(x):
    return np.nan_to_num(x, nan=0.0)


def mim_input(x):
    """GNNmim input: [X with NaN -> 0 | M], M = 1 where the entry is observed."""
    return np.concatenate([zero_fill(x), (~np.isnan(x)).astype(np.float32)], 1)


def mean_fill(x, fit_rows):
    """Column means of the rows `fit_rows` (0 for a column with no observed value there)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN column -> NaN mean -> 0 below
        mu = np.nanmean(x[fit_rows], 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    return np.where(np.isnan(x), mu[None], x)


def feature_propagation(x, ei, n, no_send=None, iters=40):
    """Rossi et al. FP as in the released code: A[i, j] = d_i^-1/2 d_j^-1/2 for every edge (i = ei[0], j = ei[1]),
    d = number of edges with ei[1] == node, no self-loops; edges whose sender j is in `no_send` are dropped after
    normalisation. F <- A F with the observed entries reset after each step; returns X with the missing entries
    replaced by F."""
    obs = ~np.isnan(x)
    row, col = np.asarray(ei[0]), np.asarray(ei[1])
    deg = np.bincount(col, minlength=n).astype(float)
    dis = np.where(deg > 0, deg ** -0.5, 0.0)
    w = dis[row] * dis[col]
    if no_send is not None:
        keep = ~np.asarray(no_send)[col]
        row, col, w = row[keep], col[keep], w[keep]
    A = torch.sparse_coo_tensor(np.stack([row, col]), w, (n, n)).coalesce().double()
    X = torch.as_tensor(np.nan_to_num(x, nan=0.0), dtype=torch.float64)
    M = torch.as_tensor(obs)
    out = torch.where(M, X, torch.zeros_like(X))
    for _ in range(iters):
        out = torch.sparse.mm(A, out)
        out[M] = X[M]
    return np.where(obs, x, out.numpy()).astype(np.float32)
