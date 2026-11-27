"""Inductive hypergraph neural network, after HGNN (Feng et al., AAAI 2019, "Hypergraph Neural Networks").

HGNN builds a hypergraph over all subjects (train + test) and propagates with
    X' = sigma(Dv^-1/2 H W De^-1 H^T Dv^-1/2 X Theta).
That is transductive. Our rule is inductive (validation / test subjects never enter training), so the hypergraph
is vertex-centric and built from the training rows only:
  * kNN hyperedge of a subject v: v plus its k nearest *training* subjects (standardised inputs), as in HGNN's
    feature-space construction;
  * attribute hyperedges (edges='knn+bin'): one per binary input column (site, sex, eye status, handedness,
    test type, QC rating, missingness flags ...), containing the training subjects that have it. A subject
    belongs to the attribute hyperedges of the columns it has.
Edge feature = mean of its members; vertex update = mean of its incident edges (random-walk normalisation,
Dv^-1 H De^-1 H^T), then a linear map, ReLU, dropout; two layers. A new subject (validation, test, or a held-out
fold) is attached the same way, to training subjects only, so new subjects never see each other and the training
representations do not change. Inputs are standardised on the training rows; early stopping on the validation
log-loss (validation = early-stopping set, as for the boosters and the notebook's MLP).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HGNNLite:
    def __init__(self, edges='knn+bin', k=10, hidden=64, dropout=0.5, lr=0.01, wd=5e-4, max_epochs=300,
                 patience=30, seed=0):
        self.edges, self.k, self.hidden, self.dropout = edges, k, hidden, dropout
        self.lr, self.wd, self.max_epochs, self.patience, self.seed = lr, wd, max_epochs, patience, seed

    # ------------------------------------------------------------------ hypergraph
    def _prop(self, Z, is_train):
        """Propagation weights of the rows Z onto [training subjects..., self]: (n, n_tr), (n,)."""
        Xt, n_tr = self.Xs, len(self.Xs)
        d = ((Z[:, None, :] - Xt[None]) ** 2).sum(-1)  # (n, n_tr)
        if is_train:
            np.fill_diagonal(d, np.inf)  # own kNN edge: the subject plus k *other* training subjects
        nn_idx = np.argsort(d, 1)[:, :self.k]
        n = len(Z)
        W = np.zeros((n, n_tr))
        self_w = np.zeros(n)
        n_edges = np.ones(n)
        # own kNN edge: mean of {self} U kNN -> weight 1/(k+1) each
        np.put_along_axis(W, nn_idx, 1.0 / (self.k + 1), 1)
        self_w += 1.0 / (self.k + 1)
        if self.edges == 'knn+bin' and len(self.bin_cols):
            B = Z[:, self.bin_cols] > 0.5  # (n, n_bin) membership of the rows
            M = self.member  # (n_bin, n_tr) training members, rows sum to 1 (edge mean)
            W += B.astype(float) @ M
            n_edges += B.sum(1)
        return W / n_edges[:, None], self_w / n_edges

    # ------------------------------------------------------------------ model
    def _net(self, d):
        torch.manual_seed(self.seed)
        return nn.ModuleDict(dict(l1=nn.Linear(d, self.hidden), l2=nn.Linear(self.hidden, 1)))

    def _forward(self, net, Xt, Pt, St, Z=None, Pz=None, Sz=None, train=False):
        """Layer 1 on training subjects, then layer 2; optionally new subjects Z attached to the training ones."""
        h0 = F.dropout(Xt, self.dropout, train)
        h1 = F.relu(net['l1'](Pt @ h0 + St[:, None] * h0))
        h1d = F.dropout(h1, self.dropout, train)
        out_t = net['l2'](Pt @ h1d + St[:, None] * h1d).squeeze(1)
        if Z is None:
            return out_t
        g1 = F.relu(net['l1'](Pz @ Xt + Sz[:, None] * Z))
        return net['l2'](Pz @ h1 + Sz[:, None] * g1).squeeze(1)

    def fit(self, Xtr, ytr, Xva, yva):
        torch.set_num_threads(1)
        Xtr, Xva = np.asarray(Xtr, float), np.asarray(Xva, float)
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        self.Xs = (Xtr - self.mu) / self.sd
        binary = np.mean(np.isclose(Xtr, 0) | np.isclose(Xtr, 1), 0) >= 0.95
        mem = (Xtr > 0.5)
        size = mem.sum(0)
        self.bin_cols = np.flatnonzero(binary & (size >= 3) & (size <= 0.9 * len(Xtr)))
        M = mem[:, self.bin_cols].T.astype(float)
        self.member = M / np.maximum(M.sum(1, keepdims=True), 1)
        Pt, St = self._prop(self.Xs, True)
        Pz, Sz = self._prop((Xva - self.mu) / self.sd, False)
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        self.Xt_, self.Pt_, self.St_ = T(self.Xs), T(Pt), T(St)
        Zv, Pzv, Szv = T((Xva - self.mu) / self.sd), T(Pz), T(Sz)
        yt, yv = T(np.asarray(ytr)), T(np.asarray(yva))
        net = self._net(Xtr.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self._forward(net, self.Xt_, self.Pt_, self.St_, train=True), yt)
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                v = F.binary_cross_entropy_with_logits(
                    self._forward(net, self.Xt_, self.Pt_, self.St_, Zv, Pzv, Szv), yv).item()
            if v < best - 1e-4:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict_proba(self, Z):
        Zs = (np.asarray(Z, float) - self.mu) / self.sd
        Pz, Sz = self._prop(Zs, False)
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        with torch.no_grad():
            p = torch.sigmoid(self._forward(self.net, self.Xt_, self.Pt_, self.St_, T(Zs), T(Pz), T(Sz))).numpy()
        return np.column_stack([1 - p, p])
