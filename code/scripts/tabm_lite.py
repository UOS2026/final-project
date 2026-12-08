"""TabM-style MLP (Gorishniy et al., ICLR 2025, "TabM: Advancing tabular deep learning with parameter-efficient
ensembling"), small CPU version: k members share one MLP; each member has its own random +-1 scaling of the
inputs (BatchEnsemble adapter on the first layer, as in TabM-mini) and its own linear head. All members are
trained together (mean of their losses); P(ASD) is the mean of the members' probabilities. Inputs are
standardised on the training rows; early stopping on the validation log-loss (validation = early-stopping set,
as for the boosters and the notebook's MLP)."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Net(nn.Module):
    def __init__(self, d, k, hidden, layers, dropout, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.r = nn.Parameter(torch.randint(0, 2, (k, d), generator=g).float() * 2 - 1)
        dims = [d] + [hidden] * layers
        self.mlp = nn.Sequential(*[m for a, b in zip(dims[:-1], dims[1:])
                                   for m in (nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout))])
        self.head_w = nn.Parameter(torch.randn(k, hidden, generator=g) * hidden ** -0.5)
        self.head_b = nn.Parameter(torch.zeros(k))

    def forward(self, x):  # x: (n, d) -> logits (n, k)
        h = self.mlp(x[:, None, :] * self.r[None])  # (n, k, hidden)
        return (h * self.head_w[None]).sum(-1) + self.head_b[None]


class TabMLite:
    def __init__(self, k=32, hidden=256, layers=2, dropout=0.1, lr=1e-3, wd=1e-4, batch=32, max_epochs=300,
                 patience=30, seed=0):
        self.kw = dict(k=k, hidden=hidden, layers=layers, dropout=dropout)
        self.lr, self.wd, self.batch, self.max_epochs, self.patience, self.seed = lr, wd, batch, max_epochs, patience, seed

    def fit(self, Xtr, ytr, Xva, yva):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        xt = torch.tensor((Xtr - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(ytr, dtype=torch.float32)
        xv = torch.tensor((Xva - self.mu) / self.sd, dtype=torch.float32)
        yv = torch.tensor(yva, dtype=torch.float32)
        net = _Net(Xtr.shape[1], seed=self.seed, **self.kw)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            for i in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // self.batch)):
                logit = net(xt[i])
                loss = F.binary_cross_entropy_with_logits(logit, yt[i, None].expand_as(logit))
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                p = torch.sigmoid(net(xv)).mean(1).clamp(1e-6, 1 - 1e-6)
                v = F.binary_cross_entropy(p, yv).item()
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32))).mean(1).numpy()
        return np.column_stack([1 - p, p])
