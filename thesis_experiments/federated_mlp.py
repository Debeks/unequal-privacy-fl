"""
Federated Neural Network (MLP) - Resolving the Model-Family Inconsistency
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from opacus import PrivacyEngine
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

torch.manual_seed(42)
np.random.seed(42)

from phase1_2_pipeline import generate_synthetic_dataset, ALL_FEATURES

INSTITUTIONS = [
    ("Large Research University A", 0.34), ("Large Research University B", 0.22),
    ("Mid-Size College C", 0.16), ("Mid-Size College D", 0.13),
    ("Small College E", 0.09), ("Small College F", 0.06),
]

def partition_non_iid(df, alpha_label=0.4, seed=42):
    g = np.random.default_rng(seed)
    names = [n for n, _ in INSTITUTIONS]
    shares = np.array([s for _, s in INSTITUTIONS])
    sizes = (shares * len(df)).astype(int)
    sizes[-1] = len(df) - sizes[:-1].sum()
    phish = df[df.label == 1].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit = df[df.label == 0].sample(frac=1, random_state=seed).reset_index(drop=True)
    label_shares = g.dirichlet([alpha_label] * len(names))
    cuts = np.concatenate([[0], (np.cumsum(label_shares) * len(phish)).astype(int)])
    parts, p0, l0 = {}, 0, 0
    for i, name in enumerate(names):
        n_total = max(sizes[i], 0)
        n_p = min(max(cuts[i + 1] - cuts[i], 0), n_total)
        n_l = min(n_total - n_p, len(legit) - l0)
        chunk = pd.concat([phish.iloc[p0:p0 + n_p], legit.iloc[l0:l0 + n_l]], ignore_index=True)
        p0 += n_p; l0 += n_l
        parts[name] = chunk.sample(frac=1, random_state=seed).reset_index(drop=True)
    return parts


class MLP(nn.Module):
    def __init__(self, d, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X)).squeeze(-1)).numpy()
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
    }


def local_train(model, X, y, epochs, batch_size, lr):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb).squeeze(-1)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
    return model


def get_flat_params(model):
    return torch.cat([p.data.flatten() for p in model.parameters()])


def set_flat_params(model, flat):
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[idx:idx + n].view_as(p))
        idx += n


def federated_train(inst_data, d, rounds, local_epochs, batch_size, lr, hidden=16):
    global_model = MLP(d, hidden)
    for r in range(rounds):
        local_flats, ns = [], []
        for name, (Xk, yk) in inst_data.items():
            local_model = MLP(d, hidden)
            set_flat_params(local_model, get_flat_params(global_model))
            local_model = local_train(local_model, Xk, yk, local_epochs, batch_size, lr)
            local_flats.append(get_flat_params(local_model))
            ns.append(len(Xk))
        ns = np.array(ns, dtype=float)
        weights = ns / ns.sum()
        avg = sum(w * f for w, f in zip(weights, local_flats))
        set_flat_params(global_model, avg)
    return global_model


df = generate_synthetic_dataset(seed=42)
partitions = partition_non_iid(df, alpha_label=0.4, seed=42)
scaler = StandardScaler().fit(df[ALL_FEATURES].values)

inst_data, test_X, test_y = {}, [], []
for name, part in partitions.items():
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(part))
    n_test = max(1, int(len(part) * 0.2))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr = scaler.transform(part.iloc[train_idx][ALL_FEATURES].values).astype(np.float32)
    ytr = part.iloc[train_idx]["label"].values.astype(np.float32)
    Xte = scaler.transform(part.iloc[test_idx][ALL_FEATURES].values).astype(np.float32)
    yte = part.iloc[test_idx]["label"].values.astype(np.float32)
    inst_data[name] = (Xtr, ytr)
    test_X.append(Xte); test_y.append(yte)
X_test = np.vstack(test_X); y_test = np.concatenate(test_y)
D = X_test.shape[1]

pooled_X = np.vstack([X for X, _ in inst_data.values()])
pooled_y = np.concatenate([y for _, y in inst_data.values()])

ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 64, 0.1

print("=== Centralized MLP (no privacy) ===")
central_model = MLP(D)
central_model = local_train(central_model, pooled_X, pooled_y, ROUNDS * LOCAL_EPOCHS, BATCH_SIZE, LR)
res_central = evaluate(central_model, X_test, y_test)
print(res_central)

print("\n=== Federated MLP (FedAvg, no DP) ===")
fed_model = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR)
res_fed = evaluate(fed_model, X_test, y_test)
print(res_fed)

print("\n=== Federated-equivalent MLP + DP (Opacus, target eps~=3) ===")
model_dp = MLP(D)
optimizer = torch.optim.SGD(model_dp.parameters(), lr=LR)
train_ds = TensorDataset(torch.tensor(pooled_X), torch.tensor(pooled_y))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
privacy_engine = PrivacyEngine()
model_dp, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
    module=model_dp, optimizer=optimizer, data_loader=train_loader,
    target_epsilon=3.0, target_delta=1e-5, epochs=ROUNDS * LOCAL_EPOCHS, max_grad_norm=1.0,
)
criterion = nn.BCEWithLogitsLoss()
model_dp.train()
for epoch in range(ROUNDS * LOCAL_EPOCHS):
    for xb, yb in train_loader:
        optimizer.zero_grad()
        out = model_dp(xb).squeeze(-1)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
achieved_eps = privacy_engine.get_epsilon(delta=1e-5)
res_dp = evaluate(model_dp, X_test, y_test)
print(f"achieved eps={achieved_eps:.3f}", res_dp)

summary = pd.DataFrame([
    {"model": "MLP", "regime": "Centralized", **res_central},
    {"model": "MLP", "regime": "Federated (no DP)", **res_fed},
    {"model": "MLP", "regime": f"Federated-equiv+DP (eps~=3, achieved {achieved_eps:.2f})", **res_dp},
])
summary.to_csv("./results/mlp_results.csv", index=False)
print("\n", summary)
print("\nSaved: mlp_results.csv")
