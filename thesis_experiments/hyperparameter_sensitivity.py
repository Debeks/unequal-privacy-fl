"""
Hyperparameter Sensitivity Analysis
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Addresses committee-level critique: rounds=15, local_epochs=3, batch_size=64,
lr were chosen once and never justified or sensitivity-tested. This script
sweeps the two hyperparameters most likely to affect both accuracy and the
DP-SGD privacy-utility tradeoff (learning rate, local batch size) for the
federated MLP (Chapter VI, Section 6.3.3), holding the non-IID institutional
partition fixed, and reports whether the reported results are sensitive to
these choices or representative of a stable operating region.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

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


def get_flat_params(module):
    return torch.cat([p.data.flatten() for p in module.parameters()])


def set_flat_params(module, flat):
    idx = 0
    for p in module.parameters():
        n = p.numel()
        p.data.copy_(flat[idx:idx + n].view_as(p))
        idx += n


def local_train(model, X, y, epochs, batch_size, lr):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader = DataLoader(ds, batch_size=min(batch_size, len(X)), shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb).squeeze(-1)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
    return model


def federated_train(inst_data, d, rounds, local_epochs, batch_size, lr, hidden=16, seed=42):
    torch.manual_seed(seed)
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


def evaluate_acc(model, X, y):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X)).squeeze(-1)).numpy()
    preds = (probs >= 0.5).astype(int)
    return accuracy_score(y, preds)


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

ROUNDS, LOCAL_EPOCHS = 15, 3

print("=== Learning Rate Sensitivity (batch_size=64 fixed) ===")
lr_results = []
for lr in [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]:
    accs = []
    for seed in [1, 2, 3]:
        model = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, 64, lr, seed=seed)
        accs.append(evaluate_acc(model, X_test, y_test))
    mean_acc, std_acc = np.mean(accs), np.std(accs)
    print(f"lr={lr:<6} mean_acc={mean_acc:.4f} std={std_acc:.4f}")
    lr_results.append({"lr": lr, "mean_accuracy": mean_acc, "std_accuracy": std_acc})

print("\n=== Batch Size Sensitivity (lr=0.1 fixed) ===")
bs_results = []
for bs in [16, 32, 64, 128, 256]:
    accs = []
    for seed in [1, 2, 3]:
        model = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, bs, 0.1, seed=seed)
        accs.append(evaluate_acc(model, X_test, y_test))
    mean_acc, std_acc = np.mean(accs), np.std(accs)
    print(f"batch_size={bs:<6} mean_acc={mean_acc:.4f} std={std_acc:.4f}")
    bs_results.append({"batch_size": bs, "mean_accuracy": mean_acc, "std_accuracy": std_acc})

print("\n=== Hidden Layer Width Sensitivity (lr=0.1, batch_size=64 fixed) ===")
hidden_results = []
for hidden in [4, 8, 16, 32, 64]:
    accs = []
    for seed in [1, 2, 3]:
        model = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, 64, 0.1, hidden=hidden, seed=seed)
        accs.append(evaluate_acc(model, X_test, y_test))
    mean_acc, std_acc = np.mean(accs), np.std(accs)
    print(f"hidden={hidden:<6} mean_acc={mean_acc:.4f} std={std_acc:.4f}")
    hidden_results.append({"hidden_units": hidden, "mean_accuracy": mean_acc, "std_accuracy": std_acc})

pd.DataFrame(lr_results).to_csv("./results/sensitivity_lr.csv", index=False)
pd.DataFrame(bs_results).to_csv("./results/sensitivity_batchsize.csv", index=False)
pd.DataFrame(hidden_results).to_csv("./results/sensitivity_hidden.csv", index=False)
print("\nSaved sensitivity CSVs.")
