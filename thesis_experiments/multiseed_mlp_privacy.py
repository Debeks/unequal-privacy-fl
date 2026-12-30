"""
Multi-Seed Validation: Federated MLP and Privacy-Heterogeneity Finding
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from opacus import PrivacyEngine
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


def evaluate_acc(model, X, y):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X)).squeeze(-1)).numpy()
    preds = (probs >= 0.5).astype(int)
    return accuracy_score(y, preds)


def build_partition_and_test(seed):
    df = generate_synthetic_dataset(seed=seed)
    partitions = partition_non_iid(df, alpha_label=0.4, seed=seed)
    scaler = StandardScaler().fit(df[ALL_FEATURES].values)
    inst_data, test_X, test_y = {}, [], []
    for name, part in partitions.items():
        rng = np.random.default_rng(seed)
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
    return inst_data, X_test, y_test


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


def federated_train_mlp(inst_data, d, rounds, local_epochs, batch_size, lr, seed):
    torch.manual_seed(seed)
    global_model = MLP(d)
    for r in range(rounds):
        local_flats, ns = [], []
        for name, (Xk, yk) in inst_data.items():
            local_model = MLP(d)
            set_flat_params(local_model, get_flat_params(global_model))
            local_model = local_train(local_model, Xk, yk, local_epochs, batch_size, lr)
            local_flats.append(get_flat_params(local_model))
            ns.append(len(Xk))
        ns = np.array(ns, dtype=float)
        weights = ns / ns.sum()
        avg = sum(w * f for w, f in zip(weights, local_flats))
        set_flat_params(global_model, avg)
    return global_model


def full_federated_opacus_one_seed(inst_data, X_test, y_test, noise_multiplier, seed,
                                     rounds=15, local_epochs=3, batch_size=64, lr=0.1,
                                     max_grad_norm=1.0, delta=1e-5):
    torch.manual_seed(seed)
    d_in = X_test.shape[1]
    setups = {}
    for name, (Xk, yk) in inst_data.items():
        local_model = MLP(d_in)
        local_optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
        train_ds = TensorDataset(torch.tensor(Xk), torch.tensor(yk))
        train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(Xk)), shuffle=True)
        pe = PrivacyEngine()
        priv_model, priv_opt, priv_loader = pe.make_private(
            module=local_model, optimizer=local_optimizer, data_loader=train_loader,
            noise_multiplier=noise_multiplier, max_grad_norm=max_grad_norm,
        )
        setups[name] = {"model": priv_model, "optimizer": priv_opt, "loader": priv_loader,
                         "engine": pe, "n": len(Xk)}

    criterion = nn.BCEWithLogitsLoss()
    global_flat = get_flat_params(MLP(d_in))
    for r in range(rounds):
        local_flats, ns = [], []
        for name, s in setups.items():
            set_flat_params(s["model"]._module if hasattr(s["model"], "_module") else s["model"], global_flat)
            s["model"].train()
            for epoch in range(local_epochs):
                for xb, yb in s["loader"]:
                    s["optimizer"].zero_grad()
                    out = s["model"](xb).squeeze(-1)
                    loss = criterion(out, yb)
                    loss.backward()
                    s["optimizer"].step()
            local_flats.append(get_flat_params(s["model"]))
            ns.append(s["n"])
        ns = np.array(ns, dtype=float)
        weights = ns / ns.sum()
        global_flat = sum(w * f for w, f in zip(weights, local_flats))

    final_model = MLP(d_in)
    set_flat_params(final_model, global_flat)
    acc = evaluate_acc(final_model, X_test, y_test)
    eps_by_inst = {name: s["engine"].get_epsilon(delta=delta) for name, s in setups.items()}
    return acc, eps_by_inst


ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 64, 0.1
SEEDS = [1, 2, 3, 4, 5]

print("=== Multi-Seed Federated MLP (no DP) ===")
fed_accs = []
for seed in SEEDS:
    inst_data, X_test, y_test = build_partition_and_test(seed)
    d = X_test.shape[1]
    model = federated_train_mlp(inst_data, d, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, seed=seed)
    acc = evaluate_acc(model, X_test, y_test)
    fed_accs.append(acc)
    print(f"  seed={seed}: accuracy={acc:.4f}")
print(f"Mean={np.mean(fed_accs):.4f}  SD={np.std(fed_accs):.4f}")

print("\n=== Multi-Seed Full Federated Opacus DP-SGD (sigma=3.0) ===")
dp_accs = []
inst_max_gap_ratios = []
for seed in SEEDS:
    inst_data, X_test, y_test = build_partition_and_test(seed)
    acc, eps_by_inst = full_federated_opacus_one_seed(inst_data, X_test, y_test,
                                                         noise_multiplier=3.0, seed=seed)
    dp_accs.append(acc)
    sizes = {name: len(Xk) for name, (Xk, yk) in inst_data.items()}
    largest = max(sizes, key=sizes.get)
    smallest = min(sizes, key=sizes.get)
    ratio = eps_by_inst[smallest] / eps_by_inst[largest]
    inst_max_gap_ratios.append(ratio)
    print(f"  seed={seed}: accuracy={acc:.4f}  eps_smallest/eps_largest={ratio:.2f}  "
          f"(smallest={eps_by_inst[smallest]:.2f}, largest={eps_by_inst[largest]:.2f})")

print(f"\nAccuracy: Mean={np.mean(dp_accs):.4f}  SD={np.std(dp_accs):.4f}")
print(f"Privacy heterogeneity ratio: Mean={np.mean(inst_max_gap_ratios):.2f}x  "
      f"SD={np.std(inst_max_gap_ratios):.2f}  Min={np.min(inst_max_gap_ratios):.2f}x  "
      f"Max={np.max(inst_max_gap_ratios):.2f}x")

results = pd.DataFrame({
    "seed": SEEDS,
    "federated_mlp_no_dp_acc": fed_accs,
    "federated_mlp_dp_acc": dp_accs,
    "privacy_heterogeneity_ratio": inst_max_gap_ratios,
})
results.to_csv("./results/multiseed_mlp_privacy_results.csv", index=False)
print("\nSaved: multiseed_mlp_privacy_results.csv")
