"""
Opacus-Based Differential Privacy Validation
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Directly addresses advisor feedback: "The DP methodology needs much
stronger validation... this should not just be listed as future work."
This script trains the same logistic-regression phishing classifier
used in Chapter VI, but with DP-SGD implemented via Opacus (a
production-grade, peer-reviewed differential privacy library for
PyTorch), rather than the from-scratch NumPy implementation. Opacus's
own privacy accountant is used to report epsilon, providing a genuine
independent, library-grade cross-check -- not a second self-implemented
accountant.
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

# ---------------------------------------------------------------------
# Load data: synthetic (Chapter V/VI) and real Mendeley (Chapter VIII)
# ---------------------------------------------------------------------

df_synth = generate_synthetic_dataset(seed=42)
X_synth = df_synth[ALL_FEATURES].values.astype(np.float32)
y_synth = df_synth["label"].values.astype(np.float32)

raw = pd.read_csv("./data/dataset_B_05_2020.csv")
raw["label"] = (raw["status"] == "phishing").astype(int)
feature_cols_real = [c for c in raw.columns if c not in ("url", "status", "label")]
X_real = raw[feature_cols_real].values.astype(np.float32)
y_real = raw["label"].values.astype(np.float32)


class LogReg(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, 1)

    def forward(self, x):
        return self.linear(x)


def train_opacus_dp(X, y, target_epsilon, epochs=5, batch_size=64, lr=0.5,
                     max_grad_norm=1.0, delta=1e-5, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    scaler = StandardScaler().fit(X[train_idx])
    Xtr = scaler.transform(X[train_idx]).astype(np.float32)
    Xte = scaler.transform(X[test_idx]).astype(np.float32)
    ytr, yte = y[train_idx], y[test_idx]

    train_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = LogReg(Xtr.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=target_epsilon,
        target_delta=delta,
        epochs=epochs,
        max_grad_norm=max_grad_norm,
    )

    model.train()
    for epoch in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb).squeeze(-1)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    achieved_eps = privacy_engine.get_epsilon(delta=delta)

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xte)).squeeze(-1)
        probs = torch.sigmoid(logits).numpy()
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(yte, preds),
        "precision": precision_score(yte, preds, zero_division=0),
        "recall": recall_score(yte, preds, zero_division=0),
        "f1": f1_score(yte, preds, zero_division=0),
        "opacus_epsilon": achieved_eps,
    }
    return metrics


def train_opacus_no_dp(X, y, epochs=5, batch_size=64, lr=0.5, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    scaler = StandardScaler().fit(X[train_idx])
    Xtr = scaler.transform(X[train_idx]).astype(np.float32)
    Xte = scaler.transform(X[test_idx]).astype(np.float32)
    ytr, yte = y[train_idx], y[test_idx]

    model = LogReg(Xtr.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    train_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb).squeeze(-1)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(Xte)).squeeze(-1)).numpy()
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(yte, preds),
        "precision": precision_score(yte, preds, zero_division=0),
        "recall": recall_score(yte, preds, zero_division=0),
        "f1": f1_score(yte, preds, zero_division=0),
    }


results = []
for label, X, y in [("Synthetic", X_synth, y_synth), ("Real (Mendeley)", X_real, y_real)]:
    print(f"\n=== {label} ===")
    no_dp = train_opacus_no_dp(X, y)
    print("No DP:", no_dp)
    results.append({"dataset": label, "epsilon": "none", **no_dp})

    for target_eps in [1.0, 3.0, 8.0]:
        m = train_opacus_dp(X, y, target_epsilon=target_eps)
        print(f"Target eps={target_eps}: achieved eps={m['opacus_epsilon']:.3f}, metrics={m}")
        results.append({"dataset": label, "epsilon_target": target_eps, **m})

pd.DataFrame(results).to_csv("./results/opacus_validation_results.csv", index=False)
print("\nSaved: opacus_validation_results.csv")
