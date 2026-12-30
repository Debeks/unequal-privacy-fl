"""
Statistical Validation: Repeated Runs + Significance Testing
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Directly addresses advisor feedback point 4: prior chapters reported a
single run per condition and used language ("statistically
indistinguishable") that requires actual statistical evidence to
support. This script reruns the centralized-vs-federated comparison
across N=10 independent seeds (each seed reshuffles the data partition,
train/test split, and model initialization), on BOTH the synthetic
dataset and the real Mendeley dataset, then runs a paired t-test on the
resulting accuracy distributions.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

N_SEEDS = 10
SEEDS = list(range(1, N_SEEDS + 1))

# ---------------------------------------------------------------------
# Shared LR / FedAvg primitives (D inferred per-call, no hard-coded dim)
# ---------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def centralized_train(X, y, epochs, batch_size, lr, seed, l2=1e-4):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            preds = sigmoid(X[b] @ w)
            grad = ((preds - y[b])[:, None] * X[b]).mean(axis=0) + l2 * w
            w = w - lr * grad
    return w

def local_train(w0, X, y, epochs, batch_size, lr, rng, l2=1e-4):
    w = w0.copy(); n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            preds = sigmoid(X[b] @ w)
            grad = ((preds - y[b])[:, None] * X[b]).mean(axis=0) + l2 * w
            w = w - lr * grad
    return w

def federated_train(inst_data, D, rounds, local_epochs, batch_size, lr, seed):
    rng = np.random.default_rng(seed)
    w_global = np.zeros(D)
    for _ in range(rounds):
        ws, ns = [], []
        for _, (Xk, yk) in inst_data.items():
            ws.append(local_train(w_global, Xk, yk, local_epochs, batch_size, lr, rng))
            ns.append(len(Xk))
        ns = np.array(ns, dtype=float)
        w_global = np.average(np.stack(ws), axis=0, weights=ns / ns.sum())
    return w_global

def evaluate_acc(w, X, y):
    preds = (sigmoid(X @ w) >= 0.5).astype(int)
    return accuracy_score(y, preds)

INSTITUTIONS = [
    ("Large Research University A", 0.34), ("Large Research University B", 0.22),
    ("Mid-Size College C", 0.16), ("Mid-Size College D", 0.13),
    ("Small College E", 0.09), ("Small College F", 0.06),
]

def partition_non_iid(df, alpha_label, seed):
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

def run_one_trial(df, feature_cols, seed, rounds=15, local_epochs=3, batch_size=64, lr=0.5):
    """One full centralized-vs-federated trial at a given seed. Returns (centralized_acc, federated_acc)."""
    parts = partition_non_iid(df, alpha_label=0.4, seed=seed)
    scaler = StandardScaler().fit(df[feature_cols].values)

    inst_data, test_X, test_y = {}, [], []
    for name, part in parts.items():
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(part))
        n_test = max(1, int(len(part) * 0.2))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        Xtr = scaler.transform(part.iloc[train_idx][feature_cols].values)
        ytr = part.iloc[train_idx]["label"].values.astype(float)
        Xte = scaler.transform(part.iloc[test_idx][feature_cols].values)
        yte = part.iloc[test_idx]["label"].values.astype(float)
        inst_data[name] = (Xtr, ytr)
        test_X.append(Xte); test_y.append(yte)
    X_test = np.vstack(test_X); y_test = np.concatenate(test_y)
    D = X_test.shape[1]
    pooled_X = np.vstack([X for X, _ in inst_data.values()])
    pooled_y = np.concatenate([y for _, y in inst_data.values()])

    w_c = centralized_train(pooled_X, pooled_y, epochs=rounds * local_epochs, batch_size=batch_size, lr=lr, seed=seed)
    acc_c = evaluate_acc(w_c, X_test, y_test)

    w_f = federated_train(inst_data, D, rounds, local_epochs, batch_size, lr, seed=seed)
    acc_f = evaluate_acc(w_f, X_test, y_test)

    return acc_c, acc_f


def run_multiseed(df, feature_cols, label, seeds=SEEDS):
    results = []
    for seed in seeds:
        acc_c, acc_f = run_one_trial(df, feature_cols, seed)
        results.append({"seed": seed, "centralized_acc": acc_c, "federated_acc": acc_f,
                         "gap": acc_c - acc_f})
        print(f"  [{label}] seed={seed}: centralized={acc_c:.4f} federated={acc_f:.4f} gap={acc_c - acc_f:+.4f}")
    rdf = pd.DataFrame(results)

    c_mean, c_std = rdf.centralized_acc.mean(), rdf.centralized_acc.std(ddof=1)
    f_mean, f_std = rdf.federated_acc.mean(), rdf.federated_acc.std(ddof=1)
    t_stat, p_val = stats.ttest_rel(rdf.centralized_acc, rdf.federated_acc)

    summary = {
        "dataset": label, "n_seeds": len(seeds),
        "centralized_mean": round(c_mean, 4), "centralized_std": round(c_std, 4),
        "federated_mean": round(f_mean, 4), "federated_std": round(f_std, 4),
        "mean_gap": round(c_mean - f_mean, 4),
        "paired_t_statistic": round(t_stat, 4), "p_value": round(p_val, 4),
        "significant_at_0.05": bool(p_val < 0.05),
    }
    return rdf, summary


if __name__ == "__main__":
    from phase1_2_pipeline import generate_synthetic_dataset, ALL_FEATURES

    print("=== Synthetic dataset: multi-seed centralized vs. federated ===")
    df_synth = generate_synthetic_dataset(seed=42)
    rdf_synth, summary_synth = run_multiseed(df_synth, ALL_FEATURES, "Synthetic")
    print("Summary:", summary_synth)

    print("\n=== Real (Mendeley) dataset: multi-seed centralized vs. federated ===")
    raw = pd.read_csv("./data/dataset_B_05_2020.csv")
    raw["label"] = (raw["status"] == "phishing").astype(int)
    feature_cols_real = [c for c in raw.columns if c not in ("url", "status", "label")]
    df_real = raw[feature_cols_real + ["label"]].copy()
    rdf_real, summary_real = run_multiseed(df_real, feature_cols_real, "Real (Mendeley)")
    print("Summary:", summary_real)

    rdf_synth.to_csv("./results/stat_trials_synthetic.csv", index=False)
    rdf_real.to_csv("./results/stat_trials_real.csv", index=False)
    pd.DataFrame([summary_synth, summary_real]).to_csv("./results/stat_summary.csv", index=False)
    print("\nSaved: stat_trials_synthetic.csv, stat_trials_real.csv, stat_summary.csv")
