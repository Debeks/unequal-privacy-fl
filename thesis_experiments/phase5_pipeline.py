"""
Phase 5 Pipeline: RQ3 Feature Ablation Study
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Per Chapter IV, Section 4.6 and Chapter IV, Section 4.9 (Phase 5), and per
advisor feedback prioritizing RQ3 before RQ4: this compares the FULL
higher-education-aware feature set against a GENERIC-features-only
baseline (dropping the higher-ed-context feature group), under both
centralized and federated (no-DP) training, to determine whether the
higher-ed-specific features actually contribute detection value (RQ3).

Self-contained: redefines the small set of LR/FedAvg primitives locally
(rather than importing phase3_4_pipeline's, which hard-code feature
dimensionality D) so the feature dimensionality changes cleanly between
the 17-feature FULL set and the 13-feature GENERIC set.

HONESTY NOTE: still uses the literature-grounded synthetic dataset from
Phase 1 (see phase1_2_pipeline.py docstring). Real-dataset validation is
the next planned step per advisor feedback.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)

from phase1_2_pipeline import (generate_synthetic_dataset, partition_non_iid,
                                FEATURE_GROUPS, ALL_FEATURES, RNG_SEED)

FULL_FEATURES = ALL_FEATURES
GENERIC_FEATURES = (FEATURE_GROUPS["content_nlp"] +
                     FEATURE_GROUPS["url_domain"] +
                     FEATURE_GROUPS["sender_auth"])  # drops higher_ed_context

df = generate_synthetic_dataset(seed=RNG_SEED)
partitions = partition_non_iid(df, alpha_label=0.4, seed=RNG_SEED)


def build_splits(feature_list, seed=RNG_SEED):
    scaler = StandardScaler().fit(df[feature_list].values)
    inst_data, test_X, test_y = {}, [], []
    for name, part in partitions.items():
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(part))
        n_test = int(len(part) * 0.2)
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        Xtr = scaler.transform(part.iloc[train_idx][feature_list].values)
        ytr = part.iloc[train_idx]["label"].values.astype(float)
        Xte = scaler.transform(part.iloc[test_idx][feature_list].values)
        yte = part.iloc[test_idx]["label"].values.astype(float)
        inst_data[name] = (Xtr, ytr)
        test_X.append(Xte)
        test_y.append(yte)
    return inst_data, np.vstack(test_X), np.concatenate(test_y)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def centralized_train(X, y, epochs, batch_size, lr, seed=RNG_SEED, l2=1e-4):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            Xb, yb = X[b], y[b]
            preds = sigmoid(Xb @ w)
            grad = ((preds - yb)[:, None] * Xb).mean(axis=0) + l2 * w
            w = w - lr * grad
    return w


def local_train(w_init, X, y, epochs, batch_size, lr, rng, l2=1e-4):
    w = w_init.copy()
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            Xb, yb = X[b], y[b]
            preds = sigmoid(Xb @ w)
            grad = ((preds - yb)[:, None] * Xb).mean(axis=0) + l2 * w
            w = w - lr * grad
    return w


def federated_train(institution_data, D, rounds, local_epochs, batch_size, lr, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    w_global = np.zeros(D)
    for _ in range(rounds):
        local_ws, local_ns = [], []
        for name, (X, y) in institution_data.items():
            w_local = local_train(w_global, X, y, local_epochs, batch_size, lr, rng)
            local_ws.append(w_local)
            local_ns.append(len(X))
        local_ns = np.array(local_ns, dtype=float)
        weights = local_ns / local_ns.sum()
        w_global = np.average(np.stack(local_ws), axis=0, weights=weights)
    return w_global


def evaluate(w, X, y, threshold=0.5):
    probs = sigmoid(X @ w)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(accuracy_score(y, preds), 4),
        "precision": round(precision_score(y, preds, zero_division=0), 4),
        "recall": round(recall_score(y, preds, zero_division=0), 4),
        "f1": round(f1_score(y, preds, zero_division=0), 4),
        "false_positive_rate": round(fpr, 4),
    }


ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 64, 0.5

results = []
for label, feature_list in [("Full (higher-ed-aware)", FULL_FEATURES),
                             ("Generic-only", GENERIC_FEATURES)]:
    inst_data, X_test, y_test = build_splits(feature_list)
    D = X_test.shape[1]
    pooled_X = np.vstack([X for X, _ in inst_data.values()])
    pooled_y = np.concatenate([y for _, y in inst_data.values()])

    w_c = centralized_train(pooled_X, pooled_y, epochs=ROUNDS * LOCAL_EPOCHS,
                             batch_size=BATCH_SIZE, lr=LR)
    res_c = evaluate(w_c, X_test, y_test)
    res_c.update({"feature_set": label, "regime": "Centralized", "n_features": D})
    results.append(res_c)

    w_f = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR)
    res_f = evaluate(w_f, X_test, y_test)
    res_f.update({"feature_set": label, "regime": "Federated (no DP)", "n_features": D})
    results.append(res_f)

    print(f"{label} ({D} features) | Centralized: {res_c} | Federated: {res_f}")

results_df = pd.DataFrame(results)[["feature_set", "regime", "n_features", "accuracy",
                                     "precision", "recall", "f1", "false_positive_rate"]]
results_df.to_csv("./results/phase5_ablation_results.csv", index=False)
print("\n=== RQ3 Feature Ablation Results ===")
print(results_df.to_string(index=False))
print("\nSaved: phase5_ablation_results.csv")
