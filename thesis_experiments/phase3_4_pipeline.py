"""
Phase 3-4 Pipeline: A Privacy-Preserving Framework for Detecting Phishing
Attacks in U.S. Higher Education

Phase 3: Federated learning across the six-institution non-IID partition
         (FedAvg and FedProx), no privacy constraint -- compared against
         the centralized baseline from Phase 2.
Phase 4: Same federated setup with differential privacy (DP-SGD: per-
         example gradient clipping + Gaussian noise), swept across three
         privacy budgets (epsilon ~ 1, 3, 8) to quantify the privacy-
         utility tradeoff named in RQ2.

IMPLEMENTATION NOTE:
FedAvg, FedProx, and DP-SGD are implemented directly in NumPy, following
the algorithms in Chapter IV, Section 4.3 of the thesis. This is a
from-scratch reference implementation. The Opacus-based experiments
(full_federated_opacus.py, opacus_validation.py and
../paper_experiments/real_federated_privacy.py) use a standard library
implementation with RDP accounting.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)
from sklearn.preprocessing import StandardScaler

from phase1_2_pipeline import (generate_synthetic_dataset, partition_non_iid,
                                ALL_FEATURES, RNG_SEED)

# ---------------------------------------------------------------------
# Rebuild the exact Phase 1-2 dataset + institutional partition
# ---------------------------------------------------------------------

df = generate_synthetic_dataset(seed=RNG_SEED)
partitions = partition_non_iid(df, alpha_label=0.4, seed=RNG_SEED)

scaler = StandardScaler().fit(df[ALL_FEATURES].values)

def local_split(part_df, test_frac=0.2, seed=RNG_SEED):
    """80/20 local train/test split within one institution's partition."""
    g = np.random.default_rng(seed)
    idx = g.permutation(len(part_df))
    n_test = int(len(part_df) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr = scaler.transform(part_df.iloc[train_idx][ALL_FEATURES].values)
    ytr = part_df.iloc[train_idx]["label"].values.astype(float)
    Xte = scaler.transform(part_df.iloc[test_idx][ALL_FEATURES].values)
    yte = part_df.iloc[test_idx]["label"].values.astype(float)
    return Xtr, ytr, Xte, yte

institution_data = {}   # name -> (X_train, y_train)
global_test_X, global_test_y = [], []
for name, part in partitions.items():
    Xtr, ytr, Xte, yte = local_split(part)
    institution_data[name] = (Xtr, ytr)
    global_test_X.append(Xte)
    global_test_y.append(yte)
X_test = np.vstack(global_test_X)
y_test = np.concatenate(global_test_y)

pooled_train_X = np.vstack([X for X, _ in institution_data.values()])
pooled_train_y = np.concatenate([y for _, y in institution_data.values()])

D = X_test.shape[1]  # feature dimensionality

# ---------------------------------------------------------------------
# Logistic regression primitives (from scratch, NumPy only)
# ---------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def local_train(w_init, X, y, epochs, batch_size, lr, rng,
                 dp=False, clip_norm=1.0, noise_multiplier=0.0,
                 prox_mu=0.0, w_global=None, l2=1e-4):
    """
    One institution's local training. Mirrors the pseudocode in
    Chapter IV, Section 4.3: per-example gradient clipping + Gaussian
    noise when dp=True (DP-SGD, Abadi et al., 2016); an added proximal
    term when prox_mu > 0 (FedProx, Li et al., 2020).
    """
    w = w_init.copy()
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            Xb, yb = X[b], y[b]
            preds = sigmoid(Xb @ w)
            per_sample_grad = (preds - yb)[:, None] * Xb  # (batch, D)

            if dp:
                norms = np.linalg.norm(per_sample_grad, axis=1, keepdims=True)
                scale = np.minimum(1.0, clip_norm / (norms + 1e-12))
                clipped = per_sample_grad * scale
                grad = clipped.mean(axis=0)
                noise = rng.normal(0.0, noise_multiplier * clip_norm / len(Xb), size=grad.shape)
                grad = grad + noise
            else:
                grad = per_sample_grad.mean(axis=0)

            grad = grad + l2 * w  # L2 regularization
            if prox_mu > 0 and w_global is not None:
                grad = grad + prox_mu * (w - w_global)  # FedProx term

            w = w - lr * grad
    return w


def federated_train(institution_data, rounds, local_epochs, batch_size, lr,
                     algo="fedavg", dp=False, clip_norm=1.0, noise_multiplier=0.0,
                     prox_mu=0.1, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    w_global = np.zeros(D)
    for _ in range(rounds):
        local_ws, local_ns = [], []
        for name, (X, y) in institution_data.items():
            w_local = local_train(
                w_global, X, y, local_epochs, batch_size, lr, rng,
                dp=dp, clip_norm=clip_norm, noise_multiplier=noise_multiplier,
                prox_mu=(prox_mu if algo == "fedprox" else 0.0), w_global=w_global,
            )
            local_ws.append(w_local)
            local_ns.append(len(X))
        local_ns = np.array(local_ns, dtype=float)
        weights = local_ns / local_ns.sum()
        w_global = np.average(np.stack(local_ws), axis=0, weights=weights)
    return w_global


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


# ---------------------------------------------------------------------
# Differential privacy accounting (RDP -> (epsilon, delta), Gaussian
# mechanism, no subsampling amplification -- a conservative / upper-
# bound estimate of privacy loss, following the composition approach
# of Abadi et al. (2016))
# ---------------------------------------------------------------------

ALPHAS = np.concatenate([np.arange(1.5, 12, 0.5), np.arange(12, 64, 2)])


def rdp_gaussian(alpha, sigma, steps):
    return steps * alpha / (2.0 * sigma ** 2)


def get_epsilon(sigma, steps, delta=1e-5):
    candidates = rdp_gaussian(ALPHAS, sigma, steps) + np.log(1.0 / delta) / (ALPHAS - 1.0)
    return float(candidates.min())


def find_sigma_for_epsilon(target_eps, steps, delta=1e-5, lo=0.1, hi=1000.0, iters=80):
    """Bisection search for the noise multiplier sigma achieving target_eps."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        eps = get_epsilon(mid, steps, delta)
        if eps > target_eps:
            lo = mid   # need more noise
        else:
            hi = mid
    return hi, get_epsilon(hi, steps, delta)


# ---------------------------------------------------------------------
# Run Phase 3: federated learning without DP
# ---------------------------------------------------------------------

ROUNDS = 15
LOCAL_EPOCHS = 3
BATCH_SIZE = 64
LR = 0.5

print("=== Phase 3: Federated Learning (no privacy constraint) ===")
w_central = centralized_train(pooled_train_X, pooled_train_y,
                               epochs=ROUNDS * LOCAL_EPOCHS, batch_size=BATCH_SIZE, lr=LR)
res_central = evaluate(w_central, X_test, y_test)
print("Centralized (logistic regression):", res_central)

w_fedavg = federated_train(institution_data, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, algo="fedavg")
res_fedavg = evaluate(w_fedavg, X_test, y_test)
print("Federated FedAvg (no DP):         ", res_fedavg)

w_fedprox = federated_train(institution_data, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, algo="fedprox", prox_mu=0.1)
res_fedprox = evaluate(w_fedprox, X_test, y_test)
print("Federated FedProx (no DP):        ", res_fedprox)

# ---------------------------------------------------------------------
# Run Phase 4: federated learning WITH differential privacy
# ---------------------------------------------------------------------

print("\n=== Phase 4: Federated Learning + Differential Privacy (DP-SGD) ===")

# Worst-case (largest) institution's local step count, used for a
# conservative federation-wide privacy accounting (see note in Ch. VI)
max_n = max(len(X) for X, _ in institution_data.values())
steps_per_round = LOCAL_EPOCHS * int(np.ceil(max_n / BATCH_SIZE))
total_steps = ROUNDS * steps_per_round
print(f"Total local training steps (worst-case institution): {total_steps}")

targets = [1.0, 3.0, 8.0]
dp_results = []
CLIP_NORM = 1.0

for target_eps in targets:
    sigma, achieved_eps = find_sigma_for_epsilon(target_eps, total_steps)
    w_dp = federated_train(institution_data, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR,
                            algo="fedavg", dp=True, clip_norm=CLIP_NORM, noise_multiplier=sigma)
    res_dp = evaluate(w_dp, X_test, y_test)
    res_dp["epsilon_target"] = target_eps
    res_dp["epsilon_achieved"] = round(achieved_eps, 3)
    res_dp["sigma"] = round(sigma, 3)
    dp_results.append(res_dp)
    print(f"epsilon~{target_eps} (achieved {achieved_eps:.2f}, sigma={sigma:.2f}):", res_dp)

# ---------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------

summary_rows = [
    {"regime": "Centralized (no privacy)", "epsilon": "\u221e (none)", **res_central},
    {"regime": "Federated FedAvg (no DP)", "epsilon": "\u221e (none)", **res_fedavg},
    {"regime": "Federated FedProx (no DP)", "epsilon": "\u221e (none)", **res_fedprox},
]
for r in dp_results:
    summary_rows.append({
        "regime": f"Federated FedAvg + DP-SGD (\u03b5\u2248{r['epsilon_target']:.0f})",
        "epsilon": round(r["epsilon_achieved"], 2),
        "accuracy": r["accuracy"], "precision": r["precision"],
        "recall": r["recall"], "f1": r["f1"],
        "false_positive_rate": r["false_positive_rate"],
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("./results/phase3_4_results.csv", index=False)
print("\n=== Summary ===")
print(summary_df.to_string(index=False))
print("\nSaved: phase3_4_results.csv")
