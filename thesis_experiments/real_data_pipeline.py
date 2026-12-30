"""
Real-Data Validation Pipeline
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Reruns Phases 2-4 (centralized baselines, federated learning, federated +
differential privacy) on REAL data: the Mendeley "Web Page Phishing
Detection" dataset (Hannousse & Yahiouche, 2021), 11,430 URLs, balanced
5,715 phishing / 5,715 legitimate, 87 real extracted features.

Scope note: this dataset contains URL/domain-type features only (no
email body text, no sender-authentication headers, no higher-education-
context signals), so it validates the URL-detection portion of the
framework (RQ1, RQ2) but cannot by itself validate RQ3 (higher-ed-
specific content features) -- that requires the email corpus handled
separately in validate_email_assumptions.py.

Same institutional partitioning, FedAvg/FedProx, and DP-SGD code as the
synthetic-data pipeline (phase1_2_pipeline.py / phase3_4_pipeline.py),
applied here to real data instead.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)

RNG_SEED = 42

# ---------------------------------------------------------------------
# Load and prepare real data
# ---------------------------------------------------------------------

raw = pd.read_csv("./data/dataset_B_05_2020.csv")
raw["label"] = (raw["status"] == "phishing").astype(int)
FEATURE_COLS = [c for c in raw.columns if c not in ("url", "status", "label")]
df = raw[FEATURE_COLS + ["label"]].copy()

print(f"Loaded real dataset: {len(df)} rows, {len(FEATURE_COLS)} real features")
print(f"Phishing rate: {df.label.mean():.3f}")

# ---------------------------------------------------------------------
# Non-IID institutional partitioning (same method as synthetic pipeline)
# ---------------------------------------------------------------------

INSTITUTIONS = [
    ("Large Research University A", 0.34),
    ("Large Research University B", 0.22),
    ("Mid-Size College C",           0.16),
    ("Mid-Size College D",           0.13),
    ("Small College E",              0.09),
    ("Small College F",              0.06),
]


def partition_non_iid(df, alpha_label=0.4, seed=RNG_SEED):
    g = np.random.default_rng(seed)
    names = [n for n, _ in INSTITUTIONS]
    size_shares = np.array([s for _, s in INSTITUTIONS])
    sizes = (size_shares * len(df)).astype(int)
    sizes[-1] = len(df) - sizes[:-1].sum()

    phish_df = df[df.label == 1].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit_df = df[df.label == 0].sample(frac=1, random_state=seed).reset_index(drop=True)

    label_shares = g.dirichlet([alpha_label] * len(names))
    phish_cuts = (np.cumsum(label_shares) * len(phish_df)).astype(int)
    phish_cuts = np.concatenate([[0], phish_cuts])

    partitions = {}
    p_start, l_start = 0, 0
    for i, name in enumerate(names):
        n_total = sizes[i]
        n_phish = min(max(phish_cuts[i + 1] - phish_cuts[i], 0), n_total)
        n_legit = n_total - n_phish
        p_chunk = phish_df.iloc[p_start:p_start + n_phish]
        l_chunk = legit_df.iloc[l_start:l_start + n_legit]
        p_start += n_phish
        l_start += n_legit
        part = pd.concat([p_chunk, l_chunk], ignore_index=True).sample(frac=1, random_state=seed)
        partitions[name] = part.reset_index(drop=True)
    return partitions


partitions = partition_non_iid(df, alpha_label=0.4)
summary = pd.DataFrame([
    {"institution": name, "n_samples": len(p), "phishing_rate": round(p.label.mean(), 3)}
    for name, p in partitions.items()
])
print("\n=== Real-Data Institutional Partition ===")
print(summary.to_string(index=False))
summary.to_csv("./results/real_institution_partition.csv", index=False)

# ---------------------------------------------------------------------
# Phase 2 equivalent: centralized baselines on REAL data
# ---------------------------------------------------------------------

X = df[FEATURE_COLS].values
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RNG_SEED, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RNG_SEED),
    "SVM (RBF)": SVC(kernel="rbf", random_state=RNG_SEED),
    "Naive Bayes": GaussianNB(),
}

baseline_results = []
for name, model in MODELS.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    baseline_results.append({
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "false_positive_rate": round(fpr, 4),
    })

baseline_df = pd.DataFrame(baseline_results)
print("\n=== Phase 2 (Real Data): Centralized Baselines ===")
print(baseline_df.to_string(index=False))
baseline_df.to_csv("./results/real_centralized_baseline_results.csv", index=False)

# ---------------------------------------------------------------------
# Phase 3-4 equivalent: FedAvg / FedProx / DP-SGD on REAL data
# (logistic regression, same primitives as synthetic phase3_4_pipeline)
# ---------------------------------------------------------------------


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def local_train(w_init, X, y, epochs, batch_size, lr, rng,
                 dp=False, clip_norm=1.0, noise_multiplier=0.0,
                 prox_mu=0.0, w_global=None, l2=1e-4):
    w = w_init.copy()
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            Xb, yb = X[b], y[b]
            preds = sigmoid(Xb @ w)
            per_sample_grad = (preds - yb)[:, None] * Xb
            if dp:
                norms = np.linalg.norm(per_sample_grad, axis=1, keepdims=True)
                scale = np.minimum(1.0, clip_norm / (norms + 1e-12))
                clipped = per_sample_grad * scale
                grad = clipped.mean(axis=0)
                noise = rng.normal(0.0, noise_multiplier * clip_norm / len(Xb), size=grad.shape)
                grad = grad + noise
            else:
                grad = per_sample_grad.mean(axis=0)
            grad = grad + l2 * w
            if prox_mu > 0 and w_global is not None:
                grad = grad + prox_mu * (w - w_global)
            w = w - lr * grad
    return w


def federated_train(institution_data, D, rounds, local_epochs, batch_size, lr,
                     algo="fedavg", dp=False, clip_norm=1.0, noise_multiplier=0.0,
                     prox_mu=0.1, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    w_global = np.zeros(D)
    for _ in range(rounds):
        local_ws, local_ns = [], []
        for name, (Xk, yk) in institution_data.items():
            w_local = local_train(w_global, Xk, yk, local_epochs, batch_size, lr, rng,
                                   dp=dp, clip_norm=clip_norm, noise_multiplier=noise_multiplier,
                                   prox_mu=(prox_mu if algo == "fedprox" else 0.0), w_global=w_global)
            local_ws.append(w_local)
            local_ns.append(len(Xk))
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


def local_split(part_df, scaler, test_frac=0.2, seed=RNG_SEED):
    g = np.random.default_rng(seed)
    idx = g.permutation(len(part_df))
    n_test = int(len(part_df) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr = scaler.transform(part_df.iloc[train_idx][FEATURE_COLS].values)
    ytr = part_df.iloc[train_idx]["label"].values.astype(float)
    Xte = scaler.transform(part_df.iloc[test_idx][FEATURE_COLS].values)
    yte = part_df.iloc[test_idx]["label"].values.astype(float)
    return Xtr, ytr, Xte, yte


fl_scaler = StandardScaler().fit(df[FEATURE_COLS].values)
institution_data = {}
gtx, gty = [], []
for name, part in partitions.items():
    Xtr, ytr, Xte, yte = local_split(part, fl_scaler)
    institution_data[name] = (Xtr, ytr)
    gtx.append(Xte); gty.append(yte)
X_test_fl = np.vstack(gtx)
y_test_fl = np.concatenate(gty)
pooled_X = np.vstack([Xk for Xk, _ in institution_data.values()])
pooled_y = np.concatenate([yk for _, yk in institution_data.values()])
D = X_test_fl.shape[1]

ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 64, 0.5

print("\n=== Phase 3 (Real Data): Federated Learning (no DP) ===")
w_central = centralized_train(pooled_X, pooled_y, epochs=ROUNDS * LOCAL_EPOCHS, batch_size=BATCH_SIZE, lr=LR)
res_central = evaluate(w_central, X_test_fl, y_test_fl)
print("Centralized (LR):", res_central)

w_fedavg = federated_train(institution_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, algo="fedavg")
res_fedavg = evaluate(w_fedavg, X_test_fl, y_test_fl)
print("Federated FedAvg:", res_fedavg)

w_fedprox = federated_train(institution_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, algo="fedprox", prox_mu=0.1)
res_fedprox = evaluate(w_fedprox, X_test_fl, y_test_fl)
print("Federated FedProx:", res_fedprox)

# --- Phase 4: DP-SGD ---
ALPHAS = np.concatenate([np.arange(1.5, 12, 0.5), np.arange(12, 64, 2)])

def rdp_gaussian(alpha, sigma, steps):
    return steps * alpha / (2.0 * sigma ** 2)

def get_epsilon(sigma, steps, delta=1e-5):
    c = rdp_gaussian(ALPHAS, sigma, steps) + np.log(1.0 / delta) / (ALPHAS - 1.0)
    return float(c.min())

def find_sigma_for_epsilon(target_eps, steps, delta=1e-5, lo=0.1, hi=1000.0, iters=80):
    for _ in range(iters):
        mid = (lo + hi) / 2
        if get_epsilon(mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi, get_epsilon(hi, steps, delta)

max_n = max(len(Xk) for Xk, _ in institution_data.values())
steps_per_round = LOCAL_EPOCHS * int(np.ceil(max_n / BATCH_SIZE))
total_steps = ROUNDS * steps_per_round
print(f"\n=== Phase 4 (Real Data): DP-SGD (total steps: {total_steps}) ===")

dp_rows = [
    {"regime": "Centralized (no privacy)", "epsilon": "\u221e (none)", **res_central},
    {"regime": "Federated FedAvg (no DP)", "epsilon": "\u221e (none)", **res_fedavg},
    {"regime": "Federated FedProx (no DP)", "epsilon": "\u221e (none)", **res_fedprox},
]
for target_eps in [1.0, 3.0, 8.0]:
    sigma, achieved = find_sigma_for_epsilon(target_eps, total_steps)
    w_dp = federated_train(institution_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR,
                            algo="fedavg", dp=True, clip_norm=1.0, noise_multiplier=sigma)
    res_dp = evaluate(w_dp, X_test_fl, y_test_fl)
    print(f"epsilon~{target_eps} (achieved {achieved:.2f}):", res_dp)
    dp_rows.append({"regime": f"Federated FedAvg + DP-SGD (\u03b5\u2248{target_eps:.0f})",
                     "epsilon": round(achieved, 2), **res_dp})

real_fl_df = pd.DataFrame(dp_rows)
real_fl_df.to_csv("./results/real_phase3_4_results.csv", index=False)
print("\nSaved: real_institution_partition.csv, real_centralized_baseline_results.csv, real_phase3_4_results.csv")
