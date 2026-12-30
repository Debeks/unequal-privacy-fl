"""
Phase 1-2 Pipeline: A Privacy-Preserving Framework for Detecting Phishing
Attacks in U.S. Higher Education

Phase 1: Dataset preparation + non-IID institutional partitioning (Dirichlet)
Phase 2: Centralized baseline models (upper-bound, no privacy constraint)

NOTE ON DATA:
This script generates a SYNTHETIC dataset whose feature distributions
reflect phishing indicators documented in the literature (Chapter II of
the thesis): urgency language and persuasive appeals (Morrow, 2024),
SPF/DKIM/DMARC failure, newly registered domains, and higher-education
lures (financial aid, LMS, job offers, SSO). Experiments on real public
data are in real_data_pipeline.py and ../paper_experiments/.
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
rng = np.random.default_rng(RNG_SEED)

# ---------------------------------------------------------------------
# PHASE 1a: Synthetic dataset generation
# (stands in for real datasets -- see loader stubs at bottom of file)
# ---------------------------------------------------------------------

FEATURE_GROUPS = {
    "content_nlp": ["urgency_score", "persuasion_appeal_count",
                    "spelling_error_rate", "generic_greeting",
                    "sender_name_mismatch"],
    "url_domain": ["num_links", "domain_age_days", "has_ip_url",
                   "redirect_chain_len", "homoglyph_domain"],
    "sender_auth": ["spf_pass", "dkim_pass", "dmarc_pass"],
    "higher_ed_context": ["mentions_financial_aid", "mentions_lms",
                           "mentions_job_offer", "mentions_sso_login"],
}
ALL_FEATURES = sum(FEATURE_GROUPS.values(), [])


def generate_synthetic_dataset(n_samples=8000, phishing_rate=0.35, seed=RNG_SEED):
    """
    Generates a synthetic phishing/legitimate email feature dataset.
    Feature distributions for the phishing class are shifted to reflect
    patterns documented in the literature review (Chapter II):
      - higher urgency/persuasion language, more spelling errors
        (Morrow, 2024; Dine, 2024)
      - younger domains, more redirects, IP-based/homoglyph URLs
      - SPF/DKIM/DMARC authentication failures
      - higher-ed contextual lures: financial aid, LMS, job offers,
        SSO spoofing (Morrow, 2024; Infoblox, 2025)
    """
    g = np.random.default_rng(seed)
    n_phish = int(n_samples * phishing_rate)
    n_legit = n_samples - n_phish

    def block(n, is_phish):
        p = 1 if is_phish else 0
        return pd.DataFrame({
            "urgency_score": np.clip(g.normal(0.62 if p else 0.34, 0.20, n), 0, 1),
            "persuasion_appeal_count": g.poisson(1.9 if p else 0.9, n),
            "spelling_error_rate": np.clip(g.normal(0.035 if p else 0.020, 0.022, n), 0, 1),
            "generic_greeting": g.binomial(1, 0.55 if p else 0.22, n),
            "sender_name_mismatch": g.binomial(1, 0.40 if p else 0.10, n),
            "num_links": g.poisson(2.6 if p else 1.7, n),
            "domain_age_days": np.clip(g.normal(220 if p else 1100, 380 if p else 650, n), 0, None),
            "has_ip_url": g.binomial(1, 0.12 if p else 0.02, n),
            "redirect_chain_len": g.poisson(1.0 if p else 0.35, n),
            "homoglyph_domain": g.binomial(1, 0.16 if p else 0.03, n),
            "spf_pass": g.binomial(1, 0.38 if p else 0.85, n),
            "dkim_pass": g.binomial(1, 0.32 if p else 0.82, n),
            "dmarc_pass": g.binomial(1, 0.28 if p else 0.80, n),
            "mentions_financial_aid": g.binomial(1, 0.15 if p else 0.07, n),
            "mentions_lms": g.binomial(1, 0.20 if p else 0.14, n),
            "mentions_job_offer": g.binomial(1, 0.19 if p else 0.05, n),
            "mentions_sso_login": g.binomial(1, 0.24 if p else 0.10, n),
            "label": p,
        })

    df = pd.concat([block(n_phish, True), block(n_legit, False)], ignore_index=True)

    # Label noise: flip a small fraction of labels to simulate real-world
    # ambiguity/mislabeling and prevent an unrealistically clean separation.
    flip_idx = g.choice(len(df), size=int(0.04 * len(df)), replace=False)
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------
# PHASE 1b: Non-IID institutional partitioning (Dirichlet)
# Simulates heterogeneous U.S. higher-ed institutions per Chapter IV 4.3/4.7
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
    """
    Partitions df across simulated institutions with two sources of
    heterogeneity, both realistic for U.S. higher education:
      1. Size heterogeneity: fixed institutional size shares (large
         research universities hold much more data than small colleges).
      2. Label heterogeneity: a Dirichlet(alpha_label) draw per
         institution skews the local phishing/legitimate ratio, so
         institutions do not see an identical (IID) class balance.
         Lower alpha_label = more skew/heterogeneity.
    """
    g = np.random.default_rng(seed)
    names = [n for n, _ in INSTITUTIONS]
    size_shares = np.array([s for _, s in INSTITUTIONS])
    sizes = (size_shares * len(df)).astype(int)
    sizes[-1] = len(df) - sizes[:-1].sum()  # fix rounding drift

    phish_df = df[df.label == 1].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit_df = df[df.label == 0].sample(frac=1, random_state=seed).reset_index(drop=True)

    # Dirichlet draw controls each institution's *share* of phishing examples
    label_shares = g.dirichlet([alpha_label] * len(names))
    phish_cuts = (np.cumsum(label_shares) * len(phish_df)).astype(int)
    phish_cuts = np.concatenate([[0], phish_cuts])

    partitions = {}
    p_start = 0
    l_start = 0
    for i, name in enumerate(names):
        n_total = sizes[i]
        n_phish = min(phish_cuts[i + 1] - phish_cuts[i], n_total)
        n_phish = max(n_phish, 0)
        n_legit = n_total - n_phish

        p_chunk = phish_df.iloc[p_start:p_start + n_phish]
        l_chunk = legit_df.iloc[l_start:l_start + n_legit]
        p_start += n_phish
        l_start += n_legit

        part = pd.concat([p_chunk, l_chunk], ignore_index=True).sample(frac=1, random_state=seed)
        partitions[name] = part.reset_index(drop=True)

    return partitions


def summarize_partitions(partitions):
    rows = []
    for name, part in partitions.items():
        n = len(part)
        rate = part.label.mean() if n > 0 else 0.0
        rows.append({"institution": name, "n_samples": n, "phishing_rate": round(rate, 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# PHASE 2: Centralized baseline models (upper bound, no privacy constraint)
# Per Chapter IV Section 4.4 / 4.6 -- these are compared against
# federated (Phase 3) and federated+DP (Phase 4) results in later work.
# ---------------------------------------------------------------------

MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RNG_SEED),
    "SVM (RBF)": SVC(kernel="rbf", probability=False, random_state=RNG_SEED),
    "Naive Bayes": GaussianNB(),
}


def run_centralized_baselines(df, seed=RNG_SEED):
    X = df[ALL_FEATURES].values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = []
    for name, model in MODELS.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        results.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
            "false_positive_rate": round(fpr, 4),
        })
    return pd.DataFrame(results), (X_train.shape[0], X_test.shape[0])


# ---------------------------------------------------------------------
# Loader stubs for REAL datasets (use these once you have internet access
# on your own machine; then feed the resulting DataFrame -- with the same
# column names as ALL_FEATURES + 'label' -- into partition_non_iid() and
# run_centralized_baselines() unchanged)
# ---------------------------------------------------------------------

def load_real_dataset_STUB():
    """
    Replace this with real loaders, e.g.:
      - Nazario phishing corpus (mbox) -> parse headers/body -> extract
        the same feature set (urgency_score would need an NLP heuristic
        or a lexicon-based scorer instead of being synthetic)
      - IWSPA-AP shared task data
      - Mendeley phishing/legitimate URL datasets -> gives url_domain
        features directly
    The important part: whatever you load, produce a DataFrame with
    columns == ALL_FEATURES + ['label'] so the rest of this pipeline
    (partitioning, baselines, and later FL/DP code) works unchanged.
    """
    raise NotImplementedError("Plug in real dataset loading here once online.")


# ---------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Phase 1a: Generating dataset ===")
    df = generate_synthetic_dataset()
    print(f"Total samples: {len(df)} | Phishing rate: {df.label.mean():.3f}\n")

    print("=== Phase 1b: Non-IID institutional partitioning ===")
    partitions = partition_non_iid(df, alpha_label=0.4)
    summary = summarize_partitions(partitions)
    print(summary.to_string(index=False))
    print()

    print("=== Phase 2: Centralized baseline models ===")
    results, (n_train, n_test) = run_centralized_baselines(df)
    print(f"Train size: {n_train} | Test size: {n_test}\n")
    print(results.to_string(index=False))

    df.to_csv("./results/synthetic_phishing_dataset.csv", index=False)
    summary.to_csv("./results/institution_partition_summary.csv", index=False)
    results.to_csv("./results/centralized_baseline_results.csv", index=False)
    print("\nSaved: synthetic_phishing_dataset.csv, institution_partition_summary.csv, centralized_baseline_results.csv")
