"""
Explainability Demonstration (Layer 4 / RQ4 \u2014 technical mechanism only)
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

SCOPE NOTE (important): RQ4 as written in Chapter III asks whether
explainable, higher-education-contextualized feedback improves *user
trust and reporting behavior* compared to standard warnings. That is a
human-subjects question requiring a real user study (e.g., a student
survey, likely needing IRB approval) -- it is not something that can be
honestly answered with synthetic data or fabricated survey responses.

This script instead demonstrates the *technical mechanism* Layer 4
depends on (Chapter IV, Section 4.2.4): translating a model's decision
into a human-readable explanation. It uses the centralized logistic
regression model's coefficients (from Phase 3) to compute a linear
feature attribution (contribution = coefficient x standardized feature
value) for individual test examples -- an interpretable-by-construction
approach for a linear model, in the same spirit as SHAP for linear
models. This is a necessary but not sufficient step toward RQ4; the
human-subjects evaluation remains future work (see Chapter VIII).
"""

import numpy as np
import pandas as pd

from phase1_2_pipeline import generate_synthetic_dataset, partition_non_iid, ALL_FEATURES, RNG_SEED
from phase3_4_pipeline import scaler, centralized_train, sigmoid, pooled_train_X, pooled_train_y, X_test, y_test

FEATURE_LABELS = {
    "urgency_score": "urgent language",
    "persuasion_appeal_count": "persuasive appeals (authority/scarcity)",
    "spelling_error_rate": "spelling/grammar errors",
    "generic_greeting": "generic greeting (no personalization)",
    "sender_name_mismatch": "sender name doesn't match sending address",
    "num_links": "number of links in the message",
    "domain_age_days": "age of the linked domain",
    "has_ip_url": "link uses a raw IP address",
    "redirect_chain_len": "link redirect chain length",
    "homoglyph_domain": "look-alike (homoglyph) domain",
    "spf_pass": "SPF authentication result",
    "dkim_pass": "DKIM authentication result",
    "dmarc_pass": "DMARC authentication result",
    "mentions_financial_aid": "mentions financial aid",
    "mentions_lms": "mentions LMS/coursework",
    "mentions_job_offer": "mentions a job offer",
    "mentions_sso_login": "mentions SSO/login confirmation",
}

ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 64, 0.5
w = centralized_train(pooled_train_X, pooled_train_y, epochs=ROUNDS * LOCAL_EPOCHS,
                       batch_size=BATCH_SIZE, lr=LR)

probs = sigmoid(X_test @ w)
preds = (probs >= 0.5).astype(int)

# Pick representative examples: a confident true positive (correctly
# flagged phishing), a confident true negative (correctly cleared
# legitimate email), and a false positive (to show a limitation).
tp_idx = np.where((preds == 1) & (y_test == 1))[0]
tn_idx = np.where((preds == 0) & (y_test == 0))[0]
fp_idx = np.where((preds == 1) & (y_test == 0))[0]

examples = []
for label, idx_pool in [("Correctly flagged phishing", tp_idx),
                         ("Correctly cleared legitimate email", tn_idx),
                         ("False positive (legitimate flagged as phishing)", fp_idx)]:
    i = idx_pool[np.argmax(np.abs(probs[idx_pool] - 0.5))]  # most confident example of this type
    contributions = w * X_test[i]  # linear attribution: coef x standardized feature value
    top_idx = np.argsort(-np.abs(contributions))[:4]
    top_feats = [(ALL_FEATURES[j], round(float(contributions[j]), 3)) for j in top_idx]
    examples.append({
        "case": label,
        "model_probability_phishing": round(float(probs[i]), 3),
        "top_contributing_features": [
            f"{FEATURE_LABELS[f]} ({'raises' if c > 0 else 'lowers'} phishing likelihood)"
            for f, c in top_feats
        ],
    })

for ex in examples:
    print(f"\n{ex['case']} (model score: {ex['model_probability_phishing']})")
    for line in ex["top_contributing_features"]:
        print(f"  - {line}")

pd.DataFrame(examples).to_json("./results/explainability_examples.json", orient="records", indent=2)
print("\nSaved: explainability_examples.json")
