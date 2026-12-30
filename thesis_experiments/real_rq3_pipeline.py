"""
Real-Data RQ3 Feature Ablation Study
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Combines two real, independent public sources to build the first fully
real, dual-class, text-based dataset used in this project:
  - Phishing class: Nazario phishing corpus (private-phishing4.mbox)
  - Legitimate class: SpamAssassin "easy_ham" corpus (two batches)

Extracts content/NLP + URL features (the GENERIC feature group) and
higher-education-context keyword features (financial aid, LMS, job
offer, SSO/login) from real email text, then reruns the RQ3 ablation
(full feature set vs. generic-only) from Chapter VII on this real data,
under centralized and federated (FedAvg, no DP) training -- same
protocol as Chapter VII and Chapter VIII.

NOTE: Nazario and SpamAssassin are GENERIC email corpora (not
specifically higher-education-targeted phishing, unlike Morrow's 2024
Cornell Phish Bowl data). Higher-ed keywords are expected to appear
rarely in this corpus. This tests "do these features help on generic
real mail" -- a legitimate but different question from "do they help on
real university-targeted mail," which remains untested (see Chapter
VIII, Section 8.4 -> now further narrowed here).
"""

import glob
import re
import numpy as np
import pandas as pd
from email import policy
from email.parser import BytesParser
from email.header import decode_header
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)

RNG_SEED = 42

# ---------------------------------------------------------------------
# Parsing helpers (shared logic with validate_email_assumptions.py)
# ---------------------------------------------------------------------

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspend", "expire", "confirm your",
    "action required", "within 24 hours", "limited time", "click here",
    "your account will be", "final notice", "restricted", "unauthorized",
]
GENERIC_GREETINGS = [
    "dear customer", "dear user", "dear member", "dear valued", "dear client",
    "dear account holder", "hello,", "dear sir", "dear madam",
]
HIGHER_ED_KEYWORDS = {
    "mentions_financial_aid": ["financial aid", "fafsa", "student loan", "scholarship", "tuition"],
    "mentions_lms": ["blackboard", "canvas", "moodle", "course announcement", "learning management",
                      "your course", "enrolled course"],
    "mentions_job_offer": ["job offer", "employment opportunity", "hiring now", "work study",
                            "part-time position", "research assistant position"],
    "mentions_sso_login": ["single sign-on", "sso login", "verify your account", "login to continue",
                            "confirm your login", "portal login", "student portal"],
}
URL_RE = re.compile(r"https?://[^\s\"'<>]+")
IP_URL_RE = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")


def get_text(msg):
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() in ("text/plain", "text/html"):
                try:
                    payload = part.get_payload(decode=True)
                    if payload:
                        parts.append(payload.decode(errors="ignore"))
                except Exception:
                    pass
    else:
        try:
            payload = msg.get_payload(decode=True)
            if payload:
                parts.append(payload.decode(errors="ignore"))
        except Exception:
            pass
    return "\n".join(parts)


def decode_str(s):
    if not s:
        return ""
    try:
        parts = decode_header(s)
        return "".join((p.decode(enc or "utf-8", errors="ignore") if isinstance(p, bytes) else p)
                        for p, enc in parts)
    except Exception:
        return str(s)


def extract_features(from_header, subject, body, label):
    full_text = (subject + " " + body).lower()

    urgency_hits = sum(1 for w in URGENCY_WORDS if w in full_text)
    urgency_score = min(1.0, urgency_hits / 4.0)
    generic_greeting = int(any(g in full_text for g in GENERIC_GREETINGS))
    persuasion_appeal_count = sum(1 for w in ["limited time", "act now", "only today", "final notice",
                                               "exclusive", "guaranteed"] if w in full_text)

    urls = URL_RE.findall(body)
    num_links = len(urls)
    has_ip_url = int(bool(IP_URL_RE.search(body)))
    redirect_chain_len = max(0, num_links - 1) if num_links > 1 else 0

    display_match = re.match(r'"?([^"<]*)"?\s*<([^>]+)>', from_header)
    sender_mismatch = 0
    if display_match:
        display_name, addr = display_match.groups()
        domain = addr.split("@")[-1].lower() if "@" in addr else ""
        brandish = re.findall(r"[a-zA-Z]{4,}", display_name.lower())
        if brandish and domain and not any(b in domain for b in brandish):
            sender_mismatch = 1

    row = {
        "urgency_score": urgency_score,
        "persuasion_appeal_count": persuasion_appeal_count,
        "generic_greeting": generic_greeting,
        "sender_name_mismatch": sender_mismatch,
        "num_links": num_links,
        "has_ip_url": has_ip_url,
        "redirect_chain_len": redirect_chain_len,
        "label": label,
    }
    for feat, kws in HIGHER_ED_KEYWORDS.items():
        row[feat] = int(any(k in full_text for k in kws))
    return row


def iter_mbox_messages(path):
    with open(path, "rb") as f:
        buf = []
        for line in f:
            if line.startswith(b"From ") and buf:
                yield BytesParser(policy=policy.compat32).parsebytes(b"".join(buf))
                buf = []
            buf.append(line)
        if buf:
            yield BytesParser(policy=policy.compat32).parsebytes(b"".join(buf))


# ---------------------------------------------------------------------
# Build real dual-class dataset
# ---------------------------------------------------------------------

print("Parsing Nazario phishing corpus (label=1)...")
phish_rows = []
for i, msg in enumerate(iter_mbox_messages("./data/private-phishing4.mbox")):
    from_h = decode_str(msg.get("From", ""))
    subj = decode_str(msg.get("Subject", ""))
    body = get_text(msg)
    phish_rows.append(extract_features(from_h, subj, body, label=1))
print(f"  {len(phish_rows)} phishing emails parsed")

print("Parsing SpamAssassin easy_ham corpus (label=0)...")
ham_files = glob.glob("./data/ham_corpus/easy_ham*/*") 
ham_files = [f for f in ham_files if not f.endswith("cmds")]
ham_rows = []
for fp in ham_files:
    try:
        with open(fp, "rb") as f:
            msg = BytesParser(policy=policy.compat32).parse(f)
        from_h = decode_str(msg.get("From", ""))
        subj = decode_str(msg.get("Subject", ""))
        body = get_text(msg)
        ham_rows.append(extract_features(from_h, subj, body, label=0))
    except Exception:
        continue
print(f"  {len(ham_rows)} legitimate emails parsed")

df = pd.DataFrame(phish_rows + ham_rows).sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)
print(f"\nTotal real dual-class dataset: {len(df)} emails, phishing rate = {df.label.mean():.3f}")

df.to_csv("./results/real_email_rq3_dataset.csv", index=False)

# ---------------------------------------------------------------------
# Higher-ed keyword prevalence check (pre-specified check)
# ---------------------------------------------------------------------
he_cols = list(HIGHER_ED_KEYWORDS.keys())
prevalence = df[he_cols].mean()
print("\n=== Higher-Ed Keyword Prevalence in Real Generic Corpus ===")
print(prevalence.to_string())

# ---------------------------------------------------------------------
# RQ3 ablation: full feature set vs. generic-only, centralized + federated
# ---------------------------------------------------------------------

GENERIC_FEATURES = ["urgency_score", "persuasion_appeal_count", "generic_greeting",
                     "sender_name_mismatch", "num_links", "has_ip_url", "redirect_chain_len"]
FULL_FEATURES = GENERIC_FEATURES + he_cols

INSTITUTIONS = [
    ("Large Research University A", 0.34), ("Large Research University B", 0.22),
    ("Mid-Size College C", 0.16), ("Mid-Size College D", 0.13),
    ("Small College E", 0.09), ("Small College F", 0.06),
]


def partition_non_iid(data, alpha_label=0.4, seed=RNG_SEED):
    g = np.random.default_rng(seed)
    names = [n for n, _ in INSTITUTIONS]
    shares = np.array([s for _, s in INSTITUTIONS])
    sizes = (shares * len(data)).astype(int)
    sizes[-1] = len(data) - sizes[:-1].sum()
    phish = data[data.label == 1].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit = data[data.label == 0].sample(frac=1, random_state=seed).reset_index(drop=True)
    label_shares = g.dirichlet([alpha_label] * len(names))
    cuts = np.concatenate([[0], (np.cumsum(label_shares) * len(phish)).astype(int)])
    parts, p0, l0 = {}, 0, 0
    for i, name in enumerate(names):
        n_total = max(sizes[i], 0)
        n_p = min(max(cuts[i + 1] - cuts[i], 0), n_total)
        n_l = n_total - n_p
        n_l = min(n_l, len(legit) - l0)
        chunk = pd.concat([phish.iloc[p0:p0 + n_p], legit.iloc[l0:l0 + n_l]], ignore_index=True)
        p0 += n_p; l0 += n_l
        parts[name] = chunk.sample(frac=1, random_state=seed).reset_index(drop=True)
    return parts


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def centralized_train(X, y, epochs, batch_size, lr, seed=RNG_SEED, l2=1e-4):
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


def federated_train(inst_data, D, rounds, local_epochs, batch_size, lr, seed=RNG_SEED):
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


def evaluate(w, X, y):
    preds = (sigmoid(X @ w) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(accuracy_score(y, preds), 4),
        "precision": round(precision_score(y, preds, zero_division=0), 4),
        "recall": round(recall_score(y, preds, zero_division=0), 4),
        "f1": round(f1_score(y, preds, zero_division=0), 4),
        "false_positive_rate": round(fpr, 4),
    }


def build_splits(feature_list, seed=RNG_SEED):
    scaler = StandardScaler().fit(df[feature_list].values)
    parts = partition_non_iid(df)
    inst_data, tx, ty = {}, [], []
    for name, part in parts.items():
        g = np.random.default_rng(seed)
        idx = g.permutation(len(part))
        n_test = max(1, int(len(part) * 0.2))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        Xtr = scaler.transform(part.iloc[train_idx][feature_list].values)
        ytr = part.iloc[train_idx]["label"].values.astype(float)
        Xte = scaler.transform(part.iloc[test_idx][feature_list].values)
        yte = part.iloc[test_idx]["label"].values.astype(float)
        inst_data[name] = (Xtr, ytr)
        tx.append(Xte); ty.append(yte)
    return inst_data, np.vstack(tx), np.concatenate(ty)


ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR = 15, 3, 32, 0.5
results = []
for label, feats in [("Full (higher-ed-aware)", FULL_FEATURES), ("Generic-only", GENERIC_FEATURES)]:
    inst_data, X_test, y_test = build_splits(feats)
    D = X_test.shape[1]
    pooled_X = np.vstack([X for X, _ in inst_data.values()])
    pooled_y = np.concatenate([y for _, y in inst_data.values()])

    w_c = centralized_train(pooled_X, pooled_y, epochs=ROUNDS * LOCAL_EPOCHS, batch_size=BATCH_SIZE, lr=LR)
    res_c = evaluate(w_c, X_test, y_test)
    res_c.update({"feature_set": label, "regime": "Centralized", "n_features": D})
    results.append(res_c)

    w_f = federated_train(inst_data, D, ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR)
    res_f = evaluate(w_f, X_test, y_test)
    res_f.update({"feature_set": label, "regime": "Federated (no DP)", "n_features": D})
    results.append(res_f)

    print(f"\n{label} ({D} features)")
    print("  Centralized:", res_c)
    print("  Federated:  ", res_f)

results_df = pd.DataFrame(results)[["feature_set", "regime", "n_features", "accuracy",
                                     "precision", "recall", "f1", "false_positive_rate"]]
results_df.to_csv("./results/real_rq3_ablation_results.csv", index=False)
print("\n=== Real-Data RQ3 Ablation Results ===")
print(results_df.to_string(index=False))
print("\nSaved: real_email_rq3_dataset.csv, real_rq3_ablation_results.csv")
