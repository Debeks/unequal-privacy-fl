"""
Validation of Synthetic Email-Content Assumptions Against Real Phishing Emails
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

The uploaded mbox file (private-phishing4.mbox, part of the Nazario
phishing corpus) contains real, hand-verified phishing emails only --
no legitimate class. It therefore cannot train or evaluate a classifier
on its own. What it CAN do is answer a different, still valuable
question: were the content/NLP feature assumptions used to generate the
synthetic phishing class (phase1_2_pipeline.py) realistic, compared to
real phishing email text?

This script parses the mbox, extracts simple heuristic versions of the
same content-feature concepts used in the synthetic generator, and
reports real observed rates/means for direct comparison against the
synthetic generator's assumed parameters.
"""

import mailbox
import re
import numpy as np
import pandas as pd
from email.header import decode_header

MBOX_PATH = "./data/private-phishing4.mbox"

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspend", "expire", "confirm your",
    "action required", "within 24 hours", "limited time", "click here",
    "your account will be", "final notice", "restricted", "unauthorized",
]
GENERIC_GREETINGS = [
    "dear customer", "dear user", "dear member", "dear valued", "dear client",
    "dear account holder", "hello,", "dear sir", "dear madam",
]
URL_RE = re.compile(r"https?://[^\s\"'<>]+")
IP_URL_RE = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")


def get_text(msg):
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype in ("text/plain", "text/html"):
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
        return "".join(
            (p.decode(enc or "utf-8", errors="ignore") if isinstance(p, bytes) else p)
            for p, enc in parts
        )
    except Exception:
        return str(s)


import email
from email import policy
from email.parser import BytesParser

def iter_mbox_messages(path):
    """Manually split an mbox file on 'From ' separator lines at the byte
    level (Python's mailbox module chokes on non-ASCII bytes in some
    messages' From_ lines), then parse each chunk leniently."""
    with open(path, "rb") as f:
        buf = []
        for line in f:
            if line.startswith(b"From ") and buf:
                yield BytesParser(policy=policy.compat32).parsebytes(b"".join(buf))
                buf = []
            buf.append(line)
        if buf:
            yield BytesParser(policy=policy.compat32).parsebytes(b"".join(buf))

print("Parsing mbox (this may take a moment for large files)...")
mbox = iter_mbox_messages(MBOX_PATH)

rows = []
n = 0
for msg in mbox:
    n += 1
    from_header = decode_str(msg.get("From", ""))
    subject = decode_str(msg.get("Subject", ""))
    body = get_text(msg)
    full_text = (subject + " " + body).lower()

    urgency_hits = sum(1 for w in URGENCY_WORDS if w in full_text)
    urgency_score = min(1.0, urgency_hits / 4.0)  # normalize similar to synthetic's 0-1 scale

    generic_greeting = int(any(g in full_text for g in GENERIC_GREETINGS))

    urls = URL_RE.findall(body)
    num_links = len(urls)
    has_ip_url = int(bool(IP_URL_RE.search(body)))

    # crude sender-name-mismatch heuristic: does display name mention a
    # brand/org not present in the actual sending domain?
    display_match = re.match(r'"?([^"<]*)"?\s*<([^>]+)>', from_header)
    sender_mismatch = 0
    if display_match:
        display_name, addr = display_match.groups()
        domain = addr.split("@")[-1].lower() if "@" in addr else ""
        dn = display_name.lower()
        brandish = re.findall(r"[a-zA-Z]{4,}", dn)
        if brandish and domain:
            if not any(b in domain for b in brandish):
                sender_mismatch = 1

    rows.append({
        "urgency_score": urgency_score,
        "generic_greeting": generic_greeting,
        "num_links": num_links,
        "has_ip_url": has_ip_url,
        "sender_name_mismatch": sender_mismatch,
    })

    if n % 2000 == 0:
        print(f"  parsed {n} messages...")

real_df = pd.DataFrame(rows)
print(f"\nParsed {len(real_df)} real phishing emails from Nazario corpus.")

comparison = pd.DataFrame({
    "feature": ["urgency_score (mean)", "generic_greeting (rate)", "num_links (mean)",
                "has_ip_url (rate)", "sender_name_mismatch (rate)"],
    "synthetic_phishing_assumption": [0.62, 0.55, 2.6, 0.12, 0.40],
    "real_nazario_observed": [
        round(real_df.urgency_score.mean(), 3),
        round(real_df.generic_greeting.mean(), 3),
        round(real_df.num_links.mean(), 2),
        round(real_df.has_ip_url.mean(), 3),
        round(real_df.sender_name_mismatch.mean(), 3),
    ],
})
print("\n=== Synthetic Assumptions vs. Real Nazario Corpus ===")
print(comparison.to_string(index=False))

real_df.to_csv("./results/real_email_features.csv", index=False)
comparison.to_csv("./results/synthetic_vs_real_comparison.csv", index=False)
print("\nSaved: real_email_features.csv, synthetic_vs_real_comparison.csv")
