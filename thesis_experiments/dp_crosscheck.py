"""
Independent Differential-Privacy Accounting Cross-Check
A Privacy-Preserving Framework for Detecting Phishing Attacks in U.S.
Higher Education

Directly addresses advisor feedback point 3: the DP methodology needs
stronger validation than being listed as future work. This script
implements a SECOND, independent privacy accountant -- the analytic
Gaussian mechanism bound (Balle & Wang, 2018) -- and cross-checks it
against the Renyi-DP (RDP) accountant used in Chapter VI, for every
(sigma, steps) operating point used in the thesis's experiments.

If two independently-derived accounting methods agree (or the analytic
bound is at least as strict, which is the expected/correct direction
since it is a tighter, non-asymptotic bound), that is real, reproducible
evidence the reported epsilon values are not simply an artifact of one
accountant's implementation.
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.optimize import brentq

DELTA = 1e-5

ALPHAS = np.concatenate([np.arange(1.5, 12, 0.5), np.arange(12, 64, 2)])

def rdp_gaussian(alpha, sigma, steps):
    return steps * alpha / (2.0 * sigma ** 2)

def get_epsilon_rdp(sigma, steps, delta=DELTA):
    candidates = rdp_gaussian(ALPHAS, sigma, steps) + np.log(1.0 / delta) / (ALPHAS - 1.0)
    return float(candidates.min())

def _delta_given_eps(eps, sigma, steps):
    Phi = scipy_stats.norm.cdf
    s = np.sqrt(steps) / sigma
    a = s / 2 - eps / s
    b = -s / 2 - eps / s
    return Phi(a) - np.exp(eps) * Phi(b)

def get_epsilon_analytic(sigma, steps, delta=DELTA):
    lo, hi = 1e-4, 500.0
    if _delta_given_eps(hi, sigma, steps) > delta:
        return float("inf")
    try:
        eps = brentq(lambda e: _delta_given_eps(e, sigma, steps) - delta, lo, hi, xtol=1e-6)
    except ValueError:
        return float("inf")
    return float(eps)

OPERATING_POINTS = [
    {"target_eps": 1.0, "sigma": 187.7, "steps": 1530},
    {"target_eps": 3.0, "sigma": 62.6, "steps": 1530},
    {"target_eps": 8.0, "sigma": 27.03, "steps": 1530},
]

print("=== Cross-Checking DP Accounting: RDP vs. Analytic Gaussian Mechanism ===")
print(f"{'Target eps':>10} | {'sigma':>8} | {'steps':>6} | {'RDP eps':>10} | {'Analytic eps':>13} | {'Agreement':>10}")
rows = []
for op in OPERATING_POINTS:
    eps_rdp = get_epsilon_rdp(op["sigma"], op["steps"])
    eps_analytic = get_epsilon_analytic(op["sigma"], op["steps"])
    ratio = eps_analytic / eps_rdp if eps_rdp > 0 else float("nan")
    agree = "within 25%" if 0.75 <= ratio <= 1.25 else f"ratio={ratio:.2f}"
    print(f"{op['target_eps']:>10.1f} | {op['sigma']:>8.2f} | {op['steps']:>6} | {eps_rdp:>10.3f} | {eps_analytic:>13.3f} | {agree:>10}")
    rows.append({
        "target_epsilon": op["target_eps"], "sigma": op["sigma"], "steps": op["steps"],
        "epsilon_rdp_accountant": round(eps_rdp, 3),
        "epsilon_analytic_gaussian": round(eps_analytic, 3),
        "ratio_analytic_over_rdp": round(ratio, 3),
    })

pd.DataFrame(rows).to_csv("./results/dp_accountant_crosscheck.csv", index=False)
print("\nSaved: dp_accountant_crosscheck.csv")
