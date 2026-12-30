"""
Real-Data Federated DP with Per-Institution Accounting, and a Mitigation
for Privacy Heterogeneity (ICAIC paper, Section V)

Data: Mendeley "Web Page Phishing Detection" (Hannousse & Yahiouche, 2021),
11,430 URLs, 87 features, partitioned across six simulated institutions with
the same size shares and Dirichlet(0.4) label skew used in the thesis.

Model: one-hidden-layer MLP, FedAvg, 15 rounds x 3 local epochs (45 local
epochs per institution). DP-SGD via Opacus with Poisson sampling and an RDP
accountant per institution (delta = 1e-5).

For each worst-case privacy target T (the largest epsilon any institution may
end up with), three strategies are compared:

  uniform     : every institution uses batch 64 and the SAME noise multiplier,
                chosen so the most exposed (smallest) institution lands at T.
                This is the standard setup; larger institutions end up with
                a smaller epsilon than T.
  equal_noise : batch 64 everywhere, but each institution gets its OWN noise
                multiplier calibrated so its epsilon equals T.
  equal_rate  : each institution uses the SAME sampling rate q (batch size
                proportional to its data size), so all institutions take the
                same number of steps with the same q, and one shared noise
                multiplier gives every institution epsilon = T.

A no-DP federated run is the accuracy reference.
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

DELTA = 1e-5
ROUNDS, LOCAL_EPOCHS = 15, 3
TOTAL_EPOCHS = ROUNDS * LOCAL_EPOCHS
BATCH = 64
LR = 0.1
CLIP = 1.0
import os
TARGETS = [float(t) for t in os.environ.get("TARGETS", "1,3,8").split(",")]
SEEDS = [int(s) for s in sys.argv[1:]] or [1, 2, 3]

INSTITUTIONS = [
    ("Large Research University A", 0.34), ("Large Research University B", 0.22),
    ("Mid-Size College C", 0.16), ("Mid-Size College D", 0.13),
    ("Small College E", 0.09), ("Small College F", 0.06),
]
SHORT = {"Large Research University A": "Large A", "Large Research University B": "Large B",
         "Mid-Size College C": "Mid C", "Mid-Size College D": "Mid D",
         "Small College E": "Small E", "Small College F": "Small F"}

raw = pd.read_csv("./data/dataset_B_05_2020.csv")
raw["label"] = (raw["status"] == "phishing").astype(int)
FEATURES = [c for c in raw.columns if c not in ("url", "status", "label")]
DF = raw[FEATURES + ["label"]].copy()


def partition_non_iid(df, alpha_label=0.4, seed=42):
    """Fixed size shares per institution; each institution's phishing rate is
    drawn from Beta(alpha, alpha) (strong label skew). Pools are sampled without
    replacement and topped up from the other class if one runs out, so every
    institution always gets exactly its intended size."""
    g = np.random.default_rng(seed)
    names = [n for n, _ in INSTITUTIONS]
    shares = np.array([s for _, s in INSTITUTIONS])
    sizes = (shares * len(df)).astype(int)
    sizes[-1] = len(df) - sizes[:-1].sum()
    phish = df[df.label == 1].sample(frac=1, random_state=seed).reset_index(drop=True)
    legit = df[df.label == 0].sample(frac=1, random_state=seed).reset_index(drop=True)
    rates = g.beta(alpha_label, alpha_label, size=len(names))
    parts, p0, l0 = {}, 0, 0
    for i, name in enumerate(names):
        want_p = int(round(rates[i] * sizes[i]))
        n_p = min(want_p, len(phish) - p0)
        n_l = sizes[i] - n_p
        if n_l > len(legit) - l0:
            n_l = len(legit) - l0
            n_p = sizes[i] - n_l
        chunk = pd.concat([phish.iloc[p0:p0 + n_p], legit.iloc[l0:l0 + n_l]], ignore_index=True)
        p0 += n_p; l0 += n_l
        parts[name] = chunk.sample(frac=1, random_state=seed).reset_index(drop=True)
    return parts


class MLP(nn.Module):
    def __init__(self, d, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def flat(m):
    return torch.cat([p.data.flatten() for p in m.parameters()])


def set_flat(m, v):
    i = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(v[i:i + n].view_as(p)); i += n


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return (torch.sigmoid(model(torch.tensor(X)).squeeze(-1)).numpy() >= 0.5).astype(int)


def prepare(seed):
    parts = partition_non_iid(DF, seed=seed)
    scaler = StandardScaler().fit(DF[FEATURES].values)
    data = {}
    for name, part in parts.items():
        idx = np.random.default_rng(seed).permutation(len(part))
        n_te = max(1, int(len(part) * 0.2))
        te, tr = idx[:n_te], idx[n_te:]
        data[name] = dict(
            Xtr=scaler.transform(part.iloc[tr][FEATURES].values).astype(np.float32),
            ytr=part.iloc[tr]["label"].values.astype(np.float32),
            Xte=scaler.transform(part.iloc[te][FEATURES].values).astype(np.float32),
            yte=part.iloc[te]["label"].values.astype(int),
        )
    return data


def plan(data, strategy, target):
    """Return {institution: (batch_size, noise_multiplier)}."""
    n = {k: len(v["Xtr"]) for k, v in data.items()}
    if strategy == "none":
        return {k: (BATCH, None) for k in n}
    if strategy == "uniform":
        smallest = min(n, key=n.get)
        sigma = get_noise_multiplier(target_epsilon=target, target_delta=DELTA,
                                     sample_rate=BATCH / n[smallest], epochs=TOTAL_EPOCHS,
                                     accountant="rdp")
        return {k: (BATCH, sigma) for k in n}
    if strategy == "equal_noise":
        return {k: (BATCH, get_noise_multiplier(target_epsilon=target, target_delta=DELTA,
                                                sample_rate=BATCH / n[k], epochs=TOTAL_EPOCHS,
                                                accountant="rdp")) for k in n}
    if strategy == "equal_rate":
        q = BATCH / np.median(list(n.values()))
        sigma = get_noise_multiplier(target_epsilon=target, target_delta=DELTA,
                                     sample_rate=q, epochs=TOTAL_EPOCHS, accountant="rdp")
        return {k: (max(8, int(round(q * n[k]))), sigma) for k in n}
    raise ValueError(strategy)


def run(data, strategy, target, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    d_in = len(FEATURES)
    crit = nn.BCEWithLogitsLoss()
    setup = {}
    for name, (bs, sigma) in plan(data, strategy, target).items():
        D = data[name]
        model = MLP(d_in)
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        loader = DataLoader(TensorDataset(torch.tensor(D["Xtr"]), torch.tensor(D["ytr"])),
                            batch_size=min(bs, len(D["Xtr"])), shuffle=True)
        engine = None
        if sigma is not None:
            engine = PrivacyEngine(accountant="rdp")
            model, opt, loader = engine.make_private(module=model, optimizer=opt, data_loader=loader,
                                                     noise_multiplier=sigma, max_grad_norm=CLIP)
        setup[name] = dict(model=model, opt=opt, loader=loader, engine=engine,
                           n=len(D["Xtr"]), bs=bs, sigma=sigma)

    g = flat(MLP(d_in))
    for _ in range(ROUNDS):
        flats, ns = [], []
        for s in setup.values():
            m = s["model"]
            set_flat(m._module if hasattr(m, "_module") else m, g)
            m.train()
            for _ in range(LOCAL_EPOCHS):
                for xb, yb in s["loader"]:
                    if len(xb) == 0:
                        continue
                    s["opt"].zero_grad()
                    crit(m(xb).squeeze(-1), yb).backward()
                    s["opt"].step()
            flats.append(flat(m)); ns.append(s["n"])
        w = np.array(ns, float) / sum(ns)
        g = sum(wi * f for wi, f in zip(w, flats))

    final = MLP(d_in); set_flat(final, g)
    Xte = np.vstack([data[k]["Xte"] for k in data]); yte = np.concatenate([data[k]["yte"] for k in data])
    pred = predict(final, Xte)
    rows = []
    for name, s in setup.items():
        eps = s["engine"].get_epsilon(delta=DELTA) if s["engine"] else float("inf")
        local_acc = accuracy_score(data[name]["yte"], predict(final, data[name]["Xte"]))
        rows.append(dict(seed=seed, strategy=strategy, target_eps=target, institution=SHORT[name],
                         n_train=s["n"], batch=s["bs"], sigma=s["sigma"], epsilon=eps,
                         local_acc=local_acc))
    overall = dict(seed=seed, strategy=strategy, target_eps=target,
                   accuracy=accuracy_score(yte, pred), f1=f1_score(yte, pred),
                   max_eps=max(r["epsilon"] for r in rows), min_eps=min(r["epsilon"] for r in rows))
    return overall, rows


if __name__ == "__main__":
    overall_rows, inst_rows = [], []
    for seed in SEEDS:
        data = prepare(seed)
        jobs = ([] if os.environ.get("SKIP_NONE") else [("none", None)]) + [(s, t) for t in TARGETS for s in ("uniform", "equal_noise", "equal_rate")]
        for strategy, target in jobs:
            t0 = time.time()
            o, r = run(data, strategy, target, seed)
            overall_rows.append(o); inst_rows.extend(r)
            print(f"seed={seed} {strategy:11s} T={target}  acc={o['accuracy']:.4f}  "
                  f"eps range={o['min_eps']:.2f}-{o['max_eps']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(overall_rows).to_csv(f"./results/real_fed_privacy_overall_{os.environ.get('TAG','')}{'_'.join(map(str, SEEDS))}.csv", index=False)
        pd.DataFrame(inst_rows).to_csv(f"./results/real_fed_privacy_institutions_{os.environ.get('TAG','')}{'_'.join(map(str, SEEDS))}.csv", index=False)
    print("done")
