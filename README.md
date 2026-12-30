# Unequal Privacy: Federated Phishing Detection for U.S. Higher Education

Code for the paper:

> F. Debekeme and A. Kumar, "Unequal Privacy: Institution Size and Differential Privacy Guarantees in Federated Phishing Detection for U.S. Higher Education," submitted to the 6th IEEE International Conference on AI in Cybersecurity (ICAIC 2027).

and for the master's thesis it extends, "A Privacy-Preserving AI Framework for Detecting Phishing Attacks in U.S. Higher Education Institutions" (Mercy University, 2026).

## What the paper shows

Six simulated institutions of very different sizes train a shared phishing detector with federated averaging and DP-SGD (Opacus, RDP accounting per institution).

- Federated training matches centralized accuracy on real data (94.2% vs. 94.4%, p = 0.138).
- With the same noise for everyone, the smallest institution's privacy loss ε is 2.5 to 2.7 times the largest institution's, because smaller datasets get less amplification from subsampling (ε scales roughly as 1/√n).
- Calibrating each institution to the same ε (equal sampling rate or per-institution noise) removes the gap and improves accuracy under strict privacy: 91.4% → 93.6% at ε = 1 and 86.6% → 92.3% at ε = 0.5 (5 seeds).

## Repository layout

| Folder | Contents |
| --- | --- |
| `paper_experiments/` | `real_federated_privacy.py`: the main ICAIC experiment (per-institution ε, three calibration strategies) |
| `figures/` | Scripts that produce the paper's figures (Fig. 1 to Fig. 4) |
| `results/` | CSV results behind the paper's tables and figures (5 seeds, ε = 0.5 to 8) |
| `thesis_experiments/` | Earlier thesis experiments: synthetic pipeline, federated baselines, DP checks, explainability, statistical validation |
| `data/` | Empty; see `data/README.md` for where to download each dataset |

## Setup

```bash
pip3 install -r requirements.txt
```

Then download `dataset_B_05_2020.csv` into `data/` (see `data/README.md`).

## Reproduce the paper

Run everything from the repository root.

```bash
# Main experiment: seeds 1 to 5, worst-case ε in {1, 3, 8} plus a no-DP run
python3 paper_experiments/real_federated_privacy.py 1 2 3 4 5

# Extra privacy levels used in Fig. 4
TARGETS=0.5,2,5 SKIP_NONE=1 TAG=extra_ python3 paper_experiments/real_federated_privacy.py 1 2 3 4 5

# Figures
python3 figures/fig_arch.py      # Fig. 1, federation setup
python3 figures/fig_eps.py       # Fig. 2, ε per institution
python3 figures/fig_curve.py     # Fig. 4, accuracy vs. ε (reads results/)
python3 figures/scaling.py       # Fig. 3 and the ε-ratio sensitivity values (accountant only, no training)
```

The main experiment takes about 10 minutes per seed on a laptop CPU.

## Reproduce the thesis experiments

```bash
python3 thesis_experiments/run_all.py
```

Scripts that need a dataset that is not in `data/` are skipped automatically.

## Notes and limitations

- The federation is simulated by partitioning one public dataset of URL and web page features; it is not email from real universities.
- The feature scaler is fit on pooled data; a real deployment would compute these statistics with secure aggregation.
- See Section VII of the paper for the full list of limitations.

## Citation

```
@inproceedings{debekeme2027unequal,
  title     = {Unequal Privacy: Institution Size and Differential Privacy Guarantees in Federated Phishing Detection for U.S. Higher Education},
  author    = {Debekeme, Favour and Kumar, Avinash},
  booktitle = {Proc. 6th IEEE International Conference on AI in Cybersecurity (ICAIC)},
  year      = {2027},
  note      = {Submitted}
}
```

## License

MIT License. See `LICENSE`.
