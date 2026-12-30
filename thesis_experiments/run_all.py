"""Run every thesis script in order. Usage (from the repository root): python3 thesis_experiments/run_all.py"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)  # data/ and results/ live at the repository root
os.makedirs("results", exist_ok=True)

# Scripts that only use generated (synthetic) data or data embedded in the code
CORE = [
    "phase1_2_pipeline.py", "phase3_4_pipeline.py", "phase5_pipeline.py",
    "make_charts.py", "dp_crosscheck.py", "explainability_demo.py",
    "federated_mlp.py", "full_federated_opacus.py",
    "hyperparameter_sensitivity.py", "multiseed_mlp_privacy.py",
]
# Scripts that need public datasets placed in ./data/
NEEDS_DATA = {
    "real_data_pipeline.py": "data/dataset_B_05_2020.csv",
    "statistical_validation.py": "data/dataset_B_05_2020.csv",
    "opacus_validation.py": "data/dataset_B_05_2020.csv",
    "validate_email_assumptions.py": "data/private-phishing4.mbox",
    "real_rq3_pipeline.py": "data/private-phishing4.mbox",
}

status = []
for script in CORE + list(NEEDS_DATA):
    need = NEEDS_DATA.get(script)
    if need and not os.path.exists(need):
        print(f"\n--- SKIP {script} (missing {need})")
        status.append((script, "skipped"))
        continue
    print(f"\n{'=' * 60}\n>>> {script}\n{'=' * 60}", flush=True)
    t = time.time()
    rc = subprocess.call([sys.executable, os.path.join(HERE, script)])
    status.append((script, "OK" if rc == 0 else f"FAILED ({rc})", f"{time.time() - t:.0f}s"))

print("\n\nSUMMARY")
for row in status:
    print("  " + "  ".join(row))
print("\nOutputs are in the results/ folder.")
