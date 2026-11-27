
import os
import numpy as np
import pandas as pd

# Project root folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "results", "unknown_validation.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "results", "threshold_analysis.csv"
)

# Load existing validation results
df = pd.read_csv(INPUT_PATH)

required_columns = ["actual_status", "max_score"]
missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# Normalize status values
df["actual_status"] = df["actual_status"].astype(str).str.lower()

known = df[df["actual_status"] == "known"]
unknown = df[df["actual_status"] == "unknown"]

if known.empty or unknown.empty:
    raise ValueError("CSV must contain both known and unknown samples.")

rows = []

for threshold in np.arange(-1.0, 1.51, 0.1):
    known_accepted = known["max_score"] >= threshold
    unknown_rejected = unknown["max_score"] < threshold

    known_acceptance = known_accepted.mean()
    unknown_rejection = unknown_rejected.mean()

    balanced_accuracy = (
        known_acceptance + unknown_rejection
    ) / 2

    rows.append({
        "threshold": round(threshold, 2),
        "known_acceptance_rate": round(known_acceptance, 4),
        "unknown_rejection_rate": round(unknown_rejection, 4),
        "balanced_accuracy": round(balanced_accuracy, 4)
    })

results = pd.DataFrame(rows)

results.to_csv(OUTPUT_PATH, index=False)

print("\nTHRESHOLD ANALYSIS")
print("-------------------------")
print(results.to_string(index=False))

print("\nAnalysis saved to:")
print(OUTPUT_PATH)

print("\nNOTE: This is exploratory threshold analysis,")
print("not final independent test performance.")
