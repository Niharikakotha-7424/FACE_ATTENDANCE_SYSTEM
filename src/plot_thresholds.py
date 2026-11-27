
import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "results", "threshold_analysis.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "graphs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

plt.figure(figsize=(10, 6))

plt.plot(
    df["threshold"],
    df["known_acceptance_rate"] * 100,
    marker="o",
    label="Known Acceptance Rate"
)

plt.plot(
    df["threshold"],
    df["unknown_rejection_rate"] * 100,
    marker="s",
    label="Unknown Rejection Rate"
)

plt.plot(
    df["threshold"],
    df["balanced_accuracy"] * 100,
    marker="^",
    label="Balanced Accuracy"
)

best_row = df.loc[df["balanced_accuracy"].idxmax()]

plt.axvline(
    x=best_row["threshold"],
    linestyle="--",
    label=f"Best exploratory threshold: {best_row['threshold']}"
)

plt.xlabel("Threshold")
plt.ylabel("Rate (%)")
plt.title("Unknown Face Rejection - Threshold Analysis")
plt.legend()
plt.grid(True)
plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR, "threshold_analysis.png"
)

plt.savefig(output_path, dpi=300)
plt.close()

print("Threshold graph saved successfully!")
print(output_path)
