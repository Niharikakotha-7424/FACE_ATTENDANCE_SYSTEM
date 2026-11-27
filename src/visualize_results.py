
import os
import pandas as pd
import matplotlib.pyplot as plt

# Load model comparison results
RESULTS_PATH = "results/model_comparison.csv"

if not os.path.exists(RESULTS_PATH):
    raise FileNotFoundError("Model comparison CSV not found!")

df = pd.read_csv(RESULTS_PATH)

# Metrics to visualize
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

# Create output folder
os.makedirs("results/graphs", exist_ok=True)

# Generate individual graphs
for metric in metrics:

    plt.figure(figsize=(8, 5))

    values = df[metric] * 100

    bars = plt.bar(df["Model"], values)

    plt.title(f"Model Comparison - {metric}")
    plt.xlabel("Machine Learning Models")
    plt.ylabel(f"{metric} (%)")

    plt.ylim(0, 100)

    # Display values above bars
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    filename = metric.lower().replace(" ", "_") + ".png"

    plt.savefig(
        os.path.join("results/graphs", filename),
        dpi=300
    )

    plt.close()

print("All performance graphs generated successfully!")

print("Graphs saved inside: results/graphs/")
