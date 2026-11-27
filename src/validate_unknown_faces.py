
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "hog_svm_model.pkl")
LABEL_PATH = os.path.join(BASE_DIR, "models", "label_mapping.pkl")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "split_lfw", "test")
OUTPUT_PATH = os.path.join(BASE_DIR, "results", "unknown_validation.csv")

# Load model and label mapping
print("Loading saved model...")
model = joblib.load(MODEL_PATH)
label_mapping = joblib.load(LABEL_PATH)

# Reverse label mapping
# Reverse label mapping
reverse_mapping = label_mapping["id_to_label"]

# HOG descriptor
hog = cv2.HOGDescriptor(
    (100, 100),
    (20, 20),
    (10, 10),
    (10, 10),
    9
)

print("Loading test dataset...")

known_people = set(reverse_mapping.values())

known_samples = []
unknown_by_person = defaultdict(list)

# Read test images
for person in sorted(os.listdir(TEST_DIR)):
    person_path = os.path.join(TEST_DIR, person)

    if not os.path.isdir(person_path):
        continue

    for filename in sorted(os.listdir(person_path)):
        image_path = os.path.join(person_path, filename)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (100, 100))

        if person in known_people:
            known_samples.append((person, image_path, image))
        else:
            unknown_by_person[person].append((image_path, image))

# Select a balanced unknown sample:
# Up to 5 images from each unknown identity.
unknown_samples = []

for person in sorted(unknown_by_person):
    selected = unknown_by_person[person][:5]
    unknown_samples.extend(
        [(person, path, image) for path, image in selected]
    )

    if len(unknown_samples) >= 200:
        break

unknown_samples = unknown_samples[:200]

print("Extracting HOG features...")

records = []
features = []
actual_labels = []

all_samples = [
    (person, path, image, "Known")
    for person, path, image in known_samples
] + [
    (person, path, image, "Unknown")
    for person, path, image in unknown_samples
]

for person, path, image, actual_status in all_samples:
    feature = hog.compute(image).flatten()
    features.append(feature)
    actual_labels.append(actual_status)

    records.append({
        "actual_person": person,
        "image_path": path,
        "actual_status": actual_status
    })

if not features:
    raise ValueError("No test images found. Check the test dataset folder.")

print("Calculating predictions and decision scores...")

features = np.array(features)
predictions = model.predict(features)
decision_scores = model.decision_function(features)

if decision_scores.ndim == 1:
    decision_scores = np.column_stack(
        [-decision_scores, decision_scores]
    )

for index, record in enumerate(records):
    scores = decision_scores[index]

    top_indices = np.argsort(scores)[::-1]

    predicted_label = int(predictions[index])
    predicted_person = reverse_mapping.get(
        predicted_label, "Unknown"
    )

    max_score = float(scores[top_indices[0]])

    second_score = (
        float(scores[top_indices[1]])
        if len(top_indices) > 1 else float("nan")
    )

    margin = max_score - second_score

    record["predicted_person"] = predicted_person
    record["max_score"] = max_score
    record["second_score"] = second_score
    record["score_margin"] = margin

# Save results
df = pd.DataFrame(records)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# Explore different rejection thresholds
threshold_results = []

for threshold in np.arange(-1.0, 1.51, 0.1):
    predicted_status = np.where(
        df["max_score"] >= threshold,
        "Known",
        "Unknown"
    )

    actual_status = df["actual_status"].values

    known_mask = actual_status == "Known"
    unknown_mask = actual_status == "Unknown"

    known_accept_rate = np.mean(
        predicted_status[known_mask] == "Known"
    )

    unknown_rejection_rate = np.mean(
        predicted_status[unknown_mask] == "Unknown"
    )

    balanced_accuracy = (
        known_accept_rate + unknown_rejection_rate
    ) / 2

    accepted_known = (
        (predicted_status == "Known") & known_mask
    )

    if accepted_known.sum() > 0:
        identity_accuracy = np.mean(
            df.loc[accepted_known, "actual_person"].values
            == df.loc[accepted_known, "predicted_person"].values
        )
    else:
        identity_accuracy = 0.0

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "known_accept_rate": known_accept_rate,
        "unknown_rejection_rate": unknown_rejection_rate,
        "balanced_accuracy": balanced_accuracy,
        "identity_accuracy_among_accepted": identity_accuracy
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_output = os.path.join(
    BASE_DIR, "results", "threshold_analysis.csv"
)

threshold_df.to_csv(threshold_output, index=False)

print("\nTHRESHOLD ANALYSIS")
print(threshold_df.to_string(index=False))

print("\nThreshold analysis saved to:")
print(threshold_output)


print("\nVALIDATION SUMMARY")
print("-------------------------")
print("Known test images:", len(known_samples))
print("Unknown test images:", len(unknown_samples))
print("Total images:", len(df))

print("\nScore summary by actual status:")
print(
    df.groupby("actual_status")["max_score"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nValidation CSV saved to:")
print(OUTPUT_PATH)

print("\nNOTE:")
print("No unknown rejection threshold has been selected yet.")
print("Review score distributions before choosing a threshold.")
