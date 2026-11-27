
import os
import time
import cv2
import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

TRAIN_PATH = "dataset/split_lfw/train"
TEST_PATH = "dataset/split_lfw/test"

IMAGE_SIZE = (100, 100)
MAX_IDENTITIES = 20


def load_dataset(folder):
    images = []
    labels = []
    label_names = {}

    people = sorted(
        person for person in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, person))
    )

    for person in people:
        person_path = os.path.join(folder, person)

        for filename in sorted(os.listdir(person_path)):
            image_path = os.path.join(person_path, filename)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, IMAGE_SIZE)
            images.append(image)
            labels.append(person)

    return images, labels


# Load training and testing data
print("Loading dataset...")

X_train_images, y_train_names = load_dataset(TRAIN_PATH)
X_test_images, y_test_names = load_dataset(TEST_PATH)

# Select the same 20 identities for both models
train_counts = pd.Series(y_train_names).value_counts()
test_counts = pd.Series(y_test_names).value_counts()

eligible = [
    person for person in train_counts.index
    if train_counts[person] >= 2 and test_counts.get(person, 0) >= 1
]

selected_people = sorted(
    eligible,
    key=lambda person: (-train_counts[person], person)
)[:MAX_IDENTITIES]

if len(selected_people) < 2:
    raise ValueError("Not enough eligible identities for comparison.")

selected_set = set(selected_people)

train_data = [
    (image, label)
    for image, label in zip(X_train_images, y_train_names)
    if label in selected_set
]

test_data = [
    (image, label)
    for image, label in zip(X_test_images, y_test_names)
    if label in selected_set
]

X_train = [item[0] for item in train_data]
y_train = [item[1] for item in train_data]

X_test = [item[0] for item in test_data]
y_test = [item[1] for item in test_data]

# Convert identity names into numeric labels
label_to_id = {
    name: index
    for index, name in enumerate(selected_people)
}

y_train_ids = np.array([label_to_id[name] for name in y_train])
y_test_ids = np.array([label_to_id[name] for name in y_test])

print("Selected identities:", len(selected_people))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))


def calculate_metrics(model_name, y_true, y_pred, training_time):
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Training Time (seconds)": training_time
    }


results = []

# MODEL 1: LBPH
print("\nTraining LBPH model...")

lbph = cv2.face.LBPHFaceRecognizer_create()

start = time.time()
lbph.train(
    X_train,
    y_train_ids.astype(np.int32)
)
lbph_training_time = time.time() - start

lbph_predictions = []

for image in X_test:
    predicted_id, confidence = lbph.predict(image)
    lbph_predictions.append(predicted_id)

results.append(
    calculate_metrics(
        "LBPH",
        y_test_ids,
        lbph_predictions,
        lbph_training_time
    )
)

# MODEL 2: HOG + Linear SVM
print("\nTraining HOG + Linear SVM model...")


def extract_hog_features(images):
    hog = cv2.HOGDescriptor(
        (100, 100),
        (20, 20),
        (10, 10),
        (10, 10),
        9
    )

    features = []

    for image in images:
        feature = hog.compute(image)
        features.append(feature.flatten())

    return np.array(features)


X_train_hog = extract_hog_features(X_train)
X_test_hog = extract_hog_features(X_test)

svm = LinearSVC(max_iter=5000, random_state=42)

start = time.time()
svm.fit(X_train_hog, y_train_ids)
svm_training_time = time.time() - start

svm_predictions = svm.predict(X_test_hog)

results.append(
    calculate_metrics(
        "HOG + Linear SVM",
        y_test_ids,
        svm_predictions,
        svm_training_time
    )
)

# Save comparison results
os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON RESULTS")
print(results_df.to_string(index=False))

print("\nResults saved to results/model_comparison.csv")
