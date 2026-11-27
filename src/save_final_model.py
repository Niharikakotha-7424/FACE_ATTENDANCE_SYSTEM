
import os
import cv2
import numpy as np
import pandas as pd
import joblib

from sklearn.svm import LinearSVC

TRAIN_PATH = "dataset/split_lfw/train"
TEST_PATH = "dataset/split_lfw/test"

MODEL_PATH = "models"
IMAGE_SIZE = (100, 100)
MAX_IDENTITIES = 20


def load_images(folder):
    images = []
    labels = []

    for person in sorted(os.listdir(folder)):
        person_path = os.path.join(folder, person)

        if not os.path.isdir(person_path):
            continue

        for filename in sorted(os.listdir(person_path)):
            path = os.path.join(person_path, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if image is not None:
                image = cv2.resize(image, IMAGE_SIZE)
                images.append(image)
                labels.append(person)

    return images, labels


def extract_hog_features(images):
    hog = cv2.HOGDescriptor(
        (100, 100),
        (20, 20),
        (10, 10),
        (10, 10),
        9
    )

    return np.array([
        hog.compute(image).flatten()
        for image in images
    ])


print("Loading dataset...")

X_train_images, y_train_names = load_images(TRAIN_PATH)
X_test_images, y_test_names = load_images(TEST_PATH)

train_counts = pd.Series(y_train_names).value_counts()
test_counts = pd.Series(y_test_names).value_counts()

eligible = [
    person for person in train_counts.index
    if train_counts[person] >= 2
    and test_counts.get(person, 0) >= 1
]

selected_people = sorted(
    eligible,
    key=lambda person: (-train_counts[person], person)
)[:MAX_IDENTITIES]

selected_set = set(selected_people)

train_data = [
    (img, name)
    for img, name in zip(X_train_images, y_train_names)
    if name in selected_set
]

X_train_images = [item[0] for item in train_data]
y_train_names = [item[1] for item in train_data]

label_to_id = {
    name: index
    for index, name in enumerate(selected_people)
}

y_train = np.array([
    label_to_id[name] for name in y_train_names
])

print("Selected identities:", len(selected_people))
print("Training images:", len(X_train_images))

print("Extracting HOG features...")

X_train_hog = extract_hog_features(X_train_images)

print("Training SVM model...")

model = LinearSVC(max_iter=5000, random_state=42)
model.fit(X_train_hog, y_train)

os.makedirs(MODEL_PATH, exist_ok=True)

joblib.dump(
    model,
    os.path.join(MODEL_PATH, "hog_svm_model.pkl")
)

joblib.dump(
    {
        "label_to_id": label_to_id,
        "id_to_label": {
            index: name
            for name, index in label_to_id.items()
        }
    },
    os.path.join(MODEL_PATH, "label_mapping.pkl")
)

print("\nFinal model saved successfully!")
