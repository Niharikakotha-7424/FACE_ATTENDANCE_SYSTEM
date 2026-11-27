
import os
import random
import csv
import shutil

SOURCE_PATH = "dataset/processed_lfw"
OUTPUT_PATH = "dataset/split_lfw"

TRAIN_PATH = os.path.join(OUTPUT_PATH, "train")
TEST_PATH = os.path.join(OUTPUT_PATH, "test")

os.makedirs(TRAIN_PATH, exist_ok=True)
os.makedirs(TEST_PATH, exist_ok=True)

random.seed(42)

train_count = 0
test_count = 0
selected_people = 0
skipped_people = 0

manifest_path = "results/train_test_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["person", "image", "split"])

    for person in sorted(os.listdir(SOURCE_PATH)):
        person_path = os.path.join(SOURCE_PATH, person)

        if not os.path.isdir(person_path):
            continue

        images = sorted([
            name for name in os.listdir(person_path)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        if len(images) < 2:
            skipped_people += 1
            continue

        random.shuffle(images)

        # Keep at least one image in each split
        test_size = max(1, round(len(images) * 0.2))
        test_size = min(test_size, len(images) - 1)

        test_images = images[:test_size]
        train_images = images[test_size:]

        os.makedirs(os.path.join(TRAIN_PATH, person), exist_ok=True)
        os.makedirs(os.path.join(TEST_PATH, person), exist_ok=True)

        for image in train_images:
            shutil.copy2(
                os.path.join(person_path, image),
                os.path.join(TRAIN_PATH, person, image)
            )
            writer.writerow([person, image, "train"])
            train_count += 1

        for image in test_images:
            shutil.copy2(
                os.path.join(person_path, image),
                os.path.join(TEST_PATH, person, image)
            )
            writer.writerow([person, image, "test"])
            test_count += 1

        selected_people += 1

print("\n===== TRAIN TEST SPLIT REPORT =====")
print("Selected People:", selected_people)
print("Skipped People (less than 2 images):", skipped_people)
print("Training Images:", train_count)
print("Testing Images:", test_count)
print("Total Split Images:", train_count + test_count)
print("Split Ratio: Approximately 80:20")
print("Random Seed: 42")
print("Manifest:", manifest_path)
print("\nDataset Split Completed!")
