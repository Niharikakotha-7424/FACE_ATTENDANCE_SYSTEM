
import os
import cv2
import csv

# Original dataset location
INPUT_PATH = "dataset/archive/lfw_funneled"

# Processed dataset location
OUTPUT_PATH = "dataset/processed_lfw"

os.makedirs(OUTPUT_PATH, exist_ok=True)

total_images = 0
processed_images = 0
failed_images = 0

csv_path = "results/dataset_manifest.csv"

os.makedirs("results", exist_ok=True)

with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:

    writer = csv.writer(csvfile)
    writer.writerow(["person_name", "image_name", "image_path"])

    print("Image preprocessing started...\n")

    for person in os.listdir(INPUT_PATH):

        person_path = os.path.join(INPUT_PATH, person)

        if not os.path.isdir(person_path):
            continue

        output_person_path = os.path.join(OUTPUT_PATH, person)
        os.makedirs(output_person_path, exist_ok=True)

        for image_name in os.listdir(person_path):

            if not image_name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            total_images += 1

            image_path = os.path.join(person_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                failed_images += 1
                continue

            # Convert to grayscale
            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

            # Resize image
            resized = cv2.resize(gray, (100, 100))

            output_image_path = os.path.join(
                output_person_path, image_name
            )

            success = cv2.imwrite(
                output_image_path, resized
            )

            if success:
                processed_images += 1

                writer.writerow([
                    person,
                    image_name,
                    output_image_path
                ])
            else:
                failed_images += 1

        if total_images % 1000 == 0:
            print("Images checked:", total_images)

print("\n===== PREPROCESSING REPORT =====")
print("Total Images Found:", total_images)
print("Successfully Processed:", processed_images)
print("Failed Images:", failed_images)
print("Image Size: 100 x 100")
print("Color Format: Grayscale")
print("Output Folder:", OUTPUT_PATH)
print("Manifest File:", csv_path)
print("\nPreprocessing Completed!")
