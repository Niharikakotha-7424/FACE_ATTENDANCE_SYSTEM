
import os

DATASET_PATH = "dataset/archive/lfw_funneled"

if not os.path.exists(DATASET_PATH):
    print("Dataset folder not found!")
else:
    people = []
    total_images = 0

    for person in os.listdir(DATASET_PATH):
        person_path = os.path.join(DATASET_PATH, person)

        if os.path.isdir(person_path):
            images = [
                file for file in os.listdir(person_path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            if images:
                people.append(person)
                total_images += len(images)

    print("\n===== LFW DATASET REPORT =====")
    print("Total People:", len(people))
    print("Total Images:", total_images)

    print("\nFirst 10 People:")
    for person in people[:10]:
        print(person)

    print("\nDataset Verification Completed!")
