
import cv2
import joblib
import numpy as np
import json

MODEL_PATH = "models/hog_svm_model.pkl"
LABEL_PATH = "models/label_mapping.pkl"

IMAGE_SIZE = (100, 100)

# Exploratory threshold only - not validated for real attendance
UNKNOWN_THRESHOLD = 0.0

print("Loading trained model...")

model = joblib.load(MODEL_PATH)
label_data = joblib.load(LABEL_PATH)

id_to_label = label_data["id_to_label"]

hog = cv2.HOGDescriptor(
    (100, 100),
    (20, 20),
    (10, 10),
    (10, 10),
    9
)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded.")

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Webcam started. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read webcam frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, IMAGE_SIZE)

        features = hog.compute(face).reshape(1, -1)

        prediction = int(model.predict(features)[0])

        scores = model.decision_function(features)
        score = float(np.max(scores))

        if score >= UNKNOWN_THRESHOLD:
            name = id_to_label[prediction]
            label = f"Candidate: {name} | Score: {score:.2f}"
            box_color = (0, 255, 0)
        else:
            label = f"Unknown Person | Score: {score:.2f}"
            box_color = (0, 0, 255)
        prediction_data = {
            "name": name if score >= UNKNOWN_THRESHOLD else "Unknown Person",
            "score": round(score, 3),
            "status": "Unverified Demo Prediction" if score >= UNKNOWN_THRESHOLD else "Unknown",
        }

        with open("results/latest_prediction.json", "w") as file:
            json.dump(prediction_data, file)
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            box_color,
            2
        )

        cv2.putText(
            frame,
            label,
            (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2
        )

    cv2.imshow("Experimental Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Webcam recognition stopped.")
