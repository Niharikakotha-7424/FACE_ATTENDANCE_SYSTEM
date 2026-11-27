# Real-Time Face Recognition Attendance System

## 1. Project Overview

Real-Time Face Recognition Attendance System is a Python-based face recognition demonstration project that combines Computer Vision, Machine Learning, and a web-based dashboard.

The system uses the Labeled Faces in the Wild (LFW) dataset to perform face recognition experiments and webcam-based candidate prediction.

## 2. Features

- Face detection using OpenCV Haar Cascade.
- Facial image preprocessing.
- HOG feature extraction.
- Face classification using Support Vector Machine (SVM).
- LBPH and HOG + SVM model comparison.
- Experimental unknown-face rejection analysis.
- Real-time webcam candidate prediction.
- Interactive Streamlit dashboard.
- SQLite database for demonstration attendance records.
- Automatic dashboard refresh.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations |
| Pandas | Dataset and result handling |
| Scikit-learn | Machine learning |
| Streamlit | Web dashboard |
| SQLite | Database management |
| Matplotlib | Result visualization |
| HOG | Feature extraction |
| SVM | Candidate classification |
| LBPH | Model comparison |

## 4. Dataset

Dataset: Labeled Faces in the Wild (LFW)

- Total identities: 5,749
- Total images: 13,233
- Successfully processed images: 13,233
- Selected identities for model comparison: 20

The dataset is used for demonstration and experimentation.

## 5. Model Performance

The following results were obtained using the selected 20-identity test subset.

| Metric | LBPH | HOG + SVM |
|---|---:|---:|
| Accuracy | 48.42% | 84.74% |
| Precision | 51.22% | 84.27% |
| Recall | 33.51% | 80.26% |
| F1-Score | 36.31% | 81.82% |
| Training Time | 1.81 sec | 8.95 sec |

HOG + SVM achieved better evaluation scores on this experimental test subset.

## 6. Project Structure



Real-Time-Face-Recognition-Attendance/
│
├── models/
│   ├── hog_svm_model.pkl
│   └── label_mapping.pkl
│
├── results/
│   ├── graphs/
│   ├── model_comparison.csv
│   ├── unknown_validation.csv
│   └── threshold_analysis.csv
│
├── src/
│   ├── webcam_test.py
│   ├── face_detection.py
│   ├── inspect_dataset.py
│   ├── preprocess_dataset.py
│   ├── prepare_dataset.py
│   ├── train_models.py
│   ├── save_final_model.py
│   ├── webcam_recognition.py
│   ├── validate_unknown_faces.py
│   ├── analyze_thresholds.py
│   ├── visualize_results.py
│   └── plot_thresholds.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore


## 7. Installation

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd FACE_ATTENDANCE_SYSTEM
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 8. How to Run

### Run the webcam recognition module

Open the first terminal:

```bash
python src/webcam_recognition.py
```

### Run the Streamlit dashboard

Open a second terminal and activate the virtual environment:

```bash
python -m streamlit run app.py
```

The dashboard displays model performance, unknown-face rejection analysis, live webcam prediction information, and demonstration attendance records.

## 9. Results

The project successfully demonstrates:

- Webcam-based face detection.
- HOG feature extraction and SVM candidate prediction.
- Comparison of two machine learning approaches.
- Experimental unknown-face rejection.
- Live prediction updates in the Streamlit dashboard.
- SQLite demonstration record storage.


## 10. Limitations

- The system predicts candidate identities from a limited set of 20 LFW identities.
- Candidate predictions are not verified identities.
- The webcam user may not belong to the trained identity classes.
- Unknown-face rejection threshold is experimental and requires independent validation.
- The threshold was selected and evaluated on the same validation data.
- LFW dataset images are used for demonstration, not actual college student enrollment.
- Attendance records are manually added demo records and are not real student attendance.
- The system is an educational prototype, not a production-ready attendance solution.


## 11. Future Enhancements

- Improved face recognition reliability.
- Independent threshold validation.
- Consent-based identity enrollment.
- Secure authentication.
- Improved database and reporting features.
- Privacy and fairness evaluation.

## 12. Disclaimer

This project is developed for educational and demonstration purposes only. It does not verify real student identities or provide validated real-world attendance tracking.

## 13. Author

Developed as an academic project using Python, Computer Vision, and Machine Learning.