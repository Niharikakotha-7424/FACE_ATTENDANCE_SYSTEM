
import streamlit as st
import sqlite3
import pandas as pd
import pickle
from datetime import datetime
import json

from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Demo Attendance", layout="wide")

DB_PATH = "attendance.db"
MODEL_PATH = "models/label_mapping.pkl"


def create_database():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_name TEXT,
            attendance_date TEXT,
            attendance_time TEXT,
            status TEXT
        )
    """)
    conn.commit()
    conn.close()


def get_names():
    with open(MODEL_PATH, "rb") as file:
        mapping = pickle.load(file)
    return sorted(mapping["id_to_label"].values())


def add_record(name):
    now = datetime.now()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO attendance (person_name, attendance_date, attendance_time, status) VALUES (?, ?, ?, ?)",
        (
            name,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            "DEMO ONLY"
        )
    )
    conn.commit()
    conn.close()


create_database()

st.title("Face Recognition Attendance System")
st.info("DEMO ONLY — LFW dataset identities are not verified students.")

st.subheader("Add Demo Attendance")

names = get_names()
selected_name = st.selectbox("Select an LFW identity", names)

if st.button("Add Demo Record"):
    add_record(selected_name)
    st.success("Demo record added!")

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql_query(
    "SELECT * FROM attendance ORDER BY id DESC", conn
)
conn.close()


st.divider()
st.subheader("ML Model Performance Comparison")

results = pd.read_csv("results/model_comparison.csv")
st.dataframe(results, use_container_width=True)

accuracy_col = next(
    (c for c in results.columns if "accuracy" in c.lower()),
    None
)

if accuracy_col:
    st.bar_chart(
        results.set_index(results.columns[0])[accuracy_col]
    )


st.divider()
st.subheader("Unknown Face Rejection Analysis")

threshold_data = pd.read_csv("results/threshold_analysis.csv")
st.dataframe(threshold_data, use_container_width=True)

st.line_chart(
    threshold_data.set_index("threshold")[
        [
            "known_acceptance_rate",
            "unknown_rejection_rate",
            "balanced_accuracy"
        ]
    ]
)

best_row = threshold_data.loc[
    threshold_data["balanced_accuracy"].idxmax()
]

st.success(
    f"Best experimental threshold: {best_row['threshold']:.1f} "
    f"| Balanced Accuracy: {best_row['balanced_accuracy'] * 100:.2f}%"
)

st.caption(
    "Experimental result only. Threshold was selected and evaluated "
    "on the same validation dataset; independent testing is still needed."
)


st.divider()
st.subheader("Live Webcam Prediction")

st_autorefresh(interval=2000, key="webcam_auto_refresh")

try:
    with open("results/latest_prediction.json", "r") as file:
        prediction = json.load(file)

    st.write("Name:", prediction["name"])
    st.write("Score:", prediction["score"])
    st.write("Status:", prediction["status"])

except FileNotFoundError:
    st.warning("No webcam prediction available yet.")


st.subheader("Attendance Dashboard")

col1, col2 = st.columns(2)

col1.metric("Total Demo Records", len(df))
col2.metric(
    "Unique Demo Identities",
    df["person_name"].nunique() if not df.empty else 0
)

st.subheader("Demo Attendance Records")
st.dataframe(df, use_container_width=True)
