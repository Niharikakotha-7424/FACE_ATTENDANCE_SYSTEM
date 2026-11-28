import streamlit as st
import sqlite3
import pandas as pd
import pickle
import json

from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Face Attendance System",
    page_icon="🎓",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #F4F1F8 !important;
    color: #30243D !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] span {
    color: #30243D;
}

[data-testid="stSidebar"] {
    background: #211B2B !important;
}

[data-testid="stSidebar"] * {
    color: #E9DFF5 !important;
}

h1, h2, h3, h4,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #49365F !important;
    font-weight: 750 !important;
}

[data-testid="stMetric"] {
    background: #FFFFFF !important;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E4D9EF;
    box-shadow: 0 4px 15px rgba(50, 35, 70, 0.08);
}

[data-testid="stMetricLabel"] {
    color: #76668B !important;
}

[data-testid="stMetricValue"] {
    color: #65458A !important;
    font-weight: 800 !important;
}

.stButton > button {
    background: #76529A !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px;
    padding: 8px 18px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #5C3D7D !important;
    color: #FFFFFF !important;
}

[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #30243D !important;
    border: 1px solid #D8C8E8 !important;
    border-radius: 8px !important;
}

[data-testid="stMain"] [data-baseweb="select"] *,
[data-testid="stMain"] [data-baseweb="select"] input {
    color: #30243D !important;
}

[role="listbox"],
[role="option"] {
    background: #FFFFFF !important;
    color: #30243D !important;
}

[role="option"]:hover {
    background: #EEE7F5 !important;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #E4D9EF !important;
    border-radius: 12px;
}

[data-testid="stDataFrame"] button {
    background: #F4F1F8 !important;
    color: #30243D !important;
    border: 1px solid #D8C8E8 !important;
}

[role="menu"],
[role="menuitem"],
[data-baseweb="popover"] {
    background: #F4F1F8 !important;
    color: #30243D !important;
}

[role="menu"] *,
[role="menuitem"] *,
[data-baseweb="popover"] * {
    color: #30243D !important;
}

[role="menuitem"]:hover {
    background: #E5D9F0 !important;
}

[data-testid="stAlert"],
[data-testid="stAlert"] > div,
div[role="alert"] {
    background: #EEE7F5 !important;
    color: #30243D !important;
    border: 1px solid #D8C8E8 !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
div[role="alert"] p {
    color: #30243D !important;
}

[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #E4D9EF !important;
    border-radius: 12px;
}

hr {
    border-color: #DDD1E9 !important;
}

[data-testid="stVegaLiteChart"] .vega-embed,
.stVegaLiteChart .vega-embed,
.vega-embed {
    background: #FFFFFF !important;
    border-radius: 10px !important;
}

[data-testid="stVegaLiteChart"] .vega-actions,
.stVegaLiteChart .vega-actions,
.vega-embed .vega-actions {
    background: #EEE7F5 !important;
    border: 1px solid #D8C8E8 !important;
    border-radius: 8px !important;
    padding: 4px !important;
}

[data-testid="stVegaLiteChart"] .vega-actions a,
[data-testid="stVegaLiteChart"] .vega-actions button,
.stVegaLiteChart .vega-actions a,
.stVegaLiteChart .vega-actions button,
.vega-embed .vega-actions a,
.vega-embed .vega-actions button {
    background: #EEE7F5 !important;
    color: #49365F !important;
    fill: #49365F !important;
    border: 1px solid transparent !important;
    border-radius: 6px !important;
    opacity: 1 !important;
}

[data-testid="stVegaLiteChart"] .vega-actions svg,
[data-testid="stVegaLiteChart"] .vega-actions svg path,
.stVegaLiteChart .vega-actions svg,
.stVegaLiteChart .vega-actions svg path,
.vega-embed .vega-actions svg,
.vega-embed .vega-actions svg path {
    fill: #49365F !important;
    color: #49365F !important;
    opacity: 1 !important;
}

[data-testid="stVegaLiteChart"] .vega-actions a:hover,
[data-testid="stVegaLiteChart"] .vega-actions button:hover,
.stVegaLiteChart .vega-actions a:hover,
.stVegaLiteChart .vega-actions button:hover,
.vega-embed .vega-actions a:hover,
.vega-embed .vega-actions button:hover {
    background: #DCCCEB !important;
    color: #30243D !important;
    fill: #30243D !important;
}

.vega-tooltip,
.vg-tooltip,
[data-baseweb="tooltip"],
[data-testid="stTooltipContent"],
[role="tooltip"] {
    background: #EEE7F5 !important;
    color: #30243D !important;
    border: 1px solid #D8C8E8 !important;
    border-radius: 8px !important;
    box-shadow: 0 3px 10px rgba(40, 25, 55, 0.12) !important;
}

.vega-tooltip *,
.vg-tooltip *,
[data-baseweb="tooltip"] *,
[data-testid="stTooltipContent"] *,
[role="tooltip"] * {
    color: #30243D !important;
}

.stPlotlyChart .modebar {
    background: #EEE7F5 !important;
    border-radius: 8px !important;
    padding: 4px !important;
}

.stPlotlyChart .modebar-btn,
.stPlotlyChart .modebar-btn svg,
.stPlotlyChart .modebar-btn svg path {
    background: #EEE7F5 !important;
    fill: #49365F !important;
    color: #49365F !important;
    opacity: 1 !important;
}

.stPlotlyChart .modebar-btn:hover,
.stPlotlyChart .modebar-btn:hover svg,
.stPlotlyChart .modebar-btn:hover svg path {
    background: #DCCCEB !important;
    fill: #30243D !important;
    color: #30243D !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATABASE ----------------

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
    today_text = now.strftime("%Y-%m-%d")

    conn = sqlite3.connect(DB_PATH)
    existing_record = conn.execute(
        """
        SELECT 1
        FROM attendance
        WHERE person_name = ? AND attendance_date = ?
        LIMIT 1
        """,
        (name, today_text)
    ).fetchone()

    if existing_record:
        conn.close()
        return False

    conn.execute(
        """
        INSERT INTO attendance
        (person_name, attendance_date, attendance_time, status)
        VALUES (?, ?, ?, ?)
        """,
        (
            name,
            today_text,
            now.strftime("%H:%M:%S"),
            "DEMO ONLY"
        )
    )
    conn.commit()
    conn.close()
    return True


def get_attendance(attendance_date=None):
    conn = sqlite3.connect(DB_PATH)

    if attendance_date is None:
        df = pd.read_sql_query(
            "SELECT * FROM attendance ORDER BY id DESC",
            conn
        )
    else:
        date_text = (
            attendance_date.strftime("%Y-%m-%d")
            if hasattr(attendance_date, "strftime")
            else str(attendance_date)
        )
        df = pd.read_sql_query(
            """
            SELECT * FROM attendance
            WHERE attendance_date = ?
            ORDER BY id DESC
            """,
            conn,
            params=(date_text,)
        )

    conn.close()
    return df


create_database()


# ---------------- SIDEBAR ----------------

st.sidebar.title("🎓 FACE ATTENDANCE")
st.sidebar.caption("AI-Based Attendance System")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Add Demo Attendance",
        "Attendance Summary",
        "Model Performance",
        "Unknown Face Analysis",
        "Live Webcam Prediction",
        "Attendance Records"
    ]
)

st.sidebar.divider()
st.sidebar.subheader("Project Details")
st.sidebar.write("Computer Vision")
st.sidebar.write("Machine Learning")
st.sidebar.write("Demo Attendance")

st.sidebar.divider()
st.sidebar.subheader("Technologies")
st.sidebar.write("Python")
st.sidebar.write("OpenCV")
st.sidebar.write("HOG + SVM")
st.sidebar.write("Streamlit")
st.sidebar.write("SQLite")

st.sidebar.divider()
st.sidebar.caption("Academic Demo Project")


# ---------------- OVERVIEW ----------------

if page == "Overview":
    st.title("Face Recognition Attendance System")
    st.info("DEMO ONLY — LFW dataset identities are not verified students.")

    today = datetime.now().date()
    df = get_attendance(today)

    st.caption(f"Showing attendance for: {today.strftime('%d-%m-%Y')}")
    st.subheader("Today's Dashboard Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Demo Records", len(df))
    col2.metric(
        "Unique Demo Identities",
        df["person_name"].nunique() if not df.empty else 0
    )
    col3.metric("ML Models Compared", 2)

    st.divider()
    st.subheader("Welcome to Face Attendance Dashboard")
    st.write(
        "This application demonstrates face detection, "
        "machine learning classification, model evaluation "
        "and manual demo attendance management."
    )

    st.subheader("Project Workflow")
    st.write("1. Webcam Face Detection")
    st.write("2. HOG Feature Extraction")
    st.write("3. SVM Candidate Prediction")
    st.write("4. Streamlit Dashboard")
    st.write("5. Manual Demo Attendance Storage")

    st.warning(
        "Candidate predictions are not verified identities. "
        "Attendance is manually added for demonstration only."
    )


# ---------------- ADD DEMO ATTENDANCE ----------------

elif page == "Add Demo Attendance":
    st.title("Add Demo Attendance")
    st.info(
        "Only LFW demonstration identities are available here. "
        "These are not actual student records."
    )

    names = get_names()
    selected_name = st.selectbox("Select an LFW identity", names)

    if st.button("Add Demo Record"):
        record_added = add_record(selected_name)
        if record_added:
            st.success(
                f"Demo attendance record added for {selected_name}."
            )
        else:
            st.warning(
                f"{selected_name} already has a demo attendance record today. "
                "Duplicate entry was prevented."
            )

    st.divider()
    st.subheader("Today's Demo Records")
    today_df = get_attendance(datetime.now().date())

    if today_df.empty:
        st.info("No demo attendance records added today yet.")
    else:
        st.dataframe(today_df.head(10), use_container_width=True)


# ---------------- ATTENDANCE SUMMARY ----------------

elif page == "Attendance Summary":
    st.title("Attendance Summary")
    st.info(
        "Summary is calculated from manually added DEMO ONLY records. "
        "It is not an automatic or verified student attendance report."
    )

    all_df = get_attendance()

    if all_df.empty:
        st.warning("No attendance data available yet. Add demo records first.")
    else:
        all_df["attendance_date"] = pd.to_datetime(
            all_df["attendance_date"], errors="coerce"
        )
        all_df = all_df.dropna(subset=["attendance_date"])

        today = pd.Timestamp(datetime.now().date())
        total_records = len(all_df)
        unique_people = all_df["person_name"].nunique()
        active_days = all_df["attendance_date"].nunique()
        today_count = int((all_df["attendance_date"].dt.date == today.date()).sum())

        st.subheader("Overall Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Demo Records", total_records)
        c2.metric("Unique Identities", unique_people)
        c3.metric("Days With Records", active_days)
        c4.metric("Today's Records", today_count)

        st.divider()
        st.subheader("Attendance Trend")

        period = st.selectbox(
            "Select summary period",
            ["Last 7 Days", "Last 30 Days", "All History", "Custom Date Range"]
        )

        if period == "Last 7 Days":
            start_date = today - pd.Timedelta(days=6)
            end_date = today
            chart_df = all_df[
                (all_df["attendance_date"] >= start_date) &
                (all_df["attendance_date"] <= end_date)
            ]

        elif period == "Last 30 Days":
            start_date = today - pd.Timedelta(days=29)
            end_date = today
            chart_df = all_df[
                (all_df["attendance_date"] >= start_date) &
                (all_df["attendance_date"] <= end_date)
            ]

        elif period == "Custom Date Range":
            st.write("Choose your own start date and end date:")

            date_col1, date_col2 = st.columns(2)

            with date_col1:
                custom_start = st.date_input(
                    "Start Date",
                    value=(today - pd.Timedelta(days=6)).date(),
                    max_value=today.date(),
                    key="summary_start_date"
                )

            with date_col2:
                custom_end = st.date_input(
                    "End Date",
                    value=today.date(),
                    min_value=custom_start,
                    max_value=today.date(),
                    key="summary_end_date"
                )

            if custom_start > custom_end:
                st.error("Start Date should not be after End Date.")
                chart_df = all_df.iloc[0:0]
            else:
                start_date = pd.Timestamp(custom_start)
                end_date = pd.Timestamp(custom_end)
                chart_df = all_df[
                    (all_df["attendance_date"] >= start_date) &
                    (all_df["attendance_date"] <= end_date)
                ]

            st.caption(
                f"Selected range: {custom_start.strftime('%d-%m-%Y')} "
                f"to {custom_end.strftime('%d-%m-%Y')}"
            )

        else:
            chart_df = all_df.copy()

        if chart_df.empty:
            st.info("No records found in this period.")
        else:
            daily_counts = (
                chart_df.groupby(chart_df["attendance_date"].dt.strftime("%d-%m-%Y"))
                .size()
                .rename("Demo Records")
            )
            st.bar_chart(daily_counts)

        st.divider()
        st.subheader("Identity-wise Demo Records")

        identity_counts = (
            all_df.groupby("person_name")
            .size()
            .sort_values(ascending=False)
            .head(10)
            .rename("Records")
        )
        st.bar_chart(identity_counts)

        st.caption(
            "Charts show stored demo records only. Duplicate prevention "
            "allows at most one record per identity per date through this app."
        )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":
    st.title("ML Model Performance")
    st.write("Comparison of LBPH and HOG + SVM models.")

    results = pd.read_csv("results/model_comparison.csv")

    st.subheader("Model Comparison Table")
    st.dataframe(results, use_container_width=True)

    accuracy_col = next(
        (c for c in results.columns if "accuracy" in c.lower()),
        None
    )

    if accuracy_col:
        st.subheader("Accuracy Comparison")
        st.bar_chart(
            results.set_index(results.columns[0])[accuracy_col]
        )

    st.caption(
        "Results are from the selected 20-identity LFW test subset."
    )


# ---------------- UNKNOWN FACE ANALYSIS ----------------

elif page == "Unknown Face Analysis":
    st.title("Unknown Face Rejection Analysis")

    threshold_data = pd.read_csv("results/threshold_analysis.csv")

    st.subheader("Threshold Analysis Table")
    st.dataframe(threshold_data, use_container_width=True)

    st.subheader("Performance Analysis")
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
        f"| Balanced Accuracy: "
        f"{best_row['balanced_accuracy'] * 100:.2f}%"
    )

    st.warning(
        "Experimental result only. Threshold was selected and "
        "evaluated on the same validation dataset. "
        "Independent testing is still needed."
    )


# ---------------- LIVE WEBCAM PREDICTION ----------------

elif page == "Live Webcam Prediction":
    st.title("Live Webcam Prediction")
    st.info(
        "This section displays the latest candidate prediction "
        "written by the separate webcam recognition program."
    )

    st_autorefresh(interval=2000, key="webcam_auto_refresh")

    try:
        with open("results/latest_prediction.json", "r") as file:
            prediction = json.load(file)

        col1, col2, col3 = st.columns(3)
        col1.metric("Candidate Name", prediction["name"])
        col2.metric("Prediction Score", f"{prediction['score']:.3f}")
        col3.metric("Prediction Status", prediction["status"])

    except FileNotFoundError:
        st.warning(
            "No webcam prediction available yet. "
            "Start the webcam recognition program first."
        )
    except (KeyError, ValueError, json.JSONDecodeError):
        st.error("Prediction data is incomplete or invalid.")

    st.caption(
        "A candidate prediction is not identity verification "
        "and does not automatically mark attendance."
    )


# ---------------- ATTENDANCE RECORDS ----------------

elif page == "Attendance Records":
    st.title("Attendance Records")
    st.info(
        "All records displayed here are manually added DEMO ONLY records. "
        "Older records are preserved in the database."
    )

    today = datetime.now().date()

    view_option = st.radio(
        "Choose attendance view",
        ["Today", "Choose Date", "All History"],
        horizontal=True
    )

    if view_option == "Today":
        selected_date = today
        df = get_attendance(selected_date)
        st.caption(f"Showing today's records: {today.strftime('%d-%m-%Y')}")

    elif view_option == "Choose Date":
        selected_date = st.date_input(
            "Select attendance date",
            value=today,
            max_value=today
        )
        df = get_attendance(selected_date)
        st.caption(
            f"Showing records for: {selected_date.strftime('%d-%m-%Y')}"
        )

    else:
        df = get_attendance()
        st.caption("Showing attendance records from all dates.")

    col1, col2 = st.columns(2)
    col1.metric("Demo Records", len(df))
    col2.metric(
        "Unique Demo Identities",
        df["person_name"].nunique() if not df.empty else 0
    )

    st.divider()
    st.subheader("Attendance Details")

    if df.empty:
        st.warning("No demo attendance records available for this date.")
    else:
        st.dataframe(df, use_container_width=True)
