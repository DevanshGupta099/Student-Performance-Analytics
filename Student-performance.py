import os
import io
import re
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


#page configuration 
st.set_page_config(
    page_title="Student Performance Analytics and Management System",
    layout="wide"
)

#  styling 
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D6D3CB;
            padding: 0.75rem 1rem;
            border-radius: 4px;
        }
        .section-box {
            background-color: #FFFFFF;
            border: 1px solid #D6D3CB;
            padding: 1rem;
            border-radius: 4px;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# File paths connected to the script directory so the app works from any working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_NAME = "StudentPerformanceFactors - StudentPerformanceFactors.csv"
FALLBACK_CSV_NAME = "StudentPerformanceFactors.csv"
DB_PATH = os.path.join(BASE_DIR, "student_performance.db")
TABLE_NAME = "student"

# Explicit column lists matching the dataset schema
NUMERIC_COLS = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Exam_Score",
]

CATEGORICAL_COLS = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Motivation_Level",
    "Internet_Access",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
]

DATASET_COLS = [
    "Hours_Studied",
    "Attendance",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Sleep_Hours",
    "Previous_Scores",
    "Motivation_Level",
    "Internet_Access",
    "Tutoring_Sessions",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Physical_Activity",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
    "Exam_Score",
]

# Allowed categories for dropdowns and strict field validation
CATEGORY_OPTIONS = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Extracurricular_Activities": ["No", "Yes"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Internet_Access": ["Yes", "No"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "School_Type": ["Public", "Private"],
    "Peer_Influence": ["Positive", "Neutral", "Negative"],
    "Learning_Disabilities": ["No", "Yes"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home": ["Near", "Moderate", "Far"],
    "Gender": ["Male", "Female"],
}

# Valid integer boundaries (min, max, unit/hint) for each numeric input field
NUMERIC_RULES = {
    "Hours_Studied": (1, 100, "hours per week (1 to 100)"),
    "Attendance": (0, 100, "percentage (0 to 100)"),
    "Sleep_Hours": (0, 24, "hours per day (0 to 24)"),
    "Previous_Scores": (0, 100, "score (0 to 100)"),
    "Tutoring_Sessions": (0, 30, "sessions (0 to 30)"),
    "Physical_Activity": (0, 30, "hours per week (0 to 30)"),
    "Exam_Score": (0, 100, "score (0 to 100)"),
}


# Module 1: Numpy-Pandas 

def find_csv_path():
    """Find the dataset CSV file inside the project directory."""
    primary_path = os.path.join(BASE_DIR, DEFAULT_CSV_NAME)
    if os.path.exists(primary_path):
        return primary_path
    fallback_path = os.path.join(BASE_DIR, FALLBACK_CSV_NAME)
    if os.path.exists(fallback_path): 
        return fallback_path 
    return None


def load_raw_csv(csv_path):
    """
    Read the CSV file safely and check that all expected columns exist.
    Empty strings and common placeholder strings are treated as missing values.
    """
    na_markers = ["", " ", "NA", "N/A", "na", "null", "NULL", "None", "?"]
    df = pd.read_csv(csv_path, na_values=na_markers, keep_default_na=True)

    if df.empty:
        raise ValueError("The CSV file is empty and contains no student records.")

    # Strip extra spaces from column names just in case
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in DATASET_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "CSV file is missing required columns: " + ", ".join(missing_cols)
        )

    # Keep columns in a clean consistent order
    df = df[DATASET_COLS].copy()

    # Coerce numeric columns so any invalid text in CSV becomes NaN instead of crashing later
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Clean leading/trailing spaces in text columns and turn blank strings into missing values
    for col in CATEGORICAL_COLS:
        df[col] = df[col].where(df[col].notna(), np.nan)
        df[col] = df[col].apply(
            lambda x: str(x).strip() if pd.notna(x) and str(x).strip() != "" else np.nan
        )

    return df


def build_dataset_info_table(df): 
    """Build a summary table showing dtype, non-null count, and missing count for each column."""
    rows = []
    total_rows = len(df)
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        non_null_count = total_rows - missing_count
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        rows.append(
            {
                "Column Name": col,
                "Data Type": str(df[col].dtype),
                "Non-Null Count": non_null_count,
                "Missing Count": missing_count,
                "Missing (%)": missing_pct,
            }
        )
    return pd.DataFrame(rows)


def handle_missing_values(raw_df):
    """
    Handle missing values:
    - Numeric columns: fill missing cells with the column median.
    - Categorical columns: fill missing cells with the column mode (most frequent value).
    """
    df = raw_df.copy()

    for col in NUMERIC_COLS:
        if df[col].isna().any():
            median_val = df[col].median()
            # If the whole column was empty, fall back to 0
            fill_val = 0 if pd.isna(median_val) else median_val
            df[col] = df[col].fillna(fill_val)
        df[col] = df[col].round().astype(int)

    for col in CATEGORICAL_COLS:
        if df[col].isna().any():
            mode_series = df[col].dropna().mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)
        df[col] = df[col].astype(str)

    return df


def classify_performance(score):
    """Classify Exam_Score into Excellent, Good, or Needs Improvement."""
    if pd.isna(score):
        return "Needs Improvement"
    if score >= 80:
        return "Excellent"
    elif score >= 60:
        return "Good"
    else:
        return "Needs Improvement"


def add_calculated_columns(df):
    """
    Create the 2 derived columns:
    1) study_efficiency: Exam_Score / Hours_Studied (guarded against division by zero)
    2) performance_category: Excellent (>=80), Good (60-79), Needs Improvement (<60)
    """
    updated_df = df.copy()

    hours = updated_df["Hours_Studied"].to_numpy(dtype=float)
    scores = updated_df["Exam_Score"].to_numpy(dtype=float)

    # Use np.divide with where= so zero or negative study hours never divide by zero or warn
    efficiency = np.divide(
        scores,
        hours,
        out=np.zeros_like(scores, dtype=float),
        where=hours > 0,
    )
    updated_df["study_efficiency"] = np.round(efficiency, 2)
    updated_df["performance_category"] = updated_df["Exam_Score"].apply(classify_performance)

    return updated_df


def calculate_numpy_metrics(df):
    """Use NumPy functions to calculate required exam and study hour statistics."""
    if df.empty:
        return {
            "exam_mean": 0.0,
            "exam_median": 0.0,
            "exam_std": 0.0,
            "hours_min": 0,
            "hours_max": 0,
            "above_80_count": 0,
        }

    exam_arr = df["Exam_Score"].to_numpy(dtype=float)
    hours_arr = df["Hours_Studied"].to_numpy(dtype=float)

    return {
        "exam_mean": float(np.mean(exam_arr)),
        "exam_median": float(np.median(exam_arr)),
        "exam_std": float(np.std(exam_arr)),
        "hours_min": int(np.min(hours_arr)),
        "hours_max": int(np.max(hours_arr)),
        "above_80_count": int(np.sum(exam_arr > 80)),
    }



# MODULE 2 : VISUALIZATION & SUMMARY TABLES


def plot_gender_avg_bar(df):
    """Bar chart of average Exam_Score grouped by Gender."""
    avg_by_gender = df.groupby("Gender", as_index=False)["Exam_Score"].mean()
    avg_by_gender = avg_by_gender.sort_values("Gender")

    fig, ax = plt.subplots(figsize=(6, 4))
    bar_colors = ["#2E5A44", "#8C4A32", "#3B6978"]
    bars = ax.bar(
        avg_by_gender["Gender"],
        avg_by_gender["Exam_Score"],
        color=bar_colors[: len(avg_by_gender)],
        width=0.5,
        edgecolor="#1E2220",
        linewidth=0.8,
    )

    # Display numeric averages directly above each bar
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.4,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Average Exam Score by Gender", fontsize=11, pad=10)
    ax.set_xlabel("Gender")
    ax.set_ylabel("Average Exam Score")
    max_val = float(avg_by_gender["Exam_Score"].max())
    ax.set_ylim(0, max(100, max_val + 8))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_performance_pie(df):
    """Pie chart showing percentage distribution across performance_category."""
    order = ["Excellent", "Good", "Needs Improvement"]
    counts = df["performance_category"].value_counts()

    labels = []
    values = []
    colors_map = {
        "Excellent": "#2E5A44",
        "Good": "#D49A3A",
        "Needs Improvement": "#A63A3A",
    }
    colors = []

    # Include only categories with at least 1 student to prevent overlapping 0% labels
    for cat in order:
        cnt = int(counts.get(cat, 0))
        if cnt > 0:
            labels.append(f"{cat} ({cnt})")
            values.append(cnt)
            colors.append(colors_map[cat])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "#FFFFFF", "linewidth": 1.2},
    )
    ax.set_title("Student Distribution by Performance Category", fontsize=11, pad=10)
    plt.tight_layout()
    return fig


def plot_exam_histogram(df):
    """Histogram of Exam_Score distribution."""
    scores = df["Exam_Score"].to_numpy(dtype=float)
    unique_scores = int(df["Exam_Score"].nunique())

    # Safely adjust bin count when filtered data has very few unique values
    bin_count = min(15, max(1, unique_scores))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(
        scores,
        bins=bin_count,
        color="#3B6978",
        edgecolor="#1E2220",
        alpha=0.85,
    )

    mean_score = float(np.mean(scores))
    ax.axvline(
        mean_score,
        color="#8C4A32",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_score:.2f}",
    )

    ax.set_title("Distribution of Student Exam Scores", fontsize=11, pad=10)
    ax.set_xlabel("Exam Score")
    ax.set_ylabel("Number of Students")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_hours_vs_score_scatter(df):
    """Scatter plot showing relationship between Hours_Studied and Exam_Score."""
    x = df["Hours_Studied"].to_numpy(dtype=float)
    y = df["Exam_Score"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, color="#3B6978", alpha=0.55, edgecolors="#1E2220", linewidths=0.4, s=28)

    # Only draw a linear trendline if there are at least 2 distinct x values
    if len(x) >= 2 and df["Hours_Studied"].nunique() > 1:
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(np.min(x), np.max(x), 100)
        y_line = slope * x_line + intercept
        ax.plot(x_line, y_line, color="#8C4A32", linewidth=1.8, label="Trend Line")
        ax.legend()

    ax.set_title("Hours Studied vs. Exam Score", fontsize=11, pad=10)
    ax.set_xlabel("Hours Studied (per week)")
    ax.set_ylabel("Exam Score")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def get_parental_involvement_summary(df):
    """Create a comparative summary table grouped by Parental_Involvement."""
    summary = (
        df.groupby("Parental_Involvement", as_index=False)
        .agg(
            Student_Count=("Exam_Score", "count"),
            Avg_Exam_Score=("Exam_Score", "mean"),
            Min_Exam_Score=("Exam_Score", "min"),
            Max_Exam_Score=("Exam_Score", "max"),
            Avg_Hours_Studied=("Hours_Studied", "mean"),
        )
    )

    # Order logically as Low -> Medium -> High
    level_order = {"Low": 1, "Medium": 2, "High": 3}
    summary["sort_key"] = summary["Parental_Involvement"].map(level_order).fillna(99)
    summary = summary.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    summary["Avg_Exam_Score"] = summary["Avg_Exam_Score"].round(2)
    summary["Avg_Hours_Studied"] = summary["Avg_Hours_Studied"].round(2)

    summary.columns = [
        "Parental Involvement",
        "Student Count",
        "Average Exam Score",
        "Min Exam Score",
        "Max Exam Score",
        "Average Hours Studied",
    ]
    return summary



# MODULE 3 : SQLITE DATABASE, VALIDATION & CRUD


def get_db_connection():
    """Create and return a SQLite connection to student_performance.db."""
    return sqlite3.connect(DB_PATH, timeout=10)


def create_student_table(conn):
    """Create the student table with student_id and all 20 dataset columns."""
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            student_id TEXT PRIMARY KEY,
            Hours_Studied INTEGER NOT NULL,
            Attendance INTEGER NOT NULL,
            Parental_Involvement TEXT NOT NULL,
            Access_to_Resources TEXT NOT NULL,
            Extracurricular_Activities TEXT NOT NULL,
            Sleep_Hours INTEGER NOT NULL,
            Previous_Scores INTEGER NOT NULL,
            Motivation_Level TEXT NOT NULL,
            Internet_Access TEXT NOT NULL,
            Tutoring_Sessions INTEGER NOT NULL,
            Family_Income TEXT NOT NULL,
            Teacher_Quality TEXT NOT NULL,
            School_Type TEXT NOT NULL,
            Peer_Influence TEXT NOT NULL,
            Physical_Activity INTEGER NOT NULL,
            Learning_Disabilities TEXT NOT NULL,
            Parental_Education_Level TEXT NOT NULL,
            Distance_from_Home TEXT NOT NULL,
            Gender TEXT NOT NULL,
            Exam_Score INTEGER NOT NULL
        )
        """
    )


def insert_csv_into_db(conn, cleaned_df):
    """
    Insert all records from the cleaned CSV DataFrame into SQLite,
    generating a unique Student ID (STU0001, STU0002, ...) for each student.
    """
    records = []
    for idx, row in enumerate(cleaned_df.itertuples(index=False), start=1):
        student_id = f"STU{idx:04d}"
        records.append(
            (
                student_id,
                int(row.Hours_Studied),
                int(row.Attendance),
                str(row.Parental_Involvement),
                str(row.Access_to_Resources),
                str(row.Extracurricular_Activities),
                int(row.Sleep_Hours),
                int(row.Previous_Scores),
                str(row.Motivation_Level),
                str(row.Internet_Access),
                int(row.Tutoring_Sessions),
                str(row.Family_Income),
                str(row.Teacher_Quality),
                str(row.School_Type),
                str(row.Peer_Influence),
                int(row.Physical_Activity),
                str(row.Learning_Disabilities),
                str(row.Parental_Education_Level),
                str(row.Distance_from_Home),
                str(row.Gender),
                int(row.Exam_Score),
            )
        )

    placeholders = ", ".join(["?"] * 21)
    col_names = ", ".join(["student_id"] + DATASET_COLS)
    conn.executemany(
        f"INSERT INTO {TABLE_NAME} ({col_names}) VALUES ({placeholders})",
        records,
    )


def initialize_database_once(cleaned_df):
    """
    Create the SQLite database and load CSV records if the student table
    does not exist yet. Existing records are preserved across reruns.
    """
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (TABLE_NAME,),
        )
        table_exists = cur.fetchone() is not None

        if not table_exists:
            create_student_table(conn)
            insert_csv_into_db(conn, cleaned_df)
            conn.commit()
    finally:
        conn.close()


def reset_database_from_csv(cleaned_df):
    """Replace all records in the student table with fresh data from the CSV."""
    conn = get_db_connection()
    try:
        create_student_table(conn)
        conn.execute(f"DELETE FROM {TABLE_NAME}")
        insert_csv_into_db(conn, cleaned_df)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_next_student_id():
    """Generate the next unique STUxxxx ID based on existing IDs in the database."""
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT student_id FROM {TABLE_NAME}")
        existing_ids = [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()

    existing_upper = {sid.upper() for sid in existing_ids}
    max_num = 0
    for sid in existing_upper:
        if sid.startswith("STU") and sid[3:].isdigit():
            num = int(sid[3:])
            if num > max_num:
                max_num = num

    next_num = max_num + 1
    while f"STU{next_num:04d}" in existing_upper:
        next_num += 1
    return f"STU{next_num:04d}"


def validate_student_id_input(raw_id, min_len=1):
    """
    Validate a Student ID string.
    Allows only letters, numbers, '-' and '_' with no spaces or SQL characters.
    """
    cleaned = str(raw_id).strip()
    if cleaned == "":
        return False, "", "Student ID cannot be empty."
    if len(cleaned) < min_len or len(cleaned) > 20:
        return (
            False,
            cleaned,
            f"Student ID must be between {min_len} and 20 characters long.",
        )
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned):
        return (
            False,
            cleaned,
            "Student ID can only contain letters, digits, '-' or '_' (no spaces or special symbols).",
        )
    return True, cleaned.upper(), ""


def validate_student_fields(raw_values):
    """
    Validate all 20 dataset fields submitted from Create or Update forms.
    Returns (is_valid, cleaned_dict, errors_list).
    """
    cleaned = {}
    errors = []

    # Validate numeric fields from raw text input so invalid strings/decimals are caught cleanly
    for col in NUMERIC_COLS:
        min_val, max_val, hint = NUMERIC_RULES[col]
        label = col.replace("_", " ")
        raw_text = str(raw_values.get(col, "")).strip()

        if raw_text == "":
            errors.append(f"{label} is required ({hint}).")
            continue

        if not re.fullmatch(r"[+-]?[0-9]+", raw_text):
            if re.fullmatch(r"[+-]?[0-9]+\.[0-9]+", raw_text):
                errors.append(
                    f"{label} must be a whole number without decimals (got '{raw_text}')."
                )
            else:
                errors.append(
                    f"{label} must be a valid whole number ({hint}, got '{raw_text}')."
                )
            continue

        num_val = int(raw_text)
        if num_val < min_val or num_val > max_val:
            errors.append(
                f"{label} must be between {min_val} and {max_val} (got {num_val})."
            )
            continue

        cleaned[col] = num_val

    # Validate categorical fields against allowed values
    for col in CATEGORICAL_COLS:
        label = col.replace("_", " ")
        val = str(raw_values.get(col, "")).strip()
        allowed = CATEGORY_OPTIONS[col]
        if val not in allowed:
            errors.append(
                f"{label} has an invalid value '{val}'. Allowed values: {', '.join(allowed)}."
            )
        else:
            cleaned[col] = val

    return len(errors) == 0, cleaned, errors


def search_student_by_id(student_id):
    """Fetch one student record by Student ID (case-insensitive) using a parameterized query."""
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cols_sql = ", ".join(["student_id"] + DATASET_COLS)
        cur.execute(
            f"SELECT {cols_sql} FROM {TABLE_NAME} WHERE UPPER(student_id) = UPPER(?)",
            (student_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        col_names = ["student_id"] + DATASET_COLS
        return dict(zip(col_names, row))
    finally:
        conn.close()


def insert_student_record(student_id, data_dict):
    """Insert a single validated student record into SQLite."""
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        # Check uniqueness case-insensitively before inserting
        cur.execute(
            f"SELECT student_id FROM {TABLE_NAME} WHERE UPPER(student_id) = UPPER(?)",
            (student_id,),
        )
        if cur.fetchone() is not None:
            return False, f"Student ID '{student_id}' already exists in the database."

        values = [student_id] + [data_dict[col] for col in DATASET_COLS]
        cols_sql = ", ".join(["student_id"] + DATASET_COLS)
        placeholders = ", ".join(["?"] * len(values))

        cur.execute(
            f"INSERT INTO {TABLE_NAME} ({cols_sql}) VALUES ({placeholders})",
            values,
        )
        conn.commit()
        return True, f"Student record '{student_id}' added successfully."
    finally:
        conn.close()


def update_student_record(student_id, data_dict):
    """Update an existing student record in SQLite by Student ID."""
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        set_clause = ", ".join([f"{col} = ?" for col in DATASET_COLS])
        values = [data_dict[col] for col in DATASET_COLS] + [student_id]

        cur.execute(
            f"UPDATE {TABLE_NAME} SET {set_clause} WHERE UPPER(student_id) = UPPER(?)",
            values,
        )
        conn.commit()
        if cur.rowcount == 0:
            return False, f"Student ID '{student_id}' was not found in the database."
        return True, f"Student record '{student_id}' updated successfully."
    finally:
        conn.close()


def delete_student_record(student_id):
    """Delete a student record from SQLite by Student ID."""
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            f"DELETE FROM {TABLE_NAME} WHERE UPPER(student_id) = UPPER(?)",
            (student_id,),
        )
        conn.commit()
        if cur.rowcount == 0:
            return False, f"Student ID '{student_id}' was not found in the database."
        return True, f"Student record '{student_id}' deleted successfully."
    finally:
        conn.close()


def fetch_all_students(newest_first=True):
    """Fetch all student records from SQLite and return them as a DataFrame."""
    order_sql = "ORDER BY rowid DESC" if newest_first else "ORDER BY rowid ASC"
    conn = get_db_connection()
    try:
        cols_sql = ", ".join(["student_id"] + DATASET_COLS)
        df = pd.read_sql_query(
            f"SELECT {cols_sql} FROM {TABLE_NAME} {order_sql}",
            conn,
        )
        return df
    finally:
        conn.close()



# STREAMLIT UI SECTIONS 


def render_module_1(raw_df, cleaned_df):
    """Render Module 1: NumPy and Pandas analysis."""
    st.header("Module 1: NumPy and Pandas Data Analysis")
    st.caption(
        "Inspect the first 10 records, dataset structure, missing value handling, "
        "NumPy calculations, and newly created columns."
    )

    # 1. Display first 10 records
    st.subheader("1. First 10 Student Records (Raw CSV)")
    st.dataframe(raw_df.head(10), width="stretch")

    # 2. Display dataset info
    st.subheader("2. Dataset Information")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", f"{len(raw_df):,}")
    c2.metric("Total Columns", len(raw_df.columns))
    c3.metric("Total Missing Cells (Raw)", int(raw_df.isna().sum().sum()))

    info_col1, info_col2 = st.columns([1.3, 1])
    with info_col1:
        st.write("Column-wise Details (Before Cleaning):")
        st.dataframe(build_dataset_info_table(raw_df), width="stretch", hide_index=True)
    with info_col2:
        st.write("Standard pandas df.info() Output:")
        buf = io.StringIO()
        raw_df.info(buf=buf)
        st.code(buf.getvalue(), language="text")

    with st.expander("View Descriptive Summary (Numeric Columns)"):
        st.dataframe(raw_df.describe().round(2), width="stretch")

    # 3. Identify and handle missing values
    st.subheader("3. Missing Value Identification and Handling")
    missing_before = raw_df.isna().sum()
    missing_cols_df = missing_before[missing_before > 0].reset_index()
    missing_cols_df.columns = ["Column Name", "Missing Count Before Cleaning"]

    if missing_cols_df.empty:
        st.success("No missing values were found in the raw CSV dataset.")
    else:
        rows_with_nulls = int(raw_df.isna().any(axis=1).sum())
        st.write(
            f"Found missing values in {len(missing_cols_df)} column(s) across "
            f"{rows_with_nulls} row(s). Categorical missing values were filled using "
            "each column's mode (most frequent value), and numeric missing values (if any) "
            "were filled using the column median."
        )
        m1, m2 = st.columns(2)
        with m1:
            st.write("Before Handling:")
            st.dataframe(missing_cols_df, width="stretch", hide_index=True)
        with m2:
            after_df = pd.DataFrame(
                {
                    "Column Name": missing_cols_df["Column Name"],
                    "Missing Count After Cleaning": [
                        int(cleaned_df[c].isna().sum())
                        for c in missing_cols_df["Column Name"]
                    ],
                }
            )
            st.write("After Handling:")
            st.dataframe(after_df, width="stretch", hide_index=True)

    # 4. NumPy statistical calculations
    st.subheader("4. NumPy Calculations on Exam Score and Hours Studied")
    stats = calculate_numpy_metrics(cleaned_df)
    k1, k2, k3 = st.columns(3)
    k1.metric("Mean Exam Score", f"{stats['exam_mean']:.2f}")
    k2.metric("Median Exam Score", f"{stats['exam_median']:.2f}")
    k3.metric("Std Dev of Exam Score", f"{stats['exam_std']:.2f}")

    k4, k5, k6 = st.columns(3)
    k4.metric("Min Hours Studied", stats["hours_min"])
    k5.metric("Max Hours Studied", stats["hours_max"])
    k6.metric("Students Scoring Above 80 (> 80)", stats["above_80_count"])

    # 5. New calculated columns
    st.subheader("5. Engineered Columns: study_efficiency and performance_category")
    st.write(
        "- `study_efficiency` = `Exam_Score / Hours_Studied` (rounded to 2 decimals)\n"
        "- `performance_category` = `Excellent` (>= 80), `Good` (60 to 79), `Needs Improvement` (< 60)"
    )

    cat_counts = cleaned_df["performance_category"].value_counts().reset_index()
    cat_counts.columns = ["Performance Category", "Student Count"]

    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.write("First 10 Cleaned Records with Derived Columns:")
        preview_cols = [
            "Hours_Studied",
            "Attendance",
            "Exam_Score",
            "study_efficiency",
            "performance_category",
            "Parental_Involvement",
            "Gender",
        ]
        st.dataframe(cleaned_df[preview_cols].head(10), width="stretch")
    with c_right:
        st.write("Performance Category Breakdown:")
        st.dataframe(cat_counts, width="stretch", hide_index=True)


def render_module_2(cleaned_df):
    """Render Module 2: Data exploration, filters, matplotlib charts, and CSV export."""
    st.header("Module 2: Data Exploration and Visualization")
    st.caption(
        "Filter students by key academic factors, inspect overall metrics and charts, "
        "compare parental involvement levels, and export filtered records."
    )

    # Interactive filters
    if "flt_version" not in st.session_state:
        st.session_state["flt_version"] = 0

    with st.expander("Interactive Student Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)

        gender_opts = sorted(cleaned_df["Gender"].unique().tolist())
        parent_opts = [
            lvl
            for lvl in ["Low", "Medium", "High"]
            if lvl in cleaned_df["Parental_Involvement"].unique()
        ]
        resource_opts = [
            lvl
            for lvl in ["Low", "Medium", "High"]
            if lvl in cleaned_df["Access_to_Resources"].unique()
        ]
        motivation_opts = [
            lvl
            for lvl in ["Low", "Medium", "High"]
            if lvl in cleaned_df["Motivation_Level"].unique()
        ]

        # Incrementing flt_version resets multiselect widgets cleanly without session_state conflicts
        if st.button("Reset All Filters"):
            st.session_state["flt_version"] += 1
            st.rerun()

        v = st.session_state["flt_version"]
        sel_gender = f1.multiselect(
            "Gender",
            options=gender_opts,
            default=gender_opts,
            key=f"flt_gender_{v}",
            help="Select one or more gender groups to filter.",
        )
        sel_parent = f2.multiselect(
            "Parental Involvement",
            options=parent_opts,
            default=parent_opts,
            key=f"flt_parent_{v}",
            help="Select parental involvement levels to include.",
        )
        sel_resources = f3.multiselect(
            "Access to Resources",
            options=resource_opts,
            default=resource_opts,
            key=f"flt_resources_{v}",
            help="Select resource access levels to include.",
        )
        sel_motivation = f4.multiselect(
            "Motivation Level",
            options=motivation_opts,
            default=motivation_opts,
            key=f"flt_motivation_{v}",
            help="Select student motivation levels to include.",
        )

    # Apply all four filters safely
    filtered_df = cleaned_df[
        cleaned_df["Gender"].isin(sel_gender)
        & cleaned_df["Parental_Involvement"].isin(sel_parent)
        & cleaned_df["Access_to_Resources"].isin(sel_resources)
        & cleaned_df["Motivation_Level"].isin(sel_motivation)
    ].copy()

    # Handle empty filter result without crashing charts or metrics
    if filtered_df.empty:
        st.warning(
            "No student records match your current filter selection. "
            "Please select at least one option in every filter above."
        )
        st.download_button(
            label="Download Filtered Records as CSV",
            data="",
            file_name="filtered_student_records.csv",
            mime="text/csv",
            disabled=True,
        )
        return

    # Overall student stats
    st.subheader("Overall Filtered Student Statistics")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Filtered Students", f"{len(filtered_df):,}")
    s2.metric("Average Exam Score", f"{filtered_df['Exam_Score'].mean():.2f}")
    s3.metric("Average Attendance (%)", f"{filtered_df['Attendance'].mean():.2f}")
    s4.metric("Average Study Hours", f"{filtered_df['Hours_Studied'].mean():.2f}")

    # Four required Matplotlib visualizations
    st.subheader("Visual Analysis (Matplotlib)")
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        fig_bar = plot_gender_avg_bar(filtered_df)
        st.pyplot(fig_bar)
        plt.close(fig_bar)
    with row1_col2:
        fig_pie = plot_performance_pie(filtered_df)
        st.pyplot(fig_pie)
        plt.close(fig_pie)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        fig_hist = plot_exam_histogram(filtered_df)
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    with row2_col2:
        fig_scatter = plot_hours_vs_score_scatter(filtered_df)
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)

    # Comparative summary table for Parental Involvement
    st.subheader("Comparative Summary by Parental Involvement")
    parental_summary = get_parental_involvement_summary(filtered_df)
    st.dataframe(parental_summary, width="stretch", hide_index=True)

    # Filtered data preview and CSV download option
    st.subheader("Filtered Student Records and CSV Export")
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Student Records (CSV)",
        data=csv_bytes,
        file_name="filtered_student_records.csv",
        mime="text/csv",
    )
    st.dataframe(filtered_df.head(100), width="stretch")
    if len(filtered_df) > 100:
        st.caption(
            f"Showing the first 100 of {len(filtered_df):,} filtered records in the preview table. "
            "Use the download button above to export all filtered records."
        )


def render_student_form_inputs(prefix, initial_data=None):
    """
    Render input fields for all 20 dataset columns.
    Returns a dictionary of raw values (text for numeric fields, selected string for categoricals).
    """
    raw_inputs = {}
    defaults = initial_data if initial_data is not None else {}

    st.write("Numeric Fields (Enter whole numbers only):")
    num_cols_ui = st.columns(4)
    for idx, col in enumerate(NUMERIC_COLS):
        min_v, max_v, hint = NUMERIC_RULES[col]
        label = f"{col.replace('_', ' ')} ({min_v}-{max_v})"
        default_str = str(defaults[col]) if col in defaults and defaults[col] is not None else ""
        raw_inputs[col] = num_cols_ui[idx % 4].text_input(
            label,
            value=default_str,
            placeholder=f"Enter {hint}",
            key=f"{prefix}_{col}",
        )

    st.write("Categorical Fields:")
    cat_cols_ui = st.columns(4)
    for idx, col in enumerate(CATEGORICAL_COLS):
        label = col.replace("_", " ")
        options = CATEGORY_OPTIONS[col]
        current_val = defaults.get(col)
        default_idx = options.index(current_val) if current_val in options else 0
        raw_inputs[col] = cat_cols_ui[idx % 4].selectbox(
            label,
            options=options,
            index=default_idx,
            key=f"{prefix}_{col}",
        )

    return raw_inputs


def render_module_3(cleaned_df):
    """Render Module 3: SQLite Database (student_performance.db) CRUD & Search GUI."""
    st.header("Module 3: SQLite Database and Student Management (CRUD)")
    st.caption(
        "Database file: student_performance.db | Table: student. "
        "Create, Search, Update, Delete, and inspect records stored in SQLite."
    )

    # Display flash message from previous action if present
    if "db_flash_msg" in st.session_state:
        msg_type, msg_text = st.session_state.pop("db_flash_msg")
        if msg_type == "success":
            st.success(msg_text)
        else:
            st.error(msg_text)

    if "last_touched_id" in st.session_state:
        touched_id = st.session_state.pop("last_touched_id")
        touched_rec = search_student_by_id(touched_id)
        if touched_rec is not None:
            st.write(f"Latest Saved Record ({touched_id}):")
            st.dataframe(pd.DataFrame([touched_rec]), width="stretch", hide_index=True)

    # Ensure counter exists for resetting Create form inputs cleanly after an insert
    if "create_reset_counter" not in st.session_state:
        st.session_state["create_reset_counter"] = 0

    all_db_df = fetch_all_students(newest_first=True)
    next_auto_id = get_next_student_id()

    # Top DB status summary
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Records in SQLite", f"{len(all_db_df):,}")
    d2.metric("Next Auto Student ID", next_auto_id)
    d3.metric(
        "Average Exam Score (DB)",
        f"{all_db_df['Exam_Score'].mean():.2f}" if not all_db_df.empty else "0.00",
    )

    # Search facility using Student ID
    st.subheader("Search Student by Student ID")
    s_col1, s_col2 = st.columns([3, 1])
    search_id_input = s_col1.text_input(
        "Enter Student ID to retrieve details",
        placeholder="Example: STU0001",
        key="search_student_id_input",
    )
    search_clicked = s_col2.button("Search Student", width="stretch")

    if search_clicked:
        is_valid_id, clean_id, id_err = validate_student_id_input(search_id_input, min_len=1)
        if not is_valid_id:
            st.warning(id_err)
        else:
            found_student = search_student_by_id(clean_id)
            if found_student is None:
                st.warning(
                    f"No student found with Student ID '{clean_id}'. "
                    "Generated IDs follow the format STU0001."
                )
            else:
                st.success(f"Record found for Student ID '{found_student['student_id']}'.")
                found_df = pd.DataFrame([found_student])
                found_df = add_calculated_columns(found_df)
                st.dataframe(found_df, width="stretch", hide_index=True)

    st.divider()

    # CRUD Operation Selector
    st.subheader("Database CRUD Operations")
    crud_action = st.radio(
        "Select Database Operation",
        options=[
            "Create (Add New Student)",
            "Update (Edit Existing Student)",
            "Delete (Remove Student)",
            "Reset Database from CSV",
        ],
        horizontal=True,
        key="crud_action_radio",
    )

    # 1. CREATE
    if crud_action == "Create (Add New Student)":
        st.write("Fill in all fields below to insert a new student into SQLite.")
        use_custom_id = st.checkbox(
            "Enter a custom Student ID instead of auto-generating one",
            value=False,
            key="use_custom_id_chk",
        )
        custom_id_input = ""
        if use_custom_id:
            custom_id_input = st.text_input(
                "Custom Student ID (3-20 characters: letters, numbers, '-', '_')",
                placeholder="Example: STU9001 or CS101",
                key=f"custom_id_box_{st.session_state['create_reset_counter']}",
            )
        else:
            st.info(f"Auto-generated Student ID for this new record: {next_auto_id}")

        with st.form(f"create_student_form_{st.session_state['create_reset_counter']}"):
            raw_inputs = render_student_form_inputs(
                prefix=f"add_{st.session_state['create_reset_counter']}"
            )
            submit_add = st.form_submit_button("Add Student Record")

        if submit_add:
            validation_errors = []

            if use_custom_id:
                id_ok, final_id, id_err = validate_student_id_input(custom_id_input, min_len=3)
                if not id_ok:
                    validation_errors.append(id_err)
            else:
                final_id = next_auto_id

            fields_ok, cleaned_data, field_errors = validate_student_fields(raw_inputs)
            validation_errors.extend(field_errors)

            if validation_errors:
                for err in validation_errors:
                    st.error(err)
            else:
                inserted, msg = insert_student_record(final_id, cleaned_data)
                if inserted:
                    st.session_state["create_reset_counter"] += 1
                    st.session_state["last_touched_id"] = final_id
                    st.session_state["db_flash_msg"] = ("success", msg)
                    st.rerun()
                else:
                    st.error(msg)

    # 2. UPDATE
    elif crud_action == "Update (Edit Existing Student)":
        st.write("First load an existing student by Student ID, edit the fields, and save changes.")
        u_col1, u_col2 = st.columns([3, 1])
        update_lookup_input = u_col1.text_input(
            "Enter Student ID to load for editing",
            placeholder="Example: STU0001",
            key="update_lookup_input",
        )
        load_btn = u_col2.button("Load Student", width="stretch")

        if load_btn:
            is_valid_id, clean_id, id_err = validate_student_id_input(update_lookup_input, min_len=1)
            if not is_valid_id:
                st.warning(id_err)
                st.session_state.pop("loaded_update_id", None)
            else:
                record = search_student_by_id(clean_id)
                if record is None:
                    st.warning(f"No student found with Student ID '{clean_id}'.")
                    st.session_state.pop("loaded_update_id", None)
                else:
                    st.session_state["loaded_update_id"] = record["student_id"]

        loaded_id = st.session_state.get("loaded_update_id")
        if loaded_id:
            current_record = search_student_by_id(loaded_id)
            if current_record is None:
                st.warning(
                    f"Student ID '{loaded_id}' is no longer in the database. Please load another ID."
                )
                st.session_state.pop("loaded_update_id", None)
            else:
                st.info(f"Editing record for Student ID: {loaded_id}")
                with st.form(f"update_student_form_{loaded_id}"):
                    raw_update_inputs = render_student_form_inputs(
                        prefix=f"upd_{loaded_id}",
                        initial_data=current_record,
                    )
                    submit_update = st.form_submit_button("Save Updated Record")

                if submit_update:
                    fields_ok, cleaned_data, field_errors = validate_student_fields(
                        raw_update_inputs
                    )
                    if not fields_ok:
                        for err in field_errors:
                            st.error(err)
                    else:
                        updated, msg = update_student_record(loaded_id, cleaned_data)
                        if updated:
                            st.session_state["last_touched_id"] = loaded_id
                            st.session_state["db_flash_msg"] = ("success", msg)
                            st.rerun()
                        else:
                            st.error(msg)

    # 3. DELETE
    elif crud_action == "Delete (Remove Student)":
        st.write("Enter the Student ID to inspect the record before deleting it.")
        d_col1, d_col2 = st.columns([3, 1])
        delete_lookup_input = d_col1.text_input(
            "Enter Student ID to delete",
            placeholder="Example: STU0001",
            key="delete_lookup_input",
        )
        find_del_btn = d_col2.button("Find Student to Delete", width="stretch")

        if find_del_btn:
            is_valid_id, clean_id, id_err = validate_student_id_input(delete_lookup_input, min_len=1)
            if not is_valid_id:
                st.warning(id_err)
                st.session_state.pop("loaded_delete_id", None)
            else:
                record = search_student_by_id(clean_id)
                if record is None:
                    st.warning(f"No student found with Student ID '{clean_id}'.")
                    st.session_state.pop("loaded_delete_id", None)
                else:
                    st.session_state["loaded_delete_id"] = record["student_id"]

        delete_id = st.session_state.get("loaded_delete_id")
        if delete_id:
            record_to_delete = search_student_by_id(delete_id)
            if record_to_delete is None:
                st.session_state.pop("loaded_delete_id", None)
            else:
                st.write(f"Selected Record for Deletion ({delete_id}):")
                st.dataframe(pd.DataFrame([record_to_delete]), width="stretch", hide_index=True)

                confirm_delete = st.checkbox(
                    f"I confirm that I want to permanently delete Student ID '{delete_id}'.",
                    key=f"confirm_del_{delete_id}",
                )
                if st.button("Delete Student Record"):
                    if not confirm_delete:
                        st.warning("Please check the confirmation box before deleting.")
                    else:
                        deleted, msg = delete_student_record(delete_id)
                        if deleted:
                            st.session_state.pop("loaded_delete_id", None)
                            if st.session_state.get("loaded_update_id") == delete_id:
                                st.session_state.pop("loaded_update_id", None)
                            st.session_state["db_flash_msg"] = ("success", msg)
                            st.rerun()
                        else:
                            st.error(msg)

    # 4. RESET FROM CSV
    elif crud_action == "Reset Database from CSV":
        st.write(
            "This will clear the current `student` table in `student_performance.db` "
            "and re-insert all cleaned records from the CSV file with fresh Student IDs."
        )
        confirm_reset = st.checkbox(
            "I confirm I want to overwrite the SQLite table with the original CSV records.",
            key="confirm_csv_reset_chk",
        )
        if st.button("Reload Student Table from CSV"):
            if not confirm_reset:
                st.warning("Please check the confirmation box before resetting the database.")
            else:
                reset_database_from_csv(cleaned_df)
                st.session_state.pop("loaded_update_id", None)
                st.session_state.pop("loaded_delete_id", None)
                st.session_state["db_flash_msg"] = (
                    "success",
                    f"Reloaded {len(cleaned_df):,} student records from CSV into SQLite.",
                )
                st.rerun()

    st.divider()

    # Display updated student records in the Streamlit application
    st.subheader("Updated Student Records in SQLite Database")
    if all_db_df.empty:
        st.info("The student table is currently empty. Add a record or reset from CSV.")
    else:
        view_col1, view_col2 = st.columns([2, 1])
        sort_order = view_col1.radio(
            "Display Order",
            options=["Newest / Recently Added First", "Original Insertion Order (STU0001...)"],
            horizontal=True,
            key="db_display_order",
        )
        rows_to_show = view_col2.selectbox(
            "Rows to Display",
            options=[50, 100, 500, "All"],
            index=1,
            key="db_rows_limit",
        )

        display_df = fetch_all_students(
            newest_first=(sort_order == "Newest / Recently Added First")
        )
        if rows_to_show != "All":
            display_df = display_df.head(int(rows_to_show))

        st.dataframe(display_df, width="stretch", hide_index=True)
        st.caption(
            f"Showing {len(display_df):,} of {len(all_db_df):,} total records from student_performance.db."
        )


def main():
    st.title("Student Performance Analytics and Management System")
    st.write(
        "An interactive system built with NumPy, Pandas, Matplotlib, SQLite, and Streamlit "
        "to analyze academic performance, explore influencing factors, and manage student records."
    )

    csv_path = find_csv_path()
    if csv_path is None:
        st.error(
            f"Dataset CSV file not found. Expected '{DEFAULT_CSV_NAME}' in '{BASE_DIR}'."
        )
        st.stop()

    try:
        raw_df = load_raw_csv(csv_path)
    except Exception as exc:
        st.error(f"Could not load CSV dataset: {exc}")
        st.stop()

    # Clean missing values and compute derived columns used across Modules 1 & 2
    cleaned_df = handle_missing_values(raw_df)
    enriched_df = add_calculated_columns(cleaned_df)

    # Create SQLite table and load CSV records once if database table does not exist yet
    try:
        initialize_database_once(cleaned_df)
    except Exception as exc:
        st.error(f"Database initialization error: {exc}")
        st.stop()

    # Top navigation across the 3 required modules
    selected_module = st.radio(
        "Select Application Module",
        options=[
            "Module 1: NumPy and Pandas",
            "Module 2: Exploration and Visualization",
            "Module 3: Database and CRUD",
        ],
        horizontal=True,
        key="main_module_nav",
    )

    st.divider()

    if selected_module == "Module 1: NumPy and Pandas":
        render_module_1(raw_df, enriched_df)
    elif selected_module == "Module 2: Exploration and Visualization":
        render_module_2(enriched_df)
    else:
        render_module_3(cleaned_df)


if __name__ == "__main__":
    main()
