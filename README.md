# Student Performance Analytics and Management System

An interactive web application built with NumPy, Pandas, Matplotlib, SQLite, and Streamlit to analyze student academic performance, explore influencing factors, and manage student records.

## Live Application

Deployed App: https://student-performance-analytics-devansh-2647218.streamlit.app/

## Modules

1. **NumPy and Pandas Analysis**
   - Displays the first 10 records and dataset schema/summary (`df.info()` and column-wise missing value stats).
   - Identifies and handles missing values (mode for categorical columns, median for numeric columns).
   - Computes `Exam_Score` mean, median, standard deviation, `Hours_Studied` min/max, and count of students scoring above 80 using NumPy.
   - Adds derived columns: `study_efficiency` (`Exam_Score / Hours_Studied`) and `performance_category` (`Excellent`, `Good`, `Needs Improvement`).

2. **Data Exploration and Visualization**
   - Shows overall average exam score, attendance, and study hours.
   - Interactive filters for `Gender`, `Parental_Involvement`, `Access_to_Resources`, and `Motivation_Level`.
   - Matplotlib charts: average exam score by gender (bar chart), performance category distribution (pie chart), exam score distribution (histogram), and hours studied vs. exam score (scatter plot).
   - Comparative summary table by parental involvement and CSV download for filtered records.

3. **SQLite Database and CRUD Management**
   - Uses `student_performance.db` (`student` table) populated from `StudentPerformanceFactors - StudentPerformanceFactors.csv` with generated unique Student IDs (`STU0001`, `STU0002`, ...).
   - Supports Student ID search, Create, Update, Delete, and Reset from CSV with input validations on all fields.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run Student-performance.py
```
