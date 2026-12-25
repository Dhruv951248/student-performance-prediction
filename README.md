# AI-Based Student Performance Prediction System

A complete, college-level Machine Learning web application that predicts a student's final examination score using real academic habit data and provides personalized improvement suggestions through an interactive Streamlit dashboard.

---

## 1. Project Overview

Students and educators often recognize academic challenges only after final exams are graded. This project uses supervised regression in **Scikit-learn** trained on the real **Student Performance Factors** dataset (`dataset.csv`, 6,607 raw records / 6,606 cleaned records) to estimate final exam scores (`Exam_Score`, 0–100) from **10 actionable, fairness-conscious inputs**:

- **Numeric (6):** `Hours_Studied`, `Attendance`, `Previous_Scores`, `Tutoring_Sessions`, `Sleep_Hours`, `Physical_Activity`
- **Categorical (4):** `Motivation_Level`, `Access_to_Resources`, `Parental_Involvement`, `Peer_Influence`

> **Dataset Transparency Note:** Dataset sourced from Kaggle (*Student Performance Factors* by `lainguyn123`). While project briefs often cite assignment and practice test marks as examples, this dataset uses `Tutoring_Sessions` as the closest practice proxy; no synthetic columns were fabricated. Sensitive demographic attributes (`Gender`, `Family_Income`, `School_Type`, `Learning_Disabilities`) are intentionally excluded from the predictor to promote ethical, habit-focused feedback.

---

## 2. Project Structure

```text
student-performance-prediction/
├── app.py                   # Multi-page Streamlit dashboard
├── model.py                 # Leak-free ML training, EDA & evaluation script
├── dataset.csv              # Real Student Performance Factors dataset (6,607 rows)
├── student_model.joblib     # Saved best trained scikit-learn Pipeline
├── model_metrics.json       # Exact evaluation metrics & cohort metadata
├── requirements.txt         # Python library dependencies
├── README.md                # Setup, usage & GitHub submission instructions
├── Project_Report.pdf       # Complete 16-section report with real screenshots
└── assets/                  # Auto-generated EDA & evaluation PNG charts
```

---

## 3. Installation & Setup

### Step 1: Clone or open the project folder
```bash
git clone <your-public-github-repo-url>
cd student-performance-prediction
```

### Step 2: (Recommended) Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### Step 3: Install required libraries
```bash
pip install -r requirements.txt
```

---

## 4. How to Run

### Train the Machine Learning Model (optional if `student_model.joblib` is already present)
```bash
python model.py
```
This script:
1. Cleans `dataset.csv` (checks duplicates and removes 1 invalid row with `Exam_Score = 101`).
2. Splits the data 80/20 **before** fitting any preprocessor (zero data leakage).
3. Trains and compares **Linear Regression**, **Ridge Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** using 5-fold CV and the held-out test set.
4. Saves the best pipeline to `student_model.joblib`, metrics to `model_metrics.json`, and 7 high-resolution charts to `assets/`.

### Launch the Streamlit Web App
```bash
streamlit run app.py
```
Open the URL printed in your terminal (typically `http://localhost:8501`).

---

## 5. Actual Model Results (Held-Out Test Set, n = 1,322)

| Algorithm | 5-Fold CV R² Mean | CV R² Std | Test MAE | Test RMSE | Test R² | Adjusted R² |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (Best)** | **0.6713** | 0.0696 | **0.8094** | **1.7330** | **0.7729** | **0.7712** |
| Ridge Regression | 0.6713 | 0.0696 | 0.8094 | 1.7330 | 0.7729 | 0.7712 |
| Gradient Boosting Regressor | 0.6364 | 0.0620 | 0.9238 | 1.8304 | 0.7467 | 0.7447 |
| Random Forest Regressor | 0.6217 | 0.0586 | 1.0764 | 1.9435 | 0.7144 | 0.7122 |

- **97.0%** of test predictions are within **±2 marks** of the actual exam score.
- **99.4%** of test predictions are within **±3 marks** of the actual exam score.
- *Benchmark comparison:* Using all 19 raw columns (including demographics) raises Ridge Test R² to **0.8250** (MAE **0.4161**). We deploy the 10-feature actionable model for fairness and usability.

---

## 6. Uploading to a Public GitHub Repository

1. Go to GitHub and click **New Repository**.
2. Name it `student-performance-prediction`, choose **Public**, and leave it empty.
3. Run the following inside this project folder:
   ```bash
   git init
   git add .
   git commit -m "Add AI-Based Student Performance Prediction System"
   git branch -M main
   git remote add origin https://github.com/<your-username>/student-performance-prediction.git
   git push -u origin main
   ```
4. Confirm all four mandatory college submission files appear on GitHub:
   - `app.py` and `model.py` (Python source code)
   - `dataset.csv`
   - `requirements.txt`
   - `Project_Report.pdf`

---

## 7. Tech Stack

- **Python 3.12** · **Pandas** · **NumPy** · **Scikit-learn** · **Matplotlib** · **Joblib** · **Streamlit**
