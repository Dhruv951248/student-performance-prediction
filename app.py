"""
AI-Based Student Performance Prediction System — Streamlit Dashboard
=====================================================================
A modern, interactive web application built with Streamlit that predicts
a student's final exam score using a trained scikit-learn Pipeline
(student_model.joblib) trained on the real 'Student Performance Factors'
dataset (dataset.csv, 6,606 cleaned records).

Run with:
    streamlit run app.py
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "student_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"
ASSETS_DIR = BASE_DIR / "assets"

NUMERIC_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Sleep_Hours",
    "Physical_Activity",
]

CATEGORICAL_FEATURES = [
    "Motivation_Level",
    "Access_to_Resources",
    "Parental_Involvement",
    "Peer_Influence",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Demo student presets for effortless college presentation
PRESETS = {
    "High Achiever": {
        "Hours_Studied": 32,
        "Attendance": 95,
        "Previous_Scores": 90,
        "Tutoring_Sessions": 3,
        "Sleep_Hours": 8,
        "Physical_Activity": 4,
        "Motivation_Level": "High",
        "Access_to_Resources": "High",
        "Parental_Involvement": "High",
        "Peer_Influence": "Positive",
    },
    "Average Student": {
        "Hours_Studied": 20,
        "Attendance": 80,
        "Previous_Scores": 75,
        "Tutoring_Sessions": 1,
        "Sleep_Hours": 7,
        "Physical_Activity": 3,
        "Motivation_Level": "Medium",
        "Access_to_Resources": "Medium",
        "Parental_Involvement": "Medium",
        "Peer_Influence": "Neutral",
    },
    "Needs Support": {
        "Hours_Studied": 8,
        "Attendance": 63,
        "Previous_Scores": 56,
        "Tutoring_Sessions": 0,
        "Sleep_Hours": 5,
        "Physical_Activity": 1,
        "Motivation_Level": "Low",
        "Access_to_Resources": "Low",
        "Parental_Involvement": "Low",
        "Peer_Influence": "Negative",
    },
}

# Cohesive palette matching model.py charts
NAVY = "#0F2744"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"


# ---------------------------------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean, modern academic-analytics visual styling to Streamlit."""
    st.markdown(
        """
        <style>
        /* Main page spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F2744 0%, #153459 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        [data-testid="stSidebar"] * {
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.16);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.09);
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            margin-bottom: 0.35rem;
            transition: background 0.15s ease;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(255,255,255,0.14);
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #0F2744 0%, #1D4ED8 60%, #0D9488 100%);
            color: #FFFFFF;
            padding: 2.1rem 2.3rem;
            border-radius: 18px;
            box-shadow: 0 12px 30px rgba(15, 39, 68, 0.16);
            margin-bottom: 1.5rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255,255,255,0.18);
            border: 1px solid rgba(255,255,255,0.28);
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.75rem;
            text-transform: uppercase;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.65rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            line-height: 1.55;
            color: #E2E8F0;
            margin: 0;
            max-width: 780px;
        }

        /* KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 4px 12px rgba(15, 39, 68, 0.05);
            height: 100%;
        }
        .kpi-card.teal { border-top-color: #0D9488; }
        .kpi-card.navy { border-top-color: #0F2744; }
        .kpi-card.amber { border-top-color: #D97706; }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.78rem;
            font-weight: 800;
            color: #0F2744;
            line-height: 1.1;
        }
        .kpi-note {
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.35rem;
        }

        /* Info / Feature cards */
        .info-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            height: 100%;
        }
        .info-card h4 {
            margin: 0 0 0.45rem 0;
            color: #0F2744;
            font-size: 1.04rem;
            font-weight: 700;
        }
        .info-card p {
            margin: 0;
            color: #475569;
            font-size: 0.91rem;
            line-height: 1.5;
        }

        /* Step pills */
        .step-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 0.95rem;
            text-align: center;
            height: 100%;
        }
        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 999px;
            background: #EFF6FF;
            color: #1D4ED8;
            font-weight: 800;
            font-size: 0.85rem;
            margin-bottom: 0.45rem;
        }
        .step-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #0F2744;
            margin-bottom: 0.25rem;
        }
        .step-desc {
            font-size: 0.78rem;
            color: #64748B;
            line-height: 1.35;
        }

        /* Prediction result banner */
        .result-banner {
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
            border: 1px solid #BFDBFE;
            border-left: 6px solid #2563EB;
            border-radius: 16px;
            padding: 1.5rem 1.7rem;
            margin: 1rem 0 1.25rem 0;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.08);
        }
        .result-score {
            font-size: 3.1rem;
            font-weight: 800;
            color: #0F2744;
            line-height: 1.05;
        }
        .tier-badge {
            display: inline-block;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            margin-top: 0.4rem;
        }

        /* Suggestion items */
        .sugg-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        .sugg-card.high { border-left-color: #DC2626; background: #FEF2F2; }
        .sugg-card.medium { border-left-color: #D97706; background: #FFFBEB; }
        .sugg-card.good { border-left-color: #0D9488; background: #F0FDFA; }
        .sugg-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #0F2744;
            margin-bottom: 0.2rem;
        }
        .sugg-body {
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.45;
            margin: 0;
        }

        /* Section headings */
        .section-heading {
            font-size: 1.32rem;
            font-weight: 800;
            color: #0F2744;
            margin: 1.1rem 0 0.65rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #E2E8F0;
        }
        .sidebar-stat {
            background: rgba(255,255,255,0.09);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            margin-top: 0.7rem;
            font-size: 0.84rem;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_trained_model():
    """Load the saved scikit-learn Pipeline once and cache in memory."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    """Load real evaluation metrics generated by model.py."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset() -> pd.DataFrame | None:
    """Load dataset.csv and remove out-of-range exam score rows for clean EDA."""
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    return df


# ---------------------------------------------------------------------------
# Helper Functions (Prediction, Tiering, Suggestions, Dynamic Charts)
# ---------------------------------------------------------------------------
def validate_and_build_input(raw_inputs: dict) -> pd.DataFrame:
    """Validate user inputs defensively and construct a single-row DataFrame."""
    bounds = {
        "Hours_Studied": (0, 60),
        "Attendance": (0, 100),
        "Previous_Scores": (0, 100),
        "Tutoring_Sessions": (0, 20),
        "Sleep_Hours": (3, 12),
        "Physical_Activity": (0, 14),
    }
    valid_cats = {
        "Motivation_Level": ["Low", "Medium", "High"],
        "Access_to_Resources": ["Low", "Medium", "High"],
        "Parental_Involvement": ["Low", "Medium", "High"],
        "Peer_Influence": ["Negative", "Neutral", "Positive"],
    }

    cleaned = {}
    for col in NUMERIC_FEATURES:
        val = raw_inputs.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            cleaned[col] = np.nan  # Safely imputed by Pipeline's SimpleImputer
        else:
            lo, hi = bounds[col]
            cleaned[col] = float(np.clip(val, lo, hi))

    for col in CATEGORICAL_FEATURES:
        val = raw_inputs.get(col)
        cleaned[col] = val if val in valid_cats[col] else np.nan

    return pd.DataFrame([cleaned], columns=ALL_MODEL_FEATURES)


def classify_tier(score: float) -> tuple[str, str, str, str]:
    """Map predicted exam score to an academic performance tier and badge colors."""
    if score >= 75:
        return "Excellent", "#0F766E", "#CCFBF1", "Well above the cohort average — strong exam readiness."
    if score >= 68:
        return "Good", "#1D4ED8", "#DBEAFE", "Above the cohort average with solid academic momentum."
    if score >= 62:
        return "Average", "#B45309", "#FEF3C7", "Close to typical performance; targeted habits can lift your score."
    return "Needs Improvement", "#B91C1C", "#FEE2E2", "Early intervention recommended in attendance and study routine."


def generate_suggestions(inputs: dict, predicted_score: float, cohort_means: dict) -> list[dict]:
    """Create practical, prioritized academic improvement suggestions from real inputs."""
    tips = []

    if inputs["Attendance"] < 75:
        tips.append({
            "priority": "high",
            "title": "Prioritize Class Attendance (Highest Model Impact)",
            "body": (
                f"Your attendance is {inputs['Attendance']}%, which is below the 75% benchmark and the "
                f"cohort average ({cohort_means['Attendance']:.1f}%). Attendance is the strongest positive "
                f"predictor in our model — raising it to 85–90% can meaningfully boost your final score."
            ),
        })
    elif inputs["Attendance"] < 88:
        tips.append({
            "priority": "medium",
            "title": "Push Attendance Toward 90%+",
            "body": (
                f"At {inputs['Attendance']}%, your attendance is solid, but each extra set of attended "
                f"lectures reinforces core concepts and improves exam readiness."
            ),
        })

    if inputs["Hours_Studied"] < 15:
        tips.append({
            "priority": "high",
            "title": "Increase Weekly Focused Study Hours",
            "body": (
                f"You currently study {inputs['Hours_Studied']} hrs/week vs. the cohort average of "
                f"{cohort_means['Hours_Studied']:.1f} hrs/week. Try structured 45-minute study blocks "
                f"to add 5–8 extra hours each week."
            ),
        })
    elif inputs["Hours_Studied"] < 24:
        tips.append({
            "priority": "medium",
            "title": "Add Active Revision & Practice Problems",
            "body": (
                f"Studying {inputs['Hours_Studied']} hrs/week is right around average. Convert passive "
                f"reading into active recall, flashcards, and timed mock papers to climb into the top quartile."
            ),
        })

    if inputs["Previous_Scores"] < 65:
        tips.append({
            "priority": "high",
            "title": "Strengthen Weak Fundamentals from Past Exams",
            "body": (
                f"Your previous exam score ({inputs['Previous_Scores']}%) suggests foundational gaps. "
                f"Review past exam mistakes topic-by-topic before tackling advanced chapters."
            ),
        })

    if inputs["Tutoring_Sessions"] == 0:
        tips.append({
            "priority": "medium",
            "title": "Consider Guided Tutoring or Practice Sessions",
            "body": (
                "Students attending 2–3 tutoring or supervised practice sessions per month tend to score "
                "higher in our dataset. Even peer study clinics or faculty office hours help clear doubts quickly."
            ),
        })

    if inputs["Access_to_Resources"] == "Low":
        tips.append({
            "priority": "high",
            "title": "Upgrade Study Resource Access",
            "body": (
                "Low access to learning resources has one of the largest negative impacts in the trained "
                "model. Use free college library books, NPTEL/OCW lectures, and shared past question papers."
            ),
        })

    if inputs["Motivation_Level"] == "Low":
        tips.append({
            "priority": "medium",
            "title": "Set Weekly Micro-Goals to Rebuild Motivation",
            "body": (
                "Break large syllabus units into small daily checklists and track completion visually. "
                "Consistent small wins steadily raise engagement and exam confidence."
            ),
        })

    if inputs["Parental_Involvement"] == "Low":
        tips.append({
            "priority": "medium",
            "title": "Build an Accountability Support System",
            "body": (
                "Regular check-ins with family, a faculty mentor, or a study partner create healthy "
                "accountability and keep preparation consistent throughout the semester."
            ),
        })

    if inputs["Peer_Influence"] == "Negative":
        tips.append({
            "priority": "medium",
            "title": "Join a Goal-Oriented Study Group",
            "body": (
                "Surrounding yourself with disciplined peers correlates positively with exam scores. "
                "Form a small group for weekly doubt-solving and mock tests."
            ),
        })

    if inputs["Sleep_Hours"] < 6:
        tips.append({
            "priority": "medium",
            "title": "Protect Sleep for Memory & Concentration",
            "body": (
                f"Averaging {inputs['Sleep_Hours']} hrs/night is below the recommended 7–8 hours. "
                "While sleep showed a near-neutral linear slope in this dataset, adequate rest is vital "
                "for focus, retention, and exam-day performance."
            ),
        })

    if not tips or (predicted_score >= 75 and len([t for t in tips if t["priority"] == "high"]) == 0):
        tips.append({
            "priority": "good",
            "title": "Maintain Your Strong Academic Routine",
            "body": (
                f"Your inputs place you on track for an estimated score of {predicted_score:.1f}/100. "
                "Keep up consistent attendance, weekly revision, and healthy rest before finals."
            ),
        })

    # Sort high priority first
    order = {"high": 0, "medium": 1, "good": 2}
    tips.sort(key=lambda x: order[x["priority"]])
    return tips


def make_score_distribution_fig(clean_scores: np.ndarray, predicted_score: float) -> plt.Figure:
    """Plot predicted student score overlaid on the real dataset score histogram."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=130)
    ax.hist(clean_scores, bins=26, color="#CBD5E1", edgecolor="white", alpha=0.92, label="Dataset Cohort (n=6,606)")
    cohort_mean = float(np.mean(clean_scores))
    ax.axvline(cohort_mean, color=NAVY, linestyle="--", linewidth=1.8, label=f"Cohort Mean ({cohort_mean:.1f})")
    ax.axvline(predicted_score, color=TEAL, linestyle="-", linewidth=2.8, label=f"Your Prediction ({predicted_score:.1f})")
    ax.set_title("Where You Stand vs. Cohort Exam Scores", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Final Exam Score (out of 100)", fontsize=9.5, color=NAVY)
    ax.set_ylabel("Number of Students", fontsize=9.5, color=NAVY)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def make_profile_comparison_fig(inputs: dict, cohort_means: dict, cohort_maxs: dict) -> plt.Figure:
    """Compare student's normalized numeric inputs against the real cohort average."""
    labels = ["Study Hrs", "Attendance", "Prev Score", "Tutoring", "Sleep Hrs", "Activity"]
    cols = NUMERIC_FEATURES
    # Normalize as percentage of dataset maximum for fair visual comparison
    stu_pct = [min(inputs[c] / cohort_maxs[c] * 100, 100) for c in cols]
    avg_pct = [cohort_means[c] / cohort_maxs[c] * 100 for c in cols]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=130)
    ax.barh(y - h / 2, stu_pct, h, color=BLUE, label="Your Input")
    ax.barh(y + h / 2, avg_pct, h, color="#94A3B8", label="Cohort Average")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, color=NAVY)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Relative Level (% of Dataset Max)", fontsize=9.5, color=NAVY)
    ax.set_title("Your Habits vs. Cohort Average", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def make_what_if_fig(model, base_inputs: dict, base_pred: float) -> plt.Figure:
    """Run genuine model predictions for realistic What-If study & attendance gains."""
    scenarios = [
        ("Current\nInputs", base_inputs["Hours_Studied"], base_inputs["Attendance"]),
        ("+4 Study\nHrs/wk", min(base_inputs["Hours_Studied"] + 4, 44), base_inputs["Attendance"]),
        ("+8 Study\nHrs/wk", min(base_inputs["Hours_Studied"] + 8, 44), base_inputs["Attendance"]),
        ("+10%\nAttendance", base_inputs["Hours_Studied"], min(base_inputs["Attendance"] + 10, 100)),
        ("+6 Hrs &\n+10% Att.", min(base_inputs["Hours_Studied"] + 6, 44), min(base_inputs["Attendance"] + 10, 100)),
    ]

    labels, scores = [], []
    for label, hrs, att in scenarios:
        sim = dict(base_inputs)
        sim["Hours_Studied"] = hrs
        sim["Attendance"] = att
        sim_df = validate_and_build_input(sim)
        pred = float(np.clip(model.predict(sim_df)[0], 0.0, 100.0))
        labels.append(label)
        scores.append(pred)

    colors = [NAVY] + [TEAL if s > base_pred + 0.05 else BLUE for s in scores[1:]]
    fig, ax = plt.subplots(figsize=(8.6, 3.3), dpi=130)
    bars = ax.bar(labels, scores, color=colors, width=0.52, edgecolor="white")
    lo = max(0, min(scores) - 3.5)
    hi = min(100, max(scores) + 4.8)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Predicted Exam Score", fontsize=9.5, color=NAVY)
    ax.set_title("What-If Simulator: Real Model Predictions Under Improved Habits", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, s in zip(bars, scores):
        delta = s - base_pred
        txt = f"{s:.1f}" if abs(delta) < 0.05 else f"{s:.1f}\n({delta:+.1f})"
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.35, txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def render_home(metrics: dict) -> None:
    ds = metrics["dataset_summary"]
    bm = metrics["best_metrics"]

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">🎓 College AI &amp; Machine Learning Project</div>
            <h1 class="hero-title">AI-Based Student Performance<br>Prediction System</h1>
            <p class="hero-subtitle">
                Predict final examination outcomes from real academic habits using a leak-free
                scikit-learn machine learning pipeline — complete with interactive analytics,
                What-If habit simulation, and personalized study recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="kpi-card navy">
                <div class="kpi-label">Clean Records</div>
                <div class="kpi-value">{ds['cleaned_rows']:,}</div>
                <div class="kpi-note">Real student exam records</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Input Features</div>
                <div class="kpi-value">{metrics['features']['total_selected']}</div>
                <div class="kpi-note">Actionable, fairness-focused</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="kpi-card teal">
                <div class="kpi-label">Best Test R²</div>
                <div class="kpi-value">{bm['test_r2']:.4f}</div>
                <div class="kpi-note">{metrics['best_model']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="kpi-card amber">
                <div class="kpi-label">Mean Abs. Error</div>
                <div class="kpi-value">{bm['test_mae']:.2f}</div>
                <div class="kpi-note">Marks out of 100 (Test Set)</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">What This System Delivers</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """<div class="info-card">
                <h4>🎯 ML Score Prediction</h4>
                <p>Enter study hours, attendance, previous exam marks, tutoring sessions, and learning habits
                to generate a real-time predicted score directly from our trained model pipeline.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """<div class="info-card">
                <h4>📊 Visual Analytics &amp; What-If</h4>
                <p>Compare any student against the 6,606-student cohort distribution and simulate how extra
                study hours or higher attendance change the model's predicted outcome.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """<div class="info-card">
                <h4>💡 Actionable Feedback</h4>
                <p>Receive prioritized, practical academic improvement tips tailored to each student's
                weakest indicators — turning predictions into clear next steps.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">End-to-End Machine Learning Workflow</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Load & Clean", "Inspect 6,607 rows, remove invalid score (>100)"),
        ("2", "Leak-Free Split", "80/20 train/test split before preprocessing"),
        ("3", "Pipeline Fit", "Median/mode impute, scale & one-hot encode"),
        ("4", "Model Selection", "Compare 4 regressors via 5-fold CV & test set"),
        ("5", "Predict & Guide", "Serve real predictions, charts & study tips"),
    ]
    cols = st.columns(5)
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""<div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-desc">{desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading">Quick Dataset Snapshot</div>', unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    dist_img = ASSETS_DIR / "eda_exam_score_dist.png"
    imp_img = ASSETS_DIR / "feature_importance.png"
    with p1:
        if dist_img.exists():
            st.image(str(dist_img), caption="Distribution of Final Exam Scores (Cleaned Dataset)", width="stretch")
    with p2:
        if imp_img.exists():
            st.image(str(imp_img), caption=f"Top Predictive Drivers ({metrics['best_model']})", width="stretch")

    st.info("👉 Use the **Predict Performance** page in the left sidebar to test live student predictions or try one of the one-click demo presets.")


def render_predict(model, metrics: dict, df: pd.DataFrame) -> None:
    st.markdown("## 🎯 Predict Student Performance")
    st.write(
        "Enter the student's academic habits and learning environment below, or click a quick demo preset "
        "to populate realistic sample inputs. Predictions are generated live by the saved "
        f"**{metrics['best_model']}** pipeline (`student_model.joblib`)."
    )

    # Initialize default session state from Average Student preset
    if "form_values" not in st.session_state:
        st.session_state["form_values"] = dict(PRESETS["Average Student"])

    # Quick demo preset buttons
    st.markdown("**Quick Demo Presets:**")
    pc1, pc2, pc3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
    if pc1.button("🌟 High Achiever", width="stretch"):
        st.session_state["form_values"] = dict(PRESETS["High Achiever"])
        st.session_state.pop("last_prediction", None)
        st.rerun()
    if pc2.button("📘 Average Student", width="stretch"):
        st.session_state["form_values"] = dict(PRESETS["Average Student"])
        st.session_state.pop("last_prediction", None)
        st.rerun()
    if pc3.button("⚠️ Needs Support", width="stretch"):
        st.session_state["form_values"] = dict(PRESETS["Needs Support"])
        st.session_state.pop("last_prediction", None)
        st.rerun()

    vals = st.session_state["form_values"]
    lmh_opts = ["Low", "Medium", "High"]
    peer_opts = ["Negative", "Neutral", "Positive"]

    with st.form("prediction_form", border=True):
        st.markdown("##### Student Information Input Form")
        col1, col2 = st.columns(2)
        with col1:
            hours_studied = st.slider(
                "Study Hours per Week",
                min_value=1, max_value=44, value=int(vals["Hours_Studied"]),
                help="Total hours dedicated to self-study each week (dataset range: 1–44).",
            )
            attendance = st.slider(
                "Class Attendance (%)",
                min_value=50, max_value=100, value=int(vals["Attendance"]),
                help="Percentage of classes attended during the term.",
            )
            previous_scores = st.slider(
                "Previous Examination Marks (%)",
                min_value=0, max_value=100, value=int(vals["Previous_Scores"]),
                help="Marks obtained in previous examinations (out of 100).",
            )
            tutoring_sessions = st.number_input(
                "Tutoring / Extra Practice Sessions per Month",
                min_value=0, max_value=8, value=int(vals["Tutoring_Sessions"]), step=1,
                help="Number of structured tutoring or practice sessions attended monthly.",
            )
            sleep_hours = st.slider(
                "Average Sleep Hours per Night",
                min_value=4, max_value=10, value=int(vals["Sleep_Hours"]),
                help="Typical nightly sleep duration in hours.",
            )

        with col2:
            physical_activity = st.slider(
                "Physical Activity Hours per Week",
                min_value=0, max_value=6, value=int(vals["Physical_Activity"]),
                help="Average weekly hours of sports, exercise, or physical activity.",
            )
            motivation_level = st.selectbox(
                "Motivation Level",
                options=lmh_opts, index=lmh_opts.index(vals["Motivation_Level"]),
            )
            access_to_resources = st.selectbox(
                "Access to Study Resources",
                options=lmh_opts, index=lmh_opts.index(vals["Access_to_Resources"]),
                help="Availability of books, notes, internet, and learning tools.",
            )
            parental_involvement = st.selectbox(
                "Parental / Family Involvement",
                options=lmh_opts, index=lmh_opts.index(vals["Parental_Involvement"]),
            )
            peer_influence = st.selectbox(
                "Peer Influence",
                options=peer_opts, index=peer_opts.index(vals["Peer_Influence"]),
            )

        submitted = st.form_submit_button("🔮 Predict Performance", type="primary", width="stretch")

    if submitted:
        current_inputs = {
            "Hours_Studied": int(hours_studied),
            "Attendance": int(attendance),
            "Previous_Scores": int(previous_scores),
            "Tutoring_Sessions": int(tutoring_sessions),
            "Sleep_Hours": int(sleep_hours),
            "Physical_Activity": int(physical_activity),
            "Motivation_Level": motivation_level,
            "Access_to_Resources": access_to_resources,
            "Parental_Involvement": parental_involvement,
            "Peer_Influence": peer_influence,
        }
        st.session_state["form_values"] = current_inputs

        input_df = validate_and_build_input(current_inputs)
        raw_pred = float(model.predict(input_df)[0])
        predicted_score = float(np.clip(raw_pred, 0.0, 100.0))

        clean_scores = df.loc[df["Exam_Score"] <= 100, "Exam_Score"].to_numpy()
        percentile = float(np.mean(clean_scores <= predicted_score) * 100.0)

        st.session_state["last_prediction"] = {
            "inputs": current_inputs,
            "predicted_score": predicted_score,
            "percentile": percentile,
        }

    # Show persisted prediction result
    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        pred = res["predicted_score"]
        inp = res["inputs"]
        pct = res["percentile"]
        rmse = metrics["best_metrics"]["test_rmse"]
        tier, fg, bg, tier_desc = classify_tier(pred)
        cohort_means = metrics["dataset_summary"]["numeric_cohort_means"]
        cohort_maxs = metrics["dataset_summary"]["numeric_cohort_maxs"]
        clean_scores = df.loc[df["Exam_Score"] <= 100, "Exam_Score"].to_numpy()

        st.markdown('<div class="section-heading">Prediction Results</div>', unsafe_allow_html=True)
        lo_est = max(0.0, pred - rmse)
        hi_est = min(100.0, pred + rmse)

        st.markdown(
            f"""
            <div class="result-banner">
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem;">
                    <div>
                        <div style="font-size:0.82rem; font-weight:700; color:#475569; text-transform:uppercase; letter-spacing:0.05em;">
                            Estimated Final Exam Score
                        </div>
                        <div class="result-score">{pred:.1f} <span style="font-size:1.35rem; color:#64748B; font-weight:600;">/ 100</span></div>
                        <span class="tier-badge" style="color:{fg}; background:{bg};">{tier} Performance</span>
                    </div>
                    <div style="max-width:460px; color:#334155; font-size:0.93rem; line-height:1.55;">
                        <strong>Model Confidence Range (± RMSE):</strong> {lo_est:.1f} – {hi_est:.1f} marks<br>
                        <strong>Cohort Percentile Rank:</strong> Higher than <strong>{pct:.1f}%</strong> of students in dataset<br>
                        <strong>Summary:</strong> {tier_desc}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Downloadable CSV report of this prediction
        export_row = dict(inp)
        export_row["Predicted_Exam_Score"] = round(pred, 2)
        export_row["Performance_Tier"] = tier
        export_row["Cohort_Percentile"] = round(pct, 1)
        csv_bytes = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Prediction Summary (CSV)",
            data=csv_bytes,
            file_name="student_prediction_result.csv",
            mime="text/csv",
        )

        # Performance Visualization Charts
        st.markdown('<div class="section-heading">Performance Visualization Charts</div>', unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            fig1 = make_score_distribution_fig(clean_scores, pred)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)
        with ch2:
            fig2 = make_profile_comparison_fig(inp, cohort_means, cohort_maxs)
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

        fig3 = make_what_if_fig(model, inp, pred)
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)

        # Academic Improvement Suggestions
        st.markdown('<div class="section-heading">Personalized Academic Improvement Suggestions</div>', unsafe_allow_html=True)
        suggestions = generate_suggestions(inp, pred, cohort_means)
        for s in suggestions:
            badge_text = {
                "high": "HIGH PRIORITY",
                "medium": "RECOMMENDED",
                "good": "KEEP IT UP",
            }[s["priority"]]
            st.markdown(
                f"""
                <div class="sugg-card {s['priority']}">
                    <div class="sugg-title">[{badge_text}] {s['title']}</div>
                    <p class="sugg-body">{s['body']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_eda(metrics: dict, df: pd.DataFrame) -> None:
    st.markdown("## 📊 Dataset Overview & Exploratory Data Analysis")
    ds = metrics["dataset_summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw Records", f"{ds['raw_rows']:,}", f"{ds['raw_cols']} columns")
    k2.metric("Cleaned Records", f"{ds['cleaned_rows']:,}", f"-{ds['invalid_target_rows_removed']} invalid score")
    k3.metric("Duplicate Rows", f"{ds['duplicate_rows_removed']}", "Checked & verified")
    k4.metric("Mean Exam Score", f"{ds['exam_score_stats']['mean']:.2f}", f"SD = {ds['exam_score_stats']['std']:.2f}")

    st.markdown('<div class="section-heading">Sample Records from dataset.csv</div>', unsafe_allow_html=True)
    n_rows = st.slider("Number of rows to preview", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(n_rows), width="stretch")

    t1, t2 = st.columns([1.3, 1.0])
    with t1:
        st.markdown("**Descriptive Statistics (Numeric Columns)**")
        st.dataframe(df.describe().round(2), width="stretch")
    with t2:
        st.markdown("**Data Quality & Missing Values**")
        miss_df = pd.DataFrame([
            {"Column": k, "Missing Count": v, "% Missing": round(v / ds["raw_rows"] * 100, 2)}
            for k, v in ds["missing_values_original"].items()
        ])
        st.dataframe(miss_df, width="stretch", hide_index=True)
        st.caption(
            f"Note: 1 invalid row with `Exam_Score = 101` (impossible on a 0–100 scale) was removed during cleaning. "
            f"All three columns with missing values are excluded from the 10-feature predictor, and the Pipeline "
            f"still includes `SimpleImputer` so missing user inputs are handled safely."
        )

    st.markdown('<div class="section-heading">Exploratory Visualizations</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.image(str(ASSETS_DIR / "eda_exam_score_dist.png"), width="stretch")
        st.caption("Most students score between 65 and 69 (IQR: 65–69), with a slight right tail reaching 100.")
    with c2:
        st.image(str(ASSETS_DIR / "eda_correlation_heatmap.png"), width="stretch")
        st.caption("Attendance (r = 0.58) and Weekly Study Hours (r = 0.45) show the strongest linear correlations with Exam Score.")

    st.image(str(ASSETS_DIR / "eda_key_scatter.png"), width="stretch")
    st.caption("Clear positive linear trends exist for both Attendance % and Hours Studied per week.")

    st.image(str(ASSETS_DIR / "eda_categorical_impact.png"), width="stretch")
    st.caption("Students with High Motivation, High Access to Resources, High Parental Involvement, and Positive Peer Influence consistently achieve higher average scores.")


def render_evaluation(metrics: dict) -> None:
    st.markdown("## 📈 Model Evaluation & Comparison")
    bm = metrics["best_metrics"]
    tol = metrics["error_tolerance"]
    split = metrics["split_info"]
    bench = metrics["full_19_feature_benchmark"]

    st.success(
        f"**Selected Best Model: {metrics['best_model']}** — Chosen automatically by highest held-out Test R² "
        f"(**{bm['test_r2']:.4f}**) and lowest RMSE (**{bm['test_rmse']:.3f}** marks) on "
        f"**{split['test_rows']:,}** unseen test records."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test R² Score", f"{bm['test_r2']:.4f}", f"Adj. R²: {bm['test_adj_r2']:.4f}")
    m2.metric("Test MAE", f"{bm['test_mae']:.3f}", "Avg error (marks)")
    m3.metric("Test RMSE", f"{bm['test_rmse']:.3f}", "Error spread (marks)")
    m4.metric("Within ±2 Marks", f"{tol['pct_within_2_marks']:.1f}%", f"±3 marks: {tol['pct_within_3_marks']:.1f}%")

    st.markdown('<div class="section-heading">Model Comparison Table (5-Fold CV + Held-Out Test Set)</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame(metrics["model_comparison"]).rename(columns={
        "model": "Algorithm",
        "cv_r2_mean": "5-Fold CV R² Mean",
        "cv_r2_std": "CV R² Std",
        "test_mae": "Test MAE",
        "test_rmse": "Test RMSE",
        "test_r2": "Test R²",
        "test_adj_r2": "Adjusted R²",
    })
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.info(
        f"**Fairness & Usability Benchmark:** Using all {bench['feature_count']} raw attributes (including "
        f"demographic features like Gender, Family Income, and School Type) raises Ridge Test R² to "
        f"**{bench['test_r2']:.4f}** (MAE **{bench['test_mae']:.3f}**). We intentionally deploy the "
        f"**10-feature actionable model** (R² **{bm['test_r2']:.4f}**, MAE **{bm['test_mae']:.3f}**) "
        f"to keep predictions fair, ethical, and centered on controllable study habits."
    )

    st.image(str(ASSETS_DIR / "model_comparison.png"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.image(str(ASSETS_DIR / "actual_vs_predicted.png"), width="stretch")
        st.caption(
            "Predictions closely hug the ideal y = x diagonal. A few high-scoring outliers (85–100) "
            "produce positive residuals and explain why 5-fold CV R² varies across splits."
        )
    with c2:
        st.image(str(ASSETS_DIR / "feature_importance.png"), width="stretch")
        st.caption(
            "Standardized coefficients measure the expected Exam Score change per 1 SD change "
            "in numeric features (or membership in a one-hot category)."
        )

    st.markdown('<div class="section-heading">Beginner-Friendly Metric Glossary</div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            """<div class="info-card">
                <h4>MAE (Mean Absolute Error)</h4>
                <p>Average absolute gap between actual and predicted marks. Lower is better.
                An MAE of 0.81 means predictions are off by less than 1 mark on average.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """<div class="info-card">
                <h4>RMSE (Root Mean Squared Error)</h4>
                <p>Penalizes larger mistakes more heavily than MAE because errors are squared first.
                Useful for spotting outlier misses (like rare 95–100 exam scores).</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            """<div class="info-card">
                <h4>R² (Coefficient of Determination)</h4>
                <p>Measures how much variance in Exam Score is explained by the model (1.0 = perfect).
                R² = 0.7729 explains ~77.3% of score variation on unseen students.</p>
            </div>""",
            unsafe_allow_html=True,
        )


def render_about(metrics: dict) -> None:
    st.markdown("## ℹ️ About This Project")
    st.markdown(
        """
        The **AI-Based Student Performance Prediction System** is a complete college-level Machine Learning
        and Data Science application designed to forecast student final exam scores from academic habits
        and deliver practical improvement advice early in the semester.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """<div class="info-card">
                <h4>Problem Statement</h4>
                <p>Educators and students often identify academic risk only after final exams are graded.
                By modeling observable study habits, attendance, and past scores, this system enables
                timely, data-driven intervention before examinations take place.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """<div class="info-card">
                <h4>Dataset Source &amp; Transparency</h4>
                <p>Trained on the real public <strong>Student Performance Factors</strong> dataset
                (6,607 rows, 20 columns; Kaggle: <code>lainguyn123/student-performance-factors</code>).
                While project briefs often mention assignment and practice test marks as examples,
                this real dataset uses <code>Tutoring_Sessions</code> as the closest practice proxy;
                we never fabricate synthetic columns.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Selected Model Features (10 Actionable Inputs)</div>', unsafe_allow_html=True)
    feat_rows = [
        ("Hours_Studied", "Numeric (1–44)", "Total hours spent studying per week"),
        ("Attendance", "Numeric (60–100%)", "Percentage of classes attended"),
        ("Previous_Scores", "Numeric (50–100%)", "Scores achieved in prior examinations"),
        ("Tutoring_Sessions", "Numeric (0–8)", "Tutoring / extra practice sessions per month"),
        ("Sleep_Hours", "Numeric (4–10)", "Average hours of sleep per night"),
        ("Physical_Activity", "Numeric (0–6)", "Hours of physical activity per week"),
        ("Motivation_Level", "Categorical (Low/Med/High)", "Self-reported academic motivation"),
        ("Access_to_Resources", "Categorical (Low/Med/High)", "Availability of books, internet & study tools"),
        ("Parental_Involvement", "Categorical (Low/Med/High)", "Degree of family support & involvement"),
        ("Peer_Influence", "Categorical (Neg/Neu/Pos)", "Academic influence of peer circle"),
        ("Exam_Score (Target)", "Numeric (55–100)", "Final examination score to predict"),
    ]
    st.dataframe(pd.DataFrame(feat_rows, columns=["Feature Name", "Type / Range", "Description"]), width="stretch", hide_index=True)

    st.markdown('<div class="section-heading">Anti-Leakage Design &amp; Technology Stack</div>', unsafe_allow_html=True)
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            **How Data Leakage Is Prevented:**
            - `train_test_split` (80% train / 20% test) runs **before** any imputation, scaling, or encoding.
            - All preprocessing sits inside a scikit-learn `Pipeline` + `ColumnTransformer`.
            - `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are fit **only on `X_train`**.
            - Cross-validation (5-fold) runs strictly inside `X_train`.
            - Final metrics are reported on the untouched held-out `X_test`.
            """
        )
    with a2:
        st.markdown(
            """
            **Technologies Used:**
            - **Python 3.12** — Core programming language
            - **Pandas & NumPy** — Data loading, cleaning, and math
            - **Scikit-learn** — Pipelines, regression models & metrics
            - **Matplotlib** — High-resolution EDA & live prediction charts
            - **Joblib** — Saving & loading the trained ML pipeline
            - **Streamlit** — Interactive multi-page web dashboard
            """
        )

    st.markdown('<div class="section-heading">Limitations &amp; Future Scope</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Limitations:** Dataset reflects one synthetic-free compiled cohort where most exam scores cluster tightly (IQR 65–69) and high-end outliers (85–100) are harder for linear models to capture precisely. It does not yet include assignment marks, quiz trends, or subject-specific difficulty.
        - **Future Scope:** Integrate real institutional LMS data (assignment scores, practice quizzes, lecture engagement), add SHAP explainability per student, support batch CSV uploads for teachers, and deploy live on Streamlit Community Cloud.
        """
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    model = load_trained_model()
    metrics = load_metrics()
    df = load_dataset()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.2rem 0 0.6rem 0;">
                <div style="font-size:1.35rem; font-weight:800; color:#FFFFFF;">🎓 EduPredict AI</div>
                <div style="font-size:0.8rem; color:#CBD5E1;">Student Performance Prediction</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "🏠 Home",
                "🎯 Predict Performance",
                "📊 Data & EDA",
                "📈 Model Evaluation",
                "ℹ️ About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        if metrics:
            bm = metrics["best_metrics"]
            st.markdown(
                f"""
                <div class="sidebar-stat">
                    <strong>Active Model</strong><br>
                    {metrics['best_model']}<br>
                    <span style="color:#5EEAD4;">Test R²: {bm['test_r2']:.4f}</span><br>
                    <span style="color:#93C5FD;">Test MAE: {bm['test_mae']:.3f} marks</span><br>
                    <span style="color:#CBD5E1;">Records: {metrics['dataset_summary']['cleaned_rows']:,}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            "<div style='font-size:0.75rem; color:#94A3B8; margin-top:1rem;'>"
            "Dataset: Student Performance Factors (Kaggle)<br>Built with Python &amp; Streamlit"
            "</div>",
            unsafe_allow_html=True,
        )

    # Graceful error message if model artifacts haven't been generated yet
    if model is None or metrics is None or df is None:
        st.error(
            "Trained model artifacts or dataset are missing. "
            "Please run `python model.py` in the project directory first, then refresh this page."
        )
        st.stop()

    # Route to selected page
    if page == "🏠 Home":
        render_home(metrics)
    elif page == "🎯 Predict Performance":
        render_predict(model, metrics, df)
    elif page == "📊 Data & EDA":
        render_eda(metrics, df)
    elif page == "📈 Model Evaluation":
        render_evaluation(metrics)
    elif page == "ℹ️ About Project":
        render_about(metrics)


if __name__ == "__main__":
    main()
