"""
AI-Based Student Performance Prediction System — Model Training Pipeline
=========================================================================
This script performs the complete end-to-end machine learning workflow:
  1. Loads the real 'Student Performance Factors' dataset (dataset.csv).
  2. Performs data quality checks, cleaning, and exploratory analysis.
  3. Splits data into train/test sets FIRST to strictly prevent data leakage.
  4. Builds leak-free scikit-learn Pipelines (imputation + scaling + encoding).
  5. Trains and compares four regression algorithms using 5-fold CV & test set:
       - Linear Regression
       - Ridge Regression
       - Random Forest Regressor
       - Gradient Boosting Regressor
  6. Evaluates models using MAE, RMSE, R², and Adjusted R².
  7. Generates high-resolution EDA and evaluation charts in assets/.
  8. Saves the best trained pipeline (student_model.joblib) and metadata
     (model_metrics.json) for use by the Streamlit application (app.py).

Usage:
    python model.py
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures cleanly
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = BASE_DIR / "student_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

TARGET_COL = "Exam_Score"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Selected 10 actionable, fairness-conscious features for the student predictor.
# Demographic attributes (Gender, Family_Income, School_Type, etc.) are intentionally
# excluded from the prediction form to keep the tool fair, ethical, and focused on
# controllable study habits and academic support factors.
NUMERIC_FEATURES = [
    "Hours_Studied",       # Study hours per week
    "Attendance",          # Class attendance percentage (0-100)
    "Previous_Scores",     # Previous examination marks (0-100)
    "Tutoring_Sessions",   # Tutoring / extra practice sessions per month
    "Sleep_Hours",         # Average sleep hours per night
    "Physical_Activity",   # Physical activity hours per week
]

CATEGORICAL_FEATURES = [
    "Motivation_Level",      # Low / Medium / High
    "Access_to_Resources",   # Low / Medium / High
    "Parental_Involvement",  # Low / Medium / High
    "Peer_Influence",        # Negative / Neutral / Positive
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Consistent visual theme for all saved charts
PALETTE = {
    "navy": "#0F2744",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#64748B",
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#FFFFFF",
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load dataset.csv, inspect data quality, and remove invalid target records."""
    df_raw = pd.read_csv(csv_path)
    raw_rows, raw_cols = df_raw.shape

    # Record missing values across the FULL original dataset (before dropping anything)
    missing_counts = {
        col: int(cnt) for col, cnt in df_raw.isnull().sum().items() if cnt > 0
    }

    # Check exact duplicate rows
    duplicate_count = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().copy()

    # Check and remove impossible Exam_Score values outside the valid 0-100 scale
    invalid_target_mask = (df[TARGET_COL] < 0) | (df[TARGET_COL] > 100)
    invalid_target_rows = int(invalid_target_mask.sum())
    invalid_target_examples = df.loc[
        invalid_target_mask, ["Hours_Studied", "Attendance", "Previous_Scores", TARGET_COL]
    ].to_dict(orient="records")
    df = df.loc[~invalid_target_mask].reset_index(drop=True)

    # Also drop rows where the target itself is missing (cannot train on missing labels)
    missing_target_rows = int(df[TARGET_COL].isnull().sum())
    if missing_target_rows > 0:
        df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    data_summary = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "cleaned_rows": int(df.shape[0]),
        "cleaned_cols": int(df.shape[1]),
        "duplicate_rows_removed": duplicate_count,
        "invalid_target_rows_removed": invalid_target_rows,
        "invalid_target_examples": invalid_target_examples,
        "missing_target_rows_removed": missing_target_rows,
        "missing_values_original": missing_counts,
        "exam_score_stats": {
            "mean": round(float(df[TARGET_COL].mean()), 2),
            "median": round(float(df[TARGET_COL].median()), 2),
            "std": round(float(df[TARGET_COL].std()), 2),
            "min": int(df[TARGET_COL].min()),
            "max": int(df[TARGET_COL].max()),
            "q25": round(float(df[TARGET_COL].quantile(0.25)), 2),
            "q75": round(float(df[TARGET_COL].quantile(0.75)), 2),
        },
        "numeric_cohort_means": {
            col: round(float(df[col].mean()), 2) for col in NUMERIC_FEATURES
        },
        "numeric_cohort_mins": {
            col: int(df[col].min()) for col in NUMERIC_FEATURES
        },
        "numeric_cohort_maxs": {
            col: int(df[col].max()) for col in NUMERIC_FEATURES
        },
        "numeric_correlations": {
            col: round(float(val), 4)
            for col, val in df.select_dtypes("number").corr()[TARGET_COL]
            .sort_values(ascending=False)
            .items()
        },
    }
    return df, data_summary


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer.
    Because it lives inside the Pipeline, all imputation, scaling, and encoding
    statistics are learned STRICTLY from X_train — preventing data leakage.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def adjusted_r2(r2: float, n_samples: int, n_features: int) -> float:
    """Compute Adjusted R² score to account for the number of predictors."""
    return 1.0 - (1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1)


def generate_eda_charts(df: pd.DataFrame) -> None:
    """Create and save clean exploratory data analysis charts."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Distribution of Final Exam Scores
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    scores = df[TARGET_COL]
    ax.hist(scores, bins=28, color=PALETTE["blue"], edgecolor="white", alpha=0.88, linewidth=0.8)
    mean_val = scores.mean()
    median_val = scores.median()
    ax.axvline(mean_val, color=PALETTE["coral"], linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color=PALETTE["teal"], linestyle="-.", linewidth=2, label=f"Median: {median_val:.1f}")
    ax.set_title("Distribution of Student Final Exam Scores (n = 6,606)", fontsize=13, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.set_xlabel("Final Exam Score (out of 100)", fontsize=10.5, color=PALETTE["navy"])
    ax.set_ylabel("Number of Students", fontsize=10.5, color=PALETTE["navy"])
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_exam_score_dist.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation Heatmap (numeric features)
    num_df = df[NUMERIC_FEATURES + [TARGET_COL]]
    corr = num_df.corr()
    labels = [c.replace("_", "\n") for c in corr.columns]

    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=160)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["navy"])
    ax.set_yticklabels(labels, fontsize=9, color=PALETTE["navy"])
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else PALETTE["navy"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)", fontsize=9.5, color=PALETTE["navy"])
    ax.set_title("Correlation Matrix of Numeric Features", fontsize=13, fontweight="bold", color=PALETTE["navy"], pad=12)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Key Feature Relationships: Attendance & Study Hours vs Exam Score
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=160)
    sample_df = df.sample(n=min(1500, len(df)), random_state=RANDOM_STATE)

    # Left: Attendance vs Exam Score
    ax1 = axes[0]
    ax1.scatter(sample_df["Attendance"], sample_df[TARGET_COL], alpha=0.35, s=18, color=PALETTE["teal"], edgecolors="none")
    m1, b1 = np.polyfit(df["Attendance"], df[TARGET_COL], 1)
    xs1 = np.linspace(df["Attendance"].min(), df["Attendance"].max(), 100)
    ax1.plot(xs1, m1 * xs1 + b1, color=PALETTE["coral"], linewidth=2.2, label=f"Trend (r = {df['Attendance'].corr(df[TARGET_COL]):.2f})")
    ax1.set_title("Attendance % vs Final Exam Score", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax1.set_xlabel("Attendance (%)", fontsize=10, color=PALETTE["navy"])
    ax1.set_ylabel("Final Exam Score", fontsize=10, color=PALETTE["navy"])
    ax1.grid(alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: Study Hours vs Exam Score
    ax2 = axes[1]
    ax2.scatter(sample_df["Hours_Studied"], sample_df[TARGET_COL], alpha=0.35, s=18, color=PALETTE["blue"], edgecolors="none")
    m2, b2 = np.polyfit(df["Hours_Studied"], df[TARGET_COL], 1)
    xs2 = np.linspace(df["Hours_Studied"].min(), df["Hours_Studied"].max(), 100)
    ax2.plot(xs2, m2 * xs2 + b2, color=PALETTE["coral"], linewidth=2.2, label=f"Trend (r = {df['Hours_Studied'].corr(df[TARGET_COL]):.2f})")
    ax2.set_title("Weekly Study Hours vs Final Exam Score", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xlabel("Hours Studied per Week", fontsize=10, color=PALETTE["navy"])
    ax2.set_ylabel("Final Exam Score", fontsize=10, color=PALETTE["navy"])
    ax2.grid(alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.suptitle("Top Academic Predictors (1,500 Sampled Points Shown; Trend Fit on Full Cohort)", fontsize=10.5, color=PALETTE["slate"], y=1.02)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_key_scatter.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Categorical Feature Impact (Average Exam Score by Level)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2), dpi=160)
    orders = {
        "Motivation_Level": ["Low", "Medium", "High"],
        "Access_to_Resources": ["Low", "Medium", "High"],
        "Parental_Involvement": ["Low", "Medium", "High"],
        "Peer_Influence": ["Negative", "Neutral", "Positive"],
    }
    colors = [PALETTE["amber"], PALETTE["blue"], PALETTE["teal"]]
    for ax, col in zip(axes.flatten(), CATEGORICAL_FEATURES):
        order = orders[col]
        means = df.groupby(col)[TARGET_COL].mean().reindex(order)
        bars = ax.bar(order, means.values, color=colors, width=0.58, edgecolor="white", linewidth=1)
        ax.set_ylim(means.min() - 2.0, means.max() + 1.5)
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold", color=PALETTE["navy"])
        ax.set_ylabel("Avg Exam Score", fontsize=9.5, color=PALETTE["navy"])
        ax.grid(axis="y", alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, means.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    fig.suptitle("Average Exam Score Across Key Habit & Support Categories", fontsize=13, fontweight="bold", color=PALETTE["navy"], y=1.01)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_categorical_impact.png", bbox_inches="tight")
    plt.close(fig)


def generate_evaluation_charts(
    results: list[dict],
    best_model_name: str,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
    feature_importance: list[dict],
) -> None:
    """Create and save model comparison, actual-vs-predicted, and feature importance charts."""
    # 1. Model Comparison Bar Chart (R², RMSE, MAE)
    names = [r["model"] for r in results]
    r2_vals = [r["test_r2"] for r in results]
    mae_vals = [r["test_mae"] for r in results]
    rmse_vals = [r["test_rmse"] for r in results]
    bar_colors = [PALETTE["teal"] if n == best_model_name else PALETTE["blue"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1), dpi=160)
    metrics_spec = [
        ("Test R² Score (Higher is Better)", r2_vals, "{:.4f}", (0.0, 1.0)),
        ("Test MAE (Lower is Better)", mae_vals, "{:.3f}", None),
        ("Test RMSE (Lower is Better)", rmse_vals, "{:.3f}", None),
    ]
    for ax, (title, vals, fmt, ylim) in zip(axes, metrics_spec):
        bars = ax.barh(names, vals, color=bar_colors, height=0.55, edgecolor="white")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=10)
        if ylim:
            ax.set_xlim(ylim)
        else:
            ax.set_xlim(0, max(vals) * 1.28)
        ax.grid(axis="x", alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=9)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, fmt.format(v), va="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    fig.suptitle(f"Model Evaluation Comparison on Held-Out Test Set (Best: {best_model_name})", fontsize=12.5, fontweight="bold", color=PALETTE["navy"], y=1.02)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Actual vs Predicted & Residual Plot
    residuals = y_test.values - y_pred_best
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=160)

    ax1 = axes[0]
    ax1.scatter(y_test.values, y_pred_best, alpha=0.4, s=18, color=PALETTE["blue"], edgecolors="none")
    mn = min(y_test.min(), y_pred_best.min()) - 1
    mx = max(y_test.max(), y_pred_best.max()) + 1
    ax1.plot([mn, mx], [mn, mx], color=PALETTE["coral"], linestyle="--", linewidth=2, label="Perfect Prediction (y = x)")
    ax1.set_title(f"Actual vs Predicted ({best_model_name})", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax1.set_xlabel("Actual Exam Score", fontsize=10, color=PALETTE["navy"])
    ax1.set_ylabel("Predicted Exam Score", fontsize=10, color=PALETTE["navy"])
    ax1.grid(alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    ax2 = axes[1]
    ax2.scatter(y_pred_best, residuals, alpha=0.4, s=18, color=PALETTE["teal"], edgecolors="none")
    ax2.axhline(0, color=PALETTE["coral"], linestyle="--", linewidth=2)
    ax2.set_title("Residuals vs Predicted Scores", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xlabel("Predicted Exam Score", fontsize=10, color=PALETTE["navy"])
    ax2.set_ylabel("Residual (Actual − Predicted)", fontsize=10, color=PALETTE["navy"])
    ax2.grid(alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Coefficients / Importance Chart (top 12 encoded features)
    top_feats = feature_importance[:12]
    f_names = [f["feature"].replace("_", " ") for f in top_feats]
    f_vals = [f["value"] for f in top_feats]
    f_colors = [PALETTE["teal"] if v >= 0 else PALETTE["coral"] for v in f_vals]

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=160)
    bars = ax.barh(f_names, f_vals, color=f_colors, height=0.62, edgecolor="white")
    ax.invert_yaxis()
    ax.axvline(0, color=PALETTE["navy"], linewidth=0.9)
    metric_label = "Standardized Coefficient Impact (Exam Score Points)" if any(v < 0 for v in f_vals) else "Feature Importance"
    ax.set_title(f"Top Drivers of Predicted Score ({best_model_name})", fontsize=12.5, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.set_xlabel(metric_label, fontsize=10, color=PALETTE["navy"])
    ax.grid(axis="x", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    span = max(abs(min(f_vals)), abs(max(f_vals))) * 0.22
    ax.set_xlim(min(0, min(f_vals) - span), max(f_vals) + span)
    for bar, v in zip(bars, f_vals):
        ha = "left" if v >= 0 else "right"
        offset = span * 0.08 if v >= 0 else -span * 0.08
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}" if any(x < 0 for x in f_vals) else f"{v:.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def extract_feature_importance(pipeline: Pipeline) -> list[dict]:
    """Extract clean feature names and coefficients/importances from a fitted Pipeline."""
    pre: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    raw_names = pre.get_feature_names_out()
    clean_names = [
        n.replace("num__", "").replace("cat__", "") for n in raw_names
    ]

    if hasattr(estimator, "coef_"):
        values = estimator.coef_
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        return []

    pairs = [
        {"feature": name, "value": round(float(val), 4)}
        for name, val in zip(clean_names, values)
    ]
    pairs.sort(key=lambda item: abs(item["value"]), reverse=True)
    return pairs


def train_and_evaluate(df: pd.DataFrame, data_summary: dict) -> dict:
    """Split data, train 4 candidate regression pipelines, evaluate, and save artifacts."""
    X = df[ALL_MODEL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    # Step 1: Split data BEFORE any preprocessing to guarantee ZERO data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.06, max_depth=4, random_state=RANDOM_STATE
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_results = []
    fitted_pipelines = {}
    test_predictions = {}

    print("\n" + "=" * 78)
    print("TRAINING & EVALUATING REGRESSION MODELS (5-Fold CV on Train + Held-Out Test)")
    print("=" * 78)

    for name, estimator in candidate_models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", estimator),
        ])

        # Cross-validation strictly inside training data (no test leakage!)
        cv_r2_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)

        # Fit on full training fold and evaluate on untouched test set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_pred_clipped = np.clip(y_pred, 0.0, 100.0)

        mae = mean_absolute_error(y_test, y_pred_clipped)
        rmse = root_mean_squared_error(y_test, y_pred_clipped)
        r2 = r2_score(y_test, y_pred_clipped)
        adj_r2 = adjusted_r2(r2, len(y_test), len(ALL_MODEL_FEATURES))

        row = {
            "model": name,
            "cv_r2_mean": round(float(cv_r2_scores.mean()), 4),
            "cv_r2_std": round(float(cv_r2_scores.std()), 4),
            "test_mae": round(float(mae), 4),
            "test_rmse": round(float(rmse), 4),
            "test_r2": round(float(r2), 4),
            "test_adj_r2": round(float(adj_r2), 4),
        }
        comparison_results.append(row)
        fitted_pipelines[name] = pipeline
        test_predictions[name] = y_pred_clipped

        print(
            f"{name:28s} | CV R²: {row['cv_r2_mean']:.4f} ± {row['cv_r2_std']:.4f} "
            f"| Test R²: {row['test_r2']:.4f} | MAE: {row['test_mae']:.3f} | RMSE: {row['test_rmse']:.3f}"
        )

    # Also record a transparent benchmark comparison with ALL 19 features (for report discussion)
    all_19_cols = [c for c in df.columns if c != TARGET_COL]
    X19_train, X19_test, y19_train, y19_test = train_test_split(
        df[all_19_cols], y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    num19 = df[all_19_cols].select_dtypes("number").columns.tolist()
    cat19 = [c for c in all_19_cols if c not in num19]
    pipe19 = Pipeline([
        ("preprocessor", build_preprocessor(num19, cat19)),
        ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
    ])
    pipe19.fit(X19_train, y19_train)
    pred19 = np.clip(pipe19.predict(X19_test), 0.0, 100.0)
    full_19_benchmark = {
        "feature_count": len(all_19_cols),
        "model": "Ridge Regression (All 19 Features)",
        "test_r2": round(float(r2_score(y19_test, pred19)), 4),
        "test_mae": round(float(mean_absolute_error(y19_test, pred19)), 4),
        "test_rmse": round(float(root_mean_squared_error(y19_test, pred19)), 4),
    }

    # Select best model by highest Test R² (tie-break: lowest Test RMSE)
    comparison_results.sort(key=lambda r: (-r["test_r2"], r["test_rmse"]))
    best_row = comparison_results[0]
    best_name = best_row["model"]
    best_pipeline = fitted_pipelines[best_name]
    best_preds = test_predictions[best_name]

    feature_importance = extract_feature_importance(best_pipeline)

    # Compute exact prediction error bands for practical confidence interval display
    residuals = np.abs(y_test.values - best_preds)
    pct_within_2 = round(float(np.mean(residuals <= 2.0) * 100), 1)
    pct_within_3 = round(float(np.mean(residuals <= 3.0) * 100), 1)

    print("-" * 78)
    print(f"BEST MODEL SELECTED: {best_name} (Test R² = {best_row['test_r2']:.4f}, RMSE = {best_row['test_rmse']:.3f})")
    print(f"Predictions within ±2 marks: {pct_within_2}% | within ±3 marks: {pct_within_3}%")
    print(f"Full 19-feature fairness benchmark (Ridge): R² = {full_19_benchmark['test_r2']:.4f}, MAE = {full_19_benchmark['test_mae']:.3f}")
    print("=" * 78)

    # Save best trained pipeline
    joblib.dump(best_pipeline, MODEL_PATH)

    # Generate evaluation charts
    generate_evaluation_charts(comparison_results, best_name, y_test, best_preds, feature_importance)

    # Build metadata JSON for app.py and report verification
    metrics_payload = {
        "dataset_summary": data_summary,
        "split_info": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": 5,
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "total_selected": len(ALL_MODEL_FEATURES),
        },
        "best_model": best_name,
        "best_metrics": best_row,
        "error_tolerance": {
            "pct_within_2_marks": pct_within_2,
            "pct_within_3_marks": pct_within_3,
        },
        "model_comparison": comparison_results,
        "full_19_feature_benchmark": full_19_benchmark,
        "feature_importance": feature_importance,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def main() -> None:
    print("Loading and cleaning dataset:", DATA_PATH)
    df, data_summary = load_and_clean_data(DATA_PATH)
    print(
        f"Loaded {data_summary['raw_rows']} rows x {data_summary['raw_cols']} cols | "
        f"Removed {data_summary['duplicate_rows_removed']} duplicates and "
        f"{data_summary['invalid_target_rows_removed']} invalid target row(s) -> "
        f"{data_summary['cleaned_rows']} clean rows ready."
    )
    print("Generating EDA charts in assets/ ...")
    generate_eda_charts(df)

    metrics = train_and_evaluate(df, data_summary)
    print(f"\nSaved trained pipeline -> {MODEL_PATH.name}")
    print(f"Saved metrics metadata -> {METRICS_PATH.name}")
    print(f"Saved visualization PNGs -> {ASSETS_DIR.name}/")
    print(f"Best model ready: {metrics['best_model']}")


if __name__ == "__main__":
    main()
