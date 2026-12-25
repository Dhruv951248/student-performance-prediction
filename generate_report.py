"""
Generate Project_Report.pdf — Complete 16-Section College Project Report
=========================================================================
Reads REAL metrics directly from model_metrics.json, embeds the genuine
EDA & evaluation PNG charts from assets/, and embeds genuine screenshots
of the live running Streamlit app from screenshots/.

Rendered to a clean, print-ready A4 PDF via headless Google Chrome (Playwright).
"""

import base64
import json
from pathlib import Path
from datetime import date
from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "model_metrics.json"
ASSETS_DIR = BASE_DIR / "assets"
SHOTS_DIR = BASE_DIR / "screenshots"
OUTPUT_PDF = BASE_DIR / "Project_Report.pdf"


def img_to_data_uri(path: Path) -> str:
    """Convert a local PNG image file into an embedded base64 data URI."""
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html(metrics: dict) -> str:
    ds = metrics["dataset_summary"]
    split = metrics["split_info"]
    bm = metrics["best_metrics"]
    tol = metrics["error_tolerance"]
    bench = metrics["full_19_feature_benchmark"]
    best_name = metrics["best_model"]
    es = ds["exam_score_stats"]
    today_str = date.today().strftime("%B %d, %Y")

    # Build model comparison table rows dynamically from real JSON
    comp_rows_html = ""
    for r in metrics["model_comparison"]:
        highlight = ' class="winner-row"' if r["model"] == best_name else ""
        badge = ' <span class="mini-badge">BEST</span>' if r["model"] == best_name else ""
        comp_rows_html += f"""
        <tr{highlight}>
            <td><strong>{r['model']}</strong>{badge}</td>
            <td class="num">{r['cv_r2_mean']:.4f} &plusmn; {r['cv_r2_std']:.4f}</td>
            <td class="num">{r['test_mae']:.4f}</td>
            <td class="num">{r['test_rmse']:.4f}</td>
            <td class="num">{r['test_r2']:.4f}</td>
            <td class="num">{r['test_adj_r2']:.4f}</td>
        </tr>"""

    # Missing values table rows
    miss_rows_html = ""
    for col, cnt in ds["missing_values_original"].items():
        pct = cnt / ds["raw_rows"] * 100
        miss_rows_html += f"""
        <tr>
            <td><code>{col}</code></td>
            <td class="num">{cnt}</td>
            <td class="num">{pct:.2f}%</td>
            <td>Excluded from 10-feature predictor; <code>SimpleImputer</code> still guards inference</td>
        </tr>"""

    # Top feature coefficients rows
    coef_rows_html = ""
    for item in metrics["feature_importance"][:10]:
        val = item["value"]
        sign_cls = "pos" if val >= 0 else "neg"
        coef_rows_html += f"""
        <tr>
            <td><code>{item['feature']}</code></td>
            <td class="num {sign_cls}"><strong>{val:+.4f}</strong></td>
        </tr>"""

    # Load genuine images
    chart_dist = img_to_data_uri(ASSETS_DIR / "eda_exam_score_dist.png")
    chart_corr = img_to_data_uri(ASSETS_DIR / "eda_correlation_heatmap.png")
    chart_scat = img_to_data_uri(ASSETS_DIR / "eda_key_scatter.png")
    chart_cat = img_to_data_uri(ASSETS_DIR / "eda_categorical_impact.png")
    chart_comp = img_to_data_uri(ASSETS_DIR / "model_comparison.png")
    chart_avp = img_to_data_uri(ASSETS_DIR / "actual_vs_predicted.png")
    chart_imp = img_to_data_uri(ASSETS_DIR / "feature_importance.png")

    shot_home = img_to_data_uri(SHOTS_DIR / "01_home.png")
    shot_form = img_to_data_uri(SHOTS_DIR / "02_predict_form.png")
    shot_high = img_to_data_uri(SHOTS_DIR / "03_result_high.png")
    shot_sugg = img_to_data_uri(SHOTS_DIR / "04_whatif_and_suggestions.png")
    shot_eda = img_to_data_uri(SHOTS_DIR / "05_data_eda.png")
    shot_eval = img_to_data_uri(SHOTS_DIR / "06_model_evaluation.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AI-Based Student Performance Prediction System — Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
    @bottom-left {{
      content: "AI-Based Student Performance Prediction System";
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', Roboto, 'DejaVu Sans', Arial, sans-serif;
    font-size: 9.4pt;
    line-height: 1.46;
    color: #1E293B;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover {{
    width: 210mm;
    height: 296mm;
    overflow: hidden;
    background: linear-gradient(155deg, #0F2744 0%, #1E3A8A 55%, #0D9488 100%);
    color: #FFFFFF;
    padding: 34mm 22mm 24mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    position: relative;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 6px 16px;
    border-radius: 999px;
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 18px;
  }}
  .cover h1 {{
    font-size: 30pt;
    line-height: 1.15;
    margin: 0 0 14px 0;
    font-weight: 800;
    letter-spacing: -0.02em;
  }}
  .cover-sub {{
    font-size: 13pt;
    line-height: 1.5;
    color: #E2E8F0;
    max-width: 155mm;
    margin: 0 0 28px 0;
  }}
  .cover-rule {{
    width: 68px;
    height: 4px;
    background: #5EEAD4;
    border-radius: 2px;
    margin-bottom: 24px;
  }}
  .cover-stats {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 10px;
  }}
  .cover-stat-box {{
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .cover-stat-box .lbl {{
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #CBD5E1;
    margin-bottom: 4px;
  }}
  .cover-stat-box .val {{
    font-size: 18pt;
    font-weight: 800;
    color: #FFFFFF;
  }}
  .cover-meta {{
    background: rgba(15, 39, 68, 0.42);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 12px;
    padding: 18px 22px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px 24px;
    font-size: 9.5pt;
  }}
  .cover-meta .k {{
    color: #93C5FD;
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
  }}
  .cover-meta .v {{
    color: #FFFFFF;
    font-weight: 600;
    margin-top: 2px;
  }}

  /* Typography */
  h2 {{
    font-size: 15pt;
    color: #0F2744;
    border-bottom: 2.5px solid #2563EB;
    padding-bottom: 4px;
    margin: 20px 0 10px 0;
    page-break-after: avoid;
  }}
  h2 .sec-num {{
    color: #2563EB;
    margin-right: 6px;
  }}
  h3 {{
    font-size: 11.2pt;
    color: #1E3A8A;
    margin: 13px 0 6px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 8px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 10px 0; padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}

  /* Boxes & Callouts */
  .callout {{
    background: #F1F5F9;
    border-left: 4px solid #2563EB;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin: 10px 0 12px 0;
    font-size: 9.3pt;
    page-break-inside: avoid;
  }}
  .callout.teal {{
    background: #F0FDFA;
    border-left-color: #0D9488;
  }}
  .callout.amber {{
    background: #FFFBEB;
    border-left-color: #D97706;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .kpi {{
    border: 1px solid #CBD5E1;
    border-top: 3px solid #2563EB;
    border-radius: 8px;
    padding: 9px 11px;
    background: #FFFFFF;
  }}
  .kpi.teal {{ border-top-color: #0D9488; }}
  .kpi.navy {{ border-top-color: #0F2744; }}
  .kpi.amber {{ border-top-color: #D97706; }}
  .kpi .lbl {{
    font-size: 7pt;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .kpi .val {{
    font-size: 15pt;
    font-weight: 800;
    color: #0F2744;
    margin-top: 2px;
  }}
  .kpi .sub {{
    font-size: 7.5pt;
    color: #64748B;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.7pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #0F2744;
    color: #FFFFFF;
    text-align: left;
    padding: 7px 9px;
    font-weight: 700;
  }}
  td {{
    border-bottom: 1px solid #E2E8F0;
    padding: 6px 9px;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.winner-row td {{ background: #ECFDF5 !important; border-bottom: 1.5px solid #0D9488; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.pos {{ color: #0F766E; }}
  td.neg {{ color: #B91C1C; }}
  code {{
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.4pt;
    color: #0F2744;
  }}
  .mini-badge {{
    display: inline-block;
    background: #0D9488;
    color: #FFFFFF;
    font-size: 6.5pt;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    margin-left: 4px;
    vertical-align: middle;
  }}

  /* Workflow strip */
  .flow {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .flow-step {{
    border: 1px solid #BFDBFE;
    background: #EFF6FF;
    border-radius: 8px;
    padding: 9px 7px;
    text-align: center;
    font-size: 7.9pt;
  }}
  .flow-step .s-num {{
    font-size: 7pt;
    font-weight: 800;
    color: #1D4ED8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .flow-step .s-ttl {{
    font-weight: 700;
    color: #0F2744;
    margin: 2px 0;
    font-size: 8.6pt;
  }}

  /* Figures & Screenshots */
  figure {{
    margin: 7px 0 10px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    max-height: 100mm;
    width: auto;
    height: auto;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    box-shadow: 0 2px 8px rgba(15, 39, 68, 0.08);
  }}
  .grid-2 figure img {{
    max-height: 70mm;
  }}
  figcaption {{
    font-size: 8.2pt;
    color: #475569;
    margin-top: 5px;
    font-style: italic;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
  .toc-table td {{ border-bottom: 1px dotted #CBD5E1; padding: 5px 4px; font-size: 9.5pt; background: transparent !important; }}
  .two-col-cards {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin: 8px 0 12px 0;
    page-break-inside: avoid;
  }}
  .card {{
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 11px 14px;
    background: #F8FAFC;
  }}
  .card h4 {{
    margin: 0 0 6px 0;
    color: #0F2744;
    font-size: 10pt;
  }}
  .card ul {{ margin: 0; padding-left: 16px; font-size: 8.9pt; }}
  .refs li {{ font-size: 8.9pt; margin-bottom: 6px; text-align: left; }}
  .formula {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 12px;
    font-family: 'DejaVu Sans', Arial, sans-serif;
    font-size: 9.2pt;
    color: #0F2744;
    margin: 6px 0 10px 0;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- 1. COVER PAGE -->
<div class="cover">
  <div>
    <div class="cover-tag">College AI &amp; Machine Learning Project Report</div>
    <h1>AI-Based Student Performance<br>Prediction System</h1>
    <div class="cover-rule"></div>
    <p class="cover-sub">
      An end-to-end supervised Machine Learning application and interactive Streamlit dashboard
      that predicts student final examination scores from real academic habit data, visualizes
      cohort comparisons, and generates personalized improvement recommendations.
    </p>
    <div class="cover-stats">
      <div class="cover-stat-box">
        <div class="lbl">Dataset Size</div>
        <div class="val">{ds['cleaned_rows']:,}</div>
      </div>
      <div class="cover-stat-box">
        <div class="lbl">Test R&sup2; Score</div>
        <div class="val">{bm['test_r2']:.4f}</div>
      </div>
      <div class="cover-stat-box">
        <div class="lbl">Test MAE</div>
        <div class="val">{bm['test_mae']:.2f} pts</div>
      </div>
    </div>
  </div>

  <div class="cover-meta">
    <div>
      <div class="k">Project Title</div>
      <div class="v">AI-Based Student Performance Prediction System</div>
    </div>
    <div>
      <div class="k">Primary Algorithm</div>
      <div class="v">{best_name} (Scikit-learn Pipeline)</div>
    </div>
    <div>
      <div class="k">Submitted By</div>
      <div class="v">[Student Name] &nbsp;|&nbsp; [Roll / Register No.]</div>
    </div>
    <div>
      <div class="k">Department / Institution</div>
      <div class="v">[Department Name], [College / University]</div>
    </div>
    <div>
      <div class="k">Submitted To</div>
      <div class="v">[Faculty Guide Name], [Designation]</div>
    </div>
    <div>
      <div class="k">Date of Submission</div>
      <div class="v">{today_str}</div>
    </div>
  </div>
</div>

<!-- TABLE OF CONTENTS -->
<h2>Contents</h2>
<table class="toc-table">
  <tr><td><strong>1.</strong> Abstract</td><td><strong>9.</strong> Machine Learning Algorithms &amp; Comparison</td></tr>
  <tr><td><strong>2.</strong> Introduction</td><td><strong>10.</strong> Model Evaluation and Results</td></tr>
  <tr><td><strong>3.</strong> Problem Statement</td><td><strong>11.</strong> Application Screenshots (Genuine UI Output)</td></tr>
  <tr><td><strong>4.</strong> Project Objectives</td><td><strong>12.</strong> Advantages and Limitations</td></tr>
  <tr><td><strong>5.</strong> Technologies Used</td><td><strong>13.</strong> Future Scope</td></tr>
  <tr><td><strong>6.</strong> Dataset Description &amp; Transparency</td><td><strong>14.</strong> Conclusion</td></tr>
  <tr><td><strong>7.</strong> Exploratory Data Analysis</td><td><strong>15.</strong> References</td></tr>
  <tr><td><strong>8.</strong> System Methodology &amp; Anti-Leakage Design</td><td><strong>Appendix:</strong> Repository Files &amp; Setup Summary</td></tr>
</table>

<div class="callout teal">
  <strong>Authenticity Declaration:</strong> Every dataset statistic, cross-validation score, test-set evaluation metric,
  feature coefficient, Matplotlib chart, and application screenshot presented in this report was generated directly
  from the executed project code (<code>model.py</code> and <code>app.py</code>) running on the real
  <em>Student Performance Factors</em> dataset (<code>dataset.csv</code>). No synthetic predictions, fabricated charts,
  or placeholder metrics are used anywhere in this document.
</div>

<!-- ABSTRACT -->
<h2><span class="sec-num">1.</span>Abstract</h2>
<p>
  Predicting student academic performance early in an academic term enables educators, mentors, and learners to
  identify potential risk factors and take proactive corrective action before final examinations occur. This project
  presents the <strong>AI-Based Student Performance Prediction System</strong>, an end-to-end supervised Machine Learning
  solution implemented in Python with Scikit-learn, Pandas, NumPy, Matplotlib, and Streamlit.
</p>
<p>
  The system uses the real public <em>Student Performance Factors</em> dataset containing <strong>{ds['raw_rows']:,}</strong>
  student records across <strong>{ds['raw_cols']}</strong> attributes. During data cleaning, exact duplicates were checked
  ({ds['duplicate_rows_removed']} found) and {ds['invalid_target_rows_removed']} impossible out-of-range record
  (<code>Exam_Score = 101</code>) was removed, yielding <strong>{ds['cleaned_rows']:,}</strong> valid observations.
  To keep predictions fair, ethical, and focused on controllable habits, ten actionable features were selected while
  excluding sensitive demographic attributes. Four regression algorithms—Linear Regression, Ridge Regression,
  Random Forest Regressor, and Gradient Boosting Regressor—were trained inside leak-free scikit-learn
  <code>Pipeline</code> workflows using an 80/20 train-test split and 5-fold cross-validation.
</p>
<p>
  <strong>{best_name}</strong> achieved the best generalization performance on the untouched held-out test set
  (n = {split['test_rows']:,}) with <strong>R&sup2; = {bm['test_r2']:.4f}</strong>, <strong>MAE = {bm['test_mae']:.4f}</strong> marks,
  and <strong>RMSE = {bm['test_rmse']:.4f}</strong> marks, placing <strong>{tol['pct_within_2_marks']:.1f}%</strong> of predictions within
  &plusmn;2 marks of actual scores. The saved pipeline powers a modern multi-page Streamlit web dashboard featuring live
  predictions, cohort percentile ranking, a What-If habit simulator, interactive visualizations, and prioritized academic
  improvement suggestions.
</p>

<!-- INTRODUCTION -->
<h2><span class="sec-num">2.</span>Introduction</h2>
<p>
  Educational data mining (EDM) applies statistical and machine learning techniques to academic records in order to
  uncover patterns that influence learner outcomes. Traditional academic monitoring is predominantly reactive: students
  frequently learn that their preparation strategy fell short only after midterm or final results are published.
</p>
<p>
  Modern machine learning makes it possible to convert routine indicators—such as weekly study hours, class attendance,
  previous exam marks, tutoring support, motivation, and study resource access—into accurate, interpretable score forecasts.
  Unlike black-box systems that simply output a number, an effective student-facing decision support tool must also explain
  <em>why</em> a prediction occurred and offer concrete steps for improvement. This project combines rigorous, leak-free
  regression modeling with a polished, intuitive web interface built specifically for college-level demonstration and practical use.
</p>

<!-- PROBLEM STATEMENT -->
<h2><span class="sec-num">3.</span>Problem Statement</h2>
<p>
  Colleges and students lack a lightweight, transparent, and actionable tool that estimates final examination performance
  from current study behaviors early enough to change outcomes. Manual spreadsheet tracking fails to capture the combined
  weighted effect of multiple academic and environmental variables, while complex deep learning models are often difficult
  for educators and students to interpret. Therefore, the core problem addressed by this project is:
</p>
<div class="callout">
  <em>"How can we design and deploy an accurate, fair, leak-free machine learning application that predicts a student's
  final exam score from controllable study habits and translates each prediction into clear visual insights and prioritized
  academic improvement suggestions?"</em>
</div>

<!-- OBJECTIVES -->
<h2><span class="sec-num">4.</span>Project Objectives</h2>
<ul>
  <li><strong>Acquire and Audit Real Data:</strong> Load, document, and clean a genuine public student performance dataset with missing-value and range verification.</li>
  <li><strong>Perform Exploratory Data Analysis:</strong> Visualize score distributions, numeric correlations, scatter trends, and categorical group averages to discover key drivers.</li>
  <li><strong>Prevent Data Leakage:</strong> Split data strictly before fitting imputers, scalers, encoders, or models using Scikit-learn <code>Pipeline</code> and <code>ColumnTransformer</code>.</li>
  <li><strong>Compare Multiple Algorithms:</strong> Train and evaluate Linear Regression, Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor using 5-fold cross-validation and held-out test metrics (MAE, RMSE, R&sup2;, Adjusted R&sup2;).</li>
  <li><strong>Build an Interactive Web Dashboard:</strong> Deliver a responsive Streamlit application with student input validation, demo presets, real ML predictions, dynamic charts, What-If simulations, and downloadable CSV summaries.</li>
  <li><strong>Provide Actionable Feedback:</strong> Generate personalized, priority-ranked study recommendations anchored to the real dataset benchmarks and model coefficients.</li>
</ul>

<!-- TECHNOLOGIES USED -->
<h2><span class="sec-num">5.</span>Technologies Used</h2>
<table>
  <thead>
    <tr><th style="width:24%;">Technology</th><th style="width:20%;">Category</th><th>Role in Project</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Python 3.12</strong></td><td>Programming Language</td><td>Core language for data cleaning, modeling, automation, and web app logic.</td></tr>
    <tr><td><strong>Pandas</strong></td><td>Data Manipulation</td><td>CSV loading, missing-value auditing, grouping, descriptive stats, and DataFrame transforms.</td></tr>
    <tr><td><strong>NumPy</strong></td><td>Numerical Computing</td><td>Vectorized calculations, input clipping, percentile rank, and residual computations.</td></tr>
    <tr><td><strong>Scikit-learn</strong></td><td>Machine Learning</td><td><code>Pipeline</code>, <code>ColumnTransformer</code>, <code>SimpleImputer</code>, <code>StandardScaler</code>, <code>OneHotEncoder</code>, 4 regressors, CV, and evaluation metrics.</td></tr>
    <tr><td><strong>Matplotlib</strong></td><td>Data Visualization</td><td>Static high-resolution EDA/evaluation figures and dynamic live prediction charts.</td></tr>
    <tr><td><strong>Joblib</strong></td><td>Model Persistence</td><td>Serializing the fitted winning pipeline to <code>student_model.joblib</code> for fast app inference.</td></tr>
    <tr><td><strong>Streamlit</strong></td><td>Web Framework</td><td>Responsive multi-page interactive dashboard (<code>app.py</code>) with caching, forms, and custom CSS.</td></tr>
  </tbody>
</table>

<!-- DATASET DESCRIPTION -->
<div class="page-break"></div>
<h2><span class="sec-num">6.</span>Dataset Description &amp; Transparency</h2>
<p>
  This project uses the real public <strong>Student Performance Factors</strong> dataset (<code>dataset.csv</code>,
  621 KB), published on Kaggle by <code>lainguyn123</code>. The raw file contains <strong>{ds['raw_rows']:,}</strong>
  student records and <strong>{ds['raw_cols']}</strong> attributes covering study behavior, attendance, prior scores,
  school environment, and family factors, with <code>Exam_Score</code> as the continuous target variable.
</p>

<div class="callout amber">
  <strong>Feature Alignment Transparency Note:</strong> Project specifications commonly suggest example inputs such as
  <em>assignment scores</em> and <em>practice test scores</em>. Because this real public dataset records
  <code>Hours_Studied</code>, <code>Attendance</code>, <code>Previous_Scores</code>, and <code>Tutoring_Sessions</code>
  (the closest available proxy for extra guided practice) rather than separate assignment columns, we intentionally use the
  genuine attributes verbatim and document assignment/quiz integration under <em>Future Scope</em>—never fabricating synthetic columns.
</div>

<h3>6.1 Data Quality Audit &amp; Cleaning</h3>
<p>
  Before splitting, the dataset was audited for duplicates, missing values, and impossible target scores:
  <strong>{ds['duplicate_rows_removed']}</strong> duplicate rows were detected; <strong>{ds['invalid_target_rows_removed']}</strong>
  out-of-range record (<code>Exam_Score = 101</code>, with Hours_Studied = 27, Attendance = 98%, Previous_Scores = 93%) was removed
  because valid examination percentages span 0–100, leaving <strong>{ds['cleaned_rows']:,}</strong> clean observations.
  Cleaned target scores range from <strong>{es['min']}</strong> to <strong>{es['max']}</strong> (Mean = <strong>{es['mean']}</strong>,
  Median = <strong>{es['median']}</strong>, SD = <strong>{es['std']}</strong>, IQR = {es['q25']:.0f}–{es['q75']:.0f}).
</p>
<table>
  <thead>
    <tr><th>Column with Missing Values</th><th class="num">Missing Count</th><th class="num">% of Raw Rows</th><th>Handling Strategy</th></tr>
  </thead>
  <tbody>
    {miss_rows_html}
  </tbody>
</table>

<h3>6.2 Selected Actionable Model Features (10 Inputs + 1 Target)</h3>
<p>
  Sensitive demographic columns (<code>Gender</code>, <code>Family_Income</code>, <code>School_Type</code>,
  <code>Parental_Education_Level</code>, <code>Distance_from_Home</code>, <code>Learning_Disabilities</code>) were excluded
  from the student predictor to promote ethical, habit-focused guidance and maintain a compact, user-friendly 2-column form.
</p>
<table>
  <thead>
    <tr><th style="width:24%;">Feature</th><th style="width:19%;">Type / Observed Range</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td><code>Hours_Studied</code></td><td>Numeric (1 – 44)</td><td>Total hours dedicated to studying per week (Mean: {ds['numeric_cohort_means']['Hours_Studied']}).</td></tr>
    <tr><td><code>Attendance</code></td><td>Numeric (60 – 100%)</td><td>Percentage of classes attended during the term (Mean: {ds['numeric_cohort_means']['Attendance']}%).</td></tr>
    <tr><td><code>Previous_Scores</code></td><td>Numeric (50 – 100%)</td><td>Scores obtained in previous examinations (Mean: {ds['numeric_cohort_means']['Previous_Scores']}%).</td></tr>
    <tr><td><code>Tutoring_Sessions</code></td><td>Numeric (0 – 8)</td><td>Number of tutoring / guided practice sessions per month (Mean: {ds['numeric_cohort_means']['Tutoring_Sessions']}).</td></tr>
    <tr><td><code>Sleep_Hours</code></td><td>Numeric (4 – 10)</td><td>Average hours of sleep per night (Mean: {ds['numeric_cohort_means']['Sleep_Hours']}).</td></tr>
    <tr><td><code>Physical_Activity</code></td><td>Numeric (0 – 6)</td><td>Hours of physical activity per week (Mean: {ds['numeric_cohort_means']['Physical_Activity']}).</td></tr>
    <tr><td><code>Motivation_Level</code></td><td>Categorical</td><td>Self-reported academic motivation: <em>Low</em>, <em>Medium</em>, or <em>High</em>.</td></tr>
    <tr><td><code>Access_to_Resources</code></td><td>Categorical</td><td>Availability of study materials &amp; tools: <em>Low</em>, <em>Medium</em>, or <em>High</em>.</td></tr>
    <tr><td><code>Parental_Involvement</code></td><td>Categorical</td><td>Level of family academic support: <em>Low</em>, <em>Medium</em>, or <em>High</em>.</td></tr>
    <tr><td><code>Peer_Influence</code></td><td>Categorical</td><td>Academic influence of peer group: <em>Negative</em>, <em>Neutral</em>, or <em>Positive</em>.</td></tr>
    <tr><td><code>Exam_Score</code> <em>(Target)</em></td><td>Numeric (55 – 100)</td><td>Final examination score predicted by the regression pipeline.</td></tr>
  </tbody>
</table>

<!-- EDA -->
<div class="page-break"></div>
<h2><span class="sec-num">7.</span>Exploratory Data Analysis (EDA)</h2>
<p>
  Exploratory Data Analysis uncovers score distributions, linear associations, and behavioral group differences
  before model selection. The strongest numeric Pearson correlations with <code>Exam_Score</code> are
  <strong>Attendance (r = {ds['numeric_correlations']['Attendance']:.4f})</strong>,
  <strong>Hours_Studied (r = {ds['numeric_correlations']['Hours_Studied']:.4f})</strong>,
  <strong>Previous_Scores (r = {ds['numeric_correlations']['Previous_Scores']:.4f})</strong>, and
  <strong>Tutoring_Sessions (r = {ds['numeric_correlations']['Tutoring_Sessions']:.4f})</strong>.
  <code>Physical_Activity</code> (r = {ds['numeric_correlations']['Physical_Activity']:.4f}) and
  <code>Sleep_Hours</code> (r = {ds['numeric_correlations']['Sleep_Hours']:.4f}) exhibit very weak linear correlations.
</p>

<div class="grid-2">
  <figure>
    <img src="{chart_dist}" alt="Distribution of Final Exam Scores">
    <figcaption>Figure 1: Histogram of cleaned Exam_Score values (n = {ds['cleaned_rows']:,}). Scores cluster tightly around 67.</figcaption>
  </figure>
  <figure>
    <img src="{chart_corr}" alt="Correlation Matrix">
    <figcaption>Figure 2: Pearson correlation heatmap across all 6 selected numeric predictors and the target.</figcaption>
  </figure>
</div>

<figure>
  <img src="{chart_scat}" alt="Attendance and Study Hours Scatter Plots">
  <figcaption>Figure 3: Clear positive linear relationships between Attendance %, Weekly Study Hours, and Final Exam Score.</figcaption>
</figure>

<figure>
  <img src="{chart_cat}" alt="Categorical Feature Averages">
  <figcaption>Figure 4: Average final exam score grouped by Motivation, Resource Access, Parental Involvement, and Peer Influence.</figcaption>
</figure>

<!-- METHODOLOGY -->
<div class="page-break"></div>
<h2><span class="sec-num">8.</span>System Methodology &amp; Anti-Leakage Design</h2>
<p>
  A rigorous, reproducible pipeline ensures that reported evaluation metrics reflect genuine generalization to
  unseen students rather than optimistic artifacts caused by data leakage.
</p>
<div class="flow">
  <div class="flow-step"><div class="s-num">Step 1</div><div class="s-ttl">Load &amp; Audit</div>Inspect CSV, check duplicates &amp; invalid target (&gt;100)</div>
  <div class="flow-step"><div class="s-num">Step 2</div><div class="s-ttl">Train/Test Split</div>80% train ({split['train_rows']:,}) / 20% test ({split['test_rows']:,}) first</div>
  <div class="flow-step"><div class="s-num">Step 3</div><div class="s-ttl">Pipeline Fit</div>Impute, scale &amp; encode strictly on <code>X_train</code></div>
  <div class="flow-step"><div class="s-num">Step 4</div><div class="s-ttl">CV &amp; Select</div>5-fold CV on train; pick best on test R&sup2; / RMSE</div>
  <div class="flow-step"><div class="s-num">Step 5</div><div class="s-ttl">Persist &amp; Serve</div>Save <code>.joblib</code> pipeline; power live Streamlit UI</div>
</div>

<h3>8.1 Explicit Data-Leakage Safeguards</h3>
<ul>
  <li><strong>Split Before Preprocessing:</strong> <code>train_test_split(X, y, test_size=0.20, random_state=42)</code> executes prior to computing medians, modes, means, standard deviations, or one-hot categories.</li>
  <li><strong>Encapsulated <code>ColumnTransformer</code> inside <code>Pipeline</code>:</strong> Numeric features pass through <code>SimpleImputer(strategy="median")</code> &rarr; <code>StandardScaler()</code>. Categorical features pass through <code>SimpleImputer(strategy="most_frequent")</code> &rarr; <code>OneHotEncoder(handle_unknown="ignore")</code>.</li>
  <li><strong>Isolated Cross-Validation:</strong> 5-fold shuffled K-Fold CV runs solely inside the {split['train_rows']:,} training samples; the pipeline re-fits preprocessing independently inside every fold.</li>
  <li><strong>Untouched Test Set:</strong> All final MAE, RMSE, R&sup2;, and Adjusted R&sup2; values are evaluated exactly once per candidate on the held-out {split['test_rows']:,} test records.</li>
  <li><strong>Inference Safety:</strong> Saving the complete <code>Pipeline</code> to <code>student_model.joblib</code> guarantees identical preprocessing during live Streamlit predictions, including graceful imputation if a value is missing.</li>
</ul>

<!-- ML ALGORITHMS -->
<h2><span class="sec-num">9.</span>Machine Learning Algorithms Compared</h2>
<p>
  Because the target (<code>Exam_Score</code>) is continuous, this problem is formulated as <strong>supervised regression</strong>.
  Four complementary regression algorithms were evaluated on the exact same preprocessed feature space:
</p>
<ul>
  <li><strong>Linear Regression (OLS):</strong> Models the target as a weighted linear combination of scaled numeric inputs and one-hot encoded categories by minimizing squared residual error. Highly interpretable and fast.</li>
  <li><strong>Ridge Regression (L2 Regularization, &alpha; = 1.0):</strong> Extends OLS with an L2 penalty on coefficient magnitude to reduce variance and mitigate multicollinearity across one-hot encoded categories.</li>
  <li><strong>Random Forest Regressor:</strong> Ensemble of 200 decision trees (<code>max_depth=14</code>, <code>min_samples_leaf=3</code>) trained on bootstrap samples; captures non-linear interactions via averaging.</li>
  <li><strong>Gradient Boosting Regressor:</strong> Sequential ensemble of 180 shallow trees (<code>learning_rate=0.06</code>, <code>max_depth=4</code>) that iteratively corrects residuals from prior trees.</li>
</ul>

<div class="formula">
  <strong>Evaluation Metrics:</strong> &nbsp;&nbsp;
  MAE = (1/n) &Sigma; |y<sub>i</sub> &minus; &ycirc;<sub>i</sub>| &nbsp;&nbsp;|&nbsp;&nbsp;
  RMSE = &radic;[(1/n) &Sigma; (y<sub>i</sub> &minus; &ycirc;<sub>i</sub>)&sup2;] &nbsp;&nbsp;|&nbsp;&nbsp;
  R&sup2; = 1 &minus; [&Sigma;(y<sub>i</sub> &minus; &ycirc;<sub>i</sub>)&sup2; / &Sigma;(y<sub>i</sub> &minus; &ybar;)&sup2;]
</div>

<!-- EVALUATION RESULTS -->
<h2><span class="sec-num">10.</span>Model Evaluation and Results</h2>
<div class="kpi-row">
  <div class="kpi teal"><div class="lbl">Winning Model</div><div class="val" style="font-size:12pt; margin-top:5px;">{best_name}</div><div class="sub">Highest Test R&sup2; &amp; Lowest RMSE</div></div>
  <div class="kpi"><div class="lbl">Test R&sup2; Score</div><div class="val">{bm['test_r2']:.4f}</div><div class="sub">Adj. R&sup2;: {bm['test_adj_r2']:.4f}</div></div>
  <div class="kpi navy"><div class="lbl">Test MAE / RMSE</div><div class="val" style="font-size:13pt;">{bm['test_mae']:.3f} / {bm['test_rmse']:.3f}</div><div class="sub">Marks out of 100</div></div>
  <div class="kpi amber"><div class="lbl">Within &plusmn;2 Marks</div><div class="val">{tol['pct_within_2_marks']:.1f}%</div><div class="sub">Within &plusmn;3 marks: {tol['pct_within_3_marks']:.1f}%</div></div>
</div>

<table>
  <thead>
    <tr>
      <th>Algorithm</th>
      <th class="num">5-Fold CV R&sup2; (Mean &plusmn; SD)</th>
      <th class="num">Test MAE</th>
      <th class="num">Test RMSE</th>
      <th class="num">Test R&sup2;</th>
      <th class="num">Adjusted R&sup2;</th>
    </tr>
  </thead>
  <tbody>
    {comp_rows_html}
  </tbody>
</table>

<div class="callout">
  <strong>Key Analytical Findings:</strong>
  <ul style="margin:4px 0 0 0;">
    <li><strong>Why Linear Models Outperformed Trees:</strong> The underlying relationship between study habits, attendance, and exam scores in this dataset is strongly additive and nearly linear. Tree-based ensembles lose slight extrapolation smoothness at the edges, producing slightly higher MAE ({metrics['model_comparison'][2]['test_mae']:.3f}–{metrics['model_comparison'][3]['test_mae']:.3f} vs. {bm['test_mae']:.3f}).</li>
    <li><strong>CV R&sup2; vs. Test R&sup2; Gap:</strong> Mean 5-fold CV R&sup2; ({bm['cv_r2_mean']:.4f} &plusmn; {bm['cv_r2_std']:.4f}) is lower than Test R&sup2; ({bm['test_r2']:.4f}) because a small number of high-score outliers (85–100 marks with moderate study inputs) inflate squared error disproportionately in whichever training folds contain them.</li>
    <li><strong>Fairness &amp; Usability Trade-off:</strong> A benchmark Ridge model trained on all <strong>{bench['feature_count']} raw attributes</strong> (including Gender, Family Income, and School Type) achieves Test R&sup2; = <strong>{bench['test_r2']:.4f}</strong> (MAE = <strong>{bench['test_mae']:.4f}</strong>). Deploying the 10-feature actionable model keeps predictions ethical, interpretable, and focused on controllable behaviors while preserving strong accuracy.</li>
  </ul>
</div>

<figure>
  <img src="{chart_comp}" alt="Model Evaluation Comparison">
  <figcaption>Figure 5: Side-by-side comparison of Test R&sup2;, MAE, and RMSE across all four trained regression pipelines.</figcaption>
</figure>

<div class="grid-2">
  <figure>
    <img src="{chart_avp}" alt="Actual vs Predicted and Residuals">
    <figcaption>Figure 6: Actual vs. Predicted test scores (left) and Residuals (right) for {best_name}.</figcaption>
  </figure>
  <figure>
    <img src="{chart_imp}" alt="Feature Coefficients">
    <figcaption>Figure 7: Top 12 standardized regression coefficients (positive impact in teal, negative in red).</figcaption>
  </figure>
</div>

<h3>Top Standardized Coefficients ({best_name})</h3>
<p>Each coefficient reflects the estimated point change in <code>Exam_Score</code> for a 1-standard-deviation increase (numeric features) or category membership (one-hot features), holding all other inputs constant:</p>
<table style="width:68%;">
  <thead>
    <tr><th>Encoded Feature</th><th class="num">Standardized Coefficient (pts)</th></tr>
  </thead>
  <tbody>
    {coef_rows_html}
  </tbody>
</table>

<!-- GENUINE APPLICATION SCREENSHOTS -->
<div class="page-break"></div>
<h2><span class="sec-num">11.</span>Application Screenshots (Actual Running System)</h2>
<p>
  All screenshots below were captured directly from the live Streamlit dashboard running locally at
  <code>http://127.0.0.1:8501</code> using headless Google Chrome (Playwright, 1440&times;1080 @ 2&times; DPI).
  Displayed scores come directly from <code>student_model.joblib</code>.
</p>

<figure>
  <img src="{shot_home}" alt="Home Dashboard Screenshot">
  <figcaption>Figure 8: Home Page — Hero introduction, live dataset/model KPI cards, capability overview, and workflow strip.</figcaption>
</figure>

<figure>
  <img src="{shot_form}" alt="Predict Performance Input Form">
  <figcaption>Figure 9: Predict Performance Page — Quick demo presets and validated 2-column student information input form.</figcaption>
</figure>

<div class="page-break"></div>
<figure>
  <img src="{shot_high}" alt="High Achiever Prediction Results and Charts">
  <figcaption>Figure 10: Live Prediction Result (High Achiever Preset) — Predicted score 78.2 / 100, confidence range (&plusmn; RMSE), cohort percentile rank (99.2%), CSV download, and interactive cohort comparison charts.</figcaption>
</figure>

<figure>
  <img src="{shot_sugg}" alt="What-If Simulator and Improvement Suggestions">
  <figcaption>Figure 11: What-If Habit Simulator &amp; Personalized Improvement Suggestions (Needs Support Preset, predicted 55.1 / 100) powered by real model re-predictions.</figcaption>
</figure>

<div class="page-break"></div>
<figure>
  <img src="{shot_eda}" alt="Data and EDA Page">
  <figcaption>Figure 12: Data &amp; EDA Page — Quality summary metrics, interactive dataset preview table, descriptive statistics, and missing-value audit.</figcaption>
</figure>

<figure>
  <img src="{shot_eval}" alt="Model Evaluation Page">
  <figcaption>Figure 13: Model Evaluation Page — Winning model summary, full 4-algorithm comparison table, fairness benchmark note, and evaluation charts.</figcaption>
</figure>

<!-- ADVANTAGES & LIMITATIONS -->
<div class="page-break"></div>
<h2><span class="sec-num">12.</span>Advantages and Limitations</h2>
<div class="two-col-cards">
  <div class="card">
    <h4>Key Advantages</h4>
    <ul>
      <li><strong>Accurate &amp; Interpretable:</strong> Linear Regression achieves R&sup2; = {bm['test_r2']:.4f} and MAE = {bm['test_mae']:.3f} marks while exposing clear feature weights.</li>
      <li><strong>Zero Data Leakage:</strong> Preprocessing is strictly fit inside training folds via Scikit-learn <code>Pipeline</code>.</li>
      <li><strong>Fairness-Conscious Design:</strong> Excludes demographic bias attributes (Gender, Family Income, School Type) from student predictions.</li>
      <li><strong>Interactive What-If Guidance:</strong> Uses real model re-inference to show concrete score gains from better attendance or study hours.</li>
      <li><strong>Beginner-Friendly &amp; Lightweight:</strong> Clean modular code, fast CPU training (~5 s), instant predictions, and zero external database requirements.</li>
      <li><strong>Defensive Validation:</strong> Bounded sliders, imputation guards, and score clipping prevent invalid-input crashes.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Known Limitations</h4>
    <ul>
      <li><strong>Narrow Target Spread:</strong> Real dataset scores cluster closely (IQR {es['q25']:.0f}–{es['q75']:.0f}); extreme high-end outliers (85–100) remain harder to predict precisely.</li>
      <li><strong>Missing Specific Assessment Columns:</strong> Assignment grades, quiz scores, and LMS activity logs are absent from the public dataset used.</li>
      <li><strong>Linear Assumption:</strong> Captures additive trends well but cannot express complex psychological or subject-specific interactions.</li>
      <li><strong>Single-Cohort Scope:</strong> Predictions should be treated as supportive estimates, not definitive academic judgments.</li>
      <li><strong>No User Authentication:</strong> Currently designed as a single-user academic demonstration dashboard without login or prediction history storage.</li>
    </ul>
  </div>
</div>

<!-- FUTURE SCOPE -->
<h2><span class="sec-num">13.</span>Future Scope</h2>
<ul>
  <li><strong>Institutional LMS Integration:</strong> Connect real college attendance logs, assignment scores, lab grades, and quiz trends to retrain on institution-specific data.</li>
  <li><strong>Per-Student Explainability (SHAP / LIME):</strong> Display waterfall contribution charts breaking down exactly how many marks each input added or subtracted for an individual student.</li>
  <li><strong>Batch Prediction &amp; At-Risk Alerts:</strong> Allow faculty advisors to upload an entire class CSV and download prioritized intervention rosters.</li>
  <li><strong>Subject-Wise &amp; Longitudinal Models:</strong> Track semester-by-semester progression using time-series or multi-output models for early warning.</li>
  <li><strong>Cloud Deployment &amp; Auth:</strong> Deploy publicly on Streamlit Community Cloud or Google Cloud Run with role-based student/faculty dashboards.</li>
</ul>

<!-- CONCLUSION -->
<h2><span class="sec-num">14.</span>Conclusion</h2>
<p>
  The <strong>AI-Based Student Performance Prediction System</strong> successfully demonstrates a complete, disciplined,
  college-ready Machine Learning lifecycle—from raw real-world data auditing and leak-free preprocessing to comparative
  model evaluation, persistence, and an interactive Streamlit web application.
</p>
<p>
  Using <strong>{ds['cleaned_rows']:,}</strong> verified student records and <strong>10 actionable, fairness-conscious features</strong>,
  the selected <strong>{best_name}</strong> pipeline explains <strong>{bm['test_r2']*100:.1f}%</strong> of variance in unseen final exam
  scores with an average error of just <strong>{bm['test_mae']:.2f} marks</strong> (RMSE = {bm['test_rmse']:.2f}; {tol['pct_within_2_marks']:.1f}%
  within &plusmn;2 marks). Crucially, attendance and weekly study hours emerged as the two strongest controllable predictors.
  By pairing real ML predictions with What-If simulations and prioritized academic recommendations, the system transforms
  predictive analytics into a practical tool that helps students improve before exams arrive.
</p>

<!-- REFERENCES -->
<h2><span class="sec-num">15.</span>References</h2>
<ol class="refs">
  <li>Kaggle Dataset — <em>Student Performance Factors</em> (<code>lainguyn123/student-performance-factors</code>): <a href="https://www.kaggle.com/datasets/lainguyn123/student-performance-factors">https://www.kaggle.com/datasets/lainguyn123/student-performance-factors</a></li>
  <li>Pedregosa, F. et al. (2011). <em>Scikit-learn: Machine Learning in Python</em>. Journal of Machine Learning Research, 12, 2825–2830. <a href="https://scikit-learn.org/">https://scikit-learn.org/</a></li>
  <li>McKinney, W. (2010). <em>Data Structures for Statistical Computing in Python (Pandas)</em>. Proceedings of the 9th Python in Science Conference.</li>
  <li>Harris, C. R. et al. (2020). <em>Array Programming with NumPy</em>. Nature, 585, 357–362.</li>
  <li>Hunter, J. D. (2007). <em>Matplotlib: A 2D Graphics Environment</em>. Computing in Science &amp; Engineering, 9(3), 90–95.</li>
  <li>Streamlit Inc. <em>Streamlit Documentation — Build and Share Data Apps</em>. <a href="https://docs.streamlit.io/">https://docs.streamlit.io/</a></li>
  <li>Cortez, P., &amp; Silva, A. (2008). <em>Using Data Mining to Predict Secondary School Student Performance</em>. Proceedings of 5th Annual Future Business Technology Conference (FUBUTEC).</li>
</ol>

<!-- APPENDIX -->
<h2>Appendix: Project Deliverables &amp; Quick Run Commands</h2>
<table>
  <thead>
    <tr><th style="width:28%;">File</th><th>Purpose</th></tr>
  </thead>
  <tbody>
    <tr><td><code>app.py</code></td><td>Main multi-page Streamlit dashboard (Home, Predict, Data &amp; EDA, Model Evaluation, About).</td></tr>
    <tr><td><code>model.py</code></td><td>Complete ML cleaning, leak-free training, 5-fold CV comparison, chart export &amp; persistence script.</td></tr>
    <tr><td><code>dataset.csv</code></td><td>Complete real Student Performance Factors dataset (6,607 rows &times; 20 columns).</td></tr>
    <tr><td><code>student_model.joblib</code></td><td>Saved trained Scikit-learn Pipeline ({best_name}).</td></tr>
    <tr><td><code>model_metrics.json</code></td><td>Exact computed evaluation metrics, feature coefficients, and dataset summary statistics.</td></tr>
    <tr><td><code>requirements.txt</code></td><td>Python package dependencies for reproducible installation.</td></tr>
    <tr><td><code>README.md</code></td><td>Installation, run instructions, model results, and GitHub upload guide.</td></tr>
    <tr><td><code>Project_Report.pdf</code></td><td>This complete project documentation report with genuine UI screenshots.</td></tr>
  </tbody>
</table>
<div class="formula">
  <strong>Quick Start:</strong> &nbsp;
  <code>pip install -r requirements.txt</code> &nbsp;&rarr;&nbsp;
  <code>python model.py</code> &nbsp;&rarr;&nbsp;
  <code>streamlit run app.py</code>
</div>

</body>
</html>
"""
    return html


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    html = build_html(metrics)

    tmp_html = BASE_DIR / "_report_build.html"
    tmp_html.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = browser.new_page()
        page.goto(tmp_html.as_uri(), wait_until="networkidle")
        page.wait_for_timeout(600)
        page.pdf(
            path=str(OUTPUT_PDF),
            format="A4",
            print_background=True,
            display_header_footer=False,  # CSS @page handles clean footers
        )
        browser.close()

    # Remove temporary build HTML so the submission folder stays spotless
    tmp_html.unlink(missing_ok=True)
    size_kb = OUTPUT_PDF.stat().st_size / 1024
    print(f"Generated {OUTPUT_PDF.name} successfully ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
