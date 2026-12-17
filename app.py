from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# UC03 Manufacturing Equipment Reliability Dashboard
# Run from the project root: streamlit run app.py
# Visual refresh only: model logic, data paths and calculations retained.
# ------------------------------------------------------------

st.set_page_config(
    page_title="UC03 | Manufacturing Equipment Reliability",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional light theme styling
st.markdown("""
<style>
    :root {
        color-scheme: light;
        --ink: #172b3a;
        --muted: #617386;
        --line: #dce4eb;
        --surface: #ffffff;
        --canvas: #f6f8fa;
        --navy: #173b57;
        --blue: #285f86;
    }

    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stMain"], [data-testid="stHeader"] {
        background: var(--canvas) !important;
        color: var(--ink) !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    [data-testid="stAppViewContainer"] > .main {
        background: var(--canvas) !important;
    }

    .block-container {
        width: 100%;
        max-width: 1360px;
        padding: 2.8rem clamp(1.25rem, 4vw, 3.25rem) 3rem !important;
        margin: 0 auto;
        overflow-x: hidden;
    }

    /* Avoid broad styling of every div/span: it can interfere with Streamlit widgets. */
    h1, h2, h3, h4, p, label {
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    h1 {
        color: #142b3d !important;
        font-size: clamp(1.85rem, 3vw, 2.35rem) !important;
        line-height: 1.2 !important;
        font-weight: 650 !important;
        letter-spacing: -0.03em !important;
        margin: 0 0 0.5rem 0 !important;
        overflow-wrap: break-word;
    }

    h2, h3, h4 {
        color: #20394d !important;
        font-weight: 620 !important;
        letter-spacing: -0.015em;
        line-height: 1.3 !important;
    }

    .page-kicker {
        display: block;
        color: #54718a !important;
        text-transform: uppercase;
        font-size: 0.72rem;
        line-height: 1.5;
        font-weight: 700;
        letter-spacing: 0.13em;
        margin: 0 0 0.55rem 0;
        padding-top: 0.1rem;
        overflow-wrap: anywhere;
    }

    .page-subtitle {
        display: block;
        color: #647589 !important;
        font-size: 1rem;
        line-height: 1.55;
        margin: 0.35rem 0 1.55rem 0;
        max-width: 100%;
        white-space: normal !important;
        overflow-wrap: anywhere;
        word-break: normal;
    }

    [data-testid="stTabs"] {
        margin-top: 1.35rem;
        width: 100%;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--line);
        flex-wrap: wrap;
    }

    [data-testid="stTabs"] button[role="tab"] {
        color: #526579 !important;
        background: transparent !important;
        font-size: 0.94rem !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
        padding: 0.75rem 1rem !important;
        border: 0 !important;
        border-bottom: 3px solid transparent !important;
        border-radius: 5px 5px 0 0 !important;
        box-shadow: none !important;
        outline: none !important;
        white-space: normal !important;
    }

    [data-testid="stTabs"] button[role="tab"]:hover {
        color: #173b57 !important;
        background: #edf3f7 !important;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #173b57 !important;
        background: #ffffff !important;
        border-bottom: 3px solid #285f86 !important;
        box-shadow: none !important;
    }

    [data-testid="stTabs"] button[role="tab"]:focus,
    [data-testid="stTabs"] button[role="tab"]:focus-visible {
        outline: none !important;
        box-shadow: none !important;
    }

    [data-testid="stMetric"] {
        background: var(--surface) !important;
        border: 1px solid var(--line) !important;
        border-radius: 9px !important;
        padding: 1rem 1.1rem !important;
        box-shadow: 0 1px 2px rgba(15, 35, 55, 0.035) !important;
        min-height: 108px;
    }

    [data-testid="stMetricLabel"] {
        color: #647589 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #173b57 !important;
        font-size: 1.7rem !important;
        font-weight: 650 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 8px !important;
        border: 1px solid #d9e4ed !important;
        background: #eff4f8 !important;
        color: #29465e !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line) !important;
        border-radius: 8px !important;
        overflow: hidden;
        background: #ffffff !important;
    }

    [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] {
        background: #ffffff !important;
        border: 1px solid var(--line) !important;
        border-radius: 9px !important;
        padding: 0.5rem !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #ffffff !important;
        color: #172b3a !important;
        border-color: #cbd5df !important;
        border-radius: 6px !important;
    }

    [data-testid="stForm"] {
        background: #ffffff !important;
        border: 1px solid var(--line) !important;
        border-radius: 9px !important;
        padding: 1.1rem 1.2rem 0.7rem !important;
    }

    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
        background: #214f73 !important;
        color: #ffffff !important;
        border: 1px solid #214f73 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        min-height: 2.55rem;
        padding: 0.48rem 1rem !important;
        box-shadow: none !important;
    }

    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        background: #173b59 !important;
        border-color: #173b59 !important;
        color: #ffffff !important;
    }

    .stButton > button:focus, .stDownloadButton > button:focus,
    [data-testid="stFormSubmitButton"] button:focus {
        box-shadow: 0 0 0 2px rgba(40, 95, 134, 0.18) !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
        font-size: 0.88rem !important;
        line-height: 1.5 !important;
    }

    .section-note {
        color: #647589 !important;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: -0.3rem 0 1rem 0;
    }

    hr {
        border-color: var(--line) !important;
    }

    footer { visibility: hidden; }

    @media (max-width: 720px) {
        .block-container {
            padding: 1.5rem 1rem 2rem !important;
        }
        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.1rem;
        }
        [data-testid="stTabs"] button[role="tab"] {
            padding: 0.65rem 0.7rem !important;
            font-size: 0.88rem !important;
        }
    }

    /* Visible increment/decrement controls in number inputs */
    [data-testid="stNumberInput"] button {
        background: #245b83 !important;
        color: #ffffff !important;
        border: 1px solid #245b83 !important;
        opacity: 1 !important;
        min-width: 2.35rem !important;
    }

    [data-testid="stNumberInput"] button:hover {
        background: #173b59 !important;
        color: #ffffff !important;
        border-color: #173b59 !important;
    }

    [data-testid="stNumberInput"] button svg {
        color: #ffffff !important;
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }

    [data-testid="stNumberInput"] button:focus,
    [data-testid="stNumberInput"] button:focus-visible {
        outline: 2px solid #8bb8d8 !important;
        outline-offset: 2px !important;
    }

    [data-testid="stWidgetLabel"] p,
    [data-testid="stNumberInput"] label {
        color: #263b4d !important;
        font-weight: 600 !important;
    }


    /* Consistent light-theme text selection */
    ::selection {
        background: #d8e8f4 !important;
        color: #17324d !important;
    }

    /* Tabs: remove Streamlit's default red accent and improve spacing */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.45rem !important;
        border-bottom: 1px solid #dbe3ea !important;
        align-items: stretch !important;
    }

    [data-testid="stTabs"] button[role="tab"] {
        color: #42566a !important;
        background: transparent !important;
        border: 0 !important;
        border-bottom: 3px solid transparent !important;
        border-radius: 0 !important;
        padding: 0.85rem 1.15rem !important;
        min-height: 3.1rem !important;
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        box-shadow: none !important;
        outline: none !important;
        white-space: nowrap !important;
    }

    [data-testid="stTabs"] button[role="tab"]:hover {
        color: #173f60 !important;
        background: #edf3f8 !important;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #173f60 !important;
        border-bottom: 3px solid #245b83 !important;
        background: transparent !important;
    }

    [data-testid="stTabs"] button[role="tab"]:focus,
    [data-testid="stTabs"] button[role="tab"]:focus-visible {
        outline: none !important;
        box-shadow: none !important;
    }

    /* All regular buttons and form buttons */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        background: #245b83 !important;
        color: #ffffff !important;
        border: 1px solid #245b83 !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        opacity: 1 !important;
        box-shadow: none !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background: #173b59 !important;
        color: #ffffff !important;
        border-color: #173b59 !important;
    }

    .stButton > button:disabled,
    .stDownloadButton > button:disabled,
    [data-testid="stFormSubmitButton"] button:disabled {
        background: #9aabba !important;
        color: #ffffff !important;
        border-color: #9aabba !important;
        opacity: 1 !important;
    }

    /* Number input +/- stepper controls */
    [data-testid="stNumberInput"] button,
    [data-testid="stNumberInputStepUp"],
    [data-testid="stNumberInputStepDown"] {
        background: #245b83 !important;
        color: #ffffff !important;
        border: 1px solid #245b83 !important;
        opacity: 1 !important;
        box-shadow: none !important;
    }

    [data-testid="stNumberInput"] button:hover,
    [data-testid="stNumberInputStepUp"]:hover,
    [data-testid="stNumberInputStepDown"]:hover {
        background: #173b59 !important;
        color: #ffffff !important;
        border-color: #173b59 !important;
    }

    [data-testid="stNumberInput"] button svg,
    [data-testid="stNumberInputStepUp"] svg,
    [data-testid="stNumberInputStepDown"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }

    /* Sidebar, checkbox and select controls remain readable */
    [data-testid="stCheckbox"] label,
    [data-testid="stSelectbox"] label,
    [data-testid="stNumberInput"] label {
        color: #263b4d !important;
    }

    /* Prevent horizontal clipping on narrow windows */
    .block-container {
        width: 100% !important;
        max-width: 1440px !important;
        padding-left: clamp(1rem, 4vw, 3rem) !important;
        padding-right: clamp(1rem, 4vw, 3rem) !important;
    }

    @media (max-width: 700px) {
        [data-testid="stTabs"] [role="tablist"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
        }
        [data-testid="stTabs"] button[role="tab"] {
            padding: 0.7rem 0.8rem !important;
            font-size: 0.86rem !important;
        }
        h1 {
            font-size: 1.55rem !important;
        }
    }


        /* Keep all tab labels visible */
    [data-testid="stTabs"] [role="tab"],
    [data-testid="stTabs"] [role="tab"] * {
        color: #173f60 !important;
        -webkit-text-fill-color: #173f60 !important;
        opacity: 1 !important;
        visibility: visible !important;
    }

</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Output"
MODEL_DIR = OUTPUT / "Models"
RESULT_DIR = OUTPUT / "Results"
PROCESSED_DIR = OUTPUT / "Processed_Data"

CLASSIFIER_PATH = MODEL_DIR / "classification_model.pkl"
REGRESSOR_PATH = MODEL_DIR / "regression_model.pkl"
FEATURES_PATH = MODEL_DIR / "feature_columns.json"
QUEUE_PATH = RESULT_DIR / "ranked_inspection_queue_holdout.csv"
CLASS_METRICS_PATH = RESULT_DIR / "classification_metrics.json"
REG_METRICS_PATH = RESULT_DIR / "regression_metrics.json"
SUMMARY_PATH = RESULT_DIR / "final_evaluation_summary.json"
IMPORTANCE_PATH = RESULT_DIR / "permutation_feature_importance.csv"
DATA_PATH = PROCESSED_DIR / "feature_engineered_data.parquet"

st.markdown('<div class="page-kicker">UC03 · Operations intelligence</div>', unsafe_allow_html=True)
st.title("Manufacturing Equipment Reliability")
st.markdown(
    '<div class="page-subtitle">Predict unplanned machine-stop risk over the next 24 hours and support inspection prioritisation.</div>',
    unsafe_allow_html=True
)

@st.cache_resource
def load_models():
    classifier = joblib.load(CLASSIFIER_PATH)
    regressor = joblib.load(REGRESSOR_PATH)
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)
    return classifier, regressor, feature_columns

@st.cache_data
def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

@st.cache_data
def read_parquet(path):
    return pd.read_parquet(path)

required = [CLASSIFIER_PATH, REGRESSOR_PATH, FEATURES_PATH]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
if missing:
    st.error("Required model files are missing. Run the training notebook first.")
    st.write("Missing files:", missing)
    st.stop()

try:
    classifier, regressor, feature_columns = load_models()
except Exception as exc:
    st.error(f"Could not load the saved models: {exc}")
    st.stop()

# Load available reporting artifacts. These are generated by the notebook.
summary = read_json(SUMMARY_PATH) if SUMMARY_PATH.exists() else {}
class_metrics = read_json(CLASS_METRICS_PATH) if CLASS_METRICS_PATH.exists() else {}
reg_metrics = read_json(REG_METRICS_PATH) if REG_METRICS_PATH.exists() else {}
queue = read_csv(QUEUE_PATH) if QUEUE_PATH.exists() else pd.DataFrame()
importance = read_csv(IMPORTANCE_PATH) if IMPORTANCE_PATH.exists() else pd.DataFrame()
engineered = read_parquet(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()

tab_overview, tab_queue, tab_predict, tab_explain = st.tabs(
    ["Overview", "Inspection queue", "Machine assessment", "Model insights"]
)

with tab_overview:
    st.subheader("Operational overview")
    st.markdown('<div class="section-note">Evaluation results and inspection workload from the saved holdout run.</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holdout observations", f"{summary.get('eligible_holdout_observations', len(queue)):,}")
    m2.metric("Inspection capacity", f"{summary.get('inspection_capacity_percent', 10)}%")
    m3.metric("Inspection slots", f"{summary.get('inspection_slots', int(len(queue) * .1) if len(queue) else 0):,}")
    m4.metric("Illustrative total cost", f"{summary.get('illustrative_total_cost_units', 'N/A')} units")

    st.markdown("### Classification performance")
    st.markdown('<div class="section-note">Prediction of an unplanned stop within the next 24 hours.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Precision", f"{class_metrics.get('precision', 0):.3f}" if class_metrics else "N/A")
    b.metric("Recall", f"{class_metrics.get('recall', 0):.3f}" if class_metrics else "N/A")
    c.metric("F1 score", f"{class_metrics.get('f1', 0):.3f}" if class_metrics else "N/A")

    st.markdown("### Downtime estimation")
    st.markdown('<div class="section-note">Regression performance for records where a stop occurs.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Mean absolute error", f"{reg_metrics.get('mae_hours', 0):.2f} hours" if reg_metrics else "N/A")
    b.metric("Root mean squared error", f"{reg_metrics.get('rmse_hours', 0):.2f} hours" if reg_metrics else "N/A")
    c.metric("R-squared", f"{reg_metrics.get('r2', 0):.3f}" if reg_metrics and reg_metrics.get("r2") is not None else "N/A")

    st.info(
        "These metrics describe the notebook's chronological holdout evaluation. "
        "They are not a guarantee of performance on live factory equipment."
    )
    if summary:
        st.markdown("### Business-cost evaluation")
        x, y, z = st.columns(3)
        x.metric("Missed stops", f"{summary.get('missed_stops', 'N/A')}")
        y.metric("Unnecessary inspections", f"{summary.get('unnecessary_inspections', 'N/A')}")
        z.metric("Inspections performed", f"{summary.get('inspections_performed', 'N/A')}")
        st.caption("Illustrative cost uses the supplied assumptions: missed stop = 100, unnecessary inspection = 5 additional, each inspection = 1 unit.")

with tab_queue:
    st.subheader("Ranked inspection queue")
    st.markdown('<div class="section-note">Observations ranked by predicted stop risk. Use the selection filter to review the inspection shortlist.</div>', unsafe_allow_html=True)
    if queue.empty:
        st.warning("Inspection queue CSV not found. Run the notebook through the inspection-queue section.")
    else:
        display_queue = queue.copy()
        if "stop_risk_probability" in display_queue:
            display_queue["stop_risk_probability"] = (
                display_queue["stop_risk_probability"] * 100
            ).round(1)
        if "expected_downtime_hours" in display_queue:
            display_queue["expected_downtime_hours"] = display_queue["expected_downtime_hours"].round(2)
        if "predicted_downtime_if_stop_hours" in display_queue:
            display_queue["predicted_downtime_if_stop_hours"] = display_queue["predicted_downtime_if_stop_hours"].round(2)

        only_selected = st.checkbox("Show only selected inspections", value=False)
        if only_selected and "selected_for_inspection" in display_queue:
            display_queue = display_queue[display_queue["selected_for_inspection"] == True]

        if "stop_risk_probability" in display_queue:
            st.markdown("#### Highest-risk observations")
            st.bar_chart(
                display_queue.head(20).set_index("equipment_id")["stop_risk_probability"],
                y_label="Stop risk (%)"
            )
        st.dataframe(display_queue, use_container_width=True, hide_index=True)
        st.download_button(
            "Download displayed queue",
            display_queue.to_csv(index=False).encode("utf-8"),
            file_name="uc03_inspection_queue.csv",
            mime="text/csv"
        )

with tab_predict:
    st.subheader("Machine assessment")
    st.markdown('<div class="section-note">Select an equipment record and test how changed sensor readings affect the model estimate.</div>', unsafe_allow_html=True)
    if engineered.empty:
        st.warning("Feature-engineered Parquet file not found. Run the notebook through feature engineering first.")
    else:
        data = engineered.copy()
        if "observed_at" in data.columns:
            data["observed_at"] = pd.to_datetime(data["observed_at"], errors="coerce")
        equipment_values = sorted(data["equipment_id"].dropna().astype(str).unique().tolist()) if "equipment_id" in data else []
        if not equipment_values:
            st.warning("No equipment IDs found in the processed dataset.")
        else:
            selected_equipment = st.selectbox("Select equipment", equipment_values)
            equipment_rows = data[data["equipment_id"].astype(str) == selected_equipment].copy()
            if "observed_at" in equipment_rows:
                equipment_rows = equipment_rows.sort_values("observed_at")
            baseline = equipment_rows.iloc[-1].copy()

            st.caption("The latest saved observation is used as the baseline. Change the current sensor readings below to explore a what-if prediction.")
            with st.form("machine_assessment"):
                c1, c2 = st.columns(2)
                temp = c1.number_input(
                    "Temperature (°C)",
                    value=float(baseline.get("measurements_temperature_c", 0) or 0),
                    step=0.5
                )
                vibration = c2.number_input(
                    "Vibration (mm/s)",
                    value=float(baseline.get("measurements_vibration_mm_s", 0) or 0),
                    step=0.1
                )
                pressure = c1.number_input(
                    "Pressure (bar)",
                    value=float(baseline.get("measurements_pressure_bar", 0) or 0),
                    step=0.1
                )
                load = c2.number_input(
                    "Load (%)",
                    value=float(baseline.get("measurements_load_pct", 0) or 0),
                    step=1.0
                )
                operating_hours = st.number_input(
                    "Operating hours",
                    value=float(baseline.get("measurements_operating_hours", 0) or 0),
                    min_value=0.0,
                    step=10.0
                )
                submitted = st.form_submit_button("Run assessment", type="primary")

            if submitted:
                row = baseline.copy()
                row["measurements_temperature_c"] = temp
                row["measurements_vibration_mm_s"] = vibration
                row["measurements_pressure_bar"] = pressure
                row["measurements_load_pct"] = load
                row["measurements_operating_hours"] = operating_hours

                # Recalculate features that depend on the changed sensor readings.
                for col, value in [
                    ("measurements_temperature_c", temp),
                    ("measurements_vibration_mm_s", vibration),
                    ("measurements_pressure_bar", pressure),
                    ("measurements_load_pct", load)
                ]:
                    previous = row.get(col + "_previous", np.nan)
                    row[col + "_change"] = value - previous if pd.notna(previous) else np.nan

                model_input = pd.DataFrame([{col: row.get(col, np.nan) for col in feature_columns}])
                try:
                    risk = float(classifier.predict_proba(model_input)[0, 1])
                    downtime_if_stop = max(0.0, float(regressor.predict(model_input)[0]))
                    expected_downtime = risk * downtime_if_stop

                    left, middle, right = st.columns(3)
                    left.metric("24-hour stop risk", f"{risk * 100:.1f}%")
                    middle.metric("Downtime if stop occurs", f"{downtime_if_stop:.2f} hours")
                    right.metric("Expected downtime", f"{expected_downtime:.2f} hours")

                    if risk >= 0.70:
                        st.error("High predicted risk — prioritize engineering review.")
                    elif risk >= 0.40:
                        st.warning("Moderate predicted risk — consider closer monitoring.")
                    else:
                        st.success("Lower predicted risk — continue routine monitoring.")

                    st.caption("This is an exploratory model prediction based on a historical baseline, not a confirmed maintenance instruction.")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

with tab_explain:
    st.subheader("Model insights")
    st.markdown('<div class="section-note">Features with the greatest influence on the classification model, measured using permutation importance.</div>', unsafe_allow_html=True)
    if importance.empty:
        st.info("Permutation feature-importance CSV not found. Run the notebook's explainability section.")
    else:
        if {"feature", "importance_mean"}.issubset(importance.columns):
            top = importance.sort_values("importance_mean", ascending=False).head(15)
            st.bar_chart(top.set_index("feature")["importance_mean"])
            st.dataframe(top, use_container_width=True, hide_index=True)
        else:
            st.dataframe(importance, use_container_width=True)

st.divider()
st.caption("UC03 manufacturing reliability prototype | Synthetic assessment data | Results should be validated before operational use.")
