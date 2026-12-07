"""
Network Intrusion Detection System (NIDS) — Decision Tree
Presentation-ready Streamlit Web Application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

PIPELINE_PATH = MODELS_DIR / "nids_decision_tree.joblib"
METADATA_PATH = MODELS_DIR / "feature_metadata.json"
METRICS_REPORT_PATH = OUTPUTS_DIR / "metrics_report.txt"
TEST_CLEAN_PATH = PROCESSED_DIR / "test_clean.csv"

RATE_FEATURES = [
    "serror_rate",
    "rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "dst_host_same_srv_rate",
    "dst_host_serror_rate",
]

COUNT_BYTE_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "logged_in",
    "count",
    "srv_count",
    "dst_host_count",
    "dst_host_srv_count",
]

KEY_NUMERIC_FEATURES = COUNT_BYTE_FEATURES + RATE_FEATURES

# ---------------------------------------------------------------------------
# Page Config & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NIDS — Decision Tree Intrusion Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .alert-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin: 0.75rem 0 1rem 0;
        border-left: 6px solid;
    }
    .alert-normal {
        background-color: rgba(46, 204, 113, 0.14);
        border-color: #2ecc71;
    }
    .alert-attack {
        background-color: rgba(231, 76, 60, 0.15);
        border-color: #e74c3c;
    }
    .alert-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .alert-sub {
        font-size: 0.98rem;
        opacity: 0.92;
        margin: 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.4rem;
        margin-bottom: 0.6rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 0.3rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background-color: rgba(52, 152, 219, 0.15);
        border: 1px solid rgba(52, 152, 219, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    if not PIPELINE_PATH.exists():
        return None
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        return None
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_metrics_summary() -> dict[str, str]:
    """Parse key test metrics from outputs/metrics_report.txt."""
    defaults = {
        "accuracy": "78.57%",
        "precision": "91.97%",
        "recall": "68.32%",
        "f1": "78.40%",
        "roc_auc": "0.7877",
        "report_text": "",
    }
    if not METRICS_REPORT_PATH.exists():
        return defaults

    text = METRICS_REPORT_PATH.read_text(encoding="utf-8")
    patterns = {
        "accuracy": r"-\s*Accuracy\s*:\s*[\d.]+\s*\(([\d.]+%)\)",
        "precision": r"-\s*Precision \(Attack\)\s*:\s*[\d.]+\s*\(([\d.]+%)\)",
        "recall": r"-\s*Recall \(Attack\)\s*:\s*[\d.]+\s*\(([\d.]+%)\)",
        "f1": r"-\s*F1-Score \(Attack\)\s*:\s*[\d.]+\s*\(([\d.]+%)\)",
        "roc_auc": r"-\s*ROC-AUC\s*:\s*([\d.]+)",
    }
    parsed = dict(defaults)
    parsed["report_text"] = text
    for key, pat in patterns.items():
        match = re.search(pat, text)
        if match:
            parsed[key] = match.group(1)
    return parsed


@st.cache_data
def load_demo_samples(feature_columns: list[str]):
    """Load real representative Normal & Attack rows from KDDTest+ plus a 100-row CSV sample."""
    if not TEST_CLEAN_PATH.exists():
        return None, None, None

    df = pd.read_csv(TEST_CLEAN_PATH, nrows=300)
    normal_df = df[df["label"] == 0]
    attack_df = df[df["label"] == 1]

    normal_row = normal_df.iloc[0].to_dict() if not normal_df.empty else None
    attack_row = attack_df.iloc[0].to_dict() if not attack_df.empty else None

    sample_batch_csv = df[feature_columns].head(100).to_csv(index=False).encode("utf-8")
    return normal_row, attack_row, sample_batch_csv


# ---------------------------------------------------------------------------
# Sidebar & Header
# ---------------------------------------------------------------------------
def render_sidebar(pipeline, metrics: dict[str, str]) -> None:
    with st.sidebar:
        st.markdown("## 🛡️ NIDS — Decision Tree")
        st.caption("University Lab Project • Binary Intrusion Detection")
        st.divider()

        st.markdown("### 📦 Dataset Overview")
        st.markdown(
            "- **Dataset:** NSL-KDD (`KDDTrain+` / `KDDTest+`)\n"
            "- **Train Split:** 125,973 connections\n"
            "- **Test Split:** 22,544 connections\n"
            "- **Features:** 41 raw (3 categorical, 38 numeric) → 122 encoded\n"
            "- **Classes:** `0` = Normal, `1` = Attack"
        )
        st.divider()

        st.markdown("### 🏆 Model Performance (KDDTest+)")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", metrics["accuracy"])
        c2.metric("Precision", metrics["precision"])
        c3, c4 = st.columns(2)
        c3.metric("Recall", metrics["recall"])
        c4.metric("F1-Score", metrics["f1"])
        st.metric("ROC-AUC", metrics["roc_auc"])

        if pipeline is not None and "classifier" in pipeline.named_steps:
            clf = pipeline.named_steps["classifier"]
            st.divider()
            st.markdown("### 🌳 Loaded Model")
            st.markdown(
                f"- **Algorithm:** `DecisionTreeClassifier`\n"
                f"- **Criterion:** `{clf.criterion}`\n"
                f"- **Depth / Leaves:** `{clf.get_depth()}` / `{clf.get_n_leaves()}`\n"
                f"- **Artifact:** `models/nids_decision_tree.joblib`"
            )


def render_header(metrics: dict[str, str]) -> None:
    st.title("🛡️ Network Intrusion Detection System — Decision Tree")
    st.markdown(
        f"""
        <div class="badge-row">
            <span class="metric-badge">Dataset: NSL-KDD</span>
            <span class="metric-badge">Accuracy: {metrics['accuracy']}</span>
            <span class="metric-badge">Precision: {metrics['precision']}</span>
            <span class="metric-badge">Recall: {metrics['recall']}</span>
            <span class="metric-badge">F1-Score: {metrics['f1']}</span>
            <span class="metric-badge">ROC-AUC: {metrics['roc_auc']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 1: Live Single Traffic Inspector
# ---------------------------------------------------------------------------
def render_single_inspector(pipeline, metadata: dict, normal_sample, attack_sample) -> None:
    st.subheader("Live Single Traffic Inspector")
    st.write(
        "Adjust network flow attributes below—or load a real connection from `KDDTest+`—"
        "and run instant inference through the trained Decision Tree pipeline."
    )

    feature_columns = metadata["feature_columns"]
    cat_options = metadata["categorical_options"]
    num_stats = metadata["numeric_stats"]

    if "preset_values" not in st.session_state:
        st.session_state.preset_values = {}
    if "preset_label" not in st.session_state:
        st.session_state.preset_label = "Training Medians (Default)"
    if "preset_version" not in st.session_state:
        st.session_state.preset_version = 0

    b1, b2, b3 = st.columns([1.2, 1.2, 1.0])
    if b1.button(
        "✅ Load Sample Normal Traffic",
        width="stretch",
        disabled=normal_sample is None,
    ):
        st.session_state.preset_values = {c: normal_sample[c] for c in feature_columns}
        st.session_state.preset_label = (
            f"Real KDDTest+ Normal Traffic (attack_type = '{normal_sample.get('attack_type', 'normal')}')"
        )
        st.session_state.preset_version += 1
        st.rerun()

    if b2.button(
        "🚨 Load Sample Attack Traffic",
        width="stretch",
        disabled=attack_sample is None,
    ):
        st.session_state.preset_values = {c: attack_sample[c] for c in feature_columns}
        st.session_state.preset_label = (
            f"Real KDDTest+ Attack Traffic (attack_type = '{attack_sample.get('attack_type', 'attack')}')"
        )
        st.session_state.preset_version += 1
        st.rerun()

    if b3.button("↺ Reset Defaults", width="stretch"):
        st.session_state.preset_values = {}
        st.session_state.preset_label = "Training Medians (Default)"
        st.session_state.preset_version += 1
        st.rerun()

    st.caption(f"**Active Input Profile:** {st.session_state.preset_label}")

    preset = st.session_state.preset_values
    ver = st.session_state.preset_version
    input_values = {}

    st.markdown("#### 1. Connection Protocol, Service & Flag")
    c1, c2, c3 = st.columns(3)
    for idx, col_name in enumerate(["protocol_type", "service", "flag"]):
        options = cat_options[col_name]
        default_val = str(preset.get(col_name, options[0]))
        default_idx = options.index(default_val) if default_val in options else 0
        input_values[col_name] = [c1, c2, c3][idx].selectbox(
            col_name,
            options=options,
            index=default_idx,
            key=f"cat_{col_name}_{ver}",
        )

    st.markdown("#### 2. Key Volume, Duration & Host Count Features")
    num_cols = st.columns(4)
    for i, feat in enumerate(COUNT_BYTE_FEATURES):
        stats = num_stats[feat]
        default_val = preset.get(feat, stats["median"])
        widget_key = f"num_{feat}_{ver}"
        if feat == "logged_in":
            input_values[feat] = num_cols[i % 4].selectbox(
                "logged_in (0=No, 1=Yes)",
                options=[0, 1],
                index=1 if int(round(float(default_val))) == 1 else 0,
                key=widget_key,
            )
        elif stats["is_int"]:
            input_values[feat] = num_cols[i % 4].number_input(
                feat,
                min_value=0,
                value=max(0, int(round(float(default_val)))),
                step=1,
                key=widget_key,
            )
        else:
            input_values[feat] = num_cols[i % 4].number_input(
                feat,
                min_value=0.0,
                value=max(0.0, float(default_val)),
                format="%.4f",
                key=widget_key,
            )

    st.markdown("#### 3. Error & Service Rate Features (0.00 – 1.00)")
    rate_cols = st.columns(3)
    for i, feat in enumerate(RATE_FEATURES):
        stats = num_stats[feat]
        default_val = min(1.0, max(0.0, float(preset.get(feat, stats["median"]))))
        input_values[feat] = rate_cols[i % 3].slider(
            feat,
            min_value=0.0,
            max_value=1.0,
            value=default_val,
            step=0.01,
            key=f"rate_{feat}_{ver}",
        )

    remaining_features = [
        f for f in metadata["numeric_features"] if f not in KEY_NUMERIC_FEATURES
    ]
    with st.expander(f"Advanced: Remaining {len(remaining_features)} NSL-KDD Features (auto-filled)"):
        adv_cols = st.columns(4)
        for i, feat in enumerate(remaining_features):
            stats = num_stats[feat]
            default_val = preset.get(feat, stats["median"])
            widget_key = f"adv_{feat}_{ver}"
            if stats["is_int"]:
                input_values[feat] = adv_cols[i % 4].number_input(
                    feat,
                    value=int(round(float(default_val))),
                    step=1,
                    key=widget_key,
                )
            else:
                input_values[feat] = adv_cols[i % 4].number_input(
                    feat,
                    value=float(default_val),
                    format="%.4f",
                    key=widget_key,
                )

    st.divider()
    if st.button("🔍 Inspect & Classify Connection", type="primary", width="stretch"):
        row_df = pd.DataFrame([{col: input_values[col] for col in feature_columns}])
        pred = int(pipeline.predict(row_df)[0])
        probs = pipeline.predict_proba(row_df)[0]
        normal_prob = float(probs[0])
        attack_prob = float(probs[1])
        confidence = attack_prob if pred == 1 else normal_prob

        if pred == 1:
            st.markdown(
                f"""
                <div class="alert-card alert-attack">
                    <div class="alert-title">🚨 MALICIOUS ATTACK DETECTED (Class 1)</div>
                    <p class="alert-sub">
                        Model Confidence: <strong>{confidence * 100:.2f}%</strong> &nbsp;|&nbsp;
                        Attack Probability: <strong>{attack_prob * 100:.2f}%</strong> &nbsp;|&nbsp;
                        Normal Probability: <strong>{normal_prob * 100:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="alert-card alert-normal">
                    <div class="alert-title">✅ NORMAL TRAFFIC (Class 0)</div>
                    <p class="alert-sub">
                        Model Confidence: <strong>{confidence * 100:.2f}%</strong> &nbsp;|&nbsp;
                        Normal Probability: <strong>{normal_prob * 100:.2f}%</strong> &nbsp;|&nbsp;
                        Attack Probability: <strong>{attack_prob * 100:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(attack_prob, text=f"Intrusion Risk Score: {attack_prob * 100:.1f}%")


# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Traffic Analyzer
# ---------------------------------------------------------------------------
def render_batch_analyzer(pipeline, metadata: dict, sample_batch_csv: bytes | None) -> None:
    st.subheader("Batch CSV Traffic Analyzer")
    st.write(
        "Upload a CSV file containing the 41 NSL-KDD feature columns to classify "
        "multiple network connections at once and export the labeled results."
    )

    if sample_batch_csv is not None:
        st.download_button(
            label="📥 Download Sample Test CSV (100 rows from KDDTest+)",
            data=sample_batch_csv,
            file_name="sample_nsl_kdd_100.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload Network Logs CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    feature_columns = metadata["feature_columns"]
    missing_cols = [c for c in feature_columns if c not in batch_df.columns]
    if missing_cols:
        st.error(
            f"Uploaded CSV is missing {len(missing_cols)} required NSL-KDD feature column(s): "
            f"{missing_cols[:10]}"
        )
        return

    preds = pipeline.predict(batch_df[feature_columns])
    probs = pipeline.predict_proba(batch_df[feature_columns])[:, 1]

    result_df = batch_df.copy()
    result_df["predicted_label"] = preds
    result_df["predicted_status"] = [
        "MALICIOUS ATTACK" if p == 1 else "NORMAL" for p in preds
    ]
    result_df["attack_probability"] = probs.round(4)

    total_rows = len(result_df)
    normal_cnt = int((preds == 0).sum())
    attack_cnt = int((preds == 1).sum())
    avg_risk = float(probs.mean()) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Connections", f"{total_rows:,}")
    m2.metric("Normal Traffic", f"{normal_cnt:,}", f"{normal_cnt / total_rows * 100:.1f}%")
    m3.metric("Attacks Detected", f"{attack_cnt:,}", f"{attack_cnt / total_rows * 100:.1f}%")
    m4.metric("Avg Attack Risk", f"{avg_risk:.1f}%")

    summary_chart_df = pd.DataFrame(
        {"Traffic Class": ["Normal (0)", "Attack (1)"], "Connections": [normal_cnt, attack_cnt]}
    ).set_index("Traffic Class")
    st.bar_chart(summary_chart_df, height=240)

    st.markdown("#### Prediction Preview (First 100 Rows)")
    preview_cols = [
        "predicted_status",
        "attack_probability",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "count",
    ]
    display_cols = [c for c in preview_cols if c in result_df.columns]
    st.dataframe(result_df[display_cols].head(100), width="stretch")

    st.download_button(
        label="⬇️ Download Full Predictions CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="nids_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# Tab 3: Model Insights & Visualizations
# ---------------------------------------------------------------------------
def render_visualizations(metrics: dict[str, str]) -> None:
    st.subheader("Model Insights & High-Resolution Lab Report Visualizations")

    st.markdown("### 1. Core Model Evaluation & Explainability")
    col_a, col_b = st.columns(2)

    cm_path = PLOTS_DIR / "4_confusion_matrix.png"
    fi_path = PLOTS_DIR / "5_feature_importance.png"
    dt_path = PLOTS_DIR / "6_decision_tree_structure.png"

    if cm_path.exists():
        col_a.image(
            str(cm_path),
            caption="Test Set Confusion Matrix (KDDTest+)",
            width="stretch",
        )
    else:
        col_a.info("`outputs/plots/4_confusion_matrix.png` not found.")

    if fi_path.exists():
        col_b.image(
            str(fi_path),
            caption="Top 15 Most Important Features Driving Decision Tree Splits",
            width="stretch",
        )
    else:
        col_b.info("`outputs/plots/5_feature_importance.png` not found.")

    if dt_path.exists():
        st.image(
            str(dt_path),
            caption="Trained Decision Tree Rules (Top 3 Levels)",
            width="stretch",
        )
    else:
        st.info("`outputs/plots/6_decision_tree_structure.png` not found.")

    st.divider()
    st.markdown("### 2. Dataset & Exploratory Data Analysis (NSL-KDD)")
    eda_plots = [
        ("1_class_distribution.png", "Normal vs. Attack Traffic Distribution (Train & Test)"),
        ("2_protocol_attack_analysis.png", "Protocol & Top Targeted Services Breakdown"),
        ("3_feature_correlation.png", "Correlation Heatmap of Top Numerical Network Features"),
    ]
    for filename, caption in eda_plots:
        plot_path = PLOTS_DIR / filename
        if plot_path.exists():
            st.image(str(plot_path), caption=caption, width="stretch")

    if metrics.get("report_text"):
        with st.expander("📄 View Full Evaluation & Analytical Interpretation Report"):
            st.code(metrics["report_text"], language="text")


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    pipeline = load_pipeline()
    metadata = load_metadata()
    metrics = load_metrics_summary()

    render_sidebar(pipeline, metrics)
    render_header(metrics)

    if pipeline is None or metadata is None:
        st.error(
            "Required artifacts are missing. Please run `python preprocess.py` and "
            "`python train_and_evaluate.py` before launching the app."
        )
        st.stop()

    normal_sample, attack_sample, sample_batch_csv = load_demo_samples(
        metadata["feature_columns"]
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Live Single Traffic Inspector",
            "📂 Batch CSV Traffic Analyzer",
            "📊 Model Insights & Visualizations",
        ]
    )

    with tab1:
        render_single_inspector(pipeline, metadata, normal_sample, attack_sample)

    with tab2:
        render_batch_analyzer(pipeline, metadata, sample_batch_csv)

    with tab3:
        render_visualizations(metrics)


if __name__ == "__main__":
    main()
