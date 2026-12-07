"""
Complete Machine Learning Training, Tuning, Evaluation & Visualization Pipeline
for Network Intrusion Detection System (NIDS) using Decision Tree on NSL-KDD.

Outputs:
- Trained end-to-end Pipeline : models/nids_decision_tree.joblib
- Evaluation & Analysis Report: outputs/metrics_report.txt
- 6 High-Res (300 DPI) Charts : outputs/plots/
    1_class_distribution.png
    2_protocol_attack_analysis.png
    3_feature_correlation.png
    4_confusion_matrix.png
    5_feature_importance.png
    6_decision_tree_structure.png
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Use non-interactive backend for reliable headless PNG generation
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Paths & Styling
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

MODEL_OUTPUT_PATH = MODELS_DIR / "nids_decision_tree.joblib"
METRICS_REPORT_PATH = OUTPUTS_DIR / "metrics_report.txt"

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------
def load_data():
    """Load cleaned train/test splits and the fitted ColumnTransformer."""
    train_df = pd.read_csv(PROCESSED_DIR / "train_clean.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_clean.csv")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")

    feature_cols = [c for c in train_df.columns if c not in ("attack_type", "label")]
    X_train_raw = train_df[feature_cols]
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_test_raw = test_df[feature_cols]
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    encoded_feature_names = preprocessor.get_feature_names_out().tolist()

    return (
        train_df,
        test_df,
        preprocessor,
        X_train,
        y_train,
        X_test,
        y_test,
        encoded_feature_names,
    )


# ---------------------------------------------------------------------------
# 2. Model Training & Hyperparameter Tuning
# ---------------------------------------------------------------------------
def tune_and_train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[DecisionTreeClassifier, pd.DataFrame, dict]:
    """
    Compare DecisionTreeClassifier configurations across:
      - criterion: ['gini', 'entropy']
      - max_depth: [5, 10, 15, None]
    using Stratified 5-Fold CV to monitor overfitting (Train vs CV F1 gap)
    and select the best generalizing bounded/regularized model.
    """
    criteria = ["gini", "entropy"]
    max_depths = [5, 10, 15, None]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    records = []
    for criterion in criteria:
        for max_depth in max_depths:
            clf = DecisionTreeClassifier(
                criterion=criterion,
                max_depth=max_depth,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            )
            cv_res = cross_validate(
                clf,
                X_train,
                y_train,
                cv=cv,
                scoring={"accuracy": "accuracy", "f1": "f1"},
                return_train_score=True,
                n_jobs=-1,
            )
            train_f1 = float(np.mean(cv_res["train_f1"]))
            cv_f1 = float(np.mean(cv_res["test_f1"]))
            cv_acc = float(np.mean(cv_res["test_accuracy"]))
            overfit_gap = train_f1 - cv_f1

            records.append(
                {
                    "criterion": criterion,
                    "max_depth": "None" if max_depth is None else str(max_depth),
                    "max_depth_val": max_depth,
                    "train_f1": train_f1,
                    "cv_f1": cv_f1,
                    "cv_accuracy": cv_acc,
                    "overfit_gap": overfit_gap,
                }
            )

    results_df = pd.DataFrame(records).sort_values(
        by=["cv_f1", "overfit_gap"], ascending=[False, True]
    ).reset_index(drop=True)

    # Select best generalizing model:
    # Prefer a bounded max_depth if within 0.002 CV F1 of the overall top score
    # to curb overfitting on unseen zero-day attacks in KDDTest+.
    top_cv_f1 = float(results_df["cv_f1"].max())
    bounded_candidates = results_df[
        (results_df["max_depth"] != "None")
        & (results_df["cv_f1"] >= top_cv_f1 - 0.002)
    ].sort_values(by=["overfit_gap", "cv_f1"], ascending=[True, False])

    if not bounded_candidates.empty:
        best_row = bounded_candidates.iloc[0]
    else:
        best_row = results_df.iloc[0]

    best_params = {
        "criterion": str(best_row["criterion"]),
        "max_depth": None
        if best_row["max_depth"] == "None"
        else int(best_row["max_depth"]),
        "min_samples_leaf": 5,
        "random_state": RANDOM_STATE,
    }

    best_dt = DecisionTreeClassifier(**best_params)
    best_dt.fit(X_train, y_train)

    return best_dt, results_df, best_params


# ---------------------------------------------------------------------------
# 3. Evaluation & Plain-English Analytical Interpretation
# ---------------------------------------------------------------------------
def evaluate_and_save_report(
    best_dt: DecisionTreeClassifier,
    results_df: pd.DataFrame,
    best_params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate best model on KDDTest+ and save metrics_report.txt."""
    y_train_pred = best_dt.predict(X_train)
    y_pred = best_dt.predict(X_test)
    y_prob = best_dt.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    cls_report = classification_report(
        y_test, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4
    )

    display_table = results_df[
        ["criterion", "max_depth", "train_f1", "cv_f1", "cv_accuracy", "overfit_gap"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")

    interpretation = f"""\
ANALYTICAL INTERPRETATION FOR NETWORK INTRUSION DETECTION (NIDS)
----------------------------------------------------------------
1. Why Recall Matters Most (False Negatives = {fn:,} missed attacks):
   In a Network Intrusion Detection System, Recall (True Positive Rate = {recall:.4f})
   measures the fraction of actual cyberattacks that the model successfully flags.
   A False Negative (FN) means a malicious connection slips past the detector
   labeled as "Normal". In real enterprise networks, even a small number of missed
   intrusions can lead to data exfiltration, ransomware deployment, or lateral
   movement across internal hosts. Note that NSL-KDD's KDDTest+ contains novel
   ("zero-day") attack types not seen in KDDTrain+, which is why test Recall is
   typically much lower than training Recall and represents the primary challenge
   for signature-like tree models.

2. Why Precision Matters (False Positives = {fp:,} false alarms):
   Precision ({precision:.4f}) measures how trustworthy an intrusion alert is—when
   the NIDS raises an alarm, how often is it truly an attack? A False Positive (FP)
   flags legitimate user or service traffic as malicious. High FP rates cause two
   operational failures: (a) "alert fatigue" for Security Operations Center (SOC)
   analysts who begin ignoring warnings, and (b) service disruption if the NIDS is
   connected to an automated Intrusion Prevention System (IPS) that drops packets.

3. Balancing the Trade-off (F1-Score = {f1:.4f}, ROC-AUC = {roc_auc:.4f}):
   Because both missed attacks (FN) and false alarms (FP) carry high operational
   costs, F1-Score (the harmonic mean of Precision and Recall) and ROC-AUC are far
   more informative than raw Accuracy ({test_acc:.4f}). Here, the model achieves very
   high Precision ({precision * 100:.2f}%—very few false alarms on normal traffic)
   while detecting {recall * 100:.2f}% of test attacks. In a security-critical
   deployment, analysts can lower the decision probability threshold below 0.50 or
   combine the Decision Tree with an ensemble/anomaly detector to boost Recall on
   novel attack patterns at the cost of a controlled increase in False Positives.
"""

    report_text = f"""\
========================================================================
NETWORK INTRUSION DETECTION SYSTEM (NIDS) - DECISION TREE EVALUATION
========================================================================

1. HYPERPARAMETER TUNING SUMMARY (5-Fold Stratified CV on KDDTrain+)
------------------------------------------------------------------------
{display_table}

2. SELECTED MODEL CONFIGURATION
------------------------------------------------------------------------
- Criterion         : {best_params['criterion']}
- Max Depth         : {best_params['max_depth']} (actual fitted depth: {best_dt.get_depth()})
- Min Samples Leaf  : {best_params['min_samples_leaf']}
- Number of Leaves  : {best_dt.get_n_leaves()}
- Train Accuracy    : {train_acc:.4f}

3. TEST SET PERFORMANCE METRICS (KDDTest+, n = {len(y_test):,})
------------------------------------------------------------------------
- Accuracy          : {test_acc:.4f} ({test_acc * 100:.2f}%)
- Precision (Attack): {precision:.4f} ({precision * 100:.2f}%)
- Recall (Attack)   : {recall:.4f} ({recall * 100:.2f}%)
- F1-Score (Attack) : {f1:.4f} ({f1 * 100:.2f}%)
- ROC-AUC           : {roc_auc:.4f}

Confusion Matrix Breakdown:
- True Negatives  (Normal -> Normal) : {tn:>6,}
- False Positives (Normal -> Attack) : {fp:>6,}
- False Negatives (Attack -> Normal) : {fn:>6,}
- True Positives  (Attack -> Attack) : {tp:>6,}

4. FULL CLASSIFICATION REPORT
------------------------------------------------------------------------
{cls_report}

5. {interpretation}
========================================================================
"""

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_REPORT_PATH.write_text(report_text, encoding="utf-8")

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "cm": cm,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "report_text": report_text,
    }


# ---------------------------------------------------------------------------
# 4. Generate 6 High-Resolution (300 DPI) Visualizations
# ---------------------------------------------------------------------------
def generate_all_plots(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_dt: DecisionTreeClassifier,
    encoded_feature_names: list[str],
    cm: np.ndarray,
) -> list[Path]:
    """Generate and save all 6 high-res PNG charts to outputs/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # ------------------------------------------------------------------
    # Plot 1: Class Distribution (Normal vs Attack with counts & %)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=False)
    palette = ["#2ecc71", "#e74c3c"]

    for ax, (split_title, df) in zip(
        axes, [("Training Set (KDDTrain+)", train_df), ("Test Set (KDDTest+)", test_df)]
    ):
        counts = df["label"].value_counts().sort_index()
        labels = ["Normal (0)", "Attack (1)"]
        values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
        total = sum(values)

        bars = ax.bar(labels, values, color=palette, width=0.55, edgecolor="black", alpha=0.9)
        ax.set_title(split_title, fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("Number of Connections")
        ax.set_ylim(0, max(values) * 1.18)

        for bar, val in zip(bars, values):
            pct = (val / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(values) * 0.025,
                f"{val:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
            )

    fig.suptitle(
        "NSL-KDD Traffic Class Distribution: Normal vs. Attack",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p1 = PLOTS_DIR / "1_class_distribution.png"
    plt.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # ------------------------------------------------------------------
    # Plot 2: Protocol & Top Targeted Services Attack Analysis
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Protocol Type vs Normal/Attack
    proto_order = ["tcp", "udp", "icmp"]
    proto_counts = (
        train_df.groupby(["protocol_type", "label"]).size().unstack(fill_value=0)
    )
    proto_counts = proto_counts.reindex(proto_order).fillna(0)
    x = np.arange(len(proto_order))
    width = 0.36
    b0 = axes[0].bar(
        x - width / 2,
        proto_counts[0],
        width,
        label="Normal (0)",
        color="#2ecc71",
        edgecolor="black",
    )
    b1 = axes[0].bar(
        x + width / 2,
        proto_counts[1],
        width,
        label="Attack (1)",
        color="#e74c3c",
        edgecolor="black",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([p.upper() for p in proto_order], fontweight="bold")
    axes[0].set_title("Normal vs. Attack by Protocol Type (Train)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Number of Connections")
    axes[0].legend(title="Traffic Class")
    axes[0].bar_label(b0, fmt="%,.0f", padding=3, fontsize=8.5)
    axes[0].bar_label(b1, fmt="%,.0f", padding=3, fontsize=8.5)
    axes[0].set_ylim(0, proto_counts.to_numpy().max() * 1.15)

    # Right: Top 10 Targeted Services (Attack Connections)
    top_services = (
        train_df[train_df["label"] == 1]["service"].value_counts().head(10)
    )
    sns.barplot(
        x=top_services.values,
        y=top_services.index,
        hue=top_services.index,
        palette="Reds_r",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top 10 Most Targeted Network Services (Attacks)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Attack Connections")
    axes[1].set_ylabel("Network Service")
    for idx, val in enumerate(top_services.values):
        axes[1].text(val + top_services.values.max() * 0.015, idx, f"{val:,}", va="center", fontsize=9.5)
    axes[1].set_xlim(0, top_services.values.max() * 1.16)

    fig.suptitle(
        "Protocol & Service-Level Intrusion Breakdown (NSL-KDD)",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p2 = PLOTS_DIR / "2_protocol_attack_analysis.png"
    plt.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # ------------------------------------------------------------------
    # Plot 3: Feature Correlation Heatmap (Top 14 Numeric Features + Label)
    # ------------------------------------------------------------------
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    non_const_cols = [c for c in numeric_cols if train_df[c].nunique() > 1]
    corr_target = (
        train_df[non_const_cols].corr()["label"].abs().sort_values(ascending=False)
    )
    top_corr_cols = corr_target.head(15).index.tolist()
    corr_matrix = train_df[top_corr_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap of Top 14 Numerical Network Flow Features & Label",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    p3 = PLOTS_DIR / "3_feature_correlation.png"
    plt.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # ------------------------------------------------------------------
    # Plot 4: Test Set Confusion Matrix Heatmap (Counts + Row %)
    # ------------------------------------------------------------------
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums * 100.0
    annot_labels = np.array(
        [
            [f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ]
    )

    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1,
        linecolor="white",
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        "Decision Tree Confusion Matrix on KDDTest+",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p4 = PLOTS_DIR / "4_confusion_matrix.png"
    plt.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # ------------------------------------------------------------------
    # Plot 5: Top 15 Feature Importances (Horizontal Bar Chart)
    # ------------------------------------------------------------------
    importances = pd.Series(
        best_dt.feature_importances_, index=encoded_feature_names
    )
    top15 = importances.sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(11, 6.8))
    sns.barplot(
        x=top15.values,
        y=top15.index,
        hue=top15.index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(
        "Top 15 Most Important Features Driving Decision Tree Splits",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Feature Importance Score", fontsize=12)
    ax.set_ylabel("Encoded Feature", fontsize=12)
    for idx, val in enumerate(top15.values):
        ax.text(val + top15.values.max() * 0.012, idx, f"{val:.4f}", va="center", fontsize=9.5)
    ax.set_xlim(0, top15.values.max() * 1.15)
    plt.tight_layout()
    p5 = PLOTS_DIR / "5_feature_importance.png"
    plt.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # ------------------------------------------------------------------
    # Plot 6: Decision Tree Structure (Top 3 Levels for Readability)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(22, 11))
    plot_tree(
        best_dt,
        max_depth=3,
        feature_names=encoded_feature_names,
        class_names=["Normal", "Attack"],
        filled=True,
        rounded=True,
        proportion=False,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Trained Decision Tree Rules (Top 3 Levels | Full Depth = {best_dt.get_depth()})",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    plt.tight_layout()
    p6 = PLOTS_DIR / "6_decision_tree_structure.png"
    plt.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    print("[INFO] Loading preprocessed NSL-KDD datasets and ColumnTransformer...")
    (
        train_df,
        test_df,
        preprocessor,
        X_train,
        y_train,
        X_test,
        y_test,
        encoded_feature_names,
    ) = load_data()

    print("[INFO] Running Decision Tree hyperparameter experiments (max_depth & criterion)...")
    best_dt, results_df, best_params = tune_and_train_decision_tree(X_train, y_train)

    print("[INFO] Saving end-to-end pipeline to models/nids_decision_tree.joblib...")
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", best_dt),
        ]
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, MODEL_OUTPUT_PATH)

    print("[INFO] Evaluating on KDDTest+ and saving outputs/metrics_report.txt...")
    eval_results = evaluate_and_save_report(
        best_dt=best_dt,
        results_df=results_df,
        best_params=best_params,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    print("[INFO] Generating 6 high-resolution (300 DPI) plots in outputs/plots/...")
    saved_plots = generate_all_plots(
        train_df=train_df,
        test_df=test_df,
        best_dt=best_dt,
        encoded_feature_names=encoded_feature_names,
        cm=eval_results["cm"],
    )

    print(eval_results["report_text"])
    print("[INFO] Generated Artifacts:")
    print(f"   - {MODEL_OUTPUT_PATH}")
    print(f"   - {METRICS_REPORT_PATH}")
    for p in saved_plots:
        print(f"   - {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
