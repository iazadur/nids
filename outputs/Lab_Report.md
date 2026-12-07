<div align="center">

# WORLD UNIVERSITY OF BANGLADESH (WUB)
### Department of Computer Science and Engineering

---

## LAB PROJECT REPORT

### Course Title: Artificial Intelligence and Neural Network

# Network Intrusion Detection System Using Decision Tree

---

**Submitted By:**  
**Name:** Md. Azadur Rahman  
**Student ID:** 4478  
**Batch:** CSE 66B  
**Department:** Computer Science and Engineering  
**Institution:** World University of Bangladesh  

**Date of Submission:** December 2026

</div>

---

## Abstract

Modern computer networks face persistent and evolving cyber threats ranging from Denial-of-Service (DoS) floods to stealthy reconnaissance probes and unauthorized privilege escalation. Traditional signature-based intrusion detection systems struggle to keep pace with high-volume traffic and novel attack patterns. This lab project designs, implements, and evaluates an automated **Network Intrusion Detection System (NIDS)** built around a supervised **Decision Tree Classifier** trained on the benchmark **NSL-KDD** dataset (`125,973` training connections and `22,544` test connections). A reproducible end-to-end machine learning pipeline was engineered in Python using `scikit-learn`, incorporating automated dataset acquisition, cleaning, binary target encoding (`0 = Normal`, `1 = Attack`), leakage-free categorical one-hot encoding via `ColumnTransformer` (`41` raw features expanded to `122` encoded features), and 5-fold stratified cross-validation across `criterion` (`gini` vs. `entropy`) and `max_depth` (`5, 10, 15, None`) to mitigate overfitting. The selected model (`criterion="gini"`, `max_depth=10`, `min_samples_leaf=5`, `104` leaves) achieves **78.57% Accuracy**, **91.97% Precision**, **68.32% Recall**, **78.40% F1-Score**, and **0.7877 ROC-AUC** on the unseen `KDDTest+` benchmark containing 17 zero-day attack types absent from training. Finally, the trained pipeline (`models/nids_decision_tree.joblib`) is deployed in an interactive **Streamlit** web application supporting live single-connection inspection, batch CSV log analysis, and embedded evaluation visualizations.

---

## Table of Contents

1. [Chapter 1: Introduction](#chapter-1-introduction)
2. [Chapter 2: Dataset Description](#chapter-2-dataset-description)
3. [Chapter 3: Methodology](#chapter-3-methodology)
4. [Chapter 4: Implementation](#chapter-4-implementation)
5. [Chapter 5: Results and Performance Evaluation](#chapter-5-results-and-performance-evaluation)
6. [Chapter 6: Conclusion and Future Work](#chapter-6-conclusion-and-future-work)
7. [References](#references)
8. [Appendix](#appendix)

---

# Chapter 1: Introduction

## 1.1 Background

As enterprise infrastructure, cloud services, financial institutions, and academic networks grow increasingly interconnected, network security has become a foundational requirement of modern computing. A **Network Intrusion Detection System (NIDS)** monitors network flow metadata and traffic patterns to distinguish legitimate ("Normal") communications from malicious ("Attack") activities such as Denial-of-Service (DoS), port scanning/probing, Remote-to-Local (R2L) exploitation, and User-to-Root (U2R) privilege escalation.

Historically, intrusion detection relied on manually authored signature databases (e.g., rule-matching engines). While effective against known attack payloads, pure signature systems require continuous human curation and degrade rapidly when attackers mutate packet headers or launch zero-day exploits. Machine Learning (ML) addresses this limitation by learning statistical decision boundaries directly from labeled network connection records. Among supervised learning models, the **Decision Tree Classifier** is particularly well-suited for NIDS research and education because it handles heterogeneous numerical and categorical flow attributes, executes inference in microseconds, and produces transparent, human-auditable `if–then` security rules.

## 1.2 Problem Statement

Network security teams must accurately classify thousands of concurrent connections per second while navigating two competing operational risks:
1. **False Negatives (Missed Intrusions):** Classifying malicious traffic as normal allows attackers to compromise hosts, exfiltrate data, or disrupt availability.
2. **False Positives (False Alarms):** Misclassifying legitimate user traffic as malicious triggers Security Operations Center (SOC) alert fatigue and can cause automated firewalls to block critical services.

Furthermore, real-world traffic distributions shift over time as novel attack variants emerge. Therefore, the core problem addressed in this project is to build a reproducible, well-regularized Decision Tree NIDS on the NSL-KDD benchmark that avoids overfitting to training signatures, generalizes reliably to unseen test traffic, and exposes its predictions through an intuitive web interface.

## 1.3 Project Objectives

The specific objectives of this lab project are:
1. **Data Engineering:** Automatically acquire the standard NSL-KDD (`KDDTrain+` and `KDDTest+`) datasets, attach the official 43 column headers, clean anomalies, and construct a reusable `scikit-learn` `ColumnTransformer` preprocessing pipeline.
2. **Exploratory Data Analysis (EDA):** Analyze class balance, protocol-level intrusion rates (`TCP`, `UDP`, `ICMP`), top targeted network services, and numerical feature correlations.
3. **Model Training & Regularization:** Train a `DecisionTreeClassifier`, systematically compare `criterion` (`gini` vs. `entropy`) and `max_depth` (`5, 10, 15, None`) using 5-fold stratified cross-validation, and select the best-generalizing bounded tree.
4. **Comprehensive Evaluation:** Evaluate the final model on `KDDTest+` using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, Feature Importance, and Tree Rule Visualization, supported by 6 high-resolution (300 DPI) analytical figures.
5. **Interactive Deployment:** Package the complete preprocessing and classification pipeline into a serialized artifact (`models/nids_decision_tree.joblib`) and deploy a presentation-ready **Streamlit** web application (`app.py`) for single-connection and batch CSV intrusion detection.

## 1.4 Scope

This project focuses on **binary network intrusion detection** (`0 = Normal`, `1 = Attack`) using offline flow-level connection records from the NSL-KDD dataset rather than live kernel-level packet capture. All preprocessing, model training, evaluation, and interactive inference are executed locally in Python. Multi-class attack family classification and live NIC packet sniffing are discussed as structured extensions in Chapter 6.

## 1.5 Motivation and Significance

Understanding how machine learning detects cyberattacks bridges Artificial Intelligence theory with practical cybersecurity defense. Unlike opaque black-box neural networks, a regularized Decision Tree enables students and security analysts to inspect the exact thresholds—such as `src_bytes`, `service`, and `dst_host_same_srv_rate`—that separate benign sessions from intrusions. Building the complete lifecycle from raw CSV ingestion to a deployed Streamlit dashboard demonstrates production-grade ML engineering practices including leakage prevention, cross-validation, artifact serialization, and reproducible reporting.

---

# Chapter 2: Dataset Description

## 2.1 Introduction

This project utilizes the **NSL-KDD** (Network Security Laboratory – Knowledge Discovery in Databases) dataset, proposed by Tavallaee et al. as an improved benchmark over the legacy KDD Cup 1999 intrusion dataset. NSL-KDD eliminates redundant duplicate records from the training and test splits, preventing classifiers from being biased toward frequent attack types and ensuring fairer evaluation across diverse difficulty levels.

## 2.2 Dataset Source

The dataset was programmatically downloaded inside `preprocess.py` from the verified public NSL-KDD GitHub mirror:
- **Training Set (`KDDTrain+.txt`):** `https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt`
- **Testing Set (`KDDTest+.txt`):** `https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt`
- **Original Benchmark Repository:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick (`https://www.unb.ca/cic/datasets/nsl.html`).

## 2.3 Dataset Dimensions and Split Summary

Each raw text file contains **43 comma-separated columns** (`41` network flow input features + `attack_type` + `difficulty_level`). After dropping `difficulty_level` and verifying missing/duplicate records, the exact dataset dimensions produced by `preprocess.py` are summarized in Table 2.1.

**Table 2.1: NSL-KDD Dataset Dimensions and Cleaning Summary**

| Metric | Training Set (`KDDTrain+`) | Testing Set (`KDDTest+`) |
| --- | ---: | ---: |
| Raw Rows Loaded | 125,973 | 22,544 |
| Raw Columns (with `attack_type` & `difficulty_level`) | 43 | 43 |
| Missing Values Handled | 0 | 0 |
| Exact Duplicate Rows Removed | 0 | 0 |
| Final Cleaned Rows | 125,973 | 22,544 |
| Raw Input Features (`X`) | 41 | 41 |
| Encoded Feature Matrix Shape (`ColumnTransformer`) | `(125973, 122)` | `(22544, 122)` |
| Unique Attack Sub-types (excluding `normal`) | 22 | 37 (17 unseen in train) |

## 2.4 Input Features Description

The 41 raw input features fall into four standard NSL-KDD groups: **Basic TCP/IP Connection Features** (9), **Content Features** (13), **Time-Based Traffic Features** (9), and **Host-Based Traffic Features** (10). Table 2.2 summarizes the primary feature categories and key attributes.

**Table 2.2: NSL-KDD Input Features Description (41 Features)**

| Feature Group | Feature Names | Data Type | Description |
| --- | --- | --- | --- |
| **Categorical (3)** | `protocol_type` (3 unique), `service` (70 train / 64 test), `flag` (11 unique) | Nominal (String) | Transport protocol (`tcp`, `udp`, `icmp`), destination network service (`http`, `private`, `ftp_data`, etc.), and TCP connection status flag (`SF`, `S0`, `REJ`, etc.). |
| **Basic Flow (6 numeric)** | `duration`, `src_bytes`, `dst_bytes`, `land`, `wrong_fragment`, `urgent` | Integer | Connection duration (seconds), bytes sent from source to destination and vice versa, same-host/port indicator, wrong fragments, and urgent packets. |
| **Content Features (13 numeric)** | `hot`, `num_failed_logins`, `logged_in`, `num_compromised`, `root_shell`, `su_attempted`, `num_root`, `num_file_creations`, `num_shells`, `num_access_files`, `num_outbound_cmds`, `is_host_login`, `is_guest_login` | Integer / Binary | Domain-knowledge indicators extracted from packet payloads, such as login success, failed authentication attempts, root shell access, and suspicious system file operations. |
| **Time-Based Traffic (9 numeric)** | `count`, `srv_count`, `serror_rate`, `srv_serror_rate`, `rerror_rate`, `srv_rerror_rate`, `same_srv_rate`, `diff_srv_rate`, `srv_diff_host_rate` | Integer / Float `[0, 1]` | Connection statistics aggregated over a 2-second sliding window to the same host or same service, including SYN (`serror`) and REJ (`rerror`) error rates. |
| **Host-Based Traffic (10 numeric)** | `dst_host_count`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_same_src_port_rate`, `dst_host_srv_diff_host_rate`, `dst_host_serror_rate`, `dst_host_srv_serror_rate`, `dst_host_rerror_rate`, `dst_host_srv_rerror_rate` | Integer / Float `[0, 1]` | Historical traffic statistics aggregated over the last 100 connections targeting the same destination host, designed to detect slow, low-rate scans. |

## 2.5 Target Variable Description

The original `attack_type` column labels each row as either `normal` or one of 39 specific intrusion signatures (e.g., `neptune`, `smurf`, `satan`, `ipsweep`, `portsweep`, `warezclient`). For binary intrusion detection, `attack_type` was mapped to an integer target `label`:
- **`0` (Normal):** Benign, authorized network traffic (`attack_type == "normal"`).
- **`1` (Attack):** Any malicious intrusion attempt (`attack_type != "normal"`).

**Table 2.3: Binary Class Distribution Across Splits**

| Split | Normal (`0`) Count | Normal (%) | Attack (`1`) Count | Attack (%) | Total Connections |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Training (`KDDTrain+`)** | 67,343 | 53.46% | 58,630 | 46.54% | 125,973 |
| **Testing (`KDDTest+`)** | 9,711 | 43.08% | 12,833 | 56.92% | 22,544 |

## 2.6 Sample Dataset Records

Table 2.4 displays the first 5 cleaned records from `data/processed/train_clean.csv` across representative flow attributes.

**Table 2.4: First 5 Records of the Cleaned NSL-KDD Training Dataset**

| `duration` | `protocol_type` | `service` | `flag` | `src_bytes` | `dst_bytes` | `count` | `serror_rate` | `same_srv_rate` | `attack_type` | `label` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | `tcp` | `ftp_data` | `SF` | 491 | 0 | 2 | 0.00 | 1.00 | `normal` | 0 |
| 0 | `udp` | `other` | `SF` | 146 | 0 | 13 | 0.00 | 0.08 | `normal` | 0 |
| 0 | `tcp` | `private` | `S0` | 0 | 0 | 123 | 1.00 | 0.05 | `neptune` | 1 |
| 0 | `tcp` | `http` | `SF` | 232 | 8153 | 5 | 0.20 | 1.00 | `normal` | 0 |
| 0 | `tcp` | `http` | `SF` | 199 | 420 | 30 | 0.00 | 1.00 | `normal` | 0 |

---

# Chapter 3: Methodology

## 3.1 Proposed System Overview

The proposed NIDS follows a modular, leakage-free machine learning lifecycle consisting of five stages: (1) Automated Data Acquisition & Cleaning, (2) Scikit-learn `ColumnTransformer` Feature Encoding, (3) Exploratory Data Analysis, (4) Cross-Validated Decision Tree Training & Hyperparameter Regularization, and (5) End-to-End Pipeline Serialization (`joblib`) integrated with a Streamlit web interface for real-time and batch traffic classification.

## 3.2 System Architecture Diagram

```mermaid
flowchart LR
    A["NSL-KDD Raw Files<br/>(KDDTrain+ / KDDTest+)"] --> B["Data Cleaning<br/>(Drop difficulty_level,<br/>Binary Label 0/1)"]
    B --> C["ColumnTransformer<br/>(OneHotEncoder +<br/>Median Imputer)"]
    C --> D["5-Fold Stratified CV<br/>(criterion x max_depth)"]
    D --> E["Best Decision Tree<br/>(gini, max_depth=10)"]
    E --> F["Evaluation & 300-DPI<br/>Lab Report Plots"]
    E --> G["Serialized Pipeline<br/>(nids_decision_tree.joblib)"]
    G --> H["Streamlit Web UI<br/>(Single Inspector &<br/>Batch CSV Analyzer)"]
```

**ASCII Representation (for plain-text/MS Word compatibility):**

```text
+---------------------------+     +------------------------------+     +-------------------------------+
|  NSL-KDD Raw Datasets     | --> |  preprocess.py               | --> |  ColumnTransformer (Fit on    |
|  KDDTrain+ (125,973 rows) |     |  - Attach 43 column names    |     |  Train Split Only)            |
|  KDDTest+  ( 22,544 rows) |     |  - Drop difficulty_level     |     |  - OneHotEncoder (3 cat cols) |
+---------------------------+     |  - Map attack_type -> 0 / 1  |     |  - Median Imputer (38 num)    |
                                  +------------------------------+     |  - Output: 122 features       |
                                                                       +---------------+---------------+
                                                                                       |
                                                                                       v
+---------------------------+     +------------------------------+     +-------------------------------+
|  Streamlit Web UI         | <-- |  models/                     | <-- |  train_and_evaluate.py        |
|  (app.py)                 |     |  nids_decision_tree.joblib   |     |  - 5-Fold Stratified CV       |
|  - Live Traffic Inspector |     |  (Preprocessor + Best DT)    |     |  - Tune gini/entropy & depth  |
|  - Batch CSV Analyzer     |     +------------------------------+     |  - Evaluate on KDDTest+       |
|  - Embedded Report Plots  |                                          |  - Export 6x 300-DPI PNGs     |
+---------------------------+                                          +-------------------------------+
```

## 3.3 Data Preprocessing Steps

All preprocessing is encapsulated in `preprocess.py`:
1. **Column Assignment & Pruning:** Attached the 43 canonical NSL-KDD headers and dropped `difficulty_level` so difficulty metadata cannot leak into predictions.
2. **Type Sanitization & Missing/Duplicate Handling:** Trimmed whitespace on categorical strings, coerced numeric columns strictly to numeric types, verified `0` missing values and `0` exact duplicate rows in both splits, and included `SimpleImputer` transformers inside the pipeline to safeguard live inference against incomplete user inputs.
3. **Binary Target Mapping:** Converted `attack_type` into `label = 0` (`normal`) and `label = 1` (all attack types).
4. **Categorical Encoding (`ColumnTransformer`):** Applied `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to `protocol_type`, `service`, and `flag`, fitting **strictly on `KDDTrain+`** and transforming `KDDTest+`. Using `handle_unknown="ignore"` ensures that unseen categories during live inference never raise runtime exceptions. The 3 categorical columns expanded into `84` one-hot indicators (`3 + 70 + 11`), which combined with the `38` numeric features to yield **122 encoded features**.

## 3.4 Exploratory Data Analysis (EDA) Insights

EDA performed on the cleaned datasets revealed three security-relevant structural patterns:
1. **Class Balance Shift:** `KDDTrain+` is moderately balanced (`53.46%` Normal vs. `46.54%` Attack), whereas `KDDTest+` shifts toward attack traffic (`56.92%` Attack vs. `43.08%` Normal) and introduces **17 unseen attack types**.
2. **Protocol Vulnerability Profile:** In `KDDTrain+`, TCP carries the largest absolute volume (`53,600` Normal vs. `49,089` Attack), UDP is predominantly benign (`12,434` Normal vs. `2,559` Attack), whereas **ICMP is heavily attack-dominated** (`6,982` Attack vs. `1,309` Normal — **84.2%** malicious, largely driven by `smurf` and `ipsweep` attacks).
3. **Top Targeted Services:** The top five attacked services in training are `private` (`20,871`), `eco_i` (`4,089`), `ecr_i` (`2,887`), `http` (`2,289`), and `ftp_data` (`1,876`). Correlation analysis further highlighted strong positive correlations between `label` and SYN-flood error rates (`serror_rate`, `dst_host_serror_rate`) and strong negative correlations with `same_srv_rate` and `logged_in`.

## 3.5 Feature Selection

Decision Trees perform **intrinsic (embedded) feature selection** during recursive partitioning: at every internal node, the algorithm selects the single feature and threshold that maximizes impurity reduction. Rather than discarding features prematurely via manual filters, all 122 encoded features were supplied to the Decision Tree, and post-hoc Gini importance scores were extracted to identify the dominant predictors (`src_bytes` alone accounts for `74.41%` of total impurity reduction, followed by `service_ecr_i` at `7.61%` and `service_http` at `5.67%`).

## 3.6 Train-Test Split Details

Rather than performing a random split on a merged dataset (which would leak identical attack signatures into both train and test sets and artificially inflate accuracy above 99%), this project preserves the **official NSL-KDD benchmark split**:
- **Training Split:** `KDDTrain+` (`125,973` samples, 22 attack types) used for fitting the `ColumnTransformer`, 5-fold stratified cross-validation, and final model training.
- **Holdout Test Split:** `KDDTest+` (`22,544` samples, 37 attack types including 17 zero-day types) kept strictly untouched until final performance evaluation.

## 3.7 Decision Tree Algorithm and Impurity Mathematics

A **Classification and Regression Tree (CART)** recursively partitions the feature space into axis-aligned regions (leaves) that are as pure as possible with respect to the binary target $y \in \{0, 1\}$. At a candidate node $t$ with class probabilities $p_0$ (Normal) and $p_1$ (Attack), impurity is measured using either **Gini Impurity** or **Shannon Entropy**:

$$\text{Gini}(t) = 1 - \sum_{k=0}^{1} p_k^2 = 1 - (p_0^2 + p_1^2)$$

$$\text{Entropy}(t) = -\sum_{k=0}^{1} p_k \log_2(p_k)$$

When splitting node $t$ on feature $x_j \le \theta$ into left child $t_L$ ($N_L$ samples) and right child $t_R$ ($N_R$ samples) where $N = N_L + N_R$, the **Information Gain** (impurity reduction) is:

$$\Delta I(t, j, \theta) = I(t) - \left(\frac{N_L}{N} I(t_L) + \frac{N_R}{N} I(t_R)\right)$$

At each step, the algorithm greedily selects $(j^*, \theta^*)$ maximizing $\Delta I$. Without regularization, a Decision Tree grows until every leaf is pure, memorizing training noise. Bounding `max_depth` and enforcing `min_samples_leaf=5` prunes over-specialized branches and improves out-of-distribution generalization.

## 3.8 Model Training and Hyperparameter Tuning

In `train_and_evaluate.py`, 8 candidate configurations (`criterion` $\in \{\text{gini}, \text{entropy}\}$ $\times$ `max_depth` $\in \{5, 10, 15, \text{None}\}$, with `min_samples_leaf=5`, `random_state=42`) were benchmarked via **5-Fold Stratified Cross-Validation** on `KDDTrain+`. For each configuration, both Training F1 and Validation (CV) F1 were recorded to quantify the **overfitting gap** ($\text{Train F1} - \text{CV F1}$). To prevent overfitting to `KDDTrain+` signatures, the selection rule prioritized bounded trees within `0.002` CV F1 of the maximum score with the smallest overfitting gap—selecting **`criterion="gini"`, `max_depth=10`, `min_samples_leaf=5`** (`104` leaves, overfitting gap `0.0006`).

---

# Chapter 4: Implementation

## 4.1 Hardware and Software Requirements

The project was developed and verified in the following environment:
- **Operating System:** Linux (x86_64, kernel `7.0.0-44-generic`)
- **Processor:** 12-core x86_64 CPU
- **Python Runtime:** Python `3.14.4` (isolated virtual environment `.venv`)
- **Minimum Recommended Hardware:** Dual-core CPU, 4 GB RAM, 500 MB free disk space.

## 4.2 Libraries Used

Table 4.1 lists the exact Python libraries installed from `requirements.txt`.

**Table 4.1: Core Software Libraries and Versions**

| Library | Version | Purpose in Project |
| --- | --- | --- |
| `numpy` | 2.5.5 | Numerical arrays and compressed split storage (`.npz`) |
| `pandas` | 3.1.2 | Tabular ingestion, cleaning, EDA aggregations, CSV export |
| `scikit-learn` | 1.9.1 | `ColumnTransformer`, `OneHotEncoder`, `SimpleImputer`, `DecisionTreeClassifier`, `Pipeline`, CV & evaluation metrics |
| `matplotlib` | 3.11.2 | High-resolution (300 DPI) chart rendering and `plot_tree` |
| `seaborn` | 0.13.2 | Statistical bar charts, correlation heatmap, confusion matrix heatmap |
| `joblib` | 1.6.0 | Serialization of fitted preprocessor and end-to-end NIDS pipeline |
| `streamlit` | 1.68.0 | Interactive multi-tab web application (`app.py`) |
| `requests` | 2.34.2 | Automated HTTP download of NSL-KDD datasets |
| `jupyter` / `nbformat` | 1.1.1 / 5.11.1 | Interactive experiment notebook (`notebooks/nids_experiment.ipynb`) |

## 4.3 Dataset Loading

`preprocess.py` automatically downloads `KDDTrain+.txt` and `KDDTest+.txt` into `data/` if absent, loads them via `pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS)`, cleans both splits, and exports `data/processed/train_clean.csv`, `data/processed/test_clean.csv`, `models/preprocessor.pkl`, and `models/feature_metadata.json`.

## 4.4 Key Python Code Snippets

**Reusable `ColumnTransformer` (`preprocess.py`):**
```python
def build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
```

**End-to-End Pipeline Assembly & Serialization (`train_and_evaluate.py`):**
```python
best_dt = DecisionTreeClassifier(
    criterion="gini", max_depth=10, min_samples_leaf=5, random_state=42
)
best_dt.fit(X_train, y_train)

full_pipeline = Pipeline(
    steps=[("preprocessor", preprocessor), ("classifier", best_dt)]
)
joblib.dump(full_pipeline, "models/nids_decision_tree.joblib")
```

## 4.5 Training Process

Executing `.venv/bin/python train_and_evaluate.py` loads the preprocessed splits, runs 5-fold stratified cross-validation across all 8 `(criterion, max_depth)` combinations in ~27 seconds on 12 CPU cores, fits the selected Decision Tree on the full `125,973` training rows, and persists the combined preprocessor + classifier pipeline to `models/nids_decision_tree.joblib`. The exact same workflow is mirrored cell-by-cell in `notebooks/nids_experiment.ipynb`.

## 4.6 Testing and Prediction

During inference, raw 41-feature DataFrames are passed directly into `full_pipeline.predict(df)` and `full_pipeline.predict_proba(df)[:, 1]`. Because the `ColumnTransformer` is bundled inside the pipeline, categorical encoding and imputation are applied identically to training, preventing train/serve skew. Smoke testing on the first 5 rows of `test_clean.csv` yielded `5/5` exact predictions (`true: [1, 1, 0, 1, 1]`, `pred: [1, 1, 0, 1, 1]`).

## 4.7 Streamlit Web UI Overview

The presentation-ready Streamlit application (`app.py`, launched via `streamlit run app.py`) provides:
- **Sidebar & Header:** Project title, NSL-KDD dataset overview, loaded model details (`gini`, depth `10`, `104` leaves), and dynamically parsed KPI badges (Accuracy, Precision, Recall, F1, ROC-AUC).
- **Tab 1 — Live Single Traffic Inspector:** Dropdowns for `protocol_type`, `service`, and `flag`; numeric inputs and `[0, 1]` sliders for key traffic metrics; an expandable section for all remaining features; two one-click demo preset buttons (**Load Sample Normal Traffic** and **Load Sample Attack Traffic**) pulled directly from `KDDTest+`; and color-coded alert cards (**NORMAL TRAFFIC** in green / **MALICIOUS ATTACK DETECTED** in red) with confidence score and risk progress bar.
- **Tab 2 — Batch CSV Traffic Analyzer:** CSV file uploader, a built-in 100-row sample CSV download button for demos, summary metrics, Normal vs. Attack bar chart, preview table, and downloadable `nids_batch_predictions.csv`.
- **Tab 3 — Model Insights & Visualizations:** Embedded high-resolution Confusion Matrix, Top 15 Feature Importances, Top-3-Level Decision Tree Rules, EDA plots, and the full `outputs/metrics_report.txt` viewer.

---

# Chapter 5: Results and Performance Evaluation

## 5.1 Experimental Results

Table 5.1 summarizes the 5-fold stratified cross-validation tuning results on `KDDTrain+`, and Table 5.2 presents the final holdout evaluation on `KDDTest+`.

**Table 5.1: Hyperparameter Tuning Results (5-Fold Stratified CV on `KDDTrain+`)**

| Criterion | `max_depth` | Train F1 | 5-Fold CV F1 | 5-Fold CV Accuracy | Overfit Gap (`Train - CV`) |
| --- | :---: | ---: | ---: | ---: | ---: |
| `entropy` | `15` | 0.9988 | 0.9978 | 0.9980 | 0.0010 |
| `gini` | `None` | 0.9988 | 0.9978 | 0.9979 | 0.0010 |
| `entropy` | `None` | 0.9989 | 0.9978 | 0.9979 | 0.0011 |
| `gini` | `15` | 0.9987 | 0.9977 | 0.9979 | 0.0009 |
| `entropy` | `10` | 0.9982 | 0.9975 | 0.9976 | 0.0008 |
| **`gini` (Selected)** | **`10`** | **0.9971** | **0.9966** | **0.9968** | **0.0006** |
| `gini` | `5` | 0.9870 | 0.9864 | 0.9873 | 0.0006 |
| `entropy` | `5` | 0.9842 | 0.9841 | 0.9853 | 0.0001 |

**Table 5.2: Final Test Set Performance Metrics (`KDDTest+`, $n = 22{,}544$)**

| Evaluation Metric | Score | Percentage |
| --- | ---: | ---: |
| **Test Accuracy** | 0.7857 | 78.57% |
| **Precision (Attack Class 1)** | 0.9197 | 91.97% |
| **Recall (Attack Class 1)** | 0.6832 | 68.32% |
| **F1-Score (Attack Class 1)** | 0.7840 | 78.40% |
| **ROC-AUC** | 0.7877 | — |
| **Training Accuracy (Reference)** | 0.9975 | 99.75% |

**Table 5.3: Detailed Per-Class Classification Report (`KDDTest+`)**

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| **Normal (`0`)** | 0.6875 | 0.9211 | 0.7874 | 9,711 |
| **Attack (`1`)** | 0.9197 | 0.6832 | 0.7840 | 12,833 |
| **Macro Avg** | 0.8036 | 0.8022 | 0.7857 | 22,544 |
| **Weighted Avg** | 0.8197 | 0.7857 | 0.7855 | 22,544 |

## 5.2 Evaluation Metrics Analysis

In cybersecurity, raw Accuracy (`78.57%`) alone is insufficient because False Negatives and False Positives carry asymmetric operational consequences:
- **Precision (`91.97%`):** Nearly 92 out of every 100 intrusion alerts raised by the model correspond to genuine cyberattacks. This very high precision minimizes SOC alert fatigue and prevents legitimate network traffic from being erroneously dropped.
- **Recall (`68.32%`):** The model successfully detects `68.32%` of all test attacks (`8,768` out of `12,833`). The remaining `31.68%` (`4,065` False Negatives) primarily stem from the 17 zero-day attack types present in `KDDTest+` that never appeared in `KDDTrain+`.
- **F1-Score (`78.40%`) and ROC-AUC (`0.7877`):** Both metrics confirm strong overall discriminative power for a single, interpretable depth-10 tree on a distribution-shifted test benchmark.

## 5.3 Confusion Matrix Breakdown

Table 5.4 reports the exact confusion matrix counts on `KDDTest+` ($N = 22{,}544$).

**Table 5.4: Test Set Confusion Matrix Breakdown**

| Actual \ Predicted | Predicted Normal (`0`) | Predicted Attack (`1`) | Row Total |
| --- | ---: | ---: | ---: |
| **Actual Normal (`0`)** | **TN = 8,945** (92.1%) | **FP = 766** (7.9%) | 9,711 |
| **Actual Attack (`1`)** | **FN = 4,065** (31.7%) | **TP = 8,768** (68.3%) | 12,833 |
| **Column Total** | 13,010 | 9,534 | **22,544** |

- **True Negatives (`8,945`):** Benign connections accurately cleared (92.1% Specificity).
- **False Positives (`766`):** Benign connections incorrectly flagged as attacks (7.9% False Alarm Rate).
- **False Negatives (`4,065`):** Malicious connections missed by the detector.
- **True Positives (`8,768`):** Malicious connections accurately detected.

## 5.4 Top Feature Importance Summary

Table 5.5 lists the top 10 features driving the Decision Tree's splits.

**Table 5.5: Top 10 Most Important Features in the Trained Decision Tree**

| Rank | Encoded Feature | Gini Importance | Security Interpretation |
| ---: | --- | ---: | --- |
| 1 | `src_bytes` | 0.7441 | Byte volume sent from source; zero-byte SYN floods and abnormal payload sizes strongly separate attacks from normal sessions. |
| 2 | `service_ecr_i` | 0.0761 | ICMP echo-reply service heavily associated with `smurf` DoS floods. |
| 3 | `service_http` | 0.0567 | Web traffic carries distinct benign vs. exploit/flood patterns. |
| 4 | `dst_host_same_srv_rate` | 0.0304 | Captures whether a host repeatedly hits one service (DoS) vs. sweeps many services (port scan). |
| 5 | `dst_bytes` | 0.0222 | Response payload size distinguishes completed sessions from unanswered probes. |
| 6 | `hot` | 0.0217 | Payload "hot" indicators (system directory access, program creation) signal R2L/U2R intrusions. |
| 7 | `logged_in` | 0.0103 | Successful login state separates authenticated benign sessions from unauthenticated floods/probes. |
| 8 | `service_ftp_data` | 0.0072 | File-transfer data channel frequently targeted by `warezclient` and exfiltration attacks. |
| 9 | `dst_host_srv_count` | 0.0046 | Frequency of connections to the same service on the target host. |
| 10 | `protocol_type_tcp` | 0.0044 | Distinguishes TCP state-machine traffic from UDP/ICMP floods. |

## 5.5 Visual Results and Analytical Captions

All six high-resolution (300 DPI) figures generated by `train_and_evaluate.py` are embedded below:

![Figure 5.1: NSL-KDD Class Distribution](plots/1_class_distribution.png)  
*Figure 5.1: Normal vs. Attack traffic distribution in `KDDTrain+` (53.46% Normal, 46.54% Attack) and `KDDTest+` (43.08% Normal, 56.92% Attack), highlighting the real-world class prior shift between training and evaluation.*

![Figure 5.2: Protocol and Service Attack Analysis](plots/2_protocol_attack_analysis.png)  
*Figure 5.2: Attack vs. Normal traffic breakdown across `TCP`, `UDP`, and `ICMP` (left) and the top 10 targeted services (right). ICMP traffic is 84.2% malicious, while `private`, `eco_i`, and `ecr_i` account for the highest volume of attack connections.*

![Figure 5.3: Feature Correlation Heatmap](plots/3_feature_correlation.png)  
*Figure 5.3: Pearson correlation heatmap of the top 14 numerical network flow features most correlated with the binary target `label`, revealing strong collinearity among SYN-error features (`serror_rate`, `srv_serror_rate`, `dst_host_serror_rate`) and inverse correlation with `same_srv_rate` and `logged_in`.*

![Figure 5.4: Test Set Confusion Matrix](plots/4_confusion_matrix.png)  
*Figure 5.4: Annotated Confusion Matrix on `KDDTest+` showing 8,945 True Negatives (92.1%), 766 False Positives (7.9%), 4,065 False Negatives (31.7%), and 8,768 True Positives (68.3%).*

![Figure 5.5: Top 15 Feature Importances](plots/5_feature_importance.png)  
*Figure 5.5: Horizontal bar chart of the top 15 encoded features driving Decision Tree splits, dominated by `src_bytes` (0.7441), `service_ecr_i` (0.0761), `service_http` (0.0567), and `dst_host_same_srv_rate` (0.0304).*

![Figure 5.6: Decision Tree Structure (Top 3 Levels)](plots/6_decision_tree_structure.png)  
*Figure 5.6: Visualization of the top 3 levels of the trained depth-10 Decision Tree (`gini` criterion), illustrating human-readable intrusion rules starting at the root split on `src_bytes`.*

## 5.6 Critical Analysis and Discussion

A critical observation from Table 5.1 and Table 5.2 is the contrast between **5-Fold CV Accuracy (`99.68%`)** on `KDDTrain+` and **Holdout Test Accuracy (`78.57%`)** on `KDDTest+`. This ~21-point gap is **not** a bug in the pipeline; rather, it is a well-documented characteristic of the NSL-KDD benchmark caused by **concept drift and zero-day attacks**: `KDDTest+` contains **17 attack types never seen during training** (such as `mailbomb`, `processtable`, `snmpgetattack`, and `httptunnel`).

Because a supervised Decision Tree partitions feature space using axis-aligned thresholds learned from known attack distributions, it excels at rejecting normal traffic with very few false alarms (`91.97%` Precision, `92.11%` Normal Recall) and catching known attack signatures, but struggles when novel attacks mimic benign `src_bytes` and `http` flow profiles. Bounding `max_depth=10` and `min_samples_leaf=5` prevented the tree from fragmenting into hundreds of overfitted leaves while preserving fast, interpretable decision rules.

---

# Chapter 6: Conclusion and Future Work

## 6.1 Summary

This lab project successfully designed, implemented, evaluated, and deployed a complete **Network Intrusion Detection System (NIDS) using a Decision Tree Classifier** on the NSL-KDD dataset. Every stage—from automated data download and leakage-free `ColumnTransformer` preprocessing to 5-fold cross-validation, 300-DPI diagnostic visualization, and interactive Streamlit deployment—was engineered cleanly and verified end-to-end.

## 6.2 Major Findings

1. **Strong Precision & Interpretability:** The tuned Decision Tree (`gini`, `max_depth=10`, `104` leaves) achieved **78.57% Accuracy**, **91.97% Precision**, **68.32% Recall**, **78.40% F1-Score**, and **0.7877 ROC-AUC** on `KDDTest+`, keeping the false alarm rate low (`7.9%`).
2. **Dominant Traffic Indicators:** `src_bytes` (`74.41%` importance), `service_ecr_i` (`7.61%`), `service_http` (`5.67%`), and `dst_host_same_srv_rate` (`3.04%`) are the primary drivers of intrusion separation.
3. **Zero-Day Generalization Gap:** Unseen attack families in `KDDTest+` represent the primary source of False Negatives (`4,065` missed attacks), highlighting the inherent trade-off between supervised signature learning and open-world anomaly detection.

## 6.3 Limitations of a Single Decision Tree

- **Axis-Aligned Decision Boundaries:** A single tree splits one feature at a time, making it less expressive on complex, correlated multi-feature intrusion manifolds.
- **High Variance & Zero-Day Sensitivity:** Single trees can be sensitive to small perturbations in training data and struggle with novel attack types whose feature distributions overlap with legitimate traffic.
- **Offline Flow Input:** The current system evaluates pre-extracted flow records rather than live raw network packets.

## 6.4 Future Improvements

1. **Ensemble Tree Models:** Upgrade from a single Decision Tree to **Random Forest**, **XGBoost**, or **LightGBM** to reduce variance and improve Recall on subtle attacks.
2. **Hybrid Anomaly Detection:** Pair the supervised classifier with an unsupervised anomaly detector (e.g., **Isolation Forest** or **Autoencoder** trained exclusively on `Normal` traffic) to flag zero-day attacks that evade supervised boundaries.
3. **Multi-Class Attack Categorization:** Extend the target variable to classify traffic into the 5 NSL-KDD categories (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`) for richer SOC triage.
4. **Real-Time Packet Sniffing:** Integrate **Scapy**, **Zeek**, or **CICFlowMeter** to extract live flow features from a network interface and stream them directly into the serialized `joblib` pipeline for real-time intrusion alerting.

---

# References

[1] M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set," in *Proc. IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, Ottawa, ON, Canada, Jul. 2009, pp. 1–6, doi: 10.1109/CISDA.2009.5356528.

[2] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth International Group, 1984.

[3] J. R. Quinlan, "Induction of decision trees," *Machine Learning*, vol. 1, no. 1, pp. 81–106, Mar. 1986, doi: 10.1007/BF00116251.

[4] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, Oct. 2011.

[5] A. L. Buczak and E. Guven, "A survey of data mining and machine learning methods for cyber security intrusion detection," *IEEE Communications Surveys & Tutorials*, vol. 18, no. 2, pp. 1153–1176, Secondquarter 2016, doi: 10.1109/COMST.2015.2494502.

[6] Canadian Institute for Cybersecurity (CIC), "NSL-KDD Dataset," University of New Brunswick. [Online]. Available: https://www.unb.ca/cic/datasets/nsl.html

[7] Streamlit Inc., "Streamlit: A faster way to build and share data apps." [Online]. Available: https://streamlit.io/

---

# Appendix

## Appendix A: Preprocessing Pipeline (`preprocess.py`)

```python
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

DATASET_URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack_type", "difficulty_level",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
FEATURE_COLUMNS = NSL_KDD_COLUMNS[:-2]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
```

*(Full executable script available in `preprocess.py`.)*

## Appendix B: Training & Evaluation Pipeline (`train_and_evaluate.py`)

```python
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
import joblib
import numpy as np
import pandas as pd

def tune_and_train_decision_tree(X_train, y_train, random_state=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    records = []
    for criterion in ["gini", "entropy"]:
        for max_depth in [5, 10, 15, None]:
            clf = DecisionTreeClassifier(
                criterion=criterion,
                max_depth=max_depth,
                min_samples_leaf=5,
                random_state=random_state,
            )
            cv_res = cross_validate(
                clf, X_train, y_train, cv=cv,
                scoring={"accuracy": "accuracy", "f1": "f1"},
                return_train_score=True, n_jobs=-1,
            )
            records.append({
                "criterion": criterion,
                "max_depth": "None" if max_depth is None else str(max_depth),
                "train_f1": float(np.mean(cv_res["train_f1"])),
                "cv_f1": float(np.mean(cv_res["test_f1"])),
                "cv_accuracy": float(np.mean(cv_res["test_accuracy"])),
                "overfit_gap": float(np.mean(cv_res["train_f1"]) - np.mean(cv_res["test_f1"])),
            })
    results_df = pd.DataFrame(records).sort_values(
        by=["cv_f1", "overfit_gap"], ascending=[False, True]
    ).reset_index(drop=True)

    top_cv_f1 = float(results_df["cv_f1"].max())
    bounded = results_df[
        (results_df["max_depth"] != "None") & (results_df["cv_f1"] >= top_cv_f1 - 0.002)
    ].sort_values(by=["overfit_gap", "cv_f1"], ascending=[True, False])
    best_row = bounded.iloc[0] if not bounded.empty else results_df.iloc[0]

    best_dt = DecisionTreeClassifier(
        criterion=str(best_row["criterion"]),
        max_depth=None if best_row["max_depth"] == "None" else int(best_row["max_depth"]),
        min_samples_leaf=5,
        random_state=random_state,
    )
    best_dt.fit(X_train, y_train)
    return best_dt, results_df
```

*(Full executable script with all 6 plotting routines available in `train_and_evaluate.py` and mirrored in `notebooks/nids_experiment.ipynb`.)*

## Appendix C: Sample Terminal Execution & Verification Logs

**1. Preprocessing Verification Log (`python preprocess.py`):**
```text
[INFO] Loading raw NSL-KDD datasets...
[INFO] Cleaning datasets and generating binary labels...
[Train] Initial rows: 125,973 | Missing values handled: 0 | Duplicates removed: 0 | Final rows: 125,973
[Test ] Initial rows: 22,544 | Missing values handled: 0 | Duplicates removed: 0 | Final rows: 22,544
[INFO] Fitting ColumnTransformer on training data...

1. Dataset Shapes:
   - Train (cleaned raw features): (125973, 41)
   - Test  (cleaned raw features): (22544, 41)
   - Train (encoded matrix)      : (125973, 122)
   - Test  (encoded matrix)      : (22544, 122)

2. Class Balance (0 = Normal, 1 = Attack):
   - Train: Normal = 67,343 (53.46%) | Attack = 58,630 (46.54%) | Total = 125,973
   - Test : Normal =  9,711 (43.08%) | Attack = 12,833 (56.92%) | Total = 22,544
```

**2. Model Training, Evaluation & Inference Verification Log (`python train_and_evaluate.py` & `AppTest`):**
```text
- Selected Model    : DecisionTreeClassifier(criterion='gini', max_depth=10, min_samples_leaf=5)
- Leaves / Depth    : 104 leaves | depth = 10
- Test Accuracy     : 0.7857 (78.57%)
- Test Precision    : 0.9197 (91.97%)
- Test Recall       : 0.6832 (68.32%)
- Test F1-Score     : 0.7840 (78.40%)
- Test ROC-AUC      : 0.7877
- Confusion Matrix  : TN=8,945 | FP=766 | FN=4,065 | TP=8,768

[OK] Pipeline inference test -> true: [1, 1, 0, 1, 1] | pred: [1, 1, 0, 1, 1] | prob: [1.0, 1.0, 0.001, 1.0, 1.0]
[OK] Sample Normal Traffic preset -> predicted NORMAL TRAFFIC
[OK] Sample Attack Traffic preset -> predicted MALICIOUS ATTACK DETECTED
[OK] Zero exceptions, zero deprecation warnings, all interactive flows verified!
```
