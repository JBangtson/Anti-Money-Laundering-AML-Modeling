# AML Transaction Monitoring — XGBoost Classifier

Kaggle exercise exploring anti-money laundering (AML) detection on a synthetic transaction dataset using exploratory analysis, feature engineering, and gradient boosting.

**Dataset:** [Synthetic Transaction Monitoring Dataset (AML) — Berkan Oztas, Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml?resource=download)

---

## Project structure

```
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb  # Feature construction
│   └── 03_modeling.ipynb          # XGBoost training and evaluation
├── src/
│   ├── train.py                   # Training functions
│   └── test.py                    # Evaluation and scoring functions
├── outputs/
│   ├── xgb_feature_importance.png # Feature importance by gain
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   └── confusion_matrix.png
└── README.md
```

---

## Notebooks

### 01 — EDA

Initial exploration using ydata-profiling for a broad statistical overview, followed by targeted analysis:

- Distribution histograms across key transaction features
- Laundering vs non-laundering counts broken down by hour of day, day of month, and month of year — no meaningful difference found, suggesting time-of-day is not a strong signal in this dataset
- PCA visualisation revealing distinct clusters in the data, suggesting latent structure that could be worth exploring with clustering or embedding approaches in future work

### 02 — Feature engineering

Domain-informed features constructed on top of raw transaction data:

| Feature | Description |
|---|---|
| Sender velocity | Transaction count / volume for the sending account over a rolling window |
| Receiver velocity | Transaction count / volume for the receiving account over a rolling window |
| Hour, day, month | Parsed from transaction datetime |
| New relationship flag | Boolean — True if this sender/receiver account pair has not previously transacted |

The new relationship flag captures a known AML signal: first-time connections between accounts can indicate layering or structuring behaviour.

### 03 — Modeling

XGBoost binary classifier (`is_laundering`) trained on the engineered feature set.

**Key parameters:**

| Parameter | Value | Reason |
|---|---|---|
| `n_estimators` | 300 | Upper bound; early stopping finds true optimum |
| `max_depth` | 6 | Captures complex laundering patterns |
| `learning_rate` | 0.1 | Standard starting point |
| `subsample` | 0.8 | Row sampling per tree — reduces overfitting |
| `colsample_bytree` | 0.8 | Feature sampling per tree — diversifies trees |
| `scale_pos_weight` | 10 | Compensates for class imbalance (fraud ~0.1% of data) |
| `eval_metric` | aucpr | AUC-PR is appropriate for heavily imbalanced classes |
| `early_stopping_rounds` | 20 | Stops if validation AUC-PR stalls for 20 rounds |

**Evaluation outputs:**
- ROC curve
- Precision-recall curve
- Confusion matrix
- Feature importance by gain (top 15 features)

---

## Key findings

- Time-based features (hour, day, month) showed no notable separation between laundering and non-laundering transactions in this dataset
- PCA revealed distinct data clusters — potential avenue for unsupervised or semi-supervised approaches
- Velocity features and the new relationship flag were among the more informative engineered features per gain-based importance

---

## Limitations and future work

- `scale_pos_weight` should be recalculated from the actual class ratio in the training set rather than set manually
- A time-based train/test split would better reflect real deployment conditions than a random split, since laundering schemes evolve over time
- Rolling window features could be extended to capture transaction sequences more explicitly (velocity over 1hr, 24hr, 7-day windows)
- The PCA clusters warrant further investigation — unsupervised clustering or graph-based features modelling account relationships could improve detection
- Real-time deployment would require a feature store for computing velocity features at inference time

---

## Requirements

```
xgboost
scikit-learn
pandas
numpy
matplotlib
ydata-profiling
```

---

## Usage

Run notebooks in order:

```bash
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_modeling.ipynb
```

---

## Data Dictionary

---