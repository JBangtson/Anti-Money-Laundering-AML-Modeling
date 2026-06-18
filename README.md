# AML Transaction Monitoring — XGBoost Classifier

This project is from a Kaggle dataset exploring anti-money laundering (AML) detection on a synthetic transaction dataset using exploratory analysis, feature engineering, and gradient boosting.

## Summary

Using an XGBoost model we were able to predict about 70% of the laundering cases correctly while also minimizing the false positive cases. In a real-life scenario, I'd consider the resources available in further investigation/auditing in the accounts that the model labeled as money laundering. While catching 70% of the true positive money laundering transcations in the test set, we also mislabel about .1% of the non-laundering cases -- if we wanted to increase the sensitivety of the model to catch greater than 70%, the rate of false-positives will also increase.

**Dataset:** [Synthetic Transaction Monitoring Dataset (AML) — Berkan Oztas, Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml?resource=download)

Find the reference paper 'Enhancing Anti-Money Laundering: Development
of a Synthetic Transaction Monitoring Dataset' for more information. This paper is behind a paywall, but can be found for free.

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

The ydata-profiling report can be found [here](assets/initial_exploration.html).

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

Training/Testing ratio is 20:80. Since the laundering cases is about .1% of the data, I set the scale_pos_weight to 999 since for each laundering case there is about 999 non laundering cases.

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

### Raw features

| Column | Type | Description |
|---|---|---|
| `Time` | string | Transaction time (HH:MM:SS) |
| `Date` | string | Transaction date (YYYY-MM-DD) |
| `Sender_account` | int | Sending account identifier |
| `Receiver_account` | int | Receiving account identifier |
| `Amount` | float | Transaction amount in the sender's currency |
| `Payment_currency` | string | Currency used by the sender |
| `Received_currency` | string | Currency received by the receiver |
| `Sender_bank_location` | string | Country of the sender's bank |
| `Receiver_bank_location` | string | Country of the receiver's bank |
| `Payment_type` | string | Transaction method (e.g. Cash Deposit, ACH, Cheque, Cross-border) |
| `Is_laundering` | int | Target label — 1 if the transaction is money laundering, 0 otherwise |
| `Laundering_type` | string | Laundering sub-type label (e.g. Normal_Fan_Out, Normal_Fan_In) |

### Engineered features

| Column | Type | Description |
|---|---|---|
| `amount_change` | float | Decimal (cents) portion of `Amount` — `Amount % 1` |
| `Amount_log` | float | `log1p(Amount)` — log-scale transformation to reduce skew |
| `is_round` | int | 1 if `Amount` is an exact multiple of 1000, else 0 |
| `amount_zscore` | float | Z-score of `Amount` relative to the sender account's mean and std, clipped to [−5, 5] |
| `txn_count_acct` | float | `log1p` of the total number of transactions sent by the sender account across the dataset |
| `is_new_relationship` | int | 1 if this sender/receiver pair appears only once in the dataset (first-time connection) |
| `Hour_sin` | float | Sine encoding of transaction hour (period = 24) |
| `Hour_cos` | float | Cosine encoding of transaction hour (period = 24) |
| `Dow_sin` | float | Sine encoding of day of week (period = 7) |
| `Dow_cos` | float | Cosine encoding of day of week (period = 7) |
| `Month_sin` | float | Sine encoding of month (period = 12) |
| `Month_cos` | float | Cosine encoding of month (period = 12) |
| `daily_receiver_account_count` | int | Number of transactions received by the receiver account on the same date |
| `hourly_receiver_account_count` | int | Number of transactions received by the receiver account within the same date-hour |
| `daily_sender_txn_count` | int | Number of transactions sent by the sender account on the same date |
| `hourly_sender_txn_count` | int | Number of transactions sent by the sender account within the same date-hour |
| `daily_receiver_txn_count` | int | Number of transactions received by the receiver account on the same date |
| `hourly_receiver_txn_count` | int | Number of transactions received by the receiver account within the same date-hour |

---