# AML Transaction Monitoring — XGBoost Classifier

This project is from a Kaggle dataset exploring anti-money laundering (AML) detection on a synthetic transaction dataset using exploratory analysis, feature engineering, and gradient boosting.

**Dataset:** [Synthetic Transaction Monitoring Dataset (AML) — Berkan Oztas, Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml?resource=download)

Reference paper: *"Enhancing Anti-Money Laundering: Development of a Synthetic Transaction Monitoring Dataset."* Behind a paywall, but available for free elsewhere.

**Future Plans**: In the next part I'll create a model to predict the `laundering_type` of each transaction. I want to use an XGBoost model again, but I also want to try using a model built for sequential data, such as RNNs, LSTMs, GRUs -- this will be new to me and an opportunity to learn. 

I'd like to add the data created in the PCA to add to the feature engineering of this repo's XGBoost model.

---

## Results

| Metric | Legitimate | Laundering |
|---|---|---|
| Precision | 1.000 | 0.426 |
| Recall | 0.999 | 0.754 |
| F1-score | 0.999 | 0.544 |

- **Threshold:** 0.9999
- **scale_pos_weight:** 999 (calculated from the actual training class ratio — laundering is ~0.1% of transactions, so non-laundering / laundering ≈ 999)

**Why this operating point:** in AML, a missed laundering case (false negative) is typically far more costly than a false alarm (false positive) — a false alarm costs an investigator's time, a missed case can mean real laundered funds going undetected. This model is tuned to favor recall over precision: it catches ~40% of true laundering cases, at the cost of roughly 6 in 10 flagged transactions being a false alarm. The right balance ultimately depends on available investigation capacity and should be set in consultation with compliance/investigation teams, not purely on model metrics.

**Note on validation:** this uses a random train/test split. Money laundering schemes evolve over time, so a production system would likely benefit from a time-based split (train on older data, test on more recent) to better simulate real deployment conditions and avoid optimistic bias from temporal leakage.

### ROC curve
![ROC curve](outputs/xgb_roc_curve.png)

### Precision-recall curve
![Precision-recall curve](outputs/xgb_pr_curve.png)

### Confusion matrix
![Confusion matrix](outputs/xgb_confusion_matrix.png)

### Feature importance (top 20, by gain)
![Feature importance](outputs/xgb_feature_importance_gain.png)

**Why XGBoost?:** When selecting a model, I used scikit-learn's algorithm cheat sheet as a starting point and began with an SGDClassifier — a linear model. During EDA, ydata-profiling showed no strong linear correlations between Is_laundering and the other features, which was an early hint that a linear model might struggle. That hint was confirmed when SGD's ROC curve came back with an AUC of just 0.554 — barely better than random guessing — combined with the non-linear structure suggested by the PCA clusters, pointing clearly toward the data having relationships a linear model couldn't capture. I moved to a tree-based approach, settling on XGBoost specifically because it handles tabular data well, has built-in support for class imbalance via scale_pos_weight (important given laundering is ~0.1% of this dataset), and provides interpretable feature importance — useful in an AML context where flagged transactions may need to be explained, not just predicted.

### scikit-learn cheatsheet
![Feature importance](assets/skikit-learn-algor-cheatsheet.png)

### Initial SDG Classifier ROC Curve 
![Feature importance](outputs/sgd_roc_curve.png)

* Upon seeing this ROC curve for the SDG model, I decided to try using an XGBoost model instead.


---

## Recall by laundering type

Not all laundering patterns are equally detectable with the current feature set:

| Laundering type | n (laundering) | Recall |
|---|---|---|
| Behavioural_Change_2 | 277 | 0.986 |
| Deposit-Send | 743 | 0.884 |
| Fan_In | 292 | 0.877 |
| Gather-Scatter | 273 | 0.872 |
| Scatter-Gather | 264 | 0.867 |
| Structuring | 1504 | 0.866 |
| Fan_Out | 188 | 0.856 |
| Layered_Fan_Out | 426 | 0.847 |
| Bipartite | 313 | 0.840 |
| Stacked Bipartite | 422 | 0.822 |
| Behavioural_Change_1 | 297 | 0.818 |
| Layered_Fan_In | 533 | 0.788 |
| Smurfing | 759 | 0.721 |
| Cycle | 305 | 0.652 |
| Cash_Withdrawal | 1042 | 0.377 |
| Single_large | 201 | 0.264 |
| Over-Invoicing | 41 | 0.049 |

**Reading this:** the model performs strongly on patterns defined by relational and temporal behavior — fan-in/fan-out structures, structuring, behavioral changes — which aligns with the engineered feature set (velocity, new-relationship flags, rolling transaction counts). It performs noticeably worse on patterns like `Over-Invoicing` and `Single_large`, which appear to be more about transaction-level anomalies (pricing, single large amounts) than behavioral patterns over time. This is a useful diagnostic: it points to a feature gap rather than a model flaw, and suggests amount-based and pricing-anomaly features as a priority for future feature engineering.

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
- Laundering vs non-laundering counts broken down by hour of day, day of month, and month of year — no meaningful difference found, suggesting time-of-day is not a strong standalone signal in this dataset
- PCA visualisation revealing distinct clusters in the data, suggesting latent structure that could be worth exploring with clustering or embedding approaches in future work

The ydata-profiling report can be found [here](assets/initial_exploration.html).

### 02 — Feature engineering

Domain-informed features constructed on top of raw transaction data, combining account-level behavior, transaction-amount characteristics, and cyclical time encodings.

**Account / relationship features**

| Feature | Description |
|---|---|
| `txn_count_acct` | log1p of total transactions sent by the sender account across the dataset |
| `is_new_relationship` | 1 if this sender/receiver pair appears only once in the dataset (first-time connection) |
| `daily_sender_txn_count` / `hourly_sender_txn_count` | Sender transaction counts within the same day / hour |
| `daily_receiver_txn_count` / `hourly_receiver_txn_count` | Receiver transaction counts within the same day / hour |
| `daily_receiver_account_count` / `hourly_receiver_account_count` | Receiver account activity counts within the same day / hour |

**Amount-based features**

| Feature | Description |
|---|---|
| `amount_change` | Decimal (cents) portion of `Amount` |
| `Amount_log` | log1p of `Amount` — reduces skew |
| `is_round` | 1 if `Amount` is an exact multiple of 1000 |
| `amount_zscore` | Z-score of `Amount` relative to the sender account's own mean and std, clipped to [-5, 5] |

**Time features (cyclical encoding)**

| Feature | Description |
|---|---|
| `Hour_sin` / `Hour_cos` | Sine/cosine encoding of transaction hour (period 24) |
| `Dow_sin` / `Dow_cos` | Sine/cosine encoding of day of week (period 7) |
| `Month_sin` / `Month_cos` | Sine/cosine encoding of month (period 12) |

The `is_new_relationship` flag captures a known AML signal: first-time connections between accounts can indicate layering or structuring behaviour. Cyclical (sin/cos) encoding of time fields avoids the discontinuity of treating hour 23 and hour 0 as far apart, which a raw integer encoding would imply.

### 03 — Modeling

XGBoost binary classifier (`Is_laundering`) trained on the engineered feature set. Train/test split is 80:20.

Since laundering cases are ~0.1% of the data, `scale_pos_weight` was set to 999 — calculated as `(non-laundering count) / (laundering count)` from the training set, so that the model is not implicitly biased toward ignoring the minority class during training.

**Key parameters:**

| Parameter | Value | Reason |
|---|---|---|
| `n_estimators` | 300 | Upper bound; early stopping finds true optimum |
| `max_depth` | 6 | Captures complex laundering patterns |
| `learning_rate` | 0.1 | Standard starting point |
| `subsample` | 0.8 | Row sampling per tree — reduces overfitting |
| `colsample_bytree` | 0.8 | Feature sampling per tree — diversifies trees |
| `scale_pos_weight` | 999 | Calculated from actual class imbalance (~0.1% laundering) |
| `eval_metric` | aucpr | AUC-PR is appropriate for heavily imbalanced classes |
| `early_stopping_rounds` | 20 | Stops if validation AUC-PR stalls for 20 rounds |

Classification threshold was tuned separately from training, using the precision-recall curve on the validation set to select an operating point favoring recall (final threshold: 0.9999 — see Results above for why).

**Evaluation outputs:**
- ROC curve
- Precision-recall curve
- Confusion matrix
- Feature importance by gain (top 20 features)
- Recall broken down by laundering sub-type

---

## Key findings

- Time-based features (hour, day, month) showed no notable separation between laundering and non-laundering transactions on their own, but cyclical encodings were still included as they may interact with other features
- PCA revealed distinct data clusters — potential avenue for unsupervised or semi-supervised approaches
- Velocity, relationship, and account-history features were the strongest contributors to model performance, particularly for behavior-driven laundering patterns (fan-in/out, structuring)
- The model under-performs on laundering types defined by single-transaction anomalies (`Over-Invoicing`, `Single_large`) rather than behavioral patterns — a feature gap rather than a fundamental model limitation

---

## Limitations and future work

- Random train/test split risks temporal leakage; a time-based split would better reflect real deployment conditions, since laundering schemes evolve over time
- Amount/pricing-anomaly features (e.g. deviation from typical pricing for a transaction type, merchant-level baselines) could improve detection of `Over-Invoicing` and `Single_large` patterns specifically
- Rolling window features could be extended further (explicit 1hr / 24hr / 7-day windows) to sharpen detection of behavior-driven patterns
- The PCA clusters warrant further investigation — unsupervised clustering or graph-based features modelling account relationships could improve detection
- Real-time deployment would require a feature store for computing velocity features at inference time
- The current threshold (0.9999) reflects a recall-favoring operating point chosen without input from a domain SME; in a real deployment this should be set in consultation with compliance/investigation teams based on available review capacity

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
| `amount_zscore` | float | Z-score of `Amount` relative to the sender account's mean and std, clipped to [-5, 5] |
| `txn_count_acct` | float | `log1p` of the total number of transactions sent by the sender account across the dataset |
| `is_new_relationship` | int | 1 if this sender/receiver pair appears only once in the dataset (first-time connection) |
| `Hour_sin` / `Hour_cos` | float | Sine/cosine encoding of transaction hour (period = 24) |
| `Dow_sin` / `Dow_cos` | float | Sine/cosine encoding of day of week (period = 7) |
| `Month_sin` / `Month_cos` | float | Sine/cosine encoding of month (period = 12) |
| `daily_receiver_account_count` | int | Number of transactions received by the receiver account on the same date |
| `hourly_receiver_account_count` | int | Number of transactions received by the receiver account within the same date-hour |
| `daily_sender_txn_count` | int | Number of transactions sent by the sender account on the same date |
| `hourly_sender_txn_count` | int | Number of transactions sent by the sender account within the same date-hour |
| `daily_receiver_txn_count` | int | Number of transactions received by the receiver account on the same date |
| `hourly_receiver_txn_count` | int | Number of transactions received by the receiver account within the same date-hour |
