# Accounting Fraud Detection

Ranking US listed companies by the likelihood that their annual financial statements are fraudulent, using machine learning on 25 years of financial statement data, with a reproducible DVC pipeline and MLflow experiment tracking.

The project asks a simple question: **can machine learning beat the accounting formula that fraud researchers already use?** The answer turned out to be "yes, modestly, and not for long", and working out *why* is the most useful part of the project.

## Results

All results below are on the **test set (fiscal years 2003–2008)**, which was used once, after every modelling decision had been made on a separate validation set.

| Model | PR-AUC | ROC-AUC | Frauds in top 1% (352 firm-years) |
|---|---|---|---|
| Random ranking | 0.0074 | 0.500 | ~2.6 |
| Dechow F-score (logistic regression, 7 ratios) | 0.0120 | 0.661 | 6 |
| **Tuned random forest (42 features)** | **0.0136** | **0.686** | 6 |

The random forest beats the published F-score baseline on the test set, but by much less than validation suggested:

| | F-score PR-AUC | Random forest PR-AUC | Improvement |
|---|---|---|---|
| Validation (2000–2001) | 0.0172 | 0.0304 | +76% |
| Test (2003–2008) | 0.0120 | 0.0136 | +13% |

Breaking the test set down by year shows the model's advantage fading over time:

| Year | Frauds | F-score PR-AUC | Random forest PR-AUC |
|---|---|---|---|
| 2003 | 69 | 0.0185 | **0.0260** |
| 2004 | 58 | 0.0151 | **0.0283** |
| 2005 | 45 | 0.0108 | **0.0143** |
| 2006 | 33 | **0.0124** | 0.0111 |
| 2007 | 30 | **0.0168** | 0.0089 |
| 2008 | 26 | **0.0124** | 0.0096 |

The forest clearly outperforms the baseline for three years after its training data ends, then falls behind. See [Findings](#findings) for the reasons.

## Data

The dataset comes from Bao et al. (2020), *Detecting Accounting Fraud in Publicly Traded U.S. Firms Using a Machine Learning Approach*, Journal of Accounting Research, and is published in the authors' [GitHub repository](https://github.com/JarFraud/FraudDetection).

- **146,045 firm-years** (one row per company per fiscal year), **18,444 companies**, fiscal years **1990–2014**
- **964 fraudulent firm-years (0.66%)**, coming from **412 fraud cases**
- **28 raw financial statement items** (assets, sales, receivables, inventory, debt, and so on)
- **14 financial ratios** from Dechow et al. (2011), designed as warning signs of misstatement (accruals, changes in receivables and inventory, soft assets, cash sales, and others)

A firm-year is labelled fraudulent if the SEC later issued an Accounting and Auditing Enforcement Release (AAER) for that year's statements. **The label therefore means "caught", not "committed"**: undiscovered fraud is labelled as non-fraud.

## Approach

### 1. Exploratory analysis

Key findings from [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb):

- Fraud is rare (0.66%), so accuracy is meaningless: predicting "no fraud" for everyone scores 99.34%.
- The fraud rate peaks at about 1.27% in 2000–2002 and falls afterwards, partly because recent frauds had not yet been discovered when the data was collected.
- Fraudulent firm-years show higher receivables growth (about 3.6x the median), higher accruals, more soft assets and weaker cash flow. Firms raising capital in a given year have about 4x the fraud rate.
- Fraud and non-fraud distributions overlap heavily on every individual ratio, so detection needs a model combining many weak signals.
- 57% of fraud cases span more than one year, which matters for how the data is split.

![Fraud rate by year](reports/figures/fraud_rate_by_year.png)

### 2. Cleaning

Values that are impossible for a listed company were converted to missing (1,153 values in total), using accounting judgement:

- total assets of zero (591 rows; these rows still report sales and liabilities)
- negative values in items that cannot be negative, such as sales, receivables, inventory, cash and interest expense

Negative values were kept where they are legitimate (equity, net income, retained earnings and tax expense), and zero sales was kept as a real value (pre-revenue companies).

Missing values are filled with medians **inside the model pipeline**, so the medians are learned from training data only.

### 3. Validation design

A random train/test split would leak information in two ways: future years would be used to predict past years, and multi-year fraud cases would appear on both sides of the split, letting the model recognise the company rather than learn the fraud pattern.

```
1990 ──────── 2001 | 2002 | 2003 ──────── 2008 | 2009 ──── 2014
     TRAINING      | GAP  |       TEST         |  NOT USED
```

- **Time-based split:** train on 1990–2001, test on 2003–2008.
- **One-year gap** (2002), because frauds take time to be discovered; training labels close to the test period would use information that was not yet known.
- **2009–2014 excluded**, because many frauds from those years had not yet been detected, so their labels are unreliable.
- **Cross-boundary fraud cases removed from training:** 39 fraud cases ran from the training period into the test period. Their training-side rows (99 rows) were removed, so no fraud case appears on both sides. The original paper's code mishandled exactly this, and the authors published an erratum lowering their reported results.

Model selection used a **validation set built the same way inside the training years**: fit on 1990–1998, gap in 1999, validate on 2000–2001, with cross-boundary cases removed.

### 4. Metrics

Investigators can only examine a small fraction of companies, so the model's job is to **rank** firm-years by suspicion. Metrics were chosen before any modelling:

- **PR-AUC (average precision):** the primary metric. It focuses on the top of the ranked list and is the standard choice for rare-event problems. A random ranking scores the fraud rate (about 0.0074 on the test set).
- **Precision and recall in the top 1%:** what an investigator checking the 1% most suspicious firm-years would find.
- **ROC-AUC:** reported for comparability with published research.

### 5. Models

All models were compared on the validation set (2000–2001, 106 frauds, random PR-AUC about 0.0081), with every run tracked in MLflow:

| Model | Features | Validation PR-AUC | Frauds in top 1% |
|---|---|---|---|
| Logistic regression (F-score baseline) | 7 ratios | 0.0172 | 3 |
| Logistic regression | all 42 | 0.0196 | 6 |
| Random forest | all 42 | 0.0285 | 10 |
| XGBoost | all 42 | 0.0238 | 7 |
| Random forest with balanced class weights | all 42 | 0.0161 | 2 |
| **Random forest, tuned** | all 42 | **0.0304** | 9 |

Notes:

- Each step changes one thing: first the features, then the model, so each improvement has a clear cause.
- Balanced class weights made the forest worse. Since the model is used for ranking rather than classification, re-weighting mainly caused the trees to memorise individual training frauds.
- Tuning used `RandomizedSearchCV` with a `PredefinedSplit`, so the search used the same time-based validation set instead of random cross-validation folds. The best settings limit tree depth (`max_depth=10`, `min_samples_leaf=10`, `max_features="log2"`), which reduces overfitting.

### 6. Explainability

SHAP values for the final model show that it relies most on soft assets, capital raised through share issues, change in cash sales and change in inventory, which are recognisable red flags in forensic accounting. It also relies heavily on company size.

![SHAP feature importance](reports/figures/shap_importance.png)

## Findings

1. **Validation scores were optimistic.** The forest and its settings were selected because they did best on a validation set with only 106 frauds, so part of that advantage was luck. The untouched test set gives the honest number.
2. **The model decays over time.** It beats the baseline for three years after training, then falls behind. Fraud after the 2002 Sarbanes-Oxley reforms appears to look different from the 1990s frauds the model learned from, and the later test years also contain fewer detected frauds (69 in 2003, 26 in 2008), which makes them noisier.
3. **The model partly learns enforcement bias.** SHAP and a check of the top-ranked firm-years show the model leans heavily on company size: the 41 firm-years ranked above the first true fraud had a median of $33 billion in sales, compared with $104 million across the test set. The SEC focuses on large companies, so their frauds are more likely to be caught and labelled. Part of what the model learns is therefore "who gets caught" rather than purely "who commits fraud".

## Limitations and future work

- Labels capture **detected** fraud only, so some firms labelled as non-fraud were committing fraud.
- With only a few hundred frauds per period, scores are noisy, and small differences between models should not be over-interpreted.
- The dataset has no cash taxes paid, so the book–tax gap (a known red flag) could not be tested.
- The original paper's RUSBoost model was not replicated; its Python implementation was unstable on this data.

Possible next steps: yearly retraining with performance monitoring; size-neutral features or comparisons within size groups; forward-chaining validation over several years to reduce noise; and adding cash-flow and tax data.

## Pipeline and MLOps

The full pipeline is defined in [`dvc.yaml`](dvc.yaml) and rebuilds everything from the raw data with one command:

```
raw data → preprocess → split → train → evaluate
```

- **DVC** versions the data and the model, with an S3 remote, and reruns only the stages whose inputs changed.
- **`params.yaml`** holds the split years and model settings; changing a value triggers the affected stages.
- **MLflow** tracks the validation experiments and the final test runs.
- **`reports/metrics.json`** holds the test scores, tracked in Git so every commit records the score at that point (`dvc metrics show`).

```
accounting-fraud-detection/
├── data/
│   ├── raw/                  original dataset (tracked by DVC)
│   └── processed/            clean, train and test data (DVC pipeline outputs)
├── models/                   trained model (DVC pipeline output)
├── notebooks/
│   ├── 01_eda.ipynb          exploratory analysis
│   ├── 02_split.ipynb        validation design and cross-boundary cases
│   ├── 03_baseline.ipynb     F-score baseline
│   ├── 04_experiments.ipynb  model comparison and tuning (MLflow)
│   └── 05_final_test.ipynb   final test, year-by-year results and SHAP
├── reports/
│   ├── figures/              charts used in this README
│   └── metrics.json          final test scores
├── src/
│   ├── preprocess.py         marks impossible values as missing
│   ├── split.py              time-based split with cross-boundary case removal
│   ├── features.py           feature lists shared by all scripts
│   ├── train.py              trains and saves the model
│   ├── evaluate.py           scoring functions (PR-AUC, ROC-AUC, top 1%)
│   └── evaluate_model.py     scores the test set and writes metrics.json
├── dvc.yaml
├── params.yaml
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/Sowrabh18/accounting-fraud-detection.git
cd accounting-fraud-detection
python -m venv venv
venv\Scripts\activate        # on Linux or macOS: source venv/bin/activate
pip install -r requirements.txt
```

The project's S3 bucket is private, so download the raw data from the original source instead:

```bash
curl -L -o data/raw/data_FraudDetection_JAR2020.csv https://github.com/JarFraud/FraudDetection/raw/master/data_FraudDetection_JAR2020.csv
```

Then rebuild the whole pipeline and view the results:

```bash
dvc repro
dvc metrics show
```

To browse the experiment history:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## In progress

- FastAPI service for scoring a company
- Docker image
- Tests and CI/CD with GitHub Actions
- Deployment on AWS

## References

- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research*, 58(1). Erratum published in 2022.
- Dechow, P. M., Ge, W., Larson, C. R., & Sloan, R. G. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1).

## Author

Sowrabh Kumar Karkala · [GitHub](https://github.com/Sowrabh18)