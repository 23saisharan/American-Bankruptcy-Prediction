# American-Bankruptcy-Prediction
A Machine Learning Project analysing US companies that filed for bankruptcy and identify financial indicators of corporate failure.

# Credit Risk Monitoring & Bankruptcy Prediction

A machine learning project that predicts corporate bankruptcy for US public companies from their annual financial statements. The workflow covers data cleaning, financial ratio engineering, exploratory analysis, feature selection (VIF and Information Value), and a logistic regression model benchmarked against the classic **Altman Z-score**.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Engineered Features](#engineered-features)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Results](#results)
- [Limitations & Next Steps](#limitations--next-steps)

## Project Overview

Credit risk teams need early-warning signals for companies likely to default. This project builds a transparent, interpretable baseline for that task:

1. Clean and label a panel of company-year financial records.
2. Convert raw financial statement items into standard credit-risk ratios.
3. Compare the distributions of healthy vs. failed companies.
4. Remove multicollinear features and assess predictive power with Information Value.
5. Train a logistic regression classifier and compare it with the Altman Z-score benchmark.

## Dataset

- **File:** `american_bankruptcy.csv`
- **Granularity:** one row per company per fiscal year.
- **Target:** `status_label` — `alive` (0) or `failed` (1).
- **Raw features:** 18 financial statement variables (`X1`–`X18`), renamed in the notebook to readable names, for example:

| Code | Name | Code | Name |
|------|------|------|------|
| X1 | Current Assets | X10 | Total Assets |
| X2 | COGS | X11 | Total Long-term Debt |
| X3 | D&A | X12 | EBIT |
| X4 | EBITDA | X13 | Gross Profit |
| X5 | Inventory | X14 | Total Current Liabilities |
| X6 | Net Income | X15 | Retained Earnings |
| X7 | Total Receivables | X17 | Total Liabilities |
| X8 | Market Value | X18 | Total Operating Expenses |
| X9 | Net Sales | | |

`X16` is dropped during cleaning.

> **Note:** add your data source and licence here (e.g. a Kaggle link). The CSV is not included in this repo unless you add it.

## Methodology

### 1. Data preparation
- Cast `year` to integer and inspect missing values.
- Drop `X16` and rename the remaining columns to readable financial terms.
- Encode `status_label` as binary (`alive` = 0, `failed` = 1).
- Review negative values in each financial field; those that are plausible (e.g. net income, retained earnings) are kept and documented rather than removed.

### 2. Exploratory data analysis
- Class balance, records per year, and bankruptcy rate over time (`Overview.png`).
- Histograms and boxplots of each ratio split by outcome, winsorised at the 1st and 99th percentiles for plotting only (`hist_by_outcome.png`, `box_by_outcome.png`).
- Median comparison of ratios between defaulted and non-defaulted firms.

### 3. Train/test split
A **`GroupShuffleSplit` by company** (75/25, `random_state=42`) is used so that no company appears in both the training and test sets. This prevents leakage from the same firm's multiple years.

### 4. Feature selection
- **Multicollinearity:** Variance Inflation Factor (VIF) is computed on the training set; `tl_ta` and `ebit_ta` are dropped.
- **Predictive power:** Information Value (IV) is calculated using decile bins with smoothing; all retained features exceed the 0.02 IV threshold.

### 5. Modelling
- Features standardised with `StandardScaler` (fit on train only).
- **Logistic Regression** baseline, evaluated with accuracy, classification report, confusion matrix and ROC-AUC.
- **Altman Z-score benchmark** computed from the engineered ratios and scored on the same test rows (ROC-AUC and PR-AUC).

## Engineered Features

| Feature | Definition | What it captures |
|---------|------------|------------------|
| `current_ratio` | Current Assets / Current Liabilities | Short-term liquidity |
| `wc_ta` | (Current Assets − Current Liabilities) / Total Assets | Working capital cushion |
| `tl_ta` | Total Liabilities / Total Assets | Leverage |
| `ltd_ta` | Long-term Debt / Total Assets | Long-term debt burden |
| `ebit_ta` | EBIT / Total Assets | Operating profitability |
| `gross_margin` | Gross Profit / Net Sales | Margin quality |
| `sales_ta` | Net Sales / Total Assets | Asset turnover |
| `re_ta` | Retained Earnings / Total Assets | Cumulative profitability |
| `mv_tl` | Market Value / Total Liabilities | Market-based solvency |
| `ln_ta` | ln(Total Assets) | Firm size |

**Altman Z-score** (for benchmarking):

```
Z = 1.2·(WC/TA) + 1.4·(RE/TA) + 3.3·(EBIT/TA) + 0.6·(MV/TL) + 1.0·(Sales/TA)
```

## Repository Structure

```
.
├── credit_risk_monitoring___ML_prediction-6.ipynb   # Main analysis notebook
├── american_bankruptcy.csv                          # Dataset (add your own copy)
├── Overview.png                                     # Dataset overview charts
├── hist_by_outcome.png                              # Ratio distributions by outcome
├── box_by_outcome.png                               # Ratio boxplots by outcome
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter
```

### Run

1. Place `american_bankruptcy.csv` in the project root.
2. Launch Jupyter and open the notebook:

```bash
jupyter notebook credit_risk_monitoring___ML_prediction-6.ipynb
```

3. Run all cells top to bottom.

## Results

Add your final metrics here after running the notebook, for example:

| Model | Test Accuracy | ROC-AUC | PR-AUC |
|-------|---------------|---------|--------|
| Logistic Regression | _tbd_ | _tbd_ | _tbd_ |
| Altman Z-score | – | _tbd_ | _tbd_ |

Also consider embedding `Overview.png` and the confusion matrix:

```markdown
![Dataset overview](Overview.png)
```

## Limitations & Next Steps

- **Class imbalance:** bankruptcies are rare, so accuracy alone is misleading. Prioritise recall, PR-AUC, and threshold tuning.
- **Labelling:** companies can have several "failed" years; assigning only the final reporting year as `failed` (and earlier years as `alive`) would give a cleaner target.
- **Missing and infinite values:** ratios with zero denominators are converted to `NaN`; a proper imputation strategy would let the model use more rows.
- **Model scope:** only logistic regression is trained so far. Natural extensions are Random Forest, XGBoost/LightGBM, class weighting or SMOTE, and probability calibration.
- **Time dimension:** a temporal split (train on earlier years, test on later ones) would better mimic real-world deployment.
- **Explainability:** add SHAP values or coefficient analysis to support credit decisions.

## Tech Stack

Python · pandas · NumPy · scikit-learn · statsmodels · matplotlib · seaborn

## Licence

Add your preferred licence here (e.g. MIT).
