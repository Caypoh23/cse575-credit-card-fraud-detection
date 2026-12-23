# Credit Card Fraud Detection

Final project for Statistical Machine Learning (MSE, Fall 2026).

We predict whether a card transaction is fraudulent. Only 0.17% of transactions are fraud, so the project focuses on class imbalance and on metrics that suit it.

## Results

Test set: 56,746 transactions, 95 frauds. Thresholds were chosen on training data only.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (always legitimate) | 0.9983 | 0.000 | 0.000 | 0.000 | 0.500 | 0.002 |
| Logistic Regression | 0.9993 | 0.833 | 0.737 | 0.782 | 0.955 | 0.700 |
| Decision Tree | 0.9993 | 0.843 | 0.737 | 0.787 | 0.902 | 0.716 |
| **Random Forest (final)** | **0.9995** | **0.923** | **0.758** | **0.832** | 0.929 | **0.794** |

![Precision-Recall and ROC curves](figures/07_pr_roc_curves.png)

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group, ULB (Kaggle).

The file is about 150 MB, over GitHub's 100 MB limit, so it is not in this repository. Download it from Kaggle, unzip it and save it as `data/creditcard.csv`.

## How to run

Python 3.12 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

Choose **Run > Run All Cells**. It takes about 10-15 minutes on a two-core machine. The random seed is fixed, so the numbers should match the table above.

Demo, which works without the Kaggle file:

```bash
python demo.py
```

## Contents

| Path | What it is |
|---|---|
| `fraud_detection.ipynb` | Full analysis with outputs |
| `demo.py` | Scores 10 test transactions with the saved model |
| `figures/` | Charts made by the notebook |
| `results/` | Result tables (CSV) made by the notebook |
| `models/` | Saved final model |
| `data/` | Small demo sample; put `creditcard.csv` here |
| `report/` | Written report and slides |
