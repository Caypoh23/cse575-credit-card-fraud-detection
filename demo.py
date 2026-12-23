"""Short demo: score a few test transactions with the saved fraud model.

Usage: python demo.py [file.csv]
"""
import sys

import joblib
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/demo_transactions.csv"
saved = joblib.load("models/fraud_model.joblib")
df = pd.read_csv(path)

X = df.assign(LogAmount=np.log1p(df["Amount"]))[saved["features"]]
score = saved["model"].predict_proba(X)[:, 1]

result = pd.DataFrame({
    "Amount": df["Amount"],
    "Fraud score": score.round(2),
    "Decision": np.where(score >= saved["threshold"], "REVIEW", "approve"),
})
if "Class" in df:
    result["Actual"] = np.where(df["Class"] == 1, "fraud", "legitimate")

print(f"Threshold: {saved['threshold']:.2f}\n")
print(result.to_string(index=False))
