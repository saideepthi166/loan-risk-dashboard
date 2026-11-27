"""Step 1 - load, clean and engineer features for the Loan Eligibility dataset.

NOTE: Loan_Status is APPROVAL status, not default. The target used here is
`rejected` (1 = rejected), so a model's probability is a "rejection risk".
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.environ.get("LOAN_CSV", os.path.join(ROOT, "data", "loan_data.csv"))

CAT = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
NUM = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
NUM_ALL = NUM + ["TotalIncome", "Loan_to_Income", "EMI_to_Income"]


def _synthetic(n=614, seed=42):
    """Same schema as the Kaggle file, used only when the CSV is missing."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "Loan_ID": [f"LP{i:06d}" for i in range(n)],
        "Gender": r.choice(["Male", "Female"], n, p=[.8, .2]),
        "Married": r.choice(["Yes", "No"], n, p=[.65, .35]),
        "Dependents": r.choice(["0", "1", "2", "3+"], n, p=[.57, .17, .17, .09]),
        "Education": r.choice(["Graduate", "Not Graduate"], n, p=[.78, .22]),
        "Self_Employed": r.choice(["No", "Yes"], n, p=[.86, .14]),
        "ApplicantIncome": np.round(np.exp(r.normal(8.4, .5, n))),
        "CoapplicantIncome": np.round(np.where(r.random(n) < .45, 0, np.exp(r.normal(7.6, .6, n)))),
        "Loan_Amount_Term": r.choice([360, 180, 480, 300, 120], n, p=[.8, .07, .05, .05, .03]),
        "Credit_History": r.choice([1.0, 0.0], n, p=[.85, .15]),
        "Property_Area": r.choice(["Semiurban", "Urban", "Rural"], n, p=[.38, .33, .29]),
    })
    d["LoanAmount"] = np.round((d.ApplicantIncome + d.CoapplicantIncome) / 40 * r.uniform(.6, 1.6, n))
    z = (-1.6 + 3.2 * d.Credit_History + .5 * (d.Property_Area == "Semiurban")
         + .3 * (d.Married == "Yes") - .006 * (d.LoanAmount - 130))
    d["Loan_Status"] = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Y", "N")
    return d


def load_data():
    if os.path.exists(CSV):
        df = pd.read_csv(CSV)
    else:
        print(f"[info] '{CSV}' not found -> using synthetic demo data (same schema).")
        df = _synthetic()
    if "Loan_ID" not in df:
        df["Loan_ID"] = [f"LP{i:06d}" for i in range(len(df))]

    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Credit"] = df["Credit_History"].map({1.0: "Good", 0.0: "Poor"}).fillna("Unknown")
    for c in CAT:                                   # categorical -> most frequent value
        df[c] = df[c].fillna(df[c].mode()[0]).astype(str)
    for c in NUM:                                   # numeric -> median (mode for discrete fields)
        fill = df[c].mode()[0] if c in ("Credit_History", "Loan_Amount_Term") else df[c].median()
        df[c] = df[c].fillna(fill)

    df["TotalIncome"] = df.ApplicantIncome + df.CoapplicantIncome
    df["Loan_to_Income"] = df.LoanAmount * 1000 / df.TotalIncome            # LoanAmount is in thousands
    df["EMI_to_Income"] = (df.LoanAmount * 1000 / df.Loan_Amount_Term) / df.TotalIncome
    df["Employment"] = np.where(df.Self_Employed == "Yes", "Self-employed", "Salaried")
    df["Outcome"] = np.where(df.Loan_Status == "Y", "Approved", "Rejected")
    df["rejected"] = (df.Loan_Status != "Y").astype(int)
    return df


df = load_data()
X, y = df[CAT + NUM_ALL], df["rejected"]
INC_MAX = int(df.TotalIncome.quantile(.99))
LOAN_MIN, LOAN_MAX = int(df.LoanAmount.min()), int(df.LoanAmount.max())
